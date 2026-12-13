// filters.h - Bloom, Cuckoo, Xor8 and Ribbon filters (header-only, C++17)
// Keys are uint64_t. Build with: g++ -O3 -std=c++17 ...
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && !defined(clang)
#include <intrin.h>  // MSVC intrinsics (x64)
#define FLT_MSVC 1
#endif

namespace flt {

// ---------------------------------------------------------------- portable bit tricks
// (GCC/Clang use __builtin_*, MSVC uses intrinsics; same results)
inline int ctz64(uint64_t x) {  // index of lowest set bit, x != 0
#ifdef FLT_MSVC
    unsigned long i;
    _BitScanForward64(&i, x);
    return (int)i;
#else
    return __builtin_ctzll(x);
#endif
}
inline int parity64(uint64_t x) {  // 1 if the number of set bits is odd
#ifdef FLT_MSVC
    return (int)(__popcnt64(x) & 1);
#else
    return __builtin_parityll(x);
#endif
}

// ---------------------------------------------------------------- hashing
inline uint64_t mix64(uint64_t x) {  // splitmix64
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
inline uint64_t hash64(uint64_t key, uint64_t seed) { return mix64(key ^ mix64(seed)); }
inline uint32_t reduce32(uint32_t x, uint32_t n) { return (uint32_t)(((uint64_t)x * n) >> 32); }
inline uint64_t reduce64(uint64_t x, uint64_t n) {  // floor(x * n / 2^64)
#ifdef FLT_MSVC
    uint64_t hi;
    _umul128(x, n, &hi);
    return hi;
#else
    return (uint64_t)(((__uint128_t)x * n) >> 64);
#endif
}
inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }

// ---------------------------------------------------------------- Bloom
class Bloom {
public:
    Bloom(size_t n, double bits_per_key) {
        m_ = std::max<uint64_t>(64, (uint64_t)std::ceil((double)n * bits_per_key));
        k_ = std::max(1, (int)std::lround(bits_per_key * 0.6931471805599453));
        bits_.assign((m_ + 63) / 64, 0);
    }
    void add(uint64_t key) {
        uint64_t h1 = hash64(key, 1), h2 = hash64(key, 2) | 1;  // double hashing
        for (int i = 0; i < k_; i++) {
            uint64_t pos = reduce64(h1 + (uint64_t)i * h2, m_);
            bits_[pos >> 6] |= 1ULL << (pos & 63);
        }
    }
    bool contains(uint64_t key) const {
        uint64_t h1 = hash64(key, 1), h2 = hash64(key, 2) | 1;
        for (int i = 0; i < k_; i++) {
            uint64_t pos = reduce64(h1 + (uint64_t)i * h2, m_);
            if (!(bits_[pos >> 6] & (1ULL << (pos & 63)))) return false;
        }
        return true;
    }
    uint64_t size_bits() const { return m_; }
    int num_hashes() const { return k_; }

private:
    uint64_t m_;
    int k_;
    std::vector<uint64_t> bits_;
};

// ---------------------------------------------------------------- Cuckoo
// 4 slots per bucket, fp_bits <= 16. NOTE: slots are stored in uint16_t, so the
// *physical* memory is 16 bits per slot. size_bits() reports the *logical* size
// (fp_bits per slot). For honest memory/cache measurements use fp_bits = 8 or 16.
class Cuckoo {
public:
    static constexpr int kSlots = 4;
    static constexpr int kMaxKicks = 500;

    Cuckoo(size_t n, int fp_bits = 12, double max_load = 0.94) : fp_bits_(fp_bits) {
        fp_mask_ = (uint16_t)((1u << fp_bits) - 1);
        nb_ = std::max<uint64_t>(1, (uint64_t)std::ceil((double)n / (kSlots * max_load)));
        table_.assign(nb_ * kSlots, 0);  // 0 = empty slot
    }
    // returns false if the table is too full; after a false the filter keeps the
    // displaced fingerprint in a "victim" slot (so no false negatives), but it is full.
    bool add(uint64_t key) {
        if (victim_used_) return false;
        uint64_t h = hash64(key, 3);
        uint16_t fp = fingerprint(h);
        uint64_t i1 = reduce64(h, nb_);
        uint64_t i2 = alt(i1, fp);
        if (put(i1, fp) || put(i2, fp)) { count_++; return true; }
        uint64_t i = (next_rand() & 1) ? i1 : i2;
        for (int k = 0; k < kMaxKicks; k++) {
            size_t slot = next_rand() % kSlots;
            std::swap(fp, table_[i * kSlots + slot]);
            i = alt(i, fp);
            if (put(i, fp)) { count_++; return true; }
        }
        victim_used_ = true; victim_idx_ = i; victim_fp_ = fp;
        count_++;
        return false;
    }
    bool contains(uint64_t key) const {
        uint64_t h = hash64(key, 3);
        uint16_t fp = fingerprint(h);
        uint64_t i1 = reduce64(h, nb_);
        uint64_t i2 = alt(i1, fp);
        if (bucket_has(i1, fp) || bucket_has(i2, fp)) return true;
        return victim_used_ && victim_fp_ == fp && (victim_idx_ == i1 || victim_idx_ == i2);
    }
    uint64_t size_bits() const { return (uint64_t)table_.size() * fp_bits_; }
    double load_factor() const { return (double)count_ / (double)table_.size(); }

private:
    uint16_t fingerprint(uint64_t h) const {
        uint16_t fp = (uint16_t)(h & fp_mask_);  // low bits; the bucket index uses the HIGH bits (independent)
        return fp ? fp : 1;
    }
    // symmetric: alt(alt(i, fp), fp) == i  (works for any bucket count)
    uint64_t alt(uint64_t i, uint16_t fp) const {
        uint64_t g = reduce64(hash64(fp, 4), nb_);
        uint64_t v = g + nb_ - i;
        return v >= nb_ ? v - nb_ : v;
    }
    bool put(uint64_t b, uint16_t fp) {
        uint16_t* s = &table_[b * kSlots];
        for (int j = 0; j < kSlots; j++) if (s[j] == 0) { s[j] = fp; return true; }
        return false;
    }
    bool bucket_has(uint64_t b, uint16_t fp) const {
        const uint16_t* s = &table_[b * kSlots];
        for (int j = 0; j < kSlots; j++) if (s[j] == fp) return true;
        return false;
    }
    uint64_t next_rand() { rng_ ^= rng_ << 13; rng_ ^= rng_ >> 7; rng_ ^= rng_ << 17; return rng_; }

    int fp_bits_;
    uint16_t fp_mask_;
    uint64_t nb_;
    std::vector<uint16_t> table_;
    size_t count_ = 0;
    bool victim_used_ = false;
    uint64_t victim_idx_ = 0;
    uint16_t victim_fp_ = 0;
    uint64_t rng_ = 0x2545F4914F6CDD1DULL;
};

// ---------------------------------------------------------------- Xor8
// Static filter (Graf & Lemire): build once from all keys, then query only.
class Xor8 {
public:
    bool build(std::vector<uint64_t> keys, int max_tries = 100) {
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        n_ = keys.size();
        block_ = (uint32_t)((1.23 * (double)n_ + 32) / 3);
        for (int t = 0; t < max_tries; t++) {
            seed_ = mix64(t + 12345);
            if (try_build(keys)) return true;
        }
        return false;
    }
    bool contains(uint64_t key) const {
        uint64_t h = hash64(key, seed_);
        size_t p[3];
        positions(h, p);
        return fingerprint(h) == (uint8_t)(fp_[p[0]] ^ fp_[p[1]] ^ fp_[p[2]]);
    }
    uint64_t size_bits() const { return (uint64_t)fp_.size() * 8; }

private:
    void positions(uint64_t h, size_t* p) const {
        p[0] = reduce32((uint32_t)h, block_);
        p[1] = block_ + reduce32((uint32_t)rotl64(h, 21), block_);
        p[2] = 2 * (size_t)block_ + reduce32((uint32_t)rotl64(h, 42), block_);
    }
    static uint8_t fingerprint(uint64_t h) { return (uint8_t)(h ^ (h >> 32)); }

    bool try_build(const std::vector<uint64_t>& keys) {
        size_t cap = 3 * (size_t)block_;
        std::vector<uint64_t> xm(cap, 0);
        std::vector<uint32_t> cnt(cap, 0);
        size_t p[3];
        for (uint64_t k : keys) {
            uint64_t h = hash64(k, seed_);
            positions(h, p);
            for (int j = 0; j < 3; j++) { xm[p[j]] ^= h; cnt[p[j]]++; }
            }
        std::vector<uint32_t> queue;
        for (size_t i = 0; i < cap; i++) if (cnt[i] == 1) queue.push_back((uint32_t)i);
        std::vector<std::pair<uint64_t, uint32_t>> stack;
        stack.reserve(keys.size());
        while (!queue.empty()) {  // peeling
            uint32_t pos = queue.back(); queue.pop_back();
            if (cnt[pos] != 1) continue;
            uint64_t h = xm[pos];
            stack.emplace_back(h, pos);
            positions(h, p);
            for (int j = 0; j < 3; j++) {
                xm[p[j]] ^= h;
                if (--cnt[p[j]] == 1) queue.push_back((uint32_t)p[j]);
            }
        }
        if (stack.size() != keys.size()) return false;  // peeling got stuck -> new seed
        fp_.assign(cap, 0);
        for (size_t i = stack.size(); i-- > 0;) {  // assign in reverse peeling order
            uint64_t h = stack[i].first;
            uint32_t pos = stack[i].second;
            positions(h, p);
            fp_[pos] = fingerprint(h) ^ fp_[p[0]] ^ fp_[p[1]] ^ fp_[p[2]];  // fp_[pos] is still 0 here
        }
        return true;
    }

    size_t n_ = 0;
    uint32_t block_ = 0;
    uint64_t seed_ = 0;
    std::vector<uint8_t> fp_;
};

// ---------------------------------------------------------------- Ribbon
// Standard Ribbon filter (Dillinger & Walzer), band width W = 64, r-bit results.
// Each key = (start, coefficient vector c of W bits with bit0 = 1, r-bit value b).
// Build = on-the-fly Gaussian elimination, then back-substitution.
// Query = r parities of (c & window of solution bits), stored column-wise & interleaved.
class Ribbon {
public:
    static constexpr int W = 64;

    explicit Ribbon(int r_bits = 8, double overhead = 0.08) : r_(r_bits), eps_(overhead) {
        rmask_ = (uint16_t)((1u << r_) - 1);
    }
    bool build(std::vector<uint64_t> keys, int max_tries = 50) {
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        n_ = keys.size();
        m_ = (uint64_t)std::ceil((double)n_ * (1.0 + eps_)) + W;
        for (int t = 0; t < max_tries; t++) {
            seed_ = mix64(t + 777);
            if (try_build(keys)) return true;
            m_ += m_ / 100 + 1;  // failed: give the system 1% more slack and re-seed
        }
        return false;
    }
    bool contains(uint64_t key) const {
        uint64_t c; uint32_t start; uint16_t b;
        derive(key, c, start, b);
        size_t w = start >> 6;
        int off = start & 63;
        const uint64_t* d = &data_[w * r_];
        uint16_t res = 0;
        for (int t = 0; t < r_; t++) {
            uint64_t win = d[t] >> off;
            if (off) win |= d[t + r_] << (64 - off);
            res |= (uint16_t)(parity64(c & win) << t);
        }
        return res == b;
    }
    uint64_t size_bits() const { return m_ * (uint64_t)r_; }  // logical (+ small padding)
    double overhead_used() const { return (double)m_ / (double)n_ - 1.0; }

private:
    void derive(uint64_t key, uint64_t& c, uint32_t& start, uint16_t& b) const {
        uint64_t h = hash64(key, seed_);
        start = reduce32((uint32_t)(h >> 32), (uint32_t)(m_ - W + 1));
        c = mix64(h) | 1;
        b = (uint16_t)(h & rmask_);
    }
    bool try_build(const std::vector<uint64_t>& keys) {
        std::vector<uint64_t> ctab(m_, 0);
        std::vector<uint16_t> btab(m_, 0);
        for (uint64_t k : keys) {
            uint64_t c; uint32_t start; uint16_t b;
            derive(k, c, start, b);
            while (true) {
                if (ctab[start] == 0) { ctab[start] = c; btab[start] = b; break; }
                c ^= ctab[start];
                b ^= btab[start];
                if (c == 0) {
                    if (b != 0) return false;  // inconsistent equation -> re-seed
                    break;                     // redundant equation, fine
                }
                int j = ctz64(c);
                start += j;
                c >>= j;
            }
        }
        // back-substitution, column-wise: win[t] bit j = Z_t[i + j]
        size_t nwords = (m_ >> 6) + 2;
        data_.assign(nwords * r_, 0);
        std::vector<uint64_t> win(r_, 0);
        for (int64_t i = (int64_t)m_ - 1; i >= 0; --i) {
            uint64_t c = ctab[i];
            uint16_t b = btab[i];
            for (int t = 0; t < r_; t++) {
                uint64_t z = 0;
                if (c) z = ((b >> t) & 1) ^ (uint64_t)parity64(c & win[t]);
                win[t] |= z;
                if (z) data_[(size_t)(i >> 6) * r_ + t] |= 1ULL << (i & 63);
                win[t] <<= 1;
            }
        }
        return true;
    }

    int r_;
    double eps_;
    uint16_t rmask_;
    size_t n_ = 0;
    uint64_t m_ = 0;
    uint64_t seed_ = 0;
    std::vector<uint64_t> data_;
};

}  // namespace flt