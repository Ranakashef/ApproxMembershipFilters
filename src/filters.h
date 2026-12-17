#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#define FLT_MSVC 1
#endif

namespace flt {

inline int ctz64(uint64_t x) {
    if (x == 0) return 64;

#ifdef FLT_MSVC
    unsigned long i;
    _BitScanForward64(&i, x);
    return static_cast<int>(i);
#else
    return __builtin_ctzll(x);
#endif
}

inline int parity64(uint64_t x) {
#ifdef FLT_MSVC
    return static_cast<int>(__popcnt64(x) & 1);
#else
    return __builtin_parityll(x);
#endif
}

inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t hash64(uint64_t key, uint64_t seed) {
    return mix64(key ^ mix64(seed));
}

inline uint32_t reduce32(uint32_t x, uint32_t n) {
    return static_cast<uint32_t>(
        (static_cast<uint64_t>(x) * n) >> 32
    );
}

inline uint64_t reduce64(uint64_t x, uint64_t n) {
#ifdef FLT_MSVC
    uint64_t hi;
    _umul128(x, n, &hi);
    return hi;
#else
    return static_cast<uint64_t>(
        (static_cast<__uint128_t>(x) * n) >> 64
    );
#endif
}

inline uint64_t rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

// -----------------------------------------------------------------------------
// Bloom filter

class Bloom {
public:
    Bloom(size_t n, double bits_per_key) {
        if (!(bits_per_key > 0.0) || !std::isfinite(bits_per_key)) {
            throw std::invalid_argument(
                "Bloom bits_per_key must be positive and finite"
            );
        }

        const long double requested =
            std::ceil(static_cast<long double>(n) * bits_per_key);

        if (requested > static_cast<long double>(UINT64_MAX - 63)) {
            throw std::length_error("Bloom filter is too large");
        }

        m_ = std::max<uint64_t>(
            64,
            static_cast<uint64_t>(requested)
        );

        k_ = std::max(
            1,
            static_cast<int>(
                std::lround(bits_per_key * 0.6931471805599453)
            )
        );

        bits_.assign(
            static_cast<size_t>((m_ + 63) / 64),
            0
        );
    }

    void add(uint64_t key) {
        const uint64_t h1 = hash64(key, 1);
        const uint64_t h2 = hash64(key, 2) | 1ULL;

        for (int i = 0; i < k_; ++i) {
            const uint64_t pos =
                reduce64(
                    h1 + static_cast<uint64_t>(i) * h2,
                    m_
                );

            bits_[static_cast<size_t>(pos >> 6)] |=
                1ULL << (pos & 63);
        }
    }

    bool contains(uint64_t key) const {
        const uint64_t h1 = hash64(key, 1);
        const uint64_t h2 = hash64(key, 2) | 1ULL;

        for (int i = 0; i < k_; ++i) {
            const uint64_t pos =
                reduce64(
                    h1 + static_cast<uint64_t>(i) * h2,
                    m_
                );

            if ((bits_[static_cast<size_t>(pos >> 6)] &
                 (1ULL << (pos & 63))) == 0) {
                return false;
            }
        }

        return true;
    }

    uint64_t size_bits() const {
        return m_;
    }

    uint64_t allocated_bits() const {
        return static_cast<uint64_t>(bits_.capacity()) * 64;
    }

    int num_hashes() const {
        return k_;
    }

private:
    uint64_t m_ = 0;
    int k_ = 0;
    std::vector<uint64_t> bits_;
};

// -----------------------------------------------------------------------------
// Cuckoo filter

class Cuckoo {
public:
    static constexpr int kSlots = 4;
    static constexpr int kMaxKicks = 500;

    Cuckoo(size_t n, int fp_bits = 12, double max_load = 0.94)
        : fp_bits_(fp_bits) {

        if (fp_bits < 1 || fp_bits > 16) {
            throw std::invalid_argument(
                "Cuckoo fp_bits must be in [1, 16]"
            );
        }

        if (!(max_load > 0.0 && max_load < 1.0) ||
            !std::isfinite(max_load)) {
            throw std::invalid_argument(
                "Cuckoo max_load must be between 0 and 1"
            );
        }

        fp_mask_ = static_cast<uint16_t>(
            (1u << fp_bits_) - 1u
        );

        const long double buckets = std::ceil(
            static_cast<long double>(n) / (kSlots * max_load)
        );

        if (buckets > static_cast<long double>(UINT64_MAX / kSlots)) {
            throw std::length_error("Cuckoo filter is too large");
        }

        nb_ = std::max<uint64_t>(
            1,
            static_cast<uint64_t>(buckets)
        );

        table_.assign(
            static_cast<size_t>(nb_ * kSlots),
            0
        );
    }

    bool add(uint64_t key) {
        if (victim_used_) return false;

        const uint64_t h = hash64(key, 3);
        uint16_t fp = fingerprint(h);

        const uint64_t i1 = reduce64(h, nb_);
        const uint64_t i2 = alt(i1, fp);

        if (put(i1, fp) || put(i2, fp)) {
            ++count_;
            return true;
        }

        uint64_t i = (next_rand() & 1ULL) ? i1 : i2;

        for (int k = 0; k < kMaxKicks; ++k) {
            const size_t slot = static_cast<size_t>(
                next_rand() % kSlots
            );

            std::swap(
                fp,
                table_[static_cast<size_t>(i * kSlots) + slot]
            );

            i = alt(i, fp);

            if (put(i, fp)) {
                ++count_;
                return true;
            }
        }

        victim_used_ = true;
        victim_idx_ = i;
        victim_fp_ = fp;
        ++count_;

        return false;
    }

    bool contains(uint64_t key) const {
        const uint64_t h = hash64(key, 3);
        const uint16_t fp = fingerprint(h);

        const uint64_t i1 = reduce64(h, nb_);
        const uint64_t i2 = alt(i1, fp);

        if (bucket_has(i1, fp) || bucket_has(i2, fp)) {
            return true;
        }

        return victim_used_ &&
               victim_fp_ == fp &&
               (victim_idx_ == i1 || victim_idx_ == i2);
    }

    uint64_t size_bits() const {
        return static_cast<uint64_t>(table_.size()) *
               static_cast<uint64_t>(fp_bits_);
    }

    uint64_t allocated_bits() const {
        return static_cast<uint64_t>(table_.capacity()) *
               sizeof(uint16_t) * 8ULL;
    }

    double load_factor() const {
        return table_.empty()
            ? 0.0
            : static_cast<double>(count_) / table_.size();
    }

    size_t failed_capacity_events() const {
        return victim_used_ ? 1U : 0U;
    }

private:
    uint16_t fingerprint(uint64_t h) const {
        const uint16_t fp =
            static_cast<uint16_t>(h & fp_mask_);

        return fp ? fp : 1;
    }

    uint64_t alt(uint64_t i, uint16_t fp) const {
        const uint64_t g = reduce64(hash64(fp, 4), nb_);
        const uint64_t v = g + nb_ - i;

        return v >= nb_ ? v - nb_ : v;
    }

    bool put(uint64_t bucket, uint16_t fp) {
        uint16_t* slots =
            &table_[static_cast<size_t>(bucket * kSlots)];

        for (int j = 0; j < kSlots; ++j) {
            if (slots[j] == 0) {
                slots[j] = fp;
                return true;
            }
        }

        return false;
    }

    bool bucket_has(uint64_t bucket, uint16_t fp) const {
        const uint16_t* slots =
            &table_[static_cast<size_t>(bucket * kSlots)];

        for (int j = 0; j < kSlots; ++j) {
            if (slots[j] == fp) return true;
        }

        return false;
    }

    uint64_t next_rand() {
        rng_ ^= rng_ << 13;
        rng_ ^= rng_ >> 7;
        rng_ ^= rng_ << 17;

        return rng_;
    }

    int fp_bits_;
    uint16_t fp_mask_ = 0;
    uint64_t nb_ = 0;

    std::vector<uint16_t> table_;

    size_t count_ = 0;

    bool victim_used_ = false;
    uint64_t victim_idx_ = 0;
    uint16_t victim_fp_ = 0;

    uint64_t rng_ = 0x2545F4914F6CDD1DULL;
};

// -----------------------------------------------------------------------------
// Xor8 static filter

class Xor8 {
public:
    bool build(std::vector<uint64_t> keys, int max_tries = 100) {
        built_ = false;
        fp_.clear();

        if (max_tries <= 0) return false;

        std::sort(keys.begin(), keys.end());

        keys.erase(
            std::unique(keys.begin(), keys.end()),
            keys.end()
        );

        n_ = keys.size();

        block_ = static_cast<uint32_t>(
            (1.23 * static_cast<double>(n_) + 32.0) / 3.0
        );

        block_ = std::max<uint32_t>(1, block_);

        for (int t = 0; t < max_tries; ++t) {
            seed_ = mix64(
                static_cast<uint64_t>(t) + 12345ULL
            );

            if (try_build(keys)) {
                built_ = true;
                return true;
            }
        }

        fp_.clear();
        return false;
    }

    bool contains(uint64_t key) const {
        if (!built_ || n_ == 0 || fp_.empty()) {
            return false;
        }

        const uint64_t h = hash64(key, seed_);

        size_t p[3];
        positions(h, p);

        return fingerprint(h) == static_cast<uint8_t>(
            fp_[p[0]] ^ fp_[p[1]] ^ fp_[p[2]]
        );
    }

    uint64_t size_bits() const {
        return static_cast<uint64_t>(fp_.size()) * 8ULL;
    }

    uint64_t allocated_bits() const {
        return static_cast<uint64_t>(fp_.capacity()) * 8ULL;
    }

    size_t num_keys() const {
        return n_;
    }

private:
    void positions(uint64_t h, size_t* p) const {
        p[0] = reduce32(
            static_cast<uint32_t>(h),
            block_
        );

        p[1] = block_ + reduce32(
            static_cast<uint32_t>(rotl64(h, 21)),
            block_
        );

        p[2] = 2ULL * block_ + reduce32(
            static_cast<uint32_t>(rotl64(h, 42)),
            block_
        );
    }

    static uint8_t fingerprint(uint64_t h) {
        return static_cast<uint8_t>(h ^ (h >> 32));
    }

    bool try_build(const std::vector<uint64_t>& keys) {
        const size_t cap =
            3ULL * static_cast<size_t>(block_);

        std::vector<uint64_t> xormask(cap, 0);
        std::vector<uint32_t> degree(cap, 0);

        size_t p[3];

        for (uint64_t key : keys) {
            const uint64_t h = hash64(key, seed_);

            positions(h, p);

            for (int j = 0; j < 3; ++j) {
                xormask[p[j]] ^= h;
                ++degree[p[j]];
            }
        }

        std::vector<uint32_t> queue;
        queue.reserve(cap);

        for (size_t i = 0; i < cap; ++i) {
            if (degree[i] == 1) {
                queue.push_back(static_cast<uint32_t>(i));
            }
        }

        std::vector<std::pair<uint64_t, uint32_t>> stack;
        stack.reserve(keys.size());

        while (!queue.empty()) {
            const uint32_t pos = queue.back();
            queue.pop_back();

            if (degree[pos] != 1) continue;

            const uint64_t h = xormask[pos];

            stack.emplace_back(h, pos);

            positions(h, p);

            for (int j = 0; j < 3; ++j) {
                xormask[p[j]] ^= h;

                if (degree[p[j]] > 0 &&
                    --degree[p[j]] == 1) {
                    queue.push_back(
                        static_cast<uint32_t>(p[j])
                    );
                }
            }
        }

        if (stack.size() != keys.size()) {
            return false;
        }

        fp_.assign(cap, 0);

        for (size_t i = stack.size(); i-- > 0;) {
            const uint64_t h = stack[i].first;
            const uint32_t pos = stack[i].second;

            positions(h, p);

            fp_[pos] = static_cast<uint8_t>(
                fingerprint(h) ^
                fp_[p[0]] ^
                fp_[p[1]] ^
                fp_[p[2]]
            );
        }

        return true;
    }

    size_t n_ = 0;
    uint32_t block_ = 0;
    uint64_t seed_ = 0;
    bool built_ = false;

    std::vector<uint8_t> fp_;
};

// -----------------------------------------------------------------------------
// Ribbon-style filter

class Ribbon {
public:
    static constexpr int W = 64;

    explicit Ribbon(int r_bits = 8, double overhead = 0.08)
        : r_(r_bits), eps_(overhead) {

        if (r_bits < 1 || r_bits > 16) {
            throw std::invalid_argument(
                "Ribbon r_bits must be in [1, 16]"
            );
        }

        if (!(overhead >= 0.0) || !std::isfinite(overhead)) {
            throw std::invalid_argument(
                "Ribbon overhead must be non-negative and finite"
            );
        }

        rmask_ = static_cast<uint16_t>(
            (1u << r_) - 1u
        );
    }

    bool build(std::vector<uint64_t> keys, int max_tries = 50) {
        built_ = false;
        data_.clear();

        if (max_tries <= 0) return false;

        std::sort(keys.begin(), keys.end());

        keys.erase(
            std::unique(keys.begin(), keys.end()),
            keys.end()
        );

        n_ = keys.size();

        const long double initial_m = std::ceil(
            static_cast<long double>(n_) * (1.0L + eps_)
        ) + W;

        if (initial_m > static_cast<long double>(UINT32_MAX)) {
            return false;
        }

        m_ = static_cast<uint64_t>(initial_m);

        for (int t = 0; t < max_tries; ++t) {
            seed_ = mix64(
                static_cast<uint64_t>(t) + 777ULL
            );

            if (try_build(keys)) {
                built_ = true;
                return true;
            }

            m_ += m_ / 100 + 1;

            if (m_ > UINT32_MAX) return false;
        }

        data_.clear();
        return false;
    }

    bool contains(uint64_t key) const {
        if (!built_ || n_ == 0 || data_.empty()) {
            return false;
        }

        uint64_t c;
        uint32_t start;
        uint16_t b;

        derive(key, c, start, b);

        const size_t word = start >> 6;
        const int offset = static_cast<int>(start & 63U);

        const uint64_t* d =
            &data_[word * static_cast<size_t>(r_)];

        uint16_t result = 0;

        for (int t = 0; t < r_; ++t) {
            uint64_t window = d[t] >> offset;

            if (offset != 0) {
                window |= d[t + r_] << (64 - offset);
            }

            result |= static_cast<uint16_t>(
                parity64(c & window) << t
            );
        }

        return result == b;
    }

    uint64_t size_bits() const {
        return m_ * static_cast<uint64_t>(r_);
    }

    uint64_t allocated_bits() const {
        return static_cast<uint64_t>(data_.capacity()) * 64ULL;
    }

    double overhead_used() const {
        return n_ == 0
            ? 0.0
            : static_cast<double>(m_) / n_ - 1.0;
    }

    size_t num_keys() const {
        return n_;
    }

private:
    void derive(
        uint64_t key,
        uint64_t& c,
        uint32_t& start,
        uint16_t& b
    ) const {

        const uint64_t h = hash64(key, seed_);

        const uint32_t range =
            static_cast<uint32_t>(m_ - W + 1);

        start = reduce32(
            static_cast<uint32_t>(h >> 32),
            range
        );

        c = mix64(h) | 1ULL;

        b = static_cast<uint16_t>(h & rmask_);
    }

    bool try_build(const std::vector<uint64_t>& keys) {
        std::vector<uint64_t> ctab(
            static_cast<size_t>(m_),
            0
        );

        std::vector<uint16_t> btab(
            static_cast<size_t>(m_),
            0
        );

        for (uint64_t key : keys) {
            uint64_t c;
            uint32_t start;
            uint16_t b;

            derive(key, c, start, b);

            while (true) {
                if (start >= m_) {
                    return false;
                }

                if (ctab[start] == 0) {
                    ctab[start] = c;
                    btab[start] = b;
                    break;
                }

                c ^= ctab[start];
                b ^= btab[start];

                if (c == 0) {
                    if (b != 0) {
                        return false;
                    }

                    break;
                }

                const int shift = ctz64(c);

                start += static_cast<uint32_t>(shift);
                c >>= shift;
            }
        }

        // Back substitution; two extra words make cross-word reads safe.
        const size_t words =
            (static_cast<size_t>(m_) >> 6) + 2;

        data_.assign(
            words * static_cast<size_t>(r_),
            0
        );

        std::vector<uint64_t> window(r_, 0);

        for (int64_t i = static_cast<int64_t>(m_) - 1;
             i >= 0;
             --i) {

            const uint64_t c =
                ctab[static_cast<size_t>(i)];

            const uint16_t b =
                btab[static_cast<size_t>(i)];

            for (int t = 0; t < r_; ++t) {
                uint64_t z = 0;

                if (c != 0) {
                    z = ((b >> t) & 1U) ^
                        static_cast<uint64_t>(
                            parity64(c & window[t])
                        );
                }

                window[t] |= z;

                if (z != 0) {
                    data_[
                        (static_cast<size_t>(i) >> 6) *
                        static_cast<size_t>(r_) +
                        static_cast<size_t>(t)
                    ] |= 1ULL << (i & 63);
                }

                window[t] <<= 1;
            }
        }

        return true;
    }

    int r_;
    double eps_;

    uint16_t rmask_ = 0;

    size_t n_ = 0;
    uint64_t m_ = 0;
    uint64_t seed_ = 0;

    bool built_ = false;

    std::vector<uint64_t> data_;
};

} // namespace flt