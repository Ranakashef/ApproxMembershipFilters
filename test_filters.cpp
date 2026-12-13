// test_filters.cpp - correctness tests (no false negatives, FPR vs theory) + rough timing.
// Build: g++ -O3 -std=c++17 test_filters.cpp -o test_filters && ./test_filters
// NOTE: the timing here is only a sanity check. For the paper use a proper harness
// (warm-up, >=5 repetitions, median + IQR, pinned seeds).
#include <chrono>
#include <cstdio>
#include <random>
#include <unordered_set>

#include "filters.h"

using Clock = std::chrono::steady_clock;
static volatile size_t g_sink;
static double secs(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

template <class Contains>
static bool report(const char* name, Contains contains, const std::vector<uint64_t>& pos,
                   const std::vector<uint64_t>& neg, uint64_t size_bits, double theory_fpr,
                   double build_s) {
    size_t fn = 0, fp = 0;
    for (uint64_t k : pos) fn += !contains(k);
    auto t0 = Clock::now();
    for (uint64_t k : neg) fp += contains(k);
    auto t1 = Clock::now();
    size_t hits = 0;
    auto t2 = Clock::now();
    for (uint64_t k : pos) hits += contains(k);
    auto t3 = Clock::now();
    double fpr = (double)fp / (double)neg.size();
    bool ok = (fn == 0);
    std::printf("%-8s %s  bits/key=%6.2f  FPR=%.4f%% (theory %.4f%%)  false_neg=%zu  "
                "neg_lookup=%5.1f ns  pos_lookup=%5.1f ns  build=%.2fs\n",
                name, ok ? "OK  " : "FAIL", (double)size_bits / (double)pos.size(), 100 * fpr,
                100 * theory_fpr, fn, 1e9 * secs(t0, t1) / (double)neg.size(),
                1e9 * secs(t2, t3) / (double)pos.size(), build_s);
    g_sink = hits;  // keep the compiler from deleting the loop
    return ok;
}

int main() {
    const size_t N = 1000000;
    std::mt19937_64 rng(42);  // fixed seed -> reproducible
    std::unordered_set<uint64_t> seen;
    std::vector<uint64_t> pos, neg;
    while (pos.size() < N) { uint64_t k = rng(); if (seen.insert(k).second) pos.push_back(k); }
    while (neg.size() < N) { uint64_t k = rng(); if (!seen.count(k)) neg.push_back(k); }  // truly absent keys

    bool all_ok = true;

    {  // Bloom, 10 bits/key
        auto t0 = Clock::now();
        flt::Bloom f(N, 10.0);
        for (uint64_t k : pos) f.add(k);
        double bs = secs(t0, Clock::now());
        double k = f.num_hashes(), m = (double)f.size_bits();
        double th = std::pow(1.0 - std::exp(-k * N / m), k);
        all_ok &= report("Bloom", [&](uint64_t x) { return f.contains(x); }, pos, neg, f.size_bits(), th, bs);
    }
    {  // Cuckoo, 12-bit fingerprints
        auto t0 = Clock::now();
        flt::Cuckoo f(N, 12);
        size_t failed = 0;
        for (uint64_t k : pos) failed += !f.add(k);
        double bs = secs(t0, Clock::now());
        if (failed) std::printf("Cuckoo: %zu inserts failed (table too full)\n", failed);
        double th = 1.0 - std::pow(1.0 - std::pow(2.0, -12), 2 * flt::Cuckoo::kSlots * f.load_factor());
        all_ok &= report("Cuckoo", [&](uint64_t x) { return f.contains(x); }, pos, neg, f.size_bits(), th, bs);
    }
    {  // Xor8
        auto t0 = Clock::now();
        flt::Xor8 f;
        bool built = f.build(pos);
        double bs = secs(t0, Clock::now());
        if (!built) { std::printf("Xor8: BUILD FAILED\n"); all_ok = false; }
        else all_ok &= report("Xor8", [&](uint64_t x) { return f.contains(x); }, pos, neg, f.size_bits(), std::pow(2.0, -8), bs);
    }
    {  // Ribbon, r = 8, 8% initial overhead
        auto t0 = Clock::now();
        flt::Ribbon f(8, 0.08);
        bool built = f.build(pos);
        double bs = secs(t0, Clock::now());
        if (!built) { std::printf("Ribbon: BUILD FAILED\n"); all_ok = false; }
        else {
            std::printf("(ribbon overhead actually used: %.1f%%)\n", 100 * f.overhead_used());
            all_ok &= report("Ribbon", [&](uint64_t x) { return f.contains(x); }, pos, neg, f.size_bits(), std::pow(2.0, -8), bs);
        }
    }
    std::printf(all_ok ? "\nALL TESTS PASSED\n" : "\nSOME TESTS FAILED\n");
    return all_ok ? 0 : 1;
}