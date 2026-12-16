#include "filters.h"
using namespace flt;
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

using Clock = std::chrono::steady_clock;

struct Dataset {
    std::vector<uint64_t> positive;
    std::vector<uint64_t> negative;
};

static uint64_t local_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static uint64_t hash_domain(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
        h ^= c;
        h *= 1099511628211ULL;
    }
    return local_mix64(h);
}

static Dataset make_synthetic(size_t n, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::unordered_set<uint64_t> seen;
    seen.reserve(2 * n);
    Dataset d;
    d.positive.reserve(n);
    d.negative.reserve(n);
    while (d.positive.size() < n) {
        uint64_t x = rng();
        if (seen.insert(x).second) d.positive.push_back(x);
    }
    while (d.negative.size() < n) {
        uint64_t x = rng();
        if (seen.insert(x).second) d.negative.push_back(x);
    }
    return d;
}

static Dataset load_real(size_t n) {
    std::ifstream in("datasets/top-1m.csv");
    if (!in) throw std::runtime_error("Cannot open datasets/top-1m.csv");
    std::vector<uint64_t> keys;
    keys.reserve(2 * n);
    std::unordered_set<uint64_t> seen;
    seen.reserve(2 * n);
    std::string line;
    while (std::getline(in, line) && keys.size() < 2 * n) {
        if (line.empty()) continue;
        const size_t comma = line.rfind(',');
        std::string domain = (comma == std::string::npos) ? line : line.substr(comma + 1);
        if (domain.empty()) continue;
        uint64_t h = hash_domain(domain);
        if (seen.insert(h).second) keys.push_back(h);
    }
    if (keys.size() < 2 * n) throw std::runtime_error("Not enough unique domains in top-1m.csv");
    std::mt19937_64 rng(2026);
    std::shuffle(keys.begin(), keys.end(), rng);
    Dataset d;
    d.positive.assign(keys.begin(), keys.begin() + static_cast<std::ptrdiff_t>(n));
    d.negative.assign(keys.begin() + static_cast<std::ptrdiff_t>(n),
                      keys.begin() + static_cast<std::ptrdiff_t>(2 * n));
    return d;
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : (v[m - 1] + v[m]) / 2.0;
}

static double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    const double pos = p * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

struct Measurement {
    double build_s = 0;
    double positive_ns = 0;
    double negative_ns = 0;
    double fpr = 0;
    double bits_key = 0;
    double allocated_bits_key = 0;
    size_t false_negatives = 0;
    bool build_ok = false;
};

template <typename MakeFilter, typename BuildFilter>
static Measurement one_run(const Dataset& data, MakeFilter make_filter, BuildFilter build_filter) {
    auto filter = make_filter();
    Measurement m;
    const auto b0 = Clock::now();
    m.build_ok = build_filter(filter, data.positive);
    const auto b1 = Clock::now();
    m.build_s = std::chrono::duration<double>(b1 - b0).count();
    if (!m.build_ok) return m;

    size_t fp = 0;
    auto p0 = Clock::now();
    for (uint64_t x : data.positive) if (!filter.contains(x)) ++m.false_negatives;
    auto p1 = Clock::now();
    auto n0 = Clock::now();
    for (uint64_t x : data.negative) if (filter.contains(x)) ++fp;
    auto n1 = Clock::now();

    m.positive_ns = std::chrono::duration<double, std::nano>(p1 - p0).count()
                    / static_cast<double>(data.positive.size());
    m.negative_ns = std::chrono::duration<double, std::nano>(n1 - n0).count()
                    / static_cast<double>(data.negative.size());
    m.fpr = 100.0 * static_cast<double>(fp) / static_cast<double>(data.negative.size());
    m.bits_key = static_cast<double>(filter.size_bits()) / static_cast<double>(data.positive.size());
    m.allocated_bits_key = static_cast<double>(filter.allocated_bits())
                           / static_cast<double>(data.positive.size());
    return m;
}

template <typename MakeFilter, typename BuildFilter>
static void benchmark_config(const std::string& family, const std::string& config,
                             const Dataset& data, MakeFilter make_filter,
                             BuildFilter build_filter, std::ofstream& csv) {
    // One warm-up run, excluded from reported measurements.
    (void)one_run(data, make_filter, build_filter);

    std::vector<double> builds, pos, neg, fprs, bits, allocated;
    bool all_builds_ok = true;
    size_t total_fn = 0;
    for (int run = 1; run <= 5; ++run) {
        Measurement m = one_run(data, make_filter, build_filter);
        all_builds_ok = all_builds_ok && m.build_ok;
        total_fn += m.false_negatives;
        if (!m.build_ok) continue;
        builds.push_back(m.build_s);
        pos.push_back(m.positive_ns);
        neg.push_back(m.negative_ns);
        fprs.push_back(m.fpr);
        bits.push_back(m.bits_key);
        allocated.push_back(m.allocated_bits_key);
        csv << family << ',' << '"' << config << '"' << ',' << run << ','
            << m.build_s << ',' << m.fpr << ',' << m.false_negatives << ','
            << m.positive_ns << ',' << m.negative_ns << ','
            << m.bits_key << ',' << m.allocated_bits_key << ",PASS\n";
    }
    if (builds.empty()) {
        std::cout << family << " | " << config << " | BUILD FAILED\n";
        csv.flush();
        return;
    }
    std::cout << std::fixed << std::setprecision(4)
              << family << " | " << config
              << " | FPR=" << median(fprs) << "% (IQR "
              << percentile(fprs, .75) - percentile(fprs, .25) << ")"
              << " | allocated=" << median(allocated) << " bits/key"
              << " | build=" << median(builds) << "s"
              << " | pos=" << median(pos) << " ns"
              << " | neg=" << median(neg) << " ns"
              << " | FN=" << total_fn
              << " | " << ((all_builds_ok && total_fn == 0) ? "PASS" : "CHECK")
              << '\n';
    csv.flush();
}

int main(int argc, char** argv) {
    try {
        const std::string kind = argc > 1 ? argv[1] : "synthetic";
        const size_t n = argc > 2 ? static_cast<size_t>(std::stoull(argv[2])) : 100000;
        if (n == 0 || n > 500000) {
            std::cerr << "Use n between 1 and 500000.\n";
            return 1;
        }
        Dataset data;
        if (kind == "synthetic") data = make_synthetic(n, 42);
        else if (kind == "real") data = load_real(n);
        else {
            std::cerr << "Dataset must be synthetic or real.\n";
            return 1;
        }

        std::ofstream csv("results/ablation_" + kind + "_" + std::to_string(n) + ".csv");
        if (!csv) {
            std::cerr << "Cannot create results CSV. Ensure results/ exists.\n";
            return 1;
        }
        csv << "filter,configuration,run,build_seconds,fpr_percent,false_negatives,"
               "positive_lookup_ns,negative_lookup_ns,logical_bits_per_key,"
               "allocated_bits_per_key,status\n";
        std::cout << "Ablation experiments | dataset=" << kind << " | n=" << n
                  << " | 1 warm-up + 5 measured runs per configuration\n\n";

        // Bloom: vary bits/key only.
        for (double bpk : {8.0, 10.0, 12.0, 14.0}) {
            benchmark_config("Bloom", "bits_per_key=" + std::to_string(bpk), data,
                [=]() { return Bloom(n, bpk); },
                [](auto& f, const auto& keys) {
                    for (uint64_t x : keys) f.add(x);
                    return true;
                }, csv);
        }

        // Cuckoo: first vary fingerprint width at fixed load factor.
        for (int fp : {8, 10, 12, 14}) {
            benchmark_config("Cuckoo", "fp_bits=" + std::to_string(fp) + ";load=0.94", data,
                [=]() { return Cuckoo(n, fp, 0.94); },
                [](auto& f, const auto& keys) {
                    for (uint64_t x : keys) if (!f.add(x)) return false;
                    return true;
                }, csv);
        }
        // Then vary maximum load at fixed fingerprint width.
        for (double load : {0.90, 0.94, 0.96}) {
            benchmark_config("Cuckoo", "fp_bits=12;load=" + std::to_string(load), data,
                [=]() { return Cuckoo(n, 12, load); },
                [](auto& f, const auto& keys) {
                    for (uint64_t x : keys) if (!f.add(x)) return false;
                    return true;
                }, csv);
            }

            // Ribbon: vary fingerprint width at fixed overhead.
        for (int r : {6, 8, 10, 12}) {
            benchmark_config("Ribbon", "r_bits=" + std::to_string(r) + ";overhead=0.08", data,
                [=]() { return Ribbon(r, 0.08); },
                [](auto& f, const auto& keys) { return f.build(keys); }, csv);
        }
        // Then vary overhead at fixed fingerprint width.
        for (double overhead : {0.04, 0.08, 0.12, 0.16}) {
            benchmark_config("Ribbon", "r_bits=8;overhead=" + std::to_string(overhead), data,
                [=]() { return Ribbon(8, overhead); },
                [](auto& f, const auto& keys) { return f.build(keys); }, csv);
        }

        // Xor8 has no exposed precision/space tuning parameter; report as fixed reference.
        benchmark_config("Xor8", "fixed_8_bit_fingerprint", data,
            []() { return Xor8(); },
            [](auto& f, const auto& keys) { return f.build(keys); }, csv);

        std::cout << "\nSaved raw repetitions to results/ablation_" << kind << "_"
                  << n << ".csv\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}


            

