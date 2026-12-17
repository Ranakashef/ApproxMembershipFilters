#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "filters.h"

using namespace flt;

using Clock = std::chrono::steady_clock;

static volatile size_t g_sink = 0;

static constexpr int LOOKUP_REPETITIONS = 5;
static constexpr int MEASURED_RUNS = 5;

// --------------------------------------------------
// Dataset
// --------------------------------------------------

struct Dataset {
    std::vector<uint64_t> positive;
    std::vector<uint64_t> negative;
};

// --------------------------------------------------
// Argument parsing
// --------------------------------------------------

static size_t parse_size(const char* text) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument(
            "Invalid numeric argument"
        );
    }

    errno = 0;

    char* end = nullptr;

    const unsigned long long value =
        std::strtoull(text, &end, 10);

    if (
        errno == ERANGE ||
        end == text ||
        *end != '\0' ||
        value == 0 ||
        value > std::numeric_limits<size_t>::max()
    ) {
        throw std::invalid_argument(
            "Invalid or out-of-range numeric argument"
        );
    }

    return static_cast<size_t>(value);
}

// --------------------------------------------------
// Hashing
// --------------------------------------------------

static uint64_t local_mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;

    x = (x ^ (x >> 30)) *
        0xbf58476d1ce4e5b9ULL;

    x = (x ^ (x >> 27)) *
        0x94d049bb133111ebULL;

    return x ^ (x >> 31);
}

static uint64_t hash_domain(const std::string& s) {
    uint64_t h = 14695981039346656037ULL;

    for (unsigned char c : s) {
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<unsigned char>(
                c - 'A' + 'a'
            );
        }

        h ^= c;
        h *= 1099511628211ULL;
    }

    return local_mix64(h);
}

// --------------------------------------------------
// Synthetic dataset generation
// --------------------------------------------------

static Dataset make_synthetic(
    size_t n,
    uint64_t seed
) {
    std::mt19937_64 rng(seed);

    std::unordered_set<uint64_t> seen;
    seen.reserve(2 * n);

    Dataset d;

    d.positive.reserve(n);
    d.negative.reserve(n);

    while (d.positive.size() < n) {
        const uint64_t x = rng();

        if (seen.insert(x).second) {
            d.positive.push_back(x);
        }
    }

    while (d.negative.size() < n) {
        const uint64_t x = rng();

        if (seen.insert(x).second) {
            d.negative.push_back(x);
        }
    }

    return d;
}

// --------------------------------------------------
// Real dataset loading
// --------------------------------------------------

static Dataset load_real(size_t n) {
    std::ifstream in("datasets/top-1m.csv");

    if (!in) {
        throw std::runtime_error(
            "Cannot open datasets/top-1m.csv"
        );
    }

    std::vector<uint64_t> keys;
    keys.reserve(2 * n);

    std::unordered_set<uint64_t> seen;
    seen.reserve(2 * n);

    std::string line;

    while (
        std::getline(in, line) &&
        keys.size() < 2 * n
    ) {
        if (line.empty()) {
            continue;
        }

        const size_t comma = line.rfind(',');

        std::string domain =
            (comma == std::string::npos)
                ? line
                : line.substr(comma + 1);

        if (domain.empty()) {
            continue;
        }

        // Remove leading and trailing whitespace.
        const size_t first =
            domain.find_first_not_of(" \t\r\n");

        if (first == std::string::npos) {
            continue;
        }

        const size_t last =
            domain.find_last_not_of(" \t\r\n");

        domain = domain.substr(
            first,
            last - first + 1
        );

        if (domain.empty()) {
            continue;
        }

        const uint64_t h = hash_domain(domain);

        if (seen.insert(h).second) {
            keys.push_back(h);
        }
    }

    if (!in.eof() && in.fail()) {
        throw std::runtime_error(
            "Error while reading datasets/top-1m.csv"
        );
    }

    if (keys.size() < 2 * n) {
        throw std::runtime_error(
            "Not enough unique domains in top-1m.csv"
        );
    }

    std::mt19937_64 rng(2026);

    std::shuffle(
        keys.begin(),
        keys.end(),
        rng
    );

    Dataset d;

    d.positive.assign(
        keys.begin(),
        keys.begin() + static_cast<std::ptrdiff_t>(n)
    );

    d.negative.assign(
        keys.begin() + static_cast<std::ptrdiff_t>(n),
        keys.begin() + static_cast<std::ptrdiff_t>(2 * n)
    );

    return d;
}

// --------------------------------------------------
// Statistical functions
// --------------------------------------------------

static double median(std::vector<double> v) {
    if (v.empty()) {
        throw std::invalid_argument(
            "Cannot calculate median of an empty vector"
        );
    }

    std::sort(v.begin(), v.end());

    const size_t m = v.size() / 2;

    if (v.size() % 2 != 0) {
        return v[m];
    }

    return (v[m - 1] + v[m]) / 2.0;
}

static double percentile(
    std::vector<double> v,
    double p
) {
    if (v.empty()) {
        throw std::invalid_argument(
            "Cannot calculate percentile of an empty vector"
        );
    }

    if (p < 0.0 || p > 1.0) {
        throw std::invalid_argument(
            "Percentile must be between 0 and 1"
        );
    }

    std::sort(v.begin(), v.end());

    const double pos =
        p * static_cast<double>(v.size() - 1);

    const size_t lo =
        static_cast<size_t>(std::floor(pos));

    const size_t hi =
        static_cast<size_t>(std::ceil(pos));

    return v[lo] +
        (v[hi] - v[lo]) *
        (pos - static_cast<double>(lo));
}

// --------------------------------------------------
// Lookup measurement
// --------------------------------------------------

template <typename Filter>
static double measure_lookup_ns(
    Filter& filter,
    const std::vector<uint64_t>& keys
) {
    if (keys.empty()) {
        throw std::invalid_argument(
            "Cannot measure lookup on an empty dataset"
        );
    }

    // Warm-up run: excluded from timing.

    size_t warmup_hits = 0;

    for (uint64_t x : keys) {
        warmup_hits += static_cast<size_t>(
            filter.contains(x)
        );
    }

    g_sink = warmup_hits;

    double total_ns = 0.0;

    // Repeated lookup measurements.

    for (
        int repetition = 0;
        repetition < LOOKUP_REPETITIONS;
        ++repetition
    ) {
        size_t hits = 0;

        const auto start = Clock::now();

        for (uint64_t x : keys) {
            hits += static_cast<size_t>(
                filter.contains(x)
            );
        }

        const auto end = Clock::now();

        // Make lookup results observable
        // outside the measured loop.

        g_sink = hits;

        total_ns +=
            std::chrono::duration<double, std::nano>(
                end - start
            ).count();
    }

    return total_ns /
        (
            static_cast<double>(LOOKUP_REPETITIONS) *
            static_cast<double>(keys.size())
        );
}

// --------------------------------------------------
// Measurement structure
// --------------------------------------------------

struct Measurement {
    double build_s = 0.0;

    double positive_ns = 0.0;
    double negative_ns = 0.0;

    double fpr = 0.0;

    double bits_key = 0.0;
    double allocated_bits_key = 0.0;

    size_t false_negatives = 0;
    size_t false_positives = 0;

    bool build_ok = false;

    bool valid() const {
        return build_ok && false_negatives == 0;
    }
};

// --------------------------------------------------
// One benchmark run
// --------------------------------------------------

template <
    typename MakeFilter,
    typename BuildFilter
>
static Measurement one_run(
    const Dataset& data,
    MakeFilter make_filter,
    BuildFilter build_filter
) {
    if (
        data.positive.empty() ||
        data.negative.empty()
    ) {
        throw std::invalid_argument(
            "Positive and negative datasets must not be empty"
        );
    }

    auto filter = make_filter();

    Measurement m;

    // ----------------------------------------------
    // Build measurement
    // ----------------------------------------------

    const auto b0 = Clock::now();

    m.build_ok = build_filter(
        filter,
        data.positive
    );

    const auto b1 = Clock::now();

    m.build_s =
        std::chrono::duration<double>(
            b1 - b0
        ).count();

    if (!m.build_ok) {
        return m;
    }

    // ----------------------------------------------
    // Correctness check
    // False negatives are counted outside timing.
    // ----------------------------------------------

    for (uint64_t x : data.positive) {
        if (!filter.contains(x)) {
            ++m.false_negatives;
        }
    }

    // ----------------------------------------------
    // False positive counting
    // Outside negative lookup timing.
    // ----------------------------------------------

    for (uint64_t x : data.negative) {
        if (filter.contains(x)) {
            ++m.false_positives;
        }
    }

    // ----------------------------------------------
    // Positive lookup measurement
    // ----------------------------------------------

    m.positive_ns = measure_lookup_ns(
        filter,
        data.positive
    );

    // ----------------------------------------------
    // Negative lookup measurement
    // ----------------------------------------------

    m.negative_ns = measure_lookup_ns(
        filter,
        data.negative
    );

    // ----------------------------------------------
    // False Positive Rate
    // ----------------------------------------------

    m.fpr =
        100.0 *
        static_cast<double>(m.false_positives) /
        static_cast<double>(data.negative.size());

    // ----------------------------------------------
    // Logical memory usage
    // ----------------------------------------------

    m.bits_key =
        static_cast<double>(filter.size_bits()) /
        static_cast<double>(data.positive.size());

    // ----------------------------------------------
    // Allocated memory usage
    // ----------------------------------------------

    m.allocated_bits_key =
        static_cast<double>(filter.allocated_bits()) /
        static_cast<double>(data.positive.size());

    return m;
}

// --------------------------------------------------
// CSV output
// --------------------------------------------------

static void write_csv_row(
    std::ofstream& csv,
    const std::string& family,
    const std::string& config,
    int run,
    const Measurement& m
) {
    const char* status =
        !m.build_ok
            ? "BUILD_FAILED"
            : (m.valid() ? "PASS" : "CHECK");

    csv
        << family << ','
        << '"' << config << '"' << ','
        << run << ','
        << std::setprecision(12)
        << m.build_s << ','
        << m.fpr << ','
        << m.false_negatives << ','
        << m.positive_ns << ','
        << m.negative_ns << ','
        << m.bits_key << ','
        << m.allocated_bits_key << ','
        << status
        << '\n';
}

// --------------------------------------------------
// Benchmark one configuration
// --------------------------------------------------

template <
    typename MakeFilter,
    typename BuildFilter
>
static void benchmark_config(
    const std::string& family,
    const std::string& config,
    const Dataset& data,
    MakeFilter make_filter,
    BuildFilter build_filter,
    std::ofstream& csv
) {
    // ----------------------------------------------
    // Warm-up run
    // Excluded from reported measurements.
    // ----------------------------------------------

    (void)one_run(
        data,
        make_filter,
        build_filter
    );

    std::vector<double> builds;
    std::vector<double> pos;
    std::vector<double> neg;
    std::vector<double> fprs;
    std::vector<double> bits;
    std::vector<double> allocated;

    bool all_builds_ok = true;

    size_t total_fn = 0;

    // ----------------------------------------------
    // Measured runs
    // ----------------------------------------------

    for (
        int run = 1;
        run <= MEASURED_RUNS;
        ++run
    ) {
        Measurement m = one_run(
            data,
            make_filter,
            build_filter
        );

        all_builds_ok =
            all_builds_ok && m.build_ok;

        total_fn += m.false_negatives;

        // Record every run, including failed builds.

        write_csv_row(
            csv,
            family,
            config,
            run,
            m
        );

        if (!m.build_ok) {
            continue;
        }

        builds.push_back(m.build_s);
        pos.push_back(m.positive_ns);
        neg.push_back(m.negative_ns);
        fprs.push_back(m.fpr);
        bits.push_back(m.bits_key);
        allocated.push_back(m.allocated_bits_key);
    }

    // ----------------------------------------------
    // Validate CSV output
    // ----------------------------------------------

    csv.flush();

    if (!csv) {
        throw std::runtime_error(
            "Failed while writing ablation CSV"
        );
    }

    // ----------------------------------------------
    // Handle complete build failure
    // ----------------------------------------------

    if (builds.empty()) {
        std::cout
            << family
            << " | " << config
            << " | BUILD FAILED\n";

        return;
    }

    // ----------------------------------------------
    // Calculate statistics
    // ----------------------------------------------

    const double median_fpr = median(fprs);

    const double fpr_iqr =
        percentile(fprs, 0.75) -
        percentile(fprs, 0.25);

    const double median_allocated =
        median(allocated);

    const double median_build =
        median(builds);

    const double median_positive =
        median(pos);

    const double median_negative =
        median(neg);

    const bool passed =
        all_builds_ok && total_fn == 0;

    // ----------------------------------------------
    // Print results
    // ----------------------------------------------

    std::cout
        << std::fixed
        << std::setprecision(4)

        << family
        << " | " << config

        << " | FPR=" << median_fpr
        << "% (IQR " << fpr_iqr << ")"

        << " | allocated=" << median_allocated
        << " bits/key"

        << " | build=" << median_build
        << "s"

        << " | pos=" << median_positive
        << " ns"

        << " | neg=" << median_negative
        << " ns"

        << " | FN=" << total_fn

        << " | "
        << (passed ? "PASS" : "CHECK")

        << '\n';
}

// --------------------------------------------------
// Main
// --------------------------------------------------

int main(int argc, char** argv) {
    try {
        // ------------------------------------------
        // Validate arguments
        // ------------------------------------------

        if (argc > 3) {
            throw std::invalid_argument(
                "Usage: ./ablation_experiments [synthetic|real] [n]"
            );
        }

        const std::string kind =
            argc > 1
                ? argv[1]
                : "synthetic";

        const size_t n =
            argc > 2
                ? parse_size(argv[2])
                : 100000;

        if (kind != "synthetic" && kind != "real") {
            throw std::invalid_argument(
                "Dataset must be synthetic or real"
            );
        }

        if (n == 0 || n > 500000) {
            throw std::invalid_argument(
                "Use n between 1 and 500000."
            );
        }

        // ------------------------------------------
        // Load dataset
        // ------------------------------------------

        Dataset data;

        if (kind == "synthetic") {
            data = make_synthetic(
                n,
                42
            );
        } else {
            data = load_real(n);
        }

        // ------------------------------------------
        // Prepare output directory
        // ------------------------------------------

        std::filesystem::create_directories(
            "results"
        );

        const std::string output_path =
            "results/ablation_" +
            kind + "_" +
            std::to_string(n) +
            ".csv";

        std::ofstream csv(output_path);

        if (!csv) {
            throw std::runtime_error(
                "Cannot create results CSV file"
            );
        }

        // ------------------------------------------
        // CSV header
        // ------------------------------------------

        csv
            << "filter,configuration,run,"
            << "build_seconds,fpr_percent,false_negatives,"
            << "positive_lookup_ns,negative_lookup_ns,"
            << "logical_bits_per_key,"
            << "allocated_bits_per_key,status\n";

        if (!csv) {
            throw std::runtime_error(
                "Failed to write CSV header"
            );
        }

        // ------------------------------------------
        // Experiment information
        // ------------------------------------------

        std::cout
            << "Ablation experiments"
            << " | dataset=" << kind
            << " | n=" << n
            << " | 1 warm-up + "
            << MEASURED_RUNS
            << " measured runs per configuration"
            << " | lookup repetitions="
            << LOOKUP_REPETITIONS
            << "\n\n";

        // ------------------------------------------
        // Bloom: vary bits/key only
        // ------------------------------------------

        for (double bpk : {8.0, 10.0, 12.0, 14.0}) {
            benchmark_config(
                "Bloom",
                "bits_per_key=" + std::to_string(bpk),
                data,

                [=]() {
                    return Bloom(n, bpk);
                },

                [](auto& f, const auto& keys) {
                    for (uint64_t x : keys) {
                        f.add(x);
                    }

                    return true;
                },

                csv
            );
        }

        // ------------------------------------------
        // Cuckoo: vary fingerprint width
        // at fixed load factor
        // ------------------------------------------

        for (int fp : {8, 10, 12, 14}) {
            benchmark_config(
                "Cuckoo",
                "fp_bits=" + std::to_string(fp) +
                ";load=0.94",

                data,

                [=]() {
                    return Cuckoo(n, fp, 0.94);
                },

                [](auto& f, const auto& keys) {
                    for (uint64_t x : keys) {
                        if (!f.add(x)) {
                            return false;
                        }
                    }

                    return true;
                },

                csv
            );
        }

        // ------------------------------------------
        // Cuckoo: vary maximum load
        // at fixed fingerprint width
        // ------------------------------------------

        for (double load : {0.90, 0.94, 0.96}) {
            benchmark_config(
                "Cuckoo",
                "fp_bits=12;load=" +
                std::to_string(load),

                data,

                [=]() {
                    return Cuckoo(n, 12, load);
                },

                [](auto& f, const auto& keys) {
                    for (uint64_t x : keys) {
                        if (!f.add(x)) {
                            return false;
                        }
                    }

                    return true;
                },

                csv
            );
        }

        // ------------------------------------------
        // Ribbon: vary fingerprint width
        // at fixed overhead
        // ------------------------------------------

        for (int r : {6, 8, 10, 12}) {
            benchmark_config(
                "Ribbon",
                "r_bits=" + std::to_string(r) +
                ";overhead=0.08",

                data,

                [=]() {
                    return Ribbon(r, 0.08);
                },

                [](auto& f, const auto& keys) {
                    return f.build(keys);
                },

                csv
            );
        }

        // ------------------------------------------
        // Ribbon: vary overhead
        // at fixed fingerprint width
        // ------------------------------------------

        for (
            double overhead :
            {0.04, 0.08, 0.12, 0.16}
        ) {
            benchmark_config(
                "Ribbon",
                "r_bits=8;overhead=" +
                std::to_string(overhead),

                data,

                [=]() {
                    return Ribbon(8, overhead);
                },

                [](auto& f, const auto& keys) {
                    return f.build(keys);
                },

                csv
            );
        }

        // ------------------------------------------
        // Xor8: fixed reference baseline
        // ------------------------------------------

        benchmark_config(
            "Xor8",
            "fixed_8_bit_fingerprint",

            data,

            []() {
                return Xor8();
            },

            [](auto& f, const auto& keys) {
                return f.build(keys);
            },

            csv
        );

        // ------------------------------------------
        // Finalize CSV
        // ------------------------------------------

        csv.flush();

        if (!csv) {
            throw std::runtime_error(
                "Failed while writing final CSV output"
            );
        }

        csv.close();

        if (csv.fail()) {
            throw std::runtime_error(
                "Failed to close CSV output file"
            );
        }

        // ------------------------------------------
        // Final report
        // ------------------------------------------

        std::cout
            << "\nSaved raw repetitions to "
            << output_path
            << '\n';

        return 0;

    } catch (const std::exception& e) {
        std::cerr
            << "Error: "
            << e.what()
            << '\n';

        return 1;
    }
}