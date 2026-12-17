#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "filters.h"

using Clock = std::chrono::steady_clock;

static volatile size_t g_sink = 0;

// ------------------------------------------------------------
// Timing utilities

static double elapsed_seconds(
    Clock::time_point begin,
    Clock::time_point end
) {
    return std::chrono::duration<double>(end - begin).count();
}

static double percentile(std::vector<double> values, double p) {
    if (values.empty()) return 0.0;

    std::sort(values.begin(), values.end());

    const double index =
        p * static_cast<double>(values.size() - 1);

    const size_t low = static_cast<size_t>(index);

    const size_t high =
        std::min(low + 1, values.size() - 1);

    const double fraction =
        index - static_cast<double>(low);

    return values[low] * (1.0 - fraction)
         + values[high] * fraction;
}

static double median(const std::vector<double>& values) {
    return percentile(values, 0.50);
}

static double iqr(const std::vector<double>& values) {
    return percentile(values, 0.75)
         - percentile(values, 0.25);
}

static void print_stat(
    const char* label,
    const std::vector<double>& values,
    const char* unit
) {
    std::printf(
        "  %-22s median = %10.3f %s | IQR = %10.3f %s\n",
        label,
        median(values),
        unit,
        iqr(values),
        unit
    );
}

// ------------------------------------------------------------
// Dataset structure

struct Dataset {
    std::vector<uint64_t> positive;
    std::vector<uint64_t> negative;
};

// ------------------------------------------------------------
// Synthetic data generation

static Dataset generate_data(size_t n, uint64_t seed) {
    Dataset data;

    data.positive.reserve(n);
    data.negative.reserve(n);

    std::mt19937_64 rng(seed);

    std::unordered_set<uint64_t> used;

    if (n <= std::numeric_limits<size_t>::max() / 2) {
        used.reserve(n * 2);
    }

    while (data.positive.size() < n) {
        const uint64_t key = rng();

        if (used.insert(key).second) {
            data.positive.push_back(key);
        }
    }

    while (data.negative.size() < n) {
        const uint64_t key = rng();

        if (used.insert(key).second) {
            data.negative.push_back(key);
        }
    }

    return data;
}

// ------------------------------------------------------------
// Real-world data: Tranco domains

static uint64_t hash_domain(const std::string& domain) {
    uint64_t hash = 14695981039346656037ULL;

    for (unsigned char c : domain) {
        hash ^= c;
        hash *= 1099511628211ULL;
    }

    return flt::mix64(hash);
}

static Dataset load_real_data(size_t n, uint64_t seed) {
    const std::string path = "datasets/top-1m.csv";

    std::ifstream file(path);

    if (!file.is_open()) {
        throw std::runtime_error(
            "Cannot open dataset file: " + path
        );
    }

    std::vector<uint64_t> domains;

    std::unordered_set<uint64_t> unique_keys;

    std::string line;

    while (std::getline(file, line)) {

        // CSV format: rank,domain
        const size_t comma = line.find(',');

        if (comma == std::string::npos) {
            continue;
        }

        std::string domain = line.substr(comma + 1);

        // Remove trailing whitespace.
        while (
            !domain.empty() &&
            std::isspace(
                static_cast<unsigned char>(domain.back())
            )
        ) {
            domain.pop_back();
        }

        // Remove leading whitespace.
        size_t start = 0;

        while (
            start < domain.size() &&
            std::isspace(
                static_cast<unsigned char>(domain[start])
            )
        ) {
            ++start;
        }

        domain = domain.substr(start);

        // Normalize domain to lowercase.
        for (char& c : domain) {
            c = static_cast<char>(
                std::tolower(static_cast<unsigned char>(c))
            );
        }

        if (domain.empty()) {
            continue;
        }

        const uint64_t key = hash_domain(domain);

        if (!unique_keys.insert(key).second) {
            continue;
        }

        domains.push_back(key);
    }

    file.close();

    if (n > domains.size() / 2) {
        throw std::runtime_error(
            "Not enough unique domains. "
            "Need at least 2 * number_of_keys."
        );
    }

    // Deterministic shuffle.
    std::mt19937_64 rng(seed);

    std::shuffle(
        domains.begin(),
        domains.end(),
        rng
    );

    Dataset data;

    // First n domains: positive keys.
    data.positive.assign(
        domains.begin(),
        domains.begin() + n
    );

    // Next n domains: negative keys.
    data.negative.assign(
        domains.begin() + n,
        domains.begin() + 2 * n
    );

    return data;
}

// ------------------------------------------------------------
// Lookup measurement

template <class Contains>
static double measure_lookup(
    const std::vector<uint64_t>& keys,
    Contains contains
) {
    if (keys.empty()) {
        return 0.0;
    }

    size_t hits = 0;

    const auto begin = Clock::now();

    for (uint64_t key : keys) {
        hits += static_cast<size_t>(contains(key));
    }

    const auto end = Clock::now();

    g_sink = hits;

    return elapsed_seconds(begin, end)
         * 1e9
         / static_cast<double>(keys.size());
}

// ------------------------------------------------------------
// Benchmark one filter

template <
    class Build,
    class Contains,
    class LogicalBits,
    class AllocatedBits
>
static bool benchmark_filter(
    const char* name,
    Build build,
    Contains contains,
    LogicalBits logical_bits,
    AllocatedBits allocated_bits,
    double theoretical_fpr,
    const Dataset& data,
    int repetitions,
    const std::string& dataset_name,
    size_t n,
    std::ofstream& runs_csv,
    std::ofstream& summary_csv
) {
    if (
        data.positive.empty() ||
        data.negative.empty() ||
        repetitions <= 0
    ) {
        std::printf(
            "Invalid benchmark input: empty dataset or invalid repetitions.\n"
        );

        return false;
    }

    std::vector<double> build_times;
    std::vector<double> negative_times;
    std::vector<double> positive_times;
    std::vector<double> fpr_values;

    build_times.reserve(repetitions);
    negative_times.reserve(repetitions);
    positive_times.reserve(repetitions);
    fpr_values.reserve(repetitions);

    std::printf(
        "\n==================================================\n"
        "%s\n"
        "==================================================\n",
        name
    );

    // Warm-up.
    double warmup_build_time = 0.0;

    if (!build(warmup_build_time)) {
        std::printf(
            "BUILD FAILED during warm-up; "
            "this filter will be skipped.\n"
        );

        return false;
    }

    const size_t warmup_size =
        std::min<size_t>(10000, data.positive.size());

    for (size_t i = 0; i < warmup_size; ++i) {

        g_sink =
            static_cast<size_t>(g_sink)
            + static_cast<size_t>(
                contains(data.positive[i])
            );

        g_sink =
            static_cast<size_t>(g_sink)
            + static_cast<size_t>(
                contains(data.negative[i])
            );
    }

    bool all_correct = true;

    // Repeated benchmark runs.
    for (int rep = 0; rep < repetitions; ++rep) {

        double build_time = 0.0;

        if (!build(build_time)) {
            std::printf(
                "Run %d: BUILD FAILED; repetition excluded.\n",
                rep + 1
            );

            all_correct = false;
            continue;
        }

        // Check false negatives.
        size_t false_negatives = 0;

        for (uint64_t key : data.positive) {
            if (!contains(key)) {
                ++false_negatives;
            }
        }

        // Count false positives outside the timed lookup.
        size_t false_positives = 0;

        for (uint64_t key : data.negative) {
            if (contains(key)) {
                ++false_positives;
            }
        }

        // Measure negative lookups without extra counting overhead.
        const double negative_ns =
            measure_lookup(data.negative, contains);

        // Measure positive lookups.
        const double positive_ns =
            measure_lookup(data.positive, contains);

        // Calculate false positive rate.
        const double fpr =
            static_cast<double>(false_positives)
            / static_cast<double>(data.negative.size());

        build_times.push_back(build_time);
        negative_times.push_back(negative_ns);
        positive_times.push_back(positive_ns);
        fpr_values.push_back(fpr * 100.0);

        const bool correct = (false_negatives == 0);

        if (!correct) {
            all_correct = false;
        }

        // Save individual run to CSV.
        runs_csv
            << dataset_name << ","
            << n << ","
            << name << ","
            << rep + 1 << ","
            << std::setprecision(10)
            << build_time << ","
            << negative_ns << ","
            << positive_ns << ","
            << fpr * 100.0 << ","
            << false_negatives << "\n";

        runs_csv.flush();

        std::printf(
            "Run %d: build=%.4fs | FPR=%.4f%% | "
            "false_neg=%zu | neg=%.2f ns | "
            "pos=%.2f ns | %s\n",
            rep + 1,
            build_time,
            fpr * 100.0,
            false_negatives,
            negative_ns,
            positive_ns,
            correct ? "OK" : "FAIL"
        );
    }

    if (build_times.empty()) {
        std::printf(
            "No successful benchmark repetitions.\n"
        );

        return false;
    }

    const bool all_runs_completed =
        build_times.size() == static_cast<size_t>(repetitions);

    const bool final_correctness =
        all_correct && all_runs_completed;

    // Memory per key.
    const double logical_bpk =
        static_cast<double>(logical_bits())
        / static_cast<double>(data.positive.size());

    const double allocated_bpk =
        static_cast<double>(allocated_bits())
        / static_cast<double>(data.positive.size());

    // Save summary to CSV.
    summary_csv
        << dataset_name << ","
        << n << ","
        << name << ","
        << std::setprecision(10)
        << median(build_times) << ","
        << iqr(build_times) << ","
        << median(negative_times) << ","
        << iqr(negative_times) << ","
        << median(positive_times) << ","
        << iqr(positive_times) << ","
        << median(fpr_values) << ","
        << iqr(fpr_values) << ","
        << theoretical_fpr * 100.0 << ","
        << logical_bpk << ","
        << allocated_bpk << ","
        << build_times.size() << ","
        << (final_correctness ? "PASSED" : "FAILED")
        << "\n";

    summary_csv.flush();

    // Print summary.
    std::printf(
        "\nSummary (%zu successful runs):\n",
        build_times.size()
    );

    std::printf(
        "  Logical bits/key:       %.3f\n",
        logical_bpk
    );

    std::printf(
        "  Allocated payload bits/key: %.3f\n",
        allocated_bpk
    );

    print_stat("Build time", build_times, "seconds");
    print_stat("Negative lookup", negative_times, "ns");
    print_stat("Positive lookup", positive_times, "ns");
    print_stat("FPR", fpr_values, "%");

    std::printf(
        "  Theoretical FPR:        %.4f%%\n",
        theoretical_fpr * 100.0
    );

    std::printf(
        "  Correctness:            %s\n",
        final_correctness ? "PASSED" : "FAILED"
    );

    return final_correctness;
}

// ------------------------------------------------------------
// Command-line arguments

static bool parse_arguments(
    int argc,
    char* argv[],
    bool& real_mode,
    size_t& n
) {
    real_mode = false;
    n = 1000000;

    // Default: synthetic dataset.
    if (argc == 1) {
        return true;
    }

    // Real-world mode.
    if (std::string(argv[1]) == "real") {

        real_mode = true;

        if (argc == 2) {
            n = 100000;
            return true;
        }

        if (argc != 3) {
            return false;
        }

        char* end = nullptr;

        const unsigned long long value =
            std::strtoull(argv[2], &end, 10);

        if (
            end == argv[2] ||
            *end != '\0' ||
            value == 0 ||
            value > std::numeric_limits<size_t>::max()
        ) {
            return false;
        }

        n = static_cast<size_t>(value);

        // Tranco has 1 million domains.
        // Half positive and half negative.
        return n <= 500000;
    }

    // Synthetic mode with a custom size.
    if (argc != 2 || argv[1][0] == '-') {
        return false;
    }

    char* end = nullptr;

    const unsigned long long value =
        std::strtoull(argv[1], &end, 10);

    if (
        end == argv[1] ||
        *end != '\0' ||
        value == 0 ||
        value > std::numeric_limits<size_t>::max()
    ) {
        return false;
    }

    n = static_cast<size_t>(value);

    return true;
}

// ------------------------------------------------------------
// Main

int main(int argc, char* argv[]) {

    size_t n = 1000000;

    bool real_mode = false;

    if (!parse_arguments(argc, argv, real_mode, n)) {

        std::fprintf(
            stderr,
            "Usage:\n"
            "  %s [number_of_keys]\n"
            "  %s real [number_of_keys (max 500000)]\n",
            argv[0],
            argv[0]
        );

        return 1;
    }

    constexpr int repetitions = 15;
    constexpr uint64_t seed = 42;

    std::printf(
        "Approximate Membership Filters Benchmark\n"
    );

    std::printf(
        "Dataset: %s\n",
        real_mode
            ? "Tranco Real-world Domains"
            : "Synthetic"
    );

    std::printf(
        "Number of keys: %zu\n"
        "Repetitions: %d\n"
        "Random seed: %llu\n",
        n,
        repetitions,
        static_cast<unsigned long long>(seed)
    );

    std::printf(
        "Build recommendation: compile with -O3 -std=c++17\n"
    );

    try {

        // ----------------------------------------------------
        // Create results directory and CSV files.

        std::filesystem::create_directories("results");

        const std::string dataset_name =
            real_mode ? "real" : "synthetic";

        const std::string runs_path =
            "results/runs_" + dataset_name +
            "_" + std::to_string(n) + ".csv";

        const std::string summary_path =
            "results/summary_" + dataset_name +
            "_" + std::to_string(n) + ".csv";

        std::ofstream runs_csv(runs_path);
        std::ofstream summary_csv(summary_path);

        if (!runs_csv.is_open() || !summary_csv.is_open()) {
            throw std::runtime_error(
                "Cannot create CSV result files."
            );
        }

        runs_csv
            << "Dataset,Keys,Filter,Run,BuildTimeSeconds,"
            << "NegativeLookupNs,PositiveLookupNs,"
            << "FPRPercent,FalseNegatives\n";

        summary_csv
            << "Dataset,Keys,Filter,"
            << "BuildMedian,BuildIQR,"
            << "NegativeMedian,NegativeIQR,"
            << "PositiveMedian,PositiveIQR,"
            << "FPRMedian,FPR_IQR,TheoreticalFPR,"
            << "LogicalBitsPerKey,AllocatedBitsPerKey,"
            << "SuccessfulRuns,Correctness\n";

        // ----------------------------------------------------
        // Select dataset.

        Dataset data = real_mode
            ? load_real_data(n, seed)
            : generate_data(n, seed);

        std::printf(
            "Positive keys: %zu | Negative keys: %zu\n",
            data.positive.size(),
            data.negative.size()
        );

        bool all_ok = true;

        // ----------------------------------------------------
        // Bloom: 10 bits/key.

        {
            std::unique_ptr<flt::Bloom> filter;

            auto build = [&](double& build_time) {

                const auto begin = Clock::now();

                filter =
                    std::make_unique<flt::Bloom>(n, 10.0);

                for (uint64_t key : data.positive) {
                    filter->add(key);
                }

                const auto end = Clock::now();

                build_time =
                    elapsed_seconds(begin, end);

                return true;
            };

            auto contains = [&](uint64_t key) {
                return filter->contains(key);
            };

            auto logical_bits = [&]() {
                return filter->size_bits();
            };

            auto allocated_bits = [&]() {
                return filter->allocated_bits();
            };

            const double k =
                std::round(10.0 * 0.6931471805599453);

            const double m =
                std::ceil(static_cast<double>(n) * 10.0);

            const double theory =
                std::pow(
                    1.0 - std::exp(-k * n / m),
                    k
                );

            all_ok &= benchmark_filter(
                "Bloom",
                build,
                contains,
                logical_bits,
                allocated_bits,
                theory,
                data,
                repetitions,
                dataset_name,
                n,
                runs_csv,
                summary_csv
            );
        }

        // ----------------------------------------------------
        // Cuckoo: 12-bit fingerprints, 4 slots/bucket.

        {
            std::unique_ptr<flt::Cuckoo> filter;

            size_t failed_inserts = 0;

            auto build = [&](double& build_time) {

                const auto begin = Clock::now();

                filter =
                    std::make_unique<flt::Cuckoo>(
                        n,
                        12,
                        0.94
                    );

                failed_inserts = 0;

                for (uint64_t key : data.positive) {

                    if (!filter->add(key)) {
                        ++failed_inserts;
                    }
                }

                const auto end = Clock::now();

                build_time =
                    elapsed_seconds(begin, end);

                if (failed_inserts != 0) {

                    std::printf(
                        "  Cuckoo insertion failures: %zu\n",
                        failed_inserts
                    );

                    return false;
                }

                return true;
            };

            auto contains = [&](uint64_t key) {
                return filter->contains(key);
            };

            auto logical_bits = [&]() {
                return filter->size_bits();
            };

            auto allocated_bits = [&]() {
                return filter->allocated_bits();
            };

            const double buckets =
                std::ceil(
                    static_cast<double>(n) / (4.0 * 0.94)
                );

            const double load =
                static_cast<double>(n) / (buckets * 4.0);

            const double fp_probability =
                std::pow(2.0, -12.0);

            const double theory =
                1.0 - std::pow(
                    1.0 - fp_probability,
                    2.0 * 4.0 * load
                );

            all_ok &= benchmark_filter(
                "Cuckoo",
                build,
                contains,
                logical_bits,
                allocated_bits,
                theory,
                data,
                repetitions,
                dataset_name,
                n,
                runs_csv,
                summary_csv
            );
        }

        // ----------------------------------------------------
        // Xor8: static filter.

        {
            flt::Xor8 filter;

            auto build = [&](double& build_time) {

                const auto begin = Clock::now();

                const bool success =
                    filter.build(data.positive);

                const auto end = Clock::now();

                build_time =
                    elapsed_seconds(begin, end);

                return success;
            };

            auto contains = [&](uint64_t key) {
                return filter.contains(key);
            };

            auto logical_bits = [&]() {
                return filter.size_bits();
            };

            auto allocated_bits = [&]() {
                return filter.allocated_bits();
            };

            const double theory = 1.0 / 256.0;

            all_ok &= benchmark_filter(
                "Xor8",
                build,
                contains,
                logical_bits,
                allocated_bits,
                theory,
                data,
                repetitions,
                dataset_name,
                n,
                runs_csv,
                summary_csv
            );
        }

        // ----------------------------------------------------
        // Ribbon: r=8 bits and 8% initial overhead.

        {
            flt::Ribbon filter(8, 0.08);

            auto build = [&](double& build_time) {

                const auto begin = Clock::now();

                const bool success =
                    filter.build(data.positive);

                const auto end = Clock::now();

                build_time =
                    elapsed_seconds(begin, end);

                return success;
            };

            auto contains = [&](uint64_t key) {
                return filter.contains(key);
            };

            auto logical_bits = [&]() {
                return filter.size_bits();
            };

            auto allocated_bits = [&]() {
                return filter.allocated_bits();
            };

            const double theory = 1.0 / 256.0;

            all_ok &= benchmark_filter(
                "Ribbon",
                build,
                contains,
                logical_bits,
                allocated_bits,
                theory,
                data,
                repetitions,
                dataset_name,
                n,
                runs_csv,
                summary_csv
            );
        }

        // ----------------------------------------------------
        // Final result.

        std::printf(
            "\n==================================================\n"
        );

        std::printf(
            "OVERALL RESULT: %s\n",
            all_ok
                ? "ALL FILTERS PASSED"
                : "ONE OR MORE FILTERS FAILED"
        );

        std::printf(
            "==================================================\n"
        );

        std::printf(
            "Results saved to:\n%s\n%s\n",
            runs_path.c_str(),
            summary_path.c_str()
        );

        return all_ok ? 0 : 2;

    } catch (const std::exception& ex) {

        std::fprintf(
            stderr,
            "Fatal error: %s\n",
            ex.what()
        );

        return 3;
    }
}