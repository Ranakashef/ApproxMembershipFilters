#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "filters.h"

using Clock = std::chrono::steady_clock;

static volatile size_t g_sink = 0;

// ------------------------------------------------------------
// Dataset

struct Dataset {
    std::vector<uint64_t> positive;
    std::vector<uint64_t> negative;
};

// ------------------------------------------------------------
// Timing utilities

static double elapsed_seconds(
    Clock::time_point begin,
    Clock::time_point end
) {
    return std::chrono::duration<double>(
        end - begin
    ).count();
}

static double percentile(
    std::vector<double> values,
    double p
) {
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

// ------------------------------------------------------------
// Synthetic dataset

static Dataset generate_data(
    size_t n,
    uint64_t seed
) {
    Dataset data;

    data.positive.reserve(n);
    data.negative.reserve(n);

    std::mt19937_64 rng(seed);

    std::unordered_set<uint64_t> used;
    used.reserve(n * 2);

    while (data.positive.size() < n) {
        uint64_t key = rng();

        if (used.insert(key).second) {
            data.positive.push_back(key);
        }
    }

    while (data.negative.size() < n) {
        uint64_t key = rng();

        if (used.insert(key).second) {
            data.negative.push_back(key);
        }
    }

    return data;
}

// ------------------------------------------------------------
// Real-world dataset: Tranco

static uint64_t hash_domain(
    const std::string& domain
) {
    uint64_t hash = 14695981039346656037ULL;

    for (unsigned char c : domain) {
        hash ^= c;
        hash *= 1099511628211ULL;
    }

    return flt::mix64(hash);
}

static Dataset load_real_data(
    size_t n,
    uint64_t seed
) {
    const std::string path = "datasets/top-1m.csv";

    std::ifstream file(path);

    if (!file.is_open()) {
        throw std::runtime_error(
            "Cannot open dataset: " + path
        );
    }

    std::vector<uint64_t> domains;
    std::unordered_set<uint64_t> unique_keys;

    std::string line;

    while (std::getline(file, line)) {
        const size_t comma = line.find(',');

        if (comma == std::string::npos) {
            continue;
        }

        std::string domain = line.substr(comma + 1);

        while (
            !domain.empty() &&
            std::isspace(
                static_cast<unsigned char>(domain.back())
            )
        ) {
            domain.pop_back();
        }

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

        for (char& c : domain) {
            c = static_cast<char>(
                std::tolower(static_cast<unsigned char>(c))
            );
        }

        if (domain.empty()) continue;

        uint64_t key = hash_domain(domain);

        if (unique_keys.insert(key).second) {
            domains.push_back(key);
        }
    }

    if (n > domains.size() / 2) {
        throw std::runtime_error(
            "Not enough unique domains."
        );
    }

    std::mt19937_64 rng(seed);

    std::shuffle(
        domains.begin(),
        domains.end(),
        rng
    );

    Dataset data;

    data.positive.assign(
        domains.begin(),
        domains.begin() + n
    );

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
        throw std::runtime_error(
            "Cannot measure lookup on an empty dataset."
        );
    }

    size_t hits = 0;

    const auto begin = Clock::now();

    for (uint64_t key : keys) {
        hits += static_cast<size_t>(
            contains(key)
        );
    }

    const auto end = Clock::now();

    g_sink = static_cast<size_t>(g_sink) + hits;

    return elapsed_seconds(begin, end)
         * 1e9
         / static_cast<double>(keys.size());
}

// ------------------------------------------------------------
// Filter runner

struct FilterRunner {
    std::string name;

    std::function<bool(double&)> build;

    std::function<bool(uint64_t)> contains;

    std::function<uint64_t()> logical_bits;

    std::function<uint64_t()> allocated_bits;

    double theoretical_fpr = 0.0;

    std::vector<double> build_times;
    std::vector<double> negative_times;
    std::vector<double> positive_times;
    std::vector<double> fpr_values;
};

// ------------------------------------------------------------
// Create all filters

static std::vector<FilterRunner> create_filters(
    size_t n,
    const Dataset& data
) {
    std::vector<FilterRunner> filters;

    // --------------------------------------------------------
    // Bloom: 10 bits/key

    {
        auto filter = std::make_shared<
            std::shared_ptr<flt::Bloom>
        >();

        FilterRunner runner;

        runner.name = "Bloom";

        runner.build = [filter, n, &data](
            double& build_time
        ) {
            const auto begin = Clock::now();

            *filter = std::make_shared<flt::Bloom>(
                n,
                10.0
            );

            for (uint64_t key : data.positive) {
                (*filter)->add(key);
            }

            const auto end = Clock::now();

            build_time = elapsed_seconds(begin, end);

            return true;
        };

        runner.contains = [filter](uint64_t key) {
            return (*filter)->contains(key);
        };

        runner.logical_bits = [filter]() {
            return (*filter)->size_bits();
        };

        runner.allocated_bits = [filter]() {
            return (*filter)->allocated_bits();
        };

        const double k = std::round(
            10.0 * 0.6931471805599453
        );

        const double m = std::ceil(
            static_cast<double>(n) * 10.0
        );

        runner.theoretical_fpr = std::pow(
            1.0 - std::exp(-k * n / m),
            k
        );

        filters.push_back(std::move(runner));
    }

    // --------------------------------------------------------
    // Cuckoo: 12-bit fingerprints, load factor 0.94

    {
        auto filter = std::make_shared<
            std::shared_ptr<flt::Cuckoo>
        >();

        FilterRunner runner;

        runner.name = "Cuckoo";

        runner.build = [filter, n, &data](
            double& build_time
        ) {
            const auto begin = Clock::now();

            *filter = std::make_shared<flt::Cuckoo>(
                n,
                12,
                0.94
            );

            size_t failures = 0;

            for (uint64_t key : data.positive) {
                if (!(*filter)->add(key)) {
                    ++failures;
                }
            }

            const auto end = Clock::now();

            build_time = elapsed_seconds(begin, end);

            return failures == 0;
        };

        runner.contains = [filter](uint64_t key) {
            return (*filter)->contains(key);
        };

        runner.logical_bits = [filter]() {
            return (*filter)->size_bits();
        };

        runner.allocated_bits = [filter]() {
            return (*filter)->allocated_bits();
        };

        const double buckets = std::ceil(
            static_cast<double>(n) / (4.0 * 0.94)
        );

        const double load =
            static_cast<double>(n) / (buckets * 4.0);

        const double fp_probability =
            std::pow(2.0, -12.0);

        runner.theoretical_fpr =
            1.0 - std::pow(
                1.0 - fp_probability,
                8.0 * load
            );

        filters.push_back(std::move(runner));
    }

    // --------------------------------------------------------
    // Xor8: static filter

    {
        auto filter = std::make_shared<
            std::shared_ptr<flt::Xor8>
        >();

        FilterRunner runner;

        runner.name = "Xor8";

        runner.build = [filter, &data](
            double& build_time
        ) {
            const auto begin = Clock::now();

            *filter = std::make_shared<flt::Xor8>();

            const bool success =
                (*filter)->build(data.positive);

            const auto end = Clock::now();

            build_time = elapsed_seconds(begin, end);

            return success;
        };

        runner.contains = [filter](uint64_t key) {
            return (*filter)->contains(key);
        };

        runner.logical_bits = [filter]() {
            return (*filter)->size_bits();
        };

        runner.allocated_bits = [filter]() {
            return (*filter)->allocated_bits();
        };

        runner.theoretical_fpr = 1.0 / 256.0;

        filters.push_back(std::move(runner));
    }

    // --------------------------------------------------------
    // Ribbon: r=8, overhead=0.08

    {
        auto filter = std::make_shared<
            std::shared_ptr<flt::Ribbon>
        >();

        FilterRunner runner;

        runner.name = "Ribbon";

        runner.build = [filter, &data](
            double& build_time
        ) {
            const auto begin = Clock::now();

            *filter = std::make_shared<flt::Ribbon>(
                8,
                0.08
            );

            const bool success =
                (*filter)->build(data.positive);

            const auto end = Clock::now();

            build_time = elapsed_seconds(begin, end);

            return success;
        };

        runner.contains = [filter](uint64_t key) {
            return (*filter)->contains(key);
        };

        runner.logical_bits = [filter]() {
            return (*filter)->size_bits();
        };

        runner.allocated_bits = [filter]() {
            return (*filter)->allocated_bits();
        };

        runner.theoretical_fpr = 1.0 / 256.0;

        filters.push_back(std::move(runner));
    }

    return filters;
}

// ------------------------------------------------------------
// Warm-up

static void warmup_filter(
    FilterRunner& filter,
    const Dataset& data
) {
    double build_time = 0.0;

    if (!filter.build(build_time)) {
        throw std::runtime_error(
            filter.name + " failed during warm-up."
        );
    }

    const size_t count = std::min<size_t>(
        10000,
        data.positive.size()
    );

    for (size_t i = 0; i < count; ++i) {
        filter.contains(data.positive[i]);
        filter.contains(data.negative[i]);
    }
}

// ------------------------------------------------------------
// One measured run

static void run_filter(
    FilterRunner& filter,
    const Dataset& data,
    int repetition,
    const std::string& dataset_name,
    size_t n,
    std::ofstream& runs_csv
) {
    double build_time = 0.0;

    if (!filter.build(build_time)) {
        throw std::runtime_error(
            filter.name + " build failed in run " +
            std::to_string(repetition)
        );
    }

    // Check false negatives.

    size_t false_negatives = 0;

    for (uint64_t key : data.positive) {
        if (!filter.contains(key)) {
            ++false_negatives;
        }
    }

    if (false_negatives != 0) {
        throw std::runtime_error(
            filter.name + " produced false negatives."
        );
    }

    // Count false positives separately from timing.

    size_t false_positives = 0;

    for (uint64_t key : data.negative) {
        if (filter.contains(key)) {
            ++false_positives;
        }
    }

    const double fpr =
        static_cast<double>(false_positives)
        / static_cast<double>(data.negative.size());

    // Measure lookup times.

    const double negative_ns = measure_lookup(
        data.negative,
        filter.contains
    );

    const double positive_ns = measure_lookup(
        data.positive,
        filter.contains
    );

    filter.build_times.push_back(build_time);
    filter.negative_times.push_back(negative_ns);
    filter.positive_times.push_back(positive_ns);
    filter.fpr_values.push_back(fpr * 100.0);

    // Save CSV row.

    runs_csv
        << dataset_name << ","
        << n << ","
        << filter.name << ","
        << repetition << ","
        << std::setprecision(10)
        << build_time << ","
        << negative_ns << ","
        << positive_ns << ","
        << fpr * 100.0 << ","
        << false_negatives
        << "\n";

    runs_csv.flush();

    if (!runs_csv.good()) {
        throw std::runtime_error(
            "Failed while writing runs CSV."
        );
    }

    std::printf(
        "Run %02d | %-8s | build %.5fs | "
        "FPR %.4f%% | neg %.2f ns | pos %.2f ns | PASS\n",
        repetition,
        filter.name.c_str(),
        build_time,
        fpr * 100.0,
        negative_ns,
        positive_ns
    );
}

// ------------------------------------------------------------
// Save summary

static void save_summary(
    const std::vector<FilterRunner>& filters,
    const Dataset& data,
    const std::string& dataset_name,
    size_t n,
    std::ofstream& summary_csv
) {
    for (const auto& filter : filters) {
        const double logical_bpk =
            static_cast<double>(filter.logical_bits())
            / static_cast<double>(data.positive.size());

        const double allocated_bpk =
            static_cast<double>(filter.allocated_bits())
            / static_cast<double>(data.positive.size());

        summary_csv
            << dataset_name << ","
            << n << ","
            << filter.name << ","
            << std::setprecision(10)
            << median(filter.build_times) << ","
            << iqr(filter.build_times) << ","
            << median(filter.negative_times) << ","
            << iqr(filter.negative_times) << ","
            << median(filter.positive_times) << ","
            << iqr(filter.positive_times) << ","
            << median(filter.fpr_values) << ","
            << iqr(filter.fpr_values) << ","
            << filter.theoretical_fpr * 100.0 << ","
            << logical_bpk << ","
            << allocated_bpk << ","
            << filter.build_times.size() << ","
            << "PASSED\n";

        std::printf(
            "\n%s Summary\n"
            "  Build median: %.6f s | IQR: %.6f s\n"
            "  Negative lookup: %.3f ns | IQR: %.3f ns\n"
            "  Positive lookup: %.3f ns | IQR: %.3f ns\n"
            "  FPR: %.4f%%\n"
            "  Logical bits/key: %.3f\n"
            "  Allocated bits/key: %.3f\n",
            filter.name.c_str(),
            median(filter.build_times),
            iqr(filter.build_times),
            median(filter.negative_times),
            iqr(filter.negative_times),
            median(filter.positive_times),
            iqr(filter.positive_times),
            median(filter.fpr_values),
            logical_bpk,
            allocated_bpk
        );
    }

    summary_csv.flush();

    if (!summary_csv.good()) {
        throw std::runtime_error(
            "Failed while writing summary CSV."
        );
    }
}

// ------------------------------------------------------------
// Main

int main(int argc, char* argv[]) {
    try {
        bool real_mode = false;
        size_t n = 100000;

        if (argc > 3) {
            throw std::runtime_error(
                "Too many command-line arguments."
            );
        }

        auto parse_size = [](const char* text) -> size_t {
            if (
                text == nullptr ||
                text[0] == '\0' ||
                text[0] == '-'
            ) {
                throw std::runtime_error(
                    "Invalid number of keys."
                );
            }

            char* end = nullptr;
            errno = 0;

            unsigned long long value =
                std::strtoull(text, &end, 10);

            if (
                errno == ERANGE ||
                end == text ||
                *end != '\0' ||
                value == 0 ||
                value > std::numeric_limits<size_t>::max()
            ) {
                throw std::runtime_error(
                    "Invalid number of keys."
                );
            }

            return static_cast<size_t>(value);
        };

        if (argc >= 2) {
            if (std::string(argv[1]) == "real") {
                real_mode = true;

                if (argc == 3) {
                    n = parse_size(argv[2]);
                }

                if (n > 500000) {
                    throw std::runtime_error(
                        "Real dataset supports maximum 500000 keys."
                    );
                }
            } else {
                if (argc != 2) {
                    throw std::runtime_error(
                        "Invalid command-line arguments."
                    );
                }

                n = parse_size(argv[1]);
            }
        }

        if (
            n > std::numeric_limits<size_t>::max() / 2
        ) {
            throw std::runtime_error(
                "Requested dataset size is too large."
            );
        }

        constexpr int repetitions = 15;
        constexpr uint64_t data_seed = 42;
        constexpr uint64_t order_seed = 2026;

        const std::string dataset_name =
            real_mode ? "real" : "synthetic";

        std::filesystem::create_directories("results");

        const std::string runs_path =
            "results/paired_runs_" + dataset_name +
            "_" + std::to_string(n) + ".csv";

        const std::string summary_path =
            "results/paired_summary_" + dataset_name +
            "_" + std::to_string(n) + ".csv";

        std::ofstream runs_csv(runs_path);
        std::ofstream summary_csv(summary_path);

        if (!runs_csv.is_open() || !summary_csv.is_open()) {
            throw std::runtime_error(
                "Cannot create output CSV files."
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

        std::printf(
            "Paired Approximate Membership Filters Benchmark\n"
            "Dataset: %s\n"
            "Keys: %zu\n"
            "Repetitions: %d\n"
            "Data seed: %llu\n"
            "Order seed: %llu\n\n",
            real_mode ? "Tranco Real-world Domains" : "Synthetic",
            n,
            repetitions,
            static_cast<unsigned long long>(data_seed),
            static_cast<unsigned long long>(order_seed)
        );

        Dataset data = real_mode
            ? load_real_data(n, data_seed)
            : generate_data(n, data_seed);

        if (
            data.positive.empty() ||
            data.negative.empty() ||
            data.positive.size() != data.negative.size()
        ) {
            throw std::runtime_error(
                "Invalid dataset: positive and negative keys "
                "must be non-empty and have equal sizes."
            );
        }

        std::printf(
            "Positive keys: %zu | Negative keys: %zu\n\n",
            data.positive.size(),
            data.negative.size()
        );

        auto filters = create_filters(n, data);

        // Warm-up each filter once before measured runs.

        std::printf("WARM-UP\n");

        for (auto& filter : filters) {
            warmup_filter(filter, data);

            std::printf(
                "  %s warm-up completed.\n",
                filter.name.c_str()
            );
        }

        // Randomized filter order within each repetition.

        std::mt19937_64 order_rng(order_seed);

        std::vector<size_t> order(filters.size());

        for (size_t i = 0; i < filters.size(); ++i) {
            order[i] = i;
        }

        std::printf("\nMEASURED RUNS\n");

        for (int rep = 1; rep <= repetitions; ++rep) {
            std::shuffle(
                order.begin(),
                order.end(),
                order_rng
            );

            std::printf("\n--- Repetition %d ---\n", rep);

            for (size_t index : order) {
                run_filter(
                    filters[index],
                    data,
                    rep,
                    dataset_name,
                    n,
                    runs_csv
                );
            }
        }

        // Save summaries.

        save_summary(
            filters,
            data,
            dataset_name,
            n,
            summary_csv
        );

        std::printf(
            "\n========================================\n"
            "OVERALL RESULT: ALL FILTERS PASSED\n"
            "========================================\n"
            "Runs CSV: %s\n"
            "Summary CSV: %s\n",
            runs_path.c_str(),
            summary_path.c_str()
        );

        return 0;
    }
    catch (const std::exception& ex) {
        std::fprintf(
            stderr,
            "\nERROR: %s\n",
            ex.what()
        );

        return 2;
    }
}