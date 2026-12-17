#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

#include "filters.h"
#include "bloom_filter.hpp"

using Clock = std::chrono::steady_clock;

constexpr int REPETITIONS = 5;
constexpr uint64_t SEED = 42;
constexpr double BITS_PER_KEY = 10.0;
constexpr uint16_t NUM_HASHES = 7;

volatile size_t g_sink = 0;

// ------------------------------------------------------------
// Dataset

struct Dataset {
    std::vector<uint64_t> positive;
    std::vector<uint64_t> negative;
};

// ------------------------------------------------------------
// Argument parsing

static size_t parse_size(const char* text) {
    if (text == nullptr || text[0] == '\0' || text[0] == '-') {
        throw std::runtime_error("Invalid number of keys.");
    }

    errno = 0;
    char* end = nullptr;

    unsigned long long value = std::strtoull(text, &end, 10);

    if (errno == ERANGE ||
        end == text ||
        *end != '\0' ||
        value == 0 ||
        value > std::numeric_limits<size_t>::max()) {
        throw std::runtime_error("Invalid number of keys.");
    }

    return static_cast<size_t>(value);
}

// ------------------------------------------------------------
// Synthetic dataset

static Dataset generate_data(size_t n, uint64_t seed) {
    if (n == 0 ||
        n > std::numeric_limits<size_t>::max() / 2) {
        throw std::runtime_error("Invalid synthetic dataset size.");
    }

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
// Real dataset: Tranco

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
            "Cannot open dataset: " + path
        );
    }

    if (n == 0 ||
        n > std::numeric_limits<size_t>::max() / 2) {
        throw std::runtime_error("Invalid real dataset size.");
    }

    std::vector<uint64_t> domains;
    std::unordered_set<uint64_t> unique_keys;

    std::string line;

    while (std::getline(file, line)) {
        size_t comma = line.find(',');

        if (comma == std::string::npos) {
            continue;
        }

        std::string domain = line.substr(comma + 1);

        while (!domain.empty() &&
               std::isspace(
                   static_cast<unsigned char>(domain.back())
               )) {
            domain.pop_back();
        }

        size_t start = 0;

        while (start < domain.size() &&
               std::isspace(
                   static_cast<unsigned char>(domain[start])
               )) {
            ++start;
        }

        domain = domain.substr(start);

        for (char& c : domain) {
            c = static_cast<char>(
                std::tolower(static_cast<unsigned char>(c))
            );
        }

        if (domain.empty()) {
            continue;
        }

        uint64_t key = hash_domain(domain);

        if (unique_keys.insert(key).second) {
            domains.push_back(key);
        }
    }

    file.close();

    if (n > domains.size() / 2) {
        throw std::runtime_error(
            "Not enough unique domains for requested dataset size."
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
// Statistics

static double median(std::vector<double> values) {
    if (values.empty()) {
        return 0.0;
    }

    std::sort(values.begin(), values.end());

    size_t n = values.size();

    if (n % 2 == 1) {
        return values[n / 2];
    }

    return (values[n / 2 - 1] + values[n / 2]) / 2.0;
}

static double percentile(
    std::vector<double> values,
    double p
) {
    if (values.empty()) {
        return 0.0;
    }

    std::sort(values.begin(), values.end());

    double index = p * (values.size() - 1);

    size_t low = static_cast<size_t>(index);
    size_t high = std::min(low + 1, values.size() - 1);

    double fraction = index - low;

    return values[low] * (1.0 - fraction)
         + values[high] * fraction;
}

static double iqr(const std::vector<double>& values) {
    return percentile(values, 0.75)
         - percentile(values, 0.25);
}

// ------------------------------------------------------------
// Lookup measurement

template <typename Contains>
static double measure_lookup(
    const std::vector<uint64_t>& keys,
    Contains contains
) {
    if (keys.empty()) {
        return 0.0;
    }

    size_t hits = 0;

    auto begin = Clock::now();

    for (uint64_t key : keys) {
        hits += static_cast<size_t>(contains(key));
    }

    auto end = Clock::now();

    // Keep the result observable outside the timed region.
    g_sink = hits;

    double seconds =
        std::chrono::duration<double>(end - begin).count();

    return seconds * 1e9 / keys.size();
}

// ------------------------------------------------------------
// Benchmark one Bloom implementation

template <typename Build, typename Contains, typename Bits>
static void benchmark(
    const std::string& name,
    Build build,
    Contains contains,
    Bits bits,
    const Dataset& data,
    const std::string& dataset_name,
    size_t n,
    std::ofstream& runs_csv,
    std::ofstream& summary_csv
) {
    if (n == 0 ||
        data.positive.empty() ||
        data.negative.empty() ||
        data.positive.size() != data.negative.size()) {
        throw std::runtime_error(
            "Invalid dataset passed to benchmark."
        );
    }

    std::vector<double> build_times;
    std::vector<double> negative_times;
    std::vector<double> positive_times;
    std::vector<double> fpr_values;

    std::cout << "\n========================================\n";
    std::cout << name << "\n";
    std::cout << "========================================\n";

    // --------------------------------------------------------
    // Warm-up build

    double warmup_time = 0.0;
    build(warmup_time);

    // Warm-up queries

    size_t warmup_size = std::min<size_t>(
        10000,
        data.positive.size()
    );

    for (size_t i = 0; i < warmup_size; ++i) {
        g_sink += static_cast<size_t>(
            contains(data.positive[i])
        );

        g_sink += static_cast<size_t>(
            contains(data.negative[i])
        );
    }

    bool all_correct = true;

    // --------------------------------------------------------
    // Repeated benchmark

    for (int rep = 0; rep < REPETITIONS; ++rep) {
        double build_time = 0.0;

        // Build

        build(build_time);

        // ----------------------------------------------------
        // Correctness test: false negatives

        size_t false_negatives = 0;

        for (uint64_t key : data.positive) {
            if (!contains(key)) {
                ++false_negatives;
            }
        }

        // ----------------------------------------------------
        // Count false positives OUTSIDE timed lookup

        size_t false_positives = 0;

        for (uint64_t key : data.negative) {
            if (contains(key)) {
                ++false_positives;
            }
        }

        // ----------------------------------------------------
        // Negative lookup measurement
        // Only contains() is measured.

        double negative_ns = measure_lookup(
            data.negative,
            contains
        );

        // ----------------------------------------------------
        // Positive lookup measurement

        double positive_ns = measure_lookup(
            data.positive,
            contains
        );

        // ----------------------------------------------------
        // FPR

        double fpr =
            static_cast<double>(false_positives)
            / data.negative.size();

        build_times.push_back(build_time);
        negative_times.push_back(negative_ns);
        positive_times.push_back(positive_ns);
        fpr_values.push_back(fpr * 100.0);

        bool correct = (false_negatives == 0);

        all_correct &= correct;

        // ----------------------------------------------------
        // Save run results

        runs_csv
            << dataset_name << ","
            << n << ","
            << name << ","
            << rep + 1 << ","
            << std::setprecision(10) << build_time << ","
            << negative_ns << ","
            << positive_ns << ","
            << fpr * 100.0 << ","
            << false_negatives << "\n";

        std::cout
            << "Run " << rep + 1
            << ": Build = " << build_time << " s"
            << " | Negative = " << negative_ns << " ns"
            << " | Positive = " << positive_ns << " ns"
            << " | FPR = " << fpr * 100.0 << "%"
            << " | False negatives = " << false_negatives
            << " | " << (correct ? "OK" : "FAILED")
            << "\n";
    }

    // --------------------------------------------------------
    // Memory

    double logical_bits_per_key =
        static_cast<double>(bits()) / n;

    // --------------------------------------------------------
    // Summary statistics

    double build_median = median(build_times);
    double negative_median = median(negative_times);
    double positive_median = median(positive_times);
    double fpr_median = median(fpr_values);

    double build_iqr = iqr(build_times);
    double negative_iqr = iqr(negative_times);
    double positive_iqr = iqr(positive_times);
    double fpr_iqr = iqr(fpr_values);

    std::cout << "\nSummary:\n";

    std::cout
        << "Build median: "
        << build_median << " s"
        << " | IQR: " << build_iqr << " s\n";

    std::cout
        << "Negative lookup median: "
        << negative_median << " ns"
        << " | IQR: " << negative_iqr << " ns\n";

    std::cout
        << "Positive lookup median: "
        << positive_median << " ns"
        << " | IQR: " << positive_iqr << " ns\n";

    std::cout
        << "FPR median: "
        << fpr_median << "%"
        << " | IQR: " << fpr_iqr << "%\n";

    std::cout
        << "Logical bits/key: "
        << logical_bits_per_key << "\n";

    std::cout
        << "Correctness: "
        << (all_correct ? "PASS" : "FAIL")
        << "\n";

    // --------------------------------------------------------
    // Save summary

    summary_csv
        << dataset_name << ","
        << n << ","
        << name << ","
        << build_median << ","
        << build_iqr << ","
        << negative_median << ","
        << negative_iqr << ","
        << positive_median << ","
        << positive_iqr << ","
        << fpr_median << ","
        << fpr_iqr << ","
        << logical_bits_per_key << ","
        << REPETITIONS << ","
        << (all_correct ? "PASS" : "FAIL")
        << "\n";
}

// ------------------------------------------------------------
// Main

int main(int argc, char* argv[]) {
    try {
        bool real_mode = false;

        size_t n = 1000000;

        if (argc > 3) {
            throw std::runtime_error(
                "Too many command-line arguments."
            );
        }

        if (argc >= 2) {
            std::string arg = argv[1];

            if (arg == "real") {
                real_mode = true;

                if (argc == 3) {
                    n = parse_size(argv[2]);
                }
            } else {
                if (argc == 3) {
                    throw std::runtime_error(
                        "Invalid arguments. Use: ./benchmark_datasketches [n] "
                        "or ./benchmark_datasketches real [n]"
                    );
                }

                n = parse_size(argv[1]);
            }
        }

        if (real_mode && n > 500000) {
            throw std::runtime_error(
                "Real dataset supports maximum 500000 keys."
            );
        }

        if (n > std::numeric_limits<size_t>::max() / 2) {
            throw std::runtime_error(
                "Requested dataset size is too large."
            );
        }

        std::string dataset_name =
            real_mode ? "real" : "synthetic";

        std::cout
            << "Apache DataSketches Bloom Benchmark\n";

        std::cout
            << "Dataset: " << dataset_name << "\n";

        std::cout
            << "Keys: " << n << "\n";

        std::cout
            << "Repetitions: " << REPETITIONS << "\n";

        std::cout
            << "Seed: " << SEED << "\n";

        std::cout
            << "Bits/key: " << BITS_PER_KEY << "\n";

        std::cout
            << "Hash functions: " << NUM_HASHES << "\n";

        // ----------------------------------------------------
        // Prepare results directory

        std::filesystem::create_directories("results");

        std::string runs_path =
            "results/datasketches_runs_"
            + dataset_name + "_"
            + std::to_string(n) + ".csv";

        std::string summary_path =
            "results/datasketches_summary_"
            + dataset_name + "_"
            + std::to_string(n) + ".csv";

        std::ofstream runs_csv(runs_path);
        std::ofstream summary_csv(summary_path);

        if (!runs_csv.is_open() || !summary_csv.is_open()) {
            throw std::runtime_error(
                "Cannot create CSV files."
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
            << "FPRMedian,FPR_IQR,"
            << "LogicalBitsPerKey,"
            << "SuccessfulRuns,Correctness\n";

        // ----------------------------------------------------
        // Load dataset

        Dataset data = real_mode
            ? load_real_data(n, SEED)
            : generate_data(n, SEED);

        std::cout
            << "Positive keys: " << data.positive.size()
            << " | Negative keys: " << data.negative.size()
            << "\n";

        // ----------------------------------------------------
        // Our Bloom Filter

        std::unique_ptr<flt::Bloom> our_filter;

        auto our_build = [&](double& build_time) {
            auto begin = Clock::now();

            our_filter = std::make_unique<flt::Bloom>(
                n,
                BITS_PER_KEY
            );

            for (uint64_t key : data.positive) {
                our_filter->add(key);
            }

            auto end = Clock::now();

            build_time =
                std::chrono::duration<double>(
                    end - begin
                ).count();
        };

        auto our_contains = [&](uint64_t key) {
            return our_filter->contains(key);
        };

        auto our_bits = [&]() {
            return our_filter->size_bits();
        };

        benchmark(
            "Our_Bloom",
            our_build,
            our_contains,
            our_bits,
            data,
            dataset_name,
            n,
            runs_csv,
            summary_csv
        );

        // ----------------------------------------------------
        // Apache DataSketches Bloom Filter

        std::unique_ptr<datasketches::bloom_filter>
            library_filter;

        auto library_build = [&](double& build_time) {
            auto begin = Clock::now();

            library_filter =
                std::make_unique<datasketches::bloom_filter>(
                    datasketches::bloom_filter::builder::create_by_size(
                        static_cast<uint64_t>(
                            std::ceil(n * BITS_PER_KEY)
                        ),
                        NUM_HASHES,
                        SEED
                    )
                );

            for (uint64_t key : data.positive) {
                library_filter->update(key);
            }

            auto end = Clock::now();

            build_time =
                std::chrono::duration<double>(
                    end - begin
                ).count();
        };

        auto library_contains = [&](uint64_t key) {
            return library_filter->query(key);
        };

        auto library_bits = [&]() {
            return library_filter->get_capacity();
        };

        benchmark(
            "Apache_DataSketches_Bloom",
            library_build,
            library_contains,
            library_bits,
            data,
            dataset_name,
            n,
            runs_csv,
            summary_csv
        );

        // ----------------------------------------------------
        // Close CSV files

        runs_csv.close();
        summary_csv.close();

        if (!runs_csv || !summary_csv) {
            throw std::runtime_error(
                "Error while writing CSV results."
            );
        }

        std::cout << "\n========================================\n";
        std::cout << "Benchmark completed.\n";
        std::cout << "Runs CSV: " << runs_path << "\n";
        std::cout << "Summary CSV: " << summary_path << "\n";
        std::cout << "========================================\n";

    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }

    return 0;
}