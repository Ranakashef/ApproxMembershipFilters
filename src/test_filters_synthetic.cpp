#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

#include "filters.h"

using Clock = std::chrono::steady_clock;

static volatile size_t g_sink = 0;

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

    return values[low] * (1.0 - fraction) +
           values[high] * fraction;
}

static double median(
    const std::vector<double>& values
) {
    return percentile(values, 0.50);
}

static double iqr(
    const std::vector<double>& values
) {
    return percentile(values, 0.75) -
           percentile(values, 0.25);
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

struct Dataset {
    std::vector<uint64_t> positive;
    std::vector<uint64_t> negative;
};

static Dataset generate_data(
    size_t n,
    uint64_t seed
) {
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

    return elapsed_seconds(begin, end) *
           1e9 /
           static_cast<double>(keys.size());
}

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
    int repetitions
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
        "\n==================================================\n%s\n==================================================\n",
        name
    );

    // Warm-up: build a complete filter, then perform a small number of queries.
    double warmup_build_time = 0.0;

    if (!build(warmup_build_time)) {
        std::printf(
            "BUILD FAILED during warm-up; this filter will be skipped.\n"
        );

        return false;
    }

    const size_t warmup_size =
        std::min<size_t>(10000, data.positive.size());

    for (size_t i = 0; i < warmup_size; ++i) {
        g_sink =
            static_cast<size_t>(g_sink) +
            static_cast<size_t>(contains(data.positive[i]));

        g_sink =
            static_cast<size_t>(g_sink) +
            static_cast<size_t>(contains(data.negative[i]));
    }

    bool all_correct = true;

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

        // Check false negatives outside the timed lookup measurements.
        size_t false_negatives = 0;

        for (uint64_t key : data.positive) {
            if (!contains(key)) {
                ++false_negatives;
            }
        }

        // Count false positives in a separate, untimed pass.
        // This prevents FP-counting overhead from affecting lookup timing.
        size_t false_positives = 0;

        for (uint64_t key : data.negative) {
            if (contains(key)) {
                ++false_positives;
            }
        }

        // Measure only the contains() operation.
        const double negative_ns =
            measure_lookup(data.negative, contains);

        const double positive_ns =
            measure_lookup(data.positive, contains);

        const double fpr =
            static_cast<double>(false_positives) /
            static_cast<double>(data.negative.size());

        build_times.push_back(build_time);
        negative_times.push_back(negative_ns);
        positive_times.push_back(positive_ns);
        fpr_values.push_back(fpr * 100.0);

        const bool correct = (false_negatives == 0);

        if (!correct) {
            all_correct = false;
        }

        std::printf(
            "Run %d: build=%.4fs | FPR=%.4f%% | false_neg=%zu | "
            "neg=%.2f ns | pos=%.2f ns | %s\n",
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

    const double logical_bpk =
        static_cast<double>(logical_bits()) /
        static_cast<double>(data.positive.size());

    const double allocated_bpk =
        static_cast<double>(allocated_bits()) /
        static_cast<double>(data.positive.size());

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
        all_correct ? "PASSED" : "FAILED"
    );

    return all_correct &&
           build_times.size() == static_cast<size_t>(repetitions);
}

static bool parse_n(
    int argc,
    char* argv[],
    size_t& n
) {
    if (argc < 2) return true;

    if (argc > 2 || argv[1][0] == '-') {
        return false;
    }

    char* end = nullptr;

    const unsigned long long value =
        std::strtoull(argv[1], &end, 10);

    if (
        end == argv[1] ||
        *end != '\0' ||
        value == 0 ||
        value > static_cast<unsigned long long>(
            std::numeric_limits<size_t>::max()
        )
    ) {
        return false;
    }

    n = static_cast<size_t>(value);

    return true;
}

int main(int argc, char* argv[]) {
    size_t n = 1000000;

    if (!parse_n(argc, argv, n)) {
        std::fprintf(
            stderr,
            "Usage: %s [number_of_keys (> 0)]\n",
            argv[0]
        );

        return 1;
    }

    constexpr int repetitions = 5;
    constexpr uint64_t seed = 42;

    std::printf(
        "Approximate Membership Filters Benchmark\n"
    );

    std::printf(
        "Number of keys: %zu\nRepetitions: %d\nRandom seed: %llu\n",
        n,
        repetitions,
        static_cast<unsigned long long>(seed)
    );

    std::printf(
        "Build recommendation: compile with -O3 -std=c++17\n"
    );

    try {
        Dataset data = generate_data(n, seed);

        bool all_ok = true;

        // Bloom: 10 bits/key.
        {
            std::unique_ptr<flt::Bloom> filter;

            auto build = [&](double& build_time) {
                const auto begin = Clock::now();

                filter = std::make_unique<flt::Bloom>(
                    n,
                    10.0
                );

                for (uint64_t key : data.positive) {
                    filter->add(key);
                }

                const auto end = Clock::now();

                build_time = elapsed_seconds(begin, end);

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

            const double k = std::round(
                10.0 * 0.6931471805599453
            );

            const double m = std::ceil(
                static_cast<double>(n) * 10.0
            );

            const double theory = std::pow(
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
                repetitions
            );
        }

        // Cuckoo: 12-bit fingerprints, 4 slots/bucket, target load <= 0.94.
        {
            std::unique_ptr<flt::Cuckoo> filter;

            size_t failed_inserts = 0;

            auto build = [&](double& build_time) {
                const auto begin = Clock::now();

                filter = std::make_unique<flt::Cuckoo>(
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

                build_time = elapsed_seconds(begin, end);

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

            const double buckets = std::ceil(
                static_cast<double>(n) / (4.0 * 0.94)
            );

            const double load =
                static_cast<double>(n) /
                (buckets * 4.0);

            const double fp_probability =
                std::pow(2.0, -12.0);

            const double theory = 1.0 - std::pow(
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
                repetitions
            );
        }

        // Xor8: static filter; the build includes sorting/unique and construction.
        {
            flt::Xor8 filter;

            auto build = [&](double& build_time) {
                const auto begin = Clock::now();

                const bool success =
                    filter.build(data.positive);

                const auto end = Clock::now();

                build_time = elapsed_seconds(begin, end);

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
                repetitions
            );
        }

        // Ribbon: static filter, r=8 bits and 8% initial overhead.
        {
            flt::Ribbon filter(8, 0.08);

            auto build = [&](double& build_time) {
                const auto begin = Clock::now();

                const bool success =
                    filter.build(data.positive);

                const auto end = Clock::now();

                build_time = elapsed_seconds(begin, end);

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
                repetitions
            );
        }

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