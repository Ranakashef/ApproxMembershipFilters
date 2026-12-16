#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "filters.h"

using Clock = std::chrono::steady_clock;

struct Dataset {
    std::vector<uint64_t> positive;
    std::vector<uint64_t> negative;
};

struct Metrics {
    bool build_ok = false;
    size_t false_negatives = 0;
    size_t false_positives = 0;
    double fpr_percent = 0.0;
    double logical_bpk = 0.0;
    double allocated_bpk = 0.0;
    double build_seconds = 0.0;
    double negative_ns = 0.0;
    double positive_ns = 0.0;

    bool valid() const {
        return build_ok && false_negatives == 0;
    }
};

struct Candidate {
    std::string family;
    std::string config;
    std::function<Metrics(const Dataset&)> run;
    Metrics training;
    bool selected = false;
};

static uint64_t hash_domain(const std::string& domain) {
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned char c : domain) {
        hash ^= c;
        hash *= 1099511628211ULL;
    }
    return flt::mix64(hash);
}

static std::vector<uint64_t> make_synthetic_keys(
    size_t count,
    uint64_t seed
) {
    std::vector<uint64_t> keys;
    keys.reserve(count);
    std::unordered_set<uint64_t> used;
    used.reserve(count * 2);

    std::mt19937_64 rng(seed);
    while (keys.size() < count) {
        const uint64_t key = rng();
        if (used.insert(key).second) {
            keys.push_back(key);
        }
    }
    return keys;
}

static std::vector<uint64_t> load_real_keys(size_t required) {
    std::ifstream file("datasets/top-1m.csv");
    if (!file) {
        throw std::runtime_error("Cannot open datasets/top-1m.csv");
    }

    std::vector<uint64_t> keys;
    std::unordered_set<uint64_t> seen;
    std::string line;

    while (std::getline(file, line)) {
        const size_t comma = line.find(',');
        if (comma == std::string::npos) continue;

        std::string domain = line.substr(comma + 1);
        while (!domain.empty() &&
               std::isspace(static_cast<unsigned char>(domain.back()))) {
            domain.pop_back();
        }

        size_t start = 0;
        while (start < domain.size() &&
               std::isspace(static_cast<unsigned char>(domain[start]))) {
            ++start;
        }
        domain = domain.substr(start);

        for (char& c : domain) {
            c = static_cast<char>(
                std::tolower(static_cast<unsigned char>(c))
            );
        }

        if (domain.empty()) continue;
 const uint64_t key = hash_domain(domain);
        if (seen.insert(key).second) keys.push_back(key);
    }

    if (keys.size() < required) {
        throw std::runtime_error(
            "Not enough unique domains for disjoint train/test split"
        );
    }
    return keys;
}

static void split_data(
    const std::vector<uint64_t>& keys,
    size_t n,
    Dataset& training,
    Dataset& heldout
) {
    if (keys.size() < 4 * n) {
        throw std::runtime_error("Need at least 4*n unique keys");
    }

    training.positive.assign(keys.begin(), keys.begin() + n);
    training.negative.assign(keys.begin() + n, keys.begin() + 2 * n);
    heldout.positive.assign(keys.begin() + 2 * n, keys.begin() + 3 * n);
    heldout.negative.assign(keys.begin() + 3 * n, keys.begin() + 4 * n);
}

template <class Factory, class Build>
static Metrics evaluate_filter(
    const Dataset& data,
    Factory factory,
    Build build
) {
    Metrics result;
    auto filter = factory();

    const auto build_start = Clock::now();
    result.build_ok = build(filter, data.positive);
    const auto build_end = Clock::now();

    result.build_seconds =
        std::chrono::duration<double>(build_end - build_start).count();

    if (!result.build_ok) return result;

    for (uint64_t key : data.positive) {
        if (!filter.contains(key)) ++result.false_negatives;
    }

    const auto neg_start = Clock::now();
    for (uint64_t key : data.negative) {
        if (filter.contains(key)) ++result.false_positives;
    }
    const auto neg_end = Clock::now();

    const auto pos_start = Clock::now();
    for (uint64_t key : data.positive) {
        (void)filter.contains(key);
    }
    const auto pos_end = Clock::now();

    result.fpr_percent =
        100.0 * static_cast<double>(result.false_positives) /
        static_cast<double>(data.negative.size());

    result.logical_bpk =
        static_cast<double>(filter.size_bits()) /
        static_cast<double>(data.positive.size());

    result.allocated_bpk =
        static_cast<double>(filter.allocated_bits()) /
        static_cast<double>(data.positive.size());

         result.negative_ns =
        std::chrono::duration<double, std::nano>(neg_end - neg_start).count() /
        static_cast<double>(data.negative.size());

    result.positive_ns =
        std::chrono::duration<double, std::nano>(pos_end - pos_start).count() /
        static_cast<double>(data.positive.size());

    return result;
}

template <class Factory, class Build>
static void add_candidate(
    std::vector<Candidate>& candidates,
    const std::string& family,
    const std::string& config,
    Factory factory,
    Build build,
    const Dataset& training
) {
    Candidate candidate;
    candidate.family = family;
    candidate.config = config;
    candidate.run = [factory, build](const Dataset& data) {
        return evaluate_filter(data, factory, build);
    };
    candidate.training = candidate.run(training);
    candidates.push_back(std::move(candidate));
}

static void write_metrics(
    std::ofstream& out,
    const std::string& dataset,
    size_t n,
    const Candidate& candidate,
    const Metrics& m,
    bool selected
) {
    out << dataset << ',' << n << ','
        << candidate.family << ','
        << candidate.config << ','
        << (m.build_ok ? 1 : 0) << ','
        << m.false_negatives << ','
        << m.false_positives << ','
        << std::setprecision(10) << m.fpr_percent << ','
        << m.logical_bpk << ','
        << m.allocated_bpk << ','
        << m.build_seconds << ','
        << m.negative_ns << ','
        << m.positive_ns << ','
        << (selected ? 1 : 0) << '\n';
}

static void print_metrics(const Candidate& c, const Metrics& m) {
    std::cout << c.family << " [" << c.config << "]"
              << " | build=" << (m.build_ok ? "OK" : "FAILED")
              << " | FN=" << m.false_negatives
              << " | FPR=" << std::fixed << std::setprecision(4)
              << m.fpr_percent << "%"
              << " | allocated=" << m.allocated_bpk << " bits/key"
              << " | negative lookup=" << m.negative_ns << " ns\n";
}

int main(int argc, char* argv[]) {
    try {
        const std::string dataset_name =
            (argc >= 2) ? argv[1] : "synthetic";
        const size_t n =
            (argc >= 3) ? static_cast<size_t>(std::stoull(argv[2])) : 100000;

        if (dataset_name != "synthetic" && dataset_name != "real") {
            throw std::invalid_argument(
                "Usage: ./tuning_experiments [synthetic|real] [n]"
            );
        }
        if (n == 0 || n > 250000) {
            throw std::invalid_argument(
                "n must be between 1 and 250000 for the 1M-domain dataset"
            );
        }

        std::vector<uint64_t> keys;
        if (dataset_name == "synthetic") {
            keys = make_synthetic_keys(4 * n, 42);
            std::mt19937_64 rng(2026);
            std::shuffle(keys.begin(), keys.end(), rng);
        } else {
            keys = load_real_keys(4 * n);
            std::mt19937_64 rng(2026);
            std::shuffle(keys.begin(), keys.end(), rng);
        }

        Dataset training;
        Dataset heldout;
        split_data(keys, n, training, heldout);

        std::filesystem::create_directories("results/tuning");

        std::vector<Candidate> candidates;
        // Bloom: tune bits per key.
        for (double bpk : {8.0, 10.0, 12.0, 14.0}) {
            const std::string config = "bits_per_key=" + std::to_string(bpk);
            auto factory = [n, bpk]() { return flt::Bloom(n, bpk); };
            auto build = [](auto& f, const std::vector<uint64_t>& keys) {
                for (uint64_t key : keys) f.add(key);
                return true;
            };
            add_candidate(candidates, "Bloom", config, factory, build, training);
        }

        // Cuckoo: tune fingerprint width and target load factor.
        for (int fp_bits : {8, 10, 12, 14}) {
            for (double load : {0.90, 0.94, 0.96}) {
                const std::string config =
                    "fp_bits=" + std::to_string(fp_bits) +
                    ";max_load=" + std::to_string(load);
                auto factory = [n, fp_bits, load]() {
                    return flt::Cuckoo(n, fp_bits, load);
                };
                auto build = [](auto& f, const std::vector<uint64_t>& keys) {
                    for (uint64_t key : keys) {
                        if (!f.add(key)) return false;
                    }
                    return true;
                };
                add_candidate(
                    candidates, "Cuckoo", config, factory, build, training
                );
            }
        }

        // Ribbon: tune fingerprint width and initial overhead.
        for (int r_bits : {6, 8, 10, 12}) {
            for (double overhead : {0.04, 0.08, 0.12, 0.16}) {
                const std::string config =
                    "r_bits=" + std::to_string(r_bits) +
                    ";overhead=" + std::to_string(overhead);
                auto factory = [r_bits, overhead]() {
                    return flt::Ribbon(r_bits, overhead);
                };
                auto build = [](auto& f, const std::vector<uint64_t>& keys) {
                    return f.build(keys);
                };
                add_candidate(
                    candidates, "Ribbon", config, factory, build, training
                );
            }
        }

        // Xor8 has no exposed quality/space tuning parameter in this code.
        {
            auto factory = []() { return flt::Xor8(); };
            auto build = [](auto& f, const std::vector<uint64_t>& keys) {
                return f.build(keys);
            };
            add_candidate(
                candidates, "Xor8", "fixed_8_bit", factory, build, training
            );
        }
        // Select one configuration per tunable family using TRAINING only.
        // Constraint: zero false negatives and training FPR <= 0.5%.
        const double target_fpr_percent = 0.5;
        for (const char* family_name : {"Bloom", "Cuckoo", "Ribbon"}) {
            const std::string family = family_name;
            size_t best = candidates.size();

            for (size_t i = 0; i < candidates.size(); ++i) {
                const Metrics& m = candidates[i].training;
                if (candidates[i].family != family ||
                    !m.valid() ||
                    m.fpr_percent > target_fpr_percent) {
                    continue;
                }

                if (best == candidates.size() ||
                    m.allocated_bpk < candidates[best].training.allocated_bpk ||
                    (m.allocated_bpk == candidates[best].training.allocated_bpk &&
                     m.fpr_percent < candidates[best].training.fpr_percent)) {
                    best = i;
                }
            }

            if (best != candidates.size()) {
                candidates[best].selected = true;
            } else {
                std::cerr << "WARNING: no " << family
                          << " configuration met the training constraint.\n";
            }
        }
        // Keep Xor8 as a fixed, untuned reference baseline.
        for (Candidate& c : candidates) {
            if (c.family == "Xor8" && c.training.valid()) {
                c.selected = true;
            }
        }

        const std::string training_path =
            "results/tuning/training_" + dataset_name + "_" +
            std::to_string(n) + ".csv";
        const std::string heldout_path =
            "results/tuning/heldout_" + dataset_name + "_" +
            std::to_string(n) + ".csv";

        std::ofstream train_csv(training_path);
        std::ofstream test_csv(heldout_path);
        if (!train_csv || !test_csv) {
            throw std::runtime_error("Cannot create tuning CSV output files");
        }

        const char* header =
            "dataset,n,family,config,build_ok,false_negatives,"
            "false_positives,fpr_percent,logical_bits_per_key,"
            "allocated_bits_per_key,build_seconds,negative_lookup_ns,"
            "positive_lookup_ns,selected\n";
        train_csv << header;
        test_csv << header;

        std::cout << "Dataset: " << dataset_name
                  << " | keys per split: " << n
                  << " | training positives/negatives: " << n << "/" << n
                  << " | held-out positives/negatives: " << n << "/" << n
                  << "\n\n";

        std::cout << "TRAINING RESULTS\n";
        for (const Candidate& c : candidates) {
            print_metrics(c, c.training);
            write_metrics(
                train_csv, dataset_name, n, c, c.training, c.selected
            );
        }

        std::cout << "\nHELD-OUT RESULTS (selected configurations only)\n";
        bool all_selected_valid = true;

        for (const Candidate& c : candidates) {
            if (!c.selected) continue;

            const Metrics heldout_metrics = c.run(heldout);
            print_metrics(c, heldout_metrics);
            write_metrics(
                test_csv, dataset_name, n, c, heldout_metrics, true
            );

            if (!heldout_metrics.valid()) {
                all_selected_valid = false;
            }
        }
        std::cout << "\nSelected configurations were chosen using training "
                     "data only.\n";
        std::cout << "Training CSV: " << training_path << '\n';
        std::cout << "Held-out CSV: " << heldout_path << '\n';
        std::cout << "Held-out correctness: "
                  << (all_selected_valid ? "PASS" : "CHECK FAILED") << '\n';

        return all_selected_valid ? 0 : 2;
    } catch (const std::exception& ex) {
        std::cerr << "Fatal error: " << ex.what() << '\n';
        return 3;
    }
}

