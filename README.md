# Approximate Membership Filters

A comparative experimental study of four Approximate Membership Filter implementations: Bloom Filter, Cuckoo Filter, Xor8 Filter, and Ribbon Filter.

The project evaluates their construction time, lookup performance, false-positive rate, and memory usage using synthetic and real-world datasets.

It also includes an Apache DataSketches Bloom Filter baseline, parameter tuning, ablation experiments, and paired statistical comparisons.

## Implemented Filters

The project implements four Approximate Membership Filters:

1. **Bloom Filter:** A bit-array-based probabilistic data structure used to test set membership.
2. **Cuckoo Filter:** A fingerprint-based filter that supports efficient membership queries.
3. **Xor8 Filter:** An XOR-based filter that uses 8-bit fingerprints.
4. **Ribbon Filter:** A compact approximate membership filter based on binary linear systems.

The implementations are available in `src/filters.h`.

### External Baseline

The project also includes a comparison with the Bloom Filter implementation from Apache DataSketches C++.

## Datasets

The project uses two types of datasets:

- **Synthetic Dataset:** Generated unique keys using fixed random seeds to ensure reproducibility.
- **Real Dataset:** Domain names obtained from the Tranco top-domain dataset and stored in `datasets/top-1m.csv`.

Real domain names are converted into 64-bit hash values before being inserted into the filters.

Positive queries use inserted keys, while negative queries use separate keys to evaluate the false-positive rate.

For the real dataset, negative queries are selected from held-out domain names and are not guaranteed to be nonexistent domains.



## Evaluation Metrics

The experiments evaluate the following metrics:

- **Build Time:** Time required to construct a filter.
- **Positive Lookup Time:** Time required to query inserted keys.
- **Negative Lookup Time:** Time required to query keys that were not inserted.
- **False-Positive Rate (FPR):** Percentage of negative queries incorrectly reported as present.
- **Memory Usage:** Measured using logical and allocated bits per key.
- **Correctness:** Verified through false-negative checks.

## Experimental Methodology

### 1. Main Benchmark

Source: `src/test_filters.cpp`

Compares the four custom filters using synthetic and real datasets.

- Includes warm-up runs.
- Uses repeated measurements.
- Reports median and interquartile range (IQR).
- Evaluates multiple dataset sizes.

### 2. Apache DataSketches Benchmark

Source: `src/benchmark_datasketches.cpp`

Compares the custom Bloom Filter with the Apache DataSketches Bloom Filter.

- Uses a separate benchmark harness.
- Includes five measured repetitions.
- Performs correctness checks.
- Measures build time, lookup performance, and false-positive rate.

### 3. Paired Benchmark and Statistical Analysis

Sources:
- `src/paired_benchmark.cpp`
- `scripts/paired_statistical_tests.py`

The paired benchmark uses:

- 15 measured repetitions.
- A warm-up run.
- Randomized filter execution order.
- Paired measurements across the four filters.

Statistical analysis uses the two-sided Wilcoxon signed-rank test with Holm correction for multiple comparisons.

### 4. Parameter Tuning

Source: `src/tuning_experiments.cpp`

Evaluates different filter configurations using separate training and held-out datasets.

The selection procedure prioritizes configurations with zero false negatives and a training FPR no greater than 0.5%, then minimizes allocated bits per key.

The tuning experiments vary:

- Bloom Filter bits per key.
- Cuckoo Filter fingerprint width and maximum load factor.
- Ribbon Filter parameters and overhead.

Xor8 is included as a fixed-configuration baseline.

### 5. Ablation Experiments

Source: `src/ablation_experiments.cpp`

Studies the effect of individual filter parameters on:

- False-positive rate.
- Build time.
- Lookup time.
- Memory usage.

Each configuration includes one warm-up run and five measured runs.

## Project Structure


ApproxMembershipFilters/
├── datasets/
│   └── top-1m.csv
├── results/
│   ├── plots/
│   ├── tuning/
│   ├── ablation.csv
│   ├── datasketches_runs.csv
│   ├── datasketches_summary.csv
│   ├── environment.txt
│   ├── main_runs.csv
│   ├── main_summary.csv
│   ├── paired_runs.csv
│   ├── paired_statistical_tests.csv
│   ├── paired_summary.csv
│   ├── tuning_heldout.csv
│   └── tuning_training.csv
├── scripts/
│   ├── consolidate_results.py
│   ├── paired_statistical_tests.py
│   └── plot_results.py
├── src/
│   ├── filters.h
│   ├── test_filters.cpp
│   ├── test_filters_synthetic.cpp
│   ├── benchmark_datasketches.cpp
│   ├── paired_benchmark.cpp
│   ├── tuning_experiments.cpp
│   └── ablation_experiments.cpp
├── third_party/
│   └── datasketches-cpp/
├── Makefile
└── README.md


## Requirements

- Ubuntu or another Linux environment.
- GCC with C++17 support.
- GNU Make.
- Python 3.
- Python packages: `pandas` and `matplotlib`.
- Git with submodule support.

## Installation and Build

Clone the repository with its submodule:


git clone --recurse-submodules https://github.com/Ranakashef/ApproxMembershipFilters.git
cd ApproxMembershipFilters


Initialize the submodule if necessary:


git submodule update --init --recursive


Create a Python virtual environment and install dependencies:


python3 -m venv .venv
source .venv/bin/activate
pip install pandas matplotlib


Compile all C++ programs:


make -j2


Check the Python scripts:


make python-check


Compiled executables are placed in the `build/` directory.

## Running Experiments

Run all commands from the project root.

### Main Benchmark

Synthetic dataset:


./build/test_filters 100000
./build/test_filters 1000000
./build/test_filters 5000000


Real dataset:


./build/test_filters real 100000
./build/test_filters real 250000
./build/test_filters real 500000


### Apache DataSketches Benchmark

Synthetic dataset:


./build/benchmark_datasketches 100000
./build/benchmark_datasketches 1000000
./build/benchmark_datasketches 5000000


Real dataset:


./build/benchmark_datasketches real 100000
./build/benchmark_datasketches real 250000
./build/benchmark_datasketches real 500000


### Paired Benchmark


./build/paired_benchmark 100000
./build/paired_benchmark real 100000


Run the statistical analysis after generating both paired benchmark datasets:


python scripts/paired_statistical_tests.py synthetic 100000
python scripts/paired_statistical_tests.py real 100000


### Parameter Tuning


./build/tuning_experiments synthetic 100000
./build/tuning_experiments real 100000


The tuning benchmark supports up to 250,000 keys.

### Ablation Experiments


./build/ablation_experiments synthetic 100000
./build/ablation_experiments real 100000


## Consolidating Results and Generating Plots

After generating the experiment outputs, consolidate the CSV files:


python scripts/consolidate_results.py


Generate the plots:


make plots


Consolidated CSV files are saved in `results/`, and generated figures are saved in `results/plots/`.

## Reproducibility and Experimental Notes

- Experiments use fixed seeds where applicable.
- Environment information is available in `results/environment.txt`.
- The main, DataSketches, and paired benchmarks use separate measurement harnesses. Their timing results should not be treated as directly interchangeable.
- Tuning measurements are intended for configuration selection, not robust timing comparisons.
- Logical bits per key and allocated bits per key are reported separately because physical storage can require more memory than the logical fingerprint size.
- Real-data negative queries are held-out domains and are not guaranteed to be nonexistent.
- Statistical significance is evaluated using paired tests with Holm correction.

For complete reproduction, run the experiment commands, perform the paired statistical analysis, consolidate the generated CSV files, and regenerate the plots.

## AI Assistance

AI tools were used to assist with debugging, code review, and documentation. Experimental results were generated by executing the project code. The authors are responsible for reviewing the implementation, validating the experiments, and interpreting the results.

## Repository

GitHub: https://github.com/Ranakashef/ApproxMembershipFilters