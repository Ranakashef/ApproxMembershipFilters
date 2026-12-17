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

## Requirements

- Ubuntu or another Linux environment.
- GCC with C++17 support.
- GNU Make.
- Python 3.
- Python packages: `pandas` and `matplotlib`.
- Git with submodule support.

## Running the Experiments

### 1. Clone the Repository

```bash
git clone --recurse-submodules https://github.com/Ranakashef/ApproxMembershipFilters.git
cd ApproxMembershipFilters
```

### 2. Install Requirements

Make sure GCC, GNU Make, Python 3, and the required Python packages are installed.

```bash
sudo apt update
sudo apt install build-essential g++ make python3 python3-pip python3-venv
```

Install the Python dependencies:

```bash
pip install pandas matplotlib scipy numpy
```

### 3. Run the Complete Pipeline

To compile the C++ programs, run correctness tests, execute all experiments, perform statistical analysis, consolidate the results, and generate plots, use:

```bash
make run
```

This single command automatically performs the following steps:

1. Compiles all C++ benchmark programs.
2. Checks the Python scripts.
3. Runs correctness tests.
4. Executes the main benchmarks on synthetic and real-world datasets.
5. Runs the Apache DataSketches Bloom baseline.
6. Performs paired benchmarks.
7. Runs parameter tuning experiments.
8. Runs ablation experiments.
9. Performs paired statistical tests with Holm correction.
10. Consolidates the generated CSV files.
11. Generates tables and plots.

### 4. Generated Results

All experimental outputs are saved in the `results/` directory.

- `results/*.csv`: Raw and consolidated experimental results.
- `results/tuning/`: Parameter tuning results.
- `results/tables/`: Generated summary tables.
- `results/plots/`: Generated plots and visualizations.
- `results/environment.txt`: Experimental environment information.

### 5. Run Individual Steps

Individual pipeline stages can also be executed separately:

```bash
make all
make test
make experiments
make statistics
make consolidate
make plots
```

**Note:** Running `make run` executes the complete experimental pipeline and may take several minutes depending on the hardware and dataset sizes.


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
