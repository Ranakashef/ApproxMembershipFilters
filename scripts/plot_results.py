
import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(TABLES_DIR, exist_ok=True)


# ==================================================
# HELPERS
# ==================================================

def load_csv_files(pattern):
    paths = sorted(
        glob.glob(os.path.join(RESULTS_DIR, pattern))
    )

    frames = []

    for path in paths:
        try:
            df = pd.read_csv(path)

            if not df.empty:
                df["source_file"] = os.path.basename(path)
                frames.append(df)

            print(f"Loaded: {os.path.basename(path)}")

        except Exception as error:
            print(f"Could not read {path}: {error}")

    if not frames:
        return pd.DataFrame()

    return pd.concat(frames, ignore_index=True)


def save_table(df, filename):
    if df.empty:
        print(f"Skipped empty table: {filename}")
        return

    output_path = os.path.join(TABLES_DIR, filename)
    df.to_csv(output_path, index=False)

    print(f"Saved table: {output_path}")


def save_plot(filename):
    output_path = os.path.join(PLOTS_DIR, filename)

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print(f"Saved plot: {output_path}")


def numeric_column(df, column):
    if column in df.columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )


def normalize_status(df):
    if df.empty:
        return df

    status_column = next(
        (
            col for col in [
                "Status",
                "status",
                "Correctness"
            ]
            if col in df.columns
        ),
        None
    )

    if status_column is not None:
        valid = [
            "PASS",
            "PASSED",
            "TRUE",
            "1",
            "OK",
            "SUCCESS"
        ]

        df = df[
            df[status_column]
            .astype(str)
            .str.upper()
            .isin(valid)
        ].copy()

    return df


def find_column(df, candidates):
    for column in candidates:
        if column in df.columns:
            return column

    return None


def plot_scatter_by_group(
    df,
    x_column,
    y_column,
    group_column,
    title,
    xlabel,
    ylabel,
    filename
):
    if df.empty:
        return

    required = [
        x_column,
        y_column,
        group_column
    ]

    if not all(col in df.columns for col in required):
        print(f"Missing columns for plot: {filename}")
        return

    data = df.copy()

    numeric_column(data, x_column)
    numeric_column(data, y_column)

    data = data.dropna(
        subset=[x_column, y_column]
    )

    if data.empty:
        print(f"No valid data for plot: {filename}")
        return

    plt.figure(figsize=(10, 6))

    for group in data[group_column].dropna().unique():

        subset = data[
            data[group_column] == group
        ]

        plt.scatter(
            subset[x_column],
            subset[y_column],
            label=str(group),
            s=60
        )

    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)

    save_plot(filename)


# ==================================================
# 1. MAIN BENCHMARK
# ==================================================

main_df = load_csv_files("main_summary*.csv")

if not main_df.empty:

    main_df = normalize_status(main_df)

    for column in [
        "Keys",
        "BuildMedian",
        "BuildIQR",
        "NegativeMedian",
        "NegativeIQR",
        "PositiveMedian",
        "PositiveIQR",
        "FPRMedian",
        "FPR_IQR",
        "LogicalBitsPerKey",
        "AllocatedBitsPerKey"
    ]:
        numeric_column(main_df, column)

    save_table(
        main_df,
        "main_benchmark_all.csv"
    )

    if "Filter" in main_df.columns:

        summary_columns = [
            col for col in [
                "BuildMedian",
                "NegativeMedian",
                "PositiveMedian",
                "FPRMedian",
                "LogicalBitsPerKey",
                "AllocatedBitsPerKey"
            ]
            if col in main_df.columns
        ]

        if summary_columns:
            summary = (
                main_df.groupby("Filter")[summary_columns]
                .median()
                .reset_index()
            )

            save_table(
                summary,
                "main_benchmark_summary.csv"
            )

    if "Keys" in main_df.columns and "Filter" in main_df.columns:

        plot_metrics = {
            "BuildMedian": (
                "Build Time (seconds)",
                "main_build_time.png"
            ),
            "NegativeMedian": (
                "Negative Lookup Time (ns)",
                "main_negative_lookup.png"
            ),
            "PositiveMedian": (
                "Positive Lookup Time (ns)",
                "main_positive_lookup.png"
            ),
            "FPRMedian": (
                "False Positive Rate (%)",
                "main_fpr.png"
            ),
            "LogicalBitsPerKey": (
                "Logical Bits per Key",
                "main_logical_space.png"
            ),
            "AllocatedBitsPerKey": (
                "Allocated Bits per Key",
                "main_allocated_space.png"
            )
        }

        for metric, details in plot_metrics.items():

            if metric not in main_df.columns:
                continue

            ylabel, filename = details

            plt.figure(figsize=(10, 6))

            for filter_name in main_df["Filter"].dropna().unique():

                subset = main_df[
                    main_df["Filter"] == filter_name
                ].sort_values("Keys")

                plt.plot(
                    subset["Keys"],
                    subset[metric],
                    marker="o",
                    label=str(filter_name)
                )

            plt.xlabel("Number of Keys")
            plt.ylabel(ylabel)
            plt.title(ylabel + " Comparison")
            plt.legend()
            plt.grid(True, alpha=0.3)

            save_plot(filename)

        plot_scatter_by_group(
            main_df,
            "AllocatedBitsPerKey",
            "FPRMedian",
            "Filter",
            "Space vs False Positive Rate",
            "Allocated Bits per Key",
            "False Positive Rate (%)",
            "space_vs_fpr.png"
        )


# ==================================================
# 2. DATASKETCHES BENCHMARK
# ==================================================

datasketches_df = load_csv_files(
    "datasketches_summary.csv"
)

if not datasketches_df.empty:

    datasketches_df = normalize_status(
        datasketches_df
    )

    save_table(
        datasketches_df,
        "datasketches_all.csv"
    )

    fpr_column = find_column(
        datasketches_df,
        ["FPRMedian", "fpr_percent", "FPR"]
    )

    filter_column = find_column(
        datasketches_df,
        ["Filter", "filter"]
    )

    keys_column = find_column(
        datasketches_df,
        ["Keys", "keys", "n"]
    )

    if all([
        fpr_column,
        filter_column,
        keys_column
    ]):

        numeric_column(datasketches_df, fpr_column)
        numeric_column(datasketches_df, keys_column)

        plt.figure(figsize=(10, 6))

        for name in datasketches_df[filter_column].dropna().unique():

            subset = datasketches_df[
                datasketches_df[filter_column] == name
            ].sort_values(keys_column)

            plt.plot(
                subset[keys_column],
                subset[fpr_column],
                marker="o",
                label=str(name)
            )

        plt.xlabel("Number of Keys")
        plt.ylabel("False Positive Rate (%)")
        plt.title("DataSketches Benchmark - FPR")
        plt.legend()
        plt.grid(True, alpha=0.3)

        save_plot("datasketches_fpr.png")


# ==================================================
# 3. PAIRED BENCHMARK
# ==================================================

# These files have different schemas and must
# remain separate.
paired_runs_df = load_csv_files("paired_runs.csv")

paired_summary_df = load_csv_files("paired_summary.csv")

paired_tests_df = load_csv_files(
    "paired_statistical_tests.csv"
)
if not paired_runs_df.empty:

   save_table(
        paired_runs_df,
        "paired_runs_all.csv"
    )

if not paired_summary_df.empty:

    save_table(
        paired_summary_df,
        "paired_summary_all.csv"
    )

if not paired_tests_df.empty:

    save_table(
        paired_tests_df,
        "paired_statistical_tests_all.csv"
    )


# ==================================================
# 4. TUNING EXPERIMENTS
# ==================================================
training_df = load_csv_files("tuning_training_*.csv")
heldout_df = load_csv_files("tuning_heldout_*.csv")


def process_tuning(df, dataset_name):

    if df.empty:
        print(f"No {dataset_name} tuning files found.")
        return

    df = normalize_status(df)

    family = find_column(
        df,
        ["family", "Family", "filter", "Filter"]
    )

    space = find_column(
        df,
        [
            "allocated_bits_per_key",
            "AllocatedBitsPerKey"
        ]
    )

    fpr = find_column(
        df,
        ["fpr_percent", "FPRPercent", "FPR"]
    )

    for column in [space, fpr]:
        if column:
            numeric_column(df, column)

    save_table(
        df,
        f"tuning_{dataset_name.lower()}_all.csv"
    )

    if not all([family, space, fpr]):
        print(f"Missing tuning columns in {dataset_name}.")
        return

    valid_df = df.dropna(
        subset=[space, fpr]
    ).copy()

    if valid_df.empty:
        print(f"No valid numeric tuning data in {dataset_name}.")
        return

    summary = (
        valid_df.groupby(family)
        .agg({
            space: "median",
            fpr: "median"
        })
        .reset_index()
    )

    save_table(
        summary,
        f"tuning_{dataset_name.lower()}_summary.csv"
    )

    plot_scatter_by_group(
        valid_df,
        space,
        fpr,
        family,
        f"Tuning - Space vs FPR ({dataset_name})",
        "Allocated Bits per Key",
        "False Positive Rate (%)",
        f"tuning_{dataset_name.lower()}_space_fpr.png"
    )


process_tuning(training_df, "Training")
process_tuning(heldout_df, "Heldout")


# ==================================================
# 5. ABLATION EXPERIMENTS
# ==================================================

ablation_df = load_csv_files("ablation.csv")

if not ablation_df.empty:

    ablation_df = normalize_status(ablation_df)

    configuration = find_column(
        ablation_df,
        ["configuration", "Configuration"]
    )

    filter_column = find_column(
        ablation_df,
        ["filter", "Filter"]
    )

    space = find_column(
        ablation_df,
        [
            "allocated_bits_per_key",
            "AllocatedBitsPerKey"
        ]
    )

    fpr = find_column(
        ablation_df,
        ["fpr_percent", "FPRPercent", "FPR"]
    )

    for column in [space, fpr]:
        if column:
            numeric_column(ablation_df, column)

    save_table(
        ablation_df,
        "ablation_all.csv"
    )

    if all([
        configuration,
        filter_column,
        space,
        fpr
    ]):

        valid_ablation_df = ablation_df.dropna(
            subset=[space, fpr]
        ).copy()

        if not valid_ablation_df.empty:

            summary = (
                valid_ablation_df.groupby(
                    [filter_column, configuration]
                )
                .agg({
                    space: "median",
                    fpr: "median"
                })
                .reset_index()
            )

            save_table(
                summary,
                "ablation_summary.csv"
            )

            plot_scatter_by_group(
                summary,
                space,
                fpr,
                filter_column,
                "Ablation Study - Space vs FPR",
                "Allocated Bits per Key",
                "False Positive Rate (%)",
                "ablation_space_vs_fpr.png"
            )


# ==================================================
# 6. FINAL REPORT
# ==================================================

print("\n======================================")
print("       REPORT GENERATION SUMMARY")
print("======================================")

print("Main benchmark rows:", len(main_df))
print("DataSketches rows:", len(datasketches_df))

print("Paired runs rows:", len(paired_runs_df))
print("Paired summary rows:", len(paired_summary_df))
print("Paired statistical tests rows:", len(paired_tests_df))

print("Training tuning rows:", len(training_df))
print("Heldout tuning rows:", len(heldout_df))
print("Ablation rows:", len(ablation_df))

print("\nGenerated plots:")

for path in sorted(
    glob.glob(os.path.join(PLOTS_DIR, "*.png"))
):
    print(" -", os.path.basename(path))

print("\nGenerated tables:")

for path in sorted(
    glob.glob(os.path.join(TABLES_DIR, "*.csv"))
):
    print(" -", os.path.basename(path))

print("\nReport generation finished.")
print("Plots directory:", PLOTS_DIR)
print("Tables directory:", TABLES_DIR)
