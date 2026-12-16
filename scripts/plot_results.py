import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = "results"
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# --------------------------------------------------
# Load our main benchmark summaries
# --------------------------------------------------

custom_files = glob.glob(
    os.path.join(RESULTS_DIR, "main_summary.csv")
)

custom_frames = []

for file in custom_files:
    df = pd.read_csv(file)

    if "Correctness" in df.columns:
        df = df[df["Correctness"] == "PASSED"]

    custom_frames.append(df)

if not custom_frames:
    raise RuntimeError("No custom benchmark summary files found.")

custom = pd.concat(custom_frames, ignore_index=True)

custom["Keys"] = pd.to_numeric(custom["Keys"])
custom = custom.sort_values("Keys")

# --------------------------------------------------
# Load Apache DataSketches summaries
# --------------------------------------------------

datasketches_files = glob.glob(
    os.path.join(RESULTS_DIR, "datasketches_summary.csv")
)

datasketches_frames = []

for file in datasketches_files:
    df = pd.read_csv(file)

    if "Correctness" in df.columns:
        df = df[df["Correctness"].isin(["PASS", "PASSED"])]

    datasketches_frames.append(df)

if datasketches_frames:
    datasketches = pd.concat(
        datasketches_frames,
        ignore_index=True
    )
    datasketches["Keys"] = pd.to_numeric(datasketches["Keys"])
    datasketches = datasketches.sort_values("Keys")
else:
    datasketches = pd.DataFrame()


# --------------------------------------------------
# Helper: save a regular comparison plot
# --------------------------------------------------

def save_comparison_plot(df, dataset, column, iqr_column,
                         ylabel, filename, title):

    subset = df[df["Dataset"] == dataset].copy()

    if subset.empty:
        return

    plt.figure(figsize=(10, 6))

    for filter_name in subset["Filter"].unique():
        group = subset[subset["Filter"] == filter_name]
        group = group.sort_values("Keys")

        plt.errorbar(
            group["Keys"],
            group[column],
            yerr=group[iqr_column] if iqr_column in group.columns else None,
            marker="o",
            capsize=4,
            label=filter_name
        )

    plt.xscale("log")
    plt.xlabel("Number of keys")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        os.path.join(PLOTS_DIR, filename),
        dpi=300
    )
    plt.close()


# --------------------------------------------------
# 1. Main filter comparison plots
# --------------------------------------------------

metrics = [
    ("FPRMedian", "FPR_IQR", "False Positive Rate (%)", "fpr"),
    ("NegativeMedian", "NegativeIQR", "Negative Lookup (ns)", "negative_lookup"),
    ("PositiveMedian", "PositiveIQR", "Positive Lookup (ns)", "positive_lookup"),
    ("BuildMedian", "BuildIQR", "Build Time (seconds)", "build_time"),
    ("LogicalBitsPerKey", None, "Logical Bits per Key", "logical_space"),
    ("AllocatedBitsPerKey", None, "Allocated Bits per Key", "allocated_space"),
]

for dataset in ["synthetic", "real"]:
    for column, iqr, ylabel, suffix in metrics:
        if column not in custom.columns:
            continue

        save_comparison_plot(
            custom,
            dataset,
            column,
            iqr,
            ylabel,
            f"{dataset}_{suffix}.png",
            f"{dataset.capitalize()} Dataset - {ylabel}"
        )


# --------------------------------------------------
# 2. Dedicated DataSketches comparison
# --------------------------------------------------

if not datasketches.empty:

    for dataset in ["synthetic", "real"]:

        subset = datasketches[
            (datasketches["Dataset"] == dataset)
            & datasketches["Filter"].isin([
                "Our_Bloom",
                "Apache_DataSketches_Bloom"
            ])
        ].copy()

        if subset.empty:
            continue

        comparisons = [
            ("BuildMedian", "BuildIQR", "Build Time (seconds)", "build"),
            ("NegativeMedian", "NegativeIQR", "Negative Lookup (ns)", "negative_lookup"),
            ("PositiveMedian", "PositiveIQR", "Positive Lookup (ns)", "positive_lookup"),
            ("FPRMedian", "FPR_IQR", "False Positive Rate (%)", "fpr"),
            ("LogicalBitsPerKey", None, "Logical Bits per Key", "logical_space"),
        ]

        for column, iqr, ylabel, suffix in comparisons:

            if column not in subset.columns:
                continue

            plt.figure(figsize=(10, 6))

            for filter_name in subset["Filter"].unique():
                group = subset[
                    subset["Filter"] == filter_name
                ].sort_values("Keys")

                plt.errorbar(
                    group["Keys"],
                    group[column],
                    yerr=group[iqr] if iqr and iqr in group.columns else None,
                    marker="o",
                    capsize=4,
                    label=filter_name
                )

            plt.xscale("log")
            plt.xlabel("Number of keys")
            plt.ylabel(ylabel)
            plt.title(
                f"{dataset.capitalize()} Dataset - "
                f"Our Bloom vs Apache DataSketches Bloom"
            )
            plt.grid(True, alpha=0.3)
            plt.legend()
            plt.tight_layout()

            plt.savefig(
                os.path.join(
                    PLOTS_DIR,
                    f"datasketches_{dataset}_{suffix}.png"
                ),
                dpi=300
            )
            plt.close()


# --------------------------------------------------
# 3. Genuine log-log scaling plots
# --------------------------------------------------

scaling_metrics = [
    ("BuildMedian", "Build Time (seconds)", "build_time"),
    ("NegativeMedian", "Negative Lookup (ns)", "negative_lookup"),
    ("PositiveMedian", "Positive Lookup (ns)", "positive_lookup"),
]

for dataset in ["synthetic", "real"]:

    subset = custom[custom["Dataset"] == dataset].copy()

    for column, ylabel, suffix in scaling_metrics:

        plt.figure(figsize=(10, 6))

        for filter_name in subset["Filter"].unique():

            group = subset[
                subset["Filter"] == filter_name
            ].sort_values("Keys")

            # Logarithmic axes require positive values.
            group = group[
                (group["Keys"] > 0)
                & (group[column] > 0)
            ]

            if group.empty:
                continue

            plt.plot(
                group["Keys"],
                group[column],
                marker="o",
                label=filter_name
            )

        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Number of keys (log scale)")
        plt.ylabel(f"{ylabel} (log scale)")
        plt.title(
            f"{dataset.capitalize()} Dataset - "
            f"Log-Log Scaling: {ylabel}"
        )
        plt.grid(True, which="both", alpha=0.3)
        plt.legend()
        plt.tight_layout()

        plt.savefig(
            os.path.join(
                PLOTS_DIR,
                f"{dataset}_loglog_{suffix}.png"
            ),
            dpi=300
        )
        plt.close()


print("All plots generated successfully.")
print(f"Output directory: {PLOTS_DIR}")
print(f"Custom summary files loaded: {len(custom_files)}")
print(f"DataSketches summary files loaded: {len(datasketches_files)}")
print(f"Total custom benchmark rows: {len(custom)}")

if not datasketches.empty:
    print(f"Total DataSketches rows: {len(datasketches)}")
