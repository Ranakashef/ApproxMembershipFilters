from pathlib import Path
import pandas as pd


# --------------------------------------------------
# Project Paths
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

RESULTS_DIR = PROJECT_DIR / "results"
TUNING_DIR = RESULTS_DIR / "tuning"


# --------------------------------------------------
# Define Source Files
# --------------------------------------------------

groups = {
    "main_runs.csv": [
        *RESULTS_DIR.glob("runs_real_*.csv"),
        *RESULTS_DIR.glob("runs_synthetic_*.csv"),
    ],

    "main_summary.csv": [
        *RESULTS_DIR.glob("summary_real_*.csv"),
        *RESULTS_DIR.glob("summary_synthetic_*.csv"),
    ],

    "datasketches_runs.csv": [
        *RESULTS_DIR.glob("datasketches_runs_real_*.csv"),
        *RESULTS_DIR.glob("datasketches_runs_synthetic_*.csv"),
    ],

    "datasketches_summary.csv": [
        *RESULTS_DIR.glob("datasketches_summary_real_*.csv"),
        *RESULTS_DIR.glob("datasketches_summary_synthetic_*.csv"),
    ],

    "paired_runs.csv": [
        *RESULTS_DIR.glob("paired_runs_real_*.csv"),
        *RESULTS_DIR.glob("paired_runs_synthetic_*.csv"),
    ],

    "paired_summary.csv": [
        *RESULTS_DIR.glob("paired_summary_real_*.csv"),
        *RESULTS_DIR.glob("paired_summary_synthetic_*.csv"),
    ],

    "paired_statistical_tests.csv": [
        *RESULTS_DIR.glob(
            "paired_statistical_tests_real_*.csv"
        ),
        *RESULTS_DIR.glob(
            "paired_statistical_tests_synthetic_*.csv"
        ),
    ],

    "tuning_training.csv": [
        *TUNING_DIR.glob("training_real_*.csv"),
        *TUNING_DIR.glob("training_synthetic_*.csv"),
    ],

    "tuning_heldout.csv": [
        *TUNING_DIR.glob("heldout_real_*.csv"),
        *TUNING_DIR.glob("heldout_synthetic_*.csv"),
    ],
}


# --------------------------------------------------
# Validate All Source Files Before Writing
# --------------------------------------------------

print("========== CHECKING SOURCE FILES ==========\n")

all_frames = {}
errors = []

for output_name, files in groups.items():

    files = sorted(files)

    if not files:
        errors.append(
            f"No source files found for {output_name}"
        )
        continue

    frames = []

    for file in files:

        try:
            df = pd.read_csv(file)
            frames.append(df)

        except Exception as error:
            errors.append(
                f"Could not read {file.name}: {error}"
            )

    if len(frames) != len(files):
        continue

    columns = list(frames[0].columns)

    for df in frames[1:]:

        if list(df.columns) != columns:
            errors.append(
                f"Column mismatch in {output_name}"
            )
            break

    all_frames[output_name] = (files, frames)


# --------------------------------------------------
# Validate Ablation Files
# --------------------------------------------------

ablation_files = sorted(
    RESULTS_DIR.glob("ablation_*_*.csv")
)

ablation_frames = []

if not ablation_files:

    errors.append("No ablation source files found")

else:

    for file in ablation_files:

        try:
            df = pd.read_csv(file)

            dataset = file.stem.split("_")[1]

            df.insert(0, "dataset", dataset)

            ablation_frames.append(df)

        except Exception as error:

            errors.append(
                f"Could not process {file.name}: {error}"
            )


# --------------------------------------------------
# Stop If Any Validation Error Exists
# --------------------------------------------------

if errors:

    print("\nCONSOLIDATION ABORTED!\n")

    for error in errors:
        print("ERROR:", error)

    print(
        "\nNo consolidated CSV files were modified."
    )

    raise SystemExit(1)


# --------------------------------------------------
# Prepare Consolidated Results
# --------------------------------------------------

print("\n========== PREPARING RESULTS ==========\n")

consolidated = {}

for output_name, (files, frames) in all_frames.items():

    combined = pd.concat(
        frames,
        ignore_index=True
    )

    expected_rows = sum(
        len(df) for df in frames
    )

    if len(combined) != expected_rows:

        raise RuntimeError(
            f"Row count mismatch in {output_name}"
        )

    consolidated[output_name] = combined

    print(
        f"{output_name}: "
        f"{len(files)} source files, "
        f"{len(combined)} rows"
    )


# --------------------------------------------------
# Prepare Ablation Results
# --------------------------------------------------

ablation = pd.concat(
    ablation_frames,
    ignore_index=True
)

consolidated["ablation.csv"] = ablation

print(
    f"ablation.csv: "
    f"{len(ablation_files)} source files, "
    f"{len(ablation)} rows"
)


# --------------------------------------------------
# Save Consolidated CSV Files
# --------------------------------------------------

print("\n========== SAVING RESULTS ==========\n")

for output_name, df in consolidated.items():

    output_path = RESULTS_DIR / output_name

    df.to_csv(
        output_path,
        index=False
    )

    print(
        f"Saved: {output_path} "
        f"({len(df)} rows)"
    )


# --------------------------------------------------
# Final Report
# --------------------------------------------------

print("\n========================================")
print("CONSOLIDATION COMPLETED SUCCESSFULLY")
print("========================================")

print(
    f"Total consolidated files: {len(consolidated)}"
)

print(
    f"Output directory: {RESULTS_DIR}"
)