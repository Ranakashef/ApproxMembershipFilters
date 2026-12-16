from pathlib import Path
import pandas as pd

R = Path("results")
T = R / "tuning"

groups = {
    "main_runs.csv": [
        *R.glob("runs_real_*.csv"),
        *R.glob("runs_synthetic_*.csv"),
    ],
    "main_summary.csv": [
        *R.glob("summary_real_*.csv"),
        *R.glob("summary_synthetic_*.csv"),
    ],
    "datasketches_runs.csv": [
        *R.glob("datasketches_runs_real_*.csv"),
        *R.glob("datasketches_runs_synthetic_*.csv"),
    ],
    "datasketches_summary.csv": [
        *R.glob("datasketches_summary_real_*.csv"),
        *R.glob("datasketches_summary_synthetic_*.csv"),
    ],
    "paired_runs.csv": [
        *R.glob("paired_runs_real_*.csv"),
        *R.glob("paired_runs_synthetic_*.csv"),
    ],
    "paired_summary.csv": [
        *R.glob("paired_summary_real_*.csv"),
        *R.glob("paired_summary_synthetic_*.csv"),
    ],
    "paired_statistical_tests.csv": [
        *R.glob("paired_statistical_tests_real_*.csv"),
        *R.glob("paired_statistical_tests_synthetic_*.csv"),
    ],
    "tuning_training.csv": [
        *T.glob("training_real_*.csv"),
        *T.glob("training_synthetic_*.csv"),
    ],
    "tuning_heldout.csv": [
        *T.glob("heldout_real_*.csv"),
        *T.glob("heldout_synthetic_*.csv"),
    ],
}

for output_name, files in groups.items():
    files = sorted(files)

    if not files:
        raise RuntimeError(f"No source files found for {output_name}")

    frames = [pd.read_csv(f) for f in files]

    columns = list(frames[0].columns)
    if any(list(df.columns) != columns for df in frames):
        raise RuntimeError(f"Column mismatch in {output_name}")

    combined = pd.concat(frames, ignore_index=True)
    expected_rows = sum(len(df) for df in frames)

    if len(combined) != expected_rows:
        raise RuntimeError(f"Row count mismatch in {output_name}")

    output = R / output_name
    combined.to_csv(output, index=False)

    print(
        f"{output_name}: {len(files)} source files, "
        f"{expected_rows} rows -> {output}"
    )

# Ablation needs a dataset column because source files don't contain one.
ablation_files = sorted(R.glob("ablation_*_*.csv"))

if not ablation_files:
    raise RuntimeError("No ablation source files found")

ablation_frames = []

for file in ablation_files:
    df = pd.read_csv(file)
    dataset = file.name.split("_")[1]
    df.insert(0, "dataset", dataset)
    ablation_frames.append(df)

ablation = pd.concat(ablation_frames, ignore_index=True)
ablation.to_csv(R / "ablation.csv", index=False)

print(
    f"ablation.csv: {len(ablation_files)} source files, "
    f"{len(ablation)} rows"
)

print("\nConsolidation completed successfully.")
