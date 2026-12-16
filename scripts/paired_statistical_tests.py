import sys
from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon


FILTERS = ["Bloom", "Cuckoo", "Xor8", "Ribbon"]

METRICS = {
    "Build Time": "BuildTimeSeconds",
    "Negative Lookup": "NegativeLookupNs",
    "Positive Lookup": "PositiveLookupNs",
}


def holm_correction(p_values):
    """Holm-Bonferroni correction."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0

    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, value)
        adjusted[idx] = running_max

    return adjusted


def main():
    if len(sys.argv) != 3:
        print("Usage: python paired_statistical_tests.py <synthetic|real> <n>")
        sys.exit(1)

    dataset = sys.argv[1].lower()
    n = int(sys.argv[2])

    if dataset not in ("synthetic", "real"):
        raise ValueError("Dataset must be synthetic or real.")

    input_path = Path(f"results/paired_runs_{dataset}_{n}.csv")
    output_path = Path(
        f"results/paired_statistical_tests_{dataset}_{n}.csv"
    )

    df = pd.read_csv(input_path)

    required = {
        "Dataset", "Keys", "Filter", "Run",
        "BuildTimeSeconds", "NegativeLookupNs",
        "PositiveLookupNs", "FalseNegatives"
    }

    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    if set(df["Filter"].unique()) != set(FILTERS):
        raise ValueError("Unexpected or missing filters.")

    if df.duplicated(["Run", "Filter"]).any():
        raise ValueError("Duplicate filter/run combinations found.")

    counts = df.groupby("Run")["Filter"].nunique()
    if not (counts == 4).all():
        raise ValueError("Some runs do not contain all four filters.")

    if not (df.groupby("Filter")["Run"].nunique() == 15).all():
        raise ValueError("Expected exactly 15 runs per filter.")

    if df["FalseNegatives"].sum() != 0:
        raise ValueError("False negatives detected. Statistical test aborted.")

    print(f"\nDataset: {dataset}")
    print(f"Paired runs: {len(counts)}")
    print("All four filters are present in every run.")
    print("Total false negatives: 0")

    results = []

    for metric_name, column in METRICS.items():
        p_values = []
        comparisons = []

        for filter_a, filter_b in combinations(FILTERS, 2):
            pivot = df.pivot(
                index="Run", columns="Filter", values=column
            ).sort_index()

            a = pivot[filter_a]
            b = pivot[filter_b]

            statistic, p_value = wilcoxon(
                a, b, alternative="two-sided", method="auto"
            )

            comparisons.append({
                "Dataset": dataset,
                "Keys": n,
                "Metric": metric_name,
                "FilterA": filter_a,
                "FilterB": filter_b,
                "PairedRuns": len(a),
                "MedianA": a.median(),
                "MedianB": b.median(),
                "MedianDifference": (a - b).median(),
                "WilcoxonStatistic": statistic,
                "PValue": p_value,
            })

            p_values.append(p_value)

        adjusted = holm_correction(p_values)

        for result, adjusted_p in zip(comparisons, adjusted):
            result["HolmAdjustedPValue"] = adjusted_p
            result["Significant"] = adjusted_p < 0.05
            results.append(result)

    output = pd.DataFrame(results)
    output.to_csv(output_path, index=False)

    print("\nResults:")
    print(output[
        ["Metric", "FilterA", "FilterB",
         "PValue", "HolmAdjustedPValue", "Significant"]
    ].to_string(index=False))

    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
