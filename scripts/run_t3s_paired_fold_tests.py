import argparse
from pathlib import Path

import numpy as np
import pandas as pd


METRIC_COLUMNS = {
    "c_index": "C-index",
    "c_index_ipcw": "IPCW C-index",
    "iauc": "iAUC",
    "ibs": "IBS",
}


def bootstrap_ci(values, n_boot, seed):
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    samples = rng.choice(values, size=(n_boot, len(values)), replace=True)
    return np.percentile(samples.mean(axis=1), [2.5, 97.5])


def sign_flip_pvalue(values):
    values = np.asarray(values, dtype=float)
    observed = abs(float(values.mean()))
    n = len(values)
    null_statistics = []
    for mask in range(2**n):
        signs = np.array([1.0 if (mask >> index) & 1 else -1.0 for index in range(n)])
        null_statistics.append(abs(float((values * signs).mean())))
    null_statistics = np.asarray(null_statistics)
    return float((np.sum(null_statistics >= observed) + 1) / (len(null_statistics) + 1))


def main():
    parser = argparse.ArgumentParser(
        description="Run paired fold-level bootstrap CIs and exact sign-flip tests for T3S summaries."
    )
    parser.add_argument("--input_csv", required=True)
    parser.add_argument("--proposed", default="B0")
    parser.add_argument("--comparators", nargs="+", required=True)
    parser.add_argument("--metrics", nargs="+", default=list(METRIC_COLUMNS))
    parser.add_argument("--out_csv", required=True)
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument(
        "--allow_noninternal",
        action="store_true",
        help="Include reused results. The default uses only source_scope=internal_results1.",
    )
    args = parser.parse_args()

    unknown_metrics = set(args.metrics).difference(METRIC_COLUMNS)
    if unknown_metrics:
        raise ValueError("Unsupported metrics: {}".format(sorted(unknown_metrics)))
    frame = pd.read_csv(args.input_csv)
    required = {"cancer", "experiment_id", "fold"}.union(
        METRIC_COLUMNS[metric] for metric in args.metrics
    )
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError("input_csv is missing columns: {}".format(sorted(missing)))
    if not args.allow_noninternal and "source_scope" in frame.columns:
        frame = frame[frame["source_scope"] == "internal_results1"].copy()
    if "seed" not in frame.columns:
        frame["seed"] = 1

    selected = [args.proposed] + args.comparators
    frame = frame[frame["experiment_id"].isin(selected)].copy()
    duplicate_keys = frame.duplicated(["cancer", "experiment_id", "seed", "fold"], keep=False)
    if duplicate_keys.any():
        duplicates = frame.loc[duplicate_keys, ["cancer", "experiment_id", "seed", "fold"]]
        raise ValueError("Duplicate cancer/experiment/seed/fold rows found:\n{}".format(duplicates))

    rows = []
    for cancer in sorted(frame["cancer"].dropna().unique()):
        cancer_df = frame[frame["cancer"] == cancer]
        proposed_df = cancer_df[cancer_df["experiment_id"] == args.proposed].set_index(["seed", "fold"])
        if proposed_df.empty:
            raise ValueError("No proposed rows for cancer {}".format(cancer))
        for comparator in args.comparators:
            comparator_df = cancer_df[cancer_df["experiment_id"] == comparator].set_index(["seed", "fold"])
            common_pairs = sorted(set(proposed_df.index).intersection(comparator_df.index))
            if not common_pairs:
                raise ValueError("No common seed/fold pairs for {} versus {} in {}".format(args.proposed, comparator, cancer))
            for metric in args.metrics:
                column = METRIC_COLUMNS[metric]
                differences = (
                    proposed_df.loc[common_pairs, column].astype(float).to_numpy()
                    - comparator_df.loc[common_pairs, column].astype(float).to_numpy()
                )
                ci_low, ci_high = bootstrap_ci(differences, args.n_boot, args.seed)
                rows.append(
                    {
                        "cancer": cancer,
                        "proposed": args.proposed,
                        "comparator": comparator,
                        "metric": metric,
                        "higher_is_better": metric != "ibs",
                        "n_seed_fold_pairs": len(common_pairs),
                        "seeds": ";".join(str(seed) for seed in sorted({seed for seed, _ in common_pairs})),
                        "mean_difference_proposed_minus_comparator": float(differences.mean()),
                        "ci95_low": float(ci_low),
                        "ci95_high": float(ci_high),
                        "sign_flip_p": sign_flip_pvalue(differences),
                        "seed_fold_pairs": ";".join("{}:{}".format(seed, fold) for seed, fold in common_pairs),
                        "paired_differences": ";".join("{:.6f}".format(value) for value in differences),
                    }
                )

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print("Wrote {} paired comparisons to {}".format(len(rows), out_path))


if __name__ == "__main__":
    main()
