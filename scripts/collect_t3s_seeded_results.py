import argparse
import re
from pathlib import Path

import pandas as pd


NAME_PATTERN = re.compile(
    r"^SEED(?P<seed>\d+)_(?P<experiment>B0|E2|REF|NORACE)_(?P<cancer>brca|lihc|coadread)_full5fold$",
    flags=re.IGNORECASE,
)


def find_test_result(run_root):
    candidates = sorted(run_root.rglob("test_result.csv"))
    if len(candidates) > 1:
        raise ValueError("Expected at most one test_result.csv under {}, found {}".format(run_root, len(candidates)))
    return candidates[0] if candidates else None


def main():
    parser = argparse.ArgumentParser(
        description="Collect seed/fold metrics from T3S B0/E2 or reference/no-race run directories."
    )
    parser.add_argument("--results_root", required=True)
    parser.add_argument("--out_csv", required=True)
    parser.add_argument(
        "--existing_seed1_csv",
        default=None,
        help="Optional existing per-fold CSV. Its B0/E2 rows are imported as seed=1 without retraining.",
    )
    parser.add_argument(
        "--require_complete",
        action="store_true",
        help="Fail when any matching run directory is incomplete instead of skipping it.",
    )
    args = parser.parse_args()

    rows = []
    matched_runs = 0
    skipped_runs = []
    for run_root in sorted(Path(args.results_root).iterdir()):
        if not run_root.is_dir():
            continue
        match = NAME_PATTERN.match(run_root.name)
        if not match:
            continue
        matched_runs += 1
        test_path = find_test_result(run_root)
        if test_path is None:
            skipped_runs.append({"run": run_root.name, "reason": "missing test_result.csv"})
            continue
        test_df = pd.read_csv(test_path)
        required = {"test_cindex", "test_cindex_ipcw", "test_IBS", "test_iauc"}
        missing = required.difference(test_df.columns)
        if missing:
            skipped_runs.append({"run": run_root.name, "reason": "missing metric columns: {}".format(sorted(missing))})
            continue
        if len(test_df) != 5:
            skipped_runs.append({"run": run_root.name, "reason": "expected five folds, found {}".format(len(test_df))})
            continue
        for fold, record in test_df.reset_index(drop=True).iterrows():
            rows.append(
                {
                    "cancer": match.group("cancer").upper(),
                    "experiment_id": match.group("experiment").upper(),
                    "seed": int(match.group("seed")),
                    "fold": int(fold),
                    "source_scope": "internal_results1",
                    "source_file": str(test_path),
                    "C-index": float(record["test_cindex"]),
                    "IPCW C-index": float(record["test_cindex_ipcw"]),
                    "IBS": float(record["test_IBS"]),
                    "iAUC": float(record["test_iauc"]),
                }
            )
    if args.existing_seed1_csv:
        existing = pd.read_csv(args.existing_seed1_csv)
        required = {"cancer", "experiment_id", "fold", "C-index", "IPCW C-index", "IBS", "iAUC"}
        missing = required.difference(existing.columns)
        if missing:
            raise ValueError(
                "{} is missing columns {}".format(args.existing_seed1_csv, sorted(missing))
            )
        existing = existing[existing["experiment_id"].isin(["B0", "E2"])].copy()
        existing["seed"] = 1
        existing["source_scope"] = "internal_results1"
        columns = [
            "cancer",
            "experiment_id",
            "seed",
            "fold",
            "source_scope",
            "source_file",
            "C-index",
            "IPCW C-index",
            "IBS",
            "iAUC",
        ]
        rows.extend(existing[columns].to_dict("records"))

    if not matched_runs and not args.existing_seed1_csv:
        raise FileNotFoundError(
            "No SEED{seed}_{B0|E2|REF|NORACE}_{cancer}_full5fold directories found."
        )
    if args.require_complete and skipped_runs:
        details = "; ".join("{} ({})".format(item["run"], item["reason"]) for item in skipped_runs)
        raise RuntimeError("Incomplete matching runs: {}".format(details))
    if not rows:
        raise FileNotFoundError("No complete fold metrics were found to collect.")
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output = pd.DataFrame(rows).sort_values(["cancer", "experiment_id", "seed", "fold"])
    output.to_csv(out_path, index=False)
    print("Collected {} fold rows from {} runs into {}".format(len(output), matched_runs, out_path))
    if skipped_runs:
        status_path = out_path.with_name("{}_incomplete_runs.csv".format(out_path.stem))
        pd.DataFrame(skipped_runs).to_csv(status_path, index=False)
        print("Skipped {} incomplete run(s); details saved to {}".format(len(skipped_runs), status_path))


if __name__ == "__main__":
    main()
