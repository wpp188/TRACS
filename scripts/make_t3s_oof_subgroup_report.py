import argparse
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sksurv.metrics import concordance_index_censored
from sksurv.exceptions import NoComparablePairException


def harrell_c_index(times, events, risks):
    times = np.asarray(times, dtype=float)
    events = np.asarray(events, dtype=int)
    risks = np.asarray(risks, dtype=float)
    if not events.any():
        return np.nan, 0
    try:
        c_index, concordant, discordant, tied_risk, tied_time = concordance_index_censored(
            events.astype(bool), times, risks
        )
    except (NoComparablePairException, ValueError):
        return np.nan, 0
    comparable = concordant + discordant + tied_risk
    return float(c_index), int(comparable)


def bootstrap_ci(group, n_boot, seed):
    rng = np.random.default_rng(seed)
    indexes = np.arange(len(group))
    estimates = []
    for _ in range(n_boot):
        sample = group.iloc[rng.choice(indexes, size=len(indexes), replace=True)]
        estimate, comparable = harrell_c_index(sample["event_time"], sample["event"], sample["risk"])
        if comparable:
            estimates.append(estimate)
    return (np.nan, np.nan) if not estimates else tuple(np.percentile(estimates, [2.5, 97.5]))


def extract_first(pattern, value):
    match = re.search(pattern, str(value), flags=re.IGNORECASE)
    return match.group(1).strip().lower() if match else "not_reported"


def prompt_groups(prompt_df):
    prompt_df = prompt_df.copy()
    prompt_df["case_id"] = prompt_df["patient_id"].astype(str).str[:12]
    prompt_df["sex"] = prompt_df["sex_template"].map(
        lambda value: extract_first(r"\b(female|male)\b", value)
    )
    prompt_df["age"] = pd.to_numeric(
        prompt_df["age_template"].map(lambda value: extract_first(r"(\d+)\s+years?\s+old", value)),
        errors="coerce",
    )
    prompt_df["age_group"] = np.where(prompt_df["age"].notna(), np.where(prompt_df["age"] <= 65, "<=65", ">65"), "not_reported")
    prompt_df["tumor_stage"] = prompt_df["tumorstage_template"].map(
        lambda value: extract_first(r"stage\s+([0-9ivx]+)", value).upper()
    )
    prompt_df["race"] = prompt_df["race_template"].map(
        lambda value: extract_first(r"the person is\s+(.+?)\.", value)
    )
    return prompt_df[["case_id", "sex", "age", "age_group", "tumor_stage", "race"]].drop_duplicates("case_id")


def main():
    parser = argparse.ArgumentParser(
        description="Build OOF T3S predictions from split pickles and calculate descriptive subgroup C-index values."
    )
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--prompt_csv", required=True)
    parser.add_argument("--cancer", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--min_n", type=int, default=20)
    parser.add_argument("--min_events", type=int, default=5)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    pickle_paths = sorted(run_dir.rglob("split_*_results.pkl"))
    if not pickle_paths:
        raise FileNotFoundError("No split_*_results.pkl files found under {}".format(run_dir))
    rows = []
    seen_cases = set()
    for pickle_path in pickle_paths:
        fold_match = re.search(r"split_(\d+)_results\.pkl$", pickle_path.name)
        fold = int(fold_match.group(1))
        with open(pickle_path, "rb") as handle:
            results = pickle.load(handle)
        for case_id, values in results.items():
            if case_id in seen_cases:
                raise ValueError("{} appears in more than one held-out fold".format(case_id))
            seen_cases.add(case_id)
            censorship = float(values["censorship"])
            rows.append(
                {
                    "cancer": args.cancer,
                    "fold": fold,
                    "case_id": case_id,
                    "event_time": float(values["time"]),
                    "censorship": censorship,
                    "event": int(censorship == 0.0),
                    "risk": float(values["risk"]),
                }
            )
    predictions = pd.DataFrame(rows).sort_values(["fold", "case_id"]).reset_index(drop=True)
    predictions = predictions.merge(prompt_groups(pd.read_csv(args.prompt_csv)), on="case_id", how="left", validate="one_to_one")

    subgroup_rows = []
    for group_column in ["sex", "age_group", "tumor_stage", "race"]:
        for group_value, group in predictions.groupby(group_column, dropna=False):
            group = group.dropna(subset=["event_time", "event", "risk"])
            n = len(group)
            events = int(group["event"].sum())
            row = {
                "cancer": args.cancer,
                "group_column": group_column,
                "group_value": group_value if pd.notna(group_value) else "not_reported",
                "n": n,
                "events": events,
            }
            if n < args.min_n or events < args.min_events:
                row.update({"c_index": "", "ci95_low": "", "ci95_high": "", "comparable_pairs": "", "status": "not_estimated_small_group"})
            else:
                c_index, comparable = harrell_c_index(group["event_time"], group["event"], group["risk"])
                ci_low, ci_high = bootstrap_ci(group, args.n_boot, args.seed)
                row.update({"c_index": c_index, "ci95_low": ci_low, "ci95_high": ci_high, "comparable_pairs": comparable, "status": "estimated"})
            subgroup_rows.append(row)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(out_dir / "{}_oof_predictions.csv".format(args.cancer.lower()), index=False)
    pd.DataFrame(subgroup_rows).to_csv(out_dir / "{}_subgroup_cindex.csv".format(args.cancer.lower()), index=False)
    print("Wrote {} OOF predictions and subgroup report to {}".format(len(predictions), out_dir))


if __name__ == "__main__":
    main()
