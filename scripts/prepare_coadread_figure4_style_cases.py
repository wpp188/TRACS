"""Select four auditable COADREAD cases for reference-style attention visualization.

The selection is outcome-stratified, as in the reference paper: two long-
survival censored cases and two short-survival event cases. It does not inspect
attention values, patch appearance, or model predictions when choosing cases.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COHORT = "tcga_coadread_virchow2_available"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--wsi_dir", type=Path, required=True)
    parser.add_argument("--feature_h5_dir", type=Path, required=True)
    parser.add_argument("--thumbnail_dir", type=Path, required=True)
    parser.add_argument("--clinic_dir", type=Path, required=True)
    parser.add_argument("--gene_dir", type=Path, required=True)
    parser.add_argument("--long_min_months", type=float, default=60.0)
    parser.add_argument("--short_max_months", type=float, default=12.0)
    parser.add_argument("--num_per_group", type=int, default=2)
    parser.add_argument(
        "--out_csv",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "coadread_attention_cases" / "selected_cases.csv",
    )
    parser.add_argument("--audit_csv", type=Path, default=None)
    return parser.parse_args()


def slide_stem(slide_id: str) -> str:
    return Path(str(slide_id).strip()).stem


def single_slide_has_assets(row: pd.Series, args) -> bool:
    slide_ids = [item.strip() for item in str(row["slide_id"]).split(",") if item.strip()]
    if len(slide_ids) != 1:
        return False
    stem = slide_stem(slide_ids[0])
    return all(
        path.exists()
        for path in [
            args.wsi_dir / f"{stem}.pt",
            args.feature_h5_dir / f"{stem}.h5",
            args.thumbnail_dir / f"{stem}.jpg",
            args.clinic_dir / f"{row['case_id']}.pt",
            args.gene_dir / f"{row['case_id']}.pt",
        ]
    )


def test_fold_lookup(split_dir: Path) -> dict[str, list[int]]:
    output: dict[str, list[int]] = {}
    for fold in range(5):
        split = pd.read_csv(split_dir / f"splits_{fold}.csv")
        for case_id in split["test"].dropna().astype(str):
            output.setdefault(case_id, []).append(fold)
    return output


def add_audit_fields(metadata: pd.DataFrame, test_folds: dict[str, list[int]], args) -> pd.DataFrame:
    audit = metadata.copy()
    audit["test_folds"] = audit["case_id"].map(lambda case_id: ",".join(map(str, test_folds.get(case_id, []))))
    audit["n_test_folds"] = audit["case_id"].map(lambda case_id: len(test_folds.get(case_id, [])))
    audit["single_slide_complete_assets"] = audit.apply(lambda row: single_slide_has_assets(row, args), axis=1)
    audit["eligible_long_survival_censored"] = (
        audit["single_slide_complete_assets"]
        & audit["n_test_folds"].eq(1)
        & audit["censorship"].eq(1)
        & audit["survival_months"].ge(args.long_min_months)
    )
    audit["eligible_short_survival_event"] = (
        audit["single_slide_complete_assets"]
        & audit["n_test_folds"].eq(1)
        & audit["censorship"].eq(0)
        & audit["survival_months"].le(args.short_max_months)
    )
    return audit


def select_cases(audit: pd.DataFrame, args) -> pd.DataFrame:
    long_cases = audit.loc[audit["eligible_long_survival_censored"]].sort_values(
        ["survival_months", "case_id"], ascending=[False, True]
    )
    short_cases = audit.loc[audit["eligible_short_survival_event"]].sort_values(
        ["survival_months", "case_id"], ascending=[True, True]
    )
    if len(long_cases) < args.num_per_group or len(short_cases) < args.num_per_group:
        raise RuntimeError(
            "Insufficient eligible cases: long_survival_censored={}, short_survival_event={}".format(
                len(long_cases), len(short_cases)
            )
        )
    selected = pd.concat([long_cases.head(args.num_per_group), short_cases.head(args.num_per_group)], ignore_index=True)
    selected.insert(0, "display_group", ["long_survival_censored"] * args.num_per_group + ["short_survival_event"] * args.num_per_group)
    selected.insert(1, "selection_rank_within_group", list(range(1, args.num_per_group + 1)) * 2)
    selected["test_fold"] = selected["test_folds"].astype(int)
    selected["selection_rule"] = (
        "long: censored and survival_months >= {:.1f}; short: event and survival_months <= {:.1f}; "
        "within each group, sort by survival_months then case_id; no attention, image, or risk-score selection".format(
            args.long_min_months, args.short_max_months
        )
    )
    columns = [
        "display_group",
        "selection_rank_within_group",
        "case_id",
        "slide_id",
        "test_fold",
        "survival_months",
        "censorship",
        "selection_rule",
    ]
    return selected.loc[:, columns]


def main():
    args = parse_args()
    metadata_path = args.project_root / "datasets_csv" / "metadata" / f"{COHORT}.csv"
    split_dir = args.project_root / "splits" / "5foldcv" / COHORT
    metadata = pd.read_csv(metadata_path)
    if metadata["case_id"].duplicated().any():
        raise ValueError("Expected exactly one metadata row per case")
    audit = add_audit_fields(metadata, test_fold_lookup(split_dir), args)
    selected = select_cases(audit, args)
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.out_csv, index=False)
    audit_csv = args.audit_csv or args.out_csv.with_name("case_selection_audit.csv")
    audit.to_csv(audit_csv, index=False)
    print(f"Saved selected cases: {args.out_csv}")
    print(f"Saved selection audit: {audit_csv}")
    print(selected.to_string(index=False))


if __name__ == "__main__":
    main()
