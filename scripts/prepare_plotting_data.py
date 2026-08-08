from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PLOT_DIR = ROOT / "绘图"

CLINICAL_CSV = ROOT / "outputs" / "tcga_brca_available_pt_subset" / "matched_clinical_for_training.csv"
METADATA_CSV = ROOT / "outputs" / "tcga_brca_available_pt_subset" / "matched_metadata_for_training.csv"
SMOKE_DIR = ROOT / "outputs" / "tcga_brst_virchow2_smoke"
SMOKE_LOG_CSV = SMOKE_DIR / "training_log.csv"
SMOKE_RISK_CSV = SMOKE_DIR / "risk_scores.csv"
SMOKE_METRICS_JSON = SMOKE_DIR / "metrics.json"
SMOKE_PATCH_CSV = SMOKE_DIR / "feature_summary.csv"
SPLIT_DIR = ROOT / "splits" / "5foldcv" / "tcga_brca_virchow2_available"

CASE_ID_PATTERN = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})")


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    unnamed = [col for col in df.columns if col.startswith("Unnamed:")]
    if unnamed:
        df = df.drop(columns=unnamed)
    return df


def extract_case_id(slide_id: str) -> str:
    if pd.isna(slide_id):
        return ""
    match = CASE_ID_PATTERN.match(str(slide_id))
    if match:
        return match.group(1)
    return str(slide_id).split(".")[0][:12]


def build_case_cohort() -> pd.DataFrame:
    clinical = clean_columns(pd.read_csv(CLINICAL_CSV))
    metadata = clean_columns(pd.read_csv(METADATA_CSV))

    metadata["case_id"] = metadata["slide_id"].map(extract_case_id)
    metadata["event"] = 1 - metadata["censorship"].astype(int)
    metadata["sex"] = metadata["is_female"].map({1: "female", 0: "male"}).fillna("unknown")
    metadata["survival_years"] = metadata["survival_months"] / 12.0

    cohort = metadata.merge(clinical, on="case_id", how="left", validate="1:1")
    cohort["grade"] = cohort["grade"].replace("", pd.NA).fillna("Missing")
    cohort["stage"] = cohort["stage"].replace("", pd.NA).fillna("Missing")
    cohort["subtype"] = cohort["subtype"].replace("", pd.NA).fillna("Missing")
    cohort["site"] = cohort["site"].astype(str)

    ordered_cols = [
        "case_id",
        "slide_id",
        "age",
        "sex",
        "site",
        "survival_months",
        "survival_years",
        "censorship",
        "event",
        "stage",
        "subtype",
        "grade",
    ]
    return cohort[ordered_cols].sort_values("case_id").reset_index(drop=True)


def build_category_counts(cohort: pd.DataFrame) -> pd.DataFrame:
    rows = []
    categories = ["stage", "subtype", "grade", "sex", "site", "censorship", "event"]
    total = len(cohort)
    for variable in categories:
        counts = cohort[variable].fillna("Missing").value_counts(dropna=False)
        for value, count in counts.items():
            rows.append(
                {
                    "variable": variable,
                    "value": value,
                    "count": int(count),
                    "proportion": round(float(count) / float(total), 6),
                }
            )
    return pd.DataFrame(rows).sort_values(["variable", "count", "value"], ascending=[True, False, True])


def build_survival_histogram(cohort: pd.DataFrame) -> pd.DataFrame:
    max_months = float(cohort["survival_months"].max())
    upper = int(math.ceil(max_months / 12.0) * 12)
    bins = list(range(0, upper + 12, 12))
    labels = [f"{start}-{end}" for start, end in zip(bins[:-1], bins[1:])]

    histogram = cohort.copy()
    histogram["month_bin"] = pd.cut(
        histogram["survival_months"],
        bins=bins,
        labels=labels,
        right=False,
        include_lowest=True,
    )
    summary = (
        histogram.groupby("month_bin", observed=False)
        .agg(
            count=("case_id", "count"),
            event_count=("event", "sum"),
            censored_count=("censorship", "sum"),
        )
        .reset_index()
    )
    summary["bin_start_month"] = [bins[i] for i in range(len(labels))]
    summary["bin_end_month"] = [bins[i + 1] for i in range(len(labels))]
    return summary[["month_bin", "bin_start_month", "bin_end_month", "count", "event_count", "censored_count"]]


def build_split_outputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    count_rows = []
    member_rows = []
    for split_csv in sorted(SPLIT_DIR.glob("splits_*.csv")):
        fold = split_csv.stem.replace("splits_", "")
        split_df = pd.read_csv(split_csv)
        for split_name in ["train", "val", "test"]:
            values = (
                split_df[split_name]
                .dropna()
                .astype(str)
                .map(str.strip)
            )
            values = values[values != ""]
            count_rows.append({"fold": int(fold), "split": split_name, "count": int(values.shape[0])})
            member_rows.extend({"fold": int(fold), "split": split_name, "case_id": case_id} for case_id in values.tolist())

    split_counts = pd.DataFrame(count_rows).sort_values(["fold", "split"]).reset_index(drop=True)
    split_members = pd.DataFrame(member_rows).sort_values(["fold", "split", "case_id"]).reset_index(drop=True)
    return split_counts, split_members


def build_smoke_metrics() -> pd.DataFrame:
    metrics = json.loads(SMOKE_METRICS_JSON.read_text(encoding="utf-8"))
    rows = []
    for key, value in metrics.items():
        if isinstance(value, list):
            value = json.dumps(value, ensure_ascii=False)
        rows.append({"metric": key, "value": value})
    return pd.DataFrame(rows)


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    cohort = build_case_cohort()
    category_counts = build_category_counts(cohort)
    survival_hist = build_survival_histogram(cohort)
    split_counts, split_members = build_split_outputs()

    smoke_log = pd.read_csv(SMOKE_LOG_CSV)
    smoke_risk = pd.read_csv(SMOKE_RISK_CSV)
    smoke_patch = pd.read_csv(SMOKE_PATCH_CSV)
    smoke_metrics = build_smoke_metrics()

    smoke_risk = smoke_risk.sort_values("risk", ascending=False).reset_index(drop=True)
    smoke_risk["risk_rank_desc"] = range(1, len(smoke_risk) + 1)
    smoke_risk_annotated = smoke_risk.merge(
        cohort[["case_id", "age", "sex", "site", "stage", "subtype", "survival_years"]],
        on="case_id",
        how="left",
    )

    smoke_patch_annotated = smoke_patch.merge(
        smoke_risk[["case_id", "split", "risk"]],
        on="case_id",
        how="left",
    ).merge(
        cohort[["case_id", "stage", "subtype", "survival_months"]],
        on="case_id",
        how="left",
    )

    manifest_rows = [
        {
            "file_name": "brca_training_case_cohort.csv",
            "description": "Case-level cohort table for BRCA training plots.",
            "source": str(METADATA_CSV),
        },
        {
            "file_name": "brca_category_counts.csv",
            "description": "Counts and proportions for stage, subtype, sex, site, event and censorship.",
            "source": str(CLINICAL_CSV),
        },
        {
            "file_name": "brca_survival_histogram_12m.csv",
            "description": "12-month survival histogram bins for cohort distribution plots.",
            "source": str(METADATA_CSV),
        },
        {
            "file_name": "brca_cv_split_counts.csv",
            "description": "Per-fold train/val/test sample counts.",
            "source": str(SPLIT_DIR),
        },
        {
            "file_name": "brca_cv_split_membership.csv",
            "description": "Per-fold case membership by train/val/test split.",
            "source": str(SPLIT_DIR),
        },
        {
            "file_name": "smoke_training_curve.csv",
            "description": "Epoch-level smoke training log for learning-curve plots.",
            "source": str(SMOKE_LOG_CSV),
        },
        {
            "file_name": "smoke_risk_scores_annotated.csv",
            "description": "Smoke test case-level risk scores with clinical annotations.",
            "source": str(SMOKE_RISK_CSV),
        },
        {
            "file_name": "smoke_metrics_summary.csv",
            "description": "Final smoke test metrics flattened into metric-value rows.",
            "source": str(SMOKE_METRICS_JSON),
        },
        {
            "file_name": "smoke_patch_summary_annotated.csv",
            "description": "Patch-count summary with split, risk, stage and subtype annotations.",
            "source": str(SMOKE_PATCH_CSV),
        },
    ]

    cohort.to_csv(PLOT_DIR / "brca_training_case_cohort.csv", index=False)
    category_counts.to_csv(PLOT_DIR / "brca_category_counts.csv", index=False)
    survival_hist.to_csv(PLOT_DIR / "brca_survival_histogram_12m.csv", index=False)
    split_counts.to_csv(PLOT_DIR / "brca_cv_split_counts.csv", index=False)
    split_members.to_csv(PLOT_DIR / "brca_cv_split_membership.csv", index=False)
    smoke_log.to_csv(PLOT_DIR / "smoke_training_curve.csv", index=False)
    smoke_risk_annotated.to_csv(PLOT_DIR / "smoke_risk_scores_annotated.csv", index=False)
    smoke_metrics.to_csv(PLOT_DIR / "smoke_metrics_summary.csv", index=False)
    smoke_patch_annotated.to_csv(PLOT_DIR / "smoke_patch_summary_annotated.csv", index=False)
    pd.DataFrame(manifest_rows).to_csv(PLOT_DIR / "plot_data_manifest.csv", index=False)


if __name__ == "__main__":
    main()
