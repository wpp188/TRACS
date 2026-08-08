from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "\u7ed8\u56fe\u7ed8\u56fe"


COHORTS = {
    "brca": {
        "label": "BRCA",
        "matched_metadata": ROOT / "outputs" / "tcga_brca_available_pt_subset" / "matched_metadata_for_training.csv",
        "matched_clinical": ROOT / "outputs" / "tcga_brca_available_pt_subset" / "matched_clinical_for_training.csv",
        "matched_prompt": ROOT / "outputs" / "tcga_brca_available_pt_subset" / "matched_prompt_for_conch.csv",
        "prepare_summary": ROOT / "outputs" / "tcga_brca_available_pt_subset" / "prepare_summary.json",
        "split_dir": ROOT / "splits" / "5foldcv" / "tcga_brca_virchow2_available",
        "feature_manifest": ROOT / "outputs" / "tcga_brca_available_pt_subset" / "available_pt_manifest.csv",
        "raw_copy_groups": {
            "dataset_inputs": [
                ROOT / "datasets_csv" / "metadata" / "tcga_brca_virchow2_available.csv",
                ROOT / "datasets_csv" / "clinical_data" / "tcga_brca_virchow2_available_clinical.csv",
                ROOT / "datasets_csv" / "prompt_generate" / "tcga_brca_virchow2_available_clinical_prompt_1.csv",
            ],
            "splits": list((ROOT / "splits" / "5foldcv" / "tcga_brca_virchow2_available").glob("splits_*.csv")),
            "outputs_available_pt_subset": list((ROOT / "outputs" / "tcga_brca_available_pt_subset").glob("*.*")),
            "outputs_virchow2_formal": list((ROOT / "outputs" / "tcga_brca_virchow2_formal").glob("*.*")),
            "outputs_smoke": [p for p in (ROOT / "outputs" / "tcga_brst_virchow2_smoke").glob("*.*") if p.suffix.lower() in {".csv", ".json"}],
            "outputs_h5_to_pt": list((ROOT / "outputs" / "tcga_brca_missing50_h5_to_pt").glob("*.*")),
            "results": list((ROOT / "results" / "drycheck_brca_available_survpcf").rglob("experiment.txt")),
        },
        "smoke_dir": ROOT / "outputs" / "tcga_brst_virchow2_smoke",
        "formal_dir": ROOT / "outputs" / "tcga_brca_virchow2_formal",
    },
    "lihc": {
        "label": "LIHC",
        "matched_metadata": ROOT / "outputs" / "tcga_lihc_available_pt_subset" / "matched_metadata_for_training.csv",
        "matched_clinical": ROOT / "outputs" / "tcga_lihc_available_pt_subset" / "matched_clinical_for_training.csv",
        "matched_prompt": ROOT / "outputs" / "tcga_lihc_available_pt_subset" / "matched_prompt_for_conch.csv",
        "prepare_summary": ROOT / "outputs" / "tcga_lihc_available_pt_subset" / "prepare_summary.json",
        "split_dir": ROOT / "splits" / "5foldcv" / "tcga_lihc_virchow2_available",
        "feature_manifest": ROOT / "outputs" / "tcga_lihc_available_pt_subset" / "available_pt_manifest.csv",
        "raw_copy_groups": {
            "dataset_inputs": [
                ROOT / "datasets_csv" / "metadata" / "tcga_lihc_virchow2_available.csv",
                ROOT / "datasets_csv" / "clinical_data" / "tcga_lihc_virchow2_available_clinical.csv",
                ROOT / "datasets_csv" / "prompt_generate" / "tcga_lihc_virchow2_available_clinical_prompt_1.csv",
            ],
            "splits": list((ROOT / "splits" / "5foldcv" / "tcga_lihc_virchow2_available").glob("splits_*.csv")),
            "outputs_available_pt_subset": list((ROOT / "outputs" / "tcga_lihc_available_pt_subset").glob("*.*")),
            "outputs_h5_to_pt": list((ROOT / "outputs" / "tcga_lihc_h5_to_pt").glob("*.*")),
        },
    },
}


def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    unnamed = [col for col in df.columns if col.startswith("Unnamed:")]
    if unnamed:
        df = df.drop(columns=unnamed)
    return df


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def numeric_binary(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def normalize_prompt_table(prompt_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    prompt_df = clean_columns(prompt_df)
    if "patient_id" in prompt_df.columns and "case_id" not in prompt_df.columns:
        prompt_df = prompt_df.rename(columns={"patient_id": "case_id"})

    template_cols = [col for col in prompt_df.columns if col != "case_id"]
    for col in template_cols:
        prompt_df[col] = prompt_df[col].fillna("").astype(str)

    prompt_df["combined_prompt"] = prompt_df[template_cols].apply(
        lambda row: " ".join([value.strip() for value in row if value.strip()]),
        axis=1,
    )
    prompt_df["prompt_char_count"] = prompt_df["combined_prompt"].str.len()
    prompt_df["prompt_word_count"] = prompt_df["combined_prompt"].str.split().str.len()
    prompt_df["prompt_template_count"] = prompt_df[template_cols].apply(
        lambda row: sum(1 for value in row if value.strip()),
        axis=1,
    )
    return prompt_df, template_cols


def merge_case_table(cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    metadata = clean_columns(pd.read_csv(cfg["matched_metadata"]))
    clinical = clean_columns(pd.read_csv(cfg["matched_clinical"]))
    prompt, template_cols = normalize_prompt_table(pd.read_csv(cfg["matched_prompt"]))

    case_table = metadata.merge(clinical, on="case_id", how="left", validate="1:1")
    case_table = case_table.merge(
        prompt[["case_id", "combined_prompt", "prompt_char_count", "prompt_word_count", "prompt_template_count"] + template_cols],
        on="case_id",
        how="left",
        validate="1:1",
    )

    case_table["cohort"] = cfg["label"]
    case_table["sex"] = case_table["is_female"].map({1: "female", 0: "male"}).fillna("unknown")
    if "censorship" in case_table.columns:
        case_table["censorship"] = numeric_binary(case_table["censorship"])
        case_table["event"] = 1 - case_table["censorship"]
    if "censorship_dss" in case_table.columns:
        case_table["censorship_dss"] = numeric_binary(case_table["censorship_dss"])
        case_table["event_dss"] = 1 - case_table["censorship_dss"]
    if "censorship_pfs" in case_table.columns:
        case_table["censorship_pfs"] = numeric_binary(case_table["censorship_pfs"])
        case_table["event_pfs"] = 1 - case_table["censorship_pfs"]
    case_table["survival_years"] = case_table["survival_months"] / 12.0
    if "survival_months_dss" in case_table.columns:
        case_table["survival_years_dss"] = case_table["survival_months_dss"] / 12.0
    if "survival_months_pfs" in case_table.columns:
        case_table["survival_years_pfs"] = case_table["survival_months_pfs"] / 12.0

    for col in ["stage", "subtype", "grade", "site", "oncotree_code"]:
        if col in case_table.columns:
            case_table[col] = case_table[col].fillna("Missing").replace("", "Missing")

    case_table = case_table.sort_values("case_id").reset_index(drop=True)
    return case_table, prompt, template_cols


def build_category_counts(case_table: pd.DataFrame) -> pd.DataFrame:
    variables = [
        "stage",
        "subtype",
        "grade",
        "sex",
        "site",
        "oncotree_code",
        "censorship",
        "event",
        "censorship_dss",
        "event_dss",
        "censorship_pfs",
        "event_pfs",
    ]

    rows = []
    total = len(case_table)
    for variable in variables:
        if variable not in case_table.columns:
            continue
        series = case_table[variable].copy()
        series = series.fillna("Missing").astype(str).replace({"": "Missing"})
        counts = series.value_counts(dropna=False)
        for value, count in counts.items():
            rows.append(
                {
                    "cohort": case_table["cohort"].iloc[0],
                    "variable": variable,
                    "value": value,
                    "count": int(count),
                    "proportion": round(float(count) / float(total), 6),
                }
            )
    return pd.DataFrame(rows).sort_values(["variable", "count", "value"], ascending=[True, False, True])


def build_numeric_summary(case_table: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "age",
        "survival_months",
        "survival_years",
        "survival_months_dss",
        "survival_years_dss",
        "survival_months_pfs",
        "survival_years_pfs",
        "prompt_char_count",
        "prompt_word_count",
        "prompt_template_count",
    ]
    rows = []
    for metric in metrics:
        if metric not in case_table.columns:
            continue
        series = pd.to_numeric(case_table[metric], errors="coerce").dropna()
        if series.empty:
            continue
        rows.append(
            {
                "cohort": case_table["cohort"].iloc[0],
                "metric": metric,
                "count": int(series.count()),
                "mean": round(float(series.mean()), 6),
                "median": round(float(series.median()), 6),
                "min": round(float(series.min()), 6),
                "max": round(float(series.max()), 6),
                "std": round(float(series.std(ddof=0)), 6),
            }
        )
    return pd.DataFrame(rows)


def build_histogram(series: pd.Series, bin_width: int, value_name: str) -> tuple[list[int], list[str]]:
    min_value = float(series.min())
    max_value = float(series.max())
    lower = int(math.floor(min_value / bin_width) * bin_width)
    upper = int(math.ceil(max_value / bin_width) * bin_width) + bin_width
    bins = list(range(lower, upper + bin_width, bin_width))
    labels = [f"{start}-{end}" for start, end in zip(bins[:-1], bins[1:])]
    return bins, labels


def build_age_histogram(case_table: pd.DataFrame) -> pd.DataFrame:
    age_series = pd.to_numeric(case_table["age"], errors="coerce").dropna()
    bins, labels = build_histogram(age_series, bin_width=5, value_name="age")
    tmp = case_table.copy()
    tmp["age_bin"] = pd.cut(tmp["age"], bins=bins, labels=labels, right=False, include_lowest=True)
    out = tmp.groupby("age_bin", observed=False).agg(count=("case_id", "count")).reset_index()
    out["bin_start_age"] = [bins[i] for i in range(len(labels))]
    out["bin_end_age"] = [bins[i + 1] for i in range(len(labels))]
    out["cohort"] = case_table["cohort"].iloc[0]
    return out[["cohort", "age_bin", "bin_start_age", "bin_end_age", "count"]]


def build_survival_histograms(case_table: pd.DataFrame) -> pd.DataFrame:
    endpoint_map = [
        ("os", "survival_months", "censorship", "event"),
        ("dss", "survival_months_dss", "censorship_dss", "event_dss"),
        ("pfs", "survival_months_pfs", "censorship_pfs", "event_pfs"),
    ]

    rows = []
    for endpoint, time_col, censor_col, event_col in endpoint_map:
        if time_col not in case_table.columns:
            continue
        series = pd.to_numeric(case_table[time_col], errors="coerce").dropna()
        if series.empty:
            continue
        bins, labels = build_histogram(series, bin_width=12, value_name=time_col)
        tmp = case_table.copy()
        tmp["time_bin"] = pd.cut(tmp[time_col], bins=bins, labels=labels, right=False, include_lowest=True)
        agg_map = {"count": ("case_id", "count")}
        if event_col in tmp.columns:
            agg_map["event_count"] = (event_col, "sum")
        if censor_col in tmp.columns:
            agg_map["censored_count"] = (censor_col, "sum")
        grouped = tmp.groupby("time_bin", observed=False).agg(**agg_map).reset_index()
        grouped["cohort"] = case_table["cohort"].iloc[0]
        grouped["endpoint"] = endpoint
        grouped["bin_start_month"] = [bins[i] for i in range(len(labels))]
        grouped["bin_end_month"] = [bins[i + 1] for i in range(len(labels))]
        rows.append(grouped)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def build_split_tables(split_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    count_rows = []
    member_rows = []
    for split_csv in sorted(split_dir.glob("splits_*.csv")):
        fold = int(split_csv.stem.replace("splits_", ""))
        split_df = pd.read_csv(split_csv)
        for split_name in ["train", "val", "test"]:
            values = split_df[split_name].dropna().astype(str).map(str.strip)
            values = values[values != ""]
            count_rows.append({"fold": fold, "split": split_name, "count": int(values.shape[0])})
            member_rows.extend({"fold": fold, "split": split_name, "case_id": value} for value in values.tolist())
    return (
        pd.DataFrame(count_rows).sort_values(["fold", "split"]).reset_index(drop=True),
        pd.DataFrame(member_rows).sort_values(["fold", "split", "case_id"]).reset_index(drop=True),
    )


def build_prepare_summary_tables(summary_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    overview_rows = []
    for key, value in payload.items():
        if isinstance(value, (dict, list)):
            continue
        overview_rows.append({"metric": key, "value": value})

    split_rows = []
    for item in payload.get("split_summary", []):
        split_file = item.get("split_file", "")
        for split_name in ["train", "val", "test"]:
            split_rows.append(
                {
                    "split_file": split_file,
                    "split": split_name,
                    "source_count": item.get("source_counts", {}).get(split_name),
                    "kept_count": item.get("kept_counts", {}).get(split_name),
                    "missing_count": item.get("missing_counts", {}).get(split_name),
                }
            )
    return pd.DataFrame(overview_rows), pd.DataFrame(split_rows)


def build_prompt_summary(case_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ["prompt_char_count", "prompt_word_count", "prompt_template_count"]:
        if metric not in case_table.columns:
            continue
        series = pd.to_numeric(case_table[metric], errors="coerce").dropna()
        rows.append(
            {
                "cohort": case_table["cohort"].iloc[0],
                "metric": metric,
                "mean": round(float(series.mean()), 6),
                "median": round(float(series.median()), 6),
                "min": round(float(series.min()), 6),
                "max": round(float(series.max()), 6),
            }
        )
    return pd.DataFrame(rows)


def build_standard_feature_manifest(cohort_key: str, manifest_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = clean_columns(pd.read_csv(manifest_path))
    if cohort_key == "brca":
        standardized = raw.rename(
            columns={
                "feature_stem": "feature_id",
                "feature_file": "feature_file",
                "exact_slide_id_match": "exact_match",
                "usable_for_current_run": "usable_for_current_run",
            }
        )[
            [
                "case_id",
                "feature_id",
                "feature_file",
                "match_level",
                "exact_match",
                "in_source_metadata",
                "in_source_clinical",
                "in_source_prompt",
                "usable_for_current_run",
            ]
        ]
    else:
        standardized = raw.rename(
            columns={
                "slide_stem": "feature_id",
                "pt_file": "feature_file",
                "exact_author_slide_match": "exact_match",
            }
        )[
            [
                "case_id",
                "feature_id",
                "feature_file",
                "exact_match",
                "usable_for_current_run",
            ]
        ]
        standardized["match_level"] = "slide_id_exact"
        standardized["in_source_metadata"] = standardized["usable_for_current_run"]
        standardized["in_source_clinical"] = standardized["usable_for_current_run"]
        standardized["in_source_prompt"] = standardized["usable_for_current_run"]
        standardized = standardized[
            [
                "case_id",
                "feature_id",
                "feature_file",
                "match_level",
                "exact_match",
                "in_source_metadata",
                "in_source_clinical",
                "in_source_prompt",
                "usable_for_current_run",
            ]
        ]

    for col in ["exact_match", "in_source_metadata", "in_source_clinical", "in_source_prompt", "usable_for_current_run"]:
        standardized[col] = standardized[col].astype(str)

    count_rows = []
    for variable in ["match_level", "exact_match", "in_source_metadata", "in_source_clinical", "in_source_prompt", "usable_for_current_run"]:
        counts = standardized[variable].fillna("Missing").astype(str).value_counts(dropna=False)
        total = len(standardized)
        for value, count in counts.items():
            count_rows.append(
                {
                    "variable": variable,
                    "value": value,
                    "count": int(count),
                    "proportion": round(float(count) / float(total), 6),
                }
            )
    flag_counts = pd.DataFrame(count_rows).sort_values(["variable", "count", "value"], ascending=[True, False, True])

    case_counts = (
        standardized.groupby("case_id")
        .agg(
            n_feature_files=("feature_id", "count"),
            n_exact_match=("exact_match", lambda x: int((x.astype(str) == "True").sum())),
            n_usable=("usable_for_current_run", lambda x: int((x.astype(str) == "True").sum())),
        )
        .reset_index()
        .sort_values(["n_feature_files", "case_id"], ascending=[False, True])
    )
    return standardized.sort_values(["case_id", "feature_id"]).reset_index(drop=True), flag_counts, case_counts


def copy_raw_files(dest_root: Path, copy_groups: dict[str, list[Path]]) -> list[dict[str, str]]:
    manifest_rows = []
    for group_name, paths in copy_groups.items():
        group_dir = ensure_dir(dest_root / group_name)
        for source in sorted(paths, key=lambda p: str(p)):
            if not source.exists() or source.is_dir():
                continue
            target = group_dir / source.name
            shutil.copy2(source, target)
            manifest_rows.append(
                {
                    "group": group_name,
                    "file_name": target.name,
                    "source_path": str(source),
                    "copied_path": str(target),
                }
            )
    return manifest_rows


def export_smoke_outputs(brca_case_table: pd.DataFrame, cfg: dict, curated_dir: Path) -> list[dict[str, str]]:
    smoke_dir = cfg["smoke_dir"]
    manifest_rows = []

    training_log = pd.read_csv(smoke_dir / "training_log.csv")
    training_log_path = curated_dir / "brca_smoke_training_curve.csv"
    training_log.to_csv(training_log_path, index=False)
    manifest_rows.append({"section": "training", "file_name": training_log_path.name, "description": "Epoch-level smoke training curve data."})

    risk_df = pd.read_csv(smoke_dir / "risk_scores.csv")
    risk_df["risk_rank_desc"] = range(1, len(risk_df) + 1)
    risk_annotated = risk_df.merge(
        brca_case_table[
            [
                "case_id",
                "age",
                "sex",
                "site",
                "stage",
                "subtype",
                "grade",
                "survival_years",
            ]
        ],
        on="case_id",
        how="left",
    )
    risk_path = curated_dir / "brca_smoke_risk_scores_annotated.csv"
    risk_annotated.to_csv(risk_path, index=False)
    manifest_rows.append({"section": "training", "file_name": risk_path.name, "description": "Smoke-test risk scores with clinical annotations."})

    feature_summary = pd.read_csv(smoke_dir / "feature_summary.csv")
    patch_annotated = feature_summary.merge(
        risk_df[["case_id", "split", "risk"]],
        on="case_id",
        how="left",
    ).merge(
        brca_case_table[["case_id", "stage", "subtype", "grade", "survival_months"]],
        on="case_id",
        how="left",
    )
    patch_path = curated_dir / "brca_smoke_patch_summary_annotated.csv"
    patch_annotated.to_csv(patch_path, index=False)
    manifest_rows.append({"section": "training", "file_name": patch_path.name, "description": "Patch summary with split and clinical annotations."})

    metrics = json.loads((smoke_dir / "metrics.json").read_text(encoding="utf-8"))
    metric_rows = []
    for key, value in metrics.items():
        if isinstance(value, list):
            value = json.dumps(value, ensure_ascii=False)
        metric_rows.append({"metric": key, "value": value})
    metrics_path = curated_dir / "brca_smoke_metrics_summary.csv"
    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
    manifest_rows.append({"section": "training", "file_name": metrics_path.name, "description": "Flattened smoke-test metrics."})

    if (smoke_dir / "alignment_table.csv").exists():
        alignment_path = curated_dir / "brca_smoke_alignment_table.csv"
        pd.read_csv(smoke_dir / "alignment_table.csv").to_csv(alignment_path, index=False)
        manifest_rows.append({"section": "training", "file_name": alignment_path.name, "description": "Smoke-test alignment table."})

    return manifest_rows


def export_formal_brca_outputs(cfg: dict, curated_dir: Path) -> list[dict[str, str]]:
    formal_dir = cfg["formal_dir"]
    manifest_rows = []
    for name, desc in [
        ("alignment_table.csv", "Formal BRCA alignment table between source slides and feature files."),
        ("all_scanned_features.csv", "All scanned BRCA feature files for formal preparation."),
    ]:
        source = formal_dir / name
        if source.exists():
            target = curated_dir / f"brca_formal_{name}"
            pd.read_csv(source).to_csv(target, index=False)
            manifest_rows.append({"section": "preprocessing", "file_name": target.name, "description": desc})
    if (formal_dir / "missing_cases.json").exists():
        shutil.copy2(formal_dir / "missing_cases.json", curated_dir / "brca_formal_missing_cases.json")
        manifest_rows.append({"section": "preprocessing", "file_name": "brca_formal_missing_cases.json", "description": "Missing BRCA formal cases."})
    if (formal_dir / "prepare_summary.json").exists():
        shutil.copy2(formal_dir / "prepare_summary.json", curated_dir / "brca_formal_prepare_summary.json")
        manifest_rows.append({"section": "preprocessing", "file_name": "brca_formal_prepare_summary.json", "description": "BRCA formal preparation summary."})
    return manifest_rows


def write_root_readme(out_dir: Path) -> None:
    readme = """# Paper Plot Data\n\nThis folder contains BRCA and LIHC plotting-ready tables for paper figures.\n\nStructure:\n- `BRCA/curated`: cleaned tables for direct plotting.\n- `BRCA/raw`: copied source tables from outputs/datasets/splits.\n- `LIHC/curated`: cleaned tables for direct plotting.\n- `LIHC/raw`: copied source tables from outputs/datasets/splits.\n- `combined`: cross-cohort summary tables.\n"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    ensure_dir(OUT_DIR)
    write_root_readme(OUT_DIR)

    combined_overview_rows = []
    combined_category_frames = []
    combined_prompt_frames = []
    combined_split_frames = []
    root_manifest_rows = []

    case_tables: dict[str, pd.DataFrame] = {}

    for cohort_key, cfg in COHORTS.items():
        cohort_root = ensure_dir(OUT_DIR / cfg["label"])
        curated_dir = ensure_dir(cohort_root / "curated")
        raw_dir = ensure_dir(cohort_root / "raw")

        case_table, prompt_table, template_cols = merge_case_table(cfg)
        case_tables[cohort_key] = case_table

        category_counts = build_category_counts(case_table)
        numeric_summary = build_numeric_summary(case_table)
        age_hist = build_age_histogram(case_table)
        survival_hist = build_survival_histograms(case_table)
        split_counts, split_members = build_split_tables(cfg["split_dir"])
        summary_overview, split_source_vs_kept = build_prepare_summary_tables(cfg["prepare_summary"])
        prompt_summary = build_prompt_summary(case_table)
        feature_manifest, feature_flag_counts, feature_case_counts = build_standard_feature_manifest(cohort_key, cfg["feature_manifest"])

        prompt_case_table = prompt_table.sort_values("case_id").reset_index(drop=True)

        outputs = {
            f"{cohort_key}_case_table.csv": case_table,
            f"{cohort_key}_category_counts.csv": category_counts,
            f"{cohort_key}_numeric_summary.csv": numeric_summary,
            f"{cohort_key}_age_histogram_5y.csv": age_hist,
            f"{cohort_key}_survival_histogram_12m.csv": survival_hist,
            f"{cohort_key}_split_counts.csv": split_counts,
            f"{cohort_key}_split_membership.csv": split_members,
            f"{cohort_key}_prepare_summary_overview.csv": summary_overview,
            f"{cohort_key}_split_source_vs_kept.csv": split_source_vs_kept,
            f"{cohort_key}_prompt_case_table.csv": prompt_case_table,
            f"{cohort_key}_prompt_summary.csv": prompt_summary,
            f"{cohort_key}_feature_manifest_standardized.csv": feature_manifest,
            f"{cohort_key}_feature_flag_counts.csv": feature_flag_counts,
            f"{cohort_key}_feature_case_counts.csv": feature_case_counts,
        }

        for file_name, df in outputs.items():
            if df.empty:
                continue
            df.to_csv(curated_dir / file_name, index=False)
            root_manifest_rows.append(
                {
                    "cohort": cfg["label"],
                    "section": "curated",
                    "file_name": file_name,
                    "path": str(curated_dir / file_name),
                }
            )

        cohort_summary = {
            "cohort": cfg["label"],
            "n_cases": int(case_table["case_id"].nunique()),
            "n_slides": int(case_table["slide_id"].nunique()) if "slide_id" in case_table.columns else int(case_table["case_id"].nunique()),
            "n_events_os": int(case_table["event"].sum()) if "event" in case_table.columns else None,
            "n_censored_os": int(case_table["censorship"].sum()) if "censorship" in case_table.columns else None,
            "min_age": float(case_table["age"].min()),
            "max_age": float(case_table["age"].max()),
            "min_survival_months": float(case_table["survival_months"].min()),
            "max_survival_months": float(case_table["survival_months"].max()),
            "mean_prompt_char_count": round(float(case_table["prompt_char_count"].mean()), 6),
        }
        write_json(curated_dir / f"{cohort_key}_cohort_summary.json", cohort_summary)
        root_manifest_rows.append(
            {
                "cohort": cfg["label"],
                "section": "curated",
                "file_name": f"{cohort_key}_cohort_summary.json",
                "path": str(curated_dir / f"{cohort_key}_cohort_summary.json"),
            }
        )

        raw_manifest_rows = copy_raw_files(raw_dir, cfg["raw_copy_groups"])
        pd.DataFrame(raw_manifest_rows).to_csv(cohort_root / "raw_file_manifest.csv", index=False)
        root_manifest_rows.append(
            {
                "cohort": cfg["label"],
                "section": "raw",
                "file_name": "raw_file_manifest.csv",
                "path": str(cohort_root / "raw_file_manifest.csv"),
            }
        )

        if cohort_key == "brca":
            for row in export_smoke_outputs(case_table, cfg, curated_dir):
                root_manifest_rows.append({"cohort": cfg["label"], "section": row["section"], "file_name": row["file_name"], "path": str(curated_dir / row["file_name"])})
            for row in export_formal_brca_outputs(cfg, curated_dir):
                root_manifest_rows.append({"cohort": cfg["label"], "section": row["section"], "file_name": row["file_name"], "path": str(curated_dir / row["file_name"])})

        combined_overview_rows.append(cohort_summary)
        if not category_counts.empty:
            combined_category_frames.append(category_counts)
        if not prompt_summary.empty:
            combined_prompt_frames.append(prompt_summary)
        if not split_counts.empty:
            split_counts = split_counts.copy()
            split_counts["cohort"] = cfg["label"]
            combined_split_frames.append(split_counts)

    combined_dir = ensure_dir(OUT_DIR / "combined")
    if combined_overview_rows:
        pd.DataFrame(combined_overview_rows).to_csv(combined_dir / "cohort_overview_summary.csv", index=False)
    if combined_category_frames:
        pd.concat(combined_category_frames, ignore_index=True).to_csv(combined_dir / "category_counts_long.csv", index=False)
    if combined_prompt_frames:
        pd.concat(combined_prompt_frames, ignore_index=True).to_csv(combined_dir / "prompt_summary_long.csv", index=False)
    if combined_split_frames:
        pd.concat(combined_split_frames, ignore_index=True).to_csv(combined_dir / "split_counts_long.csv", index=False)

    pd.DataFrame(root_manifest_rows).sort_values(["cohort", "section", "file_name"]).to_csv(OUT_DIR / "plot_data_manifest.csv", index=False)


if __name__ == "__main__":
    main()
