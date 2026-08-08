import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


PROMPT_COLUMNS = [
    "subtype_template",
    "age_template",
    "sex_template",
    "tumorstage_template",
    "stageedition_template",
    "race_template",
]


def infer_case_id(stem):
    if stem.startswith("TCGA-") and len(stem) >= 12:
        return stem[:12]
    return None


def scan_pt_files(feature_dir):
    rows = []
    for path in sorted(Path(feature_dir).glob("*.pt")):
        case_id = infer_case_id(path.stem)
        if case_id is None:
            rows.append(
                {
                    "case_id": "",
                    "feature_stem": path.stem,
                    "feature_file": str(path),
                    "match_level": "unrecognized",
                }
            )
            continue
        rows.append(
            {
                "case_id": case_id,
                "feature_stem": path.stem,
                "feature_file": str(path),
                "match_level": "case_id",
            }
        )
    return pd.DataFrame(rows)


def write_filtered_splits(source_split_dir, out_split_dir, available_cases):
    source_split_dir = Path(source_split_dir)
    out_split_dir = Path(out_split_dir)
    out_split_dir.mkdir(parents=True, exist_ok=True)
    available_cases = set(available_cases)

    split_files = sorted(source_split_dir.glob("splits_*.csv"))
    if not split_files:
        raise FileNotFoundError(f"No split files found in {source_split_dir}")

    split_summary = []
    for split_file in split_files:
        split_df = pd.read_csv(split_file)
        out = {}
        before = {}
        after = {}
        missing = {}
        for key in ["train", "val", "test"]:
            source_cases = split_df[key].dropna().astype(str)
            before[key] = int(len(source_cases))
            out[key] = source_cases[source_cases.isin(available_cases)].reset_index(drop=True)
            after[key] = int(len(out[key]))
            missing[key] = int(before[key] - after[key])

        pd.DataFrame({"train": out["train"], "val": out["val"], "test": out["test"]}).to_csv(
            out_split_dir / split_file.name,
            index=False,
        )
        split_summary.append(
            {
                "split_file": split_file.name,
                "source_counts": before,
                "kept_counts": after,
                "missing_counts": missing,
            }
        )
    return split_summary


def main():
    parser = argparse.ArgumentParser(
        description="Build a TCGA-BRCA subset from currently available .pt features without modifying source tables."
    )
    parser.add_argument("--feature_dir", default="data/tcga_brca/pt")
    parser.add_argument("--study", default="tcga_brca_virchow2_available")
    parser.add_argument("--source_metadata", default="datasets_csv/yuanshi/metadata/tcga_brca.csv")
    parser.add_argument("--source_clinical", default="datasets_csv/yuanshi/clinical_data/tcga_brca_clinical.csv")
    parser.add_argument(
        "--source_prompt_csv",
        default="datasets_csv/yuanshi/prompt_generate/1_template/tcga_brca_clinical_prompt_1.csv",
    )
    parser.add_argument("--source_split_dir", default="splits/5foldcv/tcga_brca")
    parser.add_argument("--which_splits", default="5foldcv")
    parser.add_argument("--out_dir", default="outputs/tcga_brca_available_pt_subset")
    args = parser.parse_args()

    root = Path.cwd()
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_df = scan_pt_files(root / args.feature_dir)
    if feature_df.empty:
        raise FileNotFoundError(f"No .pt files found under {root / args.feature_dir}")
    recognized_features = feature_df[feature_df["case_id"] != ""].copy()

    metadata = pd.read_csv(root / args.source_metadata)
    clinical = pd.read_csv(root / args.source_clinical)
    prompt = pd.read_csv(root / args.source_prompt_csv)

    metadata_cases = set(metadata["case_id"].astype(str))
    clinical_cases = set(clinical["case_id"].astype(str))
    prompt_cases = set(prompt["patient_id"].astype(str))
    feature_cases = set(recognized_features["case_id"].astype(str))

    usable_cases = sorted(feature_cases & metadata_cases & clinical_cases & prompt_cases)
    source_cases = sorted(metadata_cases)

    metadata_slide_stems = set(metadata["slide_id"].astype(str).str.replace(".svs", "", regex=False))
    recognized_features["exact_slide_id_match"] = recognized_features["feature_stem"].isin(metadata_slide_stems)
    recognized_features["in_source_metadata"] = recognized_features["case_id"].isin(metadata_cases)
    recognized_features["in_source_clinical"] = recognized_features["case_id"].isin(clinical_cases)
    recognized_features["in_source_prompt"] = recognized_features["case_id"].isin(prompt_cases)
    recognized_features["usable_for_current_run"] = recognized_features["case_id"].isin(usable_cases)

    # Keep one row per currently usable feature file. The original source metadata is never modified.
    source_by_case = metadata.drop_duplicates("case_id").set_index("case_id")
    prepared_rows = []
    for _, feature_row in recognized_features[recognized_features["usable_for_current_run"]].iterrows():
        case_id = feature_row["case_id"]
        row = source_by_case.loc[case_id].copy()
        row["case_id"] = case_id
        row["original_slide_id"] = row.get("slide_id", "")
        row["slide_id"] = feature_row["feature_stem"] + ".svs"
        row["feature_file"] = feature_row["feature_stem"] + ".pt"
        row["feature_match_level"] = "exact_slide_id" if feature_row["exact_slide_id_match"] else "case_id_only"
        if "site" not in row or pd.isna(row["site"]):
            row["site"] = case_id[5:7]
        if "oncotree_code" in row and pd.isna(row["oncotree_code"]):
            row["oncotree_code"] = "BRCA"
        prepared_rows.append(row)

    prepared_metadata = pd.DataFrame(prepared_rows).reset_index(drop=True)
    prepared_metadata = prepared_metadata.sort_values(["case_id", "feature_file"]).reset_index(drop=True)

    out_metadata = root / "datasets_csv" / "metadata" / f"{args.study}.csv"
    out_metadata.parent.mkdir(parents=True, exist_ok=True)
    prepared_metadata.to_csv(out_metadata, index=False)

    prepared_clinical = (
        clinical[clinical["case_id"].isin(usable_cases)]
        .drop_duplicates("case_id")
        .sort_values("case_id")
        .reset_index(drop=True)
    )
    out_clinical = root / "datasets_csv" / "clinical_data" / f"{args.study}_clinical.csv"
    out_clinical.parent.mkdir(parents=True, exist_ok=True)
    prepared_clinical.to_csv(out_clinical, index=False)

    prepared_prompt = (
        prompt[prompt["patient_id"].isin(usable_cases)]
        .drop_duplicates("patient_id")
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    missing_prompt_cols = [col for col in ["patient_id"] + PROMPT_COLUMNS if col not in prepared_prompt.columns]
    if missing_prompt_cols:
        raise ValueError(f"Prompt CSV is missing required columns: {missing_prompt_cols}")
    out_prompt = root / "datasets_csv" / "prompt_generate" / f"{args.study}_clinical_prompt_1.csv"
    out_prompt.parent.mkdir(parents=True, exist_ok=True)
    prepared_prompt.to_csv(out_prompt, index=False)

    out_split_dir = root / "splits" / args.which_splits / args.study
    split_summary = write_filtered_splits(root / args.source_split_dir, out_split_dir, usable_cases)

    missing_source_cases = sorted(set(source_cases) - set(usable_cases))
    feature_cases_not_in_source = sorted(feature_cases - metadata_cases)
    feature_cases_missing_clinical = sorted(feature_cases - clinical_cases)
    feature_cases_missing_prompt = sorted(feature_cases - prompt_cases)

    source_metadata_missing = metadata[metadata["case_id"].isin(missing_source_cases)].copy()
    source_metadata_missing.to_csv(out_dir / "source_metadata_cases_missing_available_pt.csv", index=False)

    recognized_features.to_csv(out_dir / "available_pt_manifest.csv", index=False)
    prepared_metadata.to_csv(out_dir / "matched_metadata_for_training.csv", index=False)
    prepared_clinical.to_csv(out_dir / "matched_clinical_for_training.csv", index=False)
    prepared_prompt.to_csv(out_dir / "matched_prompt_for_conch.csv", index=False)

    pd.DataFrame({"case_id": feature_cases_not_in_source}).to_csv(
        out_dir / "available_pt_cases_not_in_source_metadata.csv",
        index=False,
    )
    pd.DataFrame({"case_id": feature_cases_missing_clinical}).to_csv(
        out_dir / "available_pt_cases_missing_source_clinical.csv",
        index=False,
    )
    pd.DataFrame({"case_id": feature_cases_missing_prompt}).to_csv(
        out_dir / "available_pt_cases_missing_source_prompt.csv",
        index=False,
    )

    feature_case_counts = recognized_features.groupby("case_id").size().rename("n_available_pt").reset_index()
    source_slide_counts = metadata.groupby("case_id").size().rename("n_source_slides").reset_index()
    case_count_compare = source_slide_counts.merge(feature_case_counts, on="case_id", how="outer").fillna(0)
    case_count_compare["n_source_slides"] = case_count_compare["n_source_slides"].astype(int)
    case_count_compare["n_available_pt"] = case_count_compare["n_available_pt"].astype(int)
    case_count_compare["status"] = np.select(
        [
            case_count_compare["n_available_pt"] == 0,
            case_count_compare["n_available_pt"] < case_count_compare["n_source_slides"],
            case_count_compare["n_available_pt"] == case_count_compare["n_source_slides"],
            case_count_compare["n_available_pt"] > case_count_compare["n_source_slides"],
        ],
        ["missing_all_pt", "fewer_pt_than_source_slides", "same_count", "more_pt_than_source_slides"],
        default="unknown",
    )
    case_count_compare.to_csv(out_dir / "case_level_count_compare.csv", index=False)

    summary = {
        "study": args.study,
        "feature_dir": str(root / args.feature_dir),
        "source_metadata": str(root / args.source_metadata),
        "source_clinical": str(root / args.source_clinical),
        "source_prompt_csv": str(root / args.source_prompt_csv),
        "source_split_dir": str(root / args.source_split_dir),
        "n_available_pt_files": int(len(feature_df)),
        "n_recognized_tcga_pt_files": int(len(recognized_features)),
        "n_unique_available_pt_cases": int(len(feature_cases)),
        "n_source_metadata_rows": int(len(metadata)),
        "n_unique_source_metadata_cases": int(len(metadata_cases)),
        "n_usable_cases": int(len(usable_cases)),
        "n_training_metadata_rows": int(len(prepared_metadata)),
        "n_available_pt_cases_not_in_source_metadata": int(len(feature_cases_not_in_source)),
        "n_available_pt_cases_missing_source_clinical": int(len(feature_cases_missing_clinical)),
        "n_available_pt_cases_missing_source_prompt": int(len(feature_cases_missing_prompt)),
        "n_source_cases_missing_available_pt": int(len(missing_source_cases)),
        "n_exact_slide_id_matches": int(recognized_features["exact_slide_id_match"].sum()),
        "note": (
            "Most current .pt filenames appear to be case IDs, not full TCGA slide UUIDs. "
            "Exact original slide matching is only possible when feature_stem equals source slide_id without .svs."
        ),
        "metadata_out": str(out_metadata),
        "clinical_out": str(out_clinical),
        "prompt_out": str(out_prompt),
        "split_dir": str(out_split_dir),
        "split_summary": split_summary,
    }

    with open(out_dir / "prepare_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
