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


def infer_case_id(feature_stem):
    if not feature_stem.startswith("TCGA-") or len(feature_stem) < 12:
        return None
    return feature_stem[:12]


def scan_feature_files(feature_dir):
    feature_dir = Path(feature_dir)
    files = sorted(feature_dir.glob("*.pt"))
    records = []
    for path in files:
        case_id = infer_case_id(path.stem)
        if case_id is None:
            continue
        records.append({
            "case_id": case_id,
            "feature_stem": path.stem,
            "feature_file": str(path),
        })
    return pd.DataFrame(records)


def make_split_from_existing(source_split_dir, out_split_dir, available_cases):
    source_split_dir = Path(source_split_dir)
    out_split_dir = Path(out_split_dir)
    out_split_dir.mkdir(parents=True, exist_ok=True)
    available_cases = set(available_cases)

    source_files = sorted(source_split_dir.glob("splits_*.csv"))
    if not source_files:
        return False

    wrote_any = False
    for src in source_files:
        split_df = pd.read_csv(src)
        out = {}
        for key in ["train", "val", "test"]:
            if key not in split_df.columns:
                return False
            out[key] = split_df[key].dropna().astype(str)
            out[key] = out[key][out[key].isin(available_cases)].reset_index(drop=True)

        if sum(len(out[key]) for key in ["train", "val", "test"]) == 0:
            continue

        pd.DataFrame({
            "train": out["train"],
            "val": out["val"],
            "test": out["test"],
        }).to_csv(out_split_dir / src.name)
        wrote_any = True

    return wrote_any


def make_new_splits(out_split_dir, cases, n_folds=5, seed=1):
    out_split_dir = Path(out_split_dir)
    out_split_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cases = np.array(sorted(cases))
    rng.shuffle(cases)
    folds = np.array_split(cases, n_folds)

    for i in range(n_folds):
        test = pd.Series(folds[i])
        val = pd.Series(folds[(i + 1) % n_folds])
        train = pd.Series(np.concatenate([folds[j] for j in range(n_folds) if j not in [i, (i + 1) % n_folds]]))
        pd.DataFrame({"train": train, "val": val, "test": test}).to_csv(out_split_dir / f"splits_{i}.csv")


def main():
    parser = argparse.ArgumentParser(description="Prepare formal TCGA-BRCA Virchow2 files for SurvPC_F training.")
    parser.add_argument("--feature_dir", default="data/tcga_brca", help="Directory containing Virchow2 .pt files.")
    parser.add_argument("--study", default="tcga_brca_virchow2", help="Study name used by main.py.")
    parser.add_argument("--source_metadata", default="datasets_csv/yuanshi/metadata/tcga_brca.csv")
    parser.add_argument("--source_clinical", default="datasets_csv/yuanshi/clinical_data/tcga_brca_clinical.csv")
    parser.add_argument("--source_prompt_csv", default="datasets_csv/yuanshi/prompt_generate/1_template/tcga_brca_clinical_prompt_1.csv")
    parser.add_argument("--source_split_dir", default="splits/5foldcv/tcga_brca", help="Official/source split directory to filter when available.")
    parser.add_argument("--which_splits", default="5foldcv")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out_dir", default="outputs/tcga_brca_virchow2_formal")
    args = parser.parse_args()

    root = Path.cwd()
    feature_dir = root / args.feature_dir
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_df = scan_feature_files(feature_dir)
    if feature_df.empty:
        raise FileNotFoundError(f"No TCGA .pt feature files were found under {feature_dir}")

    metadata = pd.read_csv(root / args.source_metadata)
    clinical = pd.read_csv(root / args.source_clinical)
    prompt_df = pd.read_csv(root / args.source_prompt_csv)

    feature_cases = set(feature_df["case_id"])
    metadata_cases = set(metadata["case_id"])
    clinical_cases = set(clinical["case_id"])
    prompt_cases = set(prompt_df["patient_id"])

    usable_cases = sorted(feature_cases & metadata_cases & clinical_cases & prompt_cases)
    if not usable_cases:
        raise ValueError("No cases were shared by feature files, metadata CSV, clinical CSV, and prompt CSV.")

    missing = {
        "features_not_in_metadata": sorted(feature_cases - metadata_cases),
        "features_not_in_clinical": sorted(feature_cases - clinical_cases),
        "features_not_in_prompt": sorted(feature_cases - prompt_cases),
    }

    source_by_case = metadata.drop_duplicates("case_id").set_index("case_id")
    rows = []
    usable_feature_df = feature_df[feature_df["case_id"].isin(usable_cases)].copy()
    for _, feature_row in usable_feature_df.iterrows():
        case_id = feature_row["case_id"]
        row = source_by_case.loc[case_id].copy()
        row["case_id"] = case_id
        row["original_slide_id"] = row.get("slide_id", "")
        row["slide_id"] = feature_row["feature_stem"] + ".svs"
        row["feature_file"] = feature_row["feature_stem"] + ".pt"
        if "site" not in row or pd.isna(row["site"]):
            row["site"] = case_id[5:7]
        if "oncotree_code" in row and pd.isna(row["oncotree_code"]):
            row["oncotree_code"] = "BRCA"
        rows.append(row)

    prepared_metadata = pd.DataFrame(rows).reset_index(drop=True)
    out_metadata = root / "datasets_csv" / "metadata" / f"{args.study}.csv"
    out_metadata.parent.mkdir(parents=True, exist_ok=True)
    prepared_metadata.to_csv(out_metadata)

    prepared_clinical = clinical[clinical["case_id"].isin(usable_cases)].drop_duplicates("case_id").copy()
    prepared_clinical = prepared_clinical.sort_values("case_id").reset_index(drop=True)
    out_clinical = root / "datasets_csv" / "clinical_data" / f"{args.study}_clinical.csv"
    out_clinical.parent.mkdir(parents=True, exist_ok=True)
    prepared_clinical.to_csv(out_clinical)

    out_split_dir = root / "splits" / args.which_splits / args.study
    used_source_split = make_split_from_existing(root / args.source_split_dir, out_split_dir, usable_cases)
    if not used_source_split:
        make_new_splits(out_split_dir, usable_cases, n_folds=args.n_folds, seed=args.seed)

    alignment = prepared_metadata[[
        "case_id",
        "slide_id",
        "original_slide_id",
        "feature_file",
        "survival_months",
        "censorship",
    ]].copy()
    alignment.to_csv(out_dir / "alignment_table.csv", index=False)
    feature_df.to_csv(out_dir / "all_scanned_features.csv", index=False)

    summary = {
        "study": args.study,
        "feature_dir": str(feature_dir),
        "n_feature_files_scanned": int(len(feature_df)),
        "n_unique_feature_cases": int(feature_df["case_id"].nunique()),
        "n_usable_cases": int(len(usable_cases)),
        "n_prepared_rows": int(len(prepared_metadata)),
        "metadata_out": str(out_metadata),
        "clinical_out": str(out_clinical),
        "split_dir": str(out_split_dir),
        "used_source_split": bool(used_source_split),
        "prompt_csv_checked": str(root / args.source_prompt_csv),
        "prompt_columns_expected": PROMPT_COLUMNS,
        "missing_counts": {key: len(value) for key, value in missing.items()},
    }

    with open(out_dir / "prepare_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(out_dir / "missing_cases.json", "w", encoding="utf-8") as f:
        json.dump(missing, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if any(missing["features_not_in_" + suffix] for suffix in ["metadata", "clinical", "prompt"]):
        print(f"Some feature cases were not usable. See {out_dir / 'missing_cases.json'}")


if __name__ == "__main__":
    main()
