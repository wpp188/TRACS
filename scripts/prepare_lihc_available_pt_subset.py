import argparse
import json
from pathlib import Path

import pandas as pd


PROMPT_COLUMNS = [
    "subtype_template",
    "age_template",
    "sex_template",
    "tumorstage_template",
    "stageedition_template",
    "race_template",
]


def slide_stem(slide_id):
    return str(slide_id).removesuffix(".svs")


def write_filtered_splits(source_split_dir, out_split_dir, available_cases):
    source_split_dir = Path(source_split_dir)
    out_split_dir = Path(out_split_dir)
    out_split_dir.mkdir(parents=True, exist_ok=True)
    available_cases = set(available_cases)

    split_summary = []
    for split_file in sorted(source_split_dir.glob("splits_*.csv")):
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

    if not split_summary:
        raise FileNotFoundError(f"No split files found in {source_split_dir}")
    return split_summary


def main():
    parser = argparse.ArgumentParser(
        description="Build a TCGA-LIHC exact-slide subset from currently available .pt features without modifying source tables."
    )
    parser.add_argument("--feature_dir", default="data/tcga_lihc/pt")
    parser.add_argument("--study", default="tcga_lihc_virchow2_available")
    parser.add_argument("--source_metadata", default="datasets_csv/yuanshi/metadata/tcga_lihc.csv")
    parser.add_argument("--source_clinical", default="datasets_csv/yuanshi/clinical_data/tcga_lihc_clinical.csv")
    parser.add_argument(
        "--source_prompt_csv",
        default="datasets_csv/yuanshi/prompt_generate/1_template/tcga_lihc_clinical_prompt_1.csv",
    )
    parser.add_argument("--source_split_dir", default="splits/5foldcv/tcga_lihc")
    parser.add_argument("--which_splits", default="5foldcv")
    parser.add_argument("--out_dir", default="outputs/tcga_lihc_available_pt_subset")
    args = parser.parse_args()

    root = Path.cwd()
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    feature_dir = root / args.feature_dir
    pt_files = sorted(feature_dir.glob("*.pt"))
    if not pt_files:
        raise FileNotFoundError(f"No .pt files found under {feature_dir}")

    feature_stems = {path.stem for path in pt_files}
    feature_cases = {path.stem[:12] for path in pt_files if path.stem.startswith("TCGA-")}

    metadata = pd.read_csv(root / args.source_metadata)
    clinical = pd.read_csv(root / args.source_clinical)
    prompt = pd.read_csv(root / args.source_prompt_csv)

    missing_prompt_cols = [col for col in ["patient_id"] + PROMPT_COLUMNS if col not in prompt.columns]
    if missing_prompt_cols:
        raise ValueError(f"Prompt CSV is missing required columns: {missing_prompt_cols}")

    metadata = metadata.copy()
    metadata["slide_stem"] = metadata["slide_id"].map(slide_stem)
    metadata["pt_exists"] = metadata["slide_stem"].isin(feature_stems)

    exact_metadata = metadata[metadata["pt_exists"]].drop(columns=["slide_stem", "pt_exists"]).copy()
    available_cases = sorted(exact_metadata["case_id"].astype(str).unique())

    clinical_cases = set(clinical["case_id"].astype(str))
    prompt_cases = set(prompt["patient_id"].astype(str))
    usable_cases = sorted(set(available_cases) & clinical_cases & prompt_cases)

    prepared_metadata = (
        exact_metadata[exact_metadata["case_id"].astype(str).isin(usable_cases)]
        .sort_values(["case_id", "slide_id"])
        .reset_index(drop=True)
    )
    prepared_clinical = (
        clinical[clinical["case_id"].astype(str).isin(usable_cases)]
        .drop_duplicates("case_id")
        .sort_values("case_id")
        .reset_index(drop=True)
    )
    prepared_prompt = (
        prompt[prompt["patient_id"].astype(str).isin(usable_cases)]
        .drop_duplicates("patient_id")
        .sort_values("patient_id")
        .reset_index(drop=True)
    )

    out_metadata = root / "datasets_csv" / "metadata" / f"{args.study}.csv"
    out_metadata.parent.mkdir(parents=True, exist_ok=True)
    prepared_metadata.to_csv(out_metadata, index=False)

    out_clinical = root / "datasets_csv" / "clinical_data" / f"{args.study}_clinical.csv"
    out_clinical.parent.mkdir(parents=True, exist_ok=True)
    prepared_clinical.to_csv(out_clinical, index=False)

    out_prompt = root / "datasets_csv" / "prompt_generate" / f"{args.study}_clinical_prompt_1.csv"
    out_prompt.parent.mkdir(parents=True, exist_ok=True)
    prepared_prompt.to_csv(out_prompt, index=False)

    out_split_dir = root / "splits" / args.which_splits / args.study
    split_summary = write_filtered_splits(root / args.source_split_dir, out_split_dir, usable_cases)

    source_missing = metadata[~metadata["pt_exists"]].copy()
    source_missing.drop(columns=["pt_exists"]).to_csv(out_dir / "source_metadata_slides_missing_available_pt.csv", index=False)

    extra_pt = sorted(feature_stems - set(metadata["slide_stem"]))
    pd.DataFrame(
        [{"slide_stem": stem, "case_id": stem[:12], "pt_file": str(feature_dir / f"{stem}.pt")} for stem in extra_pt]
    ).to_csv(out_dir / "available_pt_slides_not_in_source_metadata.csv", index=False)

    pd.DataFrame(
        [{"case_id": case_id} for case_id in sorted(set(available_cases) - clinical_cases)]
    ).to_csv(out_dir / "available_cases_missing_source_clinical.csv", index=False)
    pd.DataFrame(
        [{"case_id": case_id} for case_id in sorted(set(available_cases) - prompt_cases)]
    ).to_csv(out_dir / "available_cases_missing_source_prompt.csv", index=False)

    manifest = pd.DataFrame(
        [
            {
                "pt_file": str(path),
                "slide_stem": path.stem,
                "case_id": path.stem[:12],
                "exact_author_slide_match": path.stem in set(metadata["slide_stem"]),
                "usable_for_current_run": path.stem in set(prepared_metadata["slide_id"].map(slide_stem)),
            }
            for path in pt_files
        ]
    )
    manifest.to_csv(out_dir / "available_pt_manifest.csv", index=False)
    prepared_metadata.to_csv(out_dir / "matched_metadata_for_training.csv", index=False)
    prepared_clinical.to_csv(out_dir / "matched_clinical_for_training.csv", index=False)
    prepared_prompt.to_csv(out_dir / "matched_prompt_for_conch.csv", index=False)

    summary = {
        "study": args.study,
        "feature_dir": str(feature_dir),
        "source_metadata": str(root / args.source_metadata),
        "source_clinical": str(root / args.source_clinical),
        "source_prompt_csv": str(root / args.source_prompt_csv),
        "source_split_dir": str(root / args.source_split_dir),
        "n_available_pt_files": int(len(pt_files)),
        "n_unique_available_pt_cases": int(len(feature_cases)),
        "n_source_metadata_rows": int(len(metadata)),
        "n_unique_source_metadata_cases": int(metadata["case_id"].nunique()),
        "n_exact_slide_matches": int(metadata["pt_exists"].sum()),
        "n_usable_cases": int(len(usable_cases)),
        "n_training_metadata_rows": int(len(prepared_metadata)),
        "n_source_metadata_slides_missing_available_pt": int((~metadata["pt_exists"]).sum()),
        "n_available_pt_slides_not_in_source_metadata": int(len(extra_pt)),
        "metadata_out": str(out_metadata),
        "clinical_out": str(out_clinical),
        "prompt_out": str(out_prompt),
        "split_dir": str(out_split_dir),
        "split_summary": split_summary,
        "note": "TCGA-LIHC is filtered by exact slide_id stem, not by case_id, to avoid replacing author-selected slides with alternate DX slides.",
    }

    with (out_dir / "prepare_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
