import argparse
import json
from pathlib import Path

import pandas as pd
import torch


def clean_values(series):
    return {str(value).strip() for value in series.dropna() if str(value).strip()}


def slide_stem(value):
    name = Path(str(value).strip()).name
    return name[:-4] if name.lower().endswith(".svs") else Path(name).stem


def inspect_feature_file(path):
    result = {
        "feature_file": str(path),
        "exists": path.exists(),
        "inspected": False,
        "features_shape": "",
        "coords_shape": "",
        "duplicate_coords_within_slide": "",
        "status": "not_inspected",
    }
    if not path.exists():
        result["status"] = "missing"
        return result

    try:
        bag = torch.load(path, map_location="cpu")
        result["inspected"] = True
        if isinstance(bag, dict):
            features = bag.get("features")
            coords = bag.get("coords")
        else:
            features = bag
            coords = None
        if not isinstance(features, torch.Tensor):
            result["status"] = "missing_tensor_features"
            return result
        result["features_shape"] = "x".join(map(str, features.shape))
        if isinstance(coords, torch.Tensor):
            result["coords_shape"] = "x".join(map(str, coords.shape))
            if coords.ndim == 2 and coords.shape[1] == 2:
                result["duplicate_coords_within_slide"] = bool(
                    torch.unique(coords, dim=0).shape[0] != coords.shape[0]
                )
        result["status"] = "ok"
    except Exception as exc:
        result["status"] = "load_error: {}".format(exc)
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Audit patient/slide split overlap and upstream WSI feature-file availability."
    )
    parser.add_argument("--label_file", required=True)
    parser.add_argument("--split_dir", required=True)
    parser.add_argument("--wsi_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument(
        "--max_pt_files_to_inspect",
        type=int,
        default=10,
        help="0 skips tensor loading; -1 inspects every expected .pt file.",
    )
    args = parser.parse_args()

    label_df = pd.read_csv(args.label_file, low_memory=False)
    required_columns = {"case_id", "slide_id"}
    missing_columns = required_columns.difference(label_df.columns)
    if missing_columns:
        raise ValueError("label_file is missing columns: {}".format(sorted(missing_columns)))

    label_df = label_df[["case_id", "slide_id"]].dropna().copy()
    label_df["case_id"] = label_df["case_id"].astype(str).str.strip()
    label_df["slide_stem"] = label_df["slide_id"].map(slide_stem)
    slide_case_counts = label_df.groupby("slide_stem")["case_id"].nunique()
    multiply_assigned_slides = slide_case_counts[slide_case_counts > 1]

    case_to_slides = (
        label_df.groupby("case_id")["slide_stem"].apply(lambda values: sorted(set(values))).to_dict()
    )
    case_coverage = {
        case_id: {"n_train_folds": 0, "n_val_folds": 0, "n_test_folds": 0, "n_heldout_folds": 0}
        for case_id in case_to_slides
    }
    split_dir = Path(args.split_dir)
    split_paths = sorted(split_dir.glob("splits_*.csv"))
    if not split_paths:
        raise FileNotFoundError("No splits_*.csv files found in {}".format(split_dir))

    fold_rows = []
    all_expected_slides = set()
    for split_path in split_paths:
        split_df = pd.read_csv(split_path)
        missing_split_columns = {"train", "val", "test"}.difference(split_df.columns)
        if missing_split_columns:
            raise ValueError("{} is missing columns {}".format(split_path, sorted(missing_split_columns)))
        train_cases = clean_values(split_df["train"])
        val_cases = clean_values(split_df["val"])
        test_cases = clean_values(split_df["test"])
        heldout_cases = val_cases.union(test_cases)
        unknown_cases = sorted((train_cases | val_cases | test_cases).difference(case_to_slides))
        for case_id in train_cases.intersection(case_coverage):
            case_coverage[case_id]["n_train_folds"] += 1
        for case_id in val_cases.intersection(case_coverage):
            case_coverage[case_id]["n_val_folds"] += 1
        for case_id in test_cases.intersection(case_coverage):
            case_coverage[case_id]["n_test_folds"] += 1
        for case_id in heldout_cases.intersection(case_coverage):
            case_coverage[case_id]["n_heldout_folds"] += 1

        def slides_for(cases):
            return set().union(*(set(case_to_slides.get(case, [])) for case in cases)) if cases else set()

        train_slides = slides_for(train_cases)
        val_slides = slides_for(val_cases)
        test_slides = slides_for(test_cases)
        heldout_slides = val_slides.union(test_slides)
        all_expected_slides.update(train_slides | heldout_slides)
        fold_rows.append(
            {
                "fold_file": split_path.name,
                "n_train_cases": len(train_cases),
                "n_val_cases": len(val_cases),
                "n_test_cases": len(test_cases),
                "n_train_heldout_case_overlap": len(train_cases & heldout_cases),
                "n_train_val_case_overlap": len(train_cases & val_cases),
                "n_train_test_case_overlap": len(train_cases & test_cases),
                "n_val_test_case_overlap": len(val_cases & test_cases),
                "n_train_slides": len(train_slides),
                "n_val_slides": len(val_slides),
                "n_test_slides": len(test_slides),
                "n_train_heldout_slide_overlap": len(train_slides & heldout_slides),
                "n_train_val_slide_overlap": len(train_slides & val_slides),
                "n_train_test_slide_overlap": len(train_slides & test_slides),
                "n_val_test_slide_overlap": len(val_slides & test_slides),
                "n_cases_missing_from_label_file": len(unknown_cases),
                "missing_case_ids": ";".join(unknown_cases),
            }
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fold_df = pd.DataFrame(fold_rows)
    fold_df.to_csv(out_dir / "fold_patient_slide_overlap_audit.csv", index=False)
    label_df.sort_values(["case_id", "slide_stem"]).to_csv(out_dir / "patient_slide_map.csv", index=False)
    coverage_df = pd.DataFrame(
        [{"case_id": case_id, **counts} for case_id, counts in case_coverage.items()]
    ).sort_values("case_id")
    coverage_df["heldout_once_pass"] = coverage_df["n_heldout_folds"] == 1
    coverage_df.to_csv(out_dir / "patient_fold_coverage_audit.csv", index=False)

    feature_rows = []
    wsi_dir = Path(args.wsi_dir)
    expected_slide_list = sorted(all_expected_slides)
    if args.max_pt_files_to_inspect < 0:
        inspect_slides = set(expected_slide_list)
    else:
        inspect_slides = set(expected_slide_list[: args.max_pt_files_to_inspect])
    for slide in expected_slide_list:
        path = wsi_dir / "{}.pt".format(slide)
        if slide in inspect_slides:
            row = inspect_feature_file(path)
        else:
            row = {
                "feature_file": str(path),
                "exists": path.exists(),
                "inspected": False,
                "features_shape": "",
                "coords_shape": "",
                "duplicate_coords_within_slide": "",
                "status": "exists_not_inspected" if path.exists() else "missing",
            }
        row["slide_stem"] = slide
        feature_rows.append(row)
    feature_df = pd.DataFrame(feature_rows)
    feature_df.to_csv(out_dir / "wsi_feature_file_audit.csv", index=False)

    no_case_overlap = bool((fold_df["n_train_heldout_case_overlap"] == 0).all())
    no_slide_overlap = bool((fold_df["n_train_heldout_slide_overlap"] == 0).all())
    heldout_once_pass = bool(coverage_df["heldout_once_pass"].all())
    summary = {
        "n_folds": len(fold_df),
        "n_unique_cases": len(case_to_slides),
        "n_unique_slides": int(label_df["slide_stem"].nunique()),
        "n_slides_assigned_to_multiple_cases": int(len(multiply_assigned_slides)),
        "n_expected_wsi_feature_files": len(expected_slide_list),
        "n_missing_wsi_feature_files": int((~feature_df["exists"]).sum()),
        "train_heldout_patient_nonoverlap_pass": no_case_overlap,
        "train_heldout_slide_nonoverlap_pass": no_slide_overlap,
        "heldout_coverage_exactly_once_pass": heldout_once_pass,
        "n_cases_never_heldout": int((coverage_df["n_heldout_folds"] == 0).sum()),
        "n_cases_heldout_more_than_once": int((coverage_df["n_heldout_folds"] > 1).sum()),
        "patch_nonoverlap_status": (
            "not_proven: coordinate uniqueness within a .pt file is not evidence of "
            "non-overlapping patch extraction; raw extraction metadata are required"
        ),
    }
    with open(out_dir / "audit_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
