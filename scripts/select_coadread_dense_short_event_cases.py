"""List auditable dense COADREAD short-survival event WSI candidates.

Candidates are restricted to a single diagnostic slide, one held-out fold,
complete tri-modal feature assets, an event within the requested survival
window, and a minimum number of real Virchow2 patch features.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
COHORT = "tcga_coadread_virchow2_available"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--wsi_dir", type=Path, required=True)
    parser.add_argument(
        "--feature_h5_dir",
        type=Path,
        required=True,
    )
    parser.add_argument("--thumbnail_dir", type=Path, required=True)
    parser.add_argument(
        "--clinic_dir",
        type=Path,
        required=True,
    )
    parser.add_argument("--gene_dir", type=Path, required=True)
    parser.add_argument("--max_survival_months", type=float, default=12.0)
    parser.add_argument("--min_patches", type=int, default=10000)
    parser.add_argument("--out_csv", type=Path, required=True)
    return parser.parse_args()


def slide_stem(slide_id: str) -> str:
    return Path(slide_id).stem


def held_out_fold_lookup(split_dir: Path) -> dict[str, list[int]]:
    held_out_folds: dict[str, list[int]] = {}
    for fold in range(5):
        split = pd.read_csv(split_dir / f"splits_{fold}.csv")
        for case_id in split["test"].dropna().astype(str):
            held_out_folds.setdefault(case_id, []).append(fold)
    return held_out_folds


def patch_count(path: Path) -> int:
    with h5py.File(path, "r") as handle:
        return int(handle["features"].shape[0])


def main():
    args = parse_args()
    metadata = pd.read_csv(args.project_root / "datasets_csv" / "metadata" / f"{COHORT}.csv")
    held_out_folds = held_out_fold_lookup(args.project_root / "splits" / "5foldcv" / COHORT)
    candidates = []

    for _, row in metadata.iterrows():
        slide_ids = [item.strip() for item in str(row["slide_id"]).split(",") if item.strip()]
        if len(slide_ids) != 1 or int(row["censorship"]) != 0 or float(row["survival_months"]) > args.max_survival_months:
            continue
        case_id = str(row["case_id"])
        folds = held_out_folds.get(case_id, [])
        if len(folds) != 1:
            continue
        slide_id = slide_ids[0]
        stem = slide_stem(slide_id)
        h5_path = args.feature_h5_dir / f"{stem}.h5"
        wsi_pt_path = args.wsi_dir / f"{stem}.pt"
        thumbnail_path = args.thumbnail_dir / f"{stem}.jpg"
        clinic_path = args.clinic_dir / f"{case_id}.pt"
        gene_path = args.gene_dir / f"{case_id}.pt"
        if not all(path.exists() for path in [h5_path, wsi_pt_path, thumbnail_path, clinic_path, gene_path]):
            continue
        count = patch_count(h5_path)
        if count < args.min_patches:
            continue
        candidates.append(
            {
                "case_id": case_id,
                "slide_id": slide_id,
                "test_fold": folds[0],
                "survival_months": float(row["survival_months"]),
                "censorship": int(row["censorship"]),
                "real_patch_count": count,
                "thumbnail_file": str(thumbnail_path),
                "selection_status": "candidate_requires_raw_WSI_visual_screening",
            }
        )

    result = pd.DataFrame(candidates).sort_values(
        ["survival_months", "real_patch_count", "case_id"],
        ascending=[True, False, True],
    )
    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out_csv, index=False)
    print(f"Saved {len(result)} dense short-event candidates: {args.out_csv}")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
