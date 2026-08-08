import argparse
import csv
from pathlib import Path

import h5py
import pandas as pd
import torch


def load_metadata(metadata_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(metadata_csv)
    unnamed = [col for col in df.columns if str(col).startswith("Unnamed:")]
    if unnamed:
        df = df.drop(columns=unnamed)
    if "slide_id" not in df.columns:
        raise ValueError(f"{metadata_csv} does not contain a slide_id column.")
    return df


def build_h5_lookup(h5_dir: Path) -> dict[str, Path]:
    h5_files = sorted(h5_dir.glob("*.h5"))
    if not h5_files:
        raise FileNotFoundError(f"No .h5 files found in {h5_dir}")

    lookup = {}
    duplicates = []
    for path in h5_files:
        key = path.stem.lower()
        if key in lookup:
            duplicates.append((lookup[key], path))
        lookup[key] = path

    if duplicates:
        dup_msg = "; ".join([f"{a.name} / {b.name}" for a, b in duplicates[:5]])
        raise ValueError(f"Found duplicate h5 stems after lowercasing: {dup_msg}")

    return lookup


def convert_one(h5_path: Path, pt_path: Path) -> dict:
    with h5py.File(h5_path, "r") as h5_file:
        if "features" not in h5_file:
            raise KeyError(f"{h5_path} does not contain dataset 'features'.")

        out = {"features": torch.from_numpy(h5_file["features"][:]).float()}

        if "coords" in h5_file:
            out["coords"] = torch.from_numpy(h5_file["coords"][:]).long()

    pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, pt_path)

    return {
        "feature_shape": tuple(out["features"].shape),
        "coords_shape": tuple(out["coords"].shape) if "coords" in out else "",
    }


def main():
    parser = argparse.ArgumentParser(description="Convert COADREAD Trident h5 features to SurvPGC-compatible .pt files.")
    parser.add_argument("--h5_dir", required=True, help="Directory containing COADREAD feature .h5 files.")
    parser.add_argument("--out_dir", default="data/tcga_coadread/pt")
    parser.add_argument("--metadata_csv", default="datasets_csv/yuanshi/metadata/tcga_coadread.csv")
    parser.add_argument("--report_csv", default="outputs/tcga_coadread_h5_to_pt/conversion_manifest.csv")
    parser.add_argument("--summary_csv", default="outputs/tcga_coadread_h5_to_pt/conversion_summary.csv")
    parser.add_argument("--skip_existing", action="store_true", default=True)
    args = parser.parse_args()

    h5_dir = Path(args.h5_dir)
    out_dir = Path(args.out_dir)
    metadata_csv = Path(args.metadata_csv)
    report_csv = Path(args.report_csv)
    summary_csv = Path(args.summary_csv)
    report_csv.parent.mkdir(parents=True, exist_ok=True)

    metadata_df = load_metadata(metadata_csv)
    h5_lookup = build_h5_lookup(h5_dir)

    manifest_rows = []
    converted = 0
    skipped = 0
    failed = 0
    missing = 0

    for idx, row in metadata_df.iterrows():
        slide_id = str(row["slide_id"])
        slide_stem = slide_id[:-4] if slide_id.endswith(".svs") else slide_id
        case_id = str(row["case_id"]) if "case_id" in row and pd.notna(row["case_id"]) else slide_stem[:12]
        h5_path = h5_lookup.get(slide_stem.lower())
        pt_path = out_dir / f"{slide_stem}.pt"

        out_row = {
            "case_id": case_id,
            "slide_id": slide_id,
            "slide_stem": slide_stem,
            "source_h5": str(h5_path) if h5_path else "",
            "output_pt": str(pt_path),
            "matched_by_lowercase_stem": bool(h5_path),
            "h5_name_exact_case_match": bool(h5_path and h5_path.stem == slide_stem),
            "status": "",
            "feature_shape": "",
            "coords_shape": "",
            "error": "",
        }

        try:
            if h5_path is None:
                out_row["status"] = "missing_h5"
                missing += 1
            elif args.skip_existing and pt_path.exists():
                out_row["status"] = "skipped_existing"
                skipped += 1
            else:
                info = convert_one(h5_path, pt_path)
                out_row["status"] = "converted"
                out_row["feature_shape"] = info["feature_shape"]
                out_row["coords_shape"] = info["coords_shape"]
                converted += 1
        except Exception as exc:
            out_row["status"] = "failed"
            out_row["error"] = repr(exc)
            failed += 1

        manifest_rows.append(out_row)
        if (idx + 1) == 1 or (idx + 1) % 25 == 0 or (idx + 1) == len(metadata_df):
            print(f"[{idx + 1}/{len(metadata_df)}] converted={converted} skipped={skipped} missing={missing} failed={failed}", flush=True)

    with report_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    metadata_stems = {str(slide_id).removesuffix(".svs") for slide_id in metadata_df["slide_id"].dropna()}
    h5_stems = {path.stem for path in h5_lookup.values()}

    summary = {
        "h5_dir": str(h5_dir),
        "out_dir": str(out_dir),
        "metadata_csv": str(metadata_csv),
        "n_metadata_rows": len(metadata_df),
        "n_unique_metadata_slides": len(metadata_stems),
        "n_h5_files": len(h5_stems),
        "n_lowercase_exact_matches": len({stem.lower() for stem in metadata_stems} & {stem.lower() for stem in h5_stems}),
        "converted": converted,
        "skipped_existing": skipped,
        "missing_h5": missing,
        "failed": failed,
    }
    with summary_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print("Done.")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
