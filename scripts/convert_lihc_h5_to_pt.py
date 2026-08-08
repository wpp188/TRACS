import argparse
import csv
from pathlib import Path

import h5py
import pandas as pd
import torch


def load_metadata_stems(metadata_csv: Path) -> set[str]:
    if not metadata_csv.exists():
        return set()

    df = pd.read_csv(metadata_csv)
    if "slide_id" not in df.columns:
        raise ValueError(f"{metadata_csv} does not contain a slide_id column.")
    return {str(slide_id).removesuffix(".svs") for slide_id in df["slide_id"].dropna()}


def convert_one(h5_path: Path, pt_path: Path) -> dict:
    with h5py.File(h5_path, "r") as h5_file:
        if "features" not in h5_file:
            raise KeyError(f"{h5_path} does not contain dataset 'features'.")

        features = torch.from_numpy(h5_file["features"][:]).float()
        out = {"features": features}

        if "coords" in h5_file:
            out["coords"] = torch.from_numpy(h5_file["coords"][:]).long()

    pt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, pt_path)

    return {
        "feature_shape": tuple(out["features"].shape),
        "coords_shape": tuple(out["coords"].shape) if "coords" in out else "",
    }


def main():
    parser = argparse.ArgumentParser(description="Convert TCGA-LIHC h5 WSI features to SurvPGC .pt feature files.")
    parser.add_argument("--h5_dir", required=True, help="Directory containing LIHC feature .h5 files.")
    parser.add_argument("--out_dir", default=r"data\tcga_lihc\pt")
    parser.add_argument("--metadata_csv", default=r"datasets_csv\yuanshi\metadata\tcga_lihc.csv")
    parser.add_argument("--report_dir", default=r"outputs\tcga_lihc_h5_to_pt")
    parser.add_argument("--skip_existing", action="store_true", default=True)
    args = parser.parse_args()

    h5_dir = Path(args.h5_dir)
    if not h5_dir.exists():
        raise FileNotFoundError(f"Could not find h5 directory: {h5_dir}")
    out_dir = Path(args.out_dir)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    h5_files = sorted(h5_dir.glob("*.h5"))
    if not h5_files:
        raise FileNotFoundError(f"No .h5 files found in {h5_dir}")

    metadata_stems = load_metadata_stems(Path(args.metadata_csv))
    h5_stems = {path.stem for path in h5_files}

    manifest_rows = []
    converted = 0
    skipped = 0
    failed = 0

    for index, h5_path in enumerate(h5_files, start=1):
        pt_path = out_dir / f"{h5_path.stem}.pt"
        row = {
            "h5_path": str(h5_path),
            "pt_path": str(pt_path),
            "slide_stem": h5_path.stem,
            "case_id": h5_path.stem[:12],
            "matched_author_metadata": h5_path.stem in metadata_stems,
            "status": "",
            "feature_shape": "",
            "coords_shape": "",
            "error": "",
        }

        try:
            if args.skip_existing and pt_path.exists():
                row["status"] = "skipped_existing"
                skipped += 1
            else:
                info = convert_one(h5_path, pt_path)
                row["status"] = "converted"
                row["feature_shape"] = info["feature_shape"]
                row["coords_shape"] = info["coords_shape"]
                converted += 1
        except Exception as exc:
            row["status"] = "failed"
            row["error"] = repr(exc)
            failed += 1

        manifest_rows.append(row)
        if index == 1 or index % 10 == 0 or index == len(h5_files):
            print(f"[{index}/{len(h5_files)}] converted={converted} skipped={skipped} failed={failed}", flush=True)

    manifest_csv = report_dir / "conversion_manifest.csv"
    with manifest_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)

    missing_rows = [{"slide_stem": stem, "expected_pt": str(out_dir / f"{stem}.pt"), "case_id": stem[:12]} for stem in sorted(metadata_stems - h5_stems)]
    extra_rows = [{"slide_stem": stem, "source_h5": str(h5_dir / f"{stem}.h5"), "case_id": stem[:12]} for stem in sorted(h5_stems - metadata_stems)]

    for filename, rows, fieldnames in [
        ("metadata_slides_missing_h5.csv", missing_rows, ["slide_stem", "expected_pt", "case_id"]),
        ("h5_not_in_author_metadata.csv", extra_rows, ["slide_stem", "source_h5", "case_id"]),
    ]:
        with (report_dir / filename).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    summary = {
        "h5_dir": str(h5_dir),
        "out_dir": str(out_dir),
        "n_h5_files": len(h5_files),
        "n_author_metadata_slides": len(metadata_stems),
        "n_exact_h5_metadata_matches": len(h5_stems & metadata_stems),
        "n_metadata_slides_missing_h5": len(metadata_stems - h5_stems),
        "n_h5_not_in_author_metadata": len(h5_stems - metadata_stems),
        "converted": converted,
        "skipped_existing": skipped,
        "failed": failed,
    }
    with (report_dir / "conversion_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print("Done.")
    for key, value in summary.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
