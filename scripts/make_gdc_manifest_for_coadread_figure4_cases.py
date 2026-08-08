"""Create a GDC Data Transfer Tool manifest for selected COADREAD WSIs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import pandas as pd
import requests


GDC_FILES_ENDPOINT = "https://api.gdc.cancer.gov/files"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case_csv", type=Path, required=True)
    parser.add_argument("--out_manifest", type=Path, required=True)
    parser.add_argument("--out_audit", type=Path, required=True)
    parser.add_argument("--timeout_seconds", type=int, default=60)
    return parser.parse_args()


def fetch_slide_files(slide_ids: list[str], timeout_seconds: int) -> list[dict]:
    filters = {"op": "in", "content": {"field": "file_name", "value": slide_ids}}
    params = {
        "filters": json.dumps(filters),
        "fields": "file_id,file_name,md5sum,file_size,state,data_type,data_format,cases.submitter_id",
        "format": "JSON",
        "size": 100,
    }
    response = requests.get(GDC_FILES_ENDPOINT, params=params, timeout=timeout_seconds)
    response.raise_for_status()
    return response.json()["data"]["hits"]


def main():
    args = parse_args()
    cases = pd.read_csv(args.case_csv)
    expected = dict(zip(cases["slide_id"].astype(str), cases["case_id"].astype(str)))
    hits = fetch_slide_files(list(expected), args.timeout_seconds)
    by_filename: dict[str, list[dict]] = {}
    for hit in hits:
        by_filename.setdefault(hit["file_name"], []).append(hit)

    manifest_rows = []
    audit_rows = []
    for slide_id, case_id in expected.items():
        matching = [
            hit
            for hit in by_filename.get(slide_id, [])
            if hit.get("data_type") == "Slide Image" and hit.get("data_format", "").upper() == "SVS"
        ]
        if len(matching) != 1:
            audit_rows.append(
                {
                    "case_id": case_id,
                    "slide_id": slide_id,
                    "status": "unresolved",
                    "n_matching_gdc_files": len(matching),
                    "file_id": "",
                    "file_name": "",
                }
            )
            continue
        hit = matching[0]
        manifest_rows.append(
            {
                "id": hit["file_id"],
                "filename": hit["file_name"],
                "md5": hit["md5sum"],
                "size": hit["file_size"],
                "state": hit["state"],
            }
        )
        audit_rows.append(
            {
                "case_id": case_id,
                "slide_id": slide_id,
                "status": "resolved",
                "n_matching_gdc_files": 1,
                "file_id": hit["file_id"],
                "file_name": hit["file_name"],
            }
        )

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with args.out_manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "filename", "md5", "size", "state"], delimiter="\t")
        writer.writeheader()
        writer.writerows(manifest_rows)
    pd.DataFrame(audit_rows).to_csv(args.out_audit, index=False)
    unresolved = [row for row in audit_rows if row["status"] != "resolved"]
    print(f"Resolved {len(manifest_rows)} of {len(expected)} requested slides")
    print(f"Manifest: {args.out_manifest}")
    print(f"Audit: {args.out_audit}")
    if unresolved:
        raise RuntimeError("One or more selected slide IDs could not be resolved in GDC; inspect the audit CSV.")


if __name__ == "__main__":
    main()
