from __future__ import annotations

import csv
import json
import subprocess
import urllib.parse
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PLOT_DIR = ROOT / "绘图"
CASE_TABLE = PLOT_DIR / "tcga_coadread_case_project_list.csv"


def query_gdc_files(slide_ids: list[str], chunk_size: int = 35) -> dict[str, dict[str, str]]:
    file_hits: dict[str, dict[str, str]] = {}
    for start in range(0, len(slide_ids), chunk_size):
        chunk = slide_ids[start : start + chunk_size]
        filters = {
            "op": "and",
            "content": [
                {"op": "in", "content": {"field": "file_name", "value": chunk}},
                {"op": "in", "content": {"field": "data_type", "value": ["Slide Image"]}},
                {"op": "in", "content": {"field": "data_format", "value": ["SVS"]}},
            ],
        }
        filters_q = urllib.parse.quote(json.dumps(filters, separators=(",", ":")))
        url = (
            "https://api.gdc.cancer.gov/files?filters="
            + filters_q
            + "&fields=file_name,file_id,md5sum,file_size,state,data_category,data_type,data_format,experimental_strategy,cases.submitter_id,cases.project.project_id"
            + "&format=JSON&size="
            + str(len(chunk) + 5)
        )
        completed = subprocess.run(
            ["curl.exe", "--globoff", "-k", "-s", url],
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(completed.stdout)
        hits = payload.get("data", {}).get("hits", [])
        for item in hits:
            file_name = item.get("file_name", "")
            cases = item.get("cases") or []
            case_id = ""
            project_id = ""
            if cases:
                case_id = cases[0].get("submitter_id", "")
                project = cases[0].get("project") or {}
                project_id = project.get("project_id", "")
            file_hits[file_name.lower()] = {
                "gdc_file_name": file_name,
                "gdc_file_id": item.get("file_id", ""),
                "md5": item.get("md5sum", ""),
                "size_bytes": item.get("file_size", ""),
                "state": item.get("state", ""),
                "data_category": item.get("data_category", ""),
                "data_type": item.get("data_type", ""),
                "data_format": item.get("data_format", ""),
                "experimental_strategy": item.get("experimental_strategy", ""),
                "case_id": case_id,
                "project_id": project_id,
            }
    return file_hits


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    with CASE_TABLE.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))

    slide_ids = sorted({row["slide_id"] for row in rows if row.get("slide_id")})
    slide_map = {row["slide_id"]: row for row in rows}
    file_hits = query_gdc_files(slide_ids)

    detail_rows: list[dict[str, str]] = []
    manifest_rows: list[dict[str, str]] = []
    missing_slide_ids: list[str] = []
    renamed_rows: list[dict[str, str]] = []

    for local_slide_id in slide_ids:
        local = slide_map[local_slide_id]
        hit = file_hits.get(local_slide_id.lower())
        if hit is None:
            missing_slide_ids.append(local_slide_id)
            hit = {
                "gdc_file_name": "",
                "gdc_file_id": "",
                "md5": "",
                "size_bytes": "",
                "state": "",
                "data_category": "",
                "data_type": "",
                "data_format": "",
                "experimental_strategy": "",
                "case_id": local.get("case_id", ""),
                "project_id": local.get("project_id", ""),
            }

        if hit["gdc_file_name"] and hit["gdc_file_name"] != local_slide_id:
            renamed_rows.append(
                {
                    "case_id": local["case_id"],
                    "local_slide_id": local_slide_id,
                    "gdc_file_name": hit["gdc_file_name"],
                }
            )

        detail_rows.append(
            {
                "case_id": local["case_id"],
                "local_slide_id": local_slide_id,
                "gdc_file_name": hit["gdc_file_name"],
                "project_id": hit["project_id"] or local.get("project_id", ""),
                "gdc_file_id": hit["gdc_file_id"],
                "md5": hit["md5"],
                "size_bytes": hit["size_bytes"],
                "state": hit["state"],
                "data_category": hit["data_category"],
                "data_type": hit["data_type"],
                "data_format": hit["data_format"],
                "experimental_strategy": hit["experimental_strategy"],
                "primary_site": local.get("primary_site", ""),
                "disease_type": local.get("disease_type", ""),
            }
        )

        manifest_rows.append(
            {
                "id": hit["gdc_file_id"],
                "filename": hit["gdc_file_name"] or local_slide_id,
                "md5": hit["md5"],
                "size": hit["size_bytes"],
                "state": hit["state"],
            }
        )

    detail_rows.sort(key=lambda x: (x["project_id"], x["case_id"]))
    manifest_rows.sort(key=lambda x: x["filename"])

    detail_path = PLOT_DIR / "tcga_coadread_dx_file_details.csv"
    with detail_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        writer.writeheader()
        writer.writerows(detail_rows)

    manifest_path = PLOT_DIR / "tcga_coadread_dx_manifest.tsv"
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "filename", "md5", "size", "state"], delimiter="\t")
        writer.writeheader()
        writer.writerows(manifest_rows)

    (PLOT_DIR / "tcga_coadread_dx_slide_ids.txt").write_text(
        "\n".join([row["gdc_file_name"] or row["local_slide_id"] for row in detail_rows]),
        encoding="utf-8",
    )

    rename_path = PLOT_DIR / "tcga_coadread_dx_filename_renames.csv"
    with rename_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["case_id", "local_slide_id", "gdc_file_name"])
        writer.writeheader()
        writer.writerows(renamed_rows)

    summary = {
        "local_dx_slide_rows": len(slide_ids),
        "gdc_matched_rows": sum(1 for row in detail_rows if row["gdc_file_id"]),
        "missing_slide_ids": missing_slide_ids,
        "project_counts": dict(Counter(row["project_id"] for row in detail_rows)),
        "experimental_strategy_counts": dict(Counter(row["experimental_strategy"] for row in detail_rows)),
        "renamed_file_count": len(renamed_rows),
    }
    (PLOT_DIR / "tcga_coadread_dx_manifest_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
