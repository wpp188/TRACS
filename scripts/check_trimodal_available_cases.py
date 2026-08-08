import argparse
import csv
from pathlib import Path

import pandas as pd


def case_id_from_name(path):
    return Path(path).stem[:12]


def collect_pt_cases(directory):
    directory = Path(directory)
    if not directory.exists():
        return set(), []
    files = sorted(directory.glob("*.pt"))
    return {case_id_from_name(p) for p in files}, files


def main():
    parser = argparse.ArgumentParser(
        description="Check label/WSI/clinical/gene case overlap for trimodal experiments."
    )
    parser.add_argument("--label_file", required=True)
    parser.add_argument("--data_root_dir", required=True, help="WSI .pt directory")
    parser.add_argument("--clinic_dir", required=True, help="Clinical/text prompt .pt directory")
    parser.add_argument("--gene_dir", required=True, help="Gene/scFoundation .pt directory")
    parser.add_argument("--out_csv", default="")
    args = parser.parse_args()

    labels = pd.read_csv(args.label_file, low_memory=False)
    if "case_id" not in labels.columns:
        raise ValueError("label_file must contain case_id column.")

    label_cases = set(labels["case_id"].dropna().astype(str).str[:12])
    wsi_cases, wsi_files = collect_pt_cases(args.data_root_dir)
    clinic_cases, clinic_files = collect_pt_cases(args.clinic_dir)
    gene_cases, gene_files = collect_pt_cases(args.gene_dir)
    available = label_cases & wsi_cases & clinic_cases & gene_cases

    print("label cases:", len(label_cases))
    print("WSI pt files:", len(wsi_files), "WSI cases:", len(wsi_cases))
    print("clinical pt files:", len(clinic_files), "clinical cases:", len(clinic_cases))
    print("gene pt files:", len(gene_files), "gene cases:", len(gene_cases))
    print("trimodal available cases:", len(available))
    print("missing WSI among label cases:", len(label_cases - wsi_cases))
    print("missing clinical among label cases:", len(label_cases - clinic_cases))
    print("missing gene among label cases:", len(label_cases - gene_cases))

    if args.out_csv:
        out_path = Path(args.out_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        all_cases = sorted(label_cases | wsi_cases | clinic_cases | gene_cases)
        with out_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "case_id",
                    "in_label",
                    "has_wsi",
                    "has_clinic",
                    "has_gene",
                    "trimodal_available",
                ],
            )
            writer.writeheader()
            for case_id in all_cases:
                writer.writerow(
                    {
                        "case_id": case_id,
                        "in_label": case_id in label_cases,
                        "has_wsi": case_id in wsi_cases,
                        "has_clinic": case_id in clinic_cases,
                        "has_gene": case_id in gene_cases,
                        "trimodal_available": case_id in available,
                    }
                )
        print("saved:", out_path)


if __name__ == "__main__":
    main()
