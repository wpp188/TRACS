import argparse
import csv
from pathlib import Path

import pandas as pd


def case_id_from_name(path):
    return Path(path).stem[:12]


def collect_pt_cases(directory):
    directory = Path(directory)
    if not directory.exists():
        return set()
    return {case_id_from_name(path) for path in directory.glob("*.pt")}


def read_gene_matrix(path):
    df = pd.read_csv(path, sep="\t", index_col=0, low_memory=False)
    df.index = df.index.astype(str)
    df.columns = [str(col)[:12] for col in df.columns]
    duplicated = df.columns.duplicated(keep="first")
    if duplicated.any():
        df = df.loc[:, ~duplicated]
    return df


def load_gene_matrices(paths):
    matrices = []
    for path in paths:
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(path)
        matrices.append(read_gene_matrix(path))
    if len(matrices) == 1:
        return matrices[0]

    merged = pd.concat(matrices, axis=1, join="outer")
    duplicated = merged.columns.duplicated(keep="first")
    if duplicated.any():
        merged = merged.loc[:, ~duplicated]
    return merged


def dataset_available_cases(config):
    labels = pd.read_csv(config["label_file"], low_memory=False)
    if "case_id" not in labels.columns:
        raise ValueError("label file must contain case_id: {}".format(config["label_file"]))
    label_cases = set(labels["case_id"].dropna().astype(str).str[:12])
    wsi_cases = collect_pt_cases(config["wsi_dir"])
    clinic_cases = collect_pt_cases(config["clinic_dir"])
    dual_cases = label_cases & wsi_cases & clinic_cases
    ordered_dual_cases = []
    seen = set()
    for case_id in labels["case_id"].dropna().astype(str).str[:12]:
        if case_id in dual_cases and case_id not in seen:
            ordered_dual_cases.append(case_id)
            seen.add(case_id)
    return labels, label_cases, wsi_cases, clinic_cases, ordered_dual_cases


def write_case_list(path, cases):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id"])
        for case_id in cases:
            writer.writerow([case_id])


def load_scfoundation_gene_list(path):
    if not path:
        return None
    path = Path(path)
    if not path.exists():
        return None
    gene_list_df = pd.read_csv(path, sep="\t")
    if "gene_name" not in gene_list_df.columns:
        raise ValueError("scFoundation gene list must contain gene_name column: {}".format(path))
    return gene_list_df["gene_name"].astype(str).tolist()


def align_to_scfoundation_genes(selected, gene_list):
    if gene_list is None:
        return selected, None
    selected = selected.loc[:, ~selected.columns.duplicated(keep="first")]
    original_genes = set(selected.columns)
    selected = selected.reindex(columns=gene_list, fill_value=0.0)
    missing = len(set(gene_list) - original_genes)
    return selected, missing


def process_dataset(name, config, out_dir, gene_list):
    labels, label_cases, wsi_cases, clinic_cases, ordered_dual_cases = dataset_available_cases(config)
    gene_df = load_gene_matrices(config["gene_files"])
    gene_cases = set(gene_df.columns)
    usable_cases = [case_id for case_id in ordered_dual_cases if case_id in gene_cases]

    out_dir.mkdir(parents=True, exist_ok=True)
    matrix_out = out_dir / "{}_scfoundation_bulk_input.csv".format(name)
    case_list_out = out_dir / "{}_scfoundation_case_order.csv".format(name)
    report_out = out_dir / "{}_gene_alignment_report.csv".format(name)

    # scFoundation expects samples/cases as rows and genes as columns.
    selected = gene_df.loc[:, usable_cases].transpose()
    selected, missing_scf_genes = align_to_scfoundation_genes(selected, gene_list)
    selected.index.name = "case_id"
    selected.to_csv(matrix_out)
    write_case_list(case_list_out, usable_cases)

    all_cases = sorted(label_cases | wsi_cases | clinic_cases | gene_cases)
    report = pd.DataFrame(
        {
            "case_id": all_cases,
            "in_label": [case_id in label_cases for case_id in all_cases],
            "has_wsi": [case_id in wsi_cases for case_id in all_cases],
            "has_clinic": [case_id in clinic_cases for case_id in all_cases],
            "has_gene": [case_id in gene_cases for case_id in all_cases],
            "dualmodal_available": [case_id in set(ordered_dual_cases) for case_id in all_cases],
            "trimodal_gene_ready": [case_id in set(usable_cases) for case_id in all_cases],
        }
    )
    report.to_csv(report_out, index=False, encoding="utf-8-sig")

    print("\n[{}]".format(name.upper()))
    print("label cases:", len(label_cases))
    print("WSI cases:", len(wsi_cases))
    print("clinical cases:", len(clinic_cases))
    print("dual-modal aligned cases:", len(ordered_dual_cases))
    print("gene expression cases:", len(gene_cases))
    print("scFoundation input cases:", len(usable_cases))
    print("genes:", selected.shape[1])
    if missing_scf_genes is not None:
        print("missing scFoundation genes filled with zero:", missing_scf_genes)
    print("saved matrix:", matrix_out)
    print("saved case order:", case_list_out)
    print("saved report:", report_out)


def main():
    parser = argparse.ArgumentParser(
        description="Create scFoundation bulk input CSVs aligned to available trimodal cases."
    )
    parser.add_argument(
        "--dataset",
        choices=["brca", "lihc", "coadread"],
        required=True,
    )
    parser.add_argument("--label_file", required=True)
    parser.add_argument("--wsi_dir", required=True)
    parser.add_argument("--clinic_dir", required=True)
    parser.add_argument("--gene_files", nargs="+", required=True)
    parser.add_argument(
        "--out_dir",
        default="outputs/gene_preprocess",
    )
    parser.add_argument(
        "--scfoundation_gene_list",
        default="",
        help="If present, output CSV columns are aligned to scFoundation's 19264-gene order.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    gene_list = load_scfoundation_gene_list(args.scfoundation_gene_list)
    config = {
        "label_file": args.label_file,
        "wsi_dir": args.wsi_dir,
        "clinic_dir": args.clinic_dir,
        "gene_files": args.gene_files,
    }
    process_dataset(args.dataset, config, out_dir, gene_list)


if __name__ == "__main__":
    main()
