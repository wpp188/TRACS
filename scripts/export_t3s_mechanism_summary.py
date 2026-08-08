"""Export saved T3S-noGate attention and gene-residual weights without retraining."""

import argparse
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", required=True, help="Directory containing split_*_results.pkl files")
    parser.add_argument("--cancer", required=True)
    parser.add_argument("--out_dir", required=True)
    return parser.parse_args()


def scalar_or_nan(value):
    if value is None:
        return np.nan
    array = np.asarray(value, dtype=float).reshape(-1)
    return float(array[0]) if array.size else np.nan


def array_values(value, expected_size, name, case_id):
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size != expected_size:
        raise ValueError(f"{case_id}: expected {expected_size} values for {name}, found {array.size}")
    return array


def load_mechanism_records(run_dir):
    rows = []
    seen_case_ids = set()
    pkl_paths = sorted(Path(run_dir).glob("split_*_results.pkl"))
    if not pkl_paths:
        raise FileNotFoundError(f"No split_*_results.pkl files found in {run_dir}")

    for pkl_path in pkl_paths:
        fold = int(pkl_path.stem.split("_")[1])
        with pkl_path.open("rb") as handle:
            predictions = pickle.load(handle)
        for case_id, record in predictions.items():
            if case_id in seen_case_ids:
                raise ValueError(f"Duplicate OOF prediction for case_id={case_id}")
            seen_case_ids.add(case_id)
            attention = record.get("fusionlite_attention")
            if not attention:
                raise ValueError(f"{case_id}: fusionlite_attention was not saved")
            clinic = array_values(attention.get("clinic_pool_attn"), 6, "clinic_pool_attn", case_id)
            gene = array_values(attention.get("gene_pool_attn"), 4, "gene_pool_attn", case_id)
            modality = array_values(
                attention.get("modality_gate_wsi_clinic_gene"), 3, "modality_gate_wsi_clinic_gene", case_id
            )
            row = {
                "case_id": case_id,
                "fold": fold,
                "event_time": float(record["time"]),
                "censorship": float(record["censorship"]),
                "risk": float(record["risk"]),
                "gene_residual_weight": scalar_or_nan(attention.get("gene_residual_weight")),
                "modality_gate_wsi": modality[0],
                "modality_gate_clinic": modality[1],
                "modality_gate_gene": modality[2],
            }
            row.update({f"clinic_token_{index + 1}_attention": value for index, value in enumerate(clinic)})
            row.update({f"gene_token_{index + 1}_attention": value for index, value in enumerate(gene)})
            rows.append(row)
    return pd.DataFrame(rows)


def make_summary(frame, cancer):
    numeric_columns = [column for column in frame.columns if column not in {"case_id", "fold"}]
    rows = []
    for column in numeric_columns:
        values = frame[column].dropna()
        rows.append(
            {
                "cancer": cancer,
                "quantity": column,
                "n": int(len(values)),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "median": float(values.median()),
                "q1": float(values.quantile(0.25)),
                "q3": float(values.quantile(0.75)),
                "min": float(values.min()),
                "max": float(values.max()),
            }
        )
    return pd.DataFrame(rows)


def plot_summary(frame, cancer, out_path):
    clinic_columns = [f"clinic_token_{index}_attention" for index in range(1, 7)]
    gene_columns = [f"gene_token_{index}_attention" for index in range(1, 5)]
    figure, axes = plt.subplots(1, 3, figsize=(13, 3.8))

    axes[0].hist(frame["gene_residual_weight"].dropna(), bins=30, color="#2166ac", edgecolor="white")
    axes[0].set_title("Gene residual weight")
    axes[0].set_xlabel("Patient-level weight")
    axes[0].set_ylabel("OOF cases")

    axes[1].bar(range(1, 7), frame[clinic_columns].mean().to_numpy(), color="#4daf4a")
    axes[1].set_title("Mean clinic-token attention")
    axes[1].set_xlabel("Clinic token")
    axes[1].set_ylabel("Attention")
    axes[1].set_xticks(range(1, 7))

    axes[2].bar(range(1, 5), frame[gene_columns].mean().to_numpy(), color="#984ea3")
    axes[2].set_title("Mean gene-token attention")
    axes[2].set_xlabel("Gene token")
    axes[2].set_ylabel("Attention")
    axes[2].set_xticks(range(1, 5))

    figure.suptitle(f"{cancer}: saved T3S-noGate mechanism weights", y=1.02)
    figure.tight_layout()
    figure.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = load_mechanism_records(args.run_dir)
    summary = make_summary(frame, args.cancer)
    frame.to_csv(out_dir / f"{args.cancer.lower()}_mechanism_patient_level.csv", index=False)
    summary.to_csv(out_dir / f"{args.cancer.lower()}_mechanism_summary.csv", index=False)
    plot_summary(frame, args.cancer, out_dir / f"{args.cancer.lower()}_mechanism_weights.png")
    print(f"Saved {len(frame)} OOF records for {args.cancer}")


if __name__ == "__main__":
    main()
