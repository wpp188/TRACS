import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def build_discrete_survival_labels(patients_df, label_col, censorship_col, n_bins=4, eps=1e-6):
    patients_df = patients_df.copy()
    uncensored = patients_df[patients_df[censorship_col] < 1]
    bin_source = uncensored[label_col].dropna()

    if bin_source.nunique() < n_bins:
        bin_source = patients_df[label_col].dropna()

    try:
        _, q_bins = pd.qcut(
            bin_source,
            q=n_bins,
            retbins=True,
            labels=False,
            duplicates="drop",
        )
    except ValueError:
        q_bins = np.linspace(bin_source.min(), bin_source.max(), n_bins + 1)

    if len(q_bins) - 1 < n_bins:
        q_bins = np.linspace(bin_source.min(), bin_source.max(), n_bins + 1)
    if q_bins[0] == q_bins[-1]:
        q_bins = np.linspace(q_bins[0] - eps, q_bins[-1] + eps, n_bins + 1)

    q_bins[-1] = patients_df[label_col].max() + eps
    q_bins[0] = patients_df[label_col].min() - eps

    patients_df["disc_label"] = pd.cut(
        patients_df[label_col],
        bins=q_bins,
        labels=False,
        right=False,
        include_lowest=True,
    ).astype(int)
    patients_df["stratum"] = (
        patients_df["disc_label"].astype(str) + "_" + patients_df[censorship_col].astype(int).astype(str)
    )
    return patients_df, q_bins


def make_stratified_case_folds(patients_df, n_folds=5, seed=1):
    rng = np.random.default_rng(seed)
    folds = [[] for _ in range(n_folds)]

    for _, group in patients_df.groupby("stratum", sort=True):
        cases = group["case_id"].astype(str).to_numpy().copy()
        rng.shuffle(cases)
        chunks = np.array_split(cases, n_folds)
        for fold_idx, chunk in enumerate(chunks):
            folds[fold_idx].extend(chunk.tolist())

    for fold_idx in range(n_folds):
        folds[fold_idx] = sorted(folds[fold_idx])

    return folds


def write_rotating_splits(out_split_dir, folds):
    out_split_dir = Path(out_split_dir)
    out_split_dir.mkdir(parents=True, exist_ok=True)
    n_folds = len(folds)

    split_summary = []
    for i in range(n_folds):
        test = sorted(folds[i])
        val = sorted(folds[(i + 1) % n_folds])
        train = sorted(
            case_id
            for j in range(n_folds)
            if j not in [i, (i + 1) % n_folds]
            for case_id in folds[j]
        )

        pd.DataFrame({"train": pd.Series(train), "val": pd.Series(val), "test": pd.Series(test)}).to_csv(
            out_split_dir / f"splits_{i}.csv",
            index=False,
        )

        split_summary.append(
            {
                "fold": i,
                "train_cases": len(train),
                "val_cases": len(val),
                "test_cases": len(test),
                "train_val_overlap": len(set(train) & set(val)),
                "train_test_overlap": len(set(train) & set(test)),
                "val_test_overlap": len(set(val) & set(test)),
            }
        )

    return pd.DataFrame(split_summary)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Create a strict non-overlapping TCGA-COADREAD 5-fold study from the current "
            "Virchow2-available files without modifying existing leaked val=test splits."
        )
    )
    parser.add_argument("--source_study", default="tcga_coadread_virchow2_available")
    parser.add_argument("--study", default="tcga_coadread_virchow2_strictcv")
    parser.add_argument("--source_metadata", default="datasets_csv/metadata/tcga_coadread_virchow2_available.csv")
    parser.add_argument(
        "--source_clinical",
        default="datasets_csv/clinical_data/tcga_coadread_virchow2_available_clinical.csv",
    )
    parser.add_argument(
        "--source_prompt_csv",
        default="datasets_csv/prompt_generate/tcga_coadread_virchow2_available_clinical_prompt_1.csv",
    )
    parser.add_argument("--which_splits", default="5foldcv")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--label_col", default="survival_months")
    parser.add_argument("--censorship_col", default="censorship")
    parser.add_argument("--n_bins", type=int, default=4)
    parser.add_argument("--out_dir", default="outputs/tcga_coadread_strictcv_study")
    args = parser.parse_args()

    root = Path.cwd()
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    metadata = pd.read_csv(root / args.source_metadata)
    clinical = pd.read_csv(root / args.source_clinical)
    prompt = pd.read_csv(root / args.source_prompt_csv)

    patients = metadata.drop_duplicates("case_id").copy()
    patients, q_bins = build_discrete_survival_labels(
        patients,
        label_col=args.label_col,
        censorship_col=args.censorship_col,
        n_bins=args.n_bins,
    )

    folds = make_stratified_case_folds(patients, n_folds=args.n_folds, seed=args.seed)
    split_summary = write_rotating_splits(root / "splits" / args.which_splits / args.study, folds)

    out_metadata = root / "datasets_csv" / "metadata" / f"{args.study}.csv"
    out_metadata.parent.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(out_metadata, index=False)

    out_clinical = root / "datasets_csv" / "clinical_data" / f"{args.study}_clinical.csv"
    out_clinical.parent.mkdir(parents=True, exist_ok=True)
    clinical.to_csv(out_clinical, index=False)

    out_prompt = root / "datasets_csv" / "prompt_generate" / f"{args.study}_clinical_prompt_1.csv"
    out_prompt.parent.mkdir(parents=True, exist_ok=True)
    prompt.to_csv(out_prompt, index=False)

    assignment_rows = []
    for fold_idx, fold_cases in enumerate(folds):
        for case_id in fold_cases:
            assignment_rows.append({"case_id": case_id, "fold_as_test": fold_idx})
    assignments = pd.DataFrame(assignment_rows).sort_values(["fold_as_test", "case_id"]).reset_index(drop=True)

    stratum_summary = (
        patients.groupby(["stratum", "disc_label", args.censorship_col])
        .size()
        .rename("n_cases")
        .reset_index()
        .sort_values(["disc_label", args.censorship_col, "stratum"])
        .reset_index(drop=True)
    )

    split_summary.to_csv(out_dir / "strict_split_summary.csv", index=False)
    assignments.to_csv(out_dir / "case_test_fold_assignments.csv", index=False)
    stratum_summary.to_csv(out_dir / "stratum_counts.csv", index=False)

    summary = {
        "source_study": args.source_study,
        "study": args.study,
        "n_cases": int(patients["case_id"].nunique()),
        "n_folds": int(args.n_folds),
        "seed": int(args.seed),
        "label_col": args.label_col,
        "censorship_col": args.censorship_col,
        "n_bins": int(args.n_bins),
        "bins": [float(x) for x in q_bins],
        "metadata_out": str(out_metadata),
        "clinical_out": str(out_clinical),
        "prompt_out": str(out_prompt),
        "split_dir": str(root / "splits" / args.which_splits / args.study),
        "split_summary": split_summary.to_dict(orient="records"),
        "note": (
            "This strictcv study reuses the current COADREAD Virchow2-available files but replaces the leaked "
            "val=test setup with stratified, non-overlapping rotating folds."
        ),
    }

    with (out_dir / "prepare_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
