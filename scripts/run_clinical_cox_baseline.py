import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.metrics import (
    brier_score,
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    integrated_brier_score,
)
from sksurv.util import Surv


def _censorship_col(label_col: str) -> str:
    if label_col == "survival_months":
        return "censorship"
    if label_col == "survival_months_pfi":
        return "censorship_pfi"
    if label_col == "survival_months_dss":
        return "censorship_dss"
    if label_col == "survival_months_pfs":
        return "censorship_pfs"
    raise ValueError(f"Unsupported label_col: {label_col}")


def _read_split_cases(split_csv: Path, key: str) -> list[str]:
    split_df = pd.read_csv(split_csv)
    if key not in split_df.columns:
        raise KeyError(f"{split_csv} does not contain column {key!r}")
    return split_df[key].dropna().astype(str).tolist()


def _make_preprocessor(df: pd.DataFrame, feature_cols: list[str]) -> ColumnTransformer:
    numeric_cols = [
        col for col in feature_cols
        if col in df.columns and col in {"age", "is_female"}
    ]
    categorical_cols = [col for col in feature_cols if col in df.columns and col not in numeric_cols]

    try:
        one_hot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        one_hot = OneHotEncoder(handle_unknown="ignore", sparse=False)

    transformers = []
    if numeric_cols:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_cols,
        ))
    if categorical_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="constant", fill_value="N/A")),
                ("onehot", one_hot),
            ]),
            categorical_cols,
        ))
    if not transformers:
        raise ValueError("No usable Cox clinical feature columns were found.")

    return ColumnTransformer(transformers=transformers)


def _evaluate_fold(model, preprocessor, train_df, test_df, label_col, censorship_col):
    x_test = preprocessor.transform(test_df)
    risk = model.predict(x_test)

    event_train = (1 - train_df[censorship_col].astype(int).to_numpy()).astype(bool)
    time_train = train_df[label_col].astype(float).to_numpy()
    event_test = (1 - test_df[censorship_col].astype(int).to_numpy()).astype(bool)
    time_test = test_df[label_col].astype(float).to_numpy()

    survival_train = Surv.from_arrays(event=event_train, time=time_train)
    survival_test = Surv.from_arrays(event=event_test, time=time_test)

    c_index = concordance_index_censored(event_test, time_test, risk, tied_tol=1e-8)[0]

    try:
        c_index_ipcw = concordance_index_ipcw(survival_train, survival_test, estimate=risk)[0]
    except Exception:
        c_index_ipcw = 0.0

    eval_times = np.array([test_df[label_col].min() + 0.0001, 12.0, 36.0, 60.0])
    survival_fns = model.predict_survival_function(x_test)
    survival_probs = np.asarray([[fn(t) for t in eval_times] for fn in survival_fns])

    try:
        _, bs = brier_score(survival_train, survival_test, estimate=survival_probs, times=eval_times)
    except Exception:
        bs = np.zeros(len(eval_times))

    try:
        ibs = integrated_brier_score(
            survival_train,
            survival_test,
            estimate=survival_probs,
            times=eval_times,
        )
    except Exception:
        ibs = 0.0

    try:
        iauc_list, iauc = cumulative_dynamic_auc(
            survival_train,
            survival_test,
            estimate=risk,
            times=eval_times[1:],
        )
        iauc_list = np.append(iauc_list, 0.0)
    except Exception:
        iauc = 0.0
        iauc_list = np.zeros(len(eval_times))

    return {
        "test_cindex": float(c_index),
        "test_cindex_ipcw": float(c_index_ipcw),
        "test_IBS": float(ibs),
        "test_iauc": float(iauc),
        "test_iauc_list": iauc_list,
        "test_loss": np.nan,
        "test_BS": bs,
        "risk": risk,
    }


def main():
    parser = argparse.ArgumentParser(description="Clinical Cox baseline for SurvPGC-style splits.")
    parser.add_argument("--study", required=True)
    parser.add_argument("--label_file", required=True)
    parser.add_argument("--clinical_file", required=True)
    parser.add_argument("--which_splits", default="5foldcv")
    parser.add_argument("--results_dir", required=True)
    parser.add_argument("--label_col", default="survival_months")
    parser.add_argument("--feature_cols", default="age,is_female,stage,subtype,grade")
    parser.add_argument("--alpha", type=float, default=0.1, help="L2 penalty for CoxPHSurvivalAnalysis.")
    parser.add_argument("--n_iter", type=int, default=100)
    parser.add_argument("--k_start", type=int, default=0)
    parser.add_argument("--k_end", type=int, default=5)
    args = parser.parse_args()

    label_file = Path(args.label_file)
    clinical_file = Path(args.clinical_file)
    split_dir = Path("splits") / args.which_splits / args.study
    out_dir = Path(args.results_dir) / f"{args.study}_clinical_cox_a{args.alpha}_{args.which_splits}_{args.label_col}"
    out_dir.mkdir(parents=True, exist_ok=True)

    censorship_col = _censorship_col(args.label_col)
    feature_cols = [col.strip() for col in args.feature_cols.split(",") if col.strip()]

    metadata = pd.read_csv(label_file, low_memory=False)
    clinical = pd.read_csv(clinical_file, low_memory=False)
    if "Unnamed: 0" in clinical.columns:
        clinical = clinical.drop(columns=["Unnamed: 0"])

    needed = ["case_id", args.label_col, censorship_col]
    base = metadata[needed + [col for col in ["age", "is_female", "site", "oncotree_code"] if col in metadata.columns]].copy()
    base = base.drop_duplicates("case_id")
    table = base.merge(clinical, on="case_id", how="left")
    table = table.replace("", np.nan)

    available_features = [col for col in feature_cols if col in table.columns]
    missing_features = [col for col in feature_cols if col not in table.columns]
    if missing_features:
        print("Warning: missing feature columns ignored:", missing_features)

    with open(out_dir / "experiment.txt", "w", encoding="utf-8") as f:
        json.dump({
            "study": args.study,
            "label_file": str(label_file),
            "clinical_file": str(clinical_file),
            "split_dir": str(split_dir),
            "label_col": args.label_col,
            "censorship_col": censorship_col,
            "feature_cols": available_features,
            "missing_feature_cols": missing_features,
            "alpha": args.alpha,
            "n_iter": args.n_iter,
            "k_start": args.k_start,
            "k_end": args.k_end,
        }, f, indent=2)

    rows = []
    for fold in range(args.k_start, args.k_end):
        split_csv = split_dir / f"splits_{fold}.csv"
        train_cases = _read_split_cases(split_csv, "train")
        test_cases = _read_split_cases(split_csv, "test")

        train_df = table[table["case_id"].isin(train_cases)].copy()
        test_df = table[table["case_id"].isin(test_cases)].copy()

        preprocessor = _make_preprocessor(train_df, available_features)
        x_train = preprocessor.fit_transform(train_df)
        event_train = (1 - train_df[censorship_col].astype(int).to_numpy()).astype(bool)
        time_train = train_df[args.label_col].astype(float).to_numpy()
        survival_train = Surv.from_arrays(event=event_train, time=time_train)

        model = CoxPHSurvivalAnalysis(alpha=args.alpha, n_iter=args.n_iter)
        model.fit(x_train, survival_train)

        fold_result = _evaluate_fold(model, preprocessor, train_df, test_df, args.label_col, censorship_col)
        rows.append({
            "test_cindex": fold_result["test_cindex"],
            "test_cindex_ipcw": fold_result["test_cindex_ipcw"],
            "test_IBS": fold_result["test_IBS"],
            "test_iauc": fold_result["test_iauc"],
            "test_iauc_list": fold_result["test_iauc_list"],
            "test_loss": fold_result["test_loss"],
            "test_BS": fold_result["test_BS"],
        })

        pd.DataFrame({
            "case_id": test_df["case_id"].to_numpy(),
            "time": test_df[args.label_col].to_numpy(),
            "censorship": test_df[censorship_col].to_numpy(),
            "risk": fold_result["risk"],
        }).to_csv(out_dir / f"split_{fold}_risk.csv", index=False)

        print(f"Fold {fold}: test c-index = {fold_result['test_cindex']:.4f}")

    result_df = pd.DataFrame(rows)
    result_df.to_csv(out_dir / "test_result.csv")
    print("\nSaved:", out_dir / "test_result.csv")
    print(result_df[["test_cindex", "test_cindex_ipcw", "test_IBS", "test_iauc"]].agg(["mean", "std"]))


if __name__ == "__main__":
    main()
