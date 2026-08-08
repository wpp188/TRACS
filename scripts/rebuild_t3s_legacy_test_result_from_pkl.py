"""Rebuild a legacy T3S five-fold test_result.csv from saved split result pickles.

Use this only after an interrupted run has all five split_*_results.pkl files.
It avoids retraining completed folds and mirrors the legacy metric calculations.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sksurv.metrics import (
    brier_score,
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    integrated_brier_score,
)
from sksurv.util import Surv


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", required=True, help="Leaf run directory containing split_*_results.pkl")
    parser.add_argument("--label_file", required=True)
    parser.add_argument("--out_csv", default=None, help="Defaults to <run_dir>/test_result.csv")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def resolve_run_dir(path):
    path = Path(path)
    if any(path.glob("split_*_results.pkl")):
        return path
    candidates = sorted({candidate.parent for candidate in path.rglob("split_0_results.pkl")})
    if len(candidates) != 1:
        raise FileNotFoundError(
            "Expected exactly one leaf run directory below {}, found {}".format(path, len(candidates))
        )
    return candidates[0]


def legacy_reference_survival(label_file, split_csv):
    labels = pd.read_csv(label_file).drop_duplicates("case_id").copy()
    required = {"survival_months", "censorship"}
    missing = required.difference(labels.columns)
    if missing:
        raise ValueError("{} is missing columns {}".format(label_file, sorted(missing)))
    labels = labels.set_index("case_id")
    split_frame = pd.read_csv(split_csv)
    split_case_ids = []
    for column in ("train", "val", "test"):
        if column not in split_frame.columns:
            raise ValueError("{} is missing split column {}".format(split_csv, column))
        for value in split_frame[column].dropna().astype(str):
            case_id = value if value in labels.index else value[:12]
            if case_id not in labels.index:
                raise KeyError("{} from {} was not found in {}".format(value, split_csv, label_file))
            split_case_ids.append(case_id)
    reference = labels.loc[split_case_ids]
    return Surv.from_arrays(
        event=(1.0 - reference["censorship"].to_numpy(dtype=float)).astype(bool),
        time=reference["survival_months"].to_numpy(dtype=float),
    )


def load_fold_predictions(pkl_path):
    with pkl_path.open("rb") as handle:
        records = pickle.load(handle)
    rows = []
    for case_id, record in records.items():
        logits = np.asarray(record["logits"], dtype=float).reshape(-1)
        if logits.size != 4:
            raise ValueError("{}: expected four logits for {}, found {}".format(pkl_path, case_id, logits.size))
        rows.append(
            {
                "case_id": case_id,
                "event_time": float(record["time"]),
                "censorship": float(record["censorship"]),
                "risk": float(record["risk"]),
                "logits": logits,
            }
        )
    if not rows:
        raise ValueError("{} contains no patient results".format(pkl_path))
    return pd.DataFrame(rows)


def legacy_metrics(frame, survival_reference):
    risk = frame["risk"].to_numpy(dtype=float)
    censorship = frame["censorship"].to_numpy(dtype=float)
    event_times = frame["event_time"].to_numpy(dtype=float)
    logits = np.vstack(frame["logits"].to_numpy())
    hazards = 1.0 / (1.0 + np.exp(-logits))
    survival_by_bin = np.cumprod(1.0 - hazards, axis=1)

    valid = ~np.isnan(risk)
    risk = risk[valid]
    censorship = censorship[valid]
    event_times = event_times[valid]
    survival_by_bin = survival_by_bin[valid]
    survival_test = Surv.from_arrays(event=(1.0 - censorship).astype(bool), time=event_times)
    times = np.asarray([event_times.min() + 0.0001, 12.0, 36.0, 60.0])

    try:
        c_index = float(
            concordance_index_censored((1.0 - censorship).astype(bool), event_times, risk, tied_tol=1e-08)[0]
        )
    except Exception:
        c_index = np.nan
    try:
        c_index_ipcw = float(concordance_index_ipcw(survival_reference, survival_test, estimate=risk)[0])
    except Exception:
        c_index_ipcw = 0.0
    try:
        _, brier = brier_score(survival_reference, survival_test, estimate=survival_by_bin, times=times)
        brier = np.asarray(brier, dtype=float)
    except Exception:
        brier = np.asarray([0.0])
    try:
        ibs = float(integrated_brier_score(survival_reference, survival_test, estimate=survival_by_bin, times=times))
    except Exception:
        ibs = 0.0
    try:
        iauc_list, iauc = cumulative_dynamic_auc(
            survival_reference, survival_test, estimate=1.0 - survival_by_bin[:, 1:], times=times[1:]
        )
        iauc_list = np.append(iauc_list, 0.0)
        iauc = float(iauc)
    except Exception:
        iauc_list = np.asarray([0.0])
        iauc = 0.0
    return {
        "test_cindex": c_index,
        "test_cindex_ipcw": c_index_ipcw,
        "test_IBS": ibs,
        "test_iauc": iauc,
        "test_iauc_list": iauc_list.tolist(),
        "test_loss": np.nan,
        "test_BS": brier.tolist(),
    }


def main():
    args = parse_args()
    run_dir = resolve_run_dir(args.run_dir)
    pkl_paths = {int(path.stem.split("_")[1]): path for path in run_dir.glob("split_*_results.pkl")}
    expected_folds = set(range(5))
    missing_folds = sorted(expected_folds.difference(pkl_paths))
    if missing_folds:
        raise FileNotFoundError("Missing result pkl for fold(s): {}".format(missing_folds))
    if set(pkl_paths).difference(expected_folds):
        raise ValueError("Unexpected fold pkl files: {}".format(sorted(set(pkl_paths).difference(expected_folds))))

    out_path = Path(args.out_csv) if args.out_csv else run_dir / "test_result.csv"
    if out_path.exists() and not args.overwrite:
        raise FileExistsError("{} already exists; pass --overwrite to replace it".format(out_path))
    rows = []
    for fold in range(5):
        split_csv = run_dir / "splits_{}.csv".format(fold)
        if not split_csv.exists():
            raise FileNotFoundError("Missing split file {}".format(split_csv))
        survival_reference = legacy_reference_survival(args.label_file, split_csv)
        rows.append(legacy_metrics(load_fold_predictions(pkl_paths[fold]), survival_reference))
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print("Rebuilt five-fold legacy metrics from pkl files: {}".format(out_path))


if __name__ == "__main__":
    main()
