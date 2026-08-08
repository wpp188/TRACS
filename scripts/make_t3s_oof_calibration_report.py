"""Build exploratory internal calibration artifacts from saved T3S OOF predictions.

This script performs no model training. It reconstructs discrete survival curves
from the saved four-bin logits and compares predicted event probabilities with
Kaplan-Meier estimates in risk-quantile groups.
"""

import argparse
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", required=True, help="Directory containing split_*_results.pkl files")
    parser.add_argument("--label_file", required=True, help="Metadata CSV used by the legacy run")
    parser.add_argument("--cancer", required=True, help="Cohort name used in output files")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--n_groups", type=int, default=5, help="Maximum number of prediction-quantile groups")
    return parser.parse_args()


def load_oof_predictions(run_dir):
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
            logits = np.asarray(record["logits"], dtype=float).reshape(-1)
            if logits.size != 4:
                raise ValueError(f"Expected four logits for {case_id}, found {logits.size}")
            rows.append(
                {
                    "case_id": case_id,
                    "fold": fold,
                    "event_time": float(record["time"]),
                    "censorship": float(record["censorship"]),
                    "risk": float(record["risk"]),
                    "logits": logits,
                }
            )
    return pd.DataFrame(rows)


def legacy_time_bins(label_file):
    labels = pd.read_csv(label_file).drop_duplicates("case_id").copy()
    required = {"survival_months", "censorship"}
    if not required.issubset(labels.columns):
        raise ValueError(f"{label_file} must contain {sorted(required)}")

    uncensored = labels.loc[labels["censorship"] < 1, "survival_months"].dropna()
    _, bins = pd.qcut(uncensored, q=4, retbins=True, labels=False, duplicates="drop")
    if len(bins) != 5:
        raise ValueError(f"Expected four discrete bins, found edges={bins.tolist()}")
    eps = 1e-6
    bins[0] = labels["survival_months"].min() - eps
    bins[-1] = labels["survival_months"].max() + eps
    return bins


def km_event_probability(times, events, horizon):
    """Return 1 - Kaplan-Meier survival at the specified horizon."""
    frame = pd.DataFrame({"time": times, "event": events}).sort_values("time")
    at_risk = len(frame)
    survival = 1.0
    for event_time, group in frame.groupby("time", sort=True):
        if event_time > horizon or at_risk == 0:
            break
        events_at_time = int(group["event"].sum())
        if events_at_time:
            survival *= 1.0 - events_at_time / at_risk
        at_risk -= len(group)
    return float(1.0 - survival)


def quantile_groups(values, n_groups):
    unique_count = int(pd.Series(values).nunique())
    groups = min(n_groups, unique_count)
    if groups < 2:
        return pd.Series(np.ones(len(values), dtype=int), index=values.index)
    return pd.qcut(values, q=groups, labels=False, duplicates="drop").astype(int) + 1


def build_calibration_table(oof, bins, n_groups, cancer):
    logits = np.vstack(oof["logits"].to_numpy())
    hazards = 1.0 / (1.0 + np.exp(-logits))
    survival = np.cumprod(1.0 - hazards, axis=1)
    rows = []

    for bin_idx in range(4):
        horizon = float(bins[bin_idx + 1])
        predicted_event = pd.Series(1.0 - survival[:, bin_idx], index=oof.index)
        grouped = quantile_groups(predicted_event, n_groups)
        for group_id, indices in grouped.groupby(grouped).groups.items():
            subset = oof.loc[list(indices)]
            observed_event = km_event_probability(
                subset["event_time"], 1.0 - subset["censorship"], horizon
            )
            rows.append(
                {
                    "cancer": cancer,
                    "time_bin": bin_idx,
                    "horizon_months": horizon,
                    "risk_quantile_group": int(group_id),
                    "n": int(len(subset)),
                    "events_total": int((subset["censorship"] < 1).sum()),
                    "events_by_horizon": int(
                        ((subset["censorship"] < 1) & (subset["event_time"] <= horizon)).sum()
                    ),
                    "mean_predicted_event_probability": float(predicted_event.loc[list(indices)].mean()),
                    "observed_km_event_probability": observed_event,
                }
            )
    return pd.DataFrame(rows)


def plot_calibration(calibration, cancer, out_path):
    time_bins = sorted(calibration["time_bin"].unique())
    figure, axes = plt.subplots(1, len(time_bins), figsize=(4.2 * len(time_bins), 3.8), squeeze=False)
    for axis, bin_idx in zip(axes.flat, time_bins):
        subset = calibration.loc[calibration["time_bin"] == bin_idx]
        axis.plot([0, 1], [0, 1], color="0.45", linestyle="--", linewidth=1)
        axis.scatter(
            subset["mean_predicted_event_probability"],
            subset["observed_km_event_probability"],
            color="#2166ac",
            s=38,
        )
        for _, row in subset.iterrows():
            axis.annotate(f"Q{int(row['risk_quantile_group'])}",
                          (row["mean_predicted_event_probability"], row["observed_km_event_probability"]),
                          xytext=(4, 4), textcoords="offset points", fontsize=8)
        horizon = subset["horizon_months"].iloc[0]
        axis.set_title(f"{horizon:.1f} months")
        axis.set_xlabel("Mean predicted event probability")
        axis.set_ylabel("Observed KM event probability")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_aspect("equal", adjustable="box")
    figure.suptitle(f"{cancer}: exploratory OOF internal calibration", y=1.02)
    figure.tight_layout()
    figure.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    oof = load_oof_predictions(args.run_dir)
    bins = legacy_time_bins(args.label_file)
    calibration = build_calibration_table(oof, bins, args.n_groups, args.cancer)

    oof_export = oof.drop(columns="logits").copy()
    oof_export["event"] = 1.0 - oof_export["censorship"]
    oof_export.to_csv(out_dir / f"{args.cancer.lower()}_oof_calibration_predictions.csv", index=False)
    calibration.to_csv(out_dir / f"{args.cancer.lower()}_oof_calibration_by_risk_group.csv", index=False)
    plot_calibration(calibration, args.cancer, out_dir / f"{args.cancer.lower()}_oof_calibration.png")

    metadata = {
        "cancer": args.cancer,
        "run_dir": str(Path(args.run_dir).resolve()),
        "label_file": str(Path(args.label_file).resolve()),
        "n_oof_cases": int(len(oof)),
        "n_total_events": int((oof["censorship"] < 1).sum()),
        "legacy_global_time_bin_edges_months": [float(value) for value in bins],
        "n_risk_quantile_groups_requested": args.n_groups,
        "interpretation": "Exploratory internal OOF calibration under the legacy protocol; not external validation.",
    }
    with (out_dir / f"{args.cancer.lower()}_oof_calibration_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2)
    print(json.dumps(metadata, ensure_ascii=False))


if __name__ == "__main__":
    main()
