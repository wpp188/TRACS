"""Recreate TRACS quantitative figures in the supplied SurvPGC paper's visual style.

The script uses only archived held-out patient predictions and completed metric
files. It creates Figure 3 plus Supplementary Figures S2-S4 and S10-S12; it
does not train models or reuse any image from the reference paper.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sksurv.metrics import concordance_index_censored


COHORTS = ["LIHC", "BRCA", "COADREAD"]
KM_MODELS = ["E2", "B1", "B2", "B3", "B4", "B5", "F1", "B0"]
MODEL_LABELS = {
    "E2": "E2",
    "B1": "TRACS + global gate",
    "B2": "TRACS - residual",
    "B3": "TRACS - dual path",
    "B4": "TRACS - tri-aux",
    "B5": "TRACS - gated pooling",
    "F1": "TRACS + one-hot clinic",
    "B0": "TRACS",
}
RISK_COLORS = {"high": "#5B9BD5", "low": "#FF9E4A"}
BOX_COLORS = ["#7DA7D9", "#F1B870", "#D68E8E", "#7DBB8B", "#B8A0C9", "#72B7B2", "#E7C955", "#8C8C8C"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def configure_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 5.2,
            "axes.labelsize": 5.2,
            "axes.titlesize": 5.2,
            "xtick.labelsize": 5.2,
            "ytick.labelsize": 5.2,
            "legend.fontsize": 5.2,
            "axes.linewidth": 0.65,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 600,
        }
    )


def save_figure(figure, figure_dir: Path, stem: str):
    figure_dir.mkdir(parents=True, exist_ok=True)
    base = figure_dir / stem
    for extension in [".svg", ".pdf"]:
        figure.savefig(base.with_suffix(extension), bbox_inches="tight", facecolor="white")
    figure.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    figure.savefig(
        base.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white", pil_kwargs={"compression": "tiff_lzw"}
    )
    plt.close(figure)


def write_source(frame: pd.DataFrame, source_dir: Path, filename: str):
    source_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(source_dir / filename, index=False)


def build_result_registry(project_root: Path) -> dict[tuple[str, str], list[Path]]:
    summary_dir = project_root / "results1" / "summary_tables_and_docs"
    completed = pd.read_csv(summary_dir / "T3S_PUBLICATION_USEFUL_RESULTS_PERFOLD_20260714.csv")
    archived = pd.read_csv(summary_dir / "T3S_NOGATE_ALL_COMPLETED_RESULTS_PERFOLD_20260707.csv")
    archived = archived.rename(columns={"model_id": "experiment_id", "source_files": "source_file"})
    archived_b1 = archived[archived["experiment_id"].eq("B1")]
    all_rows = pd.concat([completed, archived_b1], ignore_index=True, sort=False)
    registry = {}
    for cohort in COHORTS:
        for model in KM_MODELS:
            rows = all_rows[(all_rows["cancer"].eq(cohort)) & (all_rows["experiment_id"].eq(model))]
            if rows.empty:
                raise ValueError(f"No completed result record for {cohort}/{model}")
            source_text = str(rows["source_file"].iloc[0])
            first_source = source_text.split(" ; ")[0].strip()
            result_dir = Path(first_source).parent
            result_paths = sorted(result_dir.glob("split_*_results.pkl"))
            if len(result_paths) != 5:
                raise ValueError(f"Expected five result pickles for {cohort}/{model} in {result_dir}, found {len(result_paths)}")
            registry[(cohort, model)] = result_paths
    return registry


def load_held_out_predictions(result_paths: list[Path], cohort: str, model: str) -> pd.DataFrame:
    records_out = []
    seen_cases = set()
    for fold, path in enumerate(result_paths):
        with path.open("rb") as handle:
            records = pickle.load(handle)
        for case_id, record in records.items():
            if case_id in seen_cases:
                raise ValueError(f"Duplicate held-out case {case_id} in {cohort}/{model}")
            seen_cases.add(case_id)
            records_out.append(
                {
                    "cohort": cohort,
                    "model": model,
                    "case_id": case_id,
                    "fold": fold,
                    "event_time": float(record["time"]),
                    "censorship": float(record["censorship"]),
                    "event": int(round(1.0 - float(record["censorship"]))),
                    "risk": float(record["risk"]),
                }
            )
    return pd.DataFrame(records_out)


def km_estimate(times: np.ndarray, events: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"time": times, "event": events.astype(int)}).sort_values("time")
    survival = 1.0
    greenwood_sum = 0.0
    rows = [{"time": 0.0, "survival": 1.0, "lower": 1.0, "upper": 1.0}]
    for time in np.sort(frame.loc[frame["event"].eq(1), "time"].unique()):
        n_risk = int((frame["time"] >= time).sum())
        deaths = int(((frame["time"] == time) & frame["event"].eq(1)).sum())
        if n_risk <= 0 or deaths <= 0:
            continue
        survival *= 1.0 - deaths / n_risk
        if n_risk > deaths:
            greenwood_sum += deaths / (n_risk * (n_risk - deaths))
        # Log-log confidence limits are evaluated only when survival is strictly positive.
        if 0 < survival < 1 and greenwood_sum > 0:
            se_loglog = np.sqrt(greenwood_sum) / abs(np.log(survival))
            lower = np.exp(-np.exp(np.log(-np.log(survival)) + 1.96 * se_loglog))
            upper = np.exp(-np.exp(np.log(-np.log(survival)) - 1.96 * se_loglog))
        else:
            lower, upper = survival, survival
        rows.append({"time": float(time), "survival": survival, "lower": lower, "upper": upper})
    return pd.DataFrame(rows)


def logrank_pvalue(times: np.ndarray, events: np.ndarray, high_group: np.ndarray) -> float:
    frame = pd.DataFrame({"time": times, "event": events.astype(int), "high": high_group.astype(bool)})
    observed_minus_expected = 0.0
    variance = 0.0
    for time in np.sort(frame.loc[frame["event"].eq(1), "time"].unique()):
        n_all = int((frame["time"] >= time).sum())
        n_high = int(((frame["time"] >= time) & frame["high"]).sum())
        d_all = int(((frame["time"] == time) & frame["event"].eq(1)).sum())
        d_high = int(((frame["time"] == time) & frame["event"].eq(1) & frame["high"]).sum())
        if n_all <= 1:
            continue
        expected_high = d_all * n_high / n_all
        variance_high = n_high * (n_all - n_high) * d_all * (n_all - d_all) / (n_all**2 * (n_all - 1))
        observed_minus_expected += d_high - expected_high
        variance += variance_high
    return float(chi2.sf(observed_minus_expected**2 / variance, 1)) if variance > 0 else float("nan")


def format_pvalue(pvalue: float) -> str:
    if not np.isfinite(pvalue):
        return "p-value = NA"
    return "p-value < 0.001" if pvalue < 0.001 else f"p-value = {pvalue:.4f}"


def draw_reference_km_panel(axis, frame: pd.DataFrame, cohort: str, model: str) -> pd.DataFrame:
    threshold = frame["risk"].median()
    assigned = frame.copy()
    assigned["risk_group"] = np.where(assigned["risk"] >= threshold, "high", "low")
    pvalue = logrank_pvalue(
        assigned["event_time"].to_numpy(dtype=float),
        assigned["event"].to_numpy(dtype=int),
        assigned["risk_group"].eq("high").to_numpy(),
    )
    horizon = 120.0
    for group in ["high", "low"]:
        subset = assigned[assigned["risk_group"].eq(group)]
        curve = km_estimate(subset["event_time"].to_numpy(dtype=float), subset["event"].to_numpy(dtype=int))
        curve = curve[curve["time"] <= horizon].copy()
        if curve.iloc[-1]["time"] < horizon:
            tail = curve.iloc[-1].copy()
            tail["time"] = horizon
            curve = pd.concat([curve, tail.to_frame().T], ignore_index=True)
        axis.step(curve["time"], curve["survival"], where="post", color=RISK_COLORS[group], lw=0.9, label=group)
        axis.fill_between(curve["time"], curve["lower"], curve["upper"], step="post", color=RISK_COLORS[group], alpha=0.25)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#8A8A8A")
        spine.set_linewidth(0.55)
    axis.set_xlim(0, horizon)
    axis.set_ylim(-0.03, 1.03)
    axis.set_xticks(np.arange(0, 121, 20))
    axis.set_yticks(np.arange(0, 1.01, 0.2))
    axis.tick_params(axis="both", labelsize=5.2, width=0.5, length=2.0, color="#707070", pad=1)
    axis.set_xlabel("timeline", labelpad=1.1)
    axis.set_ylabel("")
    axis.set_title(f"TCGA-{cohort}-{MODEL_LABELS[model]}\n{format_pvalue(pvalue)}", pad=2.1)
    axis.legend(loc="upper right", fontsize=5.2, handlelength=1.35, borderpad=0.22, labelspacing=0.15)
    assigned["median_risk_threshold"] = threshold
    assigned["logrank_p"] = pvalue
    return assigned


def plot_km_grid(cohort: str, prediction_cache: dict[tuple[str, str], pd.DataFrame], figure_dir: Path, source_dir: Path, stem: str):
    figure, axes = plt.subplots(2, 4, figsize=(7.15, 3.45), constrained_layout=True)
    source_frames = []
    for axis, model in zip(axes.ravel(), KM_MODELS):
        source_frames.append(draw_reference_km_panel(axis, prediction_cache[(cohort, model)], cohort, model))
    write_source(pd.concat(source_frames, ignore_index=True), source_dir, f"{stem}_source.csv")
    summary = (
        pd.concat(source_frames, ignore_index=True)
        .groupby(["cohort", "model", "risk_group", "median_risk_threshold", "logrank_p"], as_index=False)
        .agg(n=("case_id", "size"), events=("event", "sum"), censored=("event", lambda series: int((series == 0).sum())))
    )
    write_source(summary, source_dir, f"{stem}_summary.csv")
    save_figure(figure, figure_dir, stem)


def plot_censoring_distribution(prediction_cache: dict[tuple[str, str], pd.DataFrame], figure_dir: Path, source_dir: Path):
    figure, axes = plt.subplots(2, 2, figsize=(5.6, 3.85), constrained_layout=True)
    source_frames = []
    for axis, cohort in zip([axes[0, 0], axes[0, 1], axes[1, 0]], ["LIHC", "BRCA", "COADREAD"]):
        frame = prediction_cache[(cohort, "B0")].copy()
        bins = np.arange(0, 126, 6)
        event_counts, edges = np.histogram(frame.loc[frame["event"].eq(1), "event_time"], bins=bins)
        censor_counts, _ = np.histogram(frame.loc[frame["event"].eq(0), "event_time"], bins=bins)
        counts = pd.DataFrame(
            {
                "cohort": cohort,
                "bin_left_months": edges[:-1],
                "bin_right_months": edges[1:],
                "events": event_counts,
                "censored": censor_counts,
            }
        )
        source_frames.append(counts)
        axis.bar(edges[:-1], event_counts, width=5.4, align="edge", color="#5B9BD5", label="event")
        axis.bar(edges[:-1], censor_counts, width=5.4, align="edge", bottom=event_counts, color="#FF9E4A", label="censor")
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("#8A8A8A")
            spine.set_linewidth(0.55)
        axis.set_xlim(0, 120)
        axis.set_xticks(np.arange(0, 121, 20))
        axis.tick_params(axis="both", labelsize=5.2, width=0.5, length=2.0, color="#707070", pad=1)
        axis.set_title(f"TCGA-{cohort}", pad=2.0)
        axis.set_xlabel("Survival Time (Months)", labelpad=1)
        axis.set_ylabel("Number of Patients", labelpad=1)
        axis.legend(loc="upper right", fontsize=5.2, handlelength=1.1, borderpad=0.22, labelspacing=0.15)
    axes[1, 1].axis("off")
    write_source(pd.concat(source_frames, ignore_index=True), source_dir, "FigS2_censoring_distribution_source.csv")
    save_figure(figure, figure_dir, "FigS2_censoring_distribution")


def bootstrap_cindex(frame: pd.DataFrame, n_boot: int, seed: int) -> np.ndarray:
    event = frame["event"].to_numpy(dtype=bool)
    time = frame["event_time"].to_numpy(dtype=float)
    risk = frame["risk"].to_numpy(dtype=float)
    random_state = np.random.RandomState(seed)
    values = []
    for _ in range(n_boot):
        indices = random_state.randint(0, len(frame), size=len(frame))
        try:
            with np.errstate(divide="ignore", invalid="ignore"):
                value = concordance_index_censored(event[indices], time[indices], risk[indices])[0]
        except ValueError:
            continue
        if np.isfinite(value):
            values.append(float(value))
    if len(values) < max(100, n_boot // 2):
        raise ValueError("Too few valid bootstrap C-index estimates")
    return np.asarray(values, dtype=float)


def plot_bootstrap_boxplots(cohort: str, prediction_cache: dict[tuple[str, str], pd.DataFrame], figure_dir: Path, source_dir: Path, n_boot: int, seed: int, stem: str):
    figure, axes = plt.subplots(2, 3, figsize=(7.15, 4.2), constrained_layout=True)
    source_rows = []
    all_samples = []
    for fold in range(5):
        for model_index, model in enumerate(KM_MODELS):
            frame = prediction_cache[(cohort, model)]
            before = len(frame)
            fold_frame = frame[frame["fold"].eq(fold)].copy()
            after = len(fold_frame)
            if after == 0 or after == before:
                raise ValueError(f"Unexpected fold subset for {cohort}/{model}/fold{fold}")
            values = bootstrap_cindex(fold_frame, n_boot=n_boot, seed=seed + fold * 101 + model_index * 13)
            all_samples.append(values)
            source_rows.extend(
                {
                    "cohort": cohort,
                    "fold": fold,
                    "model": model,
                    "bootstrap_index": bootstrap_index,
                    "c_index": value,
                    "n_patients": after,
                }
                for bootstrap_index, value in enumerate(values, start=1)
            )
        axis = axes.ravel()[fold]
        boxes = axis.boxplot(
            all_samples[-len(KM_MODELS):],
            positions=np.arange(1, len(KM_MODELS) + 1),
            widths=0.58,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "#404040", "linewidth": 0.65},
            boxprops={"linewidth": 0.55, "edgecolor": "#666666"},
            whiskerprops={"linewidth": 0.55, "color": "#666666"},
            capprops={"linewidth": 0.55, "color": "#666666"},
        )
        for patch, color in zip(boxes["boxes"], BOX_COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.84)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_color("#8A8A8A")
            spine.set_linewidth(0.55)
        axis.set_title(f"TCGA-{cohort} C-index\nFold {fold + 1}", pad=2.0)
        axis.set_xticks(np.arange(1, len(KM_MODELS) + 1), KM_MODELS, rotation=35, ha="right")
        axis.set_ylabel("C-index" if fold in [0, 3] else "")
        axis.tick_params(axis="both", labelsize=5.2, width=0.5, length=2.0, color="#707070", pad=1)
        axis.set_ylim(0.35, 1.02)
    axes.ravel()[5].axis("off")
    source = pd.DataFrame(source_rows)
    write_source(source, source_dir, f"{stem}_source.csv")
    save_figure(figure, figure_dir, stem)


def main():
    args = parse_args()
    configure_style()
    project_root = args.project_root.resolve()
    out_dir = args.out_dir or project_root / "results1" / "manuscript_reference_matched_figures_20260729"
    figure_dir = out_dir / "figures"
    source_dir = out_dir / "source_data"
    registry = build_result_registry(project_root)
    predictions = {
        (cohort, model): load_held_out_predictions(paths, cohort, model)
        for (cohort, model), paths in registry.items()
    }

    plot_km_grid("LIHC", predictions, figure_dir, source_dir, "Fig3_KM_LIHC")
    plot_censoring_distribution(predictions, figure_dir, source_dir)
    plot_km_grid("BRCA", predictions, figure_dir, source_dir, "FigS3_KM_BRCA")
    plot_km_grid("COADREAD", predictions, figure_dir, source_dir, "FigS4_KM_COADREAD")
    plot_bootstrap_boxplots("LIHC", predictions, figure_dir, source_dir, args.n_boot, args.seed, "FigS10_bootstrap_cindex_LIHC")
    plot_bootstrap_boxplots("BRCA", predictions, figure_dir, source_dir, args.n_boot, args.seed + 1000, "FigS11_bootstrap_cindex_BRCA")
    plot_bootstrap_boxplots("COADREAD", predictions, figure_dir, source_dir, args.n_boot, args.seed + 2000, "FigS12_bootstrap_cindex_COADREAD")

    manifest = {
        "style": "Reference-paper matched SurvPGC figure families, recreated from TRACS data.",
        "main": ["Fig3_KM_LIHC"],
        "supplementary": ["FigS2_censoring_distribution", "FigS3_KM_BRCA", "FigS4_KM_COADREAD", "FigS10_bootstrap_cindex_LIHC", "FigS11_bootstrap_cindex_BRCA", "FigS12_bootstrap_cindex_COADREAD"],
        "scope": "All plots are exploratory internal analyses under the legacy protocol; not external validation.",
        "n_boot": args.n_boot,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "README.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved reference-matched figures to {figure_dir}")
    print(f"Saved source data to {source_dir}")


if __name__ == "__main__":
    main()
