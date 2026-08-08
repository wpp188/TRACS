"""Create reproducible TRACS manuscript figures from completed result files.

The figures are descriptive/exploratory under the legacy cross-validation
protocol. This script performs no training and does not alter source results.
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
from matplotlib.gridspec import GridSpec
from scipy.stats import chi2


COHORTS = ["BRCA", "LIHC", "COADREAD"]
COHORT_COLORS = {"BRCA": "#3775BA", "LIHC": "#B64342", "COADREAD": "#42949E"}
METHOD_COLORS = {"TRACS": "#0F4D92", "E2": "#B64342"}
# Reference-paper Kaplan-Meier convention: high risk is blue and low risk is orange.
RISK_COLORS = {"High risk": "#5B9BD5", "Low risk": "#FF9E4A"}
METRICS = ["C-index", "iAUC", "IBS"]
METRIC_LABELS = {"C-index": "C-index", "iAUC": "iAUC", "IBS": "Integrated Brier score"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--project_root", type=Path, default=default_root)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help="Defaults to <project_root>/results1/manuscript_figure_package_20260729.",
    )
    return parser.parse_args()


def configure_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 600,
        }
    )


def save_figure(fig, out_dir: Path, stem: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / stem
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(
        base.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        facecolor="white",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def write_source(frame: pd.DataFrame, source_dir: Path, filename: str):
    source_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(source_dir / filename, index=False)


def panel_label(axis, label: str):
    axis.text(
        -0.14,
        1.08,
        label,
        transform=axis.transAxes,
        fontweight="bold",
        fontsize=8,
        va="top",
        ha="left",
    )


def metric_advantage(full: np.ndarray, comparator: np.ndarray, metric: str) -> np.ndarray:
    if metric == "IBS":
        return comparator - full
    return full - comparator


def paired_bootstrap(values: np.ndarray, n_boot: int = 10000, seed: int = 1):
    random_state = np.random.RandomState(seed)
    values = np.asarray(values, dtype=float)
    samples = values[random_state.randint(0, len(values), size=(n_boot, len(values)))]
    return float(values.mean()), *np.percentile(samples.mean(axis=1), [2.5, 97.5])


def read_core_results(project_root: Path) -> pd.DataFrame:
    path = project_root / "results1" / "summary_tables_and_docs" / "T3S_PUBLICATION_USEFUL_RESULTS_PERFOLD_20260714.csv"
    core = pd.read_csv(path)

    # B1 was archived as two complementary test-result chunks rather than one
    # run directory. The completed per-fold ledger retains all five folds and
    # their source files, so append it explicitly instead of silently omitting
    # this architecture ablation from the structural figure.
    archived_path = project_root / "results1" / "summary_tables_and_docs" / "T3S_NOGATE_ALL_COMPLETED_RESULTS_PERFOLD_20260707.csv"
    archived = pd.read_csv(archived_path)
    b1 = archived[archived["model_id"].eq("B1")].copy()
    expected = len(COHORTS) * 5
    if len(b1) != expected or b1.groupby("cancer")["fold"].nunique().to_dict() != {cancer: 5 for cancer in COHORTS}:
        raise ValueError("B1 archived ledger must contain exactly five folds for every cohort.")
    b1 = b1.rename(columns={"model_id": "experiment_id", "source_files": "source_file"})
    b1["source_scope"] = "archived_completed_flat_metrics_two_chunks"
    b1["table_use"] = "Structural ablation"
    return pd.concat([core, b1], ignore_index=True, sort=False)


def plot_fig3_main_comparison(project_root: Path, figure_dir: Path, source_dir: Path):
    path = project_root / "r23" / "MS" / "B0_E2_seed1_2_3_perfold.csv"
    frame = pd.read_csv(path)
    frame = frame[frame["experiment_id"].isin(["B0", "E2"])].copy()
    frame["method_label"] = frame["experiment_id"].map({"B0": "TRACS", "E2": "E2"})
    write_source(frame, source_dir, "Fig3_matched_baseline_seed_fold_source.csv")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55), constrained_layout=True)
    paired_summary = []
    for axis, metric, label in zip(axes, METRICS, ["a", "b", "c"]):
        all_values = frame[metric].to_numpy(dtype=float)
        span = all_values.max() - all_values.min()
        margin = max(0.015, span * 0.18)
        axis.set_ylim(all_values.min() - margin, all_values.max() + margin)
        for cohort_index, cancer in enumerate(COHORTS):
            subset = frame[frame["cancer"] == cancer]
            pivot = subset.pivot(index=["seed", "fold"], columns="experiment_id", values=metric).sort_index()
            left, right = cohort_index - 0.14, cohort_index + 0.14
            for _, pair in pivot.iterrows():
                axis.plot([left, right], [pair["E2"], pair["B0"]], color="#CFCECE", lw=0.55, zorder=1)
            axis.scatter(
                np.full(len(pivot), left), pivot["E2"], s=11, color=METHOD_COLORS["E2"], alpha=0.78, zorder=2
            )
            axis.scatter(
                np.full(len(pivot), right), pivot["B0"], s=11, color=METHOD_COLORS["TRACS"], alpha=0.78, zorder=2
            )
            for x, method, values in [(left, "E2", pivot["E2"]), (right, "TRACS", pivot["B0"])]:
                mean = values.mean()
                sd = values.std(ddof=1)
                axis.errorbar(x, mean, yerr=sd, fmt="D", ms=4.2, mfc="white", mec=METHOD_COLORS[method],
                              ecolor=METHOD_COLORS[method], elinewidth=1.05, capsize=2.2, zorder=4)
            paired_summary.append(
                {
                    "cancer": cancer,
                    "metric": metric,
                    "n_pairs": len(pivot),
                    "tracs_mean": pivot["B0"].mean(),
                    "e2_mean": pivot["E2"].mean(),
                    "tracs_minus_e2": (pivot["B0"] - pivot["E2"]).mean(),
                }
            )
        axis.set_title(METRIC_LABELS[metric], pad=5)
        axis.set_xticks(range(len(COHORTS)), COHORTS)
        axis.set_ylabel(METRIC_LABELS[metric])
        axis.tick_params(axis="x", length=0)
        panel_label(axis, label)
    handles = [
        mpl.lines.Line2D([], [], marker="o", linestyle="", color=METHOD_COLORS["TRACS"], label="TRACS"),
        mpl.lines.Line2D([], [], marker="o", linestyle="", color=METHOD_COLORS["E2"], label="E2"),
        mpl.lines.Line2D([], [], color="#CFCECE", lw=0.8, label="matched seed-fold pair"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.text(0.5, -0.03, "Points are seed x fold estimates; diamonds show mean +/- SD (n = 15 per method and cohort).",
             ha="center", va="top", fontsize=6.2, color="#4D4D4D")
    write_source(pd.DataFrame(paired_summary), source_dir, "Fig3_matched_baseline_summary.csv")
    save_figure(fig, figure_dir, "Fig3_matched_TRACS_vs_E2")


def heatmap(axis, matrix: pd.DataFrame, title: str, label: str, vlim: float):
    image = axis.imshow(matrix.to_numpy(dtype=float), cmap="RdBu_r", vmin=-vlim, vmax=vlim, aspect="auto")
    axis.set_title(title, pad=7)
    axis.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=32, ha="right")
    axis.set_yticks(range(len(matrix.index)), matrix.index)
    axis.tick_params(length=0)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix.iat[row, col]
            color = "white" if abs(value) > vlim * 0.43 else "#272727"
            axis.text(col, row, f"{value:+.3f}", ha="center", va="center", color=color, fontsize=6.1)
    axis.set_frame_on(False)
    panel_label(axis, label)
    return image


def build_advantage_matrix(frame: pd.DataFrame, variants: list[str], metric: str) -> pd.DataFrame:
    rows = []
    for cancer in COHORTS:
        full = frame[(frame["cancer"] == cancer) & (frame["experiment_id"] == "B0")].set_index("fold")[metric]
        values = {}
        for variant in variants:
            comparator = frame[(frame["cancer"] == cancer) & (frame["experiment_id"] == variant)].set_index("fold")[metric]
            common = full.index.intersection(comparator.index)
            values[variant] = metric_advantage(full.loc[common].to_numpy(), comparator.loc[common].to_numpy(), metric).mean()
        rows.append(pd.Series(values, name=cancer))
    return pd.DataFrame(rows)


def plot_fig4_structural_ablation(core: pd.DataFrame, figure_dir: Path, source_dir: Path):
    variants = ["B1", "B2", "B3", "B4", "B5"]
    labels = {
        "B1": "Global gene gate",
        "B2": "No residual",
        "B3": "No dual path",
        "B4": "No tri-aux",
        "B5": "Mean pooling",
    }
    frame = core[core["experiment_id"].isin(["B0"] + variants)].copy()
    write_source(frame, source_dir, "Fig4_structural_ablation_seed1_fold_source.csv")
    matrices = {metric: build_advantage_matrix(frame, variants, metric).rename(columns=labels) for metric in METRICS}
    long_rows = []
    for metric, matrix in matrices.items():
        melted = matrix.rename_axis("cancer").reset_index().melt(id_vars="cancer", var_name="variant", value_name="tracs_advantage")
        melted["metric"] = metric
        long_rows.append(melted)
    advantage = pd.concat(long_rows, ignore_index=True)
    write_source(advantage, source_dir, "Fig4_structural_ablation_tracs_advantage.csv")

    vlim = max(abs(matrix.to_numpy()).max() for matrix in matrices.values())
    vlim = max(0.03, np.ceil(vlim * 100) / 100)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.65), constrained_layout=True)
    images = []
    for axis, metric, label in zip(axes, METRICS, ["a", "b", "c"]):
        images.append(heatmap(axis, matrices[metric], METRIC_LABELS[metric], label, vlim))
    colorbar = fig.colorbar(images[-1], ax=axes, shrink=0.76, pad=0.02)
    colorbar.set_label("TRACS advantage", fontsize=6.5)
    colorbar.ax.tick_params(labelsize=6)
    fig.text(0.5, -0.035, "Positive values favor TRACS; for IBS, advantage = ablation IBS - TRACS IBS. B1 comprises five archived folds from two complementary result chunks.",
             ha="center", va="top", fontsize=6.0, color="#4D4D4D")
    save_figure(fig, figure_dir, "Fig4_structural_ablation")


def km_estimate(times: np.ndarray, events: np.ndarray):
    frame = pd.DataFrame({"time": times, "event": events.astype(int)}).sort_values("time")
    event_times = np.sort(frame.loc[frame["event"] == 1, "time"].unique())
    survival = 1.0
    greenwood_sum = 0.0
    out = [{"time": 0.0, "survival": 1.0, "lower": 1.0, "upper": 1.0}]
    for time in event_times:
        n_risk = int((frame["time"] >= time).sum())
        deaths = int(((frame["time"] == time) & (frame["event"] == 1)).sum())
        if n_risk == 0 or deaths == 0:
            continue
        survival *= 1.0 - deaths / n_risk
        if n_risk > deaths:
            greenwood_sum += deaths / (n_risk * (n_risk - deaths))
        # The log-log interval is evaluated only for strictly positive survival below one.
        if 0 < survival < 1 and greenwood_sum > 0:
            se_loglog = np.sqrt(greenwood_sum) / abs(np.log(survival))
            lower = np.exp(-np.exp(np.log(-np.log(survival)) + 1.96 * se_loglog))
            upper = np.exp(-np.exp(np.log(-np.log(survival)) - 1.96 * se_loglog))
        else:
            lower, upper = survival, survival
        out.append({"time": float(time), "survival": survival, "lower": lower, "upper": upper})
    return pd.DataFrame(out)


def survival_at(curve: pd.DataFrame, time: float) -> float:
    eligible = curve[curve["time"] <= time]
    return float(eligible.iloc[-1]["survival"]) if not eligible.empty else 1.0


def logrank_pvalue(times: np.ndarray, events: np.ndarray, high_group: np.ndarray) -> float:
    all_frame = pd.DataFrame({"time": times, "event": events.astype(int), "high": high_group.astype(bool)})
    observed_minus_expected = 0.0
    variance = 0.0
    for time in np.sort(all_frame.loc[all_frame["event"] == 1, "time"].unique()):
        n_all = int((all_frame["time"] >= time).sum())
        n_high = int(((all_frame["time"] >= time) & all_frame["high"]).sum())
        d_all = int(((all_frame["time"] == time) & (all_frame["event"] == 1)).sum())
        d_high = int(((all_frame["time"] == time) & (all_frame["event"] == 1) & all_frame["high"]).sum())
        if n_all <= 1:
            continue
        expected_high = d_all * n_high / n_all
        var_high = n_high * (n_all - n_high) * d_all * (n_all - d_all) / (n_all**2 * (n_all - 1))
        observed_minus_expected += d_high - expected_high
        variance += var_high
    if variance <= 0:
        return float("nan")
    return float(chi2.sf(observed_minus_expected**2 / variance, 1))


def nice_horizon(max_time: float) -> float:
    candidates = np.asarray([60, 84, 108, 120, 144, 180, 240, 300], dtype=float)
    return float(candidates[np.argmin(np.abs(candidates - max_time))])


def plot_km_panel(axis, risk_axis, frame: pd.DataFrame, cancer: str):
    threshold = frame["risk"].median()
    frame = frame.copy()
    frame["risk_group"] = np.where(frame["risk"] >= threshold, "High risk", "Low risk")
    events = frame["event"].to_numpy(dtype=int)
    times = frame["event_time"].to_numpy(dtype=float)
    high = frame["risk_group"].eq("High risk").to_numpy()
    pvalue = logrank_pvalue(times, events, high)
    xmax = nice_horizon(np.percentile(times, 95))
    summaries = []
    for group in ["High risk", "Low risk"]:
        subset = frame[frame["risk_group"] == group]
        curve = km_estimate(subset["event_time"].to_numpy(dtype=float), subset["event"].to_numpy(dtype=int))
        curve = curve[curve["time"] <= xmax].copy()
        if curve.iloc[-1]["time"] < xmax:
            tail = curve.iloc[-1].copy()
            tail["time"] = xmax
            curve = pd.concat([curve, tail.to_frame().T], ignore_index=True)
        axis.step(curve["time"], curve["survival"], where="post", color=RISK_COLORS[group], lw=1.5, label=group)
        axis.fill_between(curve["time"], curve["lower"], curve["upper"], step="post", color=RISK_COLORS[group], alpha=0.13)
        censored = subset.loc[subset["event"] == 0, "event_time"].to_numpy(dtype=float)
        censored = censored[censored <= xmax]
        if len(censored):
            axis.scatter(censored, [survival_at(curve, value) for value in censored], marker="|", s=17,
                         linewidths=0.7, color=RISK_COLORS[group], zorder=4)
        summaries.append(
            {
                "cancer": cancer,
                "risk_group": group,
                "n": len(subset),
                "events": int(subset["event"].sum()),
                "censored": int((subset["event"] == 0).sum()),
                "median_risk_threshold": threshold,
                "logrank_p": pvalue,
            }
        )
    axis.set_xlim(0, xmax)
    axis.set_ylim(0, 1.03)
    axis.set_xlabel("Overall survival (months)")
    axis.set_ylabel("Survival probability")
    axis.set_title(f"{cancer} (n = {len(frame)}, events = {int(frame['event'].sum())})", pad=5)
    axis.text(0.03, 0.09, f"median risk threshold\nlog-rank p = {pvalue:.3g}", transform=axis.transAxes,
              fontsize=5.6, color="#4D4D4D", va="bottom")
    ticks = np.linspace(0, xmax, 4)
    risk_axis.set_xlim(0, xmax)
    risk_axis.set_ylim(0, 1)
    risk_axis.axis("off")
    risk_axis.text(-0.04, 0.86, "At risk", transform=risk_axis.transAxes, ha="right", va="center", fontsize=5.5)
    for row_index, group in enumerate(["High risk", "Low risk"]):
        y = 0.62 - row_index * 0.38
        subset = frame[frame["risk_group"] == group]
        risk_axis.text(-0.04, y, group.replace(" risk", ""), transform=risk_axis.transAxes, ha="right", va="center",
                       fontsize=5.5, color=RISK_COLORS[group])
        for tick in ticks:
            count = int((subset["event_time"] >= tick).sum())
            risk_axis.text(tick, y, str(count), ha="center", va="center", fontsize=5.5, color="#272727")
    return frame, pd.DataFrame(summaries)


def load_seed1_oof_predictions(project_root: Path, model: str, cancer: str) -> pd.DataFrame:
    """Load the archived, held-out patient predictions used for one model/cohort KM panel."""
    if model == "TRACS":
        run_root = project_root / "results1" / "completed_flat_metric_files" / f"A1_NOGATE_{cancer}"
        result_paths = sorted(run_root.glob("split_*_results.pkl"))
    elif model == "E2":
        cohort_name = {"BRCA": "brca", "LIHC": "lihc", "COADREAD": "coad"}[cancer]
        run_root = project_root / "results1" / f"BASE_E2_survpgc_f_{cohort_name}_full5fold"
        result_paths = sorted(run_root.glob("**/split_*_results.pkl"))
    else:
        raise ValueError(f"Unsupported KM model: {model}")
    if len(result_paths) != 5:
        raise ValueError(f"Expected five held-out result files for {model}/{cancer}, found {len(result_paths)}")

    rows = []
    seen_cases = set()
    for fold, result_path in enumerate(result_paths):
        with result_path.open("rb") as handle:
            records = pickle.load(handle)
        for case_id, record in records.items():
            if case_id in seen_cases:
                raise ValueError(f"Duplicate held-out case {case_id} in {model}/{cancer}")
            seen_cases.add(case_id)
            rows.append(
                {
                    "case_id": case_id,
                    "fold": fold,
                    "event_time": float(record["time"]),
                    "censorship": float(record["censorship"]),
                    "risk": float(record["risk"]),
                    "event": int(round(1.0 - float(record["censorship"]))),
                    "model": model,
                    "cancer": cancer,
                }
            )
    return pd.DataFrame(rows)


def format_logrank_pvalue(pvalue: float) -> str:
    if not np.isfinite(pvalue):
        return "p-value = NA"
    if pvalue < 0.001:
        return "p-value < 0.001"
    return f"p-value = {pvalue:.4f}"


def plot_reference_style_km_panel(axis, frame: pd.DataFrame, cancer: str, model: str):
    """A compact blue/orange KM panel modeled on the supplied reference Figure 3."""
    threshold = frame["risk"].median()
    assigned = frame.copy()
    assigned["risk_group"] = np.where(assigned["risk"] >= threshold, "High risk", "Low risk")
    events = assigned["event"].to_numpy(dtype=int)
    times = assigned["event_time"].to_numpy(dtype=float)
    high = assigned["risk_group"].eq("High risk").to_numpy()
    pvalue = logrank_pvalue(times, events, high)
    horizon = 120.0
    summaries = []
    for group in ["High risk", "Low risk"]:
        subset = assigned[assigned["risk_group"] == group]
        curve = km_estimate(subset["event_time"].to_numpy(dtype=float), subset["event"].to_numpy(dtype=int))
        curve = curve[curve["time"] <= horizon].copy()
        if curve.iloc[-1]["time"] < horizon:
            tail = curve.iloc[-1].copy()
            tail["time"] = horizon
            curve = pd.concat([curve, tail.to_frame().T], ignore_index=True)
        axis.step(
            curve["time"],
            curve["survival"],
            where="post",
            color=RISK_COLORS[group],
            lw=1.0,
            label=group.replace(" risk", "").lower(),
        )
        axis.fill_between(
            curve["time"], curve["lower"], curve["upper"], step="post", color=RISK_COLORS[group], alpha=0.26
        )
        summaries.append(
            {
                "model": model,
                "cancer": cancer,
                "risk_group": group,
                "n": len(subset),
                "events": int(subset["event"].sum()),
                "censored": int((subset["event"] == 0).sum()),
                "median_risk_threshold": threshold,
                "logrank_p": pvalue,
            }
        )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("#8A8A8A")
        spine.set_linewidth(0.65)
    axis.set_xlim(0, horizon)
    axis.set_ylim(-0.03, 1.03)
    axis.set_xticks(np.arange(0, 121, 20))
    axis.set_yticks(np.arange(0, 1.01, 0.2))
    axis.set_xlabel("timeline", fontsize=5.2, labelpad=1.2)
    axis.set_ylabel("")
    axis.tick_params(axis="both", labelsize=5.2, width=0.55, length=2.2, color="#707070", pad=1)
    axis.set_title(f"TCGA-{cancer}-{model}\n{format_logrank_pvalue(pvalue)}", fontsize=5.2, pad=2.4)
    axis.legend(loc="upper right", fontsize=5.2, handlelength=1.5, borderpad=0.25, labelspacing=0.18)
    return assigned, pd.DataFrame(summaries)


def plot_fig5_oof_risk(project_root: Path, figure_dir: Path, source_dir: Path):
    """Render the matched B0/E2 OOF KM grid in the supplied paper's visual idiom."""
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.15), constrained_layout=True)
    source_frames = []
    summary_frames = []
    for row_index, model in enumerate(["TRACS", "E2"]):
        for col_index, cancer in enumerate(COHORTS):
            axis = axes[row_index, col_index]
            prediction = load_seed1_oof_predictions(project_root, model, cancer)
            assigned, summary = plot_reference_style_km_panel(axis, prediction, cancer, model)
            source_frames.append(assigned)
            summary_frames.append(summary)
    write_source(pd.concat(source_frames, ignore_index=True), source_dir, "Fig5_oof_risk_stratification_source.csv")
    write_source(pd.concat(summary_frames, ignore_index=True), source_dir, "Fig5_oof_risk_stratification_summary.csv")
    save_figure(fig, figure_dir, "Fig5_oof_risk_stratification")


def plot_fig6_modality_zeroing(core: pd.DataFrame, figure_dir: Path, source_dir: Path):
    variants = ["D1", "D2", "D3"]
    labels = {"D1": "Zero gene", "D2": "Zero clinic", "D3": "Zero WSI"}
    frame = core[core["experiment_id"].isin(["B0"] + variants)].copy()
    write_source(frame, source_dir, "Fig6_modality_zeroing_seed1_fold_source.csv")
    matrices = {metric: build_advantage_matrix(frame, variants, metric).rename(columns=labels) for metric in METRICS}
    long_rows = []
    for metric, matrix in matrices.items():
        melted = matrix.rename_axis("cancer").reset_index().melt(id_vars="cancer", var_name="zeroed_branch", value_name="tracs_advantage")
        melted["metric"] = metric
        long_rows.append(melted)
    advantage = pd.concat(long_rows, ignore_index=True)
    write_source(advantage, source_dir, "Fig6_modality_zeroing_tracs_advantage.csv")

    vlim = max(abs(matrix.to_numpy()).max() for matrix in matrices.values())
    vlim = max(0.03, np.ceil(vlim * 100) / 100)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.52), constrained_layout=True)
    images = []
    for axis, metric, label in zip(axes, METRICS, ["a", "b", "c"]):
        images.append(heatmap(axis, matrices[metric], METRIC_LABELS[metric], label, vlim))
    colorbar = fig.colorbar(images[-1], ax=axes, shrink=0.78, pad=0.02)
    colorbar.set_label("TRACS advantage", fontsize=6.5)
    colorbar.ax.tick_params(labelsize=6)
    fig.text(0.5, -0.04, "Positive values favor TRACS; for IBS, advantage = zeroed IBS - TRACS IBS. Model-internal zeroing is not causal attribution.",
             ha="center", va="top", fontsize=6.0, color="#4D4D4D")
    save_figure(fig, figure_dir, "Fig6_modality_zeroing")


def plot_figs1_audit(project_root: Path, figure_dir: Path, source_dir: Path):
    audit_root = project_root / "results1" / "reviewer_audit_20260721"
    rows = []
    for cancer in COHORTS:
        with (audit_root / cancer.lower() / "audit_summary.json").open(encoding="utf-8") as handle:
            data = json.load(handle)
        rows.append(
            {
                "cancer": cancer,
                "cohort_cases": data["n_unique_cases"],
                "oof_cases": data["n_unique_cases"] - data["n_cases_never_heldout"],
                "patient_overlap": int(not data["train_heldout_patient_nonoverlap_pass"]),
                "slide_overlap": int(not data["train_heldout_slide_nonoverlap_pass"]),
                "patch_nonoverlap_status": data["patch_nonoverlap_status"],
            }
        )
    frame = pd.DataFrame(rows)
    write_source(frame, source_dir, "FigS1_patient_slide_oof_audit_source.csv")
    fig, axis = plt.subplots(figsize=(4.15, 2.75), constrained_layout=True)
    x = np.arange(len(COHORTS))
    width = 0.34
    axis.bar(x - width / 2, frame["cohort_cases"], width, color="#CFCECE", label="Tri-modal cohort")
    axis.bar(x + width / 2, frame["oof_cases"], width, color="#0F4D92", label="OOF records")
    for idx, row in frame.iterrows():
        axis.text(idx - width / 2, row["cohort_cases"] + max(frame["cohort_cases"]) * 0.025, str(int(row["cohort_cases"])),
                  ha="center", va="bottom", fontsize=6)
        axis.text(idx + width / 2, row["oof_cases"] + max(frame["cohort_cases"]) * 0.025, str(int(row["oof_cases"])),
                  ha="center", va="bottom", fontsize=6, color="#0F4D92")
    axis.set_xticks(x, COHORTS)
    axis.set_ylabel("Patients")
    axis.set_ylim(0, frame["cohort_cases"].max() * 1.13)
    axis.legend(loc="upper right")
    panel_label(axis, "a")
    fig.text(0.5, -0.02, "Patient and slide train-held-out overlap = 0 in all audited cohorts; patch spatial non-overlap was not proven.",
             ha="center", va="top", fontsize=5.7, color="#4D4D4D")
    save_figure(fig, figure_dir, "FigS1_patient_slide_oof_audit")


def plot_figs2_calibration(project_root: Path, figure_dir: Path, source_dir: Path):
    root = project_root / "results1" / "no_retrain_supplement_20260723" / "calibration"
    frame = pd.concat([pd.read_csv(root / f"{cancer.lower()}_oof_calibration_by_risk_group.csv") for cancer in COHORTS], ignore_index=True)
    write_source(frame, source_dir, "FigS2_oof_calibration_source.csv")
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.15), constrained_layout=True)
    for row_index, cancer in enumerate(COHORTS):
        cohort = frame[frame["cancer"] == cancer]
        limit = max(0.2, cohort[["mean_predicted_event_probability", "observed_km_event_probability"]].to_numpy().max() * 1.15)
        for col_index, bin_idx in enumerate(sorted(cohort["time_bin"].unique())):
            axis = axes[row_index, col_index]
            subset = cohort[cohort["time_bin"] == bin_idx]
            axis.plot([0, limit], [0, limit], color="#767676", ls="--", lw=0.8, zorder=1)
            axis.plot(subset["mean_predicted_event_probability"], subset["observed_km_event_probability"],
                      color=COHORT_COLORS[cancer], lw=0.85, alpha=0.75, zorder=2)
            sizes = 10 + 0.45 * subset["n"].to_numpy()
            axis.scatter(subset["mean_predicted_event_probability"], subset["observed_km_event_probability"],
                         s=sizes, color=COHORT_COLORS[cancer], edgecolor="white", linewidth=0.55, zorder=3)
            for _, item in subset.iterrows():
                axis.annotate(f"Q{int(item['risk_quantile_group'])}", (item["mean_predicted_event_probability"], item["observed_km_event_probability"]),
                              xytext=(2, 2), textcoords="offset points", fontsize=5.2, color="#4D4D4D")
            axis.set_xlim(0, limit)
            axis.set_ylim(0, limit)
            axis.set_aspect("equal", adjustable="box")
            axis.tick_params(labelsize=5.4)
            if row_index == 0:
                axis.set_title(f"{subset['horizon_months'].iloc[0]:.1f} mo", fontsize=6.2, pad=4)
            if col_index == 0:
                axis.set_ylabel(f"{cancer}\nObserved KM event probability", fontsize=5.7)
            if row_index == len(COHORTS) - 1:
                axis.set_xlabel("Mean predicted event probability", fontsize=5.7)
            if row_index == 0 and col_index == 0:
                panel_label(axis, "a")
    fig.text(0.5, -0.02, "Exploratory OOF internal calibration under the legacy protocol. Points are prediction-quantile groups; point area is proportional to group size.",
             ha="center", va="top", fontsize=6.0, color="#4D4D4D")
    save_figure(fig, figure_dir, "FigS2_oof_calibration")


def forest_panel(axis, effects: pd.DataFrame, title: str, label: str):
    y = np.arange(len(effects))[::-1]
    for position, (_, row) in zip(y, effects.iterrows()):
        axis.plot([row["ci_low"], row["ci_high"]], [position, position], color=COHORT_COLORS[row["cancer"]], lw=1.3)
        axis.scatter(row["effect"], position, s=22, color=COHORT_COLORS[row["cancer"]], edgecolor="white", linewidth=0.5, zorder=3)
    axis.axvline(0, color="#767676", lw=0.8, ls="--")
    axis.set_yticks(y, effects["label"])
    axis.set_title(title, pad=5)
    axis.set_xlabel("Performance advantage")
    axis.tick_params(axis="y", length=0, labelsize=5.8)
    panel_label(axis, label)


def effect_records(frame: pd.DataFrame, left: str, right: str, metrics: list[str], label_prefix: str):
    rows = []
    for cancer in COHORTS:
        cancer_frame = frame[frame["cancer"] == cancer]
        left_df = cancer_frame[cancer_frame["experiment_id"] == left].set_index([column for column in ["seed", "fold"] if column in cancer_frame.columns])
        right_df = cancer_frame[cancer_frame["experiment_id"] == right].set_index([column for column in ["seed", "fold"] if column in cancer_frame.columns])
        common = left_df.index.intersection(right_df.index)
        for metric in metrics:
            values = metric_advantage(left_df.loc[common, metric].to_numpy(), right_df.loc[common, metric].to_numpy(), metric)
            effect, ci_low, ci_high = paired_bootstrap(values)
            rows.append(
                {
                    "cancer": cancer,
                    "metric": metric,
                    "n_pairs": len(values),
                    "effect": effect,
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "label": f"{cancer}  {metric}",
                    "comparison": label_prefix,
                }
            )
    return pd.DataFrame(rows)


def plot_figs3_clinical_sensitivity(project_root: Path, figure_dir: Path, source_dir: Path):
    core = read_core_results(project_root)
    f1_frame = core[core["experiment_id"].isin(["B0", "F1"])].copy()
    f1_frame["seed"] = 1
    f1_effects = effect_records(f1_frame, "B0", "F1", METRICS, "TRACS minus one-hot clinic")

    no_race = pd.read_csv(project_root / "r23" / "NR" / "REF_NORACE_seed1_perfold.csv")
    no_race_effects = effect_records(no_race, "REF", "NORACE", METRICS, "REF minus no-race")
    write_source(f1_frame, source_dir, "FigS3_prompt_vs_onehot_seed1_fold_source.csv")
    write_source(no_race, source_dir, "FigS3_ref_vs_norace_seed1_fold_source.csv")
    effects = pd.concat([f1_effects, no_race_effects], ignore_index=True)
    write_source(effects, source_dir, "FigS3_clinical_sensitivity_effects.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.15), constrained_layout=True)
    forest_panel(axes[0], f1_effects, "Prompt clinic vs one-hot clinic", "a")
    forest_panel(axes[1], no_race_effects, "Reference prompt vs no-race prompt", "b")
    for axis in axes:
        axis.set_xlim(-0.12, 0.15)
    handles = [mpl.lines.Line2D([], [], marker="o", linestyle="", color=COHORT_COLORS[cancer], label=cancer) for cancer in COHORTS]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.text(0.5, -0.035, "Positive values favor the left condition; IBS is sign-reversed so positive also favors the left condition. Bars are paired bootstrap 95% CIs.",
             ha="center", va="top", fontsize=6.0, color="#4D4D4D")
    save_figure(fig, figure_dir, "FigS3_clinical_representation_and_norace")


def plot_figs4_template_sensitivity(core: pd.DataFrame, figure_dir: Path, source_dir: Path):
    variants = ["T1", "T5", "T20"]
    frame = core[core["experiment_id"].isin(variants)].copy()
    summary = (
        frame.groupby(["cancer", "experiment_id"], as_index=False)[METRICS]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["cancer", "experiment_id"] + [f"{metric}_{stat}" for metric in METRICS for stat in ["mean", "std"]]
    write_source(frame, source_dir, "FigS4_clinical_template_seed1_fold_source.csv")
    write_source(summary, source_dir, "FigS4_clinical_template_summary.csv")

    fig, axes = plt.subplots(1, 2, figsize=(6.1, 2.55), constrained_layout=True)
    x = np.arange(len(variants))
    for axis, metric, label in zip(axes, ["C-index", "iAUC"], ["a", "b"]):
        for cancer in COHORTS:
            subset = summary[summary["cancer"] == cancer].set_index("experiment_id").loc[variants]
            axis.errorbar(x, subset[f"{metric}_mean"], yerr=subset[f"{metric}_std"], color=COHORT_COLORS[cancer],
                          marker="o", markersize=4.2, lw=1.25, capsize=2, label=cancer)
        all_values = summary[f"{metric}_mean"].to_numpy()
        spread = max(0.03, all_values.max() - all_values.min())
        axis.set_ylim(all_values.min() - 0.25 * spread, all_values.max() + 0.28 * spread)
        axis.set_xticks(x, ["1", "5", "20"])
        axis.set_xlabel("Prompt templates per field")
        axis.set_ylabel(METRIC_LABELS[metric])
        axis.set_title(METRIC_LABELS[metric], pad=5)
        panel_label(axis, label)
    axes[0].legend(loc="lower left")
    fig.text(0.5, -0.035, "Clinical-only MLP sensitivity analysis. Points are five-fold means; error bars show SD.",
             ha="center", va="top", fontsize=6.0, color="#4D4D4D")
    save_figure(fig, figure_dir, "FigS4_clinical_template_sensitivity")


def load_topk_attention(project_root: Path) -> pd.DataFrame:
    root = project_root / "results1" / "plotting_bundle_20260714" / "b0_mechanism_pkl"
    rows = []
    for cancer in COHORTS:
        for path in sorted((root / cancer).glob("split_*_results.pkl")):
            with path.open("rb") as handle:
                records = pickle.load(handle)
            for case_id, record in records.items():
                attention = record["fusionlite_attention"]
                for branch, key in [("Gene-conditioned WSI", "attn_wsi_gene_pool_topk_val"), ("Clinic-conditioned WSI", "attn_wsi_clinic_pool_topk_val")]:
                    values = np.asarray(attention[key], dtype=float).reshape(-1)
                    for rank, value in enumerate(values, start=1):
                        rows.append({"cancer": cancer, "case_id": case_id, "branch": branch, "rank": rank, "pooling_weight": value})
    return pd.DataFrame(rows)


def plot_figs5_mechanism(project_root: Path, figure_dir: Path, source_dir: Path):
    root = project_root / "results1" / "no_retrain_supplement_20260723" / "mechanism"
    frames = []
    for cancer in COHORTS:
        frame = pd.read_csv(root / f"{cancer.lower()}_mechanism_patient_level.csv")
        frame["cancer"] = cancer
        frames.append(frame)
    mechanism = pd.concat(frames, ignore_index=True)
    topk = load_topk_attention(project_root)
    write_source(mechanism, source_dir, "FigS5_mechanism_patient_level_source.csv")
    write_source(topk, source_dir, "FigS5_wsi_pooling_topk_source.csv")

    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.55), constrained_layout=True)
    clinic_columns = [f"clinic_token_{index}_attention" for index in range(1, 7)]
    gene_columns = [f"gene_token_{index}_attention" for index in range(1, 5)]
    width = 0.23
    for cohort_index, cancer in enumerate(COHORTS):
        subset = mechanism[mechanism["cancer"] == cancer]
        positions = np.arange(6) + (cohort_index - 1) * width
        means = subset[clinic_columns].mean().to_numpy()
        sem = subset[clinic_columns].sem().to_numpy()
        axes[0].bar(positions, means, width, yerr=sem, color=COHORT_COLORS[cancer], capsize=1.5, label=cancer)
    axes[0].set_xticks(range(6), ["Subtype", "Age", "Sex", "Stage", "Edition", "Race"], rotation=35, ha="right")
    axes[0].set_ylabel("Pooling weight")
    axes[0].set_title("Clinical tokens", pad=5)
    panel_label(axes[0], "a")

    for cohort_index, cancer in enumerate(COHORTS):
        subset = mechanism[mechanism["cancer"] == cancer]
        positions = np.arange(4) + (cohort_index - 1) * width
        means = subset[gene_columns].mean().to_numpy()
        sem = subset[gene_columns].sem().to_numpy()
        axes[1].bar(positions, means, width, yerr=sem, color=COHORT_COLORS[cancer], capsize=1.5)
    axes[1].set_xticks(range(4), ["G1", "G2", "G3", "G4"])
    axes[1].set_ylabel("Pooling weight")
    axes[1].set_title("Gene tokens", pad=5)
    panel_label(axes[1], "b")

    data = []
    for cancer in COHORTS:
        values = mechanism.loc[mechanism["cancer"] == cancer, "gene_residual_weight"].to_numpy(dtype=float)
        n_before = len(values)
        values = values[np.isfinite(values)]
        n_after = len(values)
        if n_before != n_after:
            raise ValueError(f"Missing gene residual weights for {cancer}: {n_before - n_after}")
        data.append(values)
    violin = axes[2].violinplot(data, showmeans=False, showmedians=True, showextrema=False)
    for body, cancer in zip(violin["bodies"], COHORTS):
        body.set_facecolor(COHORT_COLORS[cancer])
        body.set_edgecolor("white")
        body.set_alpha(0.75)
    violin["cmedians"].set_color("#272727")
    axes[2].axhline(0.30, color="#767676", ls="--", lw=0.8, label="configured upper bound")
    axes[2].set_xticks([1, 2, 3], COHORTS)
    axes[2].set_ylabel("Gene residual weight")
    axes[2].set_title("Patient-specific residual", pad=5)
    axes[2].legend(loc="upper right", fontsize=5.3)
    panel_label(axes[2], "c")

    summary = topk.groupby(["cancer", "branch", "rank"], as_index=False)["pooling_weight"].mean()
    for cancer in COHORTS:
        for branch, linestyle in [("Gene-conditioned WSI", "-"), ("Clinic-conditioned WSI", "--")]:
            subset = summary[(summary["cancer"] == cancer) & (summary["branch"] == branch)]
            axes[3].plot(subset["rank"], subset["pooling_weight"], color=COHORT_COLORS[cancer], ls=linestyle, lw=1.1)
    axes[3].set_xlabel("Top-k pooling rank")
    axes[3].set_ylabel("Mean pooling weight")
    axes[3].set_title("WSI pooling by rank", pad=5)
    panel_label(axes[3], "d")
    handles = [
        mpl.lines.Line2D([], [], color=COHORT_COLORS[cancer], lw=1.5, label=cancer) for cancer in COHORTS
    ] + [
        mpl.lines.Line2D([], [], color="#4D4D4D", lw=1.2, ls="-", label="Gene-conditioned WSI"),
        mpl.lines.Line2D([], [], color="#4D4D4D", lw=1.2, ls="--", label="Clinic-conditioned WSI"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.12), fontsize=5.5)
    fig.text(0.5, -0.045, "Model-internal diagnostics only. Global gene-conditioned modality gates are disabled in B0 and are therefore not plotted.",
             ha="center", va="top", fontsize=6.0, color="#4D4D4D")
    save_figure(fig, figure_dir, "FigS5_model_internal_diagnostics")


def main():
    args = parse_args()
    project_root = args.project_root.resolve()
    out_dir = args.out_dir or project_root / "results1" / "manuscript_figure_package_20260729"
    figure_dir = out_dir / "figures"
    source_dir = out_dir / "source_data"
    configure_style()
    core = read_core_results(project_root)

    plot_fig3_main_comparison(project_root, figure_dir, source_dir)
    plot_fig4_structural_ablation(core, figure_dir, source_dir)
    plot_fig5_oof_risk(project_root, figure_dir, source_dir)
    plot_fig6_modality_zeroing(core, figure_dir, source_dir)
    plot_figs1_audit(project_root, figure_dir, source_dir)
    plot_figs2_calibration(project_root, figure_dir, source_dir)
    plot_figs3_clinical_sensitivity(project_root, figure_dir, source_dir)
    plot_figs4_template_sensitivity(core, figure_dir, source_dir)
    plot_figs5_mechanism(project_root, figure_dir, source_dir)

    manifest = {
        "status": "complete",
        "scope": "No-training manuscript figure regeneration from completed TRACS result files.",
        "main_figures": ["Fig3", "Fig4", "Fig5", "Fig6"],
        "supplementary_figures": ["FigS1", "FigS2", "FigS3", "FigS4", "FigS5"],
        "interpretation": "All analyses use the legacy protocol; OOF plots are exploratory internal analyses and not external validation.",
    }
    (out_dir / "README.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Saved figures to {figure_dir}")
    print(f"Saved source data to {source_dir}")


if __name__ == "__main__":
    main()
