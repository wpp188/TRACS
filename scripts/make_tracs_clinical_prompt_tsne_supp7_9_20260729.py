"""Create the three cohort-specific clinical-prompt t-SNE supplementary figures.

This is a descriptive embedding visualization. Each point is one patient, made
by mean-pooling the six real CONCH clinical-field tokens. The script uses only
the available prompt-template settings (Nt=1, 5, and 20); it does not invent
the Nt=3 or Nt=10 settings shown in the reference paper.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


COHORTS = [
    ("LIHC", "tcga_lihc", "tcga_lihc_virchow2_available.csv", "FigS7_clinical_prompt_tsne_LIHC"),
    ("BRCA", "tcga_brca", "tcga_brca_virchow2_available.csv", "FigS8_clinical_prompt_tsne_BRCA"),
    ("COADREAD", "tcga_coadread", "tcga_coadread_virchow2_available.csv", "FigS9_clinical_prompt_tsne_COADREAD"),
]
TEMPLATE_COUNTS = [1, 5, 20]
PERPLEXITIES = [10, 20, 30]
GROUPS = ["< 1 year", "1-5 years", "> 5 years"]
GROUP_COLORS = {"< 1 year": "#5B9BD5", "1-5 years": "#FF9E4A", "> 5 years": "#59A14F"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--data_root", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--out_dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=1)
    return parser.parse_args()


def configure_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.0,
            "axes.labelsize": 5.8,
            "axes.titlesize": 6.4,
            "xtick.labelsize": 5.0,
            "ytick.labelsize": 5.0,
            "legend.fontsize": 5.0,
            "axes.linewidth": 0.55,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 600,
        }
    )


def survival_group(months: float) -> str:
    if months < 12.0:
        return "< 1 year"
    if months <= 60.0:
        return "1-5 years"
    return "> 5 years"


def load_patient_embeddings(metadata: pd.DataFrame, embedding_dir: Path) -> tuple[np.ndarray, pd.DataFrame]:
    embeddings = []
    rows = []
    for row in metadata.itertuples(index=False):
        path = embedding_dir / f"{row.case_id}.pt"
        if not path.exists():
            raise FileNotFoundError(path)
        tokens = torch.load(path, map_location="cpu")
        if tuple(tokens.shape) != (6, 512):
            raise ValueError(f"Expected [6, 512] clinical token tensor, found {tuple(tokens.shape)}: {path}")
        embeddings.append(tokens.float().mean(dim=0).numpy())
        rows.append(
            {
                "case_id": row.case_id,
                "survival_months": float(row.survival_months),
                "censorship": float(row.censorship),
                "survival_group": survival_group(float(row.survival_months)),
            }
        )
    return np.vstack(embeddings), pd.DataFrame(rows)


def compute_tsne(embeddings: np.ndarray, perplexity: int, seed: int) -> np.ndarray:
    pca_components = min(50, embeddings.shape[0] - 1, embeddings.shape[1])
    reduced = PCA(n_components=pca_components, svd_solver="randomized", random_state=seed).fit_transform(embeddings)
    return TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        n_iter=1000,
        init="pca",
        random_state=seed,
        method="barnes_hut",
    ).fit_transform(reduced)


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


def make_cohort_figure(
    cohort: str,
    data_prefix: str,
    metadata_name: str,
    stem: str,
    metadata_dir: Path,
    data_root: Path,
    figure_dir: Path,
    source_dir: Path,
    seed: int,
):
    metadata = pd.read_csv(metadata_dir / metadata_name).sort_values("case_id").reset_index(drop=True)
    if metadata["case_id"].duplicated().any():
        raise ValueError(f"Expected one row per patient: {metadata_name}")

    figure, axes = plt.subplots(3, 3, figsize=(7.15, 6.9))
    figure.subplots_adjust(left=0.17, right=0.99, top=0.91, bottom=0.075, wspace=0.24, hspace=0.30)
    figure.text(0.02, 0.982, f"TCGA-{cohort} ($N$ = {len(metadata)})", ha="left", va="top", fontsize=10.0, fontweight="bold")
    source_frames = []

    for row_index, template_count in enumerate(TEMPLATE_COUNTS):
        embedding_dir = data_root / f"{data_prefix}_conch_prompt_{template_count}template_pt"
        embeddings, patient_source = load_patient_embeddings(metadata, embedding_dir)
        for col_index, perplexity in enumerate(PERPLEXITIES):
            source = patient_source.copy()
            coordinates = compute_tsne(
                embeddings,
                perplexity=perplexity,
                seed=seed + row_index * 101 + col_index * 17,
            )
            source["cohort"] = cohort
            source["n_templates"] = template_count
            source["perplexity"] = perplexity
            source["tsne_dimension_1"] = coordinates[:, 0]
            source["tsne_dimension_2"] = coordinates[:, 1]
            source_frames.append(source)

            axis = axes[row_index, col_index]
            for group in GROUPS:
                subset = source.loc[source["survival_group"].eq(group)]
                axis.scatter(
                    subset["tsne_dimension_1"],
                    subset["tsne_dimension_2"],
                    s=5.0,
                    color=GROUP_COLORS[group],
                    label=group,
                    alpha=0.86,
                    linewidths=0,
                    rasterized=True,
                )
            for spine in axis.spines.values():
                spine.set_color("#A0A0A0")
                spine.set_linewidth(0.5)
            axis.tick_params(axis="both", width=0.45, length=2.0, color="#707070", pad=0.8)
            axis.set_xlabel("t-SNE dimension 1", labelpad=0.8)
            axis.set_ylabel("t-SNE dimension 2", labelpad=0.8)
            if row_index == 0:
                axis.set_title(f"Perplexity = {perplexity}", pad=4.0, fontsize=7.3)
            if col_index == 0:
                axis.text(
                    -0.54,
                    0.5,
                    f"Prompt templates\n$N_t$ = {template_count}",
                    transform=axis.transAxes,
                    ha="right",
                    va="center",
                    fontsize=7.0,
                )
            if row_index == 0 and col_index == 2:
                axis.legend(
                    loc="upper right",
                    frameon=False,
                    markerscale=1.2,
                    handletextpad=0.25,
                    borderpad=0.1,
                    labelspacing=0.14,
                )

    source_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(source_frames, ignore_index=True).to_csv(source_dir / f"{stem}_source.csv", index=False)
    save_figure(figure, figure_dir, stem)


def main():
    args = parse_args()
    configure_style()
    project_root = args.project_root.resolve()
    out_dir = args.out_dir or project_root / "results1" / "manuscript_reference_matched_figures_20260729"
    metadata_dir = project_root / "code" / "datasets_csv" / "metadata"
    figure_dir = out_dir / "figures"
    source_dir = out_dir / "source_data"
    for cohort, data_prefix, metadata_name, stem in COHORTS:
        make_cohort_figure(
            cohort,
            data_prefix,
            metadata_name,
            stem,
            metadata_dir,
            args.data_root,
            figure_dir,
            source_dir,
            args.seed,
        )
        print(f"Saved {stem}")


if __name__ == "__main__":
    main()
