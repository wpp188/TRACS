"""Create a TRACS clinical-prompt t-SNE grid matched to the reference paper's Figure 5.

Each dot is one tri-modal patient. The six stored CONCH clinical field tokens
are averaged to obtain a patient-level 512-dimensional clinical embedding.
No model is trained by this script.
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
    ("LIHC", "tcga_lihc", "tcga_lihc_virchow2_available.csv"),
    ("BRCA", "tcga_brca", "tcga_brca_virchow2_available.csv"),
    ("COADREAD", "tcga_coadread", "tcga_coadread_virchow2_available.csv"),
]
TEMPLATE_COUNTS = [1, 5, 20]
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
            "font.size": 5.2,
            "axes.labelsize": 5.2,
            "axes.titlesize": 5.2,
            "xtick.labelsize": 5.2,
            "ytick.labelsize": 5.2,
            "legend.fontsize": 5.2,
            "axes.linewidth": 0.55,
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
        token_embedding = torch.load(path, map_location="cpu")
        if tuple(token_embedding.shape) != (6, 512):
            raise ValueError(f"Expected a [6, 512] clinical token tensor, found {tuple(token_embedding.shape)} in {path}")
        embeddings.append(token_embedding.float().mean(dim=0).numpy())
        rows.append(
            {
                "case_id": row.case_id,
                "survival_months": float(row.survival_months),
                "censorship": float(row.censorship),
                "survival_group": survival_group(float(row.survival_months)),
            }
        )
    return np.vstack(embeddings), pd.DataFrame(rows)


def compute_tsne(embeddings: np.ndarray, seed: int) -> np.ndarray:
    n_components = min(50, embeddings.shape[0] - 1, embeddings.shape[1])
    pca_embedding = PCA(n_components=n_components, svd_solver="randomized", random_state=seed).fit_transform(embeddings)
    perplexity = min(30.0, max(5.0, (len(embeddings) - 1) / 3.0))
    return TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        n_iter=1000,
        init="pca",
        random_state=seed,
        method="barnes_hut",
    ).fit_transform(pca_embedding)


def main():
    args = parse_args()
    configure_style()
    project_root = args.project_root.resolve()
    out_dir = args.out_dir or project_root / "results1" / "manuscript_reference_matched_figures_20260729"
    figure_dir = out_dir / "figures"
    source_dir = out_dir / "source_data"
    metadata_dir = project_root / "code" / "datasets_csv" / "metadata"

    figure, axes = plt.subplots(3, 3, figsize=(7.2, 7.55))
    figure.subplots_adjust(left=0.115, right=0.988, top=0.928, bottom=0.058, wspace=0.18, hspace=0.18)
    source_frames = []
    for row_index, template_count in enumerate(TEMPLATE_COUNTS):
        for col_index, (cohort, data_prefix, metadata_name) in enumerate(COHORTS):
            metadata = pd.read_csv(metadata_dir / metadata_name)
            if metadata["case_id"].duplicated().any():
                raise ValueError(f"Expected one metadata row per case in {metadata_name}")
            metadata = metadata.sort_values("case_id").reset_index(drop=True)
            embedding_dir = args.data_root / f"{data_prefix}_conch_prompt_{template_count}template_pt"
            embeddings, source = load_patient_embeddings(metadata, embedding_dir)
            coordinates = compute_tsne(embeddings, seed=args.seed + row_index * 101 + col_index * 17)
            source["cohort"] = cohort
            source["n_templates"] = template_count
            source["tsne_dimension_1"] = coordinates[:, 0]
            source["tsne_dimension_2"] = coordinates[:, 1]
            source_frames.append(source)

            axis = axes[row_index, col_index]
            for group in GROUPS:
                subset = source[source["survival_group"].eq(group)]
                axis.scatter(
                    subset["tsne_dimension_1"],
                    subset["tsne_dimension_2"],
                    s=4.0,
                    color=GROUP_COLORS[group],
                    label=group,
                    alpha=0.86,
                    linewidths=0,
                )
            for spine in axis.spines.values():
                spine.set_visible(True)
                spine.set_color("#8A8A8A")
                spine.set_linewidth(0.45)
            axis.tick_params(axis="both", labelsize=5.2, width=0.45, length=1.8, color="#707070", pad=0.8)
            axis.set_title("t-SNE Visualization of Clinic Embedding", pad=1.6, fontsize=5.2)
            axis.set_xlabel("t-SNE Dimension 1", labelpad=0.8)
            axis.set_ylabel("t-SNE Dimension 2", labelpad=0.8)
            axis.legend(loc="upper right", fontsize=5.2, markerscale=1.2, handletextpad=0.2, borderpad=0.18, labelspacing=0.1)
    for col_index, (cohort, _, _) in enumerate(COHORTS):
        position = axes[0, col_index].get_position()
        figure.text(
            position.x0 + position.width / 2,
            0.963,
            f"TCGA-{cohort}\n($N$ = {len(source_frames[col_index])})",
            ha="center",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
        )
    for row_index, template_count in enumerate(TEMPLATE_COUNTS):
        position = axes[row_index, 0].get_position()
        figure.text(0.018, position.y0 + position.height / 2, rf"$N_t$ = {template_count}", ha="left", va="center", fontsize=7.0)

    source_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(source_frames, ignore_index=True).to_csv(source_dir / "Fig5_clinical_prompt_template_tsne_source.csv", index=False)
    save_figure(figure, figure_dir, "Fig5_clinical_prompt_template_tsne")
    print(f"Saved Figure 5 to {figure_dir}")


if __name__ == "__main__":
    main()
