"""Create a COADREAD-only B0 attention visualization from real post-hoc inference.

This script does not train or alter a model. It loads one B0 checkpoint per
fold, uses a fixed post-hoc patch sample, and saves the original patch indices,
coordinates, and both WSI pooling-attention vectors alongside the figure.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = PROJECT_ROOT
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from models.model_TriFusionLite import TriFusionLite


COHORT = "tcga_coadread_virchow2_available"
def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project_root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--checkpoint_root", type=Path, required=True)
    parser.add_argument("--wsi_dir", type=Path, required=True)
    parser.add_argument("--feature_h5_dir", type=Path, required=True)
    parser.add_argument("--thumbnail_dir", type=Path, required=True)
    parser.add_argument("--clinic_dir", type=Path, required=True)
    parser.add_argument("--gene_dir", type=Path, required=True)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "coadread_attention_figure",
    )
    parser.add_argument("--sampling_seed", type=int, default=20260729)
    parser.add_argument("--num_patches", type=int, default=2048)
    parser.add_argument("--num_cases", type=int, default=4)
    return parser.parse_args()


def configure_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.8,
            "axes.titlesize": 8.2,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 600,
        }
    )


def load_tensor(path: Path) -> torch.Tensor:
    tensor = torch.load(path, map_location="cpu")
    if isinstance(tensor, dict):
        if "features" not in tensor:
            raise KeyError(f"Expected a 'features' tensor in {path}")
        tensor = tensor["features"]
    return tensor.float()


def normalize_slide_ids(slide_id_value) -> list[str]:
    if pd.isna(slide_id_value):
        raise ValueError("Missing slide_id")
    return [item.strip() for item in str(slide_id_value).split(",") if item.strip()]


def slide_stem(slide_id: str) -> str:
    return Path(slide_id).stem


def assets_exist(slide_ids: list[str], args) -> bool:
    if len(slide_ids) != 1:
        return False
    stem = slide_stem(slide_ids[0])
    return all(
        path.exists()
        for path in [
            args.wsi_dir / f"{stem}.pt",
            args.feature_h5_dir / f"{stem}.h5",
            args.thumbnail_dir / f"{stem}.jpg",
        ]
    )


def choose_cases(metadata: pd.DataFrame, split_dir: Path, args) -> list[dict]:
    indexed = metadata.set_index("case_id", drop=False)
    selected = []
    for fold in range(5):
        split_path = split_dir / f"splits_{fold}.csv"
        split = pd.read_csv(split_path)
        candidates = [case_id for case_id in split["test"].dropna().astype(str).tolist() if case_id in indexed.index]
        for candidate_rank, case_id in enumerate(candidates, start=1):
            row = indexed.loc[case_id]
            if isinstance(row, pd.DataFrame):
                raise ValueError(f"Duplicate metadata rows for {case_id}")
            slide_ids = normalize_slide_ids(row["slide_id"])
            if (
                assets_exist(slide_ids, args)
                and (args.clinic_dir / f"{case_id}.pt").exists()
                and (args.gene_dir / f"{case_id}.pt").exists()
            ):
                selected.append(
                    {
                        "fold": fold,
                        "case_id": case_id,
                        "slide_ids": slide_ids,
                        "metadata": row,
                        "n_test_candidates": len(candidates),
                        "candidate_rank": candidate_rank,
                    }
                )
                break
        if len(selected) >= args.num_cases:
            break
    if len(selected) != args.num_cases:
        raise RuntimeError(f"Selected {len(selected)} eligible cases, expected {args.num_cases}")
    return selected


def build_model(checkpoint_path: Path, device: torch.device) -> TriFusionLite:
    model = TriFusionLite(
        wsi_embedding_dim=2560,
        clinic_embedding_dim=512,
        gene_embedding_dim=768,
        num_classes=4,
        wsi_projection_dim=256,
        fusionlite_pooling=True,
        fusionlite_pool_hidden=128,
        gene_conditioned_gate=False,
        gene_residual_fusion=True,
        gene_residual_init=0.05,
        gene_residual_max=0.3,
        dual_path_fusion=True,
        dual_path_init=0.05,
        dual_path_max=0.3,
        num_clinic_tokens=6,
    )
    state = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_wsi_features_and_coords(slide_ids: list[str], args) -> tuple[torch.Tensor, np.ndarray]:
    feature_parts = []
    coord_parts = []
    for slide_id in slide_ids:
        stem = slide_stem(slide_id)
        features = load_tensor(args.wsi_dir / f"{stem}.pt")
        with h5py.File(args.feature_h5_dir / f"{stem}.h5", "r") as handle:
            h5_features = handle["features"]
            coords = handle["coords"][:]
            if h5_features.shape[0] != features.shape[0] or coords.shape[0] != features.shape[0]:
                raise ValueError(f"Feature/coordinate length mismatch for {stem}")
        feature_parts.append(features)
        coord_parts.append(coords)
    return torch.cat(feature_parts, dim=0), np.concatenate(coord_parts, axis=0)


def risk_from_logits(logits: torch.Tensor) -> float:
    hazards = torch.sigmoid(logits)
    survival = torch.cumprod(1.0 - hazards, dim=1)
    return float((-survival.sum(dim=1)).item())


def infer_case(case: dict, model: TriFusionLite, args, device: torch.device) -> tuple[pd.DataFrame, dict]:
    case_id = case["case_id"]
    features, coords = load_wsi_features_and_coords(case["slide_ids"], args)
    if features.shape[0] < args.num_patches:
        raise ValueError(f"{case_id} has only {features.shape[0]} patches, below {args.num_patches}")
    rng = np.random.default_rng(args.sampling_seed + int(case["fold"]))
    sampled_indices = np.sort(rng.choice(features.shape[0], size=args.num_patches, replace=False))
    sampled_features = features[torch.from_numpy(sampled_indices)]
    clinic = load_tensor(args.clinic_dir / f"{case_id}.pt")
    gene = load_tensor(args.gene_dir / f"{case_id}.pt")
    if tuple(clinic.shape) != (6, 512) or tuple(gene.shape) != (4, 768):
        raise ValueError(f"Unexpected input shapes for {case_id}: clinic={tuple(clinic.shape)}, gene={tuple(gene.shape)}")

    with torch.no_grad():
        output = model(
            x_path=sampled_features.unsqueeze(0).to(device),
            x_omic=gene.unsqueeze(0).to(device),
            x_clinic=clinic.unsqueeze(0).to(device),
            mask=torch.zeros((1, args.num_patches), dtype=torch.bool, device=device),
            fusionlite_pooling=True,
            return_aux=True,
            return_attn=False,
        )
    gene_attention = output["attn_wsi_gene_pool"].detach().cpu().numpy().reshape(-1)
    clinic_attention = output["attn_wsi_clinic_pool"].detach().cpu().numpy().reshape(-1)
    frame = pd.DataFrame(
        {
            "case_id": case_id,
            "fold": case["fold"],
            "sampling_seed": args.sampling_seed + int(case["fold"]),
            "original_patch_index": sampled_indices,
            "coord_x": coords[sampled_indices, 0],
            "coord_y": coords[sampled_indices, 1],
            "gene_conditioned_attention": gene_attention,
            "clinic_conditioned_attention": clinic_attention,
        }
    )
    frame["gene_attention_rank"] = frame["gene_conditioned_attention"].rank(method="first", ascending=False).astype(int)
    frame["clinic_attention_rank"] = frame["clinic_conditioned_attention"].rank(method="first", ascending=False).astype(int)
    info = {
        "case_id": case_id,
        "fold": int(case["fold"]),
        "slide_id": case["slide_ids"][0],
        "checkpoint": str(args.checkpoint_root / f"s_{case['fold']}_checkpoint.pt"),
        "n_test_candidates": int(case["n_test_candidates"]),
        "candidate_rank": int(case["candidate_rank"]),
        "sampling_seed": int(args.sampling_seed + int(case["fold"])),
        "recorded_survival_months": float(case["metadata"]["survival_months"]),
        "censorship": int(case["metadata"]["censorship"]),
        "risk_score": risk_from_logits(output["logits"]),
        "gene_residual_weight": float(output["gene_residual_weight"].item()),
    }
    return frame, info


def scaled_coordinates(frame: pd.DataFrame, thumbnail: Image.Image, full_coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    width, height = thumbnail.size
    minimum = full_coords.min(axis=0)
    maximum = full_coords.max(axis=0)
    span = np.maximum(maximum - minimum, 1)
    x = (frame["coord_x"].to_numpy() - minimum[0]) / span[0] * (width - 1)
    y = (frame["coord_y"].to_numpy() - minimum[1]) / span[1] * (height - 1)
    return x, y


def robust_score(values: np.ndarray) -> np.ndarray:
    low, high = np.quantile(values, [0.05, 0.995])
    if high <= low:
        return np.zeros_like(values)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def draw_thumbnail(axis, thumbnail: Image.Image):
    axis.imshow(thumbnail)
    axis.set_axis_off()


def draw_attention(axis, thumbnail: Image.Image, x, y, attention: np.ndarray, rank: np.ndarray):
    axis.imshow(thumbnail, alpha=0.36)
    score = robust_score(attention)
    marks = axis.scatter(x, y, c=score, cmap="YlOrRd", vmin=0, vmax=1, s=8.0, linewidths=0, alpha=0.88)
    top = np.argsort(rank)[:4]
    for marker_number, index in enumerate(top, start=1):
        text = axis.text(x[index], y[index], str(marker_number), color="white", ha="center", va="center", fontsize=5.2, weight="bold")
        text.set_path_effects([path_effects.Stroke(linewidth=1.2, foreground="#242424"), path_effects.Normal()])
    axis.set_axis_off()
    return marks


def save_figure(figure, figure_dir: Path, stem: str):
    figure_dir.mkdir(parents=True, exist_ok=True)
    base = figure_dir / stem
    for extension in [".svg", ".pdf"]:
        figure.savefig(base.with_suffix(extension), bbox_inches="tight", facecolor="white")
    figure.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    figure.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(figure)


def write_manifest(path: Path, infos: list[dict]):
    fields = [
        "case_id",
        "fold",
        "slide_id",
        "checkpoint",
        "n_test_candidates",
        "candidate_rank",
        "sampling_seed",
        "recorded_survival_months",
        "censorship",
        "risk_score",
        "gene_residual_weight",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(infos)


def write_qa_notes(path: Path, infos: list[dict], args):
    case_lines = "\n".join(
        f"- Fold {item['fold']}: {item['case_id']} (candidate rank {item['candidate_rank']} of {item['n_test_candidates']})"
        for item in infos
    )
    path.write_text(
        "# Figure S10 QA Notes\n\n"
        "Core conclusion: the B0 model's gene-conditioned and clinic-conditioned WSI pooling branches can be visualized "
        "on the same COADREAD held-out slide.\n\n"
        "Selection rule: the first asset-complete case in the test column of each of folds 0-3 was used; no case was "
        "selected by attention magnitude, risk score, outcome, or tissue appearance.\n"
        f"{case_lines}\n\n"
        f"Patch sampling: exactly {args.num_patches} patches per case were sampled without replacement using deterministic "
        f"post-hoc seeds {args.sampling_seed} through {args.sampling_seed + len(infos) - 1}. The complete sampled original "
        "patch indices, coordinates, and attention weights are in FigS10_coadread_B0_attention_source.csv. This is not "
        "simulated data and does not retrain the model.\n\n"
        "Image integrity: WSI thumbnails are shown without selective crop, local brightness adjustment, or recoloring. "
        "Attention points are overlaid on a dimmed thumbnail. The available patch H5 files contain coordinates only; no "
        "high-resolution patch crops are shown or implied.\n\n"
        "Interpretation: attention is normalized within each case and branch. This COADREAD-only qualitative visualization "
        "is model-internal and should not be presented as a pathological causal mechanism, external validation, or a "
        "quantitative comparison between attention panels.\n",
        encoding="utf-8",
    )


def main():
    args = parse_args()
    configure_style()
    metadata_path = args.project_root / "code" / "datasets_csv" / "metadata" / f"{COHORT}.csv"
    split_dir = args.project_root / "code" / "splits" / "5foldcv" / COHORT
    metadata = pd.read_csv(metadata_path)
    selected_cases = choose_cases(metadata, split_dir, args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    attention_frames = []
    infos = []
    for case in selected_cases:
        fold = case["fold"]
        if fold not in models:
            checkpoint = args.checkpoint_root / f"s_{fold}_checkpoint.pt"
            if not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
            models[fold] = build_model(checkpoint, device)
        frame, info = infer_case(case, models[fold], args, device)
        attention_frames.append(frame)
        infos.append(info)

    figure_dir = args.out_dir / "figures"
    source_dir = args.out_dir / "source_data"
    source_dir.mkdir(parents=True, exist_ok=True)
    attention_source = pd.concat(attention_frames, ignore_index=True)
    attention_source.to_csv(source_dir / "FigS10_coadread_B0_attention_source.csv", index=False)
    write_manifest(source_dir / "FigS10_coadread_B0_attention_case_manifest.csv", infos)
    write_qa_notes(source_dir / "FigS10_coadread_B0_attention_QA.md", infos, args)

    figure, axes = plt.subplots(len(selected_cases), 3, figsize=(7.2, 8.8))
    figure.subplots_adjust(left=0.13, right=0.965, top=0.935, bottom=0.06, wspace=0.025, hspace=0.12)
    column_titles = ["WSI thumbnail", "Gene-conditioned WSI attention", "Clinic-conditioned WSI attention"]
    for column, title in enumerate(column_titles):
        axes[0, column].set_title(title, pad=5.0, fontsize=8.2, weight="bold")

    last_marks = None
    for row, (case, frame, info) in enumerate(zip(selected_cases, attention_frames, infos)):
        stem = slide_stem(case["slide_ids"][0])
        thumbnail = Image.open(args.thumbnail_dir / f"{stem}.jpg").convert("RGB")
        _, full_coords = load_wsi_features_and_coords(case["slide_ids"], args)
        x, y = scaled_coordinates(frame, thumbnail, full_coords)
        draw_thumbnail(axes[row, 0], thumbnail)
        draw_attention(
            axes[row, 1],
            thumbnail,
            x,
            y,
            frame["gene_conditioned_attention"].to_numpy(),
            frame["gene_attention_rank"].to_numpy(),
        )
        last_marks = draw_attention(
            axes[row, 2],
            thumbnail,
            x,
            y,
            frame["clinic_conditioned_attention"].to_numpy(),
            frame["clinic_attention_rank"].to_numpy(),
        )
        event_label = "censored" if info["censorship"] else "event"
        axes[row, 0].text(
            -0.03,
            0.5,
            f"{info['case_id']}\nFold {info['fold']} | {event_label}\n{info['recorded_survival_months']:.1f} months",
            transform=axes[row, 0].transAxes,
            ha="right",
            va="center",
            fontsize=6.2,
        )
    colorbar_axis = figure.add_axes([0.972, 0.19, 0.012, 0.58])
    colorbar = figure.colorbar(last_marks, cax=colorbar_axis)
    colorbar.set_ticks([0, 1])
    colorbar.set_ticklabels(["lower", "higher"])
    colorbar.ax.tick_params(labelsize=5.5, length=1.5, width=0.4)
    colorbar.set_label("Relative within-slide attention", fontsize=6.0, labelpad=3)
    figure.text(
        0.13,
        0.985,
        "COADREAD held-out cases: post-hoc deterministic attention inference (B0, seed 2)",
        ha="left",
        va="top",
        fontsize=8.0,
    )
    figure.text(
        0.13,
        0.012,
        "Numbers 1-4 indicate the highest-ranked sampled patches in each attention branch.\n"
        "Attention is normalized within each case and branch; it is not comparable across panels.",
        ha="left",
        va="bottom",
        fontsize=5.7,
        color="#444444",
    )
    save_figure(figure, figure_dir, "FigS10_coadread_B0_attention_visualization")
    print(f"Saved figure: {figure_dir / 'FigS10_coadread_B0_attention_visualization.png'}")
    print(f"Saved source data: {source_dir / 'FigS10_coadread_B0_attention_source.csv'}")
    print(f"Selected cases: {[info['case_id'] for info in infos]}")


if __name__ == "__main__":
    main()
