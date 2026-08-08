"""Create a reference-style COADREAD cross-attention figure from four raw WSIs.

The script performs post-hoc inference only. It uses normalized direct
clinic-to-WSI and gene-to-WSI cross-attention, not the later WSI pooling
weights, and crops top-ranked patches from the downloaded source WSIs.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from PIL import Image

# OpenSlide's wheel ships the native DLL beside openslide_bin on Windows, but
# Python does not add that directory to the DLL search path automatically.
if os.name == "nt":
    import openslide_bin

    os.add_dll_directory(str(Path(openslide_bin.__file__).parent))

import openslide
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CODE_ROOT = PROJECT_ROOT
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from models.model_TriFusionLite import TriFusionLite


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case_csv", type=Path, required=True)
    parser.add_argument("--raw_wsi_dir", type=Path, required=True)
    parser.add_argument("--checkpoint_root", type=Path, required=True)
    parser.add_argument("--wsi_feature_dir", type=Path, required=True)
    parser.add_argument("--feature_h5_dir", type=Path, required=True)
    parser.add_argument("--clinic_dir", type=Path, required=True)
    parser.add_argument("--gene_dir", type=Path, required=True)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "coadread_crossattention_figure",
    )
    parser.add_argument("--sampling_seed", type=int, default=20260729)
    parser.add_argument("--num_patches", type=int, default=2048)
    parser.add_argument(
        "--attention_patch_mode",
        choices=("all", "sampled"),
        default="all",
        help="Use all available WSI patch features for dense post-hoc maps, or reproduce sampled inference.",
    )
    parser.add_argument("--num_top_patches", type=int, default=5)
    parser.add_argument("--patch_size", type=int, default=224)
    parser.add_argument("--target_magnification", type=float, default=20.0)
    parser.add_argument("--min_patch_distance", type=int, default=896)
    parser.add_argument("--min_tissue_fraction", type=float, default=0.50)
    return parser.parse_args()


def configure_style():
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.3,
            "axes.titlesize": 8.0,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.dpi": 150,
            "savefig.dpi": 600,
        }
    )


def slide_stem(slide_id: str) -> str:
    return Path(str(slide_id)).stem


def load_tensor(path: Path) -> torch.Tensor:
    value = torch.load(path, map_location="cpu")
    if isinstance(value, dict):
        if "features" not in value:
            raise KeyError(f"Expected a 'features' tensor in {path}")
        value = value["features"]
    return value.float()


def find_raw_wsi(raw_wsi_dir: Path, slide_id: str) -> Path:
    candidates = list(raw_wsi_dir.rglob(slide_id))
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected exactly one downloaded WSI named {slide_id} under {raw_wsi_dir}, found {len(candidates)}")
    return candidates[0]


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
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"), strict=True)
    return model.to(device).eval()


def load_features_and_coords(stem: str, args) -> tuple[torch.Tensor, np.ndarray, int]:
    features = load_tensor(args.wsi_feature_dir / f"{stem}.pt")
    with h5py.File(args.feature_h5_dir / f"{stem}.h5", "r") as handle:
        coords = handle["coords"][:]
        feature_count = handle["features"].shape[0]
        patch_size_level0 = int(handle["coords"].attrs["patch_size_level0"])
    if features.shape[0] != feature_count or features.shape[0] != coords.shape[0]:
        raise ValueError(f"Feature/coordinate mismatch for {stem}")
    return features, coords, patch_size_level0


def aggregate_cross_attention(matrix: torch.Tensor) -> np.ndarray:
    values = matrix.detach().cpu().float().numpy()
    if values.ndim == 1:
        values = values[None, :]
    if values.ndim != 2:
        raise ValueError(f"Expected [query_tokens, patches] cross-attention, found {values.shape}")
    scores = values.mean(axis=0)
    if not np.isfinite(scores).all() or scores.sum() <= 0:
        raise ValueError("Invalid cross-attention scores")
    return scores / scores.sum()


def tissue_fraction(patch: Image.Image) -> float:
    rgb = np.asarray(patch.convert("RGB"), dtype=np.float32) / 255.0
    brightest = rgb.max(axis=2)
    darkest = rgb.min(axis=2)
    saturation = (brightest - darkest) / np.maximum(brightest, 1e-6)
    return float(np.mean((brightest < 0.93) & (saturation > 0.06)))


def select_nonoverlapping_tissue_patches(
    slide: openslide.OpenSlide,
    coords: np.ndarray,
    values: np.ndarray,
    count: int,
    min_distance: int,
    patch_size: int,
    target_magnification: float,
    min_tissue_fraction: float,
) -> tuple[np.ndarray, list[Image.Image], list[float], float, int]:
    chosen = []
    patches = []
    fractions = []
    objective_power = None
    level0_patch_size = None
    for index in np.argsort(-values):
        if not all(np.linalg.norm(coords[index] - coords[existing]) >= min_distance for existing in chosen):
            continue
        patch, source_objective_power, source_level0_patch_size = extract_patch(
            slide,
            coords[index],
            patch_size,
            target_magnification,
        )
        fraction = tissue_fraction(patch)
        if fraction < min_tissue_fraction:
            continue
        chosen.append(int(index))
        patches.append(patch)
        fractions.append(fraction)
        objective_power = source_objective_power
        level0_patch_size = source_level0_patch_size
        if len(chosen) == count:
            return (
                np.asarray(chosen, dtype=int),
                patches,
                fractions,
                float(objective_power),
                int(level0_patch_size),
            )
    raise RuntimeError(
        f"Could only select {len(chosen)} spatially separated tissue patches at tissue fraction "
        f">= {min_tissue_fraction}; expected {count}"
    )


def extract_patch(
    slide: openslide.OpenSlide,
    coord: np.ndarray,
    patch_size: int,
    target_magnification: float,
) -> tuple[Image.Image, float, int]:
    objective_power = float(slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER, target_magnification))
    if objective_power < target_magnification:
        raise ValueError(
            f"Cannot render {target_magnification}x crops from a {objective_power}x source slide"
        )

    # The Virchow2 coordinate files specify 224 px patches at 20x. For these
    # 40x Aperio WSIs, this is a 448 px region at level 0, resampled to 224 px.
    level0_patch_size = int(round(patch_size * objective_power / target_magnification))
    patch = slide.read_region(
        (int(coord[0]), int(coord[1])),
        0,
        (level0_patch_size, level0_patch_size),
    ).convert("RGB")
    patch = patch.resize((patch_size, patch_size), resample=Image.Resampling.LANCZOS)
    return patch, objective_power, level0_patch_size


def infer_case(row: pd.Series, model: TriFusionLite, args, device: torch.device) -> tuple[pd.DataFrame, dict, Image.Image, list[Image.Image], list[Image.Image]]:
    case_id = str(row["case_id"])
    fold = int(row["test_fold"])
    stem = slide_stem(row["slide_id"])
    features, coords, feature_patch_size_level0 = load_features_and_coords(stem, args)
    if args.attention_patch_mode == "all":
        original_indices = np.arange(features.shape[0], dtype=int)
        sampled_features = features
        sampled_patch_count = features.shape[0]
        sampling_seed = None
        padding_mask = torch.zeros((1, sampled_patch_count), dtype=torch.bool, device=device)
    else:
        # Deterministic sampling of real patch features, not synthetic data.
        sampler = np.random.Generator(np.random.PCG64(args.sampling_seed + fold))
        sampled_patch_count = min(features.shape[0], args.num_patches)
        original_indices = np.sort(sampler.choice(features.shape[0], size=sampled_patch_count, replace=False))
        sampled_features = features[torch.from_numpy(original_indices)]
        sampling_seed = args.sampling_seed + fold
        padding_mask = torch.zeros((1, args.num_patches), dtype=torch.bool, device=device)
    if args.attention_patch_mode == "sampled" and sampled_patch_count < args.num_patches:
        padding = torch.zeros(
            (args.num_patches - sampled_patch_count, sampled_features.shape[1]),
            dtype=sampled_features.dtype,
        )
        sampled_features = torch.cat([sampled_features, padding], dim=0)
        padding_mask[:, sampled_patch_count:] = True
    clinic = load_tensor(args.clinic_dir / f"{case_id}.pt")
    gene = load_tensor(args.gene_dir / f"{case_id}.pt")
    if tuple(clinic.shape) != (6, 512) or tuple(gene.shape) != (4, 768):
        raise ValueError(f"Unexpected clinic/gene shapes for {case_id}: {tuple(clinic.shape)}, {tuple(gene.shape)}")
    with torch.no_grad():
        output = model(
            x_path=sampled_features.unsqueeze(0).to(device),
            x_omic=gene.unsqueeze(0).to(device),
            x_clinic=clinic.unsqueeze(0).to(device),
            mask=padding_mask,
            fusionlite_pooling=True,
            return_aux=True,
            return_attn=True,
        )
    # The training loader samples up to num_patches and zero-pads short bags.
    # Padded positions are reproduced in model inference, then excluded here so
    # only real WSI coordinates can contribute to the spatial visualization.
    clinic_attention = aggregate_cross_attention(output["attn_clinic_to_wsi"])[:sampled_patch_count]
    gene_attention = aggregate_cross_attention(output["attn_gene_to_wsi"])[:sampled_patch_count]
    clinic_attention /= clinic_attention.sum()
    gene_attention /= gene_attention.sum()
    sampled_coords = coords[original_indices]

    raw_wsi_path = find_raw_wsi(args.raw_wsi_dir, str(row["slide_id"]))
    slide = openslide.OpenSlide(str(raw_wsi_path))
    try:
        width, height = slide.dimensions
        if sampled_coords[:, 0].max() >= width or sampled_coords[:, 1].max() >= height:
            raise ValueError(f"Patch coordinates exceed WSI dimensions for {case_id}: coords={sampled_coords.max(axis=0)}, wsi={(width, height)}")
        thumbnail = slide.get_thumbnail((1200, 900)).convert("RGB")
        clinic_top, clinic_patches, clinic_tissue_fractions, source_objective_power, level0_patch_size = (
            select_nonoverlapping_tissue_patches(
                slide,
                sampled_coords,
                clinic_attention,
                args.num_top_patches,
                args.min_patch_distance,
                args.patch_size,
                args.target_magnification,
                args.min_tissue_fraction,
            )
        )
        gene_top, gene_patches, gene_tissue_fractions, _, _ = select_nonoverlapping_tissue_patches(
            slide,
            sampled_coords,
            gene_attention,
            args.num_top_patches,
            args.min_patch_distance,
            args.patch_size,
            args.target_magnification,
            args.min_tissue_fraction,
        )
    finally:
        slide.close()

    frame = pd.DataFrame(
        {
            "case_id": case_id,
            "display_group": row["display_group"],
            "fold": fold,
            "attention_patch_mode": args.attention_patch_mode,
            "sampling_seed": sampling_seed,
            "attention_real_patch_count": sampled_patch_count,
            "padded_patch_count": max(args.num_patches - sampled_patch_count, 0),
            "feature_patch_size_level0": feature_patch_size_level0,
            "original_patch_index": original_indices,
            "coord_x": sampled_coords[:, 0],
            "coord_y": sampled_coords[:, 1],
            "clinic_to_wsi_attention": clinic_attention,
            "gene_to_wsi_attention": gene_attention,
        }
    )
    frame["clinic_attention_rank"] = frame["clinic_to_wsi_attention"].rank(method="first", ascending=False).astype(int)
    frame["gene_attention_rank"] = frame["gene_to_wsi_attention"].rank(method="first", ascending=False).astype(int)
    frame["clinic_display_order"] = np.nan
    frame["gene_display_order"] = np.nan
    frame["clinic_crop_tissue_fraction"] = np.nan
    frame["gene_crop_tissue_fraction"] = np.nan
    frame.loc[clinic_top, "clinic_display_order"] = np.arange(1, len(clinic_top) + 1)
    frame.loc[gene_top, "gene_display_order"] = np.arange(1, len(gene_top) + 1)
    frame.loc[clinic_top, "clinic_crop_tissue_fraction"] = clinic_tissue_fractions
    frame.loc[gene_top, "gene_crop_tissue_fraction"] = gene_tissue_fractions
    info = {
        "case_id": case_id,
        "display_group": row["display_group"],
        "fold": fold,
        "slide_id": row["slide_id"],
        "raw_wsi_path": str(raw_wsi_path),
        "recorded_survival_months": float(row["survival_months"]),
        "censorship": int(row["censorship"]),
        "attention_patch_mode": args.attention_patch_mode,
        "sampling_seed": sampling_seed,
        "attention_real_patch_count": sampled_patch_count,
        "padded_patch_count": max(args.num_patches - sampled_patch_count, 0),
        "feature_patch_size_level0": feature_patch_size_level0,
        "wsi_read_level": 0,
        "source_objective_power": source_objective_power,
        "crop_target_magnification": args.target_magnification,
        "crop_size_px": args.patch_size,
        "crop_size_level0_px": level0_patch_size,
        "minimum_tissue_fraction": args.min_tissue_fraction,
        "clinic_top_original_patch_indices": ";".join(map(str, original_indices[clinic_top])),
        "gene_top_original_patch_indices": ";".join(map(str, original_indices[gene_top])),
    }
    return frame, info, thumbnail, clinic_patches, gene_patches


def attention_percentile(values: np.ndarray) -> np.ndarray:
    return pd.Series(values).rank(method="average", pct=True).to_numpy()


def coordinates_on_thumbnail(
    frame: pd.DataFrame,
    thumbnail: Image.Image,
    wsi_dimensions: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray]:
    width, height = thumbnail.size
    patch_half_width = int(frame["feature_patch_size_level0"].iat[0]) / 2.0
    x = (frame["coord_x"].to_numpy() + patch_half_width) / wsi_dimensions[0] * width
    y = (frame["coord_y"].to_numpy() + patch_half_width) / wsi_dimensions[1] * height
    return x, y


def draw_dense_overlay(
    axis,
    thumbnail: Image.Image,
    frame: pd.DataFrame,
    wsi_dimensions: tuple[int, int],
    attention_column: str,
    cmap,
    marker_area: float,
):
    """Render every real patch as a no-edge attention microdot over the WSI."""
    axis.imshow(thumbnail, interpolation="lanczos", zorder=0)
    x, y = coordinates_on_thumbnail(frame, thumbnail, wsi_dimensions)
    axis.scatter(
        x,
        y,
        c=attention_percentile(frame[attention_column].to_numpy()),
        cmap=cmap,
        s=marker_area,
        marker="o",
        alpha=0.78,
        linewidths=0,
        edgecolors="none",
        rasterized=True,
        zorder=1,
    )
    axis.set_axis_off()


def draw_patch_strip(axis, patches: list[Image.Image]):
    axis.set_axis_off()
    for index, patch in enumerate(patches):
        inset = axis.inset_axes([index / len(patches) + 0.006, 0.02, 1.0 / len(patches) - 0.012, 0.96])
        inset.imshow(patch)
        inset.set_axis_off()


def status_label(info: dict) -> str:
    status = "Censored" if info["censorship"] else "Event"
    return f"{info['case_id']}\n{info['recorded_survival_months']:.1f} months, {status}"


def export_wsi_thumbnail_assets(records, figure_dir: Path, asset_dir: Path) -> list[dict]:
    raw_dir = asset_dir / "wsi_thumbnails_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for _, info, thumbnail, _, _ in records:
        raw_path = raw_dir / f"{info['case_id']}_wsi_thumbnail_raw.png"
        thumbnail.save(raw_path)
        rows.append(
            {
                "case_id": info["case_id"],
                "slide_id": info["slide_id"],
                "raw_wsi_path": info["raw_wsi_path"],
                "raw_thumbnail_file": str(raw_path),
                "thumbnail_width_px": thumbnail.width,
                "thumbnail_height_px": thumbnail.height,
            }
        )
    return rows


def export_attention_patch_assets(records, figure_dir: Path, asset_dir: Path) -> list[dict]:
    patch_dir = asset_dir / "top_attention_patches"
    patch_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    branch_specs = [
        ("clinic", "Clinical-to-WSI", "clinic_display_order", "clinic_to_wsi_attention", "clinic_crop_tissue_fraction"),
        ("gene", "Gene-to-WSI", "gene_display_order", "gene_to_wsi_attention", "gene_crop_tissue_fraction"),
    ]
    for frame, info, _, clinic_patches, gene_patches in records:
        for branch, _, order_column, attention_column, tissue_column in branch_specs:
            patches = clinic_patches if branch == "clinic" else gene_patches
            selected = frame[frame[order_column].notna()].sort_values(order_column)
            for patch_index, (patch, (_, source_row)) in enumerate(zip(patches, selected.iterrows()), start=1):
                file_name = f"{info['case_id']}_{branch}_to_wsi_rank{patch_index:02d}.png"
                patch_path = patch_dir / file_name
                patch.save(patch_path)
                rows.append(
                    {
                        "case_id": info["case_id"],
                        "slide_id": info["slide_id"],
                        "branch": branch,
                        "display_rank": patch_index,
                        "original_patch_index": int(source_row["original_patch_index"]),
                        "coord_x": int(source_row["coord_x"]),
                        "coord_y": int(source_row["coord_y"]),
                        "attention": float(source_row[attention_column]),
                        "tissue_fraction": float(source_row[tissue_column]),
                        "patch_file": str(patch_path),
                    }
                )
    return rows


def save_figure(figure, figure_dir: Path, stem: str):
    figure_dir.mkdir(parents=True, exist_ok=True)
    base = figure_dir / stem
    for extension in [".svg", ".pdf"]:
        figure.savefig(base.with_suffix(extension), bbox_inches="tight", facecolor="white")
    figure.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight", facecolor="white")
    figure.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight", facecolor="white", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(figure)


def write_manifest(path: Path, infos: list[dict]):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(infos[0].keys()))
        writer.writeheader()
        writer.writerows(infos)


def write_qa_notes(path: Path, args, infos: list[dict]):
    if args.attention_patch_mode == "all":
        attention_input_note = (
            "All available Virchow2 patch features from each selected WSI were used for dense post-hoc attention inference; "
            "no interpolation or synthetic points were added."
        )
    else:
        attention_input_note = (
            "Up to {} real Virchow2 patch features were sampled without replacement using a recorded deterministic seed; "
            "short bags were zero-padded exactly as in the training loader."
        ).format(args.num_patches)
    path.write_text(
        "# COADREAD Reference-Style Cross-Attention Figure QA Notes\n\n"
        "The figure is a COADREAD-only qualitative model-internal visualization of {} selected case(s).\n\n".format(len(infos))
        + "For each case, a B0 seed-2 checkpoint corresponding to its held-out fold was loaded. "
        + attention_input_note
        + " The figure uses direct normalized clinic-to-WSI and gene-to-WSI cross-attention averaged across the six "
        "clinical and four gene query tokens, respectively.\n\n"
        + "The five displayed patches per branch are the highest-attention tissue-qualified samples after a minimum coordinate "
        "separation of {} level-0 pixels and a tissue-fraction threshold of {:.2f}. Each crop is read at level 0 with a field "
        "of view calibrated to {}x and resampled to "
        "{} by {} pixels. Raw WSIs are used only for image rendering and patch crops. No model was trained, "
        "fine-tuned, or evaluated anew.\n\n".format(
            args.min_patch_distance,
            args.min_tissue_fraction,
            args.target_magnification,
            args.patch_size,
            args.patch_size,
        )
        + "Attention percentiles are normalized within each case and branch. The figure is not a quantitative comparison "
        "between panels and must not be presented as a pathological causal mechanism or external validation.\n\n"
        "Each colored dot represents one real extracted patch coordinate; no interpolation, synthetic coordinates, or additional patches are used.\n\n"
        "Raw WSI thumbnails are rendered without annotation removal, inpainting, local retouching, or other image-content "
        "modification. Individual raw thumbnails and the true 20x crop files are retained as figure assets.\n",
        encoding="utf-8",
    )


def write_asset_index(path: Path, thumbnail_assets: list[dict], patch_assets: list[dict]):
    lines = [
        "# TCGA-AZ-6607 Replacement Panel Asset Index",
        "",
        "The files below are individual source assets for the replacement fourth panel.",
        "They are derived from the held-out fold-1 B0 checkpoint without model retraining.",
        "",
        "## Raw WSI Thumbnail",
        "",
    ]
    for item in thumbnail_assets:
        lines.append("- `{}`".format(item["raw_thumbnail_file"]))
    lines.extend(["", "## Individual 20x Patches", ""])
    for branch in ["clinic", "gene"]:
        lines.append("### {}-to-WSI attention".format(branch.capitalize()))
        for item in sorted(
            (row for row in patch_assets if row["branch"] == branch),
            key=lambda row: row["display_rank"],
        ):
            lines.append("- Rank {}: `{}`".format(item["display_rank"], item["patch_file"]))
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    configure_style()
    cases = pd.read_csv(args.case_csv)
    expected_groups = ["long_survival_censored", "short_survival_event"]
    if len(cases) == 4:
        if cases["display_group"].tolist() != [expected_groups[0], expected_groups[0], expected_groups[1], expected_groups[1]]:
            raise ValueError("Expected two long-survival/censored rows followed by two short-survival/event rows")
    elif len(cases) == 1:
        if cases["display_group"].iloc[0] != expected_groups[1]:
            raise ValueError("Single-case replacement rendering requires a short-survival/event case")
    else:
        raise ValueError("Expected either the four-case figure layout or one short-survival/event replacement case")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = {}
    records = []
    for row in cases.itertuples(index=False):
        series = pd.Series(row._asdict())
        fold = int(series["test_fold"])
        if fold not in models:
            checkpoint = args.checkpoint_root / f"s_{fold}_checkpoint.pt"
            if not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
            models[fold] = build_model(checkpoint, device)
        records.append(infer_case(series, models[fold], args, device))

    source_dir = args.out_dir / "source_data"
    figure_dir = args.out_dir / "figures"
    asset_dir = args.out_dir / "assets"
    source_dir.mkdir(parents=True, exist_ok=True)
    attention_source = pd.concat([record[0] for record in records], ignore_index=True)
    attention_source.to_csv(source_dir / "FigS10_coadread_crossattention_source.csv", index=False)
    write_manifest(source_dir / "FigS10_coadread_crossattention_case_manifest.csv", [record[1] for record in records])
    write_qa_notes(source_dir / "FigS10_coadread_crossattention_QA.md", args, [record[1] for record in records])
    thumbnail_assets = export_wsi_thumbnail_assets(records, figure_dir, asset_dir)
    patch_assets = export_attention_patch_assets(records, figure_dir, asset_dir)
    pd.DataFrame(thumbnail_assets).to_csv(
        source_dir / "FigS10_coadread_wsi_thumbnail_manifest.csv",
        index=False,
    )
    pd.DataFrame(patch_assets).to_csv(
        source_dir / "FigS10_coadread_top_attention_patch_manifest.csv",
        index=False,
    )
    write_asset_index(source_dir / "TCGA_AZ_6607_REPLACEMENT_ASSET_INDEX.md", thumbnail_assets, patch_assets)

    cmap = LinearSegmentedColormap.from_list("attention", ["#3E4A89", "#D7D6D1", "#CA3C32"])
    single_case = len(records) == 1
    figure = plt.figure(figsize=(7.3, 3.7 if single_case else 12.2))
    grid = figure.add_gridspec(
        len(records) * 2,
        3,
        height_ratios=[4.0, 0.95] * len(records),
        hspace=0.10,
        wspace=0.045,
        left=0.075,
        right=0.99,
        top=0.965,
        bottom=0.105 if single_case else 0.060,
    )
    image_axes = []
    patch_axes = []
    for row_index in range(len(records)):
        image_axes.append([figure.add_subplot(grid[row_index * 2, column]) for column in range(3)])
        patch_axes.append([figure.add_subplot(grid[row_index * 2 + 1, column]) for column in range(3)])
    headers = ["Whole-slide image", r"Clinical-to-WSI attention $A_{C \rightarrow P}$", r"Gene-to-WSI attention $A_{G \rightarrow P}$"]
    for column, header in enumerate(headers):
        image_axes[0][column].set_title(header, pad=5.0, fontsize=8.2, weight="bold")

    for index, (frame, info, thumbnail, clinic_patches, gene_patches) in enumerate(records):
        raw_slide = openslide.OpenSlide(info["raw_wsi_path"])
        try:
            dimensions = raw_slide.dimensions
        finally:
            raw_slide.close()
        image_axes[index][0].imshow(thumbnail)
        image_axes[index][0].set_axis_off()
        marker_area = 1.8
        draw_dense_overlay(
            image_axes[index][1],
            thumbnail,
            frame,
            dimensions,
            "clinic_to_wsi_attention",
            cmap,
            marker_area,
        )
        draw_dense_overlay(
            image_axes[index][2],
            thumbnail,
            frame,
            dimensions,
            "gene_to_wsi_attention",
            cmap,
            marker_area,
        )
        patch_axes[index][0].set_axis_off()
        patch_axes[index][0].text(
            0.5,
            0.53,
            status_label(info),
            ha="center",
            va="center",
            fontsize=6.0,
            weight="bold",
            color="#202020",
        )
        draw_patch_strip(patch_axes[index][1], clinic_patches)
        draw_patch_strip(patch_axes[index][2], gene_patches)

    groups = [(0, 0, "#CAE7F6", "Short-survival / event")] if single_case else [
        (0, 1, "#F6D7C8", "Long-survival / censored"),
        (2, 3, "#CAE7F6", "Short-survival / event"),
    ]
    for start, end, color, label in groups:
        top = image_axes[start][0].get_position().y1 + 0.010
        bottom = patch_axes[end][0].get_position().y0 - 0.008
        left = image_axes[start][0].get_position().x0 - 0.020
        right = image_axes[start][2].get_position().x1 + 0.007
        background = FancyBboxPatch(
            (left, bottom),
            right - left,
            top - bottom,
            boxstyle="round,pad=0.006,rounding_size=0.012",
            transform=figure.transFigure,
            facecolor=color,
            edgecolor="none",
            alpha=0.58,
            zorder=-10,
        )
        figure.add_artist(background)
        figure.text(left - 0.014, (top + bottom) / 2, label, rotation=90, ha="center", va="center", fontsize=6.2, weight="bold")
    figure.text(
        0.125,
        0.026 if single_case else 0.014,
        "Dense maps use every available WSI patch feature; color denotes within-case attention percentile (blue: lower; red: higher).\n"
        "Raw WSI thumbnails are unmodified; the five tissue-qualified 20x patches for each attention branch are shown below and provided separately with a traceability manifest.",
        ha="left",
        va="bottom",
        fontsize=5.5,
        color="#3A3A3A",
    )
    figure_stem = "FigS10_TCGA_AZ_6607_replacement_crossattention" if single_case else "FigS10_coadread_reference_style_crossattention"
    save_figure(figure, figure_dir, figure_stem)
    print(f"Saved dense figure: {figure_dir / (figure_stem + '.png')}")
    print(f"Saved individual raw WSI thumbnails: {asset_dir / 'wsi_thumbnails_raw'}")
    print(f"Saved individual 20x attention patches: {asset_dir / 'top_attention_patches'}")
    print(f"Saved source data: {source_dir / 'FigS10_coadread_crossattention_source.csv'}")


if __name__ == "__main__":
    main()
