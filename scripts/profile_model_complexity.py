import argparse
import csv
import os
import sys
import time
from pathlib import Path

import torch


CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from models.model_PORPOISE import PorpoiseMMF
from models.model_SurvPC_foundation import SurvPC_F
from models.model_SurvPGC_foundation import SurvPGC_F
from models.model_SurvPath import SurvPath
from models.model_TriFusionLite import TriFusionLite


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def sync_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def load_survpath_omic_sizes(path):
    import pandas as pd

    df = pd.read_csv(path, low_memory=False)
    if "gene" in df.columns:
        df = df.drop(columns=["gene"])
    sizes = []
    for col in df.columns:
        values = df[col].dropna().astype(str)
        values = values[(values != "") & (values.str.lower() != "nan")]
        sizes.append(max(int(values.nunique()), 1))
    return sizes


def build_model(args):
    if args.model == "trifusionlite":
        return TriFusionLite(
            wsi_embedding_dim=args.wsi_feature_dim,
            clinic_embedding_dim=args.clinic_feature_dim,
            gene_embedding_dim=args.gene_feature_dim,
            num_classes=args.n_classes,
            wsi_projection_dim=args.wsi_projection_dim,
            fusionlite_pooling=True,
            gene_conditioned_gate=not args.trimodal_disable_gene_gate,
            gene_residual_fusion=True,
            gene_residual_init=0.05,
            gene_residual_max=0.3,
            dual_path_fusion=True,
            dual_path_init=0.05,
            dual_path_max=0.3,
            num_clinic_tokens=args.num_clinic_tokens,
        )
    if args.model == "survpgc_f":
        return SurvPGC_F(
            wsi_embedding_dim=args.wsi_feature_dim,
            clinic_embedding_dim=args.clinic_feature_dim,
            gene_embedding_dim=args.gene_feature_dim,
            num_classes=args.n_classes,
            wsi_projection_dim=args.wsi_projection_dim,
        )
    if args.model == "survpc_f":
        return SurvPC_F(
            wsi_embedding_dim=args.wsi_feature_dim,
            clinic_embedding_dim=args.clinic_feature_dim,
            num_classes=args.n_classes,
            wsi_projection_dim=args.wsi_projection_dim,
            fusionlite_pooling=True,
        )
    if args.model == "porpoise":
        return PorpoiseMMF(
            fusion="bilinear",
            omic_input_dim=args.omic_input_dim,
            path_input_dim=args.wsi_feature_dim,
            n_classes=args.n_classes,
        )
    if args.model == "survpath":
        omic_sizes = load_survpath_omic_sizes(args.pathway_signatures)
        return SurvPath(
            omic_sizes=omic_sizes,
            wsi_embedding_dim=args.wsi_feature_dim,
            num_classes=args.n_classes,
            wsi_projection_dim=args.wsi_projection_dim,
        )
    raise ValueError("Unsupported model: {}".format(args.model))


def build_inputs(args, device):
    x_path_batched = torch.randn(
        1, args.num_patches, args.wsi_feature_dim, device=device
    )
    x_path_unbatched = x_path_batched.squeeze(0)

    if args.model == "trifusionlite":
        return {
            "x_path": x_path_batched,
            "x_omic": torch.randn(1, 4, args.gene_feature_dim, device=device),
            "x_clinic": torch.randn(
                1, args.num_clinic_tokens, args.clinic_feature_dim, device=device
            ),
            "return_attn": False,
            "return_aux": True,
            "bag_loss": "nll_tri_aux_surv",
            "fusionlite_pooling": True,
            "mask": torch.zeros(1, args.num_patches, dtype=torch.bool, device=device),
        }
    if args.model == "survpgc_f":
        return {
            "x_path": x_path_batched,
            "x_omic": torch.randn(1, 4, args.gene_feature_dim, device=device),
            "x_clinic": torch.randn(1, 6, args.clinic_feature_dim, device=device),
            "return_attn": False,
            "bag_loss": "nll_surv",
        }
    if args.model == "survpc_f":
        return {
            "x_path": x_path_batched,
            "x_clinic": torch.randn(1, 6, args.clinic_feature_dim, device=device),
            "return_attn": False,
            "return_aux": True,
            "fusionlite_pooling": True,
            "mask": torch.zeros(1, args.num_patches, dtype=torch.bool, device=device),
        }
    if args.model == "porpoise":
        return {
            "x_path": x_path_batched,
            "x_omic": torch.randn(1, args.omic_input_dim, device=device),
            "return_attn": False,
        }
    if args.model == "survpath":
        omic_sizes = load_survpath_omic_sizes(args.pathway_signatures)
        inputs = {"x_path": x_path_unbatched, "return_attn": False}
        for idx, size in enumerate(omic_sizes, start=1):
            inputs["x_omic{}".format(idx)] = torch.randn(size, device=device)
        return inputs
    raise ValueError("Unsupported model: {}".format(args.model))


def profile(args):
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    model = build_model(args).to(device)
    model.eval()
    inputs = build_inputs(args, device)

    total_params, trainable_params = count_parameters(model)

    with torch.no_grad():
        for _ in range(args.warmup):
            model(**inputs)
        sync_if_cuda(device)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        start = time.perf_counter()
        for _ in range(args.iters):
            model(**inputs)
        sync_if_cuda(device)
        elapsed = time.perf_counter() - start

    peak_memory_mb = None
    if device.type == "cuda":
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)

    model_variant = args.model
    if args.model == "trifusionlite":
        if args.clinic_feature_dim == 24 and args.num_clinic_tokens == 1:
            model_variant = "trifusionlite_onehot_clinic"
        elif args.clinic_feature_dim == 512 and args.num_clinic_tokens == 6:
            model_variant = "trifusionlite_prompt_clinic"
        else:
            model_variant = "trifusionlite_c{}_t{}".format(
                args.clinic_feature_dim, args.num_clinic_tokens
            )

    row = {
        "model": args.model,
        "model_variant": model_variant,
        "num_patches": args.num_patches,
        "wsi_feature_dim": args.wsi_feature_dim,
        "clinic_feature_dim": args.clinic_feature_dim,
        "gene_feature_dim": args.gene_feature_dim,
        "num_clinic_tokens": args.num_clinic_tokens,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "avg_inference_ms": elapsed / args.iters * 1000.0,
        "peak_cuda_memory_mb": "" if peak_memory_mb is None else peak_memory_mb,
        "device": str(device),
    }

    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "{}_profile.csv".format(model_variant))
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    print(row)
    print("Saved:", out_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Profile model parameter count, inference time, and peak CUDA memory.")
    parser.add_argument("--model", required=True, choices=["trifusionlite", "survpgc_f", "survpc_f", "porpoise", "survpath"])
    parser.add_argument("--out_dir", default="results1/profile_complexity")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--num_patches", type=int, default=2048)
    parser.add_argument("--wsi_feature_dim", type=int, default=2560)
    parser.add_argument("--clinic_feature_dim", type=int, default=512)
    parser.add_argument("--gene_feature_dim", type=int, default=768)
    parser.add_argument("--wsi_projection_dim", type=int, default=256)
    parser.add_argument("--num_clinic_tokens", type=int, default=6)
    parser.add_argument("--omic_input_dim", type=int, default=4999)
    parser.add_argument("--n_classes", type=int, default=4)
    parser.add_argument("--trimodal_disable_gene_gate", action="store_true", default=False)
    parser.add_argument(
        "--pathway_signatures",
        default=str(CODE_DIR / "datasets_csv" / "yuanshi" / "metadata" / "combine_signatures.csv"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    profile(parse_args())
