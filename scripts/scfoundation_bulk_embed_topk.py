import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run scFoundation bulk cell embedding with Top-K expressed genes per case."
    )
    parser.add_argument("--task_name", required=True)
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--save_path", required=True)
    parser.add_argument(
        "--model_dir",
        required=True,
        help="Path to the upstream scFoundation model directory.",
    )
    parser.add_argument("--ckpt_name", default="01B-resolution")
    parser.add_argument("--version", choices=["ce", "rde"], default="ce")
    parser.add_argument("--pool_type", choices=["all", "max"], default="all")
    parser.add_argument("--top_k", type=int, default=2048)
    parser.add_argument("--pre_normalized", choices=["T", "F"], default="T")
    parser.add_argument("--max_cases", type=int, default=0, help="Debug only; 0 means all cases.")
    parser.add_argument("--amp", action="store_true", help="Use CUDA autocast to reduce memory.")
    parser.add_argument(
        "--fail_on_nan",
        action="store_true",
        help="Stop immediately if a non-finite embedding is produced.",
    )
    parser.add_argument(
        "--compatible_name",
        action="store_true",
        help="Save with the same file name pattern as original get_embedding.py.",
    )
    return parser.parse_args()


def load_gene_list(model_dir):
    gene_list_path = Path(model_dir) / "OS_scRNA_gene_index.19264.tsv"
    gene_list_df = pd.read_csv(gene_list_path, sep="\t")
    return gene_list_df["gene_name"].astype(str).tolist()


def align_matrix(df, gene_list):
    df.columns = df.columns.astype(str)
    df = df.loc[:, ~df.columns.duplicated(keep="first")]
    if list(df.columns) == gene_list:
        return df
    missing = len(set(gene_list) - set(df.columns))
    print("Aligning input to scFoundation genes; missing genes filled with zero:", missing)
    return df.reindex(columns=gene_list, fill_value=0.0)


def make_output_name(args):
    if args.compatible_name:
        return "{}_{}_bulk_cell_embedding_f1_resolution.npy".format(args.task_name, args.ckpt_name)
    return "{}_{}_bulk_cell_embedding_f1_top{}_resolution.npy".format(
        args.task_name, args.ckpt_name, args.top_k
    )


def select_topk_values(values, top_k):
    values = values.astype(np.float32, copy=True)
    values = np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)
    gene_values = values[:19264]
    positive = np.flatnonzero(gene_values > 0)
    if positive.size > top_k:
        top_local = np.argpartition(gene_values[positive], -top_k)[-top_k:]
        keep = positive[top_local]
        mask = np.zeros_like(gene_values, dtype=bool)
        mask[keep] = True
        gene_values[~mask] = 0.0
    values[:19264] = gene_values
    return values


def main():
    args = parse_args()
    model_dir = Path(args.model_dir)
    ckpt_path = model_dir / "models" / "models.ckpt"
    if not ckpt_path.exists():
        raise FileNotFoundError("Missing scFoundation checkpoint: {}".format(ckpt_path))

    sys.path.insert(0, str(model_dir))
    from load import gatherData, load_model_frommmf  # noqa: E402

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA is required for this script; current device is CPU.")

    gene_list = load_gene_list(model_dir)
    gexpr = pd.read_csv(args.data_path, index_col=0)
    gexpr = align_matrix(gexpr, gene_list)
    if args.max_cases and args.max_cases > 0:
        gexpr = gexpr.iloc[: args.max_cases]
    print("input:", args.data_path)
    print("cases, genes:", gexpr.shape)
    print("top_k:", args.top_k)
    print("amp:", args.amp)

    key = "cell" if args.version == "ce" else "rde"
    pretrainmodel, pretrainconfig = load_model_frommmf(str(ckpt_path), key)
    pretrainmodel.eval()

    output = []
    out_dir = Path(args.save_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / make_output_name(args)
    print("save at", out_path)

    data_gene_ids = torch.arange(19266, device=device).unsqueeze(0)
    autocast_enabled = bool(args.amp and device.type == "cuda")

    for _, row in tqdm(gexpr.iterrows(), total=gexpr.shape[0]):
        values = row.to_numpy(dtype=np.float32)
        if args.pre_normalized == "T":
            totalcount = float(values.sum())
        else:
            totalcount = float(np.log10(max(values.sum(), 1e-8)))
        values = np.concatenate([values, np.array([totalcount, totalcount], dtype=np.float32)])
        values = select_topk_values(values, args.top_k)

        with torch.no_grad():
            pretrain_gene_x = torch.from_numpy(values).unsqueeze(0).to(device)
            value_labels = pretrain_gene_x > 0
            x, x_padding = gatherData(pretrain_gene_x, value_labels, pretrainconfig["pad_token_id"])
            position_gene_ids, _ = gatherData(data_gene_ids, value_labels, pretrainconfig["pad_token_id"])

            with torch.cuda.amp.autocast(enabled=autocast_enabled):
                x = pretrainmodel.token_emb(torch.unsqueeze(x, 2).float(), output_weight=0)
                position_emb = pretrainmodel.pos_emb(position_gene_ids)
                x += position_emb
                geneemb = pretrainmodel.encoder(x, x_padding)
                geneemb1 = geneemb[:, -1, :]
                geneemb2 = geneemb[:, -2, :]
                geneemb3, _ = torch.max(geneemb[:, :-2, :], dim=1)
                geneemb4 = torch.mean(geneemb[:, :-2, :], dim=1)
                if args.pool_type == "all":
                    merged = torch.concat([geneemb1, geneemb2, geneemb3, geneemb4], axis=1)
                else:
                    merged, _ = torch.max(geneemb, dim=1)
            if not torch.isfinite(merged).all():
                msg = "Non-finite embedding produced. Try reducing --top_k and disabling --amp."
                if args.fail_on_nan:
                    raise RuntimeError(msg)
                print("WARNING:", msg)
                merged = torch.nan_to_num(merged, nan=0.0, posinf=0.0, neginf=0.0)
            output.append(merged.detach().float().cpu().numpy())
            del pretrain_gene_x, value_labels, x, x_padding, position_gene_ids, position_emb, geneemb, merged
            torch.cuda.empty_cache()

    output = np.squeeze(np.array(output))
    if not np.isfinite(output).all():
        bad = int((~np.isfinite(output)).sum())
        raise RuntimeError("Output still contains non-finite values: {}".format(bad))
    print("output shape:", output.shape)
    np.save(out_path, output)
    print("saved:", out_path)


if __name__ == "__main__":
    main()
