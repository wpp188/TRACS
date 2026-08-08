import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch


DEFAULTS = {
    "brca": {
        "embedding_npy": "outputs/gene_preprocess/brca_01B-resolution_bulk_cell_embedding_f1_resolution.npy",
        "case_order": "outputs/gene_preprocess/brca_scfoundation_case_order.csv",
        "out_dir": "data/tcga_brca_gene_pt",
    },
    "lihc": {
        "embedding_npy": "outputs/gene_preprocess/lihc_01B-resolution_bulk_cell_embedding_f1_resolution.npy",
        "case_order": "outputs/gene_preprocess/lihc_scfoundation_case_order.csv",
        "out_dir": "data/tcga_lihc_gene_pt",
    },
    "coadread": {
        "embedding_npy": "outputs/gene_preprocess/coadread_01B-resolution_bulk_cell_embedding_f1_resolution.npy",
        "case_order": "outputs/gene_preprocess/coadread_scfoundation_case_order.csv",
        "out_dir": "data/tcga_coadread_gene_pt",
    },
}


def split_embeddings(embedding_npy, case_order, out_dir, tokens, dim, overwrite):
    embedding_npy = Path(embedding_npy)
    case_order = Path(case_order)
    out_dir = Path(out_dir)
    if not embedding_npy.exists():
        raise FileNotFoundError(embedding_npy)
    if not case_order.exists():
        raise FileNotFoundError(case_order)

    embeddings = np.load(embedding_npy)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)
    cases = pd.read_csv(case_order)["case_id"].astype(str).str[:12].tolist()
    if embeddings.shape[0] != len(cases):
        raise ValueError(
            "embedding rows ({}) != case count ({})".format(embeddings.shape[0], len(cases))
        )
    expected_dim = tokens * dim
    if embeddings.shape[1] != expected_dim:
        raise ValueError(
            "embedding dim ({}) != tokens*dim ({})".format(embeddings.shape[1], expected_dim)
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    skipped = 0
    for case_id, row in zip(cases, embeddings):
        out_path = out_dir / "{}.pt".format(case_id)
        if out_path.exists() and not overwrite:
            skipped += 1
            continue
        tensor = torch.from_numpy(row.astype("float32")).reshape(tokens, dim)
        torch.save(tensor, out_path)
        saved += 1
    print("embedding:", embedding_npy)
    print("case order:", case_order)
    print("out dir:", out_dir)
    print("saved:", saved)
    print("skipped existing:", skipped)
    print("tensor shape per case:", (tokens, dim))


def main():
    parser = argparse.ArgumentParser(
        description="Split scFoundation bulk cell embeddings into TCGA-XX-XXXX.pt files."
    )
    parser.add_argument("--dataset", choices=sorted(DEFAULTS), required=True)
    parser.add_argument("--embedding_npy", default="")
    parser.add_argument("--case_order", default="")
    parser.add_argument("--out_dir", default="")
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--dim", type=int, default=768)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    defaults = DEFAULTS[args.dataset]
    split_embeddings(
        args.embedding_npy or defaults["embedding_npy"],
        args.case_order or defaults["case_order"],
        args.out_dir or defaults["out_dir"],
        args.tokens,
        args.dim,
        args.overwrite,
    )


if __name__ == "__main__":
    main()
