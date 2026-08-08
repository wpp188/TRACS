import argparse
import json
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F


PROMPT_COLUMNS = [
    "subtype_template",
    "age_template",
    "sex_template",
    "tumorstage_template",
    "stageedition_template",
    "race_template",
]


def load_conch_model(args, device):
    try:
        from conch.open_clip_custom import create_model_from_pretrained, tokenize
    except ImportError as exc:
        raise ImportError(
            "CONCH is not installed. Install it from https://github.com/mahmoodlab/CONCH "
            "and download/request the checkpoint from https://huggingface.co/MahmoodLab/CONCH."
        ) from exc

    model_name = args.model_name
    if args.checkpoint_path:
        model, _ = create_model_from_pretrained(model_name, checkpoint_path=args.checkpoint_path)
    else:
        model, _ = create_model_from_pretrained(
            model_name,
            checkpoint_path=args.hf_checkpoint,
            hf_auth_token=args.hf_token,
        )
    model = model.to(device)
    model.eval()
    return model, tokenize


class TextOnlyConchEncoder(torch.nn.Module):
    def __init__(self, text_model):
        super().__init__()
        self.text_model = text_model

    def encode_text(self, tokens, normalize=False):
        tokens = tokens[:, :-1]
        embeddings, _ = self.text_model(tokens)
        if normalize:
            embeddings = F.normalize(embeddings, dim=-1)
        return embeddings


def load_conch_text_only_model(args, device):
    if not args.checkpoint_path:
        raise ValueError("--text_only requires --checkpoint_path because only local CONCH weights are loaded.")

    try:
        from conch.open_clip_custom import get_tokenizer, tokenize
        from conch.open_clip_custom.coca_model import TextTransformer
        from conch.open_clip_custom.factory import CFG_DIR
    except ImportError as exc:
        raise ImportError(
            "CONCH is not installed. Install official CONCH or a compatible package exposing "
            "conch.open_clip_custom."
        ) from exc

    cfg_path = CFG_DIR / f"{args.model_name}.json"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    text_cfg = dict(cfg["text_cfg"])
    text_cfg["output_dim"] = cfg["embed_dim"]
    text_model = TextTransformer(**text_cfg)

    checkpoint = torch.load(args.checkpoint_path, map_location="cpu")
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]
    text_state = {}
    for key, value in checkpoint.items():
        if key.startswith("text."):
            text_state[key[len("text."):]] = value
    missing, unexpected = text_model.load_state_dict(text_state, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected CONCH text keys: {unexpected}")
    required_missing = [key for key in missing if not key.startswith("attn_mask")]
    if required_missing:
        raise RuntimeError(f"Missing CONCH text keys: {required_missing}")

    model = TextOnlyConchEncoder(text_model).to(device)
    model.eval()
    tokenizer = get_tokenizer()
    return model, lambda texts, context_length=128: tokenize(tokenizer, texts)


def encode_texts(model, tokenize, texts, device, normalize):
    tokens = tokenize(texts, context_length=128).to(device)
    with torch.no_grad():
        try:
            embeddings = model.encode_text(tokens, proj_contrast=False, normalize=normalize)
        except TypeError:
            try:
                embeddings = model.encode_text(tokens, normalize=normalize)
            except TypeError:
                embeddings = model.encode_text(tokens)
        if normalize:
            embeddings = torch.nn.functional.normalize(embeddings, dim=-1)
    return embeddings.detach().cpu().float()


def main():
    parser = argparse.ArgumentParser(description="Encode TCGA-BRCA clinical prompt CSV into CONCH .pt embeddings.")
    parser.add_argument("--prompt_csv", default="datasets_csv/yuanshi/prompt_generate/1_template/tcga_brca_clinical_prompt_1.csv")
    parser.add_argument("--feature_dir", default="data/tcga_brca", help="Optional WSI feature dir; if set, only matching cases are encoded.")
    parser.add_argument("--out_dir", default="data/tcga_brca_conch_prompt_pt")
    parser.add_argument("--model_name", default="conch_ViT-B-16")
    parser.add_argument("--checkpoint_path", default="", help="Local CONCH checkpoint path, if manually downloaded.")
    parser.add_argument("--hf_checkpoint", default="hf_hub:MahmoodLab/CONCH", help="Hugging Face checkpoint spec used by CONCH.")
    parser.add_argument("--hf_token", default="", help="Hugging Face token if using hf_hub checkpoint access.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--normalize", action="store_true", help="L2-normalize text embeddings. Leave off if reproducing raw CONCH feature extraction.")
    parser.add_argument("--text_only", action="store_true", help="Load only the CONCH text encoder from a local checkpoint.")
    args = parser.parse_args()

    prompt_csv = Path(args.prompt_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prompt_df = pd.read_csv(prompt_csv)
    missing_cols = [col for col in ["patient_id"] + PROMPT_COLUMNS if col not in prompt_df.columns]
    if missing_cols:
        raise ValueError(f"Prompt CSV is missing required columns: {missing_cols}")

    if args.feature_dir:
        feature_cases = {path.stem[:12] for path in Path(args.feature_dir).glob("*.pt") if path.stem.startswith("TCGA-")}
        prompt_df = prompt_df[prompt_df["patient_id"].isin(feature_cases)].copy()

    if prompt_df.empty:
        raise ValueError("No prompt rows remained after filtering by feature_dir.")

    device = torch.device(args.device)
    if args.text_only:
        model, tokenize = load_conch_text_only_model(args, device)
    else:
        model, tokenize = load_conch_model(args, device)

    rows_written = []
    for _, row in prompt_df.sort_values("patient_id").iterrows():
        case_id = row["patient_id"]
        texts = [str(row[col]) if pd.notna(row[col]) else "" for col in PROMPT_COLUMNS]
        embeddings = encode_texts(model, tokenize, texts, device, normalize=args.normalize)
        if embeddings.ndim != 2 or embeddings.shape[0] != len(PROMPT_COLUMNS):
            raise RuntimeError(f"Unexpected embedding shape for {case_id}: {tuple(embeddings.shape)}")
        torch.save(embeddings, out_dir / f"{case_id}.pt")
        rows_written.append({
            "case_id": case_id,
            "shape": list(embeddings.shape),
            "path": str(out_dir / f"{case_id}.pt"),
        })

    pd.DataFrame(rows_written).to_csv(out_dir / "conch_prompt_embedding_manifest.csv", index=False)
    print(f"Saved {len(rows_written)} CONCH prompt embedding files to {out_dir}")
    print(f"Manifest: {out_dir / 'conch_prompt_embedding_manifest.csv'}")


if __name__ == "__main__":
    main()
