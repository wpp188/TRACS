import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[1]
FEATURE_DIR = ROOT / "data" / "tcga_brca"
SOURCE_METADATA = ROOT / "datasets_csv" / "yuanshi" / "metadata" / "tcga_brca.csv"
SOURCE_CLINICAL = ROOT / "datasets_csv" / "yuanshi" / "clinical_data" / "tcga_brca_clinical.csv"
SOURCE_PROMPTS = ROOT / "datasets_csv" / "yuanshi" / "prompt_generate" / "1_template" / "tcga_brca_clinical_prompt_1.csv"

STUDY = "tcga_brst_virchow2"
OUT_METADATA = ROOT / "datasets_csv" / "metadata" / f"{STUDY}_small.csv"
OUT_CLINICAL = ROOT / "datasets_csv" / "clinical_data" / f"{STUDY}_clinical.csv"
OUT_SPLIT_DIR = ROOT / "splits" / "5foldcv" / STUDY
OUT_CLINIC_EMB = ROOT / "data" / f"{STUDY}_clinic_hash512"
OUT_DIR = ROOT / "outputs" / f"{STUDY}_smoke"


PROMPT_COLUMNS = [
    "subtype_template",
    "age_template",
    "sex_template",
    "tumorstage_template",
    "stageedition_template",
    "race_template",
]


def stable_hash_embedding(text, dim=512):
    text = "" if pd.isna(text) else str(text)
    tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
    vec = np.zeros(dim, dtype=np.float32)
    if not tokens:
        return vec

    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], byteorder="little", signed=False) % dim
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vec[index] += sign

    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def make_prompt_embedding(row):
    vectors = [stable_hash_embedding(row[col]) for col in PROMPT_COLUMNS]
    return torch.tensor(np.stack(vectors, axis=0), dtype=torch.float32)


def write_split_csv(cases):
    OUT_SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    cases = list(cases)
    fold_size = max(1, len(cases) // 5)

    for fold in range(5):
        test_start = fold * fold_size
        test_end = test_start + fold_size
        if fold == 4:
            test_end = len(cases)

        test = cases[test_start:test_end]
        val_start = ((fold + 1) % 5) * fold_size
        val_end = val_start + fold_size
        if (fold + 1) % 5 == 4:
            val_end = len(cases)
        val = cases[val_start:val_end]
        train = [case for case in cases if case not in set(test + val)]

        split_df = pd.DataFrame({
            "train": pd.Series(train),
            "val": pd.Series(val),
            "test": pd.Series(test),
        })
        split_df.to_csv(OUT_SPLIT_DIR / f"splits_{fold}.csv")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_CLINIC_EMB.mkdir(parents=True, exist_ok=True)
    OUT_METADATA.parent.mkdir(parents=True, exist_ok=True)
    OUT_CLINICAL.parent.mkdir(parents=True, exist_ok=True)

    feature_files = sorted(FEATURE_DIR.glob("*.pt"))
    case_ids = [path.stem for path in feature_files]
    if not case_ids:
        raise FileNotFoundError(f"No .pt files found under {FEATURE_DIR}")

    metadata = pd.read_csv(SOURCE_METADATA)
    metadata_small = metadata[metadata["case_id"].isin(case_ids)].copy()
    missing_meta = sorted(set(case_ids) - set(metadata_small["case_id"]))
    if missing_meta:
        raise ValueError(f"Cases missing from source metadata: {missing_meta}")

    metadata_small["original_slide_id"] = metadata_small["slide_id"]
    metadata_small["slide_id"] = metadata_small["case_id"] + ".svs"
    metadata_small["feature_file"] = metadata_small["case_id"] + ".pt"
    metadata_small["site"] = metadata_small["case_id"].str.slice(5, 7)
    metadata_small["oncotree_code"] = metadata_small["oncotree_code"].fillna("BRCA")
    metadata_small = metadata_small.sort_values("case_id").reset_index(drop=True)
    metadata_small.to_csv(OUT_METADATA)

    clinical = pd.read_csv(SOURCE_CLINICAL)
    clinical_small = clinical[clinical["case_id"].isin(case_ids)].copy()
    missing_clinical = sorted(set(case_ids) - set(clinical_small["case_id"]))
    if missing_clinical:
        raise ValueError(f"Cases missing from source clinical CSV: {missing_clinical}")
    clinical_small = clinical_small.sort_values("case_id").reset_index(drop=True)
    clinical_small.to_csv(OUT_CLINICAL)

    prompts = pd.read_csv(SOURCE_PROMPTS)
    prompts_small = prompts[prompts["patient_id"].isin(case_ids)].copy()
    missing_prompts = sorted(set(case_ids) - set(prompts_small["patient_id"]))
    if missing_prompts:
        raise ValueError(f"Cases missing from source prompt CSV: {missing_prompts}")

    for _, row in prompts_small.iterrows():
        emb = make_prompt_embedding(row)
        torch.save(emb, OUT_CLINIC_EMB / f"{row['patient_id']}.pt")

    write_split_csv(metadata_small["case_id"].tolist())

    feature_summary = []
    for path in feature_files:
        obj = torch.load(path, map_location="cpu")
        features = obj["features"] if isinstance(obj, dict) else obj
        coords = obj.get("coords") if isinstance(obj, dict) else None
        feature_summary.append({
            "case_id": path.stem,
            "feature_file": str(path.relative_to(ROOT)),
            "patch_count": int(features.shape[0]),
            "feature_dim": int(features.shape[1]),
            "has_coords": coords is not None,
            "coords_shape": "" if coords is None else list(coords.shape),
        })

    feature_summary_df = pd.DataFrame(feature_summary).sort_values("case_id")
    feature_summary_df.to_csv(OUT_DIR / "feature_summary.csv", index=False)

    alignment = metadata_small[[
        "case_id",
        "slide_id",
        "original_slide_id",
        "feature_file",
        "survival_months",
        "censorship",
    ]].merge(
        feature_summary_df[["case_id", "patch_count", "feature_dim", "has_coords"]],
        on="case_id",
        how="left",
    )
    alignment.to_csv(OUT_DIR / "alignment_table.csv", index=False)

    summary = {
        "study": STUDY,
        "n_cases": len(case_ids),
        "metadata": str(OUT_METADATA.relative_to(ROOT)),
        "clinical_csv": str(OUT_CLINICAL.relative_to(ROOT)),
        "split_dir": str(OUT_SPLIT_DIR.relative_to(ROOT)),
        "clinic_embedding_dir": str(OUT_CLINIC_EMB.relative_to(ROOT)),
        "feature_dir": str(FEATURE_DIR.relative_to(ROOT)),
        "prompt_source": str(SOURCE_PROMPTS.relative_to(ROOT)),
        "feature_dim_values": sorted(feature_summary_df["feature_dim"].unique().tolist()),
        "patch_count_min": int(feature_summary_df["patch_count"].min()),
        "patch_count_max": int(feature_summary_df["patch_count"].max()),
    }
    with open(OUT_DIR / "prepare_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
