import argparse
import json
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn


ROOT = Path(__file__).resolve().parents[1]
STUDY = "tcga_brst_virchow2"
FEATURE_DIR = ROOT / "data" / "tcga_brca"
CLINIC_DIR = ROOT / "data" / f"{STUDY}_clinic_hash512"
METADATA_CSV = ROOT / "datasets_csv" / "metadata" / f"{STUDY}_small.csv"
SPLIT_CSV = ROOT / "splits" / "5foldcv" / STUDY / "splits_0.csv"
OUT_DIR = ROOT / "outputs" / f"{STUDY}_smoke"
FIG_DIR = OUT_DIR / "figures"


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_feature(path):
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        return obj["features"].float(), obj.get("coords")
    return obj.float(), None


def stable_sample(features, max_patches, seed):
    if features.shape[0] <= max_patches:
        return features
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(features.shape[0], size=max_patches, replace=False))
    return features[torch.tensor(idx, dtype=torch.long)]


def make_bins(times, n_bins):
    quantiles = np.linspace(0, 1, n_bins + 1)
    bins = np.quantile(times, quantiles)
    if len(np.unique(bins)) < len(bins):
        bins = np.linspace(float(np.min(times)), float(np.max(times)), n_bins + 1)
    bins[0] = float(np.min(times)) - 1e-6
    bins[-1] = float(np.max(times)) + 1e-6
    return bins


def discretize(times, bins):
    labels = np.digitize(times, bins[1:-1], right=False)
    return labels.astype(np.int64)


def nll_surv_loss(logits, y, censorship):
    hazards = torch.sigmoid(logits)
    survival = torch.cumprod(1 - hazards, dim=1)

    y = y.long()
    censorship = censorship.float()
    batch_indices = torch.arange(logits.shape[0], device=logits.device)

    s_at_y = survival[batch_indices, y]
    h_at_y = hazards[batch_indices, y]
    s_before_y = torch.ones_like(s_at_y)
    has_previous = y > 0
    if has_previous.any():
        s_before_y[has_previous] = survival[batch_indices[has_previous], y[has_previous] - 1]

    uncensored_loss = -torch.log(s_before_y.clamp(min=1e-7)) - torch.log(h_at_y.clamp(min=1e-7))
    censored_loss = -torch.log(s_at_y.clamp(min=1e-7))
    loss = (1 - censorship) * uncensored_loss + censorship * censored_loss
    return loss.mean()


def risk_from_logits(logits):
    hazards = torch.sigmoid(logits)
    survival = torch.cumprod(1 - hazards, dim=1)
    return -torch.sum(survival, dim=1)


def concordance_index(times, events, risks):
    comparable = 0
    correct = 0.0
    n = len(times)
    for i in range(n):
        for j in range(n):
            if times[i] < times[j] and events[i] == 1:
                comparable += 1
                if risks[i] > risks[j]:
                    correct += 1
                elif risks[i] == risks[j]:
                    correct += 0.5
    if comparable == 0:
        return math.nan
    return correct / comparable


class MiniSurvPC(nn.Module):
    def __init__(self, wsi_dim=2560, clinic_dim=512, hidden_dim=256, n_bins=2):
        super().__init__()
        self.path_proj = nn.Sequential(
            nn.Linear(wsi_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.path_attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.clinic_proj = nn.Sequential(
            nn.Linear(clinic_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_bins),
        )

    def forward(self, patch_features, clinic_features, return_attention=False):
        patch_embed = self.path_proj(patch_features)
        attn_logits = self.path_attn(patch_embed).squeeze(-1)
        attn = torch.softmax(attn_logits, dim=0)
        path_repr = torch.sum(patch_embed * attn.unsqueeze(-1), dim=0)

        clinic_embed = self.clinic_proj(clinic_features)
        clinic_repr = clinic_embed.mean(dim=0)

        fused = torch.cat([path_repr, clinic_repr], dim=0)
        logits = self.classifier(fused).unsqueeze(0)
        if return_attention:
            return logits, attn
        return logits


def load_split():
    split = pd.read_csv(SPLIT_CSV)
    result = {}
    for key in ["train", "val", "test"]:
        result[key] = split[key].dropna().astype(str).tolist()
    return result


def load_dataset(max_patches, seed, n_bins):
    metadata = pd.read_csv(METADATA_CSV)
    metadata = metadata.sort_values("case_id").reset_index(drop=True)
    bins = make_bins(metadata["survival_months"].to_numpy(dtype=float), n_bins)
    metadata["disc_label"] = discretize(metadata["survival_months"].to_numpy(dtype=float), bins)

    data = {}
    for i, row in metadata.iterrows():
        case_id = row["case_id"]
        features, coords = load_feature(FEATURE_DIR / f"{case_id}.pt")
        sampled = stable_sample(features, max_patches=max_patches, seed=seed + i)
        clinic = torch.load(CLINIC_DIR / f"{case_id}.pt", map_location="cpu").float()
        data[case_id] = {
            "features": sampled,
            "clinic": clinic,
            "time": float(row["survival_months"]),
            "censorship": float(row["censorship"]),
            "event": float(1 - row["censorship"]),
            "label": int(row["disc_label"]),
        }
    return data, metadata, bins


def evaluate(model, data, cases):
    model.eval()
    losses = []
    risks = []
    times = []
    events = []
    rows = []
    with torch.no_grad():
        for case_id in cases:
            item = data[case_id]
            logits = model(item["features"], item["clinic"])
            y = torch.tensor([item["label"]])
            c = torch.tensor([item["censorship"]])
            loss = nll_surv_loss(logits, y, c)
            risk = float(risk_from_logits(logits).item())
            losses.append(float(loss.item()))
            risks.append(risk)
            times.append(item["time"])
            events.append(item["event"])
            rows.append({
                "case_id": case_id,
                "time": item["time"],
                "censorship": item["censorship"],
                "event": item["event"],
                "disc_label": item["label"],
                "risk": risk,
            })
    return np.mean(losses), concordance_index(times, events, risks), rows


def train(args):
    set_seed(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    data, metadata, bins = load_dataset(args.max_patches, args.seed, args.n_bins)
    split = load_split()
    model = MiniSurvPC(wsi_dim=args.wsi_dim, clinic_dim=512, hidden_dim=args.hidden_dim, n_bins=args.n_bins)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    log_rows = []
    for epoch in range(args.epochs):
        model.train()
        epoch_losses = []
        train_cases = list(split["train"])
        np.random.shuffle(train_cases)
        for case_id in train_cases:
            item = data[case_id]
            optimizer.zero_grad()
            logits = model(item["features"], item["clinic"])
            y = torch.tensor([item["label"]])
            c = torch.tensor([item["censorship"]])
            loss = nll_surv_loss(logits, y, c)
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.item()))

        train_loss, train_cindex, _ = evaluate(model, data, split["train"])
        val_loss, val_cindex, _ = evaluate(model, data, split["val"])
        log_rows.append({
            "epoch": epoch + 1,
            "mean_step_loss": float(np.mean(epoch_losses)),
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "train_cindex": train_cindex,
            "val_cindex": val_cindex,
        })
        print(log_rows[-1])

    train_loss, train_cindex, train_rows = evaluate(model, data, split["train"])
    val_loss, val_cindex, val_rows = evaluate(model, data, split["val"])
    test_loss, test_cindex, test_rows = evaluate(model, data, split["test"])
    all_rows = []
    for split_name, rows in [("train", train_rows), ("val", val_rows), ("test", test_rows)]:
        for row in rows:
            row["split"] = split_name
            all_rows.append(row)

    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(OUT_DIR / "training_log.csv", index=False)

    risk_df = pd.DataFrame(all_rows).sort_values("risk", ascending=False)
    risk_df.to_csv(OUT_DIR / "risk_scores.csv", index=False)

    torch.save(model.state_dict(), OUT_DIR / "mini_survpc_virchow2_smoke.pt")

    metrics = {
        "n_cases": len(data),
        "train_cases": split["train"],
        "val_cases": split["val"],
        "test_cases": split["test"],
        "n_bins": args.n_bins,
        "bins": [float(x) for x in bins],
        "max_patches": args.max_patches,
        "wsi_dim": args.wsi_dim,
        "hidden_dim": args.hidden_dim,
        "epochs": args.epochs,
        "train_loss": float(train_loss),
        "val_loss": float(val_loss),
        "test_loss": float(test_loss),
        "train_cindex": train_cindex,
        "val_cindex": val_cindex,
        "test_cindex": test_cindex,
        "note": "Tiny 15-case smoke test; clinical embeddings are deterministic hash vectors, not CONCH embeddings.",
    }
    with open(OUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    plot_training(log_df)
    plot_risk_scores(risk_df)
    plot_patch_counts(metadata)
    make_attention_map(model, risk_df.iloc[0]["case_id"], args)

    print(json.dumps(metrics, indent=2))


def plot_training(log_df):
    plt.figure(figsize=(7, 4.5))
    plt.plot(log_df["epoch"], log_df["train_loss"], marker="o", label="train")
    plt.plot(log_df["epoch"], log_df["val_loss"], marker="o", label="val")
    plt.xlabel("Epoch")
    plt.ylabel("NLL survival loss")
    plt.title("Smoke-test training curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "training_loss.png", dpi=220)
    plt.close()


def plot_risk_scores(risk_df):
    risk_df = risk_df.sort_values("risk", ascending=True)
    colors = risk_df["split"].map({"train": "#4C78A8", "val": "#F58518", "test": "#54A24B"}).tolist()
    markers = ["*" if event == 1 else "o" for event in risk_df["event"]]

    plt.figure(figsize=(8, 5))
    for i, (_, row) in enumerate(risk_df.iterrows()):
        plt.scatter(row["risk"], i, c=colors[i], marker=markers[i], s=70)
    plt.yticks(range(len(risk_df)), risk_df["case_id"])
    plt.xlabel("Predicted risk score")
    plt.title("Risk scores for 15 TCGA-BRCA Virchow2 cases")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "risk_scores.png", dpi=220)
    plt.close()


def plot_patch_counts(metadata):
    summary = pd.read_csv(OUT_DIR / "feature_summary.csv")
    summary = summary.sort_values("patch_count")
    plt.figure(figsize=(8, 5))
    plt.barh(summary["case_id"], summary["patch_count"], color="#4C78A8")
    plt.xlabel("Number of patches")
    plt.title("Virchow2 patch feature counts")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "patch_counts.png", dpi=220)
    plt.close()


def make_attention_map(model, case_id, args):
    features, coords = load_feature(FEATURE_DIR / f"{case_id}.pt")
    if coords is None:
        return
    if features.shape[0] > args.attn_max_patches:
        rng = np.random.default_rng(args.seed)
        idx = np.sort(rng.choice(features.shape[0], size=args.attn_max_patches, replace=False))
        features = features[torch.tensor(idx, dtype=torch.long)]
        coords = coords[torch.tensor(idx, dtype=torch.long)]

    clinic = torch.load(CLINIC_DIR / f"{case_id}.pt", map_location="cpu").float()
    model.eval()
    with torch.no_grad():
        _, attn = model(features.float(), clinic, return_attention=True)

    attn_np = attn.detach().cpu().numpy()
    coords_np = coords.detach().cpu().numpy()

    plt.figure(figsize=(6.2, 5.5))
    scatter = plt.scatter(
        coords_np[:, 0],
        -coords_np[:, 1],
        c=attn_np,
        s=4,
        cmap="magma",
        linewidths=0,
    )
    plt.colorbar(scatter, label="attention weight")
    plt.axis("equal")
    plt.axis("off")
    plt.title(f"Patch attention map: {case_id}")
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"attention_map_{case_id}.png", dpi=260)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--max_patches", type=int, default=512)
    parser.add_argument("--attn_max_patches", type=int, default=12000)
    parser.add_argument("--n_bins", type=int, default=2)
    parser.add_argument("--wsi_dim", type=int, default=2560)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
