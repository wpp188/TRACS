"""Run the feature-based TRACS and matched baseline experiments."""

import argparse
import csv
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
PROFILES = json.loads((ROOT / "configs/folds.json").read_text(encoding="utf-8"))


def historical_folds(cohort, cases):
    profile = PROFILES[cohort]
    ids = sorted(cases)
    digest = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
    if digest != profile["cohort_sha256"]:
        raise ValueError("Cohort membership differs from the archived run. "
                         "Check the cohort, duplicate IDs and missing cases.")
    assignment = profile["held_out_by_sorted_position"]
    if len(assignment) != len(ids) or set(assignment) - set("01234-"):
        raise ValueError("Invalid assignment in configs/folds.json")
    for i in range(5):
        train, held = [], []
        for case, slot in zip(ids, assignment):
            (held if slot == str(i) else train).append(case)
        yield train, held


def training_args(model):
    common = ["--wsi_feature_dim", "2560", "--num_patches", "2048",
              "--max_epochs", "20", "--batch_size", "1", "--k", "5",
              "--lr", "0.0005", "--opt", "radam", "--reg", "0.001"]
    if model == "E2":
        return common + ["--modality", "survpgc_f", "--bag_loss", "nll_surv"]
    return common + [
        "--modality", "trifusionlite", "--bag_loss", "nll_tri_aux_surv",
        "--fusionlite_pooling", "--lambda_wsi", "0.2", "--lambda_clinic", "0.2",
        "--lambda_gene", "0.02", "--trimodal_disable_gene_gate",
        "--trimodal_gene_residual_fusion", "--trimodal_gene_residual_init", "0.05",
        "--trimodal_gene_residual_max", "0.3", "--trimodal_dual_path_fusion",
        "--trimodal_dual_path_init", "0.05", "--trimodal_dual_path_max", "0.3",
    ]


def smoke_test():
    import torch
    from unittest.mock import patch
    from utils.process_args import _process_args
    from utils.core_utils import _init_model

    torch.manual_seed(1)
    for name, expected in (("B0", 1590435), ("E2", 1248068)):
        with patch.object(sys, "argv", ["main.py"] + training_args(name)):
            args = _process_args()
        with TemporaryDirectory() as path, torch.no_grad():
            args.results_dir = path
            model = _init_model(args).eval()
            device = next(model.parameters()).device
            n = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logits = model(x_path=torch.randn(1, 16, 2560, device=device),
                           x_clinic=torch.randn(1, 6, 512, device=device),
                           x_omic=torch.randn(1, 4, 768, device=device),
                           return_attn=False, bag_loss=args.bag_loss)
            if n != expected or logits.shape != (1, 4) or not torch.isfinite(logits).all():
                raise RuntimeError(f"{name}: check dimensions, parameters and logits")
            print(f"{name}: {n} trainable parameters, four finite logits on {device}")


def read_table(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = set(fields).difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} lacks columns {sorted(missing)}")
        return list(reader)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Forward passes on synthetic data")
    parser.add_argument("--cohort", choices=PROFILES)
    parser.add_argument("--model", choices=["B0", "E2"], default="B0")
    parser.add_argument("--seed", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--train", action="store_true", help="Start training after preflight")
    opts = parser.parse_args()
    if opts.smoke:
        if opts.train or opts.cohort:
            parser.error("--smoke runs separately from cohort checks and training")
        return smoke_test()
    if not opts.cohort:
        parser.error("specify --cohort or --smoke")

    study = f"tcga_{opts.cohort}_virchow2_available"
    data = opts.data.resolve() / opts.cohort
    labels = data / "metadata.csv"
    rows = read_table(labels, ["case_id", "slide_id", "survival_months",
                               "censorship", "oncotree_code"])
    cases = [r["case_id"] for r in rows]
    folds = list(historical_folds(opts.cohort, cases))
    clinical = data / "clinical.csv"
    records = read_table(clinical, ["case_id", "stage", "subtype", "grade"])
    if len(records) != len(cases) or {r["case_id"] for r in records} != set(cases):
        raise ValueError("Expected one matching clinical record per case.")
    with clinical.open(encoding="utf-8-sig") as f:
        if next(csv.reader(f))[0] == "case_id":
            raise ValueError("Include an index column before case_id in clinical.csv.")
    missing = []
    for row in rows:
        case, slide = row["case_id"], row["slide_id"]
        if slide[:12] != case or "/" in slide or "\\" in slide:
            raise ValueError("Expected a slide basename starting with the case ID.")
        for folder, key in (("wsi", slide.rstrip(".svs")), ("clinic", case), ("gene", case)):
            if not (data / folder / (key + ".pt")).is_file():
                missing.append(folder)
    if missing:
        raise ValueError(f"Missing feature counts: {dict((k, missing.count(k)) for k in set(missing))}")
    print(study, len(cases), "patients. Held-out counts:", [len(b) for _, b in folds])
    if not opts.train:
        print("Membership and file check passed. Add --train to fit models.")
        return

    output = opts.output.resolve() / opts.cohort / opts.model / f"seed{opts.seed}"
    output.mkdir(parents=True, exist_ok=False)
    # Keep the loader's relative paths private and avoid touching existing split files.
    with TemporaryDirectory() as tmp:
        workspace = Path(tmp)
        tables = workspace / "datasets_csv/clinical_data"
        tables.mkdir(parents=True)
        (tables / f"{study}_clinical.csv").write_bytes(clinical.read_bytes())
        splits = workspace / "splits/5foldcv" / study
        splits.mkdir(parents=True)
        for i, (train, held) in enumerate(folds):
            with (splits / f"splits_{i}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["train", "val", "test"])
                writer.writerows(zip_longest(train, held, held, fillvalue=""))
        cmd = [sys.executable, str(ROOT / "main.py"), "--study", study,
               "--data_root_dir", str(data / "wsi"), "--clinic_dir", str(data / "clinic"),
               "--gene_dir", str(data / "gene"), "--label_file", str(labels),
               "--seed", str(opts.seed), "--k_start", "0", "--k_end", "5",
               "--results_dir", str(output)] + training_args(opts.model)
        subprocess.run(cmd, cwd=workspace, check=True)


if __name__ == "__main__":
    main()
