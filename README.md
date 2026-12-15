# TRACS

TRACS is a trimodal model for cancer survival prediction. It combines a pathology
and clinical risk estimate with a genomic residual, then mixes this estimate
with a direct trimodal prediction. The gates constrain mixing coefficients.
The genomic residual itself can have either sign.

This release supports **downstream training from precomputed embeddings**.
The entry point covers TRACS (B0) and the input-matched adaptation of
SurvPGC_F (E2). The synthetic check requires no patient data.

## Installation and quick check

Use a dedicated Python 3.9 environment. The dependency list targets the
Windows environment used for the forward check (Python 3.9.25, PyTorch 2.1.2,
CUDA 11.8). Use a compatible NVIDIA driver. Run from the repository root.

```bash
git clone https://github.com/wpp188/TRACS.git
cd TRACS
conda create -n tracs python=3.9 pip -y
conda activate tracs
python -m pip install -r requirements.txt
python reproduce.py --smoke
```

The check constructs both networks using the training argument parser.
Each should return four finite logits for one synthetic patient. B0 has
1,590,435 trainable parameters and E2 has 1,248,068. The check runs no
optimization and measures no predictive performance.

## Data access and preparation

Obtain diagnostic slides, clinical records and gene expression from the NCI
Genomic Data Commons projects [TCGA-BRCA](https://portal.gdc.cancer.gov/projects/TCGA-BRCA),
[TCGA-LIHC](https://portal.gdc.cancer.gov/projects/TCGA-LIHC),
[TCGA-COAD](https://portal.gdc.cancer.gov/projects/TCGA-COAD) and
[TCGA-READ](https://portal.gdc.cancer.gov/projects/TCGA-READ).
Clinical and survival records are also available through
[UCSC Xena](https://xenabrowser.net/datapages/). Follow the access and reuse
conditions for each source. Pool COAD and READ as COADREAD. Match all three
modalities and the overall survival endpoint by 12-character TCGA case ID.

The archived cohort depends on which feature files were available. The public
portals alone may yield a different set of cases. Exact reruns require the
same matched case lists, metadata and offline embeddings. This repository
does not distribute patient identifiers, patient records, feature tensors,
encoder weights or trained checkpoints. The cohort checksum verifies an
existing list and cannot reconstruct it. Contact the authors regarding the
availability of the matched inputs under applicable data-use terms.

Prepare a directory per cohort, using lowercase names `brca`, `lihc` or
`coadread`. For example, use this layout for LIHC.

```text
data/lihc/
  metadata.csv
  clinical.csv
  wsi/<slide basename without .svs>.pt
  clinic/<case_id>.pt
  gene/<case_id>.pt
```

- Keep one metadata row per case, in ascending case ID order. Include
  `case_id`, `slide_id` (the slide filename starting with the case ID),
  `oncotree_code`, `survival_months` and `censorship` (0 for death, 1 for
  right-censoring). Use the same slide or patient bag as in feature extraction.
- Include a leading row index in `clinical.csv`, followed by `case_id`,
  `stage`, `subtype` and `grade`. The loader reads column zero as the index.
  The clinical feature directory supplies the separately encoded prompts.
- Use trusted CPU float tensors saved with PyTorch. WSI features are
  [Virchow2](https://huggingface.co/paige-ai/Virchow2) patch embeddings
  of shape `[N, 2560]` (a dictionary with a `features` key also works).
  [CONCH](https://github.com/mahmoodlab/CONCH) clinical prompts have shape
  `[6, 512]`. [scFoundation](https://github.com/biomap-research/scFoundation)
  expression features have shape `[4, 768]`.
- See [the loader](datasets/dataset_survival.py), [prompt encoding](scripts/encode_brca_prompts_with_conch.py)
  and [expression preparation](scripts/prepare_scfoundation_bulk_inputs.py).
  The preprocessing and plotting scripts contain project-specific paths.
  Review these before use. Upstream encoders have separate environments and
  access requirements.

## Run the archived comparison

The default action checks cohort membership, table columns and feature file
existence. It does not load tensors or start training. To use a different
data root, add `--data /path/to/data` pointing to the parent of the cohort
directories. Use a short path on Windows.

```bash
python reproduce.py --cohort lihc
python reproduce.py --cohort lihc --model B0 --seed 1 --train
python reproduce.py --cohort lihc --model E2 --seed 1 --train
```

Repeat for each cohort and seeds 1, 2 and 3 for the paired comparison.
Use the same inputs and folds for each pair. The launcher refuses to
overwrite an existing run directory. Select a fresh root with `--output`
for additional runs.

| Cohort | Matched cases | Held-out cases by fold (0 through 4) | Unique held-out cases |
| --- | ---: | --- | ---: |
| BRCA | 1,029 | 207, 206, 206, 205, 205 | 1,029 |
| LIHC | 348 | 71, 69, 69, 70, 68 | 347 |
| COADREAD | 298 | 58, 71, 45, 69, 54 | 297 |

[Fold assignments](configs/folds.json) use one character per lexicographically
sorted case ID. Digits indicate the held-out fold. A hyphen denotes a case
retained in training across all folds. The SHA-256 digest covers the complete
sorted ID list joined by LF with no trailing newline. The launcher rebuilds
the paired fold files locally. Never apply these positions to a different
cohort. For a new cohort use [main.py](main.py) with your own patient splits
and check the paths in [general_utils.py](utils/general_utils.py).

Both models use 20 epochs per fold, batch size 1, RAdam, learning rate 0.0005,
weight decay 0.001 and up to 2,048 training patches. Evaluation uses the
available bag. B0 enables gated pooling and both fusion paths, disables the
global gene-conditioned gate and uses auxiliary weights 0.2, 0.2 and 0.02
for pathology, clinical and genomic inputs. Each fusion coefficient uses an
initialization setting of 0.05 and a maximum of 0.30. See
[the experiment options](reproduce.py) and [model](models/model_TriFusionLite.py).

## Outputs and evaluation scope

Look under `results/<cohort>/<model>/seed<seed>/<experiment>/` for
`experiment.txt`, checkpoints, predictions and `test_result.csv`.
Rows correspond to folds in order. Use `test_cindex`, `test_cindex_ipcw`,
`test_IBS` and `test_iauc` for the four metrics. Compute the mean and
sample standard deviation over the five folds for each seed. Higher values
are better for concordance and iAUC. Lower IBS is better. Keep patient-level
outputs private.

The historical protocol separates training patients from held-out patients
within each fold. Validation and test columns contain the **same held-out
cases**. The held-out C-index determines checkpoint selection before scoring
that checkpoint on the same fold. Time bins use the full cohort and survival
reference data for time-dependent metrics extend beyond the training fold.
These choices can make internal estimates optimistic. Repeated seeds reuse
the same folds. For independent performance estimation, select checkpoints
within each outer training set, fit time bins and reference distributions
there, and evaluate once on each untouched outer fold.
