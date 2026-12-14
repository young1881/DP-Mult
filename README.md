# DP-Mult: Differentially Private Outsourced Neural Network Training via Multiplicative Perturbation

Use **`--method DP-Mult`** to reproduce the main method. The release layer
multiplies each preprocessed record by the same secret matrix throughout
training and evaluation. The GPU trains the network on the released inputs.
The experiments simulate this boundary in software.

## Method names

| Paper and CLI | Stored method key | Operation |
|---|---|---|
| `DP-Mult` | `static_mult` | Draw W once and reuse it across records and epochs. |
| `Add-Gauss` | `add_gauss` | Draw fresh additive Gaussian noise per forward pass. |
| `no_noise` | `no_noise` | Clean control without noise. |
| `DP-Mult-Adapt` | `dp_mult` | Exploratory variant that learns W under a fixed mask. |

**Migration.** Older versions interpreted the hyphenated name `DP-Mult`
as the adaptive variant. For those runs, use `DP-Mult-Adapt` now.
The underscore keys still work in both `train.py` and `sweep.py`.
Existing CSV files, run directories and checkpoints retain their original keys.
In particular, `dp_mult` and `DP-Mult` select different methods.

The scripts accept the raw budget ε. The paper reports εχ = ε / (2s),
where s is the radius recorded for that run. For example, ε = 1000 and
s ≈ 63.08 give εχ ≈ 7.93. This conversion changes only the reporting units.

## What is here

```
dpmult/               the package
  privacy.py          noise calibration (analytic Gaussian, isotropic sigma_C)
  obfuscators.py      the four mechanisms
  utils.py            seeding, JSON I/O, row projection, run naming
  metrics.py          accuracy, relative distortion, matrix diagnostics
  cache.py            disk cache for dataset scans (a sweep pays once)
  vision/             CIFAR-10/100 + EuroSAT: data, models, training loop
  language/           SST-2 + BERT split at the embedding layer
  attacks/recovery.py paired inverse and forward fits, Y-only and unpaired recovery
train.py              one run
sweep.py              a grid, resumable per cell
scripts/              sweep and evaluation entry points
plotting/             figure generators
results_paper/        original single-seed sweep results
tests/                unit tests (pytest)
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
pytest -q
```

Datasets download themselves from their official sources on first use:
CIFAR-10/100 and EuroSAT via `torchvision`, SST-2 via HuggingFace `datasets`,
and the ViT-B/16 and BERT-base checkpoints via `timm` and `transformers`. No
mirror configuration is required.

The pins in `requirements.txt` are the versions this artifact was verified
against. The HuggingFace stack is the brittle part: `datasets` 2.14.0 needs
`pyarrow < 15` and `fsspec < 2023.12`, and loosening those tends to break
dataset loading at run time rather than at install time.

## Reproducing the paper

| Script | Produces | Grid |
|---|---|---|
| `scripts/reproduce_vision_resnet18.sh` | vision figure (top row) + table block | 3 datasets, 8 budgets, 2 matrix densities, 123 runs, 150 epochs |
| `scripts/reproduce_vision_vit_b16.sh` | vision figure (bottom row) + table block | same grid, 20 epochs |
| `scripts/reproduce_nlp_sst2.sh` | language figure + table | 7 budgets, 3 matrix densities, 50 runs, 6 epochs |
| `plotting/plot_main_results.py` | both figures from `results_paper/` | no training |
| `plotting/plot_noise_examples.py` | qualitative release figure | no training |

Each sweep appends finished cells to
`results/<experiment>/progress.jsonl` and rewrites
`results/<experiment>/summary.csv` after every cell, so an interrupted multi-day
run resumes where it stopped:

```bash
bash scripts/reproduce_vision_resnet18.sh              # start (or resume)
bash scripts/reproduce_vision_resnet18.sh --dry-run    # list cells, run nothing
bash scripts/reproduce_vision_resnet18.sh --no-resume  # ignore progress.jsonl
```

A single cell, without the sweep machinery:

```bash
python train.py --dataset cifar10 --model resnet18 --method DP-Mult \
    --epsilon 1000 --delta 1e-5 --sparsity 1.0 --epochs 150 --project-input --download

python train.py --dataset sst2 --model bert_base --method DP-Mult \
    --epsilon 10000 --delta 1e-5 --sparsity 0.001 --epochs 6 \
    --max-seq-length 64 --lr-backbone 2e-5 --project-input
```

`--task` is inferred from `--dataset`. Options belonging to the other task are
rejected rather than ignored, so a typo cannot quietly change the run.

## Plotting the original sweeps

These supplementary plots use raw ε and show both multiplicative variants.
The main paper focuses on DP-Mult and uses εχ.

```bash
python plotting/plot_main_results.py --out-dir ./figures
```

This reads `results_paper/*.csv` and nothing else -- there are no hardcoded
numbers in the plotting code, so re-exporting the CSVs after a fresh sweep is
enough to refresh the figures. LaTeX is used for the fonts when available and
falls back to mathtext otherwise; the fallback changes only the typeface.

## `results_paper/`

One row per (dataset, model, method, density, epsilon) cell, cleaned to the
columns a reader needs:

```
dataset, model, method, sparsity, epsilon, delta, epochs, seed,
radius_value, l2_sensitivity, best_test_acc, final_test_acc
```

- `vision_resnet18.csv`, `vision_vit_b16.csv` -- 123 rows each
- `nlp_sst2.csv` -- 50 rows

Accuracies are percentages. `radius_value` is the resolved projection radius s;
`l2_sensitivity` is the worst-case `2s` used for calibration. A sweep writes a
wider `summary.csv` that additionally carries the diagnostics columns and the
run directory; these files are that table reduced to the reported quantities.

## Interpreting the results

- The original 296 cells use seed 0 and report peak accuracy. The paired
  studies below compare final accuracy by seed. The original SST-2 runs at
  ε = 15000 used the first six epochs of a twelve-epoch schedule for the
  multiplicative variants. A native six-epoch run may differ.
- Project each normalized image or full embedding block to the training radius
  before release. Both EuroSAT backbones use ImageNet channel statistics.
- For a mask density ρ, the noise scale includes a factor of 1/√ρ.
  The paper's single-release analysis specifies the residual and covariance
  assumptions. New crops and fresh noise can create additional observations.
- Training outputs include configuration, epoch metrics and diagnostics.
  Matrix statistics describe the observed noise and do not certify privacy
  across successive releases.

## Supplementary experiment tools

For the 198-configuration offline NLP suite and evaluation protocol, see
[the full NLP batch guide](docs/nlp_full_batch.md). Inspect its grid with
`python scripts/nlp_batch.py --check-grid`; run its interface validation before
starting a long batch.

These tools are separate from the original reproduction commands and do not
change their training behavior. Runtime artifacts go under the ignored
`results/` directory; SSH credentials and machine-specific sync helpers are
not part of this repository.

### Six-budget, three-seed vision batch (Linux)

```bash
python scripts/vision_multiseed.py --check-grid
python scripts/vision_multiseed.py
```

The finite batch runs CIFAR-10 / ResNet-18 for 150 epochs at epsilon labels
100, 500, 1000, 2000, 3000, and 5000. Add-Gauss, static multiplicative, and
adaptive multiplicative methods use seeds 0, 1, and 2; each seed also has one
projected clean baseline. This makes 57 runs, with multiplicative density 1.0.
The principal metric is final-epoch accuracy. Best-test accuracy is retained
as a descriptive metric, not as an independently selected test result.

Defaults are `data/` and `results/vision_multiseed/` relative to the repository.
Set `DPMULT_DATA_DIR`, `DPMULT_BATCH_DIR`, or `DPMULT_SOURCE_DIR` to override
those locations. Run with the intended Python environment; the script does
not install packages. Preserve an environment snapshot with the results.

`status.json` and `current.json` expose batch and epoch progress.
`summary.csv` contains completed runs and `aggregate.csv` contains their
means and sample standard deviations, with the number of completed seeds
explicitly recorded. Each finished run refreshes a checksum-addressed ZIP
under `downloads/`; model checkpoints are excluded from this small archive.
Models are saved in each run directory every 25 epochs and at the final epoch.
The original best-epoch checkpoint is retained separately.

Restarting skips successful cells. Failed or interrupted cells restart at
epoch 1, with two attempts per invocation; this is not exact mid-epoch resume.
Each attempt has a one-hour limit, the batch has a 48-hour limit, and it stops
before starting a new cell when less than 4 GiB of disk space remains. The
controller uses a Linux file lock to prevent duplicate batch launches.
Prewarming the calibration cache is recommended for matched initialization;
initial classifier and transformation hashes are recorded for auditing.

### EuroSAT on ResNet-18

Place the official `EuroSAT.zip` in `$DPMULT_EUROSAT_DIR` (default
`results/eurosat`). Run `python scripts/eurosat_prepare.py` and then
`python scripts/eurosat_batch.py` on Linux with CUDA. The 93 runs share
the seed-42 split, ImageNet normalization and a training-derived radius.
The launcher benchmarks one to four concurrent workers.

### CIFAR-10 recovery attacks

The [recovery batch](scripts/recovery_batch.py) evaluates the frozen epoch-150
ResNet-18 checkpoints from the vision batch above. The [attack implementations](dpmult/attacks/recovery.py)
include Y-only whitening, Gaussian transport, distribution matching, and
known-pair regression. See the [protocol and metrics](docs/recovery_attacks.md)
for the split, threat models and fixed-radius projection.

```bash
# Inspect all 54 configurations on CPU.
python scripts/recovery_batch.py --check-grid
# Reduced CUDA trial, using the default vision batch paths.
python scripts/recovery_batch.py --vision results/vision_multiseed --data data --out results/recovery --pilot
# Full Linux/CUDA batch, including its own trial.
python scripts/recovery_batch.py --vision results/vision_multiseed --data data --out results/recovery
# Recompute statistics from extracted runs without checkpoints or CUDA.
python scripts/recovery_batch.py --summarize-only --out results/recovery
```

The 54 evaluations use three clean classifiers, 18 learned matrices,
18 fixed matrices and 18 Gaussian configurations. Keep the final weights.
The lightweight vision ZIP omits weights. For a CPU-only check of the
recovery methods, run `python -m pytest -q tests/test_recovery.py`.

For the 198-run parallel language study see [NLP setup](docs/nlp_full_batch.md).
The [follow-up queue](docs/recovery_attacks.md) evaluates SST-2 token
recovery and CIFAR-10 recovery after all language runs finish.

### CPU-only NLP asset preparation

Use a separate environment for this preparation stack if retaining the
original artifact's pinned dependencies:

```bash
pip install numpy==1.26.4 scipy==1.11.4 transformers==4.40.2 datasets==3.6.0 pyarrow==19.0.1 huggingface_hub==0.30.2 fsspec==2025.3.0
python scripts/prepare_nlp.py --output-dir ./results/nlp_preparation
```

The environment also needs a working PyTorch installation. The script hides
CUDA from its own process, downloads SST-2, AG News, and IMDb, and prepares
BERT-base, DistilBERT, and RoBERTa-base weights and tokenizers. It pins each
download to a repository revision, saves dataset label statistics, creates
stratified training/validation indices, verifies model loading on CPU, and
records SHA256 hashes and sampled token-length/truncation statistics.
Its state is recorded in `prep_status.json`; failed assets are reported
explicitly. No classification training is started.

SST-2's public test labels are unavailable: its official validation set is the
proposed held-out evaluation set, with model-selection data drawn separately
from the training split. AG News and IMDb retain their official test sets.
IMDb's unlabelled split is not used for supervised evaluation.

`dpmult.language.experimental_textcnn.ReleasedTextCNN` is an optional
convolutional head that accepts released `(batch, length, hidden_size)`
representations and a padding mask. Its CPU smoke check is:

```bash
python -m dpmult.language.experimental_textcnn
```

The TextCNN head and the additional datasets/Transformer families are **not
registered in the original training CLI**. Their frozen-embedding/release
boundaries still need explicit adapters and validation before formal sweeps.
DistilBERT reduces encoder depth but retains a 768-dimensional hidden state,
so it does not by itself shrink the flattened multiplicative matrix. Increasing
sequence length from 64 to 256 increases that matrix's number of positions
by 16 times; measure memory before scheduling long-text experiments.

## License

MIT, see `LICENSE`.
