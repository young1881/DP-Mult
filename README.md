# DP-Mult: input-level differential privacy for outsourced training

Code and per-cell results for the paper's experiments. A trusted enclave holds
the raw input, releases a perturbed version of it, and an untrusted GPU trains
on that release alone. The paper compares four release mechanisms at equal
privacy; this repository contains all four, the calibration, the sweeps, and the
numbers behind every table and figure.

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
train.py              one run
sweep.py              a grid, resumable per cell
scripts/              the exact commands that produced the paper's numbers
plotting/             figure generators
results_paper/        per-cell results behind the tables and figures
tests/                unit tests (pytest)
```

## Mechanism names

The code uses the paper's names throughout. If you are comparing against an
earlier draft, this is the mapping. **All four mechanisms first project each
input row onto the L₂ sphere of radius s (paper eq.~1); the `x` in the formulas
below is the projected row.**

| Paper | CLI `--method` | Release |
|---|---|---|
| clean baseline | `no_noise` | `y = x` (no noise added) |
| Add-Gauss | `add_gauss` | `y = x + sigma * N(0, I)`, redrawn per forward pass |
| DP-Mult_0 | `static_mult` | `y = x W`, `W = I + mask * C` drawn once, never trained |
| DP-Mult (ours) | `dp_mult` | `y = x W`, the entries of `W` trained by the enclave |

Two properties hold for all of them and are load-bearing for the threat model:

- **Perturbation is applied at evaluation time as well as at training time.**
  The untrusted side never receives a cleaner object at inference than it saw
  during training. This is input privacy at inference, not only training-data
  privacy.
- **The multiplicative mechanisms have no train/eval branch.** `W` is drawn once
  and applied identically in both modes; `dp_mult` trains the values of `W`
  under a fixed mask, so the sparsity pattern never changes.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
pytest -q          # 82 tests, no GPU or dataset needed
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
| `scripts/reproduce_vision_resnet18.sh` | vision figure (top row) + table block | 3 datasets x 4 methods x 8 eps x {10%, 100%} = 123 runs, 150 epochs |
| `scripts/reproduce_vision_vit_b16.sh` | vision figure (bottom row) + table block | same grid, 20 epochs |
| `scripts/reproduce_nlp_sst2.sh` | language figure + table | 4 methods x 7 eps x {0.1%, 1%, 10%} = 50 runs, 6 epochs |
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
python train.py --dataset cifar10 --model resnet18 --method dp_mult \
    --epsilon 1000 --delta 1e-5 --sparsity 1.0 --epochs 150

python train.py --dataset sst2 --model bert_base --method dp_mult \
    --epsilon 10000 --delta 1e-5 --sparsity 0.001 --epochs 6 \
    --max-seq-length 64 --lr-backbone 5e-6
```

`--task` is inferred from `--dataset`. Options belonging to the other task are
rejected rather than ignored, so a typo cannot quietly change the run.

## Regenerating the figures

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

## Faithfulness notes

- **Single-shot accounting.** All budgets are stated for one release at
  worst-case sensitivity `Δ₂ = 2s`; see the paper's metric-DP discussion for
  why the ε values look numerically large.
- **Sparse masks are calibrated by `1/√ρ`.** A `(1-ρ)`-sparse `C` lowers
  per-column noise variance by `ρ`. The `1/√ρ` correction keeps every density
  on the same ε target; `tests/test_privacy.py` checks it.
- **Best-of-epoch accuracy.** The reported number is the maximum over the
  epoch curve, not final-epoch. Across 296 runs it averages 0.22 pp above
  final-epoch (max 3.1) and changes the winning mechanism in 2 of 55 cells.
- **One hyperparameter set per mechanism.** `dp_mult` uses a lower encoder
  rate (5e-6 vs 2e-5) in the language task because its `W` is also being
  optimized.
- **Single seed (0).** This also fixes the mask pattern and the one draw of
  `W₀` for the multiplicative mechanisms; treat low-budget margins and
  loose-budget orderings as indicative.
- **`no_noise` is not projected.** Doing so would distort the geometry and
  bias the clean reference the other rows are measured against.
- **Per-run artifacts.** Every cell writes `config.json`, `epoch_metrics.csv`,
  `final_metrics.json`, and `diagnostics.json`. The last carries the per-coord
  noise statistics and, for `dp_mult`, a normality test on the trained
  `C = W - I` together with the ε its observed std would have implied. That
  drift is reported, never used to relax the calibrated noise.
- **The `ε = 15000` multiplicative NLP cells are derived.** They are the
  best accuracy in the first 6 epochs of runs whose schedule was laid out
  over 12, so every language number uses one 6-epoch convention. A native
  6-epoch rerun may deviate more at that budget than elsewhere.

Numbers will not match to the last decimal: CUDA reductions are not
deterministic across hardware, and with a single seed per cell we observe
0.5-2 pp of run-to-run movement. The orderings the paper's claims rest on are
stable under that movement.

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
