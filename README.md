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
earlier draft, this is the mapping:

| Paper | CLI `--method` | Release |
|---|---|---|
| clean baseline | `no_noise` | `y = x` (same projection, no noise) |
| Add-Gauss | `add_gauss` | `y = clip(x) + sigma * N(0, I)`, redrawn per forward pass |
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
pip install -r requirements.txt
pytest -q          # 80 tests, no GPU or dataset needed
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

| Script | Produces | Grid | Cost |
|---|---|---|---|
| `scripts/reproduce_vision_resnet18.sh` | vision figure (top row) + table block | 3 datasets x 4 methods x 8 eps x {10%, 100%} = 123 runs, 150 epochs | ~10 GPU-days |
| `scripts/reproduce_vision_vit_b16.sh` | vision figure (bottom row) + table block | same grid, 20 epochs | ~5 GPU-days |
| `scripts/reproduce_nlp_sst2.sh` | language figure + table | 4 methods x 7 eps x {0.1%, 1%, 10%} = 50 runs, 6 epochs | ~2.5 GPU-days |
| `plotting/plot_main_results.py` | both figures from `results_paper/` | no training | seconds |
| `plotting/plot_noise_examples.py` | qualitative release figure | no training | minutes |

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

- **Accounting is single-shot for every mechanism.** The multiplicative
  mechanisms draw `W` once and reuse it, so a per-step composition accountant
  would not describe them; applying one to the additive baseline alone would
  make the comparison unequal. Budgets are therefore stated for one release at
  worst-case sensitivity `Delta_2 = 2s`, which is why they are numerically
  large -- see the discussion of the metric-DP convention in the paper.
- **Sparse masks are calibrated up by `1/sqrt(rho)`.** A mask zeroes a
  `(1 - rho)` fraction of the entries of `C`, which lowers the per-column noise
  variance by that factor while leaving the signal untouched. Without the
  correction a sparse mask would be under-noised by `sqrt(rho)`; with it, every
  density meets the same target. `tests/test_privacy.py` checks this.
- **Reported accuracy is the maximum over the epoch curve**, with no validation
  split held out. Across the paper's 296 runs this exceeds final-epoch accuracy
  by 0.22 pp on average (at most 3.1) and leaves the best mechanism unchanged in
  53 of the 55 dataset-budget cells.
- **Hyperparameters are tuned once per mechanism, not per cell.** In the
  language task `dp_mult` uses a lower encoder rate (5e-6 against 2e-5) because
  its `W` is itself being optimized. The reported accuracies are therefore lower
  bounds.
- **All runs are single-seed** (seed 0), which for the multiplicative mechanisms
  also fixes the mask pattern and the one draw of `W_0`. Low-budget margins and
  the ordering of variants at loose budgets should be read as indicative.
- **`no_noise` is not clipped.** Clipping with no noise still distorts the
  geometry and would understate the clean reference the other rows are measured
  against.
- **Every run writes** `config.json` (the fully resolved configuration),
  `epoch_metrics.csv`, `final_metrics.json`, and `diagnostics.json`. The last
  contains the per-coordinate noise statistics and, for `dp_mult`, a normality
  test on the trained `C = W - I` together with the epsilon its observed
  standard deviation actually satisfies. That drift is reported, never used to
  relax the calibrated noise.
- **The `eps = 15000` multiplicative cells in `nlp_sst2.csv` are derived**: they
  are the best accuracy within the first 6 epochs of runs whose learning-rate
  schedule was laid out over 12, so that every reported language number uses one
  6-epoch convention. A rerun with the native 6-epoch schedule may deviate a
  little more at that budget than elsewhere.

Numbers will not match to the last decimal: CUDA reductions are not
deterministic across hardware, and with a single seed per cell we observe
0.5-2 pp of run-to-run movement. The orderings the paper's claims rest on are
stable under that movement.

## License

MIT, see `LICENSE`.
