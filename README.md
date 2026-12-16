# DP-Mult

**Differentially Private Outsourced Neural Network Training via Multiplicative Perturbation**

DP-Mult is a multiplicative mechanism that applies a single secret random linear map to the normalized input of a vision classifier or to a complete block of frozen language embeddings. This repository contains the input perturbation mechanisms, training loops, reconstruction evaluations, plotting scripts, and numerical tables accompanying the paper. The experiments simulate the enclave-to-GPU boundary in software; they do not require TEE hardware or measure enclave runtime.

## Start with the results

From the repository root, run the following with Python 3.10–3.12. The first command needs only the standard library. It checks the experimental grids, budgets, radii, seed coverage and shared measurements, then writes a table of means and sample standard deviations.

```bash
python scripts/check_results.py --out results/seed_statistics.csv
```

Expected output ends with `Validated 143 three-seed groups`. The [table guide](results_paper/README.md) explains which measurements are shared and how to interpret peak and final accuracy. To regenerate the following plots, install the dependencies below and run `python plotting/plot_main_results.py --out-dir results/figures`.

![ResNet-18 and ViT-B/16 accuracy across three image datasets](figures/utility_curves_vision.png)

![SST-2 accuracy versus the Gaussian reference at three densities](figures/utility_curves_language.png)

## Methods and scope

Use the same labels in the CLI, output paths, CSV tables and plotting code.

| Method | Perturbed output for one normalized row x | Across training steps |
| --- | --- | --- |
| `Clean` | x | Sphere-projected baseline (no noise) |
| `Add-Gauss` | x + z | Fresh independent Gaussian noise per sample |
| `DP-Mult` | xW | Main mechanism: draw W = I + mask ⊙ C once and keep it fixed |
| `DP-Mult-Adapt` | xW | Exploratory variant: update nonzero entries of W under a fixed mask |

[Perturbation mechanisms](dpmult/obfuscators.py) · [Noise calibration](dpmult/privacy.py) · [Vision loop](dpmult/vision/loop.py) · [Language loop](dpmult/language/loop.py)

The classification protocols project each nonzero input onto a sphere of radius *s* estimated on training data. The CLI and plots use the raw budget ε. To report εχ, divide ε by the recorded sensitivity 2*s*. For example, ε = 1000 and *s* ≈ 63.08 give εχ ≈ 7.93. The flag `--sparsity` specifies the **retained density**. A value of 1 gives a dense matrix.

The calibration concerns a single release under the assumptions in the paper. Reuse of W, different augmentations, repeated releases and learned updates require separate analysis. Neither training accuracy nor resistance to a particular recovery procedure establishes privacy for a whole training trajectory. Labels and attention masks are outside the protected representation in the language experiments.

## Installation

Use Python 3.11 and a virtual environment. The test extra includes pytest. Training the full batches uses Linux and CUDA. Dataset and pretrained model downloads need network access on first use.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m pytest -q
```

The reference dependencies are in [pyproject.toml](pyproject.toml). For Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. CPU tests do not need external weights. A CUDA-only test skips when the device is unavailable.

## Reproduce an experiment

Preview the exact grids without starting training.

```bash
bash scripts/reproduce_vision_resnet18.sh --dry-run
bash scripts/reproduce_vision_vit_b16.sh --dry-run
bash scripts/reproduce_nlp_sst2.sh --dry-run
```

| Script | Single-seed configurations | Epochs |
| --- | ---: | ---: |
| [ResNet-18](scripts/reproduce_vision_resnet18.sh) | 82 CIFAR + 31 EuroSAT | 150 |
| [ViT-B/16](scripts/reproduce_vision_vit_b16.sh) | 123 | 20 |
| [SST-2 with BERT](scripts/reproduce_nlp_sst2.sh) | 29 + 21 | 6 |

Remove `--dry-run` to train. To run one configuration instead, use

```bash
python train.py --dataset cifar10 --model resnet18 --method DP-Mult \
  --epsilon 1000 --delta 1e-5 --sparsity 1 --epochs 150 --project-input --download
```

Sweeps keep a progress log under `results/<experiment>/`. Repeating a command retries failures and skips completed cells. Use a fresh output directory if changing preprocessing, optimizer settings or software versions. Raw training summaries store accuracy as a fraction. The released tables use percentages.

## Additional studies

| Study | How to run | Included here |
| --- | --- | --- |
| Three-seed vision | [Vision guide](docs/vision.md) | 429 rows, including shared seed-0 measurements |
| Six-epoch NLP across tasks, architectures, densities and learning rates | [NLP guide](docs/nlp_full_batch.md) | Preparation and training code for 198 configurations |
| Image and token recovery | [Recovery guide](docs/recovery_attacks.md) | Attack code, metrics and checkpoint requirements |
| Input perturbation baselines | [Baseline guide](docs/baselines.md) | Optional comparison scripts |

Large checkpoints, downloaded datasets and live training state are excluded. The supplemental NLP and recovery studies are provided as protocols and code. The single-seed SST-2 table cannot substitute for their results.

## Repository layout

```text
dpmult/          Core library: privacy calibration, perturbation mechanisms, vision & language loops, attacks
train.py         Single-run CLI entry point (CIFAR-10/100, EuroSAT, SST-2)
sweep.py         Resumable grid runner with per-cell progress logging
plotting/        Scripts to regenerate utility curves and qualitative noise examples
scripts/         Result validator, paper sweep launchers, multi-seed & recovery batch runners
results_paper/   Archived single-seed and three-seed CSV tables validated by scripts/check_results.py
docs/            Protocols for vision multi-seed, full NLP batch, recovery attacks, and baselines
tests/           Unit and regression tests (CPU-runnable via pytest)
```

## License

[MIT](LICENSE). Datasets and pretrained models remain subject to their respective licenses.
