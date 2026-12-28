# DP-Mult

**Differentially Private Outsourced Neural Network Training via Multiplicative Perturbation**

DP-Mult perturbs normalized inputs inside a trusted CPU enclave with a single secret dense Gaussian matrix $W = I_p + C$ and sends only $Y = \tilde{X}W$ to an unmodified GPU for training and inference. This repository provides the perturbation mechanisms, single-release privacy calibration, vision and no-padding language training pipelines, offline reconstruction evaluations, archived experimental tables, and figure-generation scripts accompanying the paper. The experiments simulate the enclave boundary in one process. Raw inputs and the matrix can reside on the same device, and recovery checkpoints contain the matrix. Use this code for reproducibility on public benchmarks only. It provides no hardware isolation.

## Quick Verification & Paper Figures

Install the package (Python 3.10–3.12), validate all archived three-seed results, and regenerate the paper figures (Figures 2–3) and LaTeX table rows (Tables 1–2):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m pytest -q
python scripts/verify_results.py
python plotting/make_paper_figures.py --out-dir results/paper_figures
```

Expected output of `scripts/verify_results.py`:

```text
Validated 52 three-seed settings (156 paired runs): 50/52 positive mean gains, 54/54 ResNet-18 wins, 151/156 per-seed wins.
```

![ResNet-18 and ViT-B/16 accuracy across privacy budgets](figures/vision_accuracy.png)

![Learning trajectories and per-seed paired gains over Add-Gauss](figures/learning_and_gains.png)

## Methods and Calibration

All experiments compare three mechanisms on the same projected sphere ($\|\tilde{\mathbf{x}}\|_2 = s$, with rows of norm $\le 10^{-12}$ mapped to zero):

| Method | Perturbed release for row $\tilde{\mathbf{x}}$ | Across training steps |
| --- | --- | --- |
| `Clean` | $\mathbf{y} = \tilde{\mathbf{x}}$ | Sphere-projected baseline (no noise) |
| `Add-Gauss` | $\mathbf{y} = \tilde{\mathbf{x}} + \mathbf{z},\; \mathbf{z} \sim \mathcal{N}(0, \tilde{\sigma}^2 I_p)$ | Fresh independent noise drawn on every forward pass |
| `DP-Mult` | $\mathbf{y} = \tilde{\mathbf{x}}(I_p + C),\; C_{k,j} \overset{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2)$ | Single secret dense matrix $W = I_p + C$ drawn once and reused |

- **Calibration** ([dpmult/privacy.py](dpmult/privacy.py)): Each mechanism is calibrated for a single release at worst-case sphere diameter $\Delta_2 = 2s$ and $\delta = 10^{-5}$ via the analytic Gaussian mechanism (Balle & Wang, ICML 2018). For an isolated nonzero projected row, $\tilde{\sigma} = \sigma s$, so $\Delta_2 / \tilde{\sigma} = 2/\sigma$ is invariant to $s$ and $p$.
- **Budget reporting**: The paper reports unit-distance metric-style budgets $\varepsilon_\chi = \varepsilon / (2s)$ measured in the normalized input space before any classifier rescaling. CLI flags take the diameter budget `--epsilon` (matching `results_paper/calibration_audit.csv`), and every run logs both `epsilon` and `epsilon_chi`.
- **Scope**: The single-release theorem requires conditional Gaussian residuals with matching isotropic covariance for both candidates. Calibration alone does not establish those assumptions for shared releases or provide a composed multi-epoch guarantee. Zero rows fall outside the nonzero sphere calculation. Under deterministic preprocessing (EuroSAT, no-augmentation CIFAR-10, and both text front ends), `Clean` and `DP-Mult` cache one release per record (Algorithm 1).

## Reproducing Experiments

Full training runs use FP32 on CUDA GPUs (TF32 disabled); CPU execution is supported for unit tests and smoke runs. Datasets (CIFAR-10/100, EuroSAT, AG News, IMDb) and pretrained backbones (`timm` ViT-B/16, Hugging Face BERT-Tiny / BERT-Mini / BERT-base) download automatically on first run.

### Inputs and splits

Vision runs use the recorded training norms in [PAPER_RADII](dpmult/vision/loop.py), including the original ViT seed 0 rounding. The CIFAR-10 control uses the same radius as the main experiment. Use `--radius-value` to override it.

Text preprocessing verifies dataset contents and row order before applying [the original split indices](dpmult/language/splits). These files contain only integer indices. Window tasks exclude short and forbidden-token prefixes, test matches and conflicting labels, keep one record per remaining prefix, and reserve 4,096 public windows before stratified validation sampling. Full-document runs retain the original 90/10 split and official test sets, including train/test overlaps. Tiny-12 and CNN-12 share the matrix draw for each budget and seed.

| Input | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| AG News, 12 tokens | 101,368 | 11,264 | 7,600 |
| IMDb, 24 tokens | 18,574 | 2,064 | 24,989 |
| AG News, full | 108,000 | 12,000 | 7,600 |
| IMDb, full | 22,500 | 2,500 | 25,000 |

Recovery uses the first occurrence of each distinct AG News test window. Unpaired releases and known pairs come from disjoint training subsets. Public inputs come from the separate reserve.

### Single Runs (`train.py`)

```bash
# Vision: CIFAR-10 / ResNet-18 (150 epochs, eps_chi ~= 7.9)
python train.py --dataset cifar10 --model resnet18 --method DP-Mult \
  --epsilon 1000 --delta 1e-5 --seed 0 --save-checkpoint

# Vision: EuroSAT / ImageNet-pretrained ViT-B/16 (20 epochs, eps_chi ~= 12.3)
python train.py --dataset eurosat --model vit_b16 --method DP-Mult \
  --epsilon 1000 --delta 1e-5 --seed 0

# Language: AG News / Tiny-12 no-padding window front end (6 epochs, eps_chi = 500)
python train.py --text-task ag_tiny12 --method DP-Mult \
  --epsilon 1000 --delta 1e-5 --seed 0 --save-checkpoint

# Language: IMDb / full-document DAN (6 epochs, eps_chi = 500)
python train.py --text-task imdb_dan --method DP-Mult \
  --epsilon 1000 --delta 1e-5 --seed 0
```

### Full Three-Seed Suites

Preview the complete run grids without starting training:

```bash
python scripts/run_vision_suite.py --dry-run
python scripts/run_text_suite.py --dry-run
```

| Suite | Coverage | Paper Reference |
| --- | --- | --- |
| [scripts/run_vision_suite.py](scripts/run_vision_suite.py) | 36 main settings (CIFAR-10, CIFAR-100, EuroSAT × ResNet-18, ViT-B/16 × 6 budgets) + 2 no-augmentation CIFAR-10 controls, 3 seeds each | §6.2, Figs. 2–3 |
| [scripts/run_text_suite.py](scripts/run_text_suite.py) | 16 no-padding settings (AG News Tiny-12 across 6 budgets; Mini-12, CNN-12, DAN, IMDb Tiny-24, IMDb DAN across 2 budgets), 3 seeds each | §6.3, Fig. 3, Table 1 |
| [scripts/reconstruct_vision.py](scripts/reconstruct_vision.py) | CIFAR-10 offline recovery at $\varepsilon_\chi = 7.9$: raw release, whitening (10% shrinkage), Gaussian OT + 300-step SWD, ridge ($k \in \{32,128,512,2048\}$), SSIM & independent ResNet-18 accuracy | §6.4, Fig. 5 |
| [scripts/reconstruct_text.py](scripts/reconstruct_text.py) | AG News Tiny-12 exact 12-token recovery (7,590 distinct windows): direct decoding, whitening, 1,536-d Gaussian OT, ridge ($k \in \{32,128,512,1024\}$) | §6.4, Table 2 |
| [plotting/plot_noise_examples.py](plotting/plot_noise_examples.py) | Qualitative CIFAR-10 and CIFAR-100 dense release grids at approximate ResNet-18 reference budgets | §6.2, Figs. 4 & 6 |

The vision launcher schedules 249 runs and the text launcher schedules 114, including Clean baselines. Remove `--dry-run` to train. Resume works at run boundaries. The launcher checks the protocol, job settings, metrics, epoch log and required checkpoint files before skipping a job. Use a fresh output directory to preserve earlier outputs. Multiply final-epoch accuracy fractions by 100 to compare with archived percentages. Results can vary across hardware and library versions.

### Reconstruction and examples

```bash
python scripts/reconstruct_vision.py --check-grid
python scripts/reconstruct_text.py --check-grid
python plotting/plot_noise_examples.py --datasets cifar10 cifar100
```

After training the corresponding suite, omit `--check-grid` to evaluate its final checkpoints. The default inputs are `results/vision_suite/main` and `results/language_suite`. Image results include seed-zero grids in `results/vision_recovery/reconstruction` for Figure 5. The qualitative script creates new illustrations for Figures 4 and 6. The pixels can differ from the original figures.

## Repository Layout

```text
dpmult/
  privacy.py              Analytic Gaussian calibration and eps <-> eps_chi conversion
  obfuscators.py          Clean, Add-Gauss, and fixed dense DP-Mult (W = I_p + C)
  utils.py, metrics.py    Seeding, L2 sphere projection, JSON I/O, distortion & accuracy helpers
  cache.py                Disk cache for dataset mean L2 norm
  vision/                 CIFAR-10/100 & EuroSAT loaders, ResNet-18 & ViT-B/16, FP32 training loop
  language/               No-padding AG News & IMDb front ends, BERT/TextCNN/DAN backends, training loop
  attacks/                Whitening, Gaussian OT, sliced Wasserstein, ridge, SSIM, exact token decoding
train.py                  Unified single-run CLI for vision and language tasks
scripts/                  Result verifier, three-seed vision/text launchers, image & text recovery runners
plotting/                 Paper figure/table generator and qualitative noise visualizer
results_paper/            Archived per-seed CSV tables and calibration audit (see results_paper/README.md)
figures/                  Preview PNGs rendered from results_paper/
tests/                    CPU-runnable pytest suite
```

## License

Released under the [MIT License](LICENSE). Third-party datasets and pretrained checkpoints remain subject to their respective licenses.
