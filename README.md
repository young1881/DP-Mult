# DP-Mult

**Differentially Private Outsourced Neural Network Training via Multiplicative Perturbation**

DP-Mult perturbs normalized inputs inside a trusted CPU enclave with a single secret dense Gaussian matrix $W = I_p + C$ and sends only $Y = \tilde{X}W$ to an unmodified GPU for training and inference. This repository provides the perturbation mechanisms, privacy calibration, vision and padding-free language training pipelines, offline reconstruction evaluations, archived three-seed experimental tables, and figure-generation scripts accompanying the paper. The experiments simulate the enclave boundary in one process. Raw inputs and the matrix can reside on the same device, and recovery checkpoints contain the matrix. Use this code for reproducibility on public benchmarks only; it provides no hardware isolation.

## Quick Verification & Paper Figures

Install the package (Python 3.10–3.12), validate all archived three-seed results across 84 settings (252 paired runs), and regenerate the paper figures and LaTeX table rows:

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
Validated 84 three-seed settings (252 paired runs): 82/84 beating all 3 baselines (34/36 vision, 48/48 text, 70/70 five strongest), 54/54 ResNet-18 wins, 246/252 per-seed wins.
```

![ResNet-18 and ViT-B/16 accuracy across privacy budgets](figures/vision_accuracy.png)

![AG News and IMDb text accuracy across privacy budgets](figures/text_accuracy.png)

![Learning trajectories and per-seed paired gains over Add-Gauss](figures/learning_and_gains.png)

## Methods and Calibration

All experiments operate on the same projected sphere ($\|\tilde{\mathbf{x}}\|_2 = s$, with rows of norm $\le 10^{-12}$ mapped to zero), comparing fixed dense `DP-Mult` against three independently resampled baselines and the sphere-projected `Clean` reference:

| Method | Perturbed release for row $\tilde{\mathbf{x}}$ | Across training steps |
| --- | --- | --- |
| `Clean` | $\mathbf{y} = \tilde{\mathbf{x}}$ | Sphere-projected baseline (no noise) |
| `Add-Gauss` | $\mathbf{y} = \tilde{\mathbf{x}} + \mathbf{z},\; \mathbf{z} \sim \mathcal{N}(0, \tilde{\sigma}^2 I_p)$ | Primary control; fresh noise on every forward pass |
| `Laplace` | $\mathbf{y} = \tilde{\mathbf{x}} + \mathbf{z},\; z_j \overset{\text{i.i.d.}}{\sim} \text{Lap}(0, b)$ | Pure-$\varepsilon$ whole-vector Laplace ($\Delta_1 = 2\sqrt{p}\,s$); fresh each pass |
| `DL-LDP` | $\ell_\infty$-rescaled piecewise mechanism + radius restoration | Adapts Peng et al. (2026) to arbitrary-range normalized inputs; fresh each pass with training input dropout $0.5$ |
| `DP-Mult` | $\mathbf{y} = \tilde{\mathbf{x}}(I_p + C),\; C_{k,j} \overset{\text{i.i.d.}}{\sim} \mathcal{N}(0, \sigma^2)$ | Single secret dense matrix $W = I_p + C$ drawn once and reused |

- **Calibration** ([dpmult/privacy.py](dpmult/privacy.py)):
  - `Add-Gauss` and `DP-Mult` use the analytic Gaussian mechanism (Balle & Wang, ICML 2018) at $(\varepsilon, \delta = 10^{-5})$ and $\Delta_2 = 2s$, matching the single-record marginal noise law on nonzero projected rows ($\tilde{\sigma} = \sigma s$).
  - `Laplace` uses pure $\varepsilon$ ($\delta = 0$) with scale $b = 2\sqrt{p}\,s / \varepsilon$ from the sphere $\ell_1$ sensitivity bound.
  - `DL-LDP` rescales each record by its $\ell_\infty$ norm into $[-1, 1]^p$, applies the coordinate-wise piecewise mechanism (Wang et al., ICDE 2019) with per-coordinate budget calibrated via exact $p$-fold composition to $(\varepsilon, 10^{-5})$, restores radius $s$, and applies training-time input dropout ($0.5$, disabled at evaluation).
- **Budget reporting**: The paper reports metric-style unit-distance budgets $\varepsilon_\chi = \varepsilon / (2s)$ as a common reporting axis across mechanisms (with text inputs normalized to unit root mean square per record). CLI flags take the diameter budget `--epsilon` matching `results_paper/calibration_audit.csv`.
- **Scope**: Because the four perturbation mechanisms differ in noise distribution, sensitivity norm, $\delta$, and resampling cadence, equal $\varepsilon_\chi$ values do not imply equal noise variance or equivalent full-training privacy. The shared-release theorem assumes conditional Gaussian residuals with matching isotropic covariance. Calibration alone does not establish these assumptions. Single-record marginal equivalence holds only between `DP-Mult` and `Add-Gauss`, and only caching one release under fixed preprocessing (EuroSAT, no-augmentation CIFAR-10, and both text front ends) is post-processing (Algorithm 1).

## Reproducing Experiments

Full training runs use FP32 on CUDA GPUs (TF32 disabled); CPU execution is supported for unit tests and smoke runs. Datasets (CIFAR-10/100, EuroSAT, AG News, IMDb) and pretrained backbones (`timm` ViT-B/16, Hugging Face BERT-Tiny / BERT-Mini / BERT-base) download automatically on first run.

### Inputs and splits

Vision runs use the recorded training norms in [PAPER_RADII](dpmult/vision/loop.py). The original ViT seed 0 runs used rounded radii. Laplace and DL-LDP use the full-precision replication radii for every seed. The ViT checkpoint is `vit_base_patch16_224.augreg_in21k_ft_in1k`. Use `--radius-value` to override the training norm.

For text, the implementation projects to unit length, perturbs the record and multiplies the release by $\sqrt{p}$ before classification. This is the same scale change for all methods. The reporting radius is $s=\sqrt{p}$ and the reported budget is $\varepsilon_\chi=\varepsilon/(2\sqrt{p})$. The `release_*` fields describe the internal unit-length convention. For Tiny-12 at `--epsilon 1000`, the two budget values are 12.76 and 500, respectively. Noise parameters are recorded in release coordinates. Laplace always records zero delta. Clean has no privacy budget.

Text preprocessing verifies dataset contents and row order before applying [the original split indices](dpmult/language/splits). These files contain only integer indices. Window tasks exclude short and forbidden-token prefixes, test matches, and conflicting labels, keep one record per remaining prefix, and reserve 4,096 public windows before stratified validation sampling. Full-document runs retain the original 90/10 split and official test sets. `ag_tiny12` / `ag_cnn12` and `imdb_tiny24` / `imdb_cnn24` share the matrix draw per budget and seed.

| Input | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| AG News, 12 tokens (`ag_tiny12`, `ag_mini12`, `ag_cnn12`) | 101,368 | 11,264 | 7,600 |
| IMDb, 24 tokens (`imdb_tiny24`, `imdb_mini24`, `imdb_cnn24`) | 18,574 | 2,064 | 24,989 |
| AG News, full document (`ag_dan`) | 108,000 | 12,000 | 7,600 |
| IMDb, full document (`imdb_dan`) | 22,500 | 2,500 | 25,000 |

Text recovery evaluates the 7,590 distinct AG News test windows. Unpaired releases and known pairs come from disjoint training subsets; public inputs come from the separate 4,096-window reserve.

### Single Runs (`train.py`)

```bash
# Vision: CIFAR-10 / ResNet-18 (150 epochs, eps_chi ~= 7.9)
python train.py --dataset cifar10 --model resnet18 --method DP-Mult \
  --epsilon 1000 --delta 1e-5 --seed 0 --save-checkpoint

# Vision: EuroSAT / ImageNet-pretrained ViT-B/16 with Laplace baseline
python train.py --dataset eurosat --model vit_b16 --method Laplace \
  --epsilon 1000 --seed 0

# Language: AG News / Tiny-12 no-padding window front end (6 epochs, eps_chi ~= 12.76)
python train.py --text-task ag_tiny12 --method DP-Mult \
  --epsilon 1000 --delta 1e-5 --seed 0 --save-checkpoint

# Language: IMDb / Mini-24 (p = 6,144) or CNN-24 (p = 3,072) or DAN (p = 768)
python train.py --text-task imdb_mini24 --method DL-LDP \
  --epsilon 1000 --delta 1e-5 --seed 0
```

### Full Three-Seed Suites

Preview the complete shared-range run grids without starting training:

```bash
python scripts/run_vision_suite.py --dry-run
python scripts/run_text_suite.py --dry-run
```

| Suite | Coverage | Paper Reference |
| --- | --- | --- |
| [scripts/run_vision_suite.py](scripts/run_vision_suite.py) | 36 main settings (CIFAR-10, CIFAR-100, EuroSAT × ResNet-18, ViT-B/16 × 6 shared budgets × 4 perturbed methods + Clean) + 2 no-augmentation CIFAR-10 controls, 3 seeds each (465 runs) | §6.2, Figs. 2–3 |
| [scripts/run_text_suite.py](scripts/run_text_suite.py) | 48 padding-free settings (AG News Tiny-12/Mini-12/CNN-12/DAN & IMDb Tiny-24/Mini-24/CNN-24/DAN × 6 shared budgets × 4 perturbed methods + Clean), 3 seeds each (600 runs) | §6.3, Figs. 3 & 5 |
| [scripts/reconstruct_vision.py](scripts/reconstruct_vision.py) | CIFAR-10 offline recovery at $\varepsilon_\chi = 7.9$: raw release, whitening (10% shrinkage), Gaussian OT + 300-step SWD, ridge ($k \in \{32,128,512,2048\}$), SSIM & independent ResNet-18 accuracy | §6.4, Fig. 6 |
| [scripts/reconstruct_text.py](scripts/reconstruct_text.py) | AG News Tiny-12 exact 12-token recovery (7,590 distinct windows): 4 tested direct-decoding budgets ($\varepsilon_\chi \in \{1.28, 6.38, 12.76, 63.79\}$), plus whitening, 1,536-d Gaussian OT, and ridge ($k \in \{32,128,512,1024\}$) at $\varepsilon_\chi = 12.76$ | §6.4, Table 1 |
| [plotting/plot_noise_examples.py](plotting/plot_noise_examples.py) | Qualitative CIFAR-10 and CIFAR-100 dense release grids at approximate ResNet-18 reference budgets | §6.2, Fig. 4 |

Remove `--dry-run` to train. Resume works at run boundaries. The current protocol identifier is `shared-84-v1`. Earlier outputs do not count as completed jobs. Use a fresh output directory to preserve them. Multiply final-epoch accuracy fractions by 100 to compare with archived percentages.

### Reconstruction and Examples

```bash
python scripts/reconstruct_vision.py --check-grid
python scripts/reconstruct_text.py --check-grid
python plotting/plot_noise_examples.py --datasets cifar10 cifar100
```

After training the corresponding suite, omit `--check-grid` to evaluate its final checkpoints. The qualitative script illustrates the mechanism with fresh examples. Archived CSVs reproduce the numerical tables without retraining. Fresh training results can vary with hardware and library versions.

## Repository Layout

```text
dpmult/
  privacy.py              Analytic Gaussian, Laplace, DL-LDP composition calibration & eps_chi helpers
  obfuscators.py          Clean, Add-Gauss, Laplace, DL-LDP, and fixed dense DP-Mult (W = I_p + C)
  utils.py, metrics.py    Seeding, L2 sphere projection, JSON I/O, distortion & accuracy helpers
  cache.py                Disk cache for dataset mean L2 norm
  vision/                 CIFAR-10/100 & EuroSAT loaders, ResNet-18 & ViT-B/16, FP32 training loop
  language/               Padding-free AG News & IMDb front ends (8 tasks), BERT/TextCNN/DAN, loop
  attacks/                Whitening, Gaussian OT, sliced Wasserstein, ridge, SSIM, exact token decoding
train.py                  Unified single-run CLI for vision and language tasks
scripts/                  Result verifier, three-seed vision/text launchers, image & text recovery runners
plotting/                 Paper figure/table generator and qualitative noise visualizer
results_paper/            Archived per-seed CSV tables and calibration audit (84 settings, 252 runs)
figures/                  Preview PNGs rendered from results_paper/
tests/                    CPU-runnable pytest suite
```

## License

Released under the [MIT License](LICENSE). Third-party datasets and pretrained checkpoints remain subject to their respective licenses.
