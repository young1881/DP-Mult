# Archived Paper Results

This directory stores the exact per-seed numerical tables underlying the figures,
tables, and Section 6 of the paper. The main classification comparison evaluates
fixed dense `DP-Mult` ($W = I_p + C$) against three independently resampled
baselines (`Add-Gauss`, whole-vector `Laplace`, and `DL-LDP`) alongside the
sphere-projected `Clean` reference across 14 configurations and 6 shared
calibration settings (84 settings, 252 within-seed comparisons).

## Files

| File | Contents |
| --- | --- |
| `classification.csv` | 252 per-seed paired runs covering 84 model–dataset–budget settings (6 vision + 8 padding-free text configurations across 6 shared budgets, 3 seeds each): `Clean`, `Add-Gauss` (`add`), `Laplace` (`laplace_l1`), `DL-LDP` (`dlldp_adapt`), and fixed dense `DP-Mult` (`fixed`) final test accuracy (%). |
| `calibration_audit.csv` | Single-record calibration audit per run: diameter budget `epsilon`, reporting-scale radius `s`, diameter `2s`, unit-distance budget `epsilon_chi = epsilon / (2s)`, and release-space traceability columns (`release_*`). |
| `learning.csv` | Per-epoch trajectories at the representative calibration setting: test accuracy for CIFAR-10 / ResNet-18 ($\varepsilon_\chi = 7.9$) and EuroSAT / ResNet-18 ($\varepsilon_\chi = 12.3$), and validation accuracy for AG News / Tiny-12 ($\varepsilon_\chi = 12.76$). |
| `no_augmentation.csv` | CIFAR-10 / ResNet-18 control without random crops or horizontal flips (3 seeds at $\varepsilon_\chi = 7.9$ and $39.6$). |
| `vision_recovery.csv` | Offline CIFAR-10 image reconstruction metrics at $\varepsilon_\chi = 7.9$ across 3 seeds (mean SSIM against original RGB and independent clean-projected ResNet-18 accuracy over 2,000 test images). |
| `text_recovery.csv` | Offline AG News Tiny-12 exact 12-token window recovery counts out of 7,590 distinct test windows across 3 seeds: unpaired methods and known-pair ridge regression at $\varepsilon_\chi = 12.76$, plus direct cosine decoding across the four tested shared-range budgets ($\varepsilon_\chi \in \{1.28, 6.38, 12.76, 63.79\}$). |

## Verification

Run `python scripts/verify_results.py --out results/summary.csv` from the repository root.
The verifier checks task, seed, and budget grids, calibration identities, headline
win counts (82/84 settings beating all three baselines; 246/252 per-seed wins),
learning-curve coverage, fixed-view control gains, and recovery summaries.

Text task keys `ag12`, `mini`, `cnn`, `agfull`, `imdb24`, `imdbmini24`, `imdbcnn24`,
and `imdbfull` correspond to `ag_tiny12`, `ag_mini12`, `ag_cnn12`, `ag_dan`,
`imdb_tiny24`, `imdb_mini24`, `imdb_cnn24`, and `imdb_dan`. In trajectory and
control files, `static_mult`, `add_gauss`, and `no_noise` denote `DP-Mult`,
`Add-Gauss`, and `Clean`. Each classification row reuses the `Clean` baseline
for the same task and seed across budgets.


The shared diameter budgets are 100, 500, 1,000, 2,000, 3,000 and 5,000.
The classification and calibration files use the original Gaussian reference
radius as the common reporting axis. For ViT seed 0 the two additional baselines
use the higher-precision radius recorded for seed 1 of the same task.
The `dlldp_adapt` column is the range-adjusted DL-LDP baseline.
A setting win compares three-seed means. A seed win compares individual scores
at the same task, budget and seed. Both require a strict lead over all three
resampled baselines. Gains and their sample standard deviations use paired
differences against Add-Gauss.
