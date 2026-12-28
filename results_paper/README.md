# Archived Paper Results

This directory stores the exact per-seed numerical tables underlying Figures 2–3,
Figure 5, Tables 1–2, and Section 6 of the paper. The classification experiments compare the fixed dense
`DP-Mult` matrix ($W = I_p + C$) with independently resampled
`Add-Gauss` and the sphere-projected `Clean` baseline on the same sphere.

## Files

| File | Contents |
| --- | --- |
| `classification.csv` | 156 per-seed paired runs covering 52 model–dataset–budget settings (36 vision + 16 text, 3 seeds each): `Clean`, `Add-Gauss` (`add`), and fixed dense `DP-Mult` (`fixed`) final test accuracy (%). |
| `calibration_audit.csv` | Exact single-record calibration audit per run: diameter budget `epsilon`, sphere radius `s`, diameter `2s`, and unit-distance budget `epsilon_chi = epsilon / (2s)`. |
| `learning.csv` | Per-epoch trajectories at the middle operating point ($\sigma \approx 0.049$): test accuracy for CIFAR-10 / ResNet-18 ($\varepsilon_\chi = 7.9$) and EuroSAT / ResNet-18 ($\varepsilon_\chi = 12.3$), and validation accuracy for AG News / BERT-Tiny ($\varepsilon_\chi = 500$). |
| `no_augmentation.csv` | CIFAR-10 / ResNet-18 control without random crops or horizontal flips (3 seeds at $\varepsilon_\chi = 7.9$ and $39.6$). |
| `vision_recovery.csv` | Offline CIFAR-10 image reconstruction metrics at $\varepsilon_\chi = 7.9$ across 3 seeds (mean SSIM against original RGB and independent clean-projected ResNet-18 accuracy over 2,000 test images). |
| `text_recovery.csv` | Offline AG News Tiny-12 exact 12-token window recovery counts out of 7,590 distinct test windows across 3 seeds (unpaired methods and known-pair ridge regression at $\varepsilon_\chi = 500$, plus direct cosine decoding across budgets). |

## Verification

Run `python scripts/verify_results.py --out results/summary.csv` from the repository root.
The verifier checks task, seed and budget grids, calibration identities, paired win
counts, learning-curve coverage, control gains and recovery summaries. The summary
uses within-seed differences and sample standard deviations. Verification does
not retrain models or establish that fresh runs will be numerically identical.

The text keys `ag12`, `mini`, `cnn`, `agfull`, `imdb24` and `imdbfull` correspond to
`ag_tiny12`, `ag_mini12`, `ag_cnn12`, `ag_dan`, `imdb_tiny24` and `imdb_dan`.
In trajectory and control files, `static_mult`, `add_gauss` and `no_noise` denote
DP-Mult, Add-Gauss and Clean. Each classification row reuses the Clean result
for the same task and seed across budgets.
