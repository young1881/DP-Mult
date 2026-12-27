# Archived Paper Results

This directory stores the exact per-seed numerical tables underlying Figures 2–3,
Figure 5, Tables 1–2, and Section 6 of the paper. Every run uses the fixed dense
`DP-Mult` matrix ($W = I_p + C$) compared against independently resampled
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

Run `python scripts/verify_results.py` from the repository root to validate every
calibration identity, seed count, paired difference, and summary table reported
in the paper.
