#!/usr/bin/env bash
# Reproduces the paper's vision sweep for the ImageNet-pretrained ViT-B/16:
# the bottom row of the vision utility figure and the ViT-B/16 block of the main
# results table.
#
# Same release and accounting as the ResNet-18 sweep: the projected input image
# at p = 3072, radius s = avg_norm, Delta_2 = 2s, delta = 1e-5, single-shot
# analytic Gaussian. The mechanism acts on the 32x32 tensor; the released image
# is then bilinearly resized to 224x224 for the ViT, so the perturbation is
# applied at the same dimension as in the ResNet-18 sweep.
#
# The backbone and the fresh classification head take different learning rates
# (3e-5 and 1e-3): a pretrained trunk needs a smaller step than a new head.
# 20 epochs suffice because the trunk is pretrained.
#
# The checkpoint comes from `timm` on first use (~350MB). timm renames its
# pretrained tags between releases, so the code tries several known names for
# ViT-B/16 before falling back to a wildcard match.
#
# Cost estimate: 123 runs at 20 epochs; roughly 5 GPU-days on a single
# RTX 3090-class card. Resumable per cell.
set -euo pipefail
cd "$(dirname "$0")/.."

python sweep.py \
  --datasets cifar10 cifar100 eurosat \
  --models vit_b16 \
  --methods no_noise Add-Gauss DP-Mult DP-Mult-Adapt \
  --epsilons 100 500 1000 1500 2000 2500 3000 5000 \
  --delta 1e-5 \
  --sparsities 0.1 1.0 \
  --seeds 0 \
  --epochs 20 \
  --batch-size 128 \
  --optimizer sgd --scheduler cosine \
  --lr-backbone 3e-5 --lr-head 1e-3 \
  --momentum 0.9 --weight-decay 5e-4 \
  --warmup-epochs 5 \
  --lr-obf 1e-3 \
  --augment basic \
  --project-input \
  --radius-mode avg_norm \
  --download \
  --data-root ./data \
  --out-dir ./results \
  --experiment-name vision_vit_b16 "$@"
