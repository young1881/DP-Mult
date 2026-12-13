#!/usr/bin/env bash
# Reproduces the paper's vision sweep for ResNet-18 trained from scratch:
# the top row of the vision utility figure and the ResNet-18 block of the main
# results table.
#
# Release: the input image itself. Channel normalization, then projection onto
# the sphere of radius s (avg_norm: the mean L2 norm of the normalized training
# images, about 63.1 on CIFAR-10 and 65.3 on CIFAR-100), p = 3072.
# Accounting: delta = 1e-5, worst-case sensitivity Delta_2 = 2s, single-shot
# analytic Gaussian. Every density is calibrated to the same target.
#
# Datasets download themselves from the official torchvision sources on first
# use (CIFAR-10 ~170MB, CIFAR-100 ~170MB, EuroSAT ~90MB). EuroSAT ships as one
# labelled folder, so it is split 80/20 with a fixed seed.
#
# Cost estimate: 123 runs at 150 epochs; roughly 10 GPU-days on a single
# RTX 3090-class card. The sweep is resumable per cell -- re-run the same
# command after an interruption and finished cells are skipped.
set -euo pipefail
cd "$(dirname "$0")/.."

python sweep.py \
  --datasets cifar10 cifar100 eurosat \
  --models resnet18 \
  --methods no_noise Add-Gauss DP-Mult DP-Mult-Adapt \
  --epsilons 100 500 1000 1500 2000 2500 3000 5000 \
  --delta 1e-5 \
  --sparsities 0.1 1.0 \
  --seeds 0 \
  --epochs 150 \
  --batch-size 128 \
  --optimizer sgd --scheduler cosine \
  --lr-cls 0.1 --momentum 0.9 --weight-decay 5e-4 \
  --warmup-epochs 5 \
  --lr-obf 1e-3 \
  --augment basic \
  --project-input \
  --radius-mode avg_norm \
  --download \
  --data-root ./data \
  --out-dir ./results \
  --experiment-name vision_resnet18 "$@"
