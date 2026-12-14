#!/usr/bin/env bash
# Reproduces the paper's language sweep (SST-2 / BERT-base, noise at the
# frozen embedding-layer output): Figure "language utility curves" and the
# full numeric table.
#
# Accounting: delta = 1e-5, per-sentence Frobenius projection to s_F (average
# embedding norm, ~100.7 at seq_len=64), worst-case sensitivity
# Delta_2 = 2 * s_F (~201.4), single-shot analytic Gaussian.
#
# All methods train 6 epochs over the full grid (eps 100..15000); the
# per-method tuned encoder learning rates are
#   no_noise / add_gauss / static_mult : lr_backbone = 2e-5
#   dp_mult                            : lr_backbone = 5e-6
#                                        (its W is itself optimized)
# hence the two sweep invocations below. Each writes into its own
# ./results/nlp_sst2* experiment folder and is resumable per cell.
#
# NOTE on the eps=15000 multiplicative cells: the paper reports the best
# accuracy within the first 6 epochs of runs whose LR schedule was laid out
# over 12 epochs (see results_paper/ and the provenance package), so a rerun
# with this native 6-epoch schedule may deviate by a little more than the
# usual single-seed tolerance at that one budget.
#
# Cost estimate: 50 runs total; roughly 2.5 GPU-days on a single RTX
# 3090-class card (about 1h per run at batch 32, seq_len 64).
set -euo pipefail
cd "$(dirname "$0")/.."

COMMON=(
  --datasets sst2
  --models bert_base
  --epsilons 100 500 1000 3000 5000 10000 15000
  --delta 1e-5
  --sparsities 0.001 0.01 0.1
  --seeds 0
  --epochs 6
  --batch-size 32
  --max-seq-length 64
  --optimizer adamw --lr-obf 1e-3
  --weight-decay 0.01 --scheduler linear --warmup-ratio 0.1 --max-grad-norm 1.0
  --project-input
  --radius-mode avg_norm
  --out-dir ./results
)

# Clean baseline, additive reference, and DP-Mult at lr_backbone=2e-5.
python sweep.py "${COMMON[@]}" \
  --methods no_noise Add-Gauss DP-Mult \
  --lr-backbone 2e-5 \
  --experiment-name nlp_sst2_lr2e5 "$@"

# DP-Mult-Adapt at its tuned lr_backbone=5e-6.
python sweep.py "${COMMON[@]}" \
  --methods DP-Mult-Adapt \
  --lr-backbone 5e-6 \
  --experiment-name nlp_sst2_dpmult_lr5e6 "$@"
