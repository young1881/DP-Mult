# Recovery evaluations

The evaluator simulates a release using frozen weights. Attack routines receive only the observations and auxiliary data defined below. A successful reconstruction measures leakage in that setting. Poor reconstruction does not establish a privacy guarantee.

## CIFAR-10

Prepare the [ResNet-18 batch](vision.md). The evaluation covers three mechanisms, six budgets and three seeds. The clean scoring classifier and DP-Mult-Adapt use epoch 150. DP-Mult keeps its initial W. Add-Gauss generates independent noise from the recorded scale.

| Attacker knowledge | Procedure |
| --- | --- |
| Release only | Direct reconstruction and an identity-matrix reference |
| Unpaired releases | Whitening using a public radius and an isotropy assumption, with 10% covariance shrinkage |
| Releases and independent public inputs | Gaussian transport and sliced Wasserstein distribution matching |
| Known pairs | Inverse ridge regression or forward matrix estimation followed by a pseudoinverse |
| Evaluator only | Solve with the true W as an oracle check |

For each seed, the training partition supplies disjoint pools of 10,000 public images, 16,384 observations and 4,096 known pairs. The unpaired budgets are 512, 2,048, 8,192 and 16,384 observations. Pair budgets are 32, 128, 512, 2,048 and 4,096. The inverse fit selects its regularizer using only the disclosed pairs. Covariance alone leaves a rotation ambiguity.

The 2,000 evaluation images come from the independent official test set. Each normalized 32×32 RGB image is projected to its training radius before release. Report normalized squared error and cosine similarity on that representation. Report PSNR and SSIM separately against its displayed image and the raw original, with values clipped to [0, 1] for display. A separately trained clean classifier scores recovered images. Matrix error and held-out release prediction error measure a different goal from recovering an individual image. The first eight fixed examples are saved for each attack.

```bash
export DPMULT_BATCH_DIR="$PWD/results/vision_multiseed"
export DPMULT_DATA_DIR="$PWD/data"
python scripts/recovery_batch.py --check-grid
args=(--vision "$DPMULT_BATCH_DIR" --data "$DPMULT_DATA_DIR" --out results/recovery/image)
python scripts/recovery_batch.py "${args[@]}" --pilot
python scripts/recovery_batch.py "${args[@]}"
python scripts/recovery_batch.py --summarize-only --out results/recovery/image
```

The 128-image pilot is excluded from aggregation. Each full run saves indices, protocol metadata, metrics and visual examples. Keep the vision checkpoints until the evaluation is complete.

## SST-2

Use the [supplementary language batch](nlp_full_batch.md). This exploratory evaluation uses BERT, seed 0, epoch 6, the projected clean control and three mechanisms at ε = 1000. The multiplicative density is 0.1%. The public vocabulary, embedding layer, attention mask, positions and token types are available. The attacker compares candidate embeddings after LayerNorm by cosine similarity.

The evaluation uses the 872 labelled validation sentences. Deduplicate tokenized training sequences and exclude sequences matching the evaluation set. Use disjoint pools of 4,096 unpaired observations and 4,096 known pairs. Compare direct decoding, coordinate-wise whitening and dual ridge regression with the same pair counts as the image study. Evaluate WordPiece top-1 and top-5 accuracy and exact agreement on the entire truncated sequence, excluding padding and special tokens. The single seed and budget limit the scope of the conclusions.

```bash
python scripts/text_recovery.py --batch "$DPMULT_NLP_BATCH" \
  --prep "$DPMULT_NLP_PREP" --out results/recovery/text
```

## Combined queue on Linux

Use this alternative when running both studies after language training. Set all four environment variables as above and in the language guide. Use a fresh output directory.

```bash
args=(--batch "$DPMULT_NLP_BATCH" --prep "$DPMULT_NLP_PREP"
      --vision "$DPMULT_BATCH_DIR" --data "$DPMULT_DATA_DIR" --out results/followup)
python scripts/recovery_queue.py "${args[@]}" --prepare
python scripts/recovery_queue.py "${args[@]}"
```

CPU preflight requires vision configs and initialization hashes. It verifies regenerated fixed matrices and lists missing clean or adaptive checkpoints in `plan.json`. The queue checks all 198 six-epoch language results before starting the text evaluation. If checkpoints are missing, it can retrain those vision configurations. Distinguish regenerated models from archived weights. It then runs the image pilot and evaluation. Inspect `status.json` and both result directories since an error in the text stage still allows the image evaluation to proceed.
