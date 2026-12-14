# Optional comparisons

These scripts use CIFAR-10, the clean and Gaussian reference settings from the [vision batch](vision.md), and a CUDA device. Supply separate directories for each study.

## Whole-image calibration

```bash
export DPMULT_DATA_DIR="$PWD/data"
export BASELINE_VISION="$PWD/results/vision_multiseed"
export BASELINE_OUT="$PWD/results/image_budget"
python scripts/image_budget_comparison.py --trial
python scripts/image_budget_comparison.py
```

Check each saved protocol for the input range, calibration and number of releases. This runner compares Gaussian, Laplace and pixelwise DL-LDP perturbations under a whole-image budget. Its release frequency differs from training with fresh Gaussian noise at each forward pass.

## Auxiliary comparisons

The matched-variance Laplace study, pixelwise DL-LDP and the DP-Forward embedding comparison use distinct parameterizations. A matched variance or per-pixel parameter alone does not establish equal per-image privacy.

Prepare the [NLP assets](nlp_full_batch.md) first. Supply the original DP-Forward `dp_noise.py` from commit `6f97d3722975de36c26385d2e4b1163e02689ecc`. The adapter verifies the Git blob hash before loading two functions. The experiment applies those functions at the embedding boundary and does not reproduce the full upstream training system.

```bash
export BASELINE_OUT="$PWD/results/auxiliary"
export DPMULT_NLP_BATCH="$BASELINE_OUT"
export DPMULT_NLP_PREP="$PWD/results/nlp_preparation"
export BASELINE_NLP_PY="$(command -v python)"
export DP_FORWARD_SOURCE=/path/to/dp_noise.py
mkdir -p "$BASELINE_OUT"
python scripts/input_baselines.py
```

The second command block inherits `DPMULT_DATA_DIR` and `BASELINE_VISION` from the first. No upstream weights or source files are bundled.
