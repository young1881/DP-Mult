# Full NLP supplementary batch

The batch contains 198 fixed configurations (six epochs, seeds 0/1/2).
It extends the input-perturbation interface; it does not change the original CLI.

| Stage | Settings | Runs |
|---|---|---:|
| Core | SST-2/BERT, epsilon labels 100/500/1000/5000/10000/15000, density 0.001 | 57 |
| Task | AG News/BERT, epsilon 1000/15000, density 0.001 | 21 |
| Long text | IMDb/BERT, length 128, epsilon 1000/15000, density 0.001 | 21 |
| Architectures | SST-2 with DistilBERT, TextCNN and RoBERTa; two epsilon labels each | 63 |
| Density | SST-2/BERT, fixed/adaptive, density 0.01/0.1, epsilon 1000/15000 | 24 |
| Learning rate | Fixed/adaptive at density 0.1, epsilon 1000/15000, alternative lr=5e-6 | 12 |

All other sequence lengths are 64. Each primary model/data combination has
three clean runs and three mechanisms at each epsilon. Transformer rates are
2e-5 for all mechanisms; TextCNN uses 1e-3 for every mechanism. The alternative
learning rate is reported separately, not selected using evaluation accuracy.

## Protocol

The fixed preparation manifest specifies downloaded revisions and split indices.
Ten percent of official training data is a stratified validation set. No labelled
test examples enter training or radius estimation. Validation is measured each
epoch; the official evaluation split is evaluated only after the fixed sixth
epoch. SST-2 uses its labelled official validation split for that final evaluation.
Project each full padded embedding block to its training-derived radius, including
the clean reference. The zero block maps to the fixed first-axis pole. Report final accuracy, sample
standard deviation and completed seed count; do not merge partial groups into
three-seed conclusions.

All embeddings are frozen. BERT uses its encoder and pooler, DistilBERT its
six-layer transformer and first-token representation, RoBERTa its encoder and
first-token representation, and TextCNN a convolutional head on BERT embeddings.
The released object is the entire completed embedding block in every case.
Model comparisons include pretraining, pooling and optimization differences;
they do not isolate architecture as the sole causal factor.

The original multiplicative training operation and noise calibration are reused.
Adaptive evaluation caches CSR only until the next parameter change. The cache
is invalidated on training and checked against the parameter version; regression
tests compare outputs and gradients with the original implementation. Epsilon
values remain calibration labels, not a claimed guarantee for the joint training
trajectory.

## Running

Use the environment and offline assets produced by `scripts/prepare_nlp.py`:

```bash
export DPMULT_NLP_PREP="$PWD/results/nlp_preparation"
export DPMULT_NLP_BATCH="$PWD/results/nlp_full"
python scripts/prepare_nlp.py --output-dir "$DPMULT_NLP_PREP"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python scripts/nlp_batch.py --check-grid
python scripts/nlp_batch.py --validate
python scripts/nlp_batch.py
```

The preparation command pins model and dataset revisions and runs on CPU.
Check that prep_status.json reports ready before training. Use Linux and
CUDA for validation and training. Workers load the saved assets offline.

For single-GPU concurrency use `python scripts/nlp_sphere.py --jobs 3` in
place of the serial controller. Use `--benchmark` to time 1 to 4 concurrent
SST-2/BERT workers before choosing the number of jobs. Supply a separate
output directory. To reuse calibrated radii, copy the matching six training
JSONs into `radii/`. The optional `--original manifest.json` checks the grid.

The parallel controller limits 10% density to one worker and 1% density,
IMDb and TextCNN to two. It retries failures in isolation. Each configuration
has its own progress file and epoch checkpoint. Successful runs keep final
metrics. Seed-0 clean and epsilon-1000 runs outside the density and learning
rate studies retain final weights. The ZIP excludes model and optimizer
weights. Use `summary.csv` and `aggregate.csv` for final-epoch accuracy.
