# Full NLP supplementary batch

The batch contains 198 fixed configurations (six epochs, seeds 0/1/2).
It extends the input-release interface; it does not change the original CLI.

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
The clean NLP reference is not clipped, matching the original code. Perturbed
variants clip to an average training-embedding norm. Report final accuracy, sample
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
export DPMULT_NLP_PREP=/path/to/nlp_preparation
export DPMULT_NLP_BATCH=/path/to/nlp_results
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
python scripts/nlp_batch.py --check-grid
python scripts/nlp_batch.py --validate
python scripts/nlp_batch.py
```

Use a detached service/session for the final command. The batch does not shut
down the rented instance when it exits. All training subprocesses use offline
model/data loading; no downloads are started by this command.

High-density cells are gated by a bounded actual training/evaluation probe.
Failed probes are retained as failures, not silently replaced by lower density
or smaller batches. Normal attempts have a two-hour limit; 10% density attempts
have a six-hour limit. At most two attempts are made. The batch stops after seven
days or before starting a new cell if disk space is below 5 GiB. These are safety
limits, not completion-time predictions; 10% density runtime must be measured.

`status.json` records batch state and failed cells; `current.json` is updated every
25 training batches. Each run keeps config, epoch metrics, final evaluation and
resource measurements. The current run's epoch-boundary checkpoint includes
model/optimizer/scheduler and Python/NumPy/Torch/DataLoader RNG states for retry.
Successful cells are skipped on restart. Source, environment, cached tokenization
and data revisions must stay unchanged for a meaningful resume.

Numeric results for every successful run are retained. To fit on the instance's
disk, final model weights are retained only for representative seed-0 clean and
epsilon-1000 runs outside the density/rate stages. Optimizer checkpoints for
successful runs are discarded. A single active checkpoint is reused for the next
run. `summary.csv`, `aggregate.csv` and checksum-addressed result ZIPs under
`downloads/` are refreshed after each cell. The archive excludes large model,
tokenization and optimizer files; only four rolling ZIP snapshots are retained.

Before interpreting IMDb as full long-document evaluation, inspect saved tokenizer
truncation statistics. Length-64/128/256 resource probes are supplementary checks,
not additional complete accuracy grids and not a new blockwise privacy mechanism.
