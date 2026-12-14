# Vision replication

Run from the project root on Linux with CUDA. Use the single-seed shell scripts in the [README](../README.md) to download datasets, or provide the torchvision directory layout under `data/`. The supplementary runners expect local files.

| Input | ResNet-18 | ViT-B/16 |
| --- | --- | --- |
| CIFAR-10 and CIFAR-100 | Corresponding CIFAR channel statistics | ImageNet statistics |
| EuroSAT | ImageNet statistics | ImageNet statistics |

EuroSAT uses a seed-42 split with 21,600 training and 5,400 test images. For each dataset, flatten the normalized 32×32 RGB image, project the row to its training radius, then apply the mechanism. ViT resizes the released image to 224×224. The models differ in pretraining, optimization and, for CIFAR, normalization. Comparisons of perturbation mechanisms should hold the backbone fixed.

## CIFAR-10 with ResNet-18

```bash
export DPMULT_DATA_DIR="$PWD/data"
export DPMULT_BATCH_DIR="$PWD/results/vision_multiseed"
python scripts/vision_multiseed.py --check-grid
python scripts/vision_multiseed.py
```

The 57 cells include one clean baseline per seed and six budgets per mechanism. Keep `runs/*/checkpoint_final.pt` for recovery. The downloadable metrics ZIP excludes checkpoints. The runner writes epoch metrics, configuration, initialization hashes, final accuracy and a summary across seeds. A restarted run skips completed cells and retrains interrupted cells.

## EuroSAT with ResNet-18

Place the official RGB archive `EuroSAT.zip` in the directory indicated below. The preparation script checks its digest and saves resized pixels, split indices and training radius. Expect s ≈ 40.66593.

```bash
export DPMULT_EUROSAT_DIR="$PWD/results/eurosat"
python scripts/eurosat_prepare.py
python scripts/eurosat_batch.py
```

The 93-cell runner compares cached inputs against the normal preprocessing path before benchmarking one to four workers. It caches projected inputs, draws fresh Gaussian noise on each applicable pass and saves periodic checkpoints. The single-seed shell command uses the general training loop, so shuffle order and floating-point results may differ.

## ViT-B/16

```bash
export DPMULT_DATA_DIR="$PWD/data"
export VIT_BATCH_DIR="$PWD/results/vit_multiseed"
python scripts/vit_multiseed.py
```

The script uses `vit_base_patch16_224.augreg_in21k_ft_in1k` and runs 186 new cells for seeds 1 and 2 after small validation runs. It reads the shared six-budget subset of `results_paper/vision_vit_b16.csv` for seed 0. The [table guide](../results_paper/README.md) describes the limits of this comparison.
