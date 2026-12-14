# Numerical tables

All accuracy columns are percentages. `best_test_acc` is the highest evaluation accuracy observed over training. `final_test_acc` is the last epoch. For SST-2 the public GLUE validation set supplies labels. Peak accuracy is a descriptive statistic and can be optimistic when the evaluation set is inspected repeatedly.

## Seed 0

| CSV | Source | Rows |
| --- | --- | ---: |
| vision_resnet18.csv | CIFAR-10/100 sweeps plus the ImageNet-normalized EuroSAT replication | 113 |
| vision_vit_b16.csv | ViT-B/16 sweeps on three datasets | 123 |
| nlp_sst2.csv | BERT-base sweep at sequence length 64 | 50 |

The main plots read these three files. The vision sweep budgets are 100, 500, 1000, 1500, 2000, 2500, 3000 and 5000. The EuroSAT ResNet-18 replication covers the six budgets excluding 1500 and 2500. Compare backbones on shared budgets. The language budgets are 100, 500, 1000, 3000, 5000, 10000 and 15000. At 15000 the two multiplicative language variants used the first six epochs of a twelve-epoch schedule. The supplied native six-epoch run may differ.

## Three-seed visual studies

| CSV under `multiseed/` | Seeds | Rows |
| --- | --- | ---: |
| cifar10_resnet18.csv | Independent dense-matrix reruns, 0–2 | 57 |
| eurosat_resnet18.csv | 0–2, both densities | 93 |
| vit_b16.csv | Seed 0 from the sweep and new runs for seeds 1–2 | 279 |

The EuroSAT ResNet-18 and ViT seed-0 measurements in these files also appear in the single-seed tables. Do not concatenate the two collections as independent samples. Historical ViT weights and software versions could not be fully verified. Its descriptive sample deviation includes between-batch differences.

The six-budget comparison uses 10% and 100% density except for the CIFAR-10 ResNet-18 replication, which uses 100%. The Gaussian and clean controls are independent of density. An empty budget denotes the clean control. The statistics export uses zero for inapplicable budget and density fields. Standard deviations use the sample denominator n−1 and are in percentage points.

## Check the tables

```bash
python scripts/check_results.py --out results/seed_statistics.csv
```

For example, in the CIFAR-10 ResNet-18 replication at ε = 100, the three Add-Gauss final accuracies average 28.94%. The standard deviation is 0.36 percentage points. The checker validates consistency and coverage. Reproducing the measurements themselves requires training.
