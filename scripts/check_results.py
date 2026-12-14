"""Validate the released CSV grids and recompute seed statistics, using only Python."""

import argparse
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results_paper"
VISION = ("cifar10", "cifar100", "eurosat")
SIX = (100, 500, 1000, 2000, 3000, 5000)
TEXT = (100, 500, 1000, 3000, 5000, 10000, 15000)
TABLES = {
    "vision_resnet18.csv": ("resnet18", VISION),
    "vision_vit_b16.csv": ("vit_b16", VISION),
    "nlp_sst2.csv": ("bert_base", ("sst2",)),
    "multiseed/cifar10_resnet18.csv": ("resnet18", ("cifar10",)),
    "multiseed/eurosat_resnet18.csv": ("resnet18", ("eurosat",)),
    "multiseed/vit_b16.csv": ("vit_b16", VISION),
}


def grid(table):
    model, datasets = TABLES[table]
    multi = table.startswith("multiseed/")
    for dataset in datasets:
        densities = (0.1, 1.0)
        budgets = SIX
        if dataset == "sst2":
            budgets, densities = TEXT, (0.001, 0.01, 0.1)
        elif multi and dataset == "cifar10" and model == "resnet18":
            densities = (1.0,)
        elif not multi and (model == "vit_b16" or dataset != "eurosat"):
            budgets = (*SIX, 1500, 2500)
        for seed in range(3 if multi else 1):
            yield dataset, model, "Clean", 0, 0, seed
            for eps in budgets:
                yield dataset, model, "Add-Gauss", eps, 0, seed
                for name in ("DP-Mult", "DP-Mult-Adapt"):
                    for density in densities:
                        yield dataset, model, name, eps, density, seed


def validate(root, table):
    expected = set(grid(table))
    data = {}
    with (root / table).open(encoding="utf-8-sig", newline="") as stream:
        for line, row in enumerate(csv.DictReader(stream), 2):
            location = f"{table}:{line}"
            eps = float(row["epsilon"] or 0)
            key = (
                row["dataset"],
                row["model"],
                row["method"],
                eps,
                float(row["sparsity"] or 0),
                int(row["seed"]),
            )
            if key not in expected:
                raise ValueError(f"{location} unexpected or duplicate cell {key}")
            expected.remove(key)
            peak, final = float(row["best_test_acc"]), float(row["final_test_acc"])
            radius = float(row["radius_value"])
            if not (0 <= final <= peak <= 100 and 0 < radius < math.inf):
                raise ValueError(f"{location} invalid accuracy or radius")
            epochs = {"vit_b16": 20, "resnet18": 150, "bert_base": 6}
            if int(row["epochs"]) != epochs[row["model"]]:
                raise ValueError(f"{location} unexpected epoch count")
            if row["dataset"] == "eurosat" and abs(radius - 40.665929) > 0.001:
                raise ValueError(f"{location} inconsistent EuroSAT radius")
            # Some tables round both s and 2s independently to four places.
            if eps and (
                float(row["delta"]) != 1e-5
                or not math.isclose(float(row["l2_sensitivity"]), 2 * radius, abs_tol=0.000151)
            ):
                raise ValueError(f"{location} calibration mismatch")
            data[key] = (peak, final)
    if expected:
        raise ValueError(f"{table} missing {len(expected)} cells, including {next(iter(expected))}")
    return data


def summarize(root):
    grouped = defaultdict(list)
    references = {}
    for table in TABLES:
        data = validate(root, table)
        print(f"{table}: {len(data)} cells")
        if not table.startswith("multiseed/"):
            references.update(data)
            continue
        for key, pair in data.items():
            if key[-1] == 0 and (key[0] == "eurosat" or key[1] == "vit_b16"):
                if references[key] != pair:
                    raise ValueError(f"Seed 0 differs between tables for {key}")
            grouped[key[:-1]].append(pair)
    for key, pairs in sorted(grouped.items()):
        peak, final = zip(*pairs)
        yield (
            *key,
            len(pairs),
            statistics.mean(peak),
            statistics.stdev(peak),
            statistics.mean(final),
            statistics.stdev(final),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = list(summarize(args.results_dir))
    print(f"Validated {len(rows)} three-seed groups")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(
                [
                    "dataset",
                    "model",
                    "method",
                    "epsilon",
                    "density",
                    "n",
                    "peak_mean_pct",
                    "peak_sd_pp",
                    "final_mean_pct",
                    "final_sd_pp",
                ]
            )
            writer.writerows(rows)
