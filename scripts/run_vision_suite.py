#!/usr/bin/env python3
"""Reproducible launcher for all paper vision experiments (Section 6.2).

Covers:
- Main grid: 3 datasets (CIFAR-10, CIFAR-100, EuroSAT) x 2 models (ResNet-18,
  ViT-B/16) x 6 shared budgets (epsilon in {100, 500, 1000, 2000, 3000, 5000})
  x 4 perturbed methods (Add-Gauss, Laplace, DL-LDP, DP-Mult) x 3 seeds + Clean.
- Fixed-view control: CIFAR-10 / ResNet-18 without random crops or flips
  (augment=none) at epsilon in {1000, 5000} for Add-Gauss and DP-Mult x 3 seeds
  + Clean baseline.

Use ``--dry-run`` to inspect the exact run list without GPU or dataset downloads.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VISION_DATASETS = ("cifar10", "cifar100", "eurosat")
VISION_MODELS = ("resnet18", "vit_b16")
VISION_EPSILONS = (100, 500, 1000, 2000, 3000, 5000)
PERTURBED_METHODS = ("Add-Gauss", "Laplace", "DL-LDP", "DP-Mult")
NOAUG_EPSILONS = (1000, 5000)
SEEDS = (0, 1, 2)


def build_vision_grid(*, include_noaug: bool = True) -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for dataset in VISION_DATASETS:
        augment = "none" if dataset == "eurosat" else "basic"
        for model in VISION_MODELS:
            epochs = 20 if model == "vit_b16" else 150
            for seed in SEEDS:
                save_ckpt = dataset == "cifar10" and model == "resnet18"
                jobs.append(
                    {
                        "group": "main",
                        "dataset": dataset,
                        "model": model,
                        "method": "Clean",
                        "epsilon": None,
                        "seed": seed,
                        "epochs": epochs,
                        "augment": augment,
                        "save_checkpoint": save_ckpt,
                    }
                )
                for eps in VISION_EPSILONS:
                    for method in PERTURBED_METHODS:
                        jobs.append(
                            {
                                "group": "main",
                                "dataset": dataset,
                                "model": model,
                                "method": method,
                                "epsilon": eps,
                                "seed": seed,
                                "epochs": epochs,
                                "augment": augment,
                                "save_checkpoint": (
                                    save_ckpt and method == "DP-Mult" and eps == 1000
                                ),
                            }
                        )
    if include_noaug:
        for seed in SEEDS:
            jobs.append(
                {
                    "group": "noaug",
                    "dataset": "cifar10",
                    "model": "resnet18",
                    "method": "Clean",
                    "epsilon": None,
                    "seed": seed,
                    "epochs": 150,
                    "augment": "none",
                    "save_checkpoint": False,
                }
            )
            for eps in NOAUG_EPSILONS:
                for method in ("Add-Gauss", "DP-Mult"):
                    jobs.append(
                        {
                            "group": "noaug",
                            "dataset": "cifar10",
                            "model": "resnet18",
                            "method": method,
                            "epsilon": eps,
                            "seed": seed,
                            "epochs": 150,
                            "augment": "none",
                            "save_checkpoint": False,
                        }
                    )
    return jobs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "vision_suite")
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-noaug", action="store_true", help="Skip the CIFAR-10 no-aug control")
    parser.add_argument("--dry-run", action="store_true", help="Print the run plan and exit")
    args = parser.parse_args(argv)

    jobs = build_vision_grid(include_noaug=not args.no_noaug)
    if args.dry_run:
        print(json.dumps({"total_runs": len(jobs), "jobs": jobs}, indent=2))
        return

    from dpmult.utils import is_complete
    from dpmult.vision.loop import run_experiment

    for idx, job in enumerate(jobs, start=1):
        sub_dir = args.out_dir / job["group"]
        eps_tag = "clean" if job["epsilon"] is None else f"eps{job['epsilon']}"
        run_name = f"{job['dataset']}_{job['model']}_{job['method']}_{eps_tag}_seed{job['seed']}"
        run_dir = sub_dir / run_name
        if is_complete(run_dir, job):
            print(f"[{idx}/{len(jobs)}] skip completed {run_name}")
            continue
        print(f"[{idx}/{len(jobs)}] running {run_name}")
        run_experiment(
            {
                "dataset": job["dataset"],
                "model": job["model"],
                "method": job["method"],
                "epsilon": job["epsilon"],
                "delta": 1e-5,
                "seed": job["seed"],
                "epochs": job["epochs"],
                "augment": job["augment"],
                "save_checkpoint": job["save_checkpoint"],
                "data_root": args.data_root,
                "out_dir": str(sub_dir),
                "run_name": run_name,
                "device": args.device,
            }
        )


if __name__ == "__main__":
    main()
