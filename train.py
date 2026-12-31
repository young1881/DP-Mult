#!/usr/bin/env python3
"""Unified single-run CLI for DP-Mult vision and language experiments.

Examples:
    # Vision: ResNet-18 on CIFAR-10 with fixed dense DP-Mult (eps_chi ~= 7.9)
    python train.py --dataset cifar10 --model resnet18 --method DP-Mult \
        --epsilon 1000 --delta 1e-5 --seed 0

    # Vision: ImageNet-pretrained ViT-B/16 on EuroSAT
    python train.py --dataset eurosat --model vit_b16 --method DP-Mult \
        --epsilon 1000 --delta 1e-5 --seed 0

    # Language: AG News Tiny-12 no-padding window front end (eps_chi ~= 12.76)
    python train.py --text-task ag_tiny12 --method DP-Mult \
        --epsilon 1000 --delta 1e-5 --seed 0

    # Language: IMDb full-document DAN (eps_chi ~= 18.04)
    python train.py --text-task imdb_dan --method DP-Mult \
        --epsilon 1000 --delta 1e-5 --seed 0
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from dpmult.language.models import TEXT_TASKS
from dpmult.obfuscators import PAPER_METHODS, canonicalize_method_name

VISION_DATASETS = ("cifar10", "cifar100", "eurosat")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "--dataset",
        choices=VISION_DATASETS,
        help="Vision dataset: cifar10 | cifar100 | eurosat",
    )
    target.add_argument(
        "--text-task",
        choices=sorted(TEXT_TASKS),
        help="No-padding text task: " + " | ".join(sorted(TEXT_TASKS)),
    )

    common = parser.add_argument_group("common")
    common.add_argument(
        "--method",
        required=True,
        type=canonicalize_method_name,
        choices=PAPER_METHODS,
        help="Clean | Add-Gauss | Laplace | DL-LDP | DP-Mult",
    )
    common.add_argument("--epsilon", type=float, default=None, help="Diameter budget epsilon")
    common.add_argument("--delta", type=float, default=1e-5)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--epochs", type=int, default=None)
    common.add_argument("--batch-size", type=int, default=None)
    common.add_argument("--device", default="cuda")
    common.add_argument("--out-dir", default=None)
    common.add_argument("--run-name", default=None)
    common.add_argument("--save-checkpoint", action="store_true")
    common.add_argument("--deterministic", action="store_true")

    vision = parser.add_argument_group("vision options")
    vision.add_argument("--model", choices=("resnet18", "vit_b16"), default="resnet18")
    vision.add_argument("--augment", choices=("auto", "basic", "none"), default="auto")
    vision.add_argument(
        "--normalize", choices=("auto", "cifar", "imagenet", "none"), default="auto"
    )
    vision.add_argument("--data-root", default="./data")
    vision.add_argument("--no-download", dest="download", action="store_false")
    vision.add_argument("--num-workers", type=int, default=None)
    vision.add_argument("--radius-value", type=float, default=None)
    vision.add_argument("--no-cache-releases", dest="cache_releases", action="store_false")
    vision.add_argument("--no-vit-pretrained", dest="vit_pretrained", action="store_false")
    vision.add_argument("--quiet", dest="progress", action="store_false")

    lang = parser.add_argument_group("text options")
    lang.add_argument("--lr", type=float, default=None)
    lang.add_argument("--local-files-only", action="store_true")

    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)

    if args.dataset is not None:
        from dpmult.vision.loop import run_experiment

        cfg: dict[str, Any] = {
            "dataset": args.dataset,
            "model": args.model,
            "method": args.method,
            "epsilon": args.epsilon,
            "delta": args.delta,
            "seed": args.seed,
            "augment": args.augment,
            "normalize": args.normalize,
            "data_root": args.data_root,
            "download": args.download,
            "num_workers": args.num_workers,
            "radius_value": args.radius_value,
            "cache_releases": args.cache_releases,
            "vit_pretrained": args.vit_pretrained,
            "progress": args.progress,
            "device": args.device,
            "save_checkpoint": args.save_checkpoint,
            "deterministic": args.deterministic,
        }
        if args.epochs is not None:
            cfg["epochs"] = args.epochs
        if args.batch_size is not None:
            cfg["batch_size"] = args.batch_size
        if args.out_dir is not None:
            cfg["out_dir"] = args.out_dir
        if args.run_name is not None:
            cfg["run_name"] = args.run_name
        result = run_experiment(cfg)
    else:
        from dpmult.language.loop import run_language_experiment

        cfg = {
            "task_name": args.text_task,
            "method": args.method,
            "epsilon": args.epsilon,
            "delta": args.delta,
            "seed": args.seed,
            "device": args.device,
            "save_checkpoint": args.save_checkpoint,
            "deterministic": args.deterministic,
            "local_files_only": args.local_files_only,
        }
        if args.epochs is not None:
            cfg["epochs"] = args.epochs
        if args.batch_size is not None:
            cfg["batch_size"] = args.batch_size
        if args.lr is not None:
            cfg["lr"] = args.lr
        if args.out_dir is not None:
            cfg["out_dir"] = args.out_dir
        if args.run_name is not None:
            cfg["run_name"] = args.run_name
        result = run_language_experiment(cfg)

    print(json.dumps(result["final_metrics"], indent=2))
    print(f"run_dir: {result['run_dir']}", file=sys.stderr)


if __name__ == "__main__":
    main()
