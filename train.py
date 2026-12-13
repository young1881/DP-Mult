#!/usr/bin/env python3
"""Single-run entry point for both tasks.

    python train.py --dataset cifar10 --model resnet18 --method DP-Mult \
        --epsilon 1000 --delta 1e-5 --sparsity 1.0

    python train.py --dataset sst2 --model bert_base --method DP-Mult \
        --epsilon 10000 --delta 1e-5 --sparsity 0.001 --max-seq-length 64

The task is inferred from `--dataset` (cifar10/cifar100/eurosat -> vision,
sst2 -> language) and dispatched to the corresponding training loop. Options
that belong to the other task are rejected rather than silently ignored, so a
typo cannot quietly change what was run.

Any option left unset falls through to the task's own default (see
`dpmult.vision.loop.VISION_DEFAULTS` and
`dpmult.language.loop.LANGUAGE_TRAIN_DEFAULTS`), which is what keeps the two
tasks' differing defaults -- epochs, batch size, optimizer -- intact.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any

VISION_DATASETS = ("cifar10", "cifar100", "eurosat")
LANGUAGE_DATASETS = ("sst2",)

# Options that only exist for one task. Passing one of these with a dataset from
# the other task is an error.
VISION_ONLY = (
    "augment", "cond_max_dim", "cudnn_benchmark", "data_root",
    "distortion_batch_size", "download", "lr_cls", "lr_head", "min_lr",
    "momentum", "nesterov", "normalize", "save_checkpoint", "split_seed",
    "test_batch_size", "train_ratio", "vit_pretrained", "warmup_epochs",
    "warmup_start_factor",
)
LANGUAGE_ONLY = (
    "dropout", "eval_batch_size", "max_grad_norm", "max_seq_length",
    "tokenizer_model", "warmup_ratio",
)


class _Unset:
    """Sentinel for "the user did not pass this option"."""

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<unset>"


UNSET = _Unset()


def infer_task(dataset: str) -> str:
    key = dataset.strip().lower().replace("-", "").replace("_", "")
    if key in VISION_DATASETS:
        return "vision"
    if key in LANGUAGE_DATASETS:
        return "language"
    supported = ", ".join(VISION_DATASETS + LANGUAGE_DATASETS)
    raise ValueError(f"Unknown dataset '{dataset}'. Supported: {supported}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    common = p.add_argument_group("common")
    common.add_argument("--dataset", required=True,
                        help="cifar10 | cifar100 | eurosat | sst2")
    common.add_argument("--model", default=UNSET,
                        help="resnet18 | vit_b16 (vision); bert_base (language)")
    common.add_argument("--method", required=True,
                        help="DP-Mult (static_mult) | DP-Mult-Adapt (dp_mult) | Add-Gauss | no_noise")
    common.add_argument("--task", choices=("vision", "language"), default=UNSET,
                        help="normally inferred from --dataset")
    common.add_argument("--epsilon", type=float, default=UNSET)
    common.add_argument("--delta", type=float, default=UNSET)
    common.add_argument("--sparsity", type=float, default=UNSET,
                        help="mask density rho in (0, 1]; ignored by add_gauss")
    common.add_argument("--seed", type=int, default=UNSET)
    common.add_argument("--epochs", type=int, default=UNSET)
    common.add_argument("--batch-size", type=int, default=UNSET)
    common.add_argument("--num-workers", type=int, default=UNSET)
    common.add_argument("--optimizer", default=UNSET)
    common.add_argument("--scheduler", default=UNSET)
    common.add_argument("--lr-backbone", type=float, default=UNSET)
    common.add_argument("--lr-obf", type=float, default=UNSET,
                        help="step size for the enclave-side update of W")
    common.add_argument("--weight-decay", type=float, default=UNSET)
    common.add_argument("--weight-decay-obf", type=float, default=UNSET)
    common.add_argument("--label-smoothing", type=float, default=UNSET)
    common.add_argument("--radius-mode", default=UNSET,
                        help="avg_norm | sqrt_dim | manual")
    common.add_argument("--radius-value", type=float, default=UNSET)
    common.add_argument("--privacy-radius-s", type=float, default=UNSET)
    common.add_argument("--project-input", dest="project_input",
                        action="store_true", default=UNSET)
    common.add_argument("--no-project-input", dest="project_input",
                        action="store_false")
    common.add_argument("--out-dir", default=UNSET)
    common.add_argument("--run-name", default=UNSET)
    common.add_argument("--device", default=UNSET)
    common.add_argument("--amp", action="store_true", default=UNSET)
    common.add_argument("--deterministic", action="store_true", default=UNSET)
    common.add_argument("--no-diagnostics", dest="diagnostics",
                        action="store_false", default=UNSET)
    common.add_argument("--no-cache", dest="use_cache",
                        action="store_false", default=UNSET)
    common.add_argument("--cache-dir", default=UNSET)
    common.add_argument("--distortion-samples", type=int, default=UNSET)
    common.add_argument("--quiet", dest="progress", action="store_false",
                        default=UNSET)

    vision = p.add_argument_group("vision only")
    vision.add_argument("--augment", default=UNSET, help="none | basic | randaugment")
    vision.add_argument("--normalize", default=UNSET, help="none | cifar | imagenet")
    vision.add_argument("--data-root", default=UNSET)
    vision.add_argument("--download", action="store_true", default=UNSET)
    vision.add_argument("--test-batch-size", type=int, default=UNSET)
    vision.add_argument("--train-ratio", type=float, default=UNSET,
                        help="EuroSAT train fraction (it ships unsplit)")
    vision.add_argument("--split-seed", type=int, default=UNSET)
    vision.add_argument("--lr-head", type=float, default=UNSET,
                        help="ViT-B/16 classifier head rate")
    vision.add_argument("--lr-cls", type=float, default=UNSET)
    vision.add_argument("--momentum", type=float, default=UNSET)
    vision.add_argument("--nesterov", action="store_true", default=UNSET)
    vision.add_argument("--min-lr", type=float, default=UNSET)
    vision.add_argument("--warmup-epochs", type=int, default=UNSET)
    vision.add_argument("--warmup-start-factor", type=float, default=UNSET)
    vision.add_argument("--no-vit-pretrained", dest="vit_pretrained",
                        action="store_false", default=UNSET)
    vision.add_argument("--save-checkpoint", action="store_true", default=UNSET)
    vision.add_argument("--cudnn-benchmark", action="store_true", default=UNSET)
    vision.add_argument("--cond-max-dim", type=int, default=UNSET)
    vision.add_argument("--distortion-batch-size", type=int, default=UNSET)

    language = p.add_argument_group("language only")
    language.add_argument("--max-seq-length", type=int, default=UNSET)
    language.add_argument("--tokenizer-model", default=UNSET)
    language.add_argument("--eval-batch-size", type=int, default=UNSET)
    language.add_argument("--warmup-ratio", type=float, default=UNSET)
    language.add_argument("--max-grad-norm", type=float, default=UNSET)
    language.add_argument("--dropout", type=float, default=UNSET)

    return p


def config_from_args(args: argparse.Namespace) -> tuple[str, dict[str, Any]]:
    """Drop unset options, infer the task, and reject cross-task options."""
    provided = {k: v for k, v in vars(args).items() if not isinstance(v, _Unset)}

    task = provided.pop("task", None) or infer_task(provided["dataset"])

    forbidden = LANGUAGE_ONLY if task == "vision" else VISION_ONLY
    offenders = sorted(k for k in provided if k in forbidden)
    if offenders:
        flags = ", ".join("--" + k.replace("_", "-") for k in offenders)
        raise SystemExit(
            f"error: {flags} {'is' if len(offenders) == 1 else 'are'} not a "
            f"{task}-task option (dataset '{provided['dataset']}' selects the "
            f"{task} task)."
        )

    if "model" not in provided:
        provided["model"] = "resnet18" if task == "vision" else "bert_base"

    return task, provided


def main() -> None:
    args = build_parser().parse_args()
    task, config = config_from_args(args)

    if task == "vision":
        from dpmult.vision.loop import run_experiment
    else:
        from dpmult.language.loop import run_experiment

    result = run_experiment(config)
    print(json.dumps(result["final_metrics"], indent=2))
    print(f"run_dir: {result['run_dir']}", file=sys.stderr)


if __name__ == "__main__":
    main()
