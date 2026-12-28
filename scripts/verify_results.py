#!/usr/bin/env python3
"""Validate all archived paper tables in ``results_paper/`` against paper claims.

Checks:
- Exact single-record calibration identity eps_chi == epsilon / (2 * radius)
- Complete 3-seed coverage across all 52 classification settings (156 pairs)
- Headline counts: 50/52 positive mean gains, 54/54 ResNet-18 wins, 151/156 per-seed wins
- CIFAR-10 no-augmentation fixed-view control
- Offline CIFAR-10 image reconstruction and AG News 12-token text recovery summaries
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "results_paper"


def check(condition, label):
    if not condition:
        raise ValueError(f"Invalid paper data: {label}")


def close(actual, expected, label):
    check(np.allclose(actual, expected, rtol=1e-12, atol=1e-12), label)


def grid(frame, keys, expected, label):
    observed = set(frame[keys].itertuples(index=False, name=None))
    check(
        len(frame) == len(expected) and observed == expected, f"{label}: duplicate or missing keys"
    )
    check(not frame.isna().any().any(), f"{label}: missing values")


def verify_all(data_dir: Path = DEFAULT_DATA_DIR, out_csv: Path | None = None) -> dict[str, int]:
    runs = pd.read_csv(data_dir / "classification.csv")
    audit = pd.read_csv(data_dir / "calibration_audit.csv")
    learning = pd.read_csv(data_dir / "learning.csv")
    noaug = pd.read_csv(data_dir / "no_augmentation.csv")
    vrec = pd.read_csv(data_dir / "vision_recovery.csv")
    trec = pd.read_csv(data_dir / "text_recovery.csv")

    seeds = range(3)
    vision = {
        f"{dataset}_{model}": (100, 500, 1000, 2000, 3000, 5000)
        for dataset, model in product(("cifar10", "cifar100", "eurosat"), ("resnet18", "vit_b16"))
    }
    schedule = {
        **vision,
        "ag12": (100, 500, 1000, 5000, 10000, 15000),
        **dict.fromkeys(("mini", "cnn", "agfull", "imdb24", "imdbfull"), (1000, 15000)),
    }
    expected = {
        (task, eps, seed)
        for task, budgets in schedule.items()
        for eps, seed in product(budgets, seeds)
    }
    keys = ["task", "epsilon", "seed"]
    grid(runs, keys, expected, "classification")
    grid(audit, keys, expected, "calibration")
    check(runs.groupby(["task", "seed"]).clean.nunique().eq(1).all(), "Clean baseline drift")
    check(
        runs[["clean", "add", "fixed"]].apply(lambda x: x.between(0, 100)).all().all(),
        "Classification scores outside [0,100]",
    )
    lhs = runs.set_index(keys).sort_index()
    rhs = audit.set_index(keys).sort_index()
    close(lhs.radius, rhs.s, "classification radius")
    close(lhs.epsilon_chi, rhs.epsilon_chi, "classification budget")
    check((audit.s > 0).all(), "Nonpositive radius")
    close(2 * audit.s, audit.diameter, "diameter")
    close(audit.epsilon / audit.diameter, audit.epsilon_chi, "calibration budget")
    close(audit.epsilon_chi.round(2), audit.display, "display budget")

    runs["gain"] = runs["fixed"] - runs["add"]
    groups = runs.groupby(["task", "epsilon"])
    positive_settings = int((groups["gain"].mean() > 0).sum())
    positive_pairs = int((runs["gain"] > 0).sum())
    resnet_runs = runs[runs["task"].str.endswith("resnet18")]
    resnet_wins = int((resnet_runs["gain"] > 0).sum())
    check((positive_settings, positive_pairs, resnet_wins) == (50, 151, 54), "Paired win counts")

    methods = ("static_mult", "add_gauss", "no_noise")
    epochs = {"CIFAR-10": 150, "EuroSAT": 150, "AG News": 6}
    grid(
        learning,
        ["data", "method", "seed", "epoch"],
        {
            (name, m, s, e)
            for name, n in epochs.items()
            for m, s, e in product(methods, seeds, range(1, n + 1))
        },
        "learning",
    )
    check(learning.score.between(0, 100).all(), "Learning scores outside [0,100]")
    grid(
        noaug,
        ["task", "epsilon", "seed", "method"],
        set(product(["cifar10_resnet18"], [1000, 5000], seeds, methods[:2])),
        "control",
    )
    close(noaug.epsilon / (2 * noaug.radius), noaug.epsilon_chi, "control budget")
    close(noaug.radius, lhs.radius.loc[noaug.set_index(keys).index], "control radius")
    control = noaug.pivot(index=["epsilon", "seed"], columns="method", values="acc")
    diff = (control.static_mult - control.add_gauss).groupby(level=0)
    close(diff.mean().round(2), [4.00, 0.24], "control mean")
    close(diff.std().round(2), [0.09, 0.82], "control standard deviation")

    attacks = [
        "projected_clean_reference",
        "raw_release",
        "y_only_whitening_n16384",
        "unpaired_distribution_n16384",
        *[f"paired_ridge_k{k}" for k in (32, 128, 512, 2048)],
    ]
    grid(vrec, ["attack", "seed"], set(product(attacks, seeds)), "vision recovery")
    v = vrec.groupby("attack").mean().loc[attacks]
    close(
        v.original_ssim.round(3), [0.929, 0.099, 0.212, 0.070, 0.275, 0.543, 0.786, 0.918], "SSIM"
    )
    close(
        v.classifier_pct.round(2),
        [94.67, 10.48, 10.63, 10.40, 17.18, 22.48, 47.02, 94.10],
        "recognition accuracy",
    )
    protocols = [(e, "direct", 0, 0, 0) for e in schedule["ag12"]]
    protocols += [(1000, "white_full", 4096, 0, 0), (1000, "ot_full", 4096, 4096, 0)]
    protocols += [(1000, "ridge", 0, 0, k) for k in (32, 128, 512, 1024)]
    grid(
        trec,
        ["epsilon", "method", "unpaired_n", "public_n", "paired_n", "seed"],
        {(*p, s) for p, s in product(protocols, seeds)},
        "text recovery",
    )
    close(trec.epsilon / 2, trec.epsilon_chi, "text budget")
    check(
        trec.records.eq(7590).all()
        and trec.complete.between(0, 7590).all()
        and trec.complete.mod(1).eq(0).all(),
        "Invalid complete-window counts",
    )
    exact = (100 * trec.complete / trec.records).groupby([trec.epsilon, trec.method, trec.paired_n])
    mid = exact.mean().loc[1000]
    close(mid.round(2), [0.62, 3.79, 0, 0, 13.11, 99.86, 1.03], "Table 2 means")
    close(exact.std().loc[1000].round(2), [0.29, 0.19, 0, 0, 0.29, 0.03, 0.01], "Table 2 std")
    close(exact.mean().loc[5000].round(2), [99.54], "direct recovery at 2500")

    if out_csv is not None:
        summary = (
            groups.agg(
                epsilon_chi=("epsilon_chi", "mean"),
                clean_mean=("clean", "mean"),
                add_mean=("add", "mean"),
                add_std=("add", "std"),
                dpmult_mean=("fixed", "mean"),
                dpmult_std=("fixed", "std"),
                gain_mean=("gain", "mean"),
                gain_std=("gain", "std"),
            )
            .reset_index()
            .sort_values(["task", "epsilon"])
        )
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out_csv, index=False, float_format="%.4f")

    return {
        "settings": len(groups),
        "paired_runs": len(runs),
        "positive_settings": positive_settings,
        "positive_pairs": positive_pairs,
        "resnet18_wins": resnet_wins,
        "vision_recovery_rows": len(vrec),
        "text_recovery_rows": len(trec),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out", type=Path, default=None, help="Optional summary CSV output path")
    args = parser.parse_args(argv)
    stats = verify_all(data_dir=args.data_dir, out_csv=args.out)
    print(
        f"Validated {stats['settings']} three-seed settings ({stats['paired_runs']} paired runs): "
        f"{stats['positive_settings']}/{stats['settings']} positive mean gains, "
        f"{stats['resnet18_wins']}/54 ResNet-18 wins, "
        f"{stats['positive_pairs']}/{stats['paired_runs']} per-seed wins."
    )
    if args.out is not None:
        print(f"Wrote summary table to {args.out}")


if __name__ == "__main__":
    main()
