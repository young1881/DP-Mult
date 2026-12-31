#!/usr/bin/env python3
"""Validate all archived paper tables in ``results_paper/`` against paper claims.

Checks:
- Exact single-record calibration identity eps_chi == epsilon / (2 * radius)
- Complete 3-seed coverage across all 84 shared-range settings (252 paired runs):
  6 vision + 8 padding-free text configurations across 6 shared budgets and
  4 perturbed mechanisms (Add-Gauss, Laplace, DL-LDP, DP-Mult) + Clean
- Headline counts: 82/84 settings beating all 3 resampled baselines (34/36 vision,
  48/48 text, 70/70 five strongest budgets), 246/252 per-seed wins, 54/54
  ResNet-18 wins, 79/4/1 strongest resampled baseline breakdown, DAN within
  1 pp of Clean across all 12 settings, and AG News Tiny-12 grand mean +9.89 pp
- CIFAR-10 no-augmentation fixed-view control
- Offline CIFAR-10 image reconstruction and 4-budget AG News text recovery
"""

from __future__ import annotations

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "results_paper"
SHARED_EPSILONS = (100, 500, 1000, 2000, 3000, 5000)
TEXT_RECOVERY_EPSILONS = (100, 500, 1000, 5000)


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
    vision_tasks = [
        f"{dataset}_{model}"
        for dataset, model in product(("cifar10", "cifar100", "eurosat"), ("resnet18", "vit_b16"))
    ]
    text_tasks = [
        "ag12",
        "mini",
        "cnn",
        "agfull",
        "imdb24",
        "imdbmini24",
        "imdbcnn24",
        "imdbfull",
    ]
    all_tasks = vision_tasks + text_tasks
    expected = set(product(all_tasks, SHARED_EPSILONS, seeds))
    keys = ["task", "epsilon", "seed"]
    grid(runs, keys, expected, "classification")
    grid(audit, keys, expected, "calibration")
    check(runs.groupby(["task", "seed"]).clean.nunique().eq(1).all(), "Clean baseline drift")
    score_cols = ["clean", "add", "laplace_l1", "dlldp_adapt", "fixed"]
    check(
        runs[score_cols].apply(lambda x: x.between(0, 100)).all().all(),
        "Classification scores outside [0,100]",
    )
    lhs = runs.set_index(keys).sort_index()
    rhs = audit.set_index(keys).sort_index()
    dims = dict(zip(text_tasks, (1536, 3072, 1536, 768, 3072, 6144, 3072, 768), strict=True))
    dims.update(dict.fromkeys(vision_tasks, 3072))
    for frame in (runs, audit):
        check(frame.p.eq(frame.task.map(dims)).all(), "input dimension")
        check(
            frame.modality.eq(np.where(frame.task.isin(text_tasks), "text", "vision")).all(),
            "task modality",
        )
    close(lhs[score_cols], rhs[score_cols], "classification vs calibration scores")
    close(lhs.release_radius, rhs.release_s, "release radius")
    close(lhs.release_epsilon_chi, rhs.release_epsilon_chi, "release budget")
    close(audit.release_s, np.where(audit.modality == "text", 1, audit.s), "release scale")
    close(audit.release_diameter, 2 * audit.release_s, "release diameter")
    close(audit.release_epsilon_chi, audit.epsilon / audit.release_diameter, "release calibration")
    close(
        audit.display,
        np.where(audit.modality == "text", audit.epsilon_chi.round(2), audit.epsilon_chi.round(1)),
        "display budget",
    )
    close(lhs.radius, rhs.s, "classification radius")
    close(lhs.epsilon_chi, rhs.epsilon_chi, "classification budget")
    check((audit.s > 0).all(), "Nonpositive radius")
    close(2 * audit.s, audit.diameter, "diameter")
    close(audit.epsilon / audit.diameter, audit.epsilon_chi, "calibration budget")

    text_runs = runs[runs.modality == "text"]
    close(text_runs.radius, np.sqrt(text_runs.p), "text model-input radius")
    close(
        text_runs.epsilon_chi,
        text_runs.release_epsilon_chi / np.sqrt(text_runs.p),
        "text epsilon_chi scale",
    )

    runs["gain"] = runs["fixed"] - runs["add"]
    groups = runs.groupby(["task", "epsilon"])
    agg = groups.agg(
        modality=("modality", "first"),
        epsilon_chi=("epsilon_chi", "mean"),
        clean=("clean", "mean"),
        add=("add", "mean"),
        lap=("laplace_l1", "mean"),
        dl=("dlldp_adapt", "mean"),
        fix=("fixed", "mean"),
        gain_mean=("gain", "mean"),
        gain_std=("gain", "std"),
    ).reset_index()
    agg["best_base"] = agg[["add", "lap", "dl"]].max(axis=1)
    agg["leads_all3"] = agg["fix"] > agg["best_base"]
    agg["strongest_base"] = agg[["add", "lap", "dl"]].idxmax(axis=1)

    leads_all = int(agg["leads_all3"].sum())
    leads_vision = int(agg[agg["modality"] == "vision"]["leads_all3"].sum())
    leads_text = int(agg[agg["modality"] == "text"]["leads_all3"].sum())
    leads_strong5 = int(agg[agg["epsilon"] < 5000]["leads_all3"].sum())
    seed_beats_all3 = int(
        (
            (runs["fixed"] > runs["add"])
            & (runs["fixed"] > runs["laplace_l1"])
            & (runs["fixed"] > runs["dlldp_adapt"])
        ).sum()
    )
    resnet_runs = runs[runs["task"].str.endswith("resnet18")]
    resnet_wins = int(
        (
            (resnet_runs["fixed"] > resnet_runs["add"])
            & (resnet_runs["fixed"] > resnet_runs["laplace_l1"])
            & (resnet_runs["fixed"] > resnet_runs["dlldp_adapt"])
        ).sum()
    )
    check(
        (leads_all, leads_vision, leads_text, leads_strong5, seed_beats_all3, resnet_wins)
        == (82, 34, 48, 70, 246, 54),
        "Headline win counts",
    )
    check(
        (
            int((agg["strongest_base"] == "add").sum()),
            int((agg["strongest_base"] == "lap").sum()),
            int((agg["strongest_base"] == "dl").sum()),
        )
        == (79, 4, 1),
        "Strongest resampled baseline counts",
    )
    dan_agg = agg[agg["task"].isin(["agfull", "imdbfull"])]
    check(
        len(dan_agg) == 12 and ((dan_agg["clean"] - dan_agg["fix"]).abs() < 1.0).all(), "DAN < 1 pp"
    )
    ag12_mean_gain = float(runs[runs["task"] == "ag12"]["gain"].mean())
    check(abs(round(ag12_mean_gain, 2) - 9.89) < 1e-12, "AG News Tiny-12 six-budget gain mean")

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

    protocols = [(e, "direct", 0, 0, 0) for e in TEXT_RECOVERY_EPSILONS]
    protocols += [(1000, "white_full", 4096, 0, 0), (1000, "ot_full", 4096, 4096, 0)]
    protocols += [(1000, "ridge", 0, 0, k) for k in (32, 128, 512, 1024)]
    grid(
        trec,
        ["epsilon", "method", "unpaired_n", "public_n", "paired_n", "seed"],
        {(*p, s) for p, s in product(protocols, seeds)},
        "text recovery",
    )
    close(trec.release_epsilon_chi, trec.epsilon / 2, "text recovery release budget")
    check(trec.text_p.eq(1536).all(), "text recovery dimension")
    close(trec.epsilon / (2 * np.sqrt(trec.text_p)), trec.epsilon_chi, "text recovery budget")
    check(
        trec.records.eq(7590).all()
        and trec.complete.between(0, 7590).all()
        and trec.complete.mod(1).eq(0).all(),
        "Invalid complete-window counts",
    )
    exact = (100 * trec.complete / trec.records).groupby([trec.epsilon, trec.method, trec.paired_n])
    mid = exact.mean().loc[1000]
    close(mid.round(2), [0.62, 3.79, 0, 0, 13.11, 99.86, 1.03], "Table 1 means")
    close(exact.std().loc[1000].round(2), [0.29, 0.19, 0, 0, 0.29, 0.03, 0.01], "Table 1 std")
    close(exact.mean().loc[5000].round(2), [99.54], "direct recovery at 63.79")

    if out_csv is not None:
        summary = (
            groups.agg(
                epsilon_chi=("epsilon_chi", "mean"),
                clean_mean=("clean", "mean"),
                add_mean=("add", "mean"),
                laplace_mean=("laplace_l1", "mean"),
                dlldp_mean=("dlldp_adapt", "mean"),
                dpmult_mean=("fixed", "mean"),
                gain_vs_add_mean=("gain", "mean"),
                gain_vs_add_std=("gain", "std"),
            )
            .reset_index()
            .sort_values(["task", "epsilon"])
        )
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(out_csv, index=False, float_format="%.4f")

    return {
        "settings": len(groups),
        "paired_runs": len(runs),
        "leads_all": leads_all,
        "leads_vision": leads_vision,
        "leads_text": leads_text,
        "leads_strong5": leads_strong5,
        "seed_beats_all3": seed_beats_all3,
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
        f"{stats['leads_all']}/{stats['settings']} beating all 3 baselines "
        f"({stats['leads_vision']}/36 vision, {stats['leads_text']}/48 text, "
        f"{stats['leads_strong5']}/70 five strongest), "
        f"{stats['resnet18_wins']}/54 ResNet-18 wins, "
        f"{stats['seed_beats_all3']}/{stats['paired_runs']} per-seed wins."
    )
    if args.out is not None:
        print(f"Wrote summary table to {args.out}")


if __name__ == "__main__":
    main()
