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
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = ROOT / "results_paper"


def verify_all(data_dir: Path = DEFAULT_DATA_DIR, out_csv: Path | None = None) -> dict[str, int]:
    runs = pd.read_csv(data_dir / "classification.csv")
    audit = pd.read_csv(data_dir / "calibration_audit.csv")
    learning = pd.read_csv(data_dir / "learning.csv")
    noaug = pd.read_csv(data_dir / "no_augmentation.csv")
    vrec = pd.read_csv(data_dir / "vision_recovery.csv")
    trec = pd.read_csv(data_dir / "text_recovery.csv")

    # 1. Exact calibration checks.
    assert np.allclose(runs["epsilon"] / (2.0 * runs["radius"]), runs["epsilon_chi"], rtol=1e-12)
    assert np.allclose(audit["epsilon"] / audit["diameter"], audit["epsilon_chi"], rtol=1e-12)
    assert np.allclose(2.0 * audit["s"], audit["diameter"], rtol=1e-12)
    assert np.allclose(noaug["epsilon"] / (2.0 * noaug["radius"]), noaug["epsilon_chi"], rtol=1e-12)
    assert np.allclose(trec["epsilon"] / 2.0, trec["epsilon_chi"], rtol=1e-12)

    # 2. Classification grid & headline paired statistics.
    runs = runs.copy()
    runs["gain"] = runs["fixed"] - runs["add"]
    groups = runs.groupby(["task", "epsilon"])
    assert len(groups) == 52, f"Expected 52 settings, found {len(groups)}"
    assert len(runs) == 156, f"Expected 156 paired runs, found {len(runs)}"
    assert groups["seed"].apply(lambda s: sorted(s) == [0, 1, 2]).all()
    assert groups["epsilon_chi"].apply(lambda s: s.round(2).nunique() == 1).all()

    positive_settings = int((groups["gain"].mean() > 0).sum())
    positive_pairs = int((runs["gain"] > 0).sum())
    resnet_runs = runs[runs["task"].str.endswith("resnet18")]
    resnet_wins = int((resnet_runs["gain"] > 0).sum())
    assert positive_settings == 50, f"Expected 50/52 positive settings, got {positive_settings}"
    assert positive_pairs == 151, f"Expected 151/156 positive pairs, got {positive_pairs}"
    assert len(resnet_runs) == 54 and resnet_wins == 54

    # 3. Learning curve completeness.
    for dataset_name, expected_epochs in [("CIFAR-10", 150), ("EuroSAT", 150), ("AG News", 6)]:
        for method in ("static_mult", "add_gauss", "no_noise"):
            sub = learning[(learning["data"] == dataset_name) & (learning["method"] == method)]
            piv = sub.pivot(index="epoch", columns="seed", values="score")
            assert piv.shape == (expected_epochs, 3) and not piv.isna().any().any()

    # 4. No-augmentation CIFAR-10 control.
    noaug_piv = noaug.pivot(index=["epsilon", "seed"], columns="method", values="acc")
    noaug_diff = (noaug_piv["static_mult"] - noaug_piv["add_gauss"]).groupby(level=0)
    assert set(noaug_diff.groups.keys()) == {1000, 5000}

    # 5. Image & text recovery completeness.
    v_groups = vrec.groupby("attack")
    assert (v_groups["seed"].count() == 3).all()
    assert (trec["records"] == 7590).all()
    t_mid = trec[trec["epsilon_chi"] == 500].groupby(["method", "paired_n"])
    assert len(t_mid) == 7 and (t_mid["seed"].count() == 3).all()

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
