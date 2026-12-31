#!/usr/bin/env python3
"""Reproducible launcher for all paper language experiments (Section 6.3).

Covers all 48 three-seed text settings (8 padding-free configurations x 6 shared
calibration settings x 4 perturbed methods + Clean baselines = 600 runs):
- AG News: Tiny-12, Mini-12, CNN-12, DAN
- IMDb: Tiny-24, Mini-24, CNN-24, DAN
- Shared budgets: epsilon in {100, 500, 1000, 2000, 3000, 5000}

Use ``--dry-run`` to inspect the exact run plan without GPU or downloads.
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

SEEDS = (0, 1, 2)
SHARED_EPSILONS = (100, 500, 1000, 2000, 3000, 5000)
PERTURBED_METHODS = ("Add-Gauss", "Laplace", "DL-LDP", "DP-Mult")
TEXT_RECOVERY_EPSILONS = frozenset({100, 500, 1000, 5000})

TEXT_SCHEDULE: dict[str, tuple[int, ...]] = {
    "ag_tiny12": SHARED_EPSILONS,
    "ag_mini12": SHARED_EPSILONS,
    "ag_cnn12": SHARED_EPSILONS,
    "ag_dan": SHARED_EPSILONS,
    "imdb_tiny24": SHARED_EPSILONS,
    "imdb_mini24": SHARED_EPSILONS,
    "imdb_cnn24": SHARED_EPSILONS,
    "imdb_dan": SHARED_EPSILONS,
}


def build_text_grid() -> list[dict[str, Any]]:
    jobs: list[dict[str, Any]] = []
    for task_name, epsilons in TEXT_SCHEDULE.items():
        for seed in SEEDS:
            jobs.append(
                {
                    "task_name": task_name,
                    "method": "Clean",
                    "epsilon": None,
                    "seed": seed,
                    "save_checkpoint": False,
                }
            )
            for eps in epsilons:
                for method in PERTURBED_METHODS:
                    jobs.append(
                        {
                            "task_name": task_name,
                            "method": method,
                            "epsilon": eps,
                            "seed": seed,
                            "save_checkpoint": (
                                task_name == "ag_tiny12"
                                and method == "DP-Mult"
                                and eps in TEXT_RECOVERY_EPSILONS
                            ),
                        }
                    )
    return jobs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "language_suite")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the run plan and exit")
    args = parser.parse_args(argv)

    jobs = build_text_grid()
    if args.dry_run:
        print(json.dumps({"total_runs": len(jobs), "jobs": jobs}, indent=2))
        return

    from dpmult.language.data import prepare_text_splits
    from dpmult.language.loop import run_language_experiment
    from dpmult.language.models import get_text_task
    from dpmult.utils import is_complete

    cached_task = None

    for idx, job in enumerate(jobs, start=1):
        eps_tag = "clean" if job["epsilon"] is None else f"eps{job['epsilon']}"
        run_name = f"{job['task_name']}_{job['method']}_{eps_tag}_seed{job['seed']}"
        run_dir = args.out_dir / run_name
        if is_complete(run_dir, job):
            print(f"[{idx}/{len(jobs)}] skip completed {run_name}")
            continue
        if job["task_name"] != cached_task:
            spec = get_text_task(job["task_name"])
            splits = prepare_text_splits(
                spec, device=args.device, local_files_only=args.local_files_only
            )
            cached_task = spec.name
        print(f"[{idx}/{len(jobs)}] running {run_name}")
        run_language_experiment(
            {
                "task_name": job["task_name"],
                "method": job["method"],
                "epsilon": job["epsilon"],
                "delta": 1e-5,
                "seed": job["seed"],
                "device": args.device,
                "out_dir": str(args.out_dir),
                "run_name": run_name,
                "save_checkpoint": job["save_checkpoint"],
                "local_files_only": args.local_files_only,
            },
            splits=splits,
        )


if __name__ == "__main__":
    main()
