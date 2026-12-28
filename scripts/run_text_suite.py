#!/usr/bin/env python3
"""Reproducible launcher for all paper language experiments (Section 6.3).

Covers all 16 three-seed text settings (48 paired runs + Clean baselines):
- AG News / Tiny-12: epsilon in {100, 500, 1000, 5000, 10000, 15000}
  (eps_chi in {50, 250, 500, 2500, 5000, 7500})
- AG News / Mini-12, AG News / CNN-12, AG News / DAN, IMDb / Tiny-24,
  IMDb / DAN: epsilon in {1000, 15000} (eps_chi in {500, 7500})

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
TEXT_SCHEDULE: dict[str, tuple[int, ...]] = {
    "ag_tiny12": (100, 500, 1000, 5000, 10000, 15000),
    "ag_mini12": (1000, 15000),
    "ag_cnn12": (1000, 15000),
    "ag_dan": (1000, 15000),
    "imdb_tiny24": (1000, 15000),
    "imdb_dan": (1000, 15000),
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
                for method in ("Add-Gauss", "DP-Mult"):
                    jobs.append(
                        {
                            "task_name": task_name,
                            "method": method,
                            "epsilon": eps,
                            "seed": seed,
                            "save_checkpoint": (task_name == "ag_tiny12" and method == "DP-Mult"),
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
