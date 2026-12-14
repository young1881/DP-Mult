#!/usr/bin/env python3
"""Grid entry point for both tasks, with per-cell resume.

    python sweep.py --datasets cifar10 --models resnet18 \
        --methods Clean Add-Gauss DP-Mult DP-Mult-Adapt \
        --epsilons 100 500 1000 --delta 1e-5 --sparsities 0.1 1.0

One "cell" is a (dataset, model, method, sparsity, epsilon, seed) combination.
Finished cells are appended to `progress.jsonl` as soon as they complete, and
`summary.csv` is rewritten after each one; re-invoking the same command skips
what is already recorded. That is what makes a multi-day grid restartable after
an interruption without losing or repeating work.

`Clean` ignores epsilon and sparsity, so it runs once per (dataset, model,
seed) and its accuracy is carried into the other rows as the clean baseline.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import traceback
from pathlib import Path
from typing import Any

from dpmult.obfuscators import (
    MULTIPLICATIVE_METHODS,
    PAPER_METHODS,
    canonicalize_method_name,
)
from train import LANGUAGE_ONLY, VISION_ONLY, infer_task


def _fmt_key_num(value: float | None) -> str:
    if value is None:
        return "none"
    return f"{float(value):.10g}"


def run_key(
    dataset: str,
    model: str,
    method: str,
    sparsity: float | None,
    epsilon: float | None,
    delta: float | None,
    seed: int,
) -> str:
    """Stable identifier for one cell, used to skip finished runs."""
    return "|".join(
        [
            str(dataset),
            str(model),
            str(method),
            _fmt_key_num(sparsity),
            _fmt_key_num(epsilon),
            _fmt_key_num(delta),
            str(int(seed)),
        ]
    )


def load_progress(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    completed: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                row["method"] = canonicalize_method_name(row["method"])
                if row.get("status") == "ok":
                    completed[row["run_key"]] = row
            except json.JSONDecodeError:
                # Tolerate a truncated final line from an interrupted write.
                continue
    return list(completed.values())


def append_progress(path: Path, row: dict[str, Any]) -> None:
    with path.open("a+b") as f:
        if f.tell():
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                f.write(b"\n")
        f.write((json.dumps(row, default=str) + "\n").encode("utf-8"))


def write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def restore_baseline_cache(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, str, int], tuple[float | None, float | None]]:
    """Recover clean-baseline accuracies from a previous run's progress log."""
    cache: dict[tuple[str, str, int], tuple[float | None, float | None]] = {}
    for row in rows:
        if row.get("method") != "Clean":
            continue
        try:
            key = (str(row["dataset"]), str(row["model"]), int(row["seed"]))
        except (KeyError, TypeError, ValueError):
            continue
        cache[key] = (row.get("best_test_acc"), row.get("final_test_acc"))
    return cache


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    grid = p.add_argument_group("grid")
    grid.add_argument("--datasets", nargs="+", required=True)
    grid.add_argument("--models", nargs="+", required=True)
    grid.add_argument(
        "--methods",
        nargs="+",
        required=True,
        type=canonicalize_method_name,
        choices=list(PAPER_METHODS),
        metavar="METHOD",
        help="DP-Mult, DP-Mult-Adapt, Add-Gauss, Clean",
    )
    grid.add_argument("--epsilons", nargs="+", type=float, required=True)
    grid.add_argument("--sparsities", nargs="+", type=float, default=[1.0])
    grid.add_argument("--seeds", nargs="+", type=int, default=[0])
    grid.add_argument("--delta", type=float, default=1e-5)

    book = p.add_argument_group("bookkeeping")
    book.add_argument("--out-dir", default="./results")
    book.add_argument("--experiment-name", default="sweep")
    book.add_argument("--resume", dest="resume", action="store_true")
    book.add_argument("--no-resume", dest="resume", action="store_false")
    book.set_defaults(resume=True)
    book.add_argument(
        "--dry-run", action="store_true", help="list the cells that would run, then exit"
    )

    # Everything else is forwarded verbatim to the per-run entry point. Only the
    # options a reproduce script actually varies are exposed.
    fwd = p.add_argument_group("forwarded to each run")
    fwd.add_argument("--epochs", type=int)
    fwd.add_argument("--batch-size", type=int)
    fwd.add_argument("--num-workers", type=int)
    fwd.add_argument("--optimizer")
    fwd.add_argument("--scheduler")
    fwd.add_argument("--lr-backbone", type=float)
    fwd.add_argument("--lr-obf", type=float)
    fwd.add_argument("--weight-decay", type=float)
    fwd.add_argument("--label-smoothing", type=float)
    fwd.add_argument("--radius-mode")
    fwd.add_argument("--radius-value", type=float)
    fwd.add_argument("--privacy-radius-s", type=float)
    fwd.add_argument("--project-input", dest="project_input", action="store_true", default=None)
    fwd.add_argument("--device")
    fwd.add_argument("--amp", action="store_true", default=None)
    fwd.add_argument("--deterministic", action="store_true", default=None)
    # vision
    fwd.add_argument("--augment")
    fwd.add_argument("--data-root")
    fwd.add_argument("--test-batch-size", type=int)
    fwd.add_argument("--train-ratio", type=float)
    fwd.add_argument("--lr-head", type=float)
    fwd.add_argument(
        "--lr-cls", type=float, help="single-group rate; ResNet-18 trains from scratch"
    )
    fwd.add_argument("--momentum", type=float)
    fwd.add_argument("--weight-decay-obf", type=float)
    fwd.add_argument("--warmup-epochs", type=int)
    fwd.add_argument("--normalize")
    fwd.add_argument("--split-seed", type=int)
    fwd.add_argument("--download", action="store_true", default=None)
    # language
    fwd.add_argument("--max-seq-length", type=int)
    fwd.add_argument("--tokenizer-model")
    fwd.add_argument("--eval-batch-size", type=int)
    fwd.add_argument("--warmup-ratio", type=float)
    fwd.add_argument("--max-grad-norm", type=float)
    fwd.add_argument("--dropout", type=float)

    return p


_GRID_KEYS = {
    "datasets",
    "models",
    "methods",
    "epsilons",
    "sparsities",
    "seeds",
    "delta",
    "out_dir",
    "experiment_name",
    "resume",
    "dry_run",
}


def forwarded_options(args: argparse.Namespace, task: str) -> dict[str, Any]:
    """Options to pass through, filtered to those valid for `task`."""
    forbidden = LANGUAGE_ONLY if task == "vision" else VISION_ONLY
    out: dict[str, Any] = {}
    for key, value in vars(args).items():
        if key in _GRID_KEYS or value is None:
            continue
        if key in forbidden:
            continue
        out[key] = value
    return out


def enumerate_cells(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Expand the grid. `Clean` collapses to one cell per dataset/model/seed."""
    cells: list[dict[str, Any]] = []
    for dataset in args.datasets:
        for model in args.models:
            for seed in args.seeds:
                for method in args.methods:
                    if method == "Clean":
                        cells.append(
                            {
                                "dataset": dataset,
                                "model": model,
                                "method": method,
                                "sparsity": 0.0,
                                "epsilon": None,
                                "delta": None,
                                "seed": seed,
                            }
                        )
                        continue
                    densities = args.sparsities if method in MULTIPLICATIVE_METHODS else [0.0]
                    for sparsity in densities:
                        for epsilon in args.epsilons:
                            cells.append(
                                {
                                    "dataset": dataset,
                                    "model": model,
                                    "method": method,
                                    "sparsity": sparsity,
                                    "epsilon": epsilon,
                                    "delta": args.delta,
                                    "seed": seed,
                                }
                            )
    return cells


def main() -> None:
    args = build_parser().parse_args()

    tasks = {infer_task(d) for d in args.datasets}
    if len(tasks) > 1:
        raise SystemExit(
            "error: one sweep must stay within a single task; got "
            f"{sorted(tasks)}. Run separate sweeps."
        )
    task = tasks.pop()

    exp_root = Path(args.out_dir) / args.experiment_name
    summary_path = exp_root / "summary.csv"
    progress_path = exp_root / "progress.jsonl"

    cells = enumerate_cells(args)
    if args.dry_run:
        for cell in cells:
            print(run_key(**cell))
        print(f"{len(cells)} cells", file=sys.stderr)
        return

    exp_root.mkdir(parents=True, exist_ok=True)
    if not args.resume and progress_path.exists():
        from time import time_ns

        progress_path.rename(exp_root / f"progress-{time_ns()}.jsonl")
    all_rows = load_progress(progress_path)
    done_keys = {r["run_key"] for r in all_rows if r.get("run_key") is not None}
    if done_keys:
        print(f"[resume] {len(done_keys)} cells already in {progress_path}")
    baseline_cache = restore_baseline_cache(all_rows)

    if task == "vision":
        from dpmult.vision.loop import run_experiment
    else:
        from dpmult.language.loop import run_experiment

    total = len(cells)
    failures = 0
    for idx, cell in enumerate(cells, start=1):
        key = run_key(**cell)
        label = (
            f"{cell['dataset']}/{cell['model']}/{cell['method']}"
            f" rho={cell['sparsity']} eps={cell['epsilon']} seed={cell['seed']}"
        )
        if key in done_keys:
            print(f"[{idx}/{total}] [skip] {label}")
            continue

        config = dict(cell)
        config["out_dir"] = str(exp_root / "runs")
        config.update(forwarded_options(args, task))

        print(f"[{idx}/{total}] [run ] {label}", flush=True)
        try:
            result = run_experiment(config)
        except Exception:  # keep the grid going; the failure is recorded
            traceback.print_exc()
            row = dict(cell)
            row["run_key"] = key
            row["status"] = "failed"
            append_progress(progress_path, row)
            failures += 1
            continue

        row = dict(result["summary_row"])
        row["run_key"] = key
        row["status"] = "ok"
        row["run_dir"] = result["run_dir"]

        cache_key = (cell["dataset"], cell["model"], int(cell["seed"]))
        if cell["method"] == "Clean":
            baseline_cache[cache_key] = (
                row.get("best_test_acc"),
                row.get("final_test_acc"),
            )
        clean = baseline_cache.get(cache_key)
        if clean is not None:
            row["clean_baseline_best_acc"] = clean[0]
            row["clean_baseline_final_acc"] = clean[1]
            if clean[0] is not None and row.get("best_test_acc") is not None:
                row["accuracy_drop_best"] = float(clean[0]) - float(row["best_test_acc"])

        append_progress(progress_path, row)
        all_rows.append(row)
        done_keys.add(key)
        write_summary_csv(summary_path, all_rows)

    write_summary_csv(summary_path, all_rows)
    if failures:
        raise SystemExit(f"{failures} failed cells. Re-run the same command to retry them.")
    print(f"[done] {summary_path}")


if __name__ == "__main__":
    main()
