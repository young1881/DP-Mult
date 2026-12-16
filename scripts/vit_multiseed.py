"""Three-dataset ViT-B/16 replication with persistent progress and isolated outputs."""

import argparse
import csv
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("VIT_BATCH_DIR", SOURCE / "results/vit_multiseed"))
DATA = Path(os.environ.get("DPMULT_DATA_DIR", SOURCE / "data"))
MODEL = "vit_base_patch16_224.augreg_in21k_ft_in1k"
EPS = [100, 500, 1000, 2000, 3000, 5000]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
from scripts.vision_multiseed import atomic_json, read_json  # noqa: E402


def cells():
    out = []
    for seed in (1, 2):
        for dataset in ("cifar10", "cifar100", "eurosat"):
            out.append(dict(dataset=dataset, seed=seed, method="Clean", epsilon=None, density=0))
            for epsilon in EPS:
                out.append(
                    dict(dataset=dataset, seed=seed, method="Add-Gauss", epsilon=epsilon, density=0)
                )
                for density in (0.1, 1.0):
                    for method in ("DP-Mult", "DP-Mult-Adapt"):
                        out.append(
                            dict(
                                dataset=dataset,
                                seed=seed,
                                method=method,
                                epsilon=epsilon,
                                density=density,
                            )
                        )
    for c in out:
        c["id"] = f"{c['dataset']}_{c['method']}_e{c['epsilon']}_d{c['density']}_s{c['seed']}"
    return out


def config_for(c, smoke=False):
    return dict(
        dataset=c["dataset"],
        model="vit_b16",
        method=c["method"],
        epsilon=c["epsilon"],
        delta=1e-5,
        sparsity=c["density"],
        seed=c["seed"],
        epochs=1 if smoke else 20,
        batch_size=128,
        test_batch_size=128,
        num_workers=4,
        optimizer="sgd",
        scheduler="cosine",
        lr_cls=0.1,
        lr_backbone=3e-5,
        lr_head=1e-3,
        momentum=0.9,
        weight_decay=5e-4,
        lr_obf=1e-3,
        warmup_epochs=0 if smoke else 5,
        augment="basic",
        project_input=True,
        radius_mode="avg_norm",
        device="cuda",
        amp=False,
        vit_pretrained=True,
        data_root=str(DATA),
        out_dir=str(ROOT / ("validation" if smoke else "runs")),
        cache_dir=str(ROOT / "calibration_cache"),
        run_name=c["id"],
        download=False,
        progress=False,
        save_checkpoint=False,
        diagnostics=False,
        cudnn_benchmark=True,
    )


def worker(c, smoke):
    import torch

    from dpmult.vision import loop, models
    from scripts.vision_multiseed import tensor_hash

    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    models._resolve_vit_timm_name = lambda pretrained=True: MODEL
    run = ROOT / ("validation" if smoke else "runs") / c["id"]
    run.mkdir(parents=True, exist_ok=True)
    config = config_for(c, smoke)
    atomic_json(run / "requested_config.json", config)
    started = time.monotonic()
    state = {"epoch": 0}
    original_build, original_train, original_eval = (
        loop.build_optimizer,
        loop.train_one_epoch,
        loop.evaluate,
    )

    def build(args, model):
        atomic_json(
            run / "initialization.json",
            dict(model=MODEL, classifier_sha256=tensor_hash(model.classifier.state_dict())),
        )
        return original_build(args, model)

    def train(**kw):
        if smoke:
            from itertools import islice

            kw["loader"] = list(islice(kw["loader"], 2))
        torch.cuda.synchronize()
        t = time.monotonic()
        result = original_train(**kw)
        torch.cuda.synchronize()
        state.update(train=result, train_seconds=time.monotonic() - t)
        return result

    def evaluate(**kw):
        if smoke:
            from itertools import islice

            kw["loader"] = list(islice(kw["loader"], 2))
        torch.cuda.synchronize()
        t = time.monotonic()
        result = original_eval(**kw)
        torch.cuda.synchronize()
        state["epoch"] += 1
        row = dict(
            epoch=state["epoch"],
            train_loss=state["train"][0],
            train_acc=state["train"][1],
            test_loss=result[0],
            test_acc=result[1],
            train_seconds=state["train_seconds"],
            eval_seconds=time.monotonic() - t,
            elapsed_seconds=time.monotonic() - started,
        )
        with (run / "live_epochs.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        atomic_json(
            ROOT / "current.json", dict(cell=c, **row, epochs=config["epochs"], smoke=smoke)
        )
        print(json.dumps(row), flush=True)
        return result

    loop.build_optimizer, loop.train_one_epoch, loop.evaluate = build, train, evaluate
    result = loop.run_experiment(config)
    atomic_json(
        run / "resource_metrics.json",
        dict(
            wall_seconds=time.monotonic() - started,
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )
    atomic_json(
        run / "result.json",
        dict(
            cell=c,
            summary=result["summary_row"],
            final_metrics=result["final_metrics"],
            smoke=smoke,
        ),
    )


def summarize():
    groups = {}
    legacy = SOURCE / "results_paper/vision_vit_b16.csv"
    with legacy.open() as f:
        for c in csv.DictReader(f):
            epsilon = int(c["epsilon"]) if c["epsilon"] else None
            if epsilon is not None and epsilon not in EPS:
                continue
            key = (c["dataset"], c["method"], epsilon, float(c["sparsity"] or 0))
            groups.setdefault(key, []).append(
                (float(c["best_test_acc"]), float(c["final_test_acc"]))
            )
    for c in cells():
        r = read_json(ROOT / "runs" / c["id"] / "result.json")
        if r:
            key = (c["dataset"], c["method"], c["epsilon"], c["density"])
            metrics = r["final_metrics"]
            groups.setdefault(key, []).append(
                (metrics["best_test_acc"] * 100, metrics["final_test_acc"] * 100)
            )
    with (ROOT / "aggregate.csv.tmp").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "dataset",
                "method",
                "epsilon",
                "density",
                "n",
                "mean_best_acc_percent",
                "best_sd_pp",
                "mean_final_acc_percent",
                "final_sd_pp",
                "provenance",
            ]
        )
        for key, values in groups.items():
            best, final = zip(*values)
            w.writerow(
                [
                    *key,
                    len(values),
                    statistics.mean(best),
                    statistics.stdev(best) if len(best) > 1 else "",
                    statistics.mean(final),
                    statistics.stdev(final) if len(final) > 1 else "",
                    (
                        "historical seed 0 plus current seeds 1 and 2; "
                        "cross-batch descriptive statistics"
                    ),
                ]
            )
    os.replace(ROOT / "aggregate.csv.tmp", ROOT / "aggregate.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cell")
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if a.cell:
        worker(json.loads(a.cell), a.smoke)
        return
    import fcntl

    plan = cells()
    assert len(plan) == len({c["id"] for c in plan}) == 186
    atomic_json(
        ROOT / "manifest.json",
        dict(
            cells=plan,
            model=MODEL,
            primary_metric="best_test_acc",
            retry="restart incomplete cell from epoch one; skip completed cells",
            checkpoints="numerical results and curves retained; full model checkpoints omitted",
        ),
    )
    summarize()
    with (ROOT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Check each dataset and the most memory intensive mechanism before full training.
        probes = [
            next(
                c
                for c in plan
                if c["dataset"] == d and c["method"] == "DP-Mult-Adapt" and c["density"] == 1
            )
            for d in ("cifar10", "cifar100", "eurosat")
        ]
        jobs = [(c, True) for c in probes] + [(c, False) for c in plan]
        completed = 0
        for c, smoke in jobs:
            run = ROOT / ("validation" if smoke else "runs") / c["id"]
            if not read_json(run / "result.json"):
                status = dict(
                    state="validation" if smoke else "training",
                    completed=completed,
                    total=len(plan),
                    current=c,
                    updated_at=time.time(),
                )
                atomic_json(ROOT / "status.json", status)
                atomic_json(
                    ROOT / "current.json",
                    dict(
                        cell=c,
                        epoch=0,
                        epochs=1 if smoke else 20,
                        smoke=smoke,
                        updated_at=time.time(),
                    ),
                )
                run.mkdir(parents=True, exist_ok=True)
                for attempt in (1, 2):
                    live = run / "live_epochs.jsonl"
                    if live.exists():
                        live.rename(run / f"partial_{time.time_ns()}.jsonl")
                    with (run / f"attempt_{time.time_ns()}.log").open("w") as log:
                        cmd = [sys.executable, "-u", __file__, "--cell", json.dumps(c)]
                        if smoke:
                            cmd.append("--smoke")
                        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
                    if rc == 0 and read_json(run / "result.json"):
                        break
                else:
                    atomic_json(ROOT / "status.json", dict(status, state="error", exit_code=rc))
                    raise SystemExit(rc or 1)
            if not smoke:
                completed += 1
                summarize()
                atomic_json(
                    ROOT / "status.json",
                    dict(
                        state="training",
                        completed=completed,
                        total=len(plan),
                        current=None,
                        updated_at=time.time(),
                    ),
                )
        atomic_json(
            ROOT / "status.json",
            dict(
                state="completed",
                completed=completed,
                total=len(plan),
                current=None,
                updated_at=time.time(),
            ),
        )


if __name__ == "__main__":
    main()
