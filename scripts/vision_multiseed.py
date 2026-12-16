"""Finite, restartable CIFAR-10 batch. Does not alter the source repository."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

SOURCE = Path(
    os.environ.get("DPMULT_SOURCE_DIR", str(Path(__file__).resolve().parents[1]))
).resolve()
ROOT = Path(
    os.environ.get("DPMULT_BATCH_DIR", str(SOURCE / "results" / "vision_multiseed"))
).resolve()
DATA = Path(os.environ.get("DPMULT_DATA_DIR", str(SOURCE / "data"))).resolve()
EPSILONS = [100, 500, 1000, 2000, 3000, 5000]
SEEDS = [0, 1, 2]
METHODS = ["Add-Gauss", "DP-Mult", "DP-Mult-Adapt"]


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def cells():
    # Complete one seed's entire curve before moving to the next seed.
    out = []
    for seed in SEEDS:
        out.append(dict(id=f"Clean_seed{seed}", method="Clean", epsilon=None, seed=seed))
        for epsilon in EPSILONS:
            for method in METHODS:
                out.append(
                    dict(
                        id=f"{method}_eps{epsilon}_seed{seed}",
                        method=method,
                        epsilon=epsilon,
                        seed=seed,
                    )
                )
    return out


def config_for(cell, epochs=150):
    return dict(
        dataset="cifar10",
        model="resnet18",
        method=cell["method"],
        epsilon=cell["epsilon"],
        delta=1e-5,
        sparsity=1.0 if cell["method"] in {"DP-Mult", "DP-Mult-Adapt"} else 0.0,
        seed=cell["seed"],
        epochs=epochs,
        batch_size=128,
        test_batch_size=256,
        num_workers=8,
        optimizer="sgd",
        scheduler="cosine",
        lr_cls=0.1,
        momentum=0.9,
        weight_decay=5e-4,
        lr_obf=1e-3,
        warmup_epochs=5 if epochs == 150 else 0,
        augment="basic",
        project_input=True,
        radius_mode="avg_norm",
        device="cuda",
        amp=False,
        data_root=str(DATA),
        out_dir=str(ROOT / "runs"),
        cache_dir=str(ROOT / "calibration_cache"),
        run_name=cell["id"],
        download=False,
        progress=False,
        save_checkpoint=True,
    )


def tensor_hash(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def worker(cell, epochs):
    sys.path.insert(0, str(SOURCE))
    import torch

    from dpmult.vision import loop

    torch.set_num_threads(8)
    run = ROOT / "runs" / cell["id"]
    run.mkdir(parents=True, exist_ok=True)
    config = config_for(cell, epochs)
    if "training_radius" in cell:
        config.update(radius_mode="manual", radius_value=cell["training_radius"])
    atomic_json(run / "requested_config.json", config)
    state = {"epoch": 0, "cell": cell, "start": time.time()}
    train_fn, eval_fn, build_fn = loop.train_one_epoch, loop.evaluate, loop.build_optimizer

    def build_optimizer(args, model):
        opt = build_fn(args, model)
        state.update(model=model, optimizer=opt)
        w = model.obfuscator.get_weight_matrix()
        hashes = {"classifier": tensor_hash(model.classifier.state_dict())}
        if w is not None:
            hashes["W"] = tensor_hash({"W": w})
        atomic_json(run / "initialization_hashes.json", hashes)
        return opt

    def train(**kw):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = train_fn(**kw)
        torch.cuda.synchronize()
        state["train"] = result
        state["train_seconds"] = time.perf_counter() - start
        return result

    def evaluate(**kw):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = eval_fn(**kw)
        torch.cuda.synchronize()
        state["epoch"] += 1
        row = dict(
            epoch=state["epoch"],
            train_loss=state["train"][0],
            train_acc=state["train"][1],
            test_loss=result[0],
            test_acc=result[1],
            train_seconds=state["train_seconds"],
            eval_seconds=time.perf_counter() - start,
            elapsed_seconds=time.time() - state["start"],
            updated_at=time.time(),
        )
        with (run / "live_epochs.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        progress = run if "training_radius" in cell else ROOT
        atomic_json(progress / "current.json", dict(cell=cell, **row, epochs=epochs))
        if state["epoch"] % 25 == 0 or state["epoch"] == epochs:
            target = run / "checkpoint_latest.pt"
            torch.save(
                dict(
                    epoch=state["epoch"],
                    config=config,
                    model_state_dict=state["model"].state_dict(),
                    optimizer_state_dict=state["optimizer"].state_dict(),
                ),
                str(target) + ".tmp",
            )
            os.replace(str(target) + ".tmp", target)
        print(json.dumps(dict(cell=cell["id"], **row)), flush=True)
        return result

    loop.build_optimizer, loop.train_one_epoch, loop.evaluate = build_optimizer, train, evaluate
    result = loop.run_experiment(config)
    if (run / "checkpoint_latest.pt").exists():
        os.replace(run / "checkpoint_latest.pt", run / "checkpoint_final.pt")
    atomic_json(
        run / "resource_metrics.json",
        dict(
            wall_seconds=time.time() - state["start"],
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
            peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        ),
    )
    atomic_json(
        run / "result.json",
        dict(cell=cell, summary=result["summary_row"], final_metrics=result["final_metrics"]),
    )


def summarize():
    rows = []
    for cell in cells():
        result = read_json(ROOT / "runs" / cell["id"] / "result.json")
        if result:
            rows.append(dict(result["summary"], cell_id=cell["id"]))
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (ROOT / "summary.csv.tmp").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(ROOT / "summary.csv.tmp", ROOT / "summary.csv")
    grouped = {}
    for row in rows:
        key = (row["method"], row.get("epsilon"), row.get("sparsity"))
        grouped.setdefault(key, []).append(float(row["final_test_acc"]))
    with (ROOT / "aggregate.csv.tmp").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["method", "epsilon", "density", "n", "final_acc_mean", "final_acc_sample_std"])
        for (m, e, d), values in grouped.items():
            w.writerow(
                [
                    m,
                    e,
                    d,
                    len(values),
                    statistics.mean(values),
                    statistics.stdev(values) if len(values) > 1 else "",
                ]
            )
    os.replace(ROOT / "aggregate.csv.tmp", ROOT / "aggregate.csv")


def bundle():
    stamp = str(time.time_ns())
    dest = ROOT / "downloads" / f"key_results_{stamp}.zip"
    dest.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as z:
        for p in ROOT.rglob("*"):
            if not p.is_file() or any(
                x in {"downloads", "calibration_cache"} for x in p.relative_to(ROOT).parts
            ):
                continue
            if (
                p.suffix
                not in {".json", ".jsonl", ".csv", ".txt", ".md", ".log", ".py", ".png", ".pdf"}
                and p.name != "source.tar.gz"
            ):
                continue
            z.write(p, p.relative_to(ROOT))
    atomic_json(
        ROOT / "download_manifest.json",
        dict(
            file=dest.name,
            bytes=dest.stat().st_size,
            sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
            created_at=time.time(),
        ),
    )


def controller():
    ROOT.mkdir(parents=True, exist_ok=True)
    import fcntl

    lock = (ROOT / "batch.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    old = read_json(ROOT / "status.json", {})
    status = dict(
        started_at=old.get("started_at", time.time()),
        total=len(cells()),
        completed=0,
        failed=[],
        state="running",
        current=None,
        updated_at=time.time(),
        completed_epoch_units=0,
    )
    atomic_json(
        ROOT / "manifest.json",
        dict(
            cells=cells(),
            config_example=config_for(cells()[1]),
            primary_metric=(
                "final_test_acc at fixed 150 epochs; best_test_acc retained as descriptive only"
            ),
            environment_note=(
                "Record the actual installed versions separately; "
                "do not assume original pinned versions"
            ),
            clean_reference="Sphere-projected clean input, matching vision reproduce script",
            resume_policy=(
                "Skip successfully completed cells; retry interrupted/failed cell from epoch 1, "
                "at most two attempts per invocation"
            ),
        ),
    )
    atomic_json(ROOT / "status.json", status)
    bundle()
    for cell in cells():
        run = ROOT / "runs" / cell["id"]
        run.mkdir(parents=True, exist_ok=True)
        if read_json(run / "result.json"):
            status["completed"] += 1
            continue
        if time.time() - status["started_at"] > 48 * 3600:
            status["state"] = "time_limit"
            break
        if shutil.disk_usage(ROOT).free < 4 * 2**30:
            status["state"] = "low_disk_space"
            break
        status.update(current=cell, updated_at=time.time())
        atomic_json(
            ROOT / "current.json", dict(cell=cell, epoch=0, epochs=150, updated_at=time.time())
        )
        atomic_json(ROOT / "status.json", status)
        success = False
        for attempt in [1, 2]:
            status["attempt"] = attempt
            atomic_json(ROOT / "status.json", status)
            # Keep failed attempt logs; do not mix partial curves into a retry.
            live = run / "live_epochs.jsonl"
            if live.exists():
                live.rename(run / f"partial_{time.time_ns()}.jsonl")
            with (run / f"attempt_{attempt}_{time.time_ns()}.log").open("w") as log:
                try:
                    p = subprocess.run(
                        [sys.executable, "-u", __file__, "--cell", json.dumps(cell)],
                        cwd=SOURCE,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=3600,
                    )
                    success = p.returncode == 0 and read_json(run / "result.json") is not None
                except subprocess.TimeoutExpired:
                    success = False
            if success:
                break
            time.sleep(5)
        if success:
            status["completed"] += 1
        else:
            status["failed"].append(cell)
        status.update(updated_at=time.time(), completed_epoch_units=status["completed"] * 150)
        atomic_json(ROOT / "status.json", status)
        summarize()
        bundle()
        print(json.dumps(status), flush=True)
    if status["state"] == "running":
        status["state"] = (
            "completed" if status["completed"] == status["total"] else "completed_with_failures"
        )
    status.update(finished_at=time.time(), updated_at=time.time(), current=None)
    atomic_json(ROOT / "status.json", status)
    summarize()
    bundle()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cell")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--check-grid", action="store_true")
    p.add_argument("--bundle", action="store_true")
    a = p.parse_args()
    if a.check_grid:
        assert len(cells()) == 57 and len({c["id"] for c in cells()}) == 57
        print(json.dumps(dict(count=len(cells()), epsilons=EPSILONS, seeds=SEEDS)))
    elif a.bundle:
        summarize()
        bundle()
    elif a.cell:
        worker(json.loads(a.cell), a.epochs)
    else:
        controller()
