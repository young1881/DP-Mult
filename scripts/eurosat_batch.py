"""Cloud FP32 EuroSAT replication, using DP-Mult training and calibration functions."""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch
import torchvision
from torch.utils.data import TensorDataset

source = Path(__file__).resolve().parents[1]
root = Path(os.environ.get("DPMULT_EUROSAT_DIR", source / "results/eurosat")).resolve()
if str(source) not in sys.path:
    sys.path.insert(0, str(source))
from dpmult.vision import loop  # noqa: E402
from scripts.vision_multiseed import atomic_json as save  # noqa: E402


def grid():
    for seed in range(3):
        yield dict(method="Clean", epsilon=None, sparsity=0.0, seed=seed)
        for e in (100, 500, 1000, 2000, 3000, 5000):
            yield dict(method="Add-Gauss", epsilon=e, sparsity=0.0, seed=seed)
            for density in (0.1, 1.0):
                for method in ("DP-Mult", "DP-Mult-Adapt"):
                    yield dict(method=method, epsilon=e, sparsity=density, seed=seed)


def name(cell):
    return "{method}_e{epsilon}_d{sparsity}_s{seed}".format(**cell)


class Batches:
    # EuroSAT uses deterministic Resize + ToTensor. Cache pixels only, never releases.
    def __init__(self, data, shuffle):
        self.x, self.y = [v.cuda() for v in data]
        self.shuffle = shuffle

    def __iter__(self):
        n = len(self.y)
        order = torch.randperm(n).cuda() if self.shuffle else torch.arange(n, device="cuda")
        for idx in order.split(128):
            yield self.x.index_select(0, idx), self.y.index_select(0, idx)


def epoch_pass(model, batches, loss, opt=None):
    model.train(opt is not None)
    losses = []
    correct = []
    with torch.set_grad_enabled(opt is not None):
        for x, y in batches:
            if opt is not None:
                opt.zero_grad(set_to_none=True)
            # x already contains the normalized and projected input.
            logits = model.classifier(model.obfuscator(x).reshape(-1, 3, 32, 32))
            error = loss(logits, y)
            if opt is not None:
                error.backward()
                opt.step()
            losses.append(error.detach().double() * len(y))
            correct.append((logits.detach().argmax(1) == y).sum())
    n = len(batches.y)
    return torch.stack(losses).sum().item() / n, torch.stack(correct).sum().item() / n


def run(cell, dataset, train, test, radius, slot, bench=0):
    folder = root / "bench" / str(bench) / str(slot) if bench else root / "runs" / name(cell)
    folder.mkdir(parents=True, exist_ok=True)
    state = dict(state="training", current=cell, epoch=0, epochs=150, slot=slot)
    save(folder / "progress.json", state)
    args = loop.merge_config_with_defaults(
        dict(
            **cell,
            dataset="eurosat",
            model="resnet18",
            normalize="imagenet",
            project_input=True,
            batch_size=128,
            test_batch_size=128,
            num_workers=0,
            epochs=150,
            amp=False,
            download=False,
            diagnostics=False,
            data_root=str(root),
            cache_dir=str(root / "calibration_cache"),
            out_dir=str(root / "runs"),
        )
    )
    mean, std = loop.normalization_tensors("imagenet", 3)
    cal = loop.calibrate_sigma_from_budget(
        args, dataset, 3072, radius, mean, std, loop.make_calibration_cache(args)
    )
    # Seed after calibration to make initialization independent of the cache state.
    loop.set_seed(cell["seed"])
    torch.cuda.reset_peak_memory_stats()
    net = loop.build_model("resnet18", 3, 10)
    obf = loop.build_obfuscator(args.method, 3072, cal["sigma"], args.sparsity, radius)
    model = loop.ObfuscatedClassifier(net, obf, radius, (3, 32, 32), True, "imagenet", None).cuda()
    opt = loop.build_optimizer(args, model)
    sched = loop.build_scheduler(args, opt)
    loss = torch.nn.CrossEntropyLoss()

    save(
        folder / "config.json",
        dict(
            vars(args),
            privacy_radius_s=radius,
            effective_sigma=cal["sigma"],
            resolved_normalize_mode="imagenet",
            calibration=cal,
        ),
    )
    resume = folder / "latest.pt"
    rows = []
    if resume.exists():
        ck = torch.load(resume, map_location="cpu", weights_only=True)
        if ck["cell"] == cell:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            torch.set_rng_state(ck["rng"])
            torch.cuda.set_rng_state(ck["cuda_rng"])
            rows = ck["rows"]
        del ck
    if bench:
        # Compare cached inputs against the complete original path with identical RNG.
        raw = dataset.tensors[0][:128].cuda()
        with torch.no_grad():
            model.eval()
            rng = torch.cuda.get_rng_state()
            expected = model(raw)
            torch.cuda.set_rng_state(rng)
            actual = model.classifier(model.obfuscator(train.x[:128]).reshape(-1, 3, 32, 32))
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
        model.train()
    for epoch in range(len(rows) + 1, 5 if bench else 151):
        if bench and epoch == 2:
            marker = folder / "ready"
            marker.touch()
            deadline = time.monotonic() + 120
            while not (folder.parent / "go").exists():
                if time.monotonic() > deadline:
                    raise RuntimeError("Benchmark barrier timeout")
                time.sleep(0.02)
            measured_start = time.time()
        start = time.monotonic()
        tl, ta = epoch_pass(model, train, loss, opt)
        vl, va = epoch_pass(model, test, loss)
        sched.step()
        if not all(math.isfinite(v) for v in (tl, ta, vl, va)):
            raise ValueError("non-finite metric")
        record = dict(
            epoch=epoch,
            train_loss=tl,
            train_acc=ta,
            test_loss=vl,
            test_acc=va,
            seconds=time.monotonic() - start,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        )
        rows.append(record)
        save(folder / "epochs.json", rows)
        state.update(record, updated_at=time.time())
        save(folder / "progress.json", state)
        print(name(cell), record, flush=True)
        if epoch % 5 == 0 and epoch < 150:
            torch.save(
                dict(
                    cell=cell,
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    sched=sched.state_dict(),
                    rows=rows,
                    rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(),
                ),
                folder / "latest.tmp",
            )
            (folder / "latest.tmp").replace(resume)
    best = max(rows, key=lambda row: row["test_acc"])
    result = dict(
        cell=cell,
        best_test_acc=best["test_acc"],
        best_epoch=best["epoch"],
        final_test_acc=va,
        seconds=sum(row["seconds"] for row in rows),
        peak_mib=max(row["peak_mib"] for row in rows),
    )
    if bench:
        result.update(start=measured_start, end=time.time())
    save(folder / "result.json", result)
    if resume.exists():
        resume.unlink()
    return result


def summarize(results):
    groups = {}
    for item in results:
        c = item["cell"]
        groups.setdefault((c["method"], c["epsilon"], c["sparsity"]), []).append(item)
    out = []
    for (method, epsilon, density), items in groups.items():
        row = dict(method=method, epsilon=epsilon, density=density, n=len(items))
        for metric in ["best_test_acc", "final_test_acc"]:
            values = [100 * r[metric] for r in items]
            row[metric] = dict(
                mean_percent=statistics.mean(values),
                sd_pp=statistics.stdev(values) if len(values) > 1 else None,
            )
        out.append(row)
    save(root / "aggregate.json", out)


def read(file):
    return json.loads(file.read_text())


def worker(slot, bench):
    torch.set_num_threads(3)
    torch.backends.cudnn.benchmark = True
    data = torch.load(root / "images.pt", map_location="cpu", weights_only=True)
    radius = data["radius"]
    assert abs(radius - 40.665929) < 0.001
    dataset = TensorDataset(*data["train"])
    mean, std = loop.normalization_tensors("imagenet", 3, device=torch.device("cuda"))

    def cache(key):
        x, y = data[key]
        normalized = (x.cuda() - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)
        projected = loop.project_rows_l2(normalized.flatten(1), radius)
        return Batches((projected, y), key == "train")

    train, test = cache("train"), cache("test")
    if bench:
        cell = dict(method="DP-Mult-Adapt", epsilon=1000, sparsity=1.0, seed=0)
        run(cell, dataset, train, test, radius, slot, bench)
        return
    for cell in grid():
        folder = root / "runs" / name(cell)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "lock").open("a") as lock:
            try:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if (folder / "result.json").exists():
                continue
            run(cell, dataset, train, test, radius, slot)


def launch(slot, bench=0):
    log = root / f"worker_{slot}.log"
    with log.open("a") as f:
        return subprocess.Popen(
            [sys.executable, "-u", __file__, "--worker", str(slot), "--bench", str(bench)],
            stdout=f,
            stderr=subprocess.STDOUT,
        )


def benchmark(count):
    path = root / "bench" / str(count)
    path.mkdir(parents=True, exist_ok=True)
    (path / "go").unlink(missing_ok=True)
    for i in range(count):
        (path / str(i) / "ready").unlink(missing_ok=True)
    jobs = [launch(i, count) for i in range(count)]
    try:
        deadline = time.monotonic() + 180
        while not all((path / str(i) / "ready").exists() for i in range(count)):
            if time.monotonic() > deadline or any(job.poll() is not None for job in jobs):
                raise RuntimeError("Benchmark startup failure")
            time.sleep(0.1)
        (path / "go").touch()
        for job in jobs:
            if job.wait(timeout=240) != 0:
                raise RuntimeError("Benchmark failed")
        rows = [read(path / str(i) / "result.json") for i in range(count)]
        duration = max(x["end"] for x in rows) - min(x["start"] for x in rows)
        return dict(
            workers=count,
            seconds=duration,
            epochs_per_hour=10800 * count / duration,
            sum_peak_gib=sum(x["peak_mib"] for x in rows) / 1024,
            test_acc=[x["final_test_acc"] for x in rows],
        )
    finally:
        for job in jobs:
            if job.poll() is None:
                job.terminate()
                job.wait()


def controller():
    plan = list(grid())
    assert len(set(map(name, plan))) == len(plan) == 93
    save(
        root / "manifest.json",
        dict(
            cells=plan,
            model="resnet18",
            normalize="imagenet",
            torch=torch.__version__,
            torchvision=torchvision.__version__,
            gpu=torch.cuda.get_device_name(),
            split_seed=42,
            train=21600,
            test=5400,
            epochs=150,
            primary_metric="best_test_acc",
            pid=os.getpid(),
        ),
    )
    stats = []
    for count in (1, 2, 3, 4):
        path = root / f"bench_{count}.json"
        if not path.exists():
            save(root / "status.json", dict(state="benchmark", workers=count, results=stats))
            try:
                result = benchmark(count)
            except Exception:
                if count == 1:
                    raise
                traceback.print_exc()
                break
            save(path, result)
        stats.append(read(path))
        print(stats[-1], flush=True)
    peak = max(row["epochs_per_hour"] for row in stats)
    selected = min(row["workers"] for row in stats if row["epochs_per_hour"] >= peak * 0.98)
    save(root / "benchmark.json", dict(results=stats, selected=selected))
    jobs = [launch(i) for i in range(selected)]
    previous = -1
    while True:
        active = []
        results = []
        for cell in plan:
            folder = root / "runs" / name(cell)
            if (folder / "result.json").exists():
                results.append(read(folder / "result.json"))
            elif (folder / "progress.json").exists():
                active.append(read(folder / "progress.json"))
        if len(results) != previous:
            summarize(results)
            previous = len(results)
        codes = [j.poll() for j in jobs]
        status = dict(
            completed=len(results),
            total=93,
            active=active,
            workers=selected,
            updated_at=time.time(),
        )
        if all(rc is not None for rc in codes):
            if len(results) == 93:
                save(root / "status.json", dict(status, state="completed"))
                return
            if any(rc != 0 for rc in codes):
                raise RuntimeError(f"Worker exit codes: {codes}")
            continue
        save(root / "status.json", dict(status, state="training", exit_codes=codes))
        time.sleep(5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", type=int)
    parser.add_argument("--bench", type=int, default=0)
    args = parser.parse_args()
    root.mkdir(parents=True, exist_ok=True)
    if args.worker is not None:
        worker(args.worker, args.bench)
    else:
        import fcntl

        with (root / "queue.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                controller()
            except Exception:
                save(root / "status.json", dict(state="error", error=traceback.format_exc()))
                raise
