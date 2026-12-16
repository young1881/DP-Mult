"""Finite NLP supplementary experiment queue; local assets only, no downloads.

Set DPMULT_NLP_PREP and DPMULT_NLP_BATCH to asset/output directories.
Run --check-grid or --validate before starting the full Linux controller.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import time
import zipfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("DPMULT_NLP_BATCH", SOURCE / "results/nlp_full")).resolve()
PREP = Path(os.environ.get("DPMULT_NLP_PREP", SOURCE / "results/nlp_preparation")).resolve()
EPS = [100, 500, 1000, 5000, 10000, 15000]
SEEDS = [0, 1, 2]
METHODS = ["Add-Gauss", "DP-Mult", "DP-Mult-Adapt"]


def save(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def read(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def diagnostic_sample_indices(size, device):
    """Evenly sample using integers: FP32 rounds large endpoints out of bounds."""
    import torch

    count = min(4096, size)
    if count <= 1:
        return torch.arange(count, device=device, dtype=torch.long)
    return torch.arange(count, device=device, dtype=torch.long) * (size - 1) // (count - 1)


def grid():
    out = []

    def add(
        stage,
        dataset,
        family,
        eps,
        methods=METHODS,
        densities=(0.001,),
        lr=None,
        length=64,
        clean=True,
    ):
        lr = lr or (0.001 if family == "textcnn" else 2e-5)
        for seed in SEEDS:
            settings = [("Clean", None, 0.0)] if clean else []
            settings += [
                (m, e, rho)
                for e in eps
                for m in methods
                for rho in (densities if m in ["DP-Mult", "DP-Mult-Adapt"] else [0.0])
            ]
            for method, epsilon, density in settings:
                cell = dict(
                    stage=stage,
                    dataset=dataset,
                    family=family,
                    method=method,
                    epsilon=epsilon,
                    density=density,
                    seed=seed,
                    lr=lr,
                    length=length,
                    epochs=6,
                )
                cell["id"] = (
                    f"{dataset}_{family}_{method}_e{epsilon}_r{density}_s{seed}_lr{lr}_L{length}"
                )
                out.append(cell)

    add("core", "sst2", "bert", EPS)
    add("task", "ag_news", "bert", [1000, 15000])
    add("long_text", "imdb", "bert", [1000, 15000], length=128)
    for family in ["distilbert", "textcnn", "roberta"]:
        add("architecture", "sst2", family, [1000, 15000])
    add(
        "density",
        "sst2",
        "bert",
        [1000, 15000],
        methods=["DP-Mult", "DP-Mult-Adapt"],
        densities=[0.01, 0.1],
        clean=False,
    )
    add(
        "learning_rate",
        "sst2",
        "bert",
        [1000, 15000],
        methods=["DP-Mult", "DP-Mult-Adapt"],
        densities=[0.1],
        lr=5e-6,
        clean=False,
    )
    return out


def cache_data(cell, tokenizer):
    import torch
    from datasets import load_from_disk

    key = f"{cell['dataset']}_{cell['family']}_{cell['length']}"
    file = ROOT / "tokenized" / (key + ".pt")
    if file.exists():
        return torch.load(file, map_location="cpu", weights_only=True)
    name = cell["dataset"]
    raw = load_from_disk(str(PREP / "datasets" / name))
    indices = read(PREP / (name + "_train_validation_indices.json"))
    mapping = {
        "train": raw["train"].select(indices["train"]),
        "validation": raw["train"].select(indices["test"]),
        "evaluation": raw["validation" if name == "sst2" else "test"],
    }
    text = "sentence" if name == "sst2" else "text"
    result = {}
    for split, data in mapping.items():
        tok = tokenizer(
            data[text],
            truncation=True,
            padding="max_length",
            max_length=cell["length"],
            return_tensors="pt",
        )
        result[split] = dict(
            input_ids=tok["input_ids"],
            attention_mask=tok["attention_mask"],
            labels=torch.tensor(data["label"]),
        )
    file.parent.mkdir(exist_ok=True, parents=True)
    tmp = file.with_suffix(f".{os.getpid()}.tmp")
    torch.save(result, tmp)
    os.replace(tmp, file)
    return result


def worker(cell, smoke=False, probe=False, *, external_release=None):
    worker_started = time.time()
    cell = dict(cell, projection="sphere")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(SOURCE))
    import numpy as np
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    from dpmult.language.data import TokenizedDataset
    from dpmult.language.extended import (
        EvaluationCachedFlatDPMultAdapt,
        ReleasedClassifier,
    )
    from dpmult.obfuscators import build_flat_obfuscator, build_obfuscator
    from dpmult.privacy import analytic_gaussian_sigma, dpmult_isotropic_sigma

    torch.set_num_threads(4)
    seed = cell["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; refusing silent CPU fallback")
    asset_key = {
        "bert": "model_bert_base",
        "textcnn": "model_bert_base",
        "distilbert": "model_distilbert",
        "roberta": "model_roberta",
    }[cell["family"]]
    assets = read(PREP / "prep_status.json")["assets"]
    asset = assets[asset_key]
    path = asset["path"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    data = cache_data(cell, tokenizer)
    run = ROOT / ("validation" if smoke else "probes" if probe else "runs") / cell["id"]
    run.mkdir(parents=True, exist_ok=True)
    config = dict(
        cell,
        model_revision=asset["revision"],
        model_path=path,
        delta=1e-5,
        batch_size=32,
        max_grad_norm=1.0,
        lr_obf=1e-3,
        weight_decay=0.01,
        amp=False,
        evaluation_protocol=(
            "train-derived validation each epoch; official holdout only at fixed final epoch"
        ),
        smoke=smoke,
        probe=probe,
        source_commit=read(ROOT / "provenance.json", {}).get("commit"),
    )
    save(run / "config.json", config)
    generator = torch.Generator().manual_seed(seed + 400000)

    def loader(split, shuffle=False):
        d = data[split]
        ds = TokenizedDataset(d["input_ids"], d["attention_mask"], d["labels"])
        return DataLoader(
            ds,
            batch_size=32,
            shuffle=shuffle,
            num_workers=2,
            generator=generator if shuffle else None,
        )

    classes = 4 if cell["dataset"] == "ag_news" else 2
    model = ReleasedClassifier(path, cell["family"], classes, seed).to("cuda")
    model.eval()
    # Radius is estimated on this training split only, under a fixed eval-mode embedding.
    radius_file = ROOT / "radii" / f"{cell['dataset']}_{cell['family']}_L{cell['length']}.json"
    cached = read(radius_file)
    if cached and (
        cached["model_revision"] != asset["revision"]
        or cached["split"] != "train"
        or not math.isfinite(cached["radius"])
        or cached["radius"] <= 0
        or cached["n"]
        != len(read(PREP / (cell["dataset"] + "_train_validation_indices.json"))["train"])
    ):
        raise ValueError(f"Invalid archived training radius: {radius_file}")
    if cached:
        radius = cached["radius"]
    else:
        total = 0.0
        count = 0
        for batch in loader("train"):
            x = model.frozen_embedding(batch["input_ids"].cuda())
            total += x.flatten(1).norm(dim=1).sum().item()
            count += x.shape[0]
        radius = total / count
        save(
            radius_file,
            dict(radius=radius, n=count, split="train", model_revision=asset["revision"]),
        )
    if smoke or probe:
        data = {
            k: {
                field: t[: (64 if smoke else cell.get("probe_size", 128)) if k == "train" else 32]
                for field, t in value.items()
            }
            for k, value in data.items()
        }
        data["evaluation"] = data["validation"]
    method = cell["method"]
    rho = cell["density"]
    sigma = 0.0 if method == "Clean" else analytic_gaussian_sigma(cell["epsilon"], 1e-5, 2 * radius)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 100000)
        if method in ["DP-Mult", "DP-Mult-Adapt"]:
            sigma = dpmult_isotropic_sigma(cell["epsilon"], 1e-5, 2 * radius, radius, rho)
            if method == "DP-Mult-Adapt":
                obf = EvaluationCachedFlatDPMultAdapt(cell["length"], 768, sigma, rho)
            else:
                obf = build_flat_obfuscator(method, cell["length"], 768, sigma, rho)
        elif external_release is not None:
            obf = external_release(cell["length"] * 768, sigma, radius)
        else:
            obf = build_obfuscator(
                method, cell["length"] * 768, sigma, 0.0, clip_norm_c=float("inf")
            )
    model.obfuscator = obf.to("cuda")
    model.radius = radius
    random.seed(seed + 200000)
    np.random.seed(seed + 200000)
    torch.manual_seed(seed + 200000)
    torch.cuda.manual_seed_all(seed + 300000)
    main = [
        p
        for name, p in model.named_parameters()
        if p.requires_grad and not name.startswith("obfuscator.")
    ]
    groups = [dict(params=main, lr=cell["lr"], weight_decay=0.01)]
    op = [p for p in obf.parameters() if p.requires_grad]
    if op:
        groups.append(dict(params=op, lr=0.001, weight_decay=0.0))
    opt = torch.optim.AdamW(groups)
    epochs = 1 if smoke or probe else 6
    train = loader("train", True)
    steps = len(train) * epochs
    scheduler = get_linear_schedule_with_warmup(opt, int(steps * 0.1), steps)
    criterion = nn.CrossEntropyLoss()
    rows = []
    start_epoch = 0
    elapsed_before = 0.0
    values = getattr(obf, "_delta_values", None)
    sample_indices = sample_initial = None
    if values is not None and values.numel():
        sample_indices = diagnostic_sample_indices(values.numel(), "cuda")
        sample_initial = values.detach()[sample_indices].clone()
    checkpoint = ROOT / "active" / (cell["id"] + ".pt")
    checkpoint.parent.mkdir(exist_ok=True)
    if checkpoint.exists() and not (smoke or probe):
        old = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if old.get("cell_id") == cell["id"]:
            model.load_state_dict(old["model"])
            opt.load_state_dict(old["optimizer"])
            scheduler.load_state_dict(old["scheduler"])
            for state in opt.state.values():
                for key, value in state.items():
                    if isinstance(value, torch.Tensor) and key != "step":
                        state[key] = value.cuda()
            start_epoch = old["epoch"]
            rows = old["rows"]
            elapsed_before = old["elapsed"]
            generator.set_state(old["loader_rng"])
            random.setstate(old["python_rng"])
            np.random.set_state(old["numpy_rng"])
            torch.set_rng_state(old["torch_rng"])
            torch.cuda.set_rng_state_all(old["cuda_rng"])
        del old

    @torch.no_grad()
    def evaluate(split):
        model.eval()
        loss = 0.0
        correct = 0
        n = 0
        for batch in loader(split):
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            logits = model(batch["input_ids"], batch["attention_mask"])
            y = batch["labels"]
            loss += criterion(logits, y).item() * len(y)
            correct += (logits.argmax(-1) == y).sum().item()
            n += len(y)
        return dict(loss=loss / n, accuracy=correct / n, n=n)

    setup_seconds = time.time() - worker_started
    if probe and "barrier" in cell:
        barrier = Path(cell["barrier"])
        torch.cuda.synchronize()
        (barrier / cell["id"]).touch()
        while len(list(barrier.iterdir())) < cell["parallel"]:
            if time.time() - worker_started > 120:
                raise TimeoutError("probe barrier")
            time.sleep(0.02)
    started = time.time()
    batch_seconds = []
    for epoch in range(start_epoch, epochs):
        model.train()
        correct = 0
        loss_sum = 0.0
        n = 0
        t = time.perf_counter()
        for index, batch in enumerate(train):
            tick = time.perf_counter()
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            opt.zero_grad(set_to_none=True)
            logits = model(batch["input_ids"], batch["attention_mask"])
            y = batch["labels"]
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            scheduler.step()
            correct += (logits.argmax(-1) == y).sum().item()
            loss_sum += loss.item() * len(y)
            n += len(y)
            torch.cuda.synchronize()
            batch_seconds.append(time.perf_counter() - tick)
            if index % 25 == 0 and not (smoke or probe):
                save(
                    run / "current.json",
                    dict(
                        cell=cell,
                        epoch=epoch + 1,
                        epochs=epochs,
                        batch=index + 1,
                        batches=len(train),
                        updated_at=time.time(),
                        train_acc=correct / n,
                    ),
                )
        train_time = time.perf_counter() - t
        opt.zero_grad(set_to_none=True)
        t = time.perf_counter()
        val = evaluate("validation")
        validation_time = time.perf_counter() - t
        row = dict(
            epoch=epoch + 1,
            train_acc=correct / n,
            train_loss=loss_sum / n,
            validation=val,
            train_seconds=train_time,
            validation_seconds=validation_time,
        )
        with torch.no_grad():
            batch = next(iter(loader("validation")))
            x = model.frozen_embedding(batch["input_ids"].cuda())
            x = model.prepare_embedding(x)
            norms = x.flatten(1).norm(dim=1)
            torch.testing.assert_close(norms, torch.full_like(norms, radius), rtol=1e-5, atol=1e-6)
            row.update(norm_min=norms.min().item(), norm_max=norms.max().item(), radius=radius)
            released = obf(x)
            row["relative_distortion"] = float((released - x).norm() / x.norm().clamp_min(1e-12))
            if sample_indices is not None:
                row["sampled_matrix_relative_drift"] = float(
                    (values.detach()[sample_indices] - sample_initial).norm()
                    / sample_initial.norm().clamp_min(1e-12)
                )
        rows.append(row)
        save(run / "epochs.json", rows)
        print(json.dumps(row), flush=True)
        if not (smoke or probe):
            # Snapshot after evaluation at a completed epoch, including all RNG streams.
            state = dict(
                cell_id=cell["id"],
                epoch=epoch + 1,
                rows=rows,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict(),
                elapsed=elapsed_before + time.time() - started,
                loader_rng=generator.get_state(),
                python_rng=random.getstate(),
                numpy_rng=np.random.get_state(),
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all(),
            )
            torch.save(state, str(checkpoint) + ".tmp")
            os.replace(str(checkpoint) + ".tmp", checkpoint)
            del state
    held = evaluate("evaluation")
    result = dict(
        cell=cell,
        config=config,
        radius=radius,
        sigma=sigma,
        rows=rows,
        final_evaluation=held,
        started_at=started,
        wall_seconds=elapsed_before + time.time() - started,
        setup_seconds=setup_seconds,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20,
        median_batch_seconds=statistics.median(batch_seconds[3:] or batch_seconds)
        if batch_seconds
        else None,
        samples={k: len(v["labels"]) for k, v in data.items()},
        mask_density=obf.get_mask_stats().nonzero_ratio,
    )
    if (
        not (smoke or probe)
        and cell["seed"] == 0
        and cell["epsilon"] in [None, 1000]
        and cell["stage"] not in ["density", "learning_rate"]
    ):
        model.train(False)
        obf.train(True)  # discard transient CSR; weights are identical
        dest = ROOT / "models" / (cell["id"] + ".pt")
        dest.parent.mkdir(exist_ok=True)
        torch.save(dict(config=config, radius=radius, model=model.state_dict()), dest)
    save(run / "result.json", result)
    if not (smoke or probe) and checkpoint.exists():
        checkpoint.unlink()


def summarize():
    records = []
    groups = {}
    for cell in grid():
        d = read(ROOT / "runs" / cell["id"] / "result.json")
        if not d:
            continue
        row = dict(
            cell,
            final_acc_percent=100 * d["final_evaluation"]["accuracy"],
            peak_allocated_mib=d["peak_allocated_mib"],
            wall_seconds=d["wall_seconds"],
        )
        records.append(row)
        key = tuple(
            cell[k] for k in ["dataset", "family", "length", "method", "epsilon", "density", "lr"]
        )
        groups.setdefault(key, []).append(row["final_acc_percent"])
    if not records:
        return
    with (ROOT / "summary.csv.tmp").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    os.replace(ROOT / "summary.csv.tmp", ROOT / "summary.csv")
    with (ROOT / "aggregate.csv.tmp").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "dataset",
                "family",
                "length",
                "method",
                "epsilon",
                "density",
                "lr",
                "n",
                "mean_acc_percent",
                "sample_std_pp",
            ]
        )
        for key, values in groups.items():
            w.writerow(
                [
                    *key,
                    len(values),
                    statistics.mean(values),
                    statistics.stdev(values) if len(values) > 1 else "",
                ]
            )
    os.replace(ROOT / "aggregate.csv.tmp", ROOT / "aggregate.csv")


def bundle():
    folder = ROOT / "downloads"
    folder.mkdir(exist_ok=True)
    target = folder / f"key_results_{time.time_ns()}.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        for path in ROOT.rglob("*"):
            if not path.is_file() or any(
                p in ["downloads", "active", "models", "tokenized"]
                for p in path.relative_to(ROOT).parts
            ):
                continue
            if path.suffix in [".json", ".jsonl", ".csv", ".txt", ".md", ".log", ".py"]:
                z.write(path, path.relative_to(ROOT))
    save(
        ROOT / "download_manifest.json",
        dict(
            file=target.name,
            sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            bytes=target.stat().st_size,
        ),
    )
    # Keep a bounded rolling set of result archives, separate from permanent raw results.
    for path in sorted(folder.glob("*.zip"))[:-4]:
        path.unlink()


def controller():
    import fcntl

    ROOT.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "queue.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    previous = read(ROOT / "status.json", {})
    status = dict(
        state="running",
        started_at=previous.get("started_at", time.time()),
        total=len(grid()),
        completed=0,
        failed=[],
        current=None,
    )
    save(
        ROOT / "manifest.json",
        dict(
            cells=[dict(c, projection="sphere") for c in grid()],
            selection=(
                "fixed 6 epochs; validation from train; heldout evaluated only after final epoch"
            ),
            notes=[
                "Every mechanism projects the full embedding block to the training radius",
                "No full-trajectory DP guarantee inferred from epsilon calibration labels",
                (
                    "All Transformer groups use lr=2e-5; CNN uses lr=1e-3 for every mechanism; "
                    "alternative lr is a separately reported comparison"
                ),
                "Dataset splits and model revisions are fixed in the preparation manifest",
                (
                    "Final model weights retained only for representative seed-0 runs; "
                    "all numeric results retained"
                ),
            ],
        ),
    )
    save(ROOT / "status.json", status)
    bundle()
    for cell in grid():
        if (
            read(ROOT / "runs" / cell["id"] / "result.json", {}).get("cell", {}).get("projection")
            == "sphere"
        ):
            status["completed"] += 1
            continue
        if time.time() - status["started_at"] > 7 * 86400:
            status["state"] = "time_limit"
            break
        if shutil.disk_usage(ROOT).free < 5 * 2**30:
            status["state"] = "low_disk"
            break
        status.update(current=cell, updated_at=time.time())
        save(ROOT / "status.json", status)
        run = ROOT / "runs" / cell["id"]
        run.mkdir(parents=True, exist_ok=True)
        # Gate every high-density kernel on an actual bounded forward/backward probe.
        if cell["density"] > 0.001:
            key = f"{cell['family']}_{cell['method']}_{cell['density']}_{cell['length']}"
            profile = ROOT / "profiles" / (key + ".json")
            if not profile.exists():
                probe = dict(cell, id="profile_" + key)
                with (run / "probe.log").open("w") as log:
                    try:
                        rc = subprocess.run(
                            [
                                sys.executable,
                                "-u",
                                __file__,
                                "--cell",
                                json.dumps(probe),
                                "--probe",
                            ],
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            timeout=900,
                        ).returncode
                    except subprocess.TimeoutExpired:
                        rc = 124
                result = read(ROOT / "probes" / probe["id"] / "result.json")
                save(profile, dict(exit_code=rc, result=result))
            p = read(profile)
            if p["exit_code"] != 0:
                status["failed"].append(
                    dict(cell=cell, reason="resource probe failed; parameters unchanged")
                )
                save(ROOT / "status.json", status)
                bundle()
                continue
        ok = False
        for attempt in [1, 2]:
            status["attempt"] = attempt
            save(ROOT / "status.json", status)
            with (run / f"attempt_{attempt}_{time.time_ns()}.log").open("w") as log:
                try:
                    rc = subprocess.run(
                        [sys.executable, "-u", __file__, "--cell", json.dumps(cell)],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=21600 if cell["density"] >= 0.1 else 7200,
                    ).returncode
                except subprocess.TimeoutExpired:
                    rc = 124
            ok = rc == 0 and (run / "result.json").exists()
            if ok:
                break
        if ok:
            status["completed"] += 1
        else:
            status["failed"].append(dict(cell=cell, exit_code=rc))
        status["updated_at"] = time.time()
        save(ROOT / "status.json", status)
        summarize()
        bundle()
        print(json.dumps(status), flush=True)
    if status["state"] == "running":
        status["state"] = (
            "completed" if status["completed"] == status["total"] else "completed_with_failures"
        )
    status.update(current=None, finished_at=time.time())
    save(ROOT / "status.json", status)
    summarize()
    bundle()


def validate():
    ROOT.mkdir(parents=True, exist_ok=True)
    results = []
    for family in ["bert", "distilbert", "textcnn", "roberta"]:
        cell = next(
            c for c in grid() if c["family"] == family and c["method"] == "Add-Gauss"
        ).copy()
        cell["id"] = "interface_" + family
        code = subprocess.call(
            [sys.executable, "-u", __file__, "--cell", json.dumps(cell), "--smoke"]
        )
        results.append(dict(family=family, exit_code=code))
        if code:
            break
    save(ROOT / "validation.json", results)
    return 0 if len(results) == 4 and all(r["exit_code"] == 0 for r in results) else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cell")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--check-grid", action="store_true")
    p.add_argument("--validate", action="store_true")
    args = p.parse_args()
    if args.check_grid:
        from collections import Counter

        assert len(grid()) == 198 and len({c["id"] for c in grid()}) == 198
        print(json.dumps(dict(total=len(grid()), stages=dict(Counter(c["stage"] for c in grid())))))
    elif args.validate:
        sys.exit(validate())
    elif args.cell:
        worker(json.loads(args.cell), args.smoke, args.probe)
    else:
        controller()
