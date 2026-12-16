"""Chain the SST-2 and CIFAR-10 sphere evaluations after the full NLP batch."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import nlp_batch
import vision_multiseed as vision
from vision_multiseed import atomic_json as save
from vision_multiseed import read_json as read

scripts = Path(__file__).resolve().parent


def ready(batch):
    status = read(batch / "status.json", {})
    if status.get("state") != "completed" or status.get("completed") != 198 or status.get("failed"):
        return False
    for cell in nlp_batch.grid():
        result = read(batch / "runs" / cell["id"] / "result.json", {})
        if (
            result.get("cell") != dict(cell, projection="sphere")
            or len(result.get("rows", [])) != 6
        ):
            raise ValueError("Missing or incomplete NLP result: " + cell["id"])
    return True


def prepare(args):
    """Validate the reference configs, regenerate fixed weights and warm the CPU cache."""
    import torch
    from torchvision.datasets import CIFAR10

    sys.path.insert(0, str(scripts.parent))
    from dpmult.vision import loop

    torch.set_num_threads(3)
    for train in (True, False):
        CIFAR10(str(args.data), train=train, download=False)
    jobs, hashes = [], {}
    radius = read(args.vision / "runs/Clean_seed0/config.json")["privacy_radius_s"]
    for cell in vision.cells():
        folder = args.vision / "runs" / cell["id"]
        cfg = read(folder / "config.json")
        if not (
            cfg["project_input"]
            and cfg["privacy_radius_s"] == radius
            and cfg["resolved_normalize_mode"] == "cifar"
            and cfg["epochs"] == 150
            and all(cfg[k] == cell[k] for k in ("method", "seed", "epsilon"))
        ):
            raise ValueError(cell["id"])
        checkpoint = folder / "checkpoint_final.pt"
        if cell["method"] == "DP-Mult":
            torch.manual_seed(cell["seed"])
            loop.build_model("resnet18", 3, 10)
            w = loop.build_obfuscator("DP-Mult", 3072, cfg["effective_sigma"], 1.0).W
            digest = vision.tensor_hash({"W": w})
            if digest != read(folder / "initialization_hashes.json")["W"]:
                raise ValueError("Fixed matrix checksum mismatch: " + cell["id"])
            hashes[cell["id"]] = digest
            if not checkpoint.exists():
                torch.save(
                    dict(
                        model_state_dict={"obfuscator.W": w},
                        sha256=digest,
                        origin="regenerated fixed W verified by SHA256",
                    ),
                    folder / "fixed.tmp",
                )
                os.replace(folder / "fixed.tmp", checkpoint)
        elif cell["method"] in ("DP-Mult-Adapt", "Clean") and not checkpoint.exists():
            jobs.append(dict(cell, training_radius=radius))
    if jobs:
        config = vision.config_for(
            next(c for c in vision.cells() if c["method"] == "DP-Mult-Adapt")
        )
        config.update(
            data_root=str(args.data),
            cache_dir=str(args.vision / "calibration_cache"),
            radius_mode="manual",
            radius_value=radius,
        )
        a = loop.merge_config_with_defaults(config)
        train, _, _ = loop.create_dataloaders(
            dataset="cifar10",
            data_root=str(args.data),
            batch_size=128,
            test_batch_size=256,
            num_workers=0,
            download=False,
            pin_memory=False,
            split_seed=42,
            train_ratio=0.8,
            augment="basic",
        )
        mean, std = loop.normalization_tensors("cifar", 3)
        loop.get_sigma_X_diag_cached(
            loop.make_calibration_cache(a), a, train.dataset, 3072, radius, mean, std
        )
    save(args.out / "plan.json", dict(fixed_sha256=hashes, retrain=jobs, radius=radius))


def run(args, lock):
    def status(state, **fields):
        save(args.out / "status.json", dict(state=state, updated_at=time.time(), **fields))
        print(time.ctime(), state, fields, flush=True)

    def launch(name, script, *params):
        with (args.out / (name + ".log")).open("a") as log:
            subprocess.run(
                [sys.executable, "-u", scripts / script, *params],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                pass_fds=(lock.fileno(),),
                env=dict(
                    os.environ, DPMULT_BATCH_DIR=str(args.vision), DPMULT_DATA_DIR=str(args.data)
                ),
            )

    status("waiting_for_nlp")
    while not ready(args.batch):
        time.sleep(60)
    status("text_recovery")
    text = args.out / "text"
    text_ok = True
    if not (text / "result.json").exists():
        try:
            launch(
                "text",
                "text_recovery.py",
                "--batch",
                args.batch,
                "--prep",
                args.prep,
                "--out",
                text,
            )
        except subprocess.CalledProcessError:
            text_ok = False
            traceback.print_exc()
    jobs = read(args.out / "plan.json")["retrain"]

    def rebuild(cell):
        folder = args.vision / "runs" / cell["id"]
        if not (folder / "checkpoint_final.pt").exists():
            for attempt in range(2):
                try:
                    launch(cell["id"], "vision_multiseed.py", "--cell", json.dumps(cell))
                    break
                except subprocess.CalledProcessError:
                    if attempt:
                        raise
        if not (folder / "checkpoint_final.pt").exists():
            raise FileNotFoundError(cell["id"])
        save(args.out / "rebuilt" / (cell["id"] + ".json"), read(folder / "result.json"))

    status("rebuilding", completed=0, total=len(jobs), text_ok=text_ok)
    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        pending = [pool.submit(rebuild, c) for c in jobs]
        for i, f in enumerate(concurrent.futures.as_completed(pending), 1):
            f.result()
            status("rebuilding", completed=i, total=len(jobs), text_ok=text_ok)
    status("image_recovery", text_ok=text_ok)
    launch(
        "image",
        "recovery_batch.py",
        "--vision",
        args.vision,
        "--data",
        args.data,
        "--out",
        args.out / "image",
    )
    result = read(args.out / "image/status.json")
    status(
        "completed" if result["state"] == "completed" and text_ok else "needs_attention",
        completed=result["completed"],
        total=54,
        text_ok=text_ok,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("batch", "prep", "data", "vision", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--jobs", type=int, choices=[1, 2], default=2)
    parser.add_argument(
        "--prepare", action="store_true", help="CPU-only preflight and plan generation"
    )
    args = parser.parse_args()
    import fcntl

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepare:
            prepare(args)
        else:
            if not (args.out / "plan.json").exists():
                parser.error("Run --prepare first")
            try:
                run(args, lock)
            except Exception:
                save(args.out / "status.json", dict(state="error", error=traceback.format_exc()))
                raise
