"""CIFAR-10 frozen-final-checkpoint recovery attacks; never trains a defender.

Each worker builds releases privately, passes only permitted arrays to attacks,
and evaluates on the independent official test set. The optional --wait-for
flag defers the batch until another experiment has completed.
"""

import argparse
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

SOURCE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOURCE))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def cells():
    return [
        dict(id=f"{m}_eps{e}_seed{s}", method=m, epsilon=e, seed=s)
        for s in [0, 1, 2]
        for e in [100, 500, 1000, 2000, 3000, 5000]
        for m in ["Add-Gauss", "DP-Mult", "DP-Mult-Adapt"]
    ]


def worker(args, cell, pilot=False):
    import numpy as np
    import torch
    from torchvision.datasets import CIFAR10

    from dpmult.attacks.recovery import (
        blind_distribution_map,
        gaussian_transport,
        image_metrics,
        paired_inverse,
        reconstruction_metrics,
        ridge_map,
        y_only_whitening,
    )
    from dpmult.utils import project_rows_l2
    from dpmult.vision.loop import normalization_tensors
    from dpmult.vision.models import build_model

    torch.set_num_threads(4)
    device = torch.device("cuda")
    torch.manual_seed(cell["seed"] + 700000)
    torch.backends.cuda.matmul.allow_tf32 = False
    run = args.out / ("pilot" if pilot else "runs") / cell["id"]
    run.mkdir(parents=True, exist_ok=True)
    defender = args.vision / "runs" / cell["id"]
    cfg = json.loads((defender / "config.json").read_text())
    checkpoint = defender / "checkpoint_final.pt"
    if not cfg["project_input"] or any(cfg[k] != cell[k] for k in ("method", "seed", "epsilon")):
        raise ValueError(f"Incompatible defender: {defender}")
    state = (
        {}
        if cell["method"] == "Add-Gauss"
        else torch.load(checkpoint, map_location="cpu", weights_only=False)
    )
    origin = state.get("origin", "fresh Gaussian noise" if not state else "final checkpoint")
    model_state = state.get("model_state_dict", {})
    del state
    radius = cfg["privacy_radius_s"]
    mean, std = normalization_tensors(cfg["resolved_normalize_mode"], 3, device=device)
    mean = mean.view(1, 3, 1, 1)
    std = std.view(1, 3, 1, 1)

    def prepare(raw):
        x = ((raw - mean) / std).flatten(1)
        return project_rows_l2(x, radius)

    def images(x):
        return (x.reshape(-1, 3, 32, 32) * std + mean).clamp(0, 1)

    # The simulation/evaluation layer holds W; attack functions never receive it.
    if cell["method"] == "DP-Mult":
        w = model_state["obfuscator.W"].to(device)
    elif cell["method"] == "DP-Mult-Adapt":
        w = (
            model_state["obfuscator.identity"]
            + model_state["obfuscator.mask"] * model_state["obfuscator.V"]
        ).to(device)
    else:
        w = None
    del model_state

    def release(x):
        return x @ w if w is not None else x + cfg["effective_sigma"] * torch.randn_like(x)

    train = CIFAR10(str(args.data), train=True, download=False)
    test = CIFAR10(str(args.data), train=False, download=False)
    rng = np.random.default_rng(cell["seed"] + 800000)
    idx = rng.permutation(len(train))
    public_idx = idx[:10000]
    observed_idx = idx[10000:26384]
    pair_idx = idx[26384:30480]
    eval_idx = np.random.default_rng(900000).permutation(len(test))[: (128 if pilot else 2000)]
    save(
        run / "split_indices.json",
        dict(
            public=public_idx.tolist(),
            observed=observed_idx.tolist(),
            paired=pair_idx.tolist(),
            evaluation=eval_idx.tolist(),
            dataset="CIFAR10 official splits",
        ),
    )

    def raw(data, indices):
        return (
            torch.tensor(data.data[indices], device=device, dtype=torch.float32).permute(0, 3, 1, 2)
            / 255.0
        )

    with torch.no_grad():
        public = prepare(raw(train, public_idx))
        observed = release(prepare(raw(train, observed_idx)))
        xp = prepare(raw(train, pair_idx))
        yp = release(xp)
        original = raw(test, eval_idx)
        target = prepare(original)
        yt = release(target)
    clean = args.vision / "runs" / f"Clean_seed{cell['seed']}"
    cs = torch.load(clean / "checkpoint_final.pt", map_location="cpu", weights_only=False)[
        "model_state_dict"
    ]
    classifier = build_model("resnet18", 3, 10).to(device)
    classifier.load_state_dict(
        {k.removeprefix("classifier."): v for k, v in cs.items() if k.startswith("classifier.")}
    )
    del cs
    classifier.eval()
    labels = torch.tensor(np.array(test.targets)[eval_idx], device=device)
    rows = []
    start = time.time()
    save(
        run / "protocol.json",
        dict(
            cell=cell,
            defender_checkpoint=str(checkpoint) if w is not None else None,
            origin=origin,
            checkpoint_epoch=150 if cell["method"] == "DP-Mult-Adapt" else None,
            paired_k=[32, 128, 512, 2048, 4096],
            unpaired_n=[512, 2048, 8192, 16384],
            normalization=cfg["resolved_normalize_mode"],
            radius=radius,
            target="normalized input projected onto the L2 sphere",
            preprocessing="project_rows_l2",
            norm_min=target.norm(dim=1).min().item(),
            norm_max=target.norm(dim=1).max().item(),
            test_n=len(target),
            pilot=pilot,
        ),
    )

    def evaluate(name, pred, threat, k=0, n=0, info=None, what=None):
        with torch.no_grad():
            row = dict(
                attack=name,
                threat=threat,
                k=k,
                n_y=n,
                **reconstruction_metrics(pred, target),
                info=info,
            )
            reconstructed = images(pred)
            row.update(
                {
                    "projected_" + a: b
                    for a, b in image_metrics(reconstructed, images(target)).items()
                }
            )
            row.update(
                {"original_" + a: b for a, b in image_metrics(reconstructed, original).items()}
            )

            def accuracy(raw_input):
                correct = 0
                for j in range(0, len(raw_input), 128):
                    z = prepare(raw_input[j : j + 128]).reshape(-1, 3, 32, 32)
                    correct += int((classifier(z).argmax(1) == labels[j : j + 128]).sum())
                return correct / len(raw_input)

            row["independent_classifier_accuracy"] = accuracy(reconstructed)
            if what is not None and w is not None:
                row["relative_w_error"] = float((what - w).norm() / w.norm())
                row["heldout_release_relative_error"] = float(
                    (target @ what - yt).norm() / yt.norm()
                )
            row["elapsed_seconds"] = time.time() - start
            # Fixed official test indices, never choose examples based on reconstruction quality.
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(3, 8, figsize=(12, 4.8))
            for j in range(8):
                for a, b in enumerate([original, images(target), reconstructed]):
                    axes[a, j].imshow(b[j].detach().cpu().permute(1, 2, 0).numpy())
                    axes[a, j].axis("off")
            fig.suptitle(name + " | original / recovery target / recovered")
            fig.tight_layout()
            fig.savefig(run / (name + ".png"), dpi=120)
            plt.close(fig)
            rows.append(row)
            save(run / "metrics.json", rows)
            save(args.out / "current.json", dict(cell=cell, attack=name, updated_at=time.time()))

    evaluate("projected_clean_reference", target, "evaluator_reference")
    evaluate("raw_release", yt, "y_only_no_auxiliary_data")
    evaluate("public_mean", public.mean(0).expand_as(target), "independent_public_prior_only")
    if w is not None:
        evaluate("oracle_w", torch.linalg.solve(w.T, yt.T).T, "oracle_true_w")
        evaluate(
            "identity_w_baseline",
            yt,
            "y_only_no_auxiliary_data",
            what=torch.eye(w.shape[0], device=device),
        )
    for k in [32] if pilot else [32, 128, 512, 2048, 4096]:
        b, c, info = paired_inverse(yp[:k].double(), xp[:k].double())
        evaluate(f"paired_ridge_k{k}", (yt.double() @ b + c).float(), "known_pairs", k=k, info=info)
        if w is not None:
            fw, fc = ridge_map(xp[:k].double(), yp[:k].double(), 1e-3)
            evaluate(
                f"paired_forward_w_k{k}",
                ((yt.double() - fc) @ torch.linalg.pinv(fw, rtol=1e-5)).float(),
                "known_pairs",
                k=k,
                info={"relative_alpha": 1e-3, "pinv_rtol": 1e-5},
                what=fw.float(),
            )
    for n in [512] if pilot else [512, 2048, 8192, 16384]:
        b, c, wcandidate = y_only_whitening(observed[:n], radius)
        evaluate(
            f"y_only_whitening_n{n}",
            yt @ b + c,
            "y_only_with_explicit_isotropy_hypothesis",
            n=n,
            info={
                "assumed_x_mean": 0,
                "assumed_x_norm_scale": "public projection radius",
                "covariance_shrinkage": 0.1,
                "unidentified_rotation": True,
            },
            what=wcandidate if w is not None else None,
        )
        b, c = gaussian_transport(observed[:n], public)
        evaluate(
            f"unpaired_ot_n{n}",
            yt @ b + c,
            "y_plus_independent_public_prior",
            n=n,
            what=torch.linalg.pinv(b, rtol=1e-5) if w is not None else None,
        )
        b, c, info = blind_distribution_map(
            observed[:n], public, steps=5 if pilot else 300, seed=cell["seed"]
        )
        evaluate(
            f"unpaired_distribution_n{n}",
            yt @ b + c,
            "y_plus_independent_public_prior",
            n=n,
            info=info,
            what=torch.linalg.pinv(b, rtol=1e-5) if w is not None else None,
        )
    save(
        run / "result.json",
        dict(
            cell=cell,
            projection="sphere",
            rows=rows,
            wall_seconds=time.time() - start,
            peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )


def summarize(out):
    grouped = {}
    for p in sorted((out / "runs").glob("*/result.json")):
        result = json.loads(p.read_text())
        cell = result["cell"]
        for row in result["rows"]:
            key = (cell["method"], cell["epsilon"], row["attack"])
            grouped.setdefault(key, []).append(row)
    aggregates = []
    for (method, epsilon, attack), rows in grouped.items():
        stats = {}
        for key, value in rows[0].items():
            if isinstance(value, (int, float)) and key not in ["k", "n_y", "elapsed_seconds"]:
                values = [r[key] for r in rows]
                stats[key] = dict(
                    mean=statistics.mean(values),
                    sample_std=statistics.stdev(values) if len(values) > 1 else None,
                )
        aggregates.append(
            dict(method=method, epsilon=epsilon, attack=attack, n_seeds=len(rows), metrics=stats)
        )
    if not aggregates:
        raise ValueError(f"No recovery results in {out / 'runs'}")
    save(out / "aggregate.json", aggregates)
    return len(aggregates)


def bundle(out):
    if any((out / "runs").glob("*/result.json")):
        summarize(out)
    archive = out / "key_results.zip"
    tmp = out / "key_results.zip.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for p in out.rglob("*"):
            if p.is_file() and p.suffix in {".json", ".log", ".png", ".md"}:
                z.write(p, p.relative_to(out))
    os.replace(tmp, archive)
    save(
        out / "download_manifest.json",
        dict(file=archive.name, sha256=hashlib.sha256(archive.read_bytes()).hexdigest()),
    )


def pilot_cell():
    return next(c for c in cells() if c["method"] == "DP-Mult-Adapt" and c["epsilon"] == 1000)


def controller(args):
    import fcntl

    args.out.mkdir(parents=True, exist_ok=True)
    lock = (args.out / "queue.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for result in (args.out / "runs").glob("*/result.json"):
        if json.loads(result.read_text()).get("projection") != "sphere":
            raise ValueError("Use a separate sphere output directory")
    state = dict(
        state="waiting_for_nlp", total=len(cells()), completed=0, failed=[], updated_at=time.time()
    )
    save(args.out / "status.json", state)
    while args.wait_for:
        status = json.loads(args.wait_for.read_text())
        if status["state"] == "completed" and status["completed"] == status["total"]:
            break
        if status["state"] not in ["running", "completed_with_failures"]:
            state.update(state="blocked_on_nlp", nlp_state=status["state"])
            save(args.out / "status.json", state)
            return
        time.sleep(60)

    def launch(cell, pilot=False):
        command = [
            sys.executable,
            "-u",
            __file__,
            "--vision",
            str(args.vision),
            "--data",
            str(args.data),
            "--out",
            str(args.out),
            "--cell",
            json.dumps(cell),
        ]
        if pilot:
            command += ["--pilot"]
        with (args.out / (("pilot_" if pilot else "") + cell["id"] + ".log")).open("a") as f:
            try:
                return subprocess.run(
                    command, stdout=f, stderr=subprocess.STDOUT, timeout=3600 if pilot else 21600
                ).returncode
            except subprocess.TimeoutExpired:
                return 124

    state.update(state="pilot")
    save(args.out / "status.json", state)
    trial = pilot_cell()
    if launch(trial, True):
        state.update(state="pilot_failed")
        save(args.out / "status.json", state)
        bundle(args.out)
        return
    state.update(state="running", started_at=time.time())
    save(args.out / "status.json", state)
    for cell in cells():
        if (args.out / "runs" / cell["id"] / "result.json").exists():
            state["completed"] += 1
            continue
        if shutil.disk_usage(args.out).free < 3 * 2**30:
            state.update(state="low_disk")
            save(args.out / "status.json", state)
            bundle(args.out)
            return
        if time.time() - state["started_at"] > 3 * 86400:
            state.update(state="time_limit")
            save(args.out / "status.json", state)
            bundle(args.out)
            return
        state.update(current=cell, updated_at=time.time())
        save(args.out / "status.json", state)
        rc = launch(cell)
        if rc:
            state["failed"].append(dict(cell=cell, exit_code=rc))
        else:
            state["completed"] += 1
        save(args.out / "status.json", state)
        bundle(args.out)
        if rc:
            break  # Stop for diagnosis, never burn through repeated failures.
    state.update(
        state="completed" if state["completed"] == state["total"] else "needs_attention",
        current=None,
        finished_at=time.time(),
    )
    save(args.out / "status.json", state)
    bundle(args.out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision", type=Path, help="Vision batch root containing runs/")
    parser.add_argument("--data", type=Path, help="CIFAR-10 root containing cifar-10-batches-py/")
    parser.add_argument("--out", type=Path, help="Recovery experiment root")
    parser.add_argument(
        "--wait-for", type=Path, help="Optional prerequisite status.json for the full batch"
    )
    parser.add_argument("--cell", help=argparse.SUPPRESS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--check-grid", action="store_true", help="Print the experiment grid without loading torch"
    )
    mode.add_argument(
        "--summarize-only", action="store_true", help="Rebuild aggregate.json from existing runs"
    )
    mode.add_argument("--pilot", action="store_true", help="Run only the reduced recovery trial")
    args = parser.parse_args(argv)
    if args.check_grid:
        plan = cells()
        print(json.dumps(dict(total=len(plan), cells=plan), indent=2))
        return
    if not args.out:
        parser.error("--out is required")
    if args.summarize_only:
        try:
            count = summarize(args.out)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"Wrote {count} recovery groups to {args.out / 'aggregate.json'}")
        return
    if not args.vision or not args.data:
        parser.error("recovery requires --vision and --data")
    if args.cell or args.pilot:
        if args.wait_for:
            parser.error("--wait-for applies only to the full batch")
        worker(args, json.loads(args.cell) if args.cell else pilot_cell(), args.pilot)
        return
    controller(args)


if __name__ == "__main__":
    main()
