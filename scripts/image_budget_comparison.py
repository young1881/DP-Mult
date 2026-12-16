"""CIFAR-10 utility at a common whole-image, single-release LDP budget."""

import argparse
import json
import math
import secrets
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import binom
from torchvision import datasets, transforms

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
from dpmult.privacy import analytic_gaussian_sigma  # noqa: E402
from dpmult.vision import loop  # noqa: E402
from dpmult.vision.models import build_model  # noqa: E402
from scripts.input_baselines import DATA, OLD, OUT, ReleasedImages, piecewise, save  # noqa: E402

DIM = 3 * 32 * 32
DELTA = 1e-5


def composed_delta(local, target):
    """Optimal homogeneous composition upper bound via randomized response.

    Under P, K~Binomial(DIM, logistic(local)); log(P/Q)=(2K-DIM)*local.
    Sum only the positive part of P-exp(target)*Q to avoid overflow.
    """
    k = np.arange(DIM + 1)
    loss = (2 * k - DIM) * local
    tail = loss > target
    return np.dot(binom.pmf(k[tail], DIM, expit(local)), -np.expm1(target - loss[tail]))


def calibration(method, target):
    if method == "gaussian":
        return dict(sigma=analytic_gaussian_sigma(target, DELTA, 2 * math.sqrt(DIM)))
    # Leave a small numerical margin below the target delta.
    local = brentq(lambda e: composed_delta(e, target) - DELTA * 0.9999, target / DIM, 10)
    certificate = float(composed_delta(local, target))
    assert certificate <= DELTA
    params = dict(coordinate_epsilon=local, composed_delta_bound=certificate)
    if method == "laplace":
        params["scale"] = 2 / local
    return params


def loaders(method, params, args, trial):
    generator = torch.Generator().manual_seed(secrets.randbits(63))
    augment = transforms.Compose(
        [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    )
    result = []
    for training in (True, False):
        ds = datasets.CIFAR10(str(DATA), train=training, download=False)
        raw = torch.from_numpy(ds.data).permute(0, 3, 1, 2)
        if trial:
            raw = raw[:512]
        released = torch.empty(raw.shape)
        for i, batch in enumerate(raw.split(256)):
            x = batch.float().div_(127.5).sub_(1)
            if method == "dlldp":
                y = piecewise(x, params["coordinate_epsilon"], generator)
            elif method == "laplace":
                a = torch.empty_like(x).exponential_(generator=generator)
                b = torch.empty_like(x).exponential_(generator=generator)
                y = x + (a - b) * params["scale"]
            else:
                y = x + torch.randn(x.shape, generator=generator) * params["sigma"]
            released[i * 256 : i * 256 + len(x)] = y
        data = ReleasedImages(released, ds.targets[: len(raw)], augment if training else None)
        result.append(
            torch.utils.data.DataLoader(
                data,
                batch_size=args.batch_size if training else args.test_batch_size,
                shuffle=training,
                num_workers=args.num_workers,
                pin_memory=True,
                persistent_workers=args.num_workers > 0,
            )
        )
    return result


def run(method, target, seed, trial, dest):
    ref = OLD / "runs" / f"Add-Gauss_eps{target}_seed{seed}" / "config.json"
    args = loop.merge_config_with_defaults(json.loads(ref.read_text()))
    params = calibration(method, target)
    protocol = dict(
        method=method,
        epsilon=target,
        delta=DELTA,
        dimension=DIM,
        adjacency="arbitrary replacement of one image, label public",
        domain="public pixel range linearly mapped to [-1,1]",
        releases_per_image=1,
        seed=seed,
        epochs=1 if trial else 150,
        train_dropout=0.5 if method == "dlldp" else 0,
        **params,
    )
    dest.mkdir(parents=True, exist_ok=True)
    save(dest / "config.json", protocol)
    loop.set_seed(seed, deterministic=args.deterministic)
    torch.backends.cudnn.benchmark = args.cudnn_benchmark and not args.deterministic
    train, test = loaders(method, params, args, trial)
    net = build_model("resnet18", 3, 10)
    model = loop.ObfuscatedClassifier(
        net, torch.nn.Dropout(protocol["train_dropout"]), 1, (3, 32, 32), False, "none", None
    ).cuda()
    opt = loop.build_optimizer(args, model)
    scheduler = loop.build_scheduler(args, opt)
    loss = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    history = []
    for epoch in range(1, protocol["epochs"] + 1):
        start = time.monotonic()
        tl, ta = loop.train_one_epoch(model, train, loss, opt, scaler, torch.device("cuda"), False)
        vl, va = loop.evaluate(model, test, loss, torch.device("cuda"), False)
        if not all(math.isfinite(v) for v in (tl, ta, vl, va)):
            raise ValueError("Nonfinite metric")
        scheduler.step()
        history.append(
            dict(
                epoch=epoch,
                train_loss=tl,
                train_acc=ta,
                test_loss=vl,
                test_acc=va,
                seconds=time.monotonic() - start,
            )
        )
        save(dest / "epochs.json", history)
    save(
        dest / "result.json",
        dict(
            method=method, strength=target, seed=seed, test_acc=va, protocol=protocol, trial=trial
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--worker", nargs=3, metavar=("METHOD", "EPSILON", "SEED"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    folder = "validation" if args.trial else "runs"
    if args.worker:
        method, target, seed = args.worker
        if method not in ("gaussian", "laplace", "dlldp"):
            parser.error("unknown image perturbation method")
        run(method, int(target), int(seed), args.trial, OUT / folder / f"{method}_{target}_s{seed}")
        return
    import fcntl

    plan = [
        (m, e, s) for s in (0, 1, 2) for e in (1000, 5000) for m in ("gaussian", "laplace", "dlldp")
    ]
    if args.trial:
        plan = plan[:3]
    with (OUT / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for i, (method, target, seed) in enumerate(plan):
            key = f"{method}_{target}_s{seed}"
            dest = OUT / folder / key
            if not (dest / "result.json").exists():
                status = dict(state=folder, completed=i, total=len(plan), current=key)
                save(OUT / "status.json", status)
                try:
                    run(method, target, seed, args.trial, dest)
                except Exception as exc:
                    save(OUT / "status.json", dict(status, state="error", error=str(exc)))
                    raise
        save(
            OUT / "status.json",
            dict(
                state="validated" if args.trial else "completed",
                completed=len(plan),
                total=len(plan),
                current=None,
            ),
        )


if __name__ == "__main__":
    main()
