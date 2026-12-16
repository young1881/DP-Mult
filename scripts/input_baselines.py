"""Run a matched Laplace ablation, DL-LDP Algorithm 1 and a DP-Forward embedding comparison.

DP-Forward uses the two unmodified release functions from the authors' dp_noise.py.
Specify an isolated output directory and the previous experiment directories via environment.
"""

import argparse
import ast
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

SOURCE = Path(__file__).resolve().parents[1]
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
from dpmult.obfuscators import AddGaussObfuscator  # noqa: E402
from scripts import vision_multiseed as vision  # noqa: E402

OUT = Path(os.environ.get("BASELINE_OUT", SOURCE / "results/auxiliary"))
OLD = Path(os.environ.get("BASELINE_VISION", SOURCE / "results/vision_multiseed"))
DATA = Path(os.environ.get("DPMULT_DATA_DIR", SOURCE / "data"))


def save(path, value):
    vision.atomic_json(path, value)


class Laplace(AddGaussObfuscator):
    def forward(self, x):
        clipped = self.prepare_input(x)
        # Difference of independent Exp(1) variables has unit-scale Laplace law.
        noise = torch.empty_like(x).exponential_() - torch.empty_like(x).exponential_()
        return clipped + noise * (self.sigma / math.sqrt(2))


def piecewise(x, epsilon, generator):
    """Peng et al., algorithm 1, eq. 5; scale output by C before release."""
    ratio = math.exp(epsilon / 2)
    bound = (ratio + 1) / (ratio - 1)
    left = ((bound + 1) * x - (bound - 1)) / 2
    width = bound - 1
    inside = torch.rand(x.shape, generator=generator) < ratio / (ratio + 1)
    u = torch.rand(x.shape, generator=generator)
    outside = -bound + u * (bound + 1)
    outside = torch.where(outside < left, outside, outside + width)
    return torch.where(inside, left + u * width, outside) / bound


class ReleasedImages(torch.utils.data.Dataset):
    def __init__(self, data, labels, transform=None):
        self.data, self.labels, self.transform = data, labels, transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        x = self.data[index]
        return (self.transform(x) if self.transform else x), self.labels[index]


def fixed_releases(args, seed, epsilon):
    from torchvision import datasets, transforms

    generator = torch.Generator().manual_seed(120000 + seed)
    loaders = []
    for training in (True, False):
        ds = datasets.CIFAR10(str(DATA), train=training, download=False)
        raw = torch.from_numpy(ds.data).permute(0, 3, 1, 2)
        if training:
            low, high = raw.amin(0).float(), raw.amax(0).float()
        result = torch.empty(raw.shape)
        for i in range(0, len(ds), 256):
            x = ((raw[i : i + 256].float() - low) / (high - low).clamp_min(1)).clamp(0, 1) * 2 - 1
            result[i : i + 256] = piecewise(x, epsilon, generator)
        augment = transforms.Compose(
            [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
        )
        ready = ReleasedImages(result, ds.targets, augment if training else None)
        loaders.append(
            torch.utils.data.DataLoader(
                ready,
                batch_size=args.batch_size if training else args.test_batch_size,
                shuffle=training,
                num_workers=args.num_workers,
                pin_memory=True,
            )
        )
    return loaders


def vision_run(method, strength, seed, trial, run):
    from dpmult.vision import loop
    from dpmult.vision.models import build_model

    config_path = (
        OLD
        / "runs"
        / f"Add-Gauss_eps{strength if method == 'laplace' else 1000}_seed{seed}"
        / "config.json"
    )
    ref = json.loads(config_path.read_text())
    args = loop.merge_config_with_defaults(ref)
    epochs = 1 if trial else 150
    loop.set_seed(seed, deterministic=args.deterministic)
    torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark and not args.deterministic)
    sigma, radius = ref["effective_sigma"], ref["privacy_radius_s"]
    if method == "laplace":
        train, test, _ = loop.create_dataloaders(
            dataset="cifar10",
            batch_size=args.batch_size,
            test_batch_size=args.test_batch_size,
            data_root=str(DATA),
            num_workers=args.num_workers,
            download=False,
            augment=args.augment,
            split_seed=args.split_seed,
            train_ratio=args.train_ratio,
        )
        release = Laplace(3072, sigma, 0, radius)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 91000)
            zeros = torch.zeros(512, 3072)
            actual = float(release(zeros).square().mean())
            gaussian = float((torch.randn_like(zeros) * sigma).square().mean())
            assert abs(actual / sigma**2 - 1) < 0.02
        protocol = dict(
            reference=str(config_path),
            gaussian_reference_epsilon=strength,
            gaussian_sigma=sigma,
            laplace_scale=sigma / math.sqrt(2),
            gaussian_probe_mse=gaussian,
            laplace_probe_mse=actual,
            epsilon=None,
            noise_redrawn="per record and release",
        )
    else:
        train, test = fixed_releases(args, seed, strength)
        release = torch.nn.Dropout(0.5)
        protocol = dict(
            pixel_epsilon=strength,
            dropout=0.5,
            one_release_per_train_and_test_image=True,
            minmax="training per-coordinate extrema",
            augmentation="after release",
            source="Peng et al. DOI 10.1016/j.ipm.2026.104879, Algorithm 1; ResNet18 adaptation",
        )
    classifier = build_model("resnet18", 3, 10)
    init_hash = vision.tensor_hash(classifier.state_dict())
    previous = json.loads((config_path.parent / "initialization_hashes.json").read_text())[
        "classifier"
    ]
    model = loop.ObfuscatedClassifier(
        classifier,
        release,
        radius,
        (3, 32, 32),
        method == "laplace",
        "cifar" if method == "laplace" else "none",
        None,
    ).cuda()
    opt = loop.build_optimizer(args, model)
    sched = loop.build_scheduler(args, opt)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    loss = torch.nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    save(
        run / "config.json",
        dict(
            protocol=protocol,
            seed=seed,
            epochs=epochs,
            method=method,
            classifier_hash=init_hash,
            original_classifier_hash=previous,
            base_config=str(config_path),
        ),
    )
    if trial:
        from itertools import islice

        train, test = list(islice(train, 3)), list(islice(test, 2))
    history = []
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        tl, ta = loop.train_one_epoch(model, train, loss, opt, scaler, torch.device("cuda"), False)
        vl, va = loop.evaluate(model, test, loss, torch.device("cuda"), False)
        sched.step()
        if not all(math.isfinite(m) for m in (tl, ta, vl, va)):
            raise ValueError("Nonfinite metric")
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
        save(run / "epochs.json", history)
    if not trial:
        torch.save(model.state_dict(), run / "model.pt")
    save(
        run / "result.json",
        dict(
            method=method, strength=strength, seed=seed, test_acc=va, protocol=protocol, trial=trial
        ),
    )


def dp_forward(strength, seed, trial, ident):
    os.environ["DPMULT_NLP_BATCH"] = str(OUT.resolve())
    from scripts import nlp_batch

    upstream = Path(os.environ["DP_FORWARD_SOURCE"]).read_bytes().replace(b"\r\n", b"\n")
    blob = hashlib.sha1(b"blob " + str(len(upstream)).encode() + b"\0" + upstream).hexdigest()
    if blob != "902231696659700cc447230fed9ff010ef42cad9":
        raise ValueError("Unexpected upstream DP-Forward implementation")
    functions = [
        f
        for f in ast.parse(upstream).body
        if isinstance(f, ast.FunctionDef) and f.name in ("add_noise", "_max_norm_clip")
    ]
    namespace = {"torch": torch}
    exec(
        compile(ast.Module(body=functions, type_ignores=[]), "upstream/dp_noise.py", "exec"),
        namespace,
    )

    class AuthorRelease(AddGaussObfuscator):
        def forward(self, x):
            return namespace["add_noise"](x, self.sigma, self.clip_norm_c, True)

    def factory(dim, sigma, radius):
        return AuthorRelease(dim, sigma, 0, radius)

    cell = dict(
        id=ident,
        stage="external_embedding",
        family="bert",
        dataset="sst2",
        length=64,
        lr=2e-5,
        epochs=6,
        seed=seed,
        method="dp_forward_embedding",
        epsilon=strength,
        density=0.0,
        upstream_commit="6f97d3722975de36c26385d2e4b1163e02689ecc",
        noise_position="embedding",
        labels="clear",
        calibration="project analytic Gaussian single-release; sensitivity 2*train radius",
    )
    nlp_batch.worker(cell, smoke=trial, external_release=factory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", nargs=3)
    parser.add_argument("--trial", action="store_true")
    args = parser.parse_args()
    if args.worker:
        method, strength, seed = args.worker
        ident = f"{method}_{strength}_s{seed}"
        run = OUT / ("validation" if args.trial else "runs") / ident
        run.mkdir(parents=True, exist_ok=True)
        torch.set_num_threads(4)
        if not torch.cuda.is_available():
            raise RuntimeError("GPU unavailable")
        if method == "dpforward":
            dp_forward(int(strength), int(seed), args.trial, ident)
        else:
            vision_run(method, int(strength), int(seed), args.trial, run)
        return
    import fcntl

    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / "queue.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan = [
        (m, e, s)
        for s in (0, 1, 2)
        for m, levels in [
            ("laplace", (1000, 5000)),
            ("dlldp", (3, 5)),
            ("dpforward", (1000, 15000)),
        ]
        for e in levels
    ]
    jobs = [(m, e, 0, True) for m, e in [("laplace", 1000), ("dlldp", 5), ("dpforward", 1000)]] + [
        (*c, False) for c in plan
    ]
    done = 0
    for method, level, seed, trial in jobs:
        ident = f"{method}_{level}_s{seed}"
        run = OUT / ("validation" if trial else "runs") / ident
        if not (run / "result.json").exists():
            run.mkdir(parents=True, exist_ok=True)
            state = dict(
                state="trial" if trial else "training",
                completed=done,
                total=len(plan),
                current=ident,
            )
            save(OUT / "status.json", state)
            py = os.environ["BASELINE_NLP_PY"] if method == "dpforward" else sys.executable
            with (run / "worker.log").open("a") as log:
                cmd = [py, "-u", __file__, "--worker", method, str(level), str(seed)] + (
                    ["--trial"] if trial else []
                )
                rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
            if rc or not (run / "result.json").exists():
                save(OUT / "status.json", dict(state, error=rc, state_detail="stopped_on_error"))
                raise SystemExit(rc or 1)
        if not trial:
            done += 1
    save(
        OUT / "status.json", dict(state="completed", completed=done, total=len(plan), current=None)
    )


if __name__ == "__main__":
    main()
