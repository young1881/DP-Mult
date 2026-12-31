"""Vision training loop for Clean, Add-Gauss, Laplace, DL-LDP, and fixed dense DP-Mult.

Pipeline:
    image -> channel normalization -> flatten -> L2 sphere projection (radius s)
    -> perturbation mechanism (release Y) -> reshape -> (224x224 resize for ViT)
    -> classifier.

Matches the ESORICS paper setup (Section 6.1 and Appendix B): FP32 training,
SGD (batch 128, momentum 0.9, weight decay 5e-4, 5 warmup epochs, cosine decay),
with initial LR 0.1 for ResNet-18 (150 epochs) and 3e-5 / 1e-3 (backbone / head)
for ImageNet-pretrained ViT-B/16 (20 epochs).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler, TensorDataset
from tqdm import tqdm

from dpmult import privacy
from dpmult.cache import DiskCache
from dpmult.metrics import AverageMeter, accuracy, matrix_metrics, relative_distortion
from dpmult.obfuscators import (
    build_obfuscator,
    canonicalize_method_name,
)
from dpmult.utils import (
    BASELINE_KEYS,
    PAPER_PROTOCOL,
    budget_key,
    effective_delta,
    mechanism_metadata,
    ensure_dir,
    make_run_name,
    project_rows_l2,
    save_json,
    set_seed,
)
from dpmult.vision.data import compute_average_l2_norm, create_dataloaders
from dpmult.vision.models import (
    build_model,
    is_vit_model_name,
    split_classifier_params_for_optimizer,
)

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Mean training norms recorded at calibration, including the original ViT seed 0.
PAPER_RADII = {
    "cifar10_resnet18": (63.077084375,) * 3,
    "cifar100_resnet18": (65.2768,) * 3,
    "eurosat_resnet18": (40.66592900028935,) * 3,
    "cifar10_vit_b16": (68.7186, 68.71859078125, 68.71859078125),
    "cifar100_vit_b16": (71.133, 71.1329903125, 71.1329903125),
    "eurosat_vit_b16": (40.66595, 40.66592900028935, 40.66592900028935),
}


VISION_DEFAULTS: dict[str, Any] = {
    "dataset": None,
    "model": "resnet18",
    "method": None,
    "epsilon": None,
    "delta": 1e-5,
    "seed": 0,
    "epochs": None,  # resolved to 150 (ResNet-18) or 20 (ViT-B/16)
    "batch_size": 128,
    "test_batch_size": None,
    "num_workers": None,
    "split_seed": 42,
    "train_ratio": 0.8,
    "augment": "auto",  # basic for CIFAR, none for EuroSAT
    "normalize": "auto",  # cifar for ResNet-18 on CIFAR, imagenet elsewhere
    "lr_cls": 0.1,
    "lr_backbone": 3e-5,
    "lr_head": 1e-3,
    "weight_decay": 5e-4,
    "momentum": 0.9,
    "nesterov": True,
    "warmup_epochs": 5,
    "warmup_start_factor": 0.1,
    "min_lr": 0.0,
    "device": "cuda",
    "data_root": "./data",
    "out_dir": "./results/vision",
    "run_name": None,
    "use_cache": True,
    "cache_dir": None,
    "cache_releases": True,
    "download": True,
    "save_checkpoint": False,
    "radius_mode": "paper",
    "radius_value": None,
    "deterministic": False,
    "vit_pretrained": True,
    "progress": True,
}


def normalization_tensors(
    normalize_mode: str,
    channels: int,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    if normalize_mode == "none":
        mean = torch.zeros(channels, dtype=dtype, device=device)
        std = torch.ones(channels, dtype=dtype, device=device)
    elif normalize_mode == "cifar":
        mean = torch.tensor(CIFAR_MEAN, dtype=dtype, device=device)
        std = torch.tensor(CIFAR_STD, dtype=dtype, device=device)
    elif normalize_mode == "imagenet":
        mean = torch.tensor(IMAGENET_MEAN, dtype=dtype, device=device)
        std = torch.tensor(IMAGENET_STD, dtype=dtype, device=device)
    else:
        raise ValueError(f"Unsupported normalize mode: {normalize_mode}")

    if channels == 1 and mean.numel() > 1:
        mean, std = mean[:1], std[:1]
    if mean.numel() != channels or std.numel() != channels:
        raise ValueError("Normalization statistics must match image channels.")
    return mean, std


class ObfuscatedClassifier(nn.Module):
    """Wraps enclave-side projection + perturbation and GPU-side classifier."""

    def __init__(
        self,
        classifier: nn.Module,
        obfuscator: nn.Module,
        radius: float,
        image_shape: tuple[int, int, int],
        normalize_mode: str,
        resize_after_obf: int | None,
    ):
        super().__init__()
        self.classifier = classifier
        self.obfuscator = obfuscator
        self.release_rng = {}
        self.radius = float(radius)
        self.image_shape = image_shape
        self.normalize_mode = normalize_mode
        self.resize_after_obf = resize_after_obf

        mean, std = normalization_tensors(normalize_mode, image_shape[0])
        self.register_buffer("norm_mean", mean.reshape(1, -1, 1, 1), persistent=False)
        self.register_buffer("norm_std", std.reshape(1, -1, 1, 1), persistent=False)

    def _normalize_images(self, images: torch.Tensor) -> torch.Tensor:
        return (images - self.norm_mean) / self.norm_std

    def preprocess(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        flat = self._normalize_images(images).reshape(images.size(0), -1)
        x_tilde = project_rows_l2(flat, radius=self.radius)
        y = self.obfuscator(x_tilde, **self.release_rng)
        return x_tilde, y

    def classify_release(self, y_flat: torch.Tensor) -> torch.Tensor:
        images = y_flat.reshape(y_flat.size(0), *self.image_shape)
        if self.resize_after_obf is not None:
            images = F.interpolate(
                images,
                size=(self.resize_after_obf, self.resize_after_obf),
                mode="bilinear",
                align_corners=False,
            )
        return self.classifier(images)

    def forward(self, images: torch.Tensor, return_aux: bool = False):
        x_tilde, y = self.preprocess(images)
        logits = self.classify_release(y)
        if return_aux:
            return logits, {"x_tilde": x_tilde, "y": y}
        return logits


def merge_config_with_defaults(config: dict[str, Any]) -> argparse.Namespace:
    merged = VISION_DEFAULTS.copy()
    merged.update(config)
    return argparse.Namespace(**merged)


def resolve_device(device_arg: str) -> torch.device:
    desired = device_arg.lower()
    if desired == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(desired)


def resolve_normalize_mode(normalize: str, dataset: str, model_name: str) -> str:
    if normalize != "auto":
        return normalize
    if is_vit_model_name(model_name) or dataset.lower() == "eurosat":
        return "imagenet"
    return "cifar"


def resolve_augment_mode(augment: str, dataset: str) -> str:
    if augment != "auto":
        return augment
    return "none" if dataset.lower() == "eurosat" else "basic"


def resolve_resize_after_obf(model_name: str) -> int | None:
    return 224 if is_vit_model_name(model_name) else None


def resolve_radius_cached(
    cache: DiskCache,
    dataset: str,
    augment: str,
    split_seed: int,
    train_ratio: float,
    radius_mode: str,
    radius_value: float | None,
    input_dim: int,
    train_dataset,
    num_workers: int,
    normalize_mean: torch.Tensor,
    normalize_std: torch.Tensor,
) -> tuple[str, float]:
    if radius_value is not None:
        return "manual", float(radius_value)
    if radius_mode == "sqrt_dim":
        return "sqrt_dim", math.sqrt(float(input_dim))
    if radius_mode != "avg_norm":
        raise ValueError(f"Unsupported radius_mode: {radius_mode}")

    desc = {
        "dataset": dataset,
        "augment": augment,
        "split_seed": int(split_seed),
        "train_ratio": float(train_ratio),
        "input_dim": int(input_dim),
        "mean": [round(float(v), 8) for v in normalize_mean.tolist()],
        "std": [round(float(v), 8) for v in normalize_std.tolist()],
    }

    def _compute() -> dict[str, Any]:
        avg = compute_average_l2_norm(
            train_dataset,
            batch_size=1024,
            num_workers=max(0, num_workers),
            normalize_mean=normalize_mean,
            normalize_std=normalize_std,
        )
        return {"radius_value": float(avg)}

    payload, _ = cache.get_or_compute("vision_radius", desc, _compute)
    return "avg_norm", float(payload["radius_value"])


def calibrate_sigma(
    method: str,
    epsilon: float | None,
    delta: float,
    radius_s: float,
    input_dim: int = 3072,
) -> tuple[float, float | None, float | None]:
    """Return ``(mechanism_param, l2_sensitivity, epsilon_chi)``."""
    if method == "Clean":
        return 0.0, None, None
    if epsilon is None:
        raise ValueError(f"Method '{method}' requires --epsilon.")
    l2_sens = 2.0 * float(radius_s)
    eps_chi = privacy.epsilon_to_epsilon_chi(epsilon, radius_s)
    if method == "Add-Gauss":
        param = privacy.analytic_gaussian_sigma(epsilon, delta, l2_sens)
    elif method == "Laplace":
        param = privacy.laplace_l1_scale(epsilon, input_dim=input_dim, radius_s=radius_s)
    elif method == "DL-LDP":
        param = privacy.dlldp_piecewise_alpha(epsilon, delta, input_dim=input_dim)
    elif method == "DP-Mult":
        param = privacy.dpmult_sigma(epsilon, delta, radius_s=radius_s)
    else:
        raise ValueError(f"Unsupported method: {method}")
    return float(param), l2_sens if method in ("Add-Gauss", "DP-Mult") else None, eps_chi


def build_optimizer(args: argparse.Namespace, model: ObfuscatedClassifier) -> torch.optim.Optimizer:
    param_groups: list[dict[str, Any]] = []
    cls_groups = split_classifier_params_for_optimizer(model.classifier, model_name=args.model)
    if "backbone" in cls_groups and "head" in cls_groups:
        if cls_groups["backbone"]:
            param_groups.append(
                {
                    "params": cls_groups["backbone"],
                    "lr": float(args.lr_backbone),
                    "weight_decay": float(args.weight_decay),
                }
            )
        if cls_groups["head"]:
            param_groups.append(
                {
                    "params": cls_groups["head"],
                    "lr": float(args.lr_head),
                    "weight_decay": float(args.weight_decay),
                }
            )
    else:
        param_groups.append(
            {
                "params": cls_groups["classifier"],
                "lr": float(args.lr_cls),
                "weight_decay": float(args.weight_decay),
            }
        )
    return torch.optim.SGD(
        param_groups,
        momentum=float(args.momentum),
        nesterov=bool(args.nesterov),
    )


def build_scheduler(args: argparse.Namespace, optimizer: torch.optim.Optimizer):
    warmup_epochs = max(0, int(args.warmup_epochs))
    t_max = max(1, int(args.epochs) - warmup_epochs)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=t_max, eta_min=float(args.min_lr)
    )
    if warmup_epochs == 0:
        return cosine
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=float(args.warmup_start_factor),
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )


@torch.no_grad()
def build_cached_release_loader(
    model: ObfuscatedClassifier,
    loader: DataLoader,
    device: torch.device,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    """Algorithm 1: compute one release Y = X_tilde @ W per record under fixed preprocessing."""
    model.eval()
    ys: list[torch.Tensor] = []
    ts: list[torch.Tensor] = []
    for images, labels in loader:
        _, y = model.preprocess(images.to(device, non_blocking=True))
        ys.append(y)
        ts.append(labels.to(device))
    dataset = TensorDataset(torch.cat(ys, dim=0), torch.cat(ts, dim=0))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def train_one_epoch(
    model: ObfuscatedClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    from_cached_releases: bool = False,
) -> tuple[float, float]:
    model.train()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    for batch_x, labels in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model.classify_release(batch_x) if from_cached_releases else model(batch_x)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        bs = labels.size(0)
        loss_meter.update(loss.item(), bs)
        acc_meter.update(accuracy(logits.detach(), labels), bs)
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate(
    model: ObfuscatedClassifier,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    *,
    from_cached_releases: bool = False,
) -> tuple[float, float]:
    model.eval()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    for batch_x, labels in loader:
        batch_x = batch_x.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model.classify_release(batch_x) if from_cached_releases else model(batch_x)
        loss = criterion(logits, labels)
        bs = labels.size(0)
        loss_meter.update(loss.item(), bs)
        acc_meter.update(accuracy(logits, labels), bs)
    return loss_meter.avg, acc_meter.avg


def baseline_seeds(args, epoch, split):
    """Replay the independent per-epoch streams used by the two new vision baselines."""

    def stream(*parts):
        digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
        return int.from_bytes(digest[:8], "little") % (2**63)

    task = f"{args.dataset}_{args.model}"
    prefix = f"F2_{task}_{BASELINE_KEYS[args.method]}"
    run = f"{prefix}_e{budget_key(args.epsilon)}_s{args.seed}"
    seeds = {k: stream(run, epoch, split, k) for k in ("noise", "input_dropout")}
    for k in ("order", "augment", "model_dropout"):
        seeds[k] = stream(task, args.seed, epoch, split, k)
    if task == "cifar100_resnet18" and split == "train":
        seeds["order"] = seeds["augment"] = args.seed * 1000000 + epoch + 7777
    return seeds


def baseline_loader(args, model, loader, device, epoch, split):
    seeds = baseline_seeds(args, epoch, split)
    model.release_rng = {"generator": torch.Generator(device=device).manual_seed(seeds["noise"])}
    if args.method == "DL-LDP":
        model.release_rng["dropout_generator"] = torch.Generator(device=device).manual_seed(
            seeds["input_dropout"]
        )
    if device.type == "cuda":
        torch.cuda.manual_seed(seeds["model_dropout"])
    order = torch.Generator().manual_seed(seeds["order"])
    train = split == "train"
    if train and args.dataset == "cifar100" and args.model == "resnet18":
        # The original sampler shared its first draw with the worker initializer.
        torch.empty((), dtype=torch.int64).random_(generator=order)
    return DataLoader(
        loader.dataset,
        batch_size=loader.batch_size,
        sampler=RandomSampler(loader.dataset, generator=order) if train else None,
        generator=torch.Generator().manual_seed(seeds["augment"]),
        num_workers=loader.num_workers,
        pin_memory=loader.pin_memory,
    )


def run_experiment(config: argparse.Namespace | dict[str, Any]) -> dict[str, Any]:
    args = merge_config_with_defaults(config) if isinstance(config, dict) else config
    if args.dataset is None or args.method is None:
        raise ValueError("dataset and method must be provided.")
    args.method = canonicalize_method_name(args.method)
    if args.method == "Clean" and args.epsilon is not None:
        raise ValueError("Omit epsilon for the Clean reference.")
    delta = effective_delta(args.method, args.delta)
    if args.epochs is None:
        args.epochs = 20 if is_vit_model_name(args.model) else 150

    if args.test_batch_size is None:
        args.test_batch_size = 128 if args.model == "vit_b16" or args.dataset == "eurosat" else 256
    if args.num_workers is None:
        workers = {"cifar10": 8, "cifar100": 3, "eurosat": 0}
        args.num_workers = 4 if args.model == "vit_b16" else workers[args.dataset]
    set_seed(args.seed, deterministic=bool(args.deterministic))
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = not bool(args.deterministic)

    resolved_augment = resolve_augment_mode(args.augment, args.dataset)
    resolved_normalize = resolve_normalize_mode(args.normalize, args.dataset, args.model)
    train_loader, test_loader, spec = create_dataloaders(
        dataset=args.dataset,
        batch_size=int(args.batch_size),
        test_batch_size=int(args.test_batch_size),
        data_root=args.data_root,
        num_workers=int(args.num_workers),
        download=bool(args.download),
        pin_memory=device.type == "cuda",
        split_seed=int(args.split_seed),
        train_ratio=float(args.train_ratio),
        augment=resolved_augment,
    )

    norm_mean, norm_std = normalization_tensors(resolved_normalize, spec.channels)
    cache_dir = args.cache_dir or str(Path(args.out_dir) / ".dpmult_cache")
    cache = DiskCache(cache_dir, enabled=bool(args.use_cache))
    if (
        args.radius_mode == "paper"
        and args.radius_value is None
        and args.normalize == "auto"
        and args.split_seed == 42
        and args.train_ratio == 0.8
    ):
        radii = PAPER_RADII[f"{args.dataset}_{args.model}"]
        resolved_radius_mode, radius_s = (
            "paper",
            radii[0 if args.seed == 0 and args.method not in BASELINE_KEYS else 1],
        )
    else:
        # Keep statistics collection independent of network initialization and data order.
        with torch.random.fork_rng(devices=[]):
            resolved_radius_mode, radius_s = resolve_radius_cached(
                cache=cache,
                dataset=args.dataset,
                augment=resolved_augment,
                split_seed=int(args.split_seed),
                train_ratio=float(args.train_ratio),
                radius_mode="avg_norm" if args.radius_mode == "paper" else args.radius_mode,
                radius_value=args.radius_value,
                input_dim=spec.input_dim,
                train_dataset=train_loader.dataset,
                num_workers=int(args.num_workers),
                normalize_mean=norm_mean,
                normalize_std=norm_std,
            )

    effective_sigma, l2_sens, eps_chi = calibrate_sigma(
        method=args.method,
        epsilon=args.epsilon,
        delta=delta,
        radius_s=radius_s,
        input_dim=spec.input_dim,
    )

    classifier = build_model(
        model_name=args.model,
        in_channels=spec.channels,
        num_classes=spec.num_classes,
        vit_pretrained=bool(args.vit_pretrained),
    )
    obfuscator = build_obfuscator(
        method=args.method,
        input_dim=spec.input_dim,
        sigma=effective_sigma,
        clip_norm_c=radius_s,
    )
    model = ObfuscatedClassifier(
        classifier=classifier,
        obfuscator=obfuscator,
        radius=radius_s,
        image_shape=spec.image_shape,
        normalize_mode=resolved_normalize,
        resize_after_obf=resolve_resize_after_obf(args.model),
    ).to(device)

    optimizer = build_optimizer(args, model)
    scheduler = build_scheduler(args, optimizer)
    criterion = nn.CrossEntropyLoss()

    # Cache one release per record when preprocessing is deterministic and W is fixed (Algorithm 1).
    use_release_cache = (
        bool(args.cache_releases)
        and resolved_augment == "none"
        and not model.obfuscator.resamples_each_forward
    )
    if use_release_cache:
        active_train_loader = build_cached_release_loader(
            model, train_loader, device, int(args.batch_size), shuffle=True
        )
        active_test_loader = build_cached_release_loader(
            model, test_loader, device, int(args.test_batch_size), shuffle=False
        )
    else:
        active_train_loader, active_test_loader = train_loader, test_loader

    run_root = ensure_dir(args.out_dir)
    run_name = args.run_name or make_run_name(
        dataset=args.dataset,
        model=args.model,
        method=args.method,
        seed=int(args.seed),
        epsilon=args.epsilon,
        delta=delta,
    )
    run_dir = ensure_dir(run_root / run_name)

    sample_images, _ = next(iter(test_loader))
    sample_images = sample_images[: min(256, sample_images.size(0))].to(device)
    with torch.no_grad():
        projected, released = model.preprocess(sample_images)
        rel_dist = relative_distortion(projected, released)

    epoch_rows: list[dict[str, Any]] = []
    best_test_acc = -1.0
    best_epoch = 0
    t0 = time.time()

    desc = f"{args.dataset}/{args.model}/{args.method} seed={args.seed}"
    for epoch in tqdm(range(1, int(args.epochs) + 1), desc=desc, disable=not bool(args.progress)):
        if args.method in BASELINE_KEYS:
            active_train_loader = baseline_loader(args, model, train_loader, device, epoch, "train")
        train_loss, train_acc = train_one_epoch(
            model,
            active_train_loader,
            criterion,
            optimizer,
            device,
            from_cached_releases=use_release_cache,
        )
        if args.method in BASELINE_KEYS:
            active_test_loader = baseline_loader(args, model, test_loader, device, epoch, "test")
        test_loss, test_acc = evaluate(
            model,
            active_test_loader,
            criterion,
            device,
            from_cached_releases=use_release_cache,
        )
        scheduler.step()
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_epoch = epoch
            if args.save_checkpoint:
                torch.save(
                    {"epoch": epoch, "model_state_dict": model.state_dict()},
                    run_dir / "checkpoint_best.pt",
                )
        epoch_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_loss": test_loss,
                "test_acc": test_acc,
            }
        )

    elapsed = time.time() - t0
    if args.save_checkpoint:
        torch.save(
            {"epoch": int(args.epochs), "model_state_dict": model.state_dict()},
            run_dir / "checkpoint_final.pt",
        )

    w_stats = matrix_metrics(model.obfuscator.get_weight_matrix(), compute_condition=False)
    final_metrics = {
        "dataset": args.dataset,
        "model": args.model,
        "method": args.method,
        "seed": int(args.seed),
        "epsilon": args.epsilon,
        "delta": delta,
        "epsilon_chi": eps_chi,
        "radius_s": radius_s,
        **mechanism_metadata(args.method, effective_sigma),
        "best_epoch": best_epoch,
        "best_test_acc": best_test_acc,
        "final_test_acc": epoch_rows[-1]["test_acc"],
        "final_train_acc": epoch_rows[-1]["train_acc"],
        "relative_distortion": rel_dist,
        "cached_releases": use_release_cache,
        "w_fro_norm_diff": w_stats["w_fro_norm_diff"],
        "elapsed_seconds": elapsed,
        "run_dir": str(run_dir),
    }

    cfg = vars(args).copy()
    cfg.update(
        protocol=PAPER_PROTOCOL,
        delta=delta,
        resolved_augment=resolved_augment,
        resolved_normalize_mode=resolved_normalize,
        resolved_radius_mode=resolved_radius_mode,
        privacy_radius_s=radius_s,
        l2_sensitivity=l2_sens if args.method in ("Add-Gauss", "DP-Mult") else None,
        l1_sensitivity=2 * math.sqrt(spec.input_dim) * radius_s
        if args.method == "Laplace"
        else None,
        **mechanism_metadata(args.method, effective_sigma),
        epsilon_chi=eps_chi,
        input_dim=spec.input_dim,
        num_classes=spec.num_classes,
    )
    save_json(run_dir / "config.json", cfg)
    with (run_dir / "epoch_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(epoch_rows[0].keys()))
        writer.writeheader()
        writer.writerows(epoch_rows)
    save_json(run_dir / "final_metrics.json", final_metrics)

    return {"config": cfg, "run_dir": str(run_dir), "final_metrics": final_metrics}
