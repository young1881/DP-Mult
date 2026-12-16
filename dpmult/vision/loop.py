"""Vision training loop: input-level release + classifier training.

Pipeline (matches the paper's vision setup):
    image -> channel normalization -> flatten -> row projection onto the
    sphere of radius s -> obfuscator (release Y) -> reshape -> (resize for
    ViT) -> classifier.

The released object Y is the only thing the untrusted side sees, at training
and test time alike. Noise mechanisms are calibrated from (epsilon, delta)
with worst-case sensitivity Delta_2 = 2s by the analytic Gaussian mechanism.
"""

from __future__ import annotations

import argparse
import csv
import math
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import amp
from tqdm import tqdm

from dpmult import privacy
from dpmult.cache import DiskCache
from dpmult.metrics import AverageMeter, accuracy, matrix_metrics, relative_distortion
from dpmult.obfuscators import (
    MULTIPLICATIVE_METHODS,
    AddGaussObfuscator,
    DPMultAdaptObfuscator,
    build_obfuscator,
    canonicalize_method_name,
)
from dpmult.utils import ensure_dir, make_run_name, project_rows_l2, save_json, set_seed
from dpmult.vision.data import (
    compute_average_l2_norm,
    create_dataloaders,
    estimate_input_residual_covariance_diag,
)
from dpmult.vision.models import (
    build_model,
    is_vit_model_name,
    split_classifier_params_for_optimizer,
)

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


VISION_DEFAULTS: dict[str, Any] = {
    "dataset": None,
    "model": None,
    "method": None,
    "epsilon": None,
    "delta": 1e-5,
    "privacy_radius_s": None,
    "privacy_sensitivity_mode": "radius",
    "privacy_sensitivity_value": 1.0,
    "sparsity": 0.0,
    "seed": 0,
    "epochs": 150,
    "batch_size": 128,
    "test_batch_size": None,
    "num_workers": 2,
    "split_seed": 42,
    "train_ratio": 0.8,
    "augment": "basic",
    "normalize": "auto",
    "project_input": True,
    "lr_cls": 0.1,
    "lr_backbone": None,
    "lr_head": None,
    "lr_obf": 1e-3,
    "weight_decay": 5e-4,
    "weight_decay_obf": 0.0,
    "optimizer": "sgd",
    "momentum": 0.9,
    "nesterov": True,
    "scheduler": "cosine",
    "warmup_epochs": 5,
    "warmup_start_factor": 0.1,
    "min_lr": 0.0,
    "label_smoothing": 0.0,
    "amp": False,
    "device": "cuda",
    "data_root": "./data",
    "out_dir": "./results/runs",
    "run_name": None,
    "diagnostics": True,
    "use_cache": True,
    "cache_dir": None,
    "download": True,
    "save_checkpoint": False,
    "radius_mode": "avg_norm",
    "radius_value": None,
    "distortion_batch_size": 256,
    "distortion_samples": 4,
    "clean_baseline_best_acc": None,
    "clean_baseline_final_acc": None,
    "deterministic": False,
    "cond_max_dim": 1024,
    "progress": True,
    "cudnn_benchmark": True,
    "vit_pretrained": True,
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
        mean = mean[:1]
        std = std[:1]
    if mean.numel() != channels or std.numel() != channels:
        raise ValueError("Normalization statistics must match image channels.")
    return mean, std


class ObfuscatedClassifier(nn.Module):
    def __init__(
        self,
        classifier: nn.Module,
        obfuscator: nn.Module,
        radius: float,
        image_shape: tuple[int, int, int],
        project_input: bool,
        normalize_mode: str,
        resize_after_obf: int | None,
    ):
        super().__init__()
        self.classifier = classifier
        self.obfuscator = obfuscator
        self.radius = float(radius)
        self.image_shape = image_shape
        self.project_input = bool(project_input)
        self.normalize_mode = normalize_mode
        self.resize_after_obf = resize_after_obf

        channels = image_shape[0]
        mean, std = normalization_tensors(normalize_mode, channels)

        self.register_buffer("norm_mean", mean.reshape(1, -1, 1, 1), persistent=False)
        self.register_buffer("norm_std", std.reshape(1, -1, 1, 1), persistent=False)

    def _normalize_images(self, images: torch.Tensor) -> torch.Tensor:
        return (images - self.norm_mean) / self.norm_std

    def _denormalize_images(self, images: torch.Tensor) -> torch.Tensor:
        return images * self.norm_std + self.norm_mean

    def preprocess(self, images: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        normalized_images = self._normalize_images(images)
        flat = normalized_images.reshape(images.size(0), -1)
        if self.project_input:
            x_tilde = project_rows_l2(flat, radius=self.radius)
        else:
            x_tilde = flat
        y = self.obfuscator(x_tilde)
        if hasattr(self.obfuscator, "prepare_input"):
            x_tilde = self.obfuscator.prepare_input(x_tilde)
        return x_tilde, y

    def _post_obfuscation_image(
        self, obfuscated_flat: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        images = obfuscated_flat.reshape(batch_size, *self.image_shape)
        if self.resize_after_obf is not None:
            images = F.interpolate(
                images,
                size=(self.resize_after_obf, self.resize_after_obf),
                mode="bilinear",
                align_corners=False,
            )
        return images

    def forward(self, images: torch.Tensor, return_aux: bool = False):
        x_tilde, y = self.preprocess(images)
        classifier_input = self._post_obfuscation_image(y, batch_size=images.size(0))
        logits = self.classifier(classifier_input)
        if return_aux:
            return logits, {"x_tilde": x_tilde, "y": y, "classifier_input": classifier_input}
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


def resolve_radius(
    radius_mode: str,
    radius_value: float | None,
    input_dim: int,
    train_dataset,
    num_workers: int,
    normalize_mean: torch.Tensor | None = None,
    normalize_std: torch.Tensor | None = None,
) -> tuple[str, float]:
    if radius_value is not None:
        return "manual", float(radius_value)
    if radius_mode == "manual":
        raise ValueError("radius_mode=manual requires --radius-value")
    if radius_mode == "sqrt_dim":
        return "sqrt_dim", math.sqrt(float(input_dim))
    if radius_mode == "avg_norm":
        avg = compute_average_l2_norm(
            train_dataset,
            batch_size=1024,
            num_workers=max(0, num_workers),
            normalize_mean=normalize_mean,
            normalize_std=normalize_std,
        )
        return "avg_norm", float(avg)
    raise ValueError(f"Unsupported radius_mode: {radius_mode}")


def _round_list(values, ndigits: int = 8) -> list[float]:
    return [round(float(v), ndigits) for v in values]


def _norm_descriptor(normalize_mean, normalize_std):
    mean = _round_list(normalize_mean.tolist()) if normalize_mean is not None else None
    std = _round_list(normalize_std.tolist()) if normalize_std is not None else None
    return mean, std


def make_calibration_cache(args: argparse.Namespace) -> DiskCache:
    """Build the DiskCache for radius / sigma_X_diag memoization."""
    if not bool(getattr(args, "use_cache", True)):
        return DiskCache(None, enabled=False)
    cache_dir = getattr(args, "cache_dir", None)
    if cache_dir is None or str(cache_dir).strip() == "":
        cache_dir = str(Path(args.out_dir) / ".dpmult_cache")
    return DiskCache(cache_dir, enabled=True)


def radius_descriptor(args, input_dim, normalize_mean, normalize_std) -> dict[str, Any]:
    mean, std = _norm_descriptor(normalize_mean, normalize_std)
    return {
        "dataset": args.dataset,
        "normalize_mean": mean,
        "normalize_std": std,
        "augment": args.augment,
        "split_seed": int(args.split_seed),
        "train_ratio": float(args.train_ratio),
        "radius_mode": args.radius_mode,
        "radius_value": None if args.radius_value is None else round(float(args.radius_value), 10),
        "input_dim": int(input_dim),
    }


def resolve_radius_cached(
    cache: DiskCache,
    args,
    input_dim: int,
    train_dataset,
    normalize_mean,
    normalize_std,
) -> tuple[str, float]:
    """resolve_radius with a disk cache so avg_norm scans run once per dataset."""
    desc = radius_descriptor(args, input_dim, normalize_mean, normalize_std)

    def _compute():
        mode, value = resolve_radius(
            radius_mode=args.radius_mode,
            radius_value=args.radius_value,
            input_dim=input_dim,
            train_dataset=train_dataset,
            num_workers=args.num_workers,
            normalize_mean=normalize_mean,
            normalize_std=normalize_std,
        )
        return {"radius_mode": mode, "radius_value": float(value)}

    payload, _ = cache.get_or_compute("radius", desc, _compute)
    return str(payload["radius_mode"]), float(payload["radius_value"])


def sigma_x_descriptor(args, input_dim, radius_s, normalize_mean, normalize_std) -> dict[str, Any]:
    mean, std = _norm_descriptor(normalize_mean, normalize_std)
    return {
        "dataset": args.dataset,
        "normalize_mean": mean,
        "normalize_std": std,
        "radius_s": round(float(radius_s), 10),
        "project_input": True,
        "augment": args.augment,
        "split_seed": int(args.split_seed),
        "train_ratio": float(args.train_ratio),
        "input_dim": int(input_dim),
    }


def get_sigma_X_diag_cached(
    cache: DiskCache,
    args,
    train_dataset,
    input_dim: int,
    radius_s: float,
    normalize_mean,
    normalize_std,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Estimate (and cache) the per-coordinate residual variance vector."""
    desc = sigma_x_descriptor(args, input_dim, radius_s, normalize_mean, normalize_std)

    def _compute():
        t = estimate_input_residual_covariance_diag(
            train_dataset,
            radius=radius_s,
            num_workers=max(0, args.num_workers),
            project_input=True,
            normalize_mean=normalize_mean,
            normalize_std=normalize_std,
        )
        return t.detach().to(dtype=torch.float64).tolist()

    values, _ = cache.get_or_compute("sigma_X_diag", desc, _compute)
    return torch.tensor(values, dtype=torch.float32), desc


def calibrate_sigma_from_budget(
    args: argparse.Namespace,
    train_dataset,
    input_dim: int,
    radius: float,
    normalize_mean: torch.Tensor | None = None,
    normalize_std: torch.Tensor | None = None,
    cache: DiskCache | None = None,
) -> dict[str, Any]:
    """Resolve the mechanism noise scale from (epsilon, delta)."""
    if cache is None:
        cache = DiskCache(None, enabled=False)

    out: dict[str, Any] = {
        "sigma": 0.0,
        "calibrated": False,
        "epsilon": None,
        "delta": None,
        "realized_f_init": None,
        "l2_sensitivity": None,
        "dpmult_sensitivity": None,
        "privacy_sensitivity_mode": getattr(args, "privacy_sensitivity_mode", "radius"),
        "privacy_sensitivity_value": getattr(args, "privacy_sensitivity_value", None),
        "dpmult_calibration_report": None,
        "notes": "no privacy budget provided",
    }
    if args.epsilon is None:
        if args.method != "Clean":
            raise ValueError(
                f"Method '{args.method}' requires --epsilon (all noise scales are "
                "calibrated from the privacy budget)."
            )
        return out

    epsilon = float(args.epsilon)
    delta = float(args.delta)
    radius_s = float(args.privacy_radius_s) if args.privacy_radius_s is not None else float(radius)
    sensitivity_mode = str(getattr(args, "privacy_sensitivity_mode", "radius"))
    sensitivity_value = float(getattr(args, "privacy_sensitivity_value", 1.0))
    if sensitivity_mode == "manual":
        if sensitivity_value < 0:
            raise ValueError("--privacy-sensitivity-value must be >= 0")
        l2_sens = sensitivity_value
        sensitivity_note = f"manual sensitivity={sensitivity_value}"
    elif sensitivity_mode == "radius":
        # Worst-case sensitivity: rows are bounded to the privacy radius s, so
        # the L2 diameter between any two inputs is 2s. All mechanisms share
        # the same clip radius s and the same sensitivity 2s.
        l2_sens = 2.0 * radius_s
        sensitivity_note = f"radius_s={radius_s} (sensitivity=2*s, worst-case diameter)"
    else:
        raise ValueError(f"Unsupported privacy_sensitivity_mode: {sensitivity_mode}")

    out.update(
        calibrated=True,
        epsilon=epsilon,
        delta=delta,
        l2_sensitivity=l2_sens,
        dpmult_sensitivity=l2_sens,
        privacy_sensitivity_mode=sensitivity_mode,
        privacy_sensitivity_value=sensitivity_value if sensitivity_mode == "manual" else None,
        notes=f"epsilon-mode, radius_s={radius_s}, {sensitivity_note}",
    )

    if args.method == "Clean":
        out["notes"] += " | Clean ignores epsilon"
        return out

    if args.method == "Add-Gauss":
        out["sigma"] = privacy.analytic_gaussian_sigma(
            epsilon=epsilon,
            delta=delta,
            l2_sensitivity=l2_sens,
        )
        return out

    if args.method in MULTIPLICATIVE_METHODS:
        # Isotropic regime calibration:
        # Dense:  sigma_C = analytic_gaussian_sigma(eps, delta, ||Delta||_2) / s
        # Sparse: sigma_C = analytic_gaussian_sigma(...) / (s * sqrt(sparsity))
        effective_sparsity = float(args.sparsity) if args.sparsity > 0 else 1.0
        sigma_C = privacy.dpmult_isotropic_sigma(
            epsilon=epsilon,
            delta=delta,
            l2_sensitivity=l2_sens,
            radius_s=radius_s,
            sparsity=effective_sparsity,
        )
        # Get sigma_X_diag to verify the isotropic condition and for m(W) tracking.
        sigma_X_diag, _ = get_sigma_X_diag_cached(
            cache=cache,
            args=args,
            train_dataset=train_dataset,
            input_dim=int(input_dim),
            radius_s=radius_s,
            normalize_mean=normalize_mean,
            normalize_std=normalize_std,
        )
        iso_check = privacy.verify_isotropic_condition(
            sigma_C=sigma_C,
            radius_s=radius_s,
            sigma_X_diag=sigma_X_diag,
            threshold_ratio=10.0,
            sparsity=effective_sparsity,
        )
        iso_note = (
            f"isotropic check: min_ratio={iso_check['min_ratio']:.2f}, "
            f"median_ratio={iso_check['median_ratio']:.2f}, "
            f"satisfied={iso_check['satisfied']}"
            f" (sparsity={effective_sparsity},"
            f" correction=x{1.0 / math.sqrt(effective_sparsity):.3f})"
        )
        if not iso_check["satisfied"]:
            warnings.warn(
                f"Isotropic regime assumption may not hold: "
                f"effective_mechanism_var / max(eta_k^2) = {iso_check['min_ratio']:.2f} < 10. "
                f"The privacy guarantee is still valid, but the simplified "
                f"isotropic calibration may be conservative.",
                stacklevel=2,
            )
        out.update(
            sigma=sigma_C,
            dpmult_calibration_report={
                "calibrator": "isotropic_analytic_gaussian",
                "l2_sensitivity": l2_sens,
                "radius_s": radius_s,
                "sigma_C": sigma_C,
                "sparsity": effective_sparsity,
                "sparsity_correction": 1.0 / math.sqrt(effective_sparsity),
                "isotropic_condition": iso_check,
            },
        )
        out["notes"] += f" | {iso_note}"
        return out

    raise ValueError(f"Unsupported method for epsilon-mode calibration: {args.method}")


def resolve_normalize_mode(normalize: str, dataset: str, model_name: str) -> str:
    if normalize != "auto":
        return normalize
    if is_vit_model_name(model_name) or dataset.lower() == "eurosat":
        return "imagenet"
    if dataset.lower() in {"cifar10", "cifar100"}:
        return "cifar"
    return "none"


def resolve_resize_after_obf(model_name: str) -> int | None:
    # The obfuscation acts on the 32x32 tensor; ViT-B/16 consumes 224x224, so
    # the released image is bilinearly resized after the mechanism.
    return 224 if is_vit_model_name(model_name) else None


def build_optimizer(args: argparse.Namespace, model: ObfuscatedClassifier) -> torch.optim.Optimizer:
    param_groups: list[dict[str, Any]] = []
    cls_groups = split_classifier_params_for_optimizer(model.classifier, model_name=args.model)
    if "backbone" in cls_groups and "head" in cls_groups:
        backbone_lr = args.lr_backbone if args.lr_backbone is not None else 3e-5
        head_lr = args.lr_head if args.lr_head is not None else 1e-3
        if len(cls_groups["backbone"]) > 0:
            param_groups.append(
                {
                    "params": cls_groups["backbone"],
                    "lr": backbone_lr,
                    "weight_decay": args.weight_decay,
                    "group_name": "classifier_backbone",
                }
            )
        if len(cls_groups["head"]) > 0:
            param_groups.append(
                {
                    "params": cls_groups["head"],
                    "lr": head_lr,
                    "weight_decay": args.weight_decay,
                    "group_name": "classifier_head",
                }
            )
    else:
        cls_params = cls_groups.get("classifier", [])
        if len(cls_params) > 0:
            param_groups.append(
                {
                    "params": cls_params,
                    "lr": args.lr_cls,
                    "weight_decay": args.weight_decay,
                    "group_name": "classifier",
                }
            )
    obf_params = [p for p in model.obfuscator.parameters() if p.requires_grad]
    if len(obf_params) > 0:
        param_groups.append(
            {
                "params": obf_params,
                "lr": args.lr_obf,
                "weight_decay": args.weight_decay_obf,
                "group_name": "obfuscator",
            }
        )
    if len(param_groups) == 0:
        raise RuntimeError("No trainable parameters found for optimizer.")
    if args.optimizer == "sgd":
        return torch.optim.SGD(param_groups, momentum=args.momentum, nesterov=args.nesterov)
    if args.optimizer == "adamw":
        return torch.optim.AdamW(param_groups)
    return torch.optim.Adam(param_groups)


def build_scheduler(args: argparse.Namespace, optimizer: torch.optim.Optimizer):
    main_scheduler = None
    if args.scheduler == "cosine":
        t_max = max(1, args.epochs - max(0, args.warmup_epochs))
        main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=t_max, eta_min=args.min_lr
        )
    elif args.scheduler != "none":
        raise ValueError(f"Unsupported scheduler: {args.scheduler}")
    warmup_epochs = max(0, int(args.warmup_epochs))
    if warmup_epochs == 0:
        return main_scheduler
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=float(args.warmup_start_factor),
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    if main_scheduler is None:
        return warmup
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, main_scheduler],
        milestones=[warmup_epochs],
    )


def train_one_epoch(
    model: ObfuscatedClassifier,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
) -> tuple[float, float]:
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        batch_size = labels.size(0)
        loss_meter.update(loss.item(), batch_size)
        acc_meter.update(accuracy(logits.detach(), labels), batch_size)
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate(
    model: ObfuscatedClassifier,
    loader,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
) -> tuple[float, float]:
    model.eval()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, labels)
        batch_size = labels.size(0)
        loss_meter.update(loss.item(), batch_size)
        acc_meter.update(accuracy(logits, labels), batch_size)
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate_relative_distortion(
    model: ObfuscatedClassifier,
    fixed_images: torch.Tensor,
    num_samples: int,
) -> tuple[float, float]:
    model.eval()
    sample_count = max(1, int(num_samples))
    values: list[float] = []
    for _ in range(sample_count):
        _, aux = model(fixed_images, return_aux=True)
        values.append(relative_distortion(aux["x_tilde"], aux["y"]))
    mean_val = float(sum(values) / len(values))
    if len(values) < 2:
        return mean_val, 0.0
    std_val = float(torch.tensor(values, dtype=torch.float32).std(unbiased=False).item())
    return mean_val, std_val


def prepare_fixed_eval_batch(test_loader, batch_size: int, device: torch.device) -> torch.Tensor:
    images, _ = next(iter(test_loader))
    batch = images[:batch_size]
    return batch.to(device)


def _to_hwc(image_chw: torch.Tensor) -> np.ndarray:
    arr = image_chw.detach().cpu().float().numpy()
    if arr.shape[0] == 1:
        return arr[0]
    return np.transpose(arr, (1, 2, 0))


@torch.no_grad()
def _realize_obfuscation(
    model: ObfuscatedClassifier, images: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (x_tilde, y) with the obfuscator in TRAIN mode so stochastic
    noise is realised for visualisation and diagnostics."""
    was_model_training = model.training
    was_obf_training = model.obfuscator.training
    model.eval()
    model.obfuscator.train()
    try:
        with torch.no_grad():
            x_tilde, y = model.preprocess(images)
    finally:
        model.train(was_model_training)
        model.obfuscator.train(was_obf_training)
    return x_tilde, y


def save_obfuscation_example_plot(
    model: ObfuscatedClassifier,
    sample_images: torch.Tensor,
    path: Path,
    num_samples: int = 10,
) -> str:
    """5-column release visualisation per image row:
    X_tilde (denorm) | Y (denorm) | Diff (denorm) | X_tilde (raw) | Y (raw).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    n = min(num_samples, sample_images.size(0))
    x_tilde, y = _realize_obfuscation(model, sample_images[:n])
    c, h, w = model.image_shape

    fig, axes = plt.subplots(n, 5, figsize=(14, 2.8 * n))
    if n == 1:
        axes = axes[np.newaxis, :]

    cmap = "gray" if c == 1 else None
    for i in range(n):
        x_raw = x_tilde[i].reshape(c, h, w)
        y_raw = y[i].reshape(c, h, w)
        x_dn = model._denormalize_images(x_raw.unsqueeze(0))[0]
        y_dn = model._denormalize_images(y_raw.unsqueeze(0))[0]
        diff = _to_hwc(y_dn - x_dn)
        vmax = max(float(np.max(np.abs(diff))), 1e-6)

        axes[i, 0].imshow(_to_hwc(x_dn).clip(0.0, 1.0), cmap=cmap)
        axes[i, 1].imshow(_to_hwc(y_dn).clip(0.0, 1.0), cmap=cmap)
        axes[i, 2].imshow(diff, cmap="bwr", vmin=-vmax, vmax=vmax)

        rx = _to_hwc(x_raw)
        ry = _to_hwc(y_raw)
        gmin = float(min(rx.min(), ry.min()))
        gmax = float(max(rx.max(), ry.max()))
        scale = max(gmax - gmin, 1e-6)
        axes[i, 3].imshow(((rx - gmin) / scale).clip(0.0, 1.0), cmap=cmap)
        axes[i, 4].imshow(((ry - gmin) / scale).clip(0.0, 1.0), cmap=cmap)
        for ax in axes[i]:
            ax.axis("off")

    axes[0, 0].set_title("X_tilde (denorm)")
    axes[0, 1].set_title("Y (denorm)")
    axes[0, 2].set_title("Diff (denorm)")
    axes[0, 3].set_title("X_tilde (raw)")
    axes[0, 4].set_title("Y (raw)")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(path)


def _percentile_stats(t: torch.Tensor) -> dict[str, float]:
    f = t.reshape(-1).to(torch.float32)
    # torch.quantile caps input at 2**24 elements; subsample if larger.
    if f.numel() > 16_000_000:
        idx = torch.randperm(f.numel(), device=f.device)[:16_000_000]
        f = f[idx]
    return {
        "p50": float(f.quantile(0.50).item()),
        "p95": float(f.quantile(0.95).item()),
        "min": float(f.min().item()),
        "max": float(f.max().item()),
        "mean": float(f.mean().item()),
    }


def compute_relative_noise_stats(
    model: ObfuscatedClassifier,
    images: torch.Tensor,
    denom_eps: float = 1e-6,
) -> dict[str, dict[str, float]]:
    """Per-dimension noise magnitude on a fixed batch, realising the release Y."""
    x_tilde, y = _realize_obfuscation(model, images)
    diff = (y - x_tilde).abs()
    rel = diff / (x_tilde.abs() + denom_eps)
    return {"relative": _percentile_stats(rel), "absolute": _percentile_stats(diff)}


def compute_c_distribution_stats(
    model: ObfuscatedClassifier,
    *,
    radius_s: float,
    delta: float,
    l2_sensitivity: float,
    sparsity: float,
    calibrated_sigma: float,
) -> dict[str, Any]:
    """Distributional check on the trained C = W - I (masked/nonzero entries).

    Reports D'Agostino K^2 normality test, skew, excess kurtosis, empirical
    variance/std, and the "implied epsilon" obtained by treating the empirical
    std as an effective sigma_C and inverting the isotropic analytic-Gaussian
    calibration. Training typically shrinks C, so the implied epsilon is
    usually larger than the calibrated target.
    """
    from scipy import stats as scistats

    W = model.obfuscator.get_weight_matrix().detach()
    p = W.shape[0]
    C = W - torch.eye(p, device=W.device, dtype=W.dtype)
    mask = model.obfuscator.get_mask()
    if mask is not None:
        vals = C[mask.to(device=C.device) > 0]
    else:
        vals = C.reshape(-1)
    arr = vals.detach().cpu().to(torch.float64).numpy()
    n = int(arr.size)
    out: dict[str, Any] = {
        "n_points": n,
        "sparsity": float(sparsity),
        "calibrated_sigma": float(calibrated_sigma),
    }
    if n < 8:
        out.update(
            empirical_var=float(np.var(arr)) if n > 0 else None,
            empirical_std=float(np.std(arr)) if n > 0 else None,
            normaltest_stat=None,
            normaltest_pvalue=None,
            skew=None,
            kurtosis=None,
            implied_epsilon=None,
            notes="too few points for a normality test",
        )
        return out
    std = float(np.std(arr))
    nt = scistats.normaltest(arr)
    gaussian_sigma = std * float(radius_s) * math.sqrt(max(float(sparsity), 1e-30))
    implied_eps = privacy.analytic_gaussian_epsilon_from_sigma(
        sigma=gaussian_sigma, delta=float(delta), l2_sensitivity=float(l2_sensitivity)
    )
    out.update(
        empirical_var=float(np.var(arr)),
        empirical_std=std,
        normaltest_stat=float(nt.statistic),
        normaltest_pvalue=float(nt.pvalue),
        skew=float(scistats.skew(arr)),
        kurtosis=float(scistats.kurtosis(arr)),  # excess kurtosis (0 => normal)
        implied_epsilon=float(implied_eps),
        notes="",
    )
    return out


def write_epoch_metrics(path: Path, rows: list[dict[str, Any]]) -> None:
    if len(rows) == 0:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def maybe_save_checkpoint(
    enabled: bool,
    path: Path,
    model: ObfuscatedClassifier,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_acc: float,
) -> None:
    if not enabled:
        return
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_test_acc": best_acc,
    }
    torch.save(checkpoint, path)


def build_summary_row(
    cfg: dict[str, Any],
    final_metrics: dict[str, Any],
    clean_baseline_best_acc: float | None,
    clean_baseline_final_acc: float | None,
) -> dict[str, Any]:
    best_test_acc = float(final_metrics["best_test_acc"])
    final_test_acc = float(final_metrics["final_test_acc"])
    clean_best = clean_baseline_best_acc
    clean_final = clean_baseline_final_acc
    if cfg["method"] == "Clean":
        clean_best = best_test_acc
        clean_final = final_test_acc
    accuracy_drop_best = None if clean_best is None else float(clean_best - best_test_acc)
    accuracy_drop_final = None if clean_final is None else float(clean_final - final_test_acc)
    row = {
        # --- Experiment identifiers ---
        "dataset": cfg["dataset"],
        "model": cfg["model"],
        "method": cfg["method"],
        "seed": cfg["seed"],
        # --- Privacy parameters ---
        "epsilon": cfg.get("epsilon"),
        "delta": cfg.get("delta"),
        "effective_sigma": cfg.get("effective_sigma"),
        "l2_sensitivity": cfg.get("l2_sensitivity"),
        "privacy_sensitivity_mode": cfg.get("privacy_sensitivity_mode"),
        "radius_value": cfg["resolved_radius_value"],
        # --- Accuracy results ---
        "best_test_acc": best_test_acc,
        "final_test_acc": final_test_acc,
        "clean_baseline_best_acc": clean_best,
        "accuracy_drop_best": accuracy_drop_best,
        "clean_baseline_final_acc": clean_final,
        "accuracy_drop_final": accuracy_drop_final,
        "final_train_acc": final_metrics["final_train_acc"],
        "final_train_loss": final_metrics["final_train_loss"],
        "final_test_loss": final_metrics["final_test_loss"],
        # --- W / obfuscation metrics ---
        "sparsity": cfg["sparsity"],
        "realized_f_init": cfg.get("realized_f_init"),
        "realized_f_final": final_metrics.get("realized_f_final"),
        "w_fro_norm_diff": final_metrics["w_metrics_final"]["w_fro_norm_diff"],
        "w_spectral_norm": final_metrics["w_metrics_final"]["w_spectral_norm"],
        "w_condition_number": final_metrics["w_metrics_final"]["w_condition_number"],
        "relative_distortion": final_metrics["relative_distortion_final"],
        # --- Meta ---
        "run_dir": final_metrics["run_dir"],
    }
    row.update(_diagnostic_summary_columns(final_metrics.get("diagnostics") or {}))
    return row


def _diagnostic_summary_columns(diag: dict[str, Any]) -> dict[str, Any]:
    """Flatten the per-run diagnostics dict into scalar summary columns."""
    rel_final = diag.get("relative_noise_final") or {}
    rel_init = diag.get("relative_noise_init") or {}
    cdist = diag.get("c_distribution") or {}
    rel = rel_final.get("relative") or {}
    absn = rel_final.get("absolute") or {}
    rel_i = rel_init.get("relative") or {}
    return {
        "rel_noise_p50": rel.get("p50"),
        "rel_noise_p95": rel.get("p95"),
        "rel_noise_max": rel.get("max"),
        "abs_noise_p50": absn.get("p50"),
        "abs_noise_p95": absn.get("p95"),
        "abs_noise_max": absn.get("max"),
        "rel_noise_p50_init": rel_i.get("p50"),
        "rel_noise_p95_init": rel_i.get("p95"),
        "c_empirical_std": cdist.get("empirical_std"),
        "c_empirical_var": cdist.get("empirical_var"),
        "c_normaltest_pvalue": cdist.get("normaltest_pvalue"),
        "c_skew": cdist.get("skew"),
        "c_kurtosis": cdist.get("kurtosis"),
        "c_implied_epsilon": cdist.get("implied_epsilon"),
    }


def run_experiment(config: argparse.Namespace | dict[str, Any]) -> dict[str, Any]:
    args = merge_config_with_defaults(config) if isinstance(config, dict) else config
    if args.dataset is None or args.model is None or args.method is None:
        raise ValueError("dataset/model/method must be provided.")
    args.method = canonicalize_method_name(args.method)
    args.sparsity_ignored = args.method == "Add-Gauss"
    # In epsilon-mode the claimed L2 sensitivity (Delta <= 2s) only holds if
    # each input row is actually bounded to the privacy radius s; enable row
    # projection so every mechanism is held to the same, valid sensitivity.
    if args.epsilon is not None and args.method != "Clean" and not bool(args.project_input):
        warnings.warn(
            "epsilon-mode needs inputs bounded to the privacy radius s for the "
            "L2 sensitivity (2s) to be valid; enabling row projection "
            "(project_input=True) automatically. Pass --project-input uniformly "
            "across all runs (including the clean baseline) to silence this.",
            stacklevel=2,
        )
        args.project_input = True
    set_seed(args.seed, deterministic=args.deterministic)
    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark and not args.deterministic)
    pin_memory = device.type == "cuda"
    train_loader, test_loader, spec = create_dataloaders(
        dataset=args.dataset,
        batch_size=args.batch_size,
        test_batch_size=args.test_batch_size,
        data_root=args.data_root,
        num_workers=args.num_workers,
        download=args.download,
        pin_memory=pin_memory,
        split_seed=args.split_seed,
        train_ratio=args.train_ratio,
        augment=args.augment,
    )
    resolved_normalize_mode = resolve_normalize_mode(args.normalize, args.dataset, args.model)
    norm_mean, norm_std = normalization_tensors(resolved_normalize_mode, spec.channels)
    calibration_cache = make_calibration_cache(args)
    resolved_radius_mode, radius_value = resolve_radius_cached(
        cache=calibration_cache,
        args=args,
        input_dim=spec.input_dim,
        train_dataset=train_loader.dataset,
        normalize_mean=norm_mean,
        normalize_std=norm_std,
    )
    calibration = calibrate_sigma_from_budget(
        args=args,
        train_dataset=train_loader.dataset,
        input_dim=spec.input_dim,
        radius=radius_value,
        normalize_mean=norm_mean,
        normalize_std=norm_std,
        cache=calibration_cache,
    )
    effective_sigma = float(calibration["sigma"])
    resize_after_obf = resolve_resize_after_obf(args.model)
    # Rows are projected to the same radius s that the calibration uses for
    # sensitivity; the Add-Gauss clip radius equals it (idempotent after the
    # projection).
    projection_radius = (
        float(args.privacy_radius_s) if args.privacy_radius_s is not None else float(radius_value)
    )
    classifier = build_model(
        model_name=args.model,
        in_channels=spec.channels,
        num_classes=spec.num_classes,
        vit_pretrained=args.vit_pretrained,
    )
    obfuscator = build_obfuscator(
        method=args.method,
        input_dim=spec.input_dim,
        sigma=effective_sigma,
        sparsity=args.sparsity,
        clip_norm_c=projection_radius,
    )
    dpmult_sigma_X_diag = None
    if args.method in MULTIPLICATIVE_METHODS:
        dpmult_sigma_X_diag, _ = get_sigma_X_diag_cached(
            cache=calibration_cache,
            args=args,
            train_dataset=train_loader.dataset,
            input_dim=spec.input_dim,
            radius_s=projection_radius,
            normalize_mean=norm_mean,
            normalize_std=norm_std,
        )
    if (
        args.method in MULTIPLICATIVE_METHODS
        and calibration["calibrated"]
        and dpmult_sigma_X_diag is not None
    ):
        # Diagnostic only: record the initial margin m(W0) of the sampled
        # obfuscation matrix (isotropic calibration does not gate on it).
        if effective_sigma == 0.0:
            realized_f = float(dpmult_sigma_X_diag.clamp(min=0.0).min().sqrt().item())
        else:
            realized_f = privacy.compute_f_of_W(obfuscator.get_weight_matrix(), dpmult_sigma_X_diag)
        calibration["realized_f_init"] = realized_f
    model = ObfuscatedClassifier(
        classifier=classifier,
        obfuscator=obfuscator,
        radius=projection_radius,
        image_shape=spec.image_shape,
        project_input=bool(args.project_input),
        normalize_mode=resolved_normalize_mode,
        resize_after_obf=resize_after_obf,
    ).to(device)
    optimizer = build_optimizer(args, model)
    scheduler = build_scheduler(args, optimizer)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(args.label_smoothing))
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = amp.GradScaler("cuda", enabled=amp_enabled)
    run_root = ensure_dir(args.out_dir)
    if args.run_name:
        run_name = args.run_name
    else:
        run_name = make_run_name(
            dataset=args.dataset,
            model=args.model,
            method=args.method,
            sparsity=args.sparsity,
            seed=args.seed,
            epsilon=args.epsilon,
            delta=args.delta if args.epsilon is not None else None,
        )
    run_dir = ensure_dir(run_root / run_name)
    fixed_eval_batch = prepare_fixed_eval_batch(
        test_loader, args.distortion_batch_size, device=device
    )
    is_stochastic = isinstance(model.obfuscator, AddGaussObfuscator)
    distortion_samples = args.distortion_samples if is_stochastic else 1
    w_metrics_epoch0 = matrix_metrics(
        model.obfuscator.get_weight_matrix(),
        compute_condition=True,
        cond_max_dim=args.cond_max_dim,
    )
    distortion_epoch0, distortion_epoch0_std = evaluate_relative_distortion(
        model=model,
        fixed_images=fixed_eval_batch,
        num_samples=distortion_samples,
    )
    diagnostics_enabled = bool(getattr(args, "diagnostics", True))
    # First-round per-dim noise for the iterated multiplicative mechanism,
    # captured on the initial W0 before training moves it.
    rel_noise_init = None
    if diagnostics_enabled and args.method == "DP-Mult-Adapt":
        rel_noise_init = compute_relative_noise_stats(model, fixed_eval_batch)
    epoch_rows: list[dict[str, Any]] = []
    best_test_acc = -1.0
    best_epoch = 0
    t0 = time.time()
    progress_desc = (
        f"{args.dataset}/{args.model}/{args.method} "
        f"s={effective_sigma:g} sp={args.sparsity:g} seed={args.seed}"
    )
    epoch_iter = tqdm(
        range(1, args.epochs + 1), desc=progress_desc, leave=False, disable=not bool(args.progress)
    )
    for epoch in epoch_iter:
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp_enabled=amp_enabled,
        )
        test_loss, test_acc = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            amp_enabled=amp_enabled,
        )
        if scheduler is not None:
            scheduler.step()
        distortion_mean, distortion_std = evaluate_relative_distortion(
            model=model,
            fixed_images=fixed_eval_batch,
            num_samples=distortion_samples,
        )
        w_metrics = matrix_metrics(
            model.obfuscator.get_weight_matrix(),
            compute_condition=(epoch == args.epochs),
            cond_max_dim=args.cond_max_dim,
        )
        current_lrs = [group["lr"] for group in optimizer.param_groups]
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            best_epoch = epoch
            maybe_save_checkpoint(
                enabled=args.save_checkpoint,
                path=run_dir / "checkpoint_best.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_acc=best_test_acc,
            )
        epoch_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_loss": test_loss,
                "test_acc": test_acc,
                "best_test_acc_so_far": best_test_acc,
                "relative_distortion": distortion_mean,
                "relative_distortion_std": distortion_std,
                "w_fro_norm_diff": w_metrics["w_fro_norm_diff"],
                "w_spectral_norm_diff": w_metrics["w_spectral_norm_diff"],
                "w_spectral_norm": w_metrics["w_spectral_norm"],
                "w_condition_number": w_metrics["w_condition_number"],
                "lr_group_0": current_lrs[0] if len(current_lrs) > 0 else None,
                "lr_group_1": current_lrs[1] if len(current_lrs) > 1 else None,
                "lr_group_2": current_lrs[2] if len(current_lrs) > 2 else None,
            }
        )
        if bool(args.progress):
            epoch_iter.set_postfix(
                train_acc=f"{train_acc:.3f}",
                test_acc=f"{test_acc:.3f}",
                best=f"{best_test_acc:.3f}",
            )
    elapsed = time.time() - t0
    mask_stats = model.obfuscator.get_mask_stats()
    w_metrics_final = matrix_metrics(
        model.obfuscator.get_weight_matrix(),
        compute_condition=True,
        cond_max_dim=args.cond_max_dim,
    )
    realized_f_final = None
    if args.method in MULTIPLICATIVE_METHODS and dpmult_sigma_X_diag is not None:
        if args.method == "DP-Mult" and effective_sigma == 0.0:
            realized_f_final = float(dpmult_sigma_X_diag.clamp(min=0.0).min().sqrt().item())
        else:
            realized_f_final = privacy.compute_f_of_W(
                model.obfuscator.get_weight_matrix(), dpmult_sigma_X_diag
            )
    final_row = epoch_rows[-1]
    w_fro_delta_from_init = abs(
        float(w_metrics_final["w_fro_norm_diff"]) - float(w_metrics_epoch0["w_fro_norm_diff"])
    )
    final_metrics = {
        "dataset": args.dataset,
        "model": args.model,
        "method": args.method,
        "effective_sigma": effective_sigma,
        "sparsity": args.sparsity,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "best_test_acc": best_test_acc,
        "final_test_acc": final_row["test_acc"],
        "final_test_loss": final_row["test_loss"],
        "final_train_acc": final_row["train_acc"],
        "final_train_loss": final_row["train_loss"],
        "mask_nonzero_ratio": mask_stats.nonzero_ratio,
        "mask_zero_ratio": mask_stats.zero_ratio,
        "relative_distortion_epoch0": distortion_epoch0,
        "relative_distortion_epoch0_std": distortion_epoch0_std,
        "relative_distortion_final": final_row["relative_distortion"],
        "relative_distortion_final_std": final_row["relative_distortion_std"],
        "w_metrics_epoch0": w_metrics_epoch0,
        "w_metrics_final": w_metrics_final,
        "w_fro_norm_delta_from_init": w_fro_delta_from_init,
        "realized_f_final": realized_f_final,
        "run_dir": str(run_dir),
        "elapsed_seconds": elapsed,
    }
    diagnostics: dict[str, Any] = {}
    if diagnostics_enabled:
        # 5-column release visualisation (every run).
        final_metrics["obfuscation_example_path"] = save_obfuscation_example_plot(
            model=model,
            sample_images=fixed_eval_batch,
            path=run_dir / "obfuscation_example.png",
        )
        # Per-dim (per-pixel) noise magnitude relative to each pixel's own value.
        diagnostics["relative_noise_final"] = compute_relative_noise_stats(model, fixed_eval_batch)
        if rel_noise_init is not None:
            diagnostics["relative_noise_init"] = rel_noise_init
        # Iterated multiplicative mechanism: check the trained C = W - I.
        if args.method == "DP-Mult-Adapt":
            effective_sparsity = float(args.sparsity) if args.sparsity > 0 else 1.0
            diagnostics["c_distribution"] = compute_c_distribution_stats(
                model,
                radius_s=float(projection_radius),
                delta=calibration.get("delta") or float(args.delta),
                l2_sensitivity=calibration.get("l2_sensitivity")
                or (2.0 * float(projection_radius)),
                sparsity=effective_sparsity,
                calibrated_sigma=effective_sigma,
            )
        save_json(run_dir / "diagnostics.json", diagnostics)
    final_metrics["diagnostics"] = diagnostics
    cfg = vars(args).copy()
    cfg["device_resolved"] = str(device)
    cfg["input_dim"] = spec.input_dim
    cfg["image_shape"] = list(spec.image_shape)
    cfg["num_classes"] = spec.num_classes
    cfg["resolved_radius_mode"] = resolved_radius_mode
    cfg["resolved_radius_value"] = radius_value
    cfg["effective_sigma"] = effective_sigma
    cfg["epsilon"] = calibration["epsilon"]
    cfg["delta"] = calibration["delta"]
    cfg["calibrated"] = calibration["calibrated"]
    cfg["calibrated_sigma"] = calibration["sigma"] if calibration["calibrated"] else None
    cfg["privacy_radius_s"] = projection_radius
    cfg["privacy_sensitivity_mode"] = calibration["privacy_sensitivity_mode"]
    cfg["privacy_sensitivity_value"] = calibration["privacy_sensitivity_value"]
    cfg["l2_sensitivity"] = calibration["l2_sensitivity"]
    cfg["realized_f_init"] = calibration["realized_f_init"]
    cfg["privacy_calibration_notes"] = calibration["notes"]
    cfg["resolved_normalize_mode"] = resolved_normalize_mode
    cfg["resolved_resize_after_obf"] = resize_after_obf
    cfg["amp_enabled"] = amp_enabled
    if calibration["dpmult_calibration_report"] is not None:
        save_json(run_dir / "dpmult_calibration.json", calibration["dpmult_calibration_report"])
    save_json(run_dir / "config.json", cfg)
    write_epoch_metrics(run_dir / "epoch_metrics.csv", epoch_rows)
    clean_best = args.clean_baseline_best_acc
    clean_final = args.clean_baseline_final_acc
    if args.method == "Clean":
        clean_best = best_test_acc
        clean_final = final_row["test_acc"]
    summary_row = build_summary_row(
        cfg=cfg,
        final_metrics=final_metrics,
        clean_baseline_best_acc=clean_best,
        clean_baseline_final_acc=clean_final,
    )
    final_metrics["clean_baseline_best_acc"] = summary_row["clean_baseline_best_acc"]
    final_metrics["accuracy_drop_best"] = summary_row["accuracy_drop_best"]
    final_metrics["clean_baseline_final_acc"] = summary_row["clean_baseline_final_acc"]
    final_metrics["accuracy_drop_final"] = summary_row["accuracy_drop_final"]
    if args.method == "DP-Mult":
        final_metrics["fixed_w_unchanged"] = w_fro_delta_from_init <= 1e-12
    if isinstance(model.obfuscator, DPMultAdaptObfuscator):
        final_metrics["adaptive_w_changed"] = w_fro_delta_from_init > 0.0
    save_json(run_dir / "final_metrics.json", final_metrics)
    privacy_label = (
        f"epsilon={calibration['epsilon']} delta={calibration['delta']}"
        if calibration["calibrated"]
        else "no budget"
    )
    print(f"[sigma] {args.method}: effective_sigma={effective_sigma:g} ({privacy_label})")
    return {
        "config": cfg,
        "run_dir": str(run_dir),
        "epoch_metrics_path": str(run_dir / "epoch_metrics.csv"),
        "final_metrics": final_metrics,
        "summary_row": summary_row,
    }
