"""Language training loop: embedding-layer release + encoder training.

Pipeline (the paper's language setup):

    token ids -> frozen BERT embeddings (enclave) -> Frobenius clip to radius
    s_F -> obfuscator (release Y) -> 12-layer encoder + pooler + head (GPU)

The released block Y is the only thing the untrusted side ever sees, at
training and at test time alike. The clip is applied in both modes for the same
reason: the object crossing the boundary must be identical in the two phases.

Mechanisms are calibrated from (epsilon, delta) with worst-case sensitivity
Delta_2 = 2 * s_F by a single-shot analytic Gaussian. Composition over training
steps is deliberately NOT used: the multiplicative mechanisms draw W once and
reuse it, so a per-step accountant would not describe them, and applying one to
the additive baseline alone would make the comparison unfair.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch import amp

from dpmult import privacy
from dpmult.cache import DiskCache
from dpmult.language.data import create_language_dataloaders, get_language_spec
from dpmult.language.models import BertEmbeddingLayer, BertEncoderWithHead
from dpmult.metrics import AverageMeter, accuracy, relative_distortion
from dpmult.obfuscators import (
    AddGaussObfuscator,
    FlatDPMultObfuscator,
    MULTIPLICATIVE_METHODS,
    build_flat_obfuscator,
    build_obfuscator,
    canonicalize_method_name,
    max_norm_clip_rows,
)
from dpmult.utils import ensure_dir, make_run_name, save_json, set_seed


LANGUAGE_TRAIN_DEFAULTS: dict[str, Any] = {
    "dataset": None,
    "model": "bert_base",
    "method": None,
    "epsilon": None,
    "delta": 1e-5,
    "sparsity": 0.0,
    "seed": 0,
    "epochs": 6,
    "batch_size": 32,
    "eval_batch_size": None,
    "num_workers": 2,
    "max_seq_length": 64,
    "tokenizer_model": "bert-base-uncased",
    "project_input": True,
    "radius_mode": "avg_norm",
    "radius_value": None,
    "privacy_radius_s": None,
    # The untrusted-side model (encoder + pooler + head) trains at this rate.
    "lr_backbone": 2e-5,
    # The enclave-side update of W has its own step size.
    "lr_obf": 1e-3,
    "weight_decay": 0.01,
    "weight_decay_obf": 0.0,
    "optimizer": "adamw",
    "scheduler": "linear",
    "warmup_ratio": 0.1,
    "max_grad_norm": 1.0,
    "label_smoothing": 0.0,
    "dropout": 0.1,
    "amp": False,
    "device": "cuda",
    "out_dir": "./results/runs",
    "run_name": None,
    "diagnostics": True,
    "use_cache": True,
    "cache_dir": None,
    "distortion_samples": 4,
    "deterministic": False,
    "progress": True,
}


class ObfuscatedLanguageClassifier(nn.Module):
    """Frozen embeddings -> clip -> obfuscator -> trainable encoder and head."""

    def __init__(
        self,
        embedding_layer: BertEmbeddingLayer,
        obfuscator: nn.Module,
        encoder_with_head: BertEncoderWithHead,
        radius: float,
        project_input: bool,
    ):
        super().__init__()
        self.embedding_layer = embedding_layer
        self.obfuscator = obfuscator
        self.encoder_with_head = encoder_with_head
        self.radius = float(radius)
        self.project_input = bool(project_input)

        # The enclave does no backward pass through the lookup.
        for p in self.embedding_layer.parameters():
            p.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        with torch.no_grad():
            emb = self.embedding_layer(input_ids, attention_mask=attention_mask)

        # Frobenius clip of the whole (seq_len x 768) block: this is what bounds
        # the per-sentence sensitivity to 2 * s_F. Applied in both train and eval
        # so the released object is the same in both.
        x_tilde = max_norm_clip_rows(emb, norm_c=self.radius) if self.project_input else emb

        y = self.obfuscator(x_tilde)
        logits = self.encoder_with_head(y, attention_mask=attention_mask)

        if return_aux:
            return logits, {"x_tilde": x_tilde, "y": y, "emb": emb}
        return logits


def merge_config_with_defaults(config: dict[str, Any]) -> argparse.Namespace:
    merged = LANGUAGE_TRAIN_DEFAULTS.copy()
    merged.update({k: v for k, v in config.items() if v is not None or k in merged})
    return argparse.Namespace(**merged)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_arg)


# ---------------------------------------------------------------------------
# Radius and calibration
# ---------------------------------------------------------------------------


def compute_avg_frobenius_norm(
    embedding_layer: BertEmbeddingLayer,
    train_loader,
    device: torch.device,
    max_batches: int = 50,
) -> float:
    """Mean Frobenius norm of the (seq_len x 768) embedding block.

    This is the `avg_norm` radius mode for the language task: s_F is set to this
    value, so the worst-case sensitivity is 2 * s_F.
    """
    embedding_layer.eval()
    norms: list[float] = []
    with torch.no_grad():
        for i, batch in enumerate(train_loader):
            if i >= max_batches:
                break
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            emb = embedding_layer(input_ids, attention_mask=attention_mask)
            flat = emb.reshape(emb.size(0), -1)
            norms.extend(
                torch.linalg.vector_norm(flat, ord=2, dim=-1).cpu().tolist()
            )
    if not norms:
        raise RuntimeError("Train loader is empty when computing the radius.")
    return float(np.mean(norms))


def resolve_radius(
    radius_mode: str,
    radius_value: float | None,
    hidden_size: int,
    embedding_layer: BertEmbeddingLayer,
    train_loader,
    device: torch.device,
    max_seq_length: int = 64,
) -> tuple[str, float]:
    if radius_value is not None:
        return "manual", float(radius_value)
    if radius_mode == "manual":
        raise ValueError("radius_mode=manual requires --radius-value")
    if radius_mode == "sqrt_dim":
        return "sqrt_dim", math.sqrt(float(max_seq_length * hidden_size))
    if radius_mode == "avg_norm":
        return "avg_norm", compute_avg_frobenius_norm(
            embedding_layer, train_loader, device,
        )
    raise ValueError(f"Unsupported radius_mode: {radius_mode}")


def make_calibration_cache(args: argparse.Namespace) -> DiskCache:
    cache_dir = args.cache_dir if args.cache_dir else Path(args.out_dir).parent / ".cache"
    return DiskCache(cache_dir, enabled=bool(args.use_cache))


def resolve_radius_cached(
    cache: DiskCache,
    args: argparse.Namespace,
    hidden_size: int,
    embedding_layer: BertEmbeddingLayer,
    train_loader,
    device: torch.device,
) -> tuple[str, float]:
    """Resolve the radius, memoizing the dataset scan across a sweep.

    The scan depends only on (dataset, tokenizer, seq_len, radius mode), not on
    (epsilon, delta), so a sweep over budgets pays for it once.
    """
    if args.radius_value is not None or args.radius_mode != "avg_norm":
        return resolve_radius(
            radius_mode=args.radius_mode,
            radius_value=args.radius_value,
            hidden_size=hidden_size,
            embedding_layer=embedding_layer,
            train_loader=train_loader,
            device=device,
            max_seq_length=args.max_seq_length,
        )

    descriptor = {
        "kind": "language_radius",
        "dataset": args.dataset,
        "tokenizer": args.tokenizer_model,
        "max_seq_length": int(args.max_seq_length),
        "hidden_size": int(hidden_size),
        "radius_mode": "avg_norm",
    }

    def compute() -> float:
        return compute_avg_frobenius_norm(embedding_layer, train_loader, device)

    value, _ = cache.get_or_compute("radius", descriptor, compute)
    return "avg_norm", float(value)


def calibrate_sigma_from_budget(
    args: argparse.Namespace,
    radius: float,
) -> dict[str, Any]:
    """Resolve the noise scale from (epsilon, delta) at Delta_2 = 2 * s_F.

    Every mechanism is held to the same clip radius and the same worst-case
    sensitivity, so the comparison across mechanisms is at equal privacy. The
    accounting is single-shot for all of them (see the module docstring).
    """
    out: dict[str, Any] = {
        "sigma": 0.0,
        "calibrated": False,
        "epsilon": None,
        "delta": None,
        "l2_sensitivity": None,
        "radius_s": float(radius),
        "gaussian_calibrator": None,
        "calibration_report": None,
        "notes": "no budget provided",
    }
    if args.epsilon is None:
        raise ValueError(
            "An (epsilon, delta) budget is required: --epsilon must be set."
        )

    epsilon = float(args.epsilon)
    delta = float(args.delta)
    radius_s = (
        float(args.privacy_radius_s)
        if args.privacy_radius_s is not None
        else float(radius)
    )
    l2_sens = 2.0 * radius_s  # worst-case diameter of the clipped ball

    out.update(
        calibrated=True,
        epsilon=epsilon,
        delta=delta,
        l2_sensitivity=l2_sens,
        radius_s=radius_s,
        gaussian_calibrator="single_shot_analytic_gaussian",
        notes=f"radius_s={radius_s}, sensitivity=2*s={l2_sens}",
    )

    if args.method == "no_noise":
        out["sigma"] = 0.0
        out["notes"] += " | no_noise ignores the budget"
        return out

    if args.method == "add_gauss":
        out["sigma"] = privacy.analytic_gaussian_sigma(
            epsilon=epsilon, delta=delta, l2_sensitivity=l2_sens,
        )
        out["notes"] += f" | analytic Gaussian sigma={out['sigma']:.6g}"
        return out

    if args.method in MULTIPLICATIVE_METHODS:
        sparsity_val = float(getattr(args, "sparsity", 0.0) or 0.0)
        effective_sparsity = sparsity_val if sparsity_val > 0 else 1.0
        sigma_C = privacy.dpmult_isotropic_sigma(
            epsilon=epsilon,
            delta=delta,
            l2_sensitivity=l2_sens,
            radius_s=radius_s,
            sparsity=effective_sparsity,
        )
        out["sigma"] = sigma_C
        out["calibration_report"] = {
            "calibrator": "single_shot_analytic_gaussian",
            "l2_sensitivity": l2_sens,
            "radius_s": radius_s,
            "sigma_C": sigma_C,
            "sparsity": effective_sparsity,
            "sparsity_correction": 1.0 / math.sqrt(effective_sparsity),
        }
        out["notes"] += (
            f" | sigma_C={sigma_C:.6g} (sparsity={effective_sparsity}, "
            f"correction=x{1.0 / math.sqrt(effective_sparsity):.3f})"
        )
        return out

    raise ValueError(f"Unsupported method for calibration: {args.method}")


# ---------------------------------------------------------------------------
# Optimizer, schedule, train and eval steps
# ---------------------------------------------------------------------------


def build_optimizer(
    args: argparse.Namespace,
    encoder_with_head: BertEncoderWithHead,
    obfuscator: nn.Module,
) -> torch.optim.Optimizer:
    """Two parameter groups: the untrusted-side model, and W.

    The embedding layer is frozen, so it contributes no group. Encoder, pooler
    and head share `lr_backbone`; the obfuscator's trainable entries (only
    `dp_mult` has any) use `lr_obf`.
    """
    param_groups: list[dict[str, Any]] = []

    model_params = [p for p in encoder_with_head.parameters() if p.requires_grad]
    if model_params:
        param_groups.append(
            {
                "params": model_params,
                "lr": args.lr_backbone,
                "weight_decay": args.weight_decay,
            }
        )

    obf_params = [p for p in obfuscator.parameters() if p.requires_grad]
    if obf_params:
        param_groups.append(
            {
                "params": obf_params,
                "lr": args.lr_obf,
                "weight_decay": args.weight_decay_obf,
            }
        )

    if not param_groups:
        raise RuntimeError("No trainable parameters found.")

    if args.optimizer == "adamw":
        return torch.optim.AdamW(param_groups)
    if args.optimizer == "adam":
        return torch.optim.Adam(param_groups)
    return torch.optim.SGD(param_groups, momentum=0.9)


def build_scheduler(args: argparse.Namespace, optimizer, steps_per_epoch: int):
    """Linear warmup then linear decay, the usual BERT fine-tuning schedule."""
    if args.scheduler != "linear":
        return None
    total_steps = max(1, int(args.epochs) * int(steps_per_epoch))
    warmup_steps = int(total_steps * float(args.warmup_ratio))

    def lr_lambda(current_step: int) -> float:
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        return max(
            0.0,
            float(total_steps - current_step) / float(max(1, total_steps - warmup_steps)),
        )

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(
    model: ObfuscatedLanguageClassifier,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
    scheduler=None,
    max_grad_norm: float = 1.0,
) -> tuple[float, float]:
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        # Gradient clipping matters most for add_gauss: fresh noise on every
        # forward pass inflates gradient variance, and without clipping the
        # optimizer diverges.
        if max_grad_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        batch_size = labels.size(0)
        loss_meter.update(loss.item(), batch_size)
        acc_meter.update(accuracy(logits.detach(), labels), batch_size)
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate(
    model: ObfuscatedLanguageClassifier,
    loader,
    criterion: nn.Module,
    device: torch.device,
    amp_enabled: bool,
) -> tuple[float, float]:
    model.eval()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)
        with amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)
        batch_size = labels.size(0)
        loss_meter.update(loss.item(), batch_size)
        acc_meter.update(accuracy(logits, labels), batch_size)
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate_relative_distortion(
    model: ObfuscatedLanguageClassifier,
    fixed_batch: dict[str, torch.Tensor],
    num_samples: int,
) -> tuple[float, float]:
    """Mean and std of ||y - x_tilde|| / ||x_tilde|| on a fixed batch.

    Measured with the mechanism active, which for `add_gauss` means averaging
    over `num_samples` fresh draws; the multiplicative mechanisms are
    deterministic, so their std is 0.
    """
    was_training = model.training
    model.train()  # keep the release path active
    values: list[float] = []
    for _ in range(max(1, int(num_samples))):
        _, aux = model(
            fixed_batch["input_ids"],
            fixed_batch["attention_mask"],
            return_aux=True,
        )
        x_flat = aux["x_tilde"].reshape(aux["x_tilde"].size(0), -1)
        y_flat = aux["y"].reshape(aux["y"].size(0), -1)
        values.append(relative_distortion(x_flat, y_flat))
    if not was_training:
        model.eval()
    mean_val = float(sum(values) / len(values))
    if len(values) < 2:
        return mean_val, 0.0
    std_val = float(torch.tensor(values, dtype=torch.float32).std(unbiased=False).item())
    return mean_val, std_val


def prepare_fixed_eval_batch(
    eval_loader, batch_size: int, device: torch.device,
) -> dict[str, torch.Tensor]:
    batch = next(iter(eval_loader))
    return {
        "input_ids": batch["input_ids"][:batch_size].to(device),
        "attention_mask": batch["attention_mask"][:batch_size].to(device),
    }


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def _percentile_stats(t: torch.Tensor) -> dict[str, float]:
    if t.numel() == 0:
        return {}
    flat = t.detach().reshape(-1).to(dtype=torch.float32)
    quantiles = torch.tensor([0.5, 0.95], dtype=flat.dtype, device=flat.device)
    p50, p95 = torch.quantile(flat, quantiles).tolist()
    return {
        "p50": float(p50),
        "p95": float(p95),
        "max": float(flat.max().item()),
        "mean": float(flat.mean().item()),
    }


@torch.no_grad()
def compute_relative_noise_stats(
    model: ObfuscatedLanguageClassifier,
    fixed_batch: dict[str, torch.Tensor],
) -> dict[str, Any]:
    """Per-coordinate |y - x_tilde| and its ratio to |x_tilde|.

    Reports how large the injected perturbation is relative to the signal it
    rides on, which is the quantity that explains the additive collapse.
    """
    was_training = model.training
    model.train()
    _, aux = model(
        fixed_batch["input_ids"], fixed_batch["attention_mask"], return_aux=True,
    )
    if not was_training:
        model.eval()
    x_tilde = aux["x_tilde"].reshape(aux["x_tilde"].size(0), -1)
    y = aux["y"].reshape(aux["y"].size(0), -1)
    diff = (y - x_tilde).abs()
    denom = x_tilde.abs().clamp(min=1e-12)
    return {
        "absolute": _percentile_stats(diff),
        "relative": _percentile_stats(diff / denom),
    }


def _extract_c_values(obfuscator: nn.Module) -> torch.Tensor | None:
    """Return the non-zero entries of C = W - I, or None if there are none.

    For the flattened mechanisms these are the COO values of Delta; for a dense
    W they are the masked entries. Used to check whether a trained W is still
    the i.i.d. Gaussian the calibration assumes.
    """
    values = getattr(obfuscator, "_delta_values", None)
    if values is not None:
        return values.detach().reshape(-1)
    weight = obfuscator.get_weight_matrix()
    mask = obfuscator.get_mask()
    if weight is None or mask is None:
        return None
    identity = torch.eye(weight.size(0), device=weight.device, dtype=weight.dtype)
    c = (weight - identity)[mask.bool()]
    return c.detach().reshape(-1)


def compute_c_distribution_stats(
    obfuscator: nn.Module,
    calibrated_sigma: float,
    epsilon: float | None,
    delta: float,
    l2_sensitivity: float | None,
    radius_s: float | None,
    sparsity: float,
) -> dict[str, Any]:
    """Shape, scale and implied-epsilon checks on the deployed C = W - I.

    The calibration is proved for i.i.d. Gaussian C, whereas `dp_mult` deploys a
    trained C. These three numbers say whether training pushed the mechanism out
    of the analyzed family: a normality test on the entries, the empirical std
    against the calibrated sigma_C, and the epsilon the observed std actually
    satisfies. Reported, never used to relax the noise.
    """
    out: dict[str, Any] = {}
    c_values = _extract_c_values(obfuscator)
    if c_values is None or c_values.numel() == 0:
        return out

    c = c_values.to(dtype=torch.float64)
    empirical_std = float(c.std(unbiased=False).item())
    out["empirical_std"] = empirical_std
    out["empirical_var"] = empirical_std ** 2
    out["calibrated_sigma"] = float(calibrated_sigma)
    out["n_entries"] = int(c.numel())

    try:
        from scipy import stats as scipy_stats

        sample = c.cpu().numpy()
        if sample.size > 500_000:
            rng = np.random.default_rng(0)
            sample = rng.choice(sample, size=500_000, replace=False)
        out["skew"] = float(scipy_stats.skew(sample))
        out["kurtosis"] = float(scipy_stats.kurtosis(sample))  # excess kurtosis
        out["normaltest_pvalue"] = float(scipy_stats.normaltest(sample).pvalue)
    except Exception:  # diagnostics must never break a run
        pass

    # The epsilon the observed per-coordinate noise actually satisfies.
    if epsilon is not None and radius_s and l2_sensitivity:
        effective_sparsity = sparsity if sparsity > 0 else 1.0
        observed_noise_std = empirical_std * float(radius_s) * math.sqrt(effective_sparsity)
        if observed_noise_std > 0:
            out["implied_epsilon"] = privacy.analytic_gaussian_epsilon_from_sigma(
                sigma=observed_noise_std,
                delta=float(delta),
                l2_sensitivity=float(l2_sensitivity),
            )
            out["target_epsilon"] = float(epsilon)
    return out


def _diagnostic_summary_columns(diag: dict[str, Any]) -> dict[str, Any]:
    rel = (diag.get("relative_noise_final") or {}).get("relative", {})
    absn = (diag.get("relative_noise_final") or {}).get("absolute", {})
    rel_i = (diag.get("relative_noise_init") or {}).get("relative", {})
    cdist = diag.get("c_distribution") or {}
    return {
        "rel_noise_p50": rel.get("p50"),
        "rel_noise_p95": rel.get("p95"),
        "abs_noise_p50": absn.get("p50"),
        "abs_noise_p95": absn.get("p95"),
        "rel_noise_p50_init": rel_i.get("p50"),
        "c_empirical_std": cdist.get("empirical_std"),
        "c_normaltest_pvalue": cdist.get("normaltest_pvalue"),
        "c_skew": cdist.get("skew"),
        "c_kurtosis": cdist.get("kurtosis"),
        "c_implied_epsilon": cdist.get("implied_epsilon"),
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def write_epoch_metrics(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def build_summary_row(
    cfg: dict[str, Any],
    calibration: dict[str, Any],
    best_test_acc: float,
    final_test_acc: float,
    diagnostics: dict[str, Any],
    radius_mode: str,
    radius_value: float,
) -> dict[str, Any]:
    row = {
        "dataset": cfg.get("dataset"),
        "model": cfg.get("model"),
        "method": cfg.get("method"),
        "sparsity": cfg.get("sparsity"),
        "epsilon": cfg.get("epsilon"),
        "delta": cfg.get("delta"),
        "epochs": cfg.get("epochs"),
        "seed": cfg.get("seed"),
        "max_seq_length": cfg.get("max_seq_length"),
        "lr_backbone": cfg.get("lr_backbone"),
        "radius_mode": radius_mode,
        "radius_value": radius_value,
        "l2_sensitivity": calibration.get("l2_sensitivity"),
        "calibrated_sigma": calibration.get("sigma"),
        "gaussian_calibrator": calibration.get("gaussian_calibrator"),
        "best_test_acc": best_test_acc,
        "final_test_acc": final_test_acc,
    }
    row.update(_diagnostic_summary_columns(diagnostics))
    return row


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_experiment(config: argparse.Namespace | dict[str, Any]) -> dict[str, Any]:
    args = merge_config_with_defaults(config) if isinstance(config, dict) else config
    if args.dataset is None or args.method is None:
        raise ValueError("dataset/method must be provided.")
    args.method = canonicalize_method_name(args.method)

    # The clean baseline is NOT clipped: clipping the block to s_F with no noise
    # still distorts the embedding geometry and collapses accuracy, which would
    # understate the clean reference the other rows are measured against.
    if args.method == "no_noise":
        args.project_input = False

    set_seed(int(args.seed), deterministic=bool(args.deterministic))
    device = resolve_device(str(args.device))

    spec = get_language_spec(args.dataset)
    train_loader, eval_loader, _ = create_language_dataloaders(
        dataset=args.dataset,
        model_name=args.tokenizer_model,
        max_seq_length=int(args.max_seq_length),
        batch_size=int(args.batch_size),
        eval_batch_size=args.eval_batch_size,
        num_workers=int(args.num_workers),
        pin_memory=(device.type == "cuda"),
        cache_dir=args.cache_dir,
    )

    embedding_layer = BertEmbeddingLayer(
        model_name=args.tokenizer_model, cache_dir=args.cache_dir,
    ).to(device)
    encoder_with_head = BertEncoderWithHead(
        model_name=args.tokenizer_model,
        num_classes=spec.num_classes,
        dropout=float(args.dropout),
        cache_dir=args.cache_dir,
    ).to(device)

    calibration_cache = make_calibration_cache(args)
    radius_mode, radius_value = resolve_radius_cached(
        cache=calibration_cache,
        args=args,
        hidden_size=spec.hidden_size,
        embedding_layer=embedding_layer,
        train_loader=train_loader,
        device=device,
    )
    calibration = calibrate_sigma_from_budget(args=args, radius=radius_value)
    effective_sigma = float(calibration["sigma"])
    projection_radius = (
        float(args.privacy_radius_s)
        if args.privacy_radius_s is not None
        else float(radius_value)
    )

    seq_len = int(args.max_seq_length)
    if args.method in MULTIPLICATIVE_METHODS:
        # A dense W would be (seq_len*768)^2; store only Delta's non-zeros.
        obfuscator = build_flat_obfuscator(
            method=args.method,
            seq_len=seq_len,
            hidden_dim=spec.hidden_size,
            sigma=effective_sigma,
            sparsity=float(args.sparsity),
        ).to(device)
    else:
        obfuscator = build_obfuscator(
            method=args.method,
            input_dim=seq_len * spec.hidden_size,
            sigma=effective_sigma,
            sparsity=float(args.sparsity),
            clip_norm_c=projection_radius,
        ).to(device)

    model = ObfuscatedLanguageClassifier(
        embedding_layer=embedding_layer,
        obfuscator=obfuscator,
        encoder_with_head=encoder_with_head,
        radius=projection_radius,
        project_input=bool(args.project_input),
    ).to(device)

    optimizer = build_optimizer(args, encoder_with_head, obfuscator)
    scheduler = build_scheduler(args, optimizer, steps_per_epoch=len(train_loader))
    criterion = nn.CrossEntropyLoss(label_smoothing=float(args.label_smoothing))
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = amp.GradScaler("cuda", enabled=amp_enabled)

    run_root = ensure_dir(args.out_dir)
    run_name = args.run_name or make_run_name(
        dataset=args.dataset,
        model=args.model or "bert_base",
        method=args.method,
        sparsity=args.sparsity,
        seed=args.seed,
        epsilon=args.epsilon,
        delta=args.delta,
    )
    run_dir = ensure_dir(run_root / run_name)

    fixed_eval_batch = prepare_fixed_eval_batch(
        eval_loader, batch_size=min(64, int(args.batch_size)), device=device,
    )
    # add_gauss redraws its noise every forward pass; averaging several draws
    # makes the reported distortion stable. The multiplicative mechanisms are
    # deterministic given W, so one sample suffices.
    is_stochastic = isinstance(model.obfuscator, AddGaussObfuscator)
    distortion_samples = int(args.distortion_samples) if is_stochastic else 1

    diagnostics: dict[str, Any] = {}
    if bool(args.diagnostics):
        diagnostics["relative_noise_init"] = compute_relative_noise_stats(
            model, fixed_eval_batch,
        )
        if args.method in MULTIPLICATIVE_METHODS:
            diagnostics["calibration_report"] = calibration.get("calibration_report")

    epoch_rows: list[dict[str, Any]] = []
    best_test_acc = 0.0
    final_test_acc = 0.0
    for epoch in range(1, int(args.epochs) + 1):
        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp_enabled=amp_enabled,
            scheduler=scheduler,
            max_grad_norm=float(args.max_grad_norm),
        )
        test_loss, test_acc = evaluate(
            model=model,
            loader=eval_loader,
            criterion=criterion,
            device=device,
            amp_enabled=amp_enabled,
        )
        distortion_mean, distortion_std = evaluate_relative_distortion(
            model, fixed_eval_batch, distortion_samples,
        )
        best_test_acc = max(best_test_acc, test_acc)
        final_test_acc = test_acc
        current_lrs = [group["lr"] for group in optimizer.param_groups]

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
                "lr_group_0": current_lrs[0] if len(current_lrs) > 0 else None,
                "lr_group_1": current_lrs[1] if len(current_lrs) > 1 else None,
            }
        )
        if bool(args.progress):
            print(
                f"[{run_name}] epoch {epoch}/{args.epochs} "
                f"train_acc={train_acc:.4f} test_acc={test_acc:.4f} "
                f"best={best_test_acc:.4f} distortion={distortion_mean:.3f}",
                flush=True,
            )

    if bool(args.diagnostics):
        diagnostics["relative_noise_final"] = compute_relative_noise_stats(
            model, fixed_eval_batch,
        )
        diagnostics["c_distribution"] = compute_c_distribution_stats(
            obfuscator=model.obfuscator,
            calibrated_sigma=effective_sigma,
            epsilon=args.epsilon,
            delta=float(args.delta),
            l2_sensitivity=calibration.get("l2_sensitivity"),
            radius_s=calibration.get("radius_s"),
            sparsity=float(args.sparsity),
        )
        diagnostics["mask_stats"] = {
            "nonzero_ratio": model.obfuscator.get_mask_stats().nonzero_ratio,
        }

    cfg = vars(args).copy()
    cfg["radius_mode_resolved"] = radius_mode
    cfg["radius_value_resolved"] = radius_value
    cfg["projection_radius"] = projection_radius
    cfg["effective_sigma"] = effective_sigma

    write_epoch_metrics(run_dir / "epoch_metrics.csv", epoch_rows)
    save_json(run_dir / "config.json", cfg)
    save_json(run_dir / "diagnostics.json", diagnostics)

    final_metrics = {
        "best_test_acc": best_test_acc,
        "final_test_acc": final_test_acc,
        "effective_sigma": effective_sigma,
        "radius_mode": radius_mode,
        "radius_value": radius_value,
        "l2_sensitivity": calibration.get("l2_sensitivity"),
        "calibration_notes": calibration.get("notes"),
    }
    save_json(run_dir / "final_metrics.json", final_metrics)

    summary_row = build_summary_row(
        cfg=cfg,
        calibration=calibration,
        best_test_acc=best_test_acc,
        final_test_acc=final_test_acc,
        diagnostics=diagnostics,
        radius_mode=radius_mode,
        radius_value=radius_value,
    )

    return {
        "config": cfg,
        "run_dir": str(run_dir),
        "epoch_metrics_path": str(run_dir / "epoch_metrics.csv"),
        "final_metrics": final_metrics,
        "summary_row": summary_row,
    }
