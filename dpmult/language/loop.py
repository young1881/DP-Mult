"""Language training loop for Clean, Add-Gauss, Laplace, DL-LDP, and fixed dense DP-Mult.

Matches Section 6.1 and Appendix B of the paper:
- 6 epochs, AdamW, batch size 32, 10% linear warmup + linear decay, gradient
  clipping at 1.0, LR 2e-5 for Transformers (BERT-Tiny / BERT-Mini) and 1e-3
  for TextCNN and DAN.
- Under deterministic text front ends, Clean and DP-Mult compute and cache one
  release per record (Algorithm 1), while Add-Gauss, Laplace, and DL-LDP draw
  fresh independent noise on every forward pass (with training-time input
  dropout p = 0.5 for DL-LDP).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import time
from typing import Any

import torch
import torch.nn.functional as F

from dpmult import privacy
from dpmult.language.data import PreparedTextSplits, prepare_text_splits
from dpmult.language.models import build_text_backend, get_text_task
from dpmult.obfuscators import (
    DLLDPObfuscator,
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
    save_json,
    set_seed,
)

LANGUAGE_DEFAULTS: dict[str, Any] = {
    "task_name": "ag_tiny12",
    "method": None,
    "epsilon": None,
    "delta": 1e-5,
    "seed": 0,
    "epochs": 6,
    "batch_size": 32,
    "lr": None,  # defaults to task spec (2e-5 Transformers, 1e-3 CNN/DAN)
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "max_grad_norm": 1.0,
    "radius_s": 1.0,
    "device": "cuda",
    "out_dir": "./results/language",
    "run_name": None,
    "save_checkpoint": False,
    "local_files_only": False,
    "deterministic": False,
}


def merge_language_config(config: dict[str, Any]) -> argparse.Namespace:
    merged = LANGUAGE_DEFAULTS.copy()
    merged.update(config)
    return argparse.Namespace(**merged)


def seed_for(*parts) -> int:
    """Recreate the independent RNG streams used for the archived language runs."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def lr_scale(step: int, total_steps: int, warmup_ratio: float) -> float:
    warm = max(1, int(total_steps * warmup_ratio))
    if step < warm:
        return (step + 1) / warm
    return max(0.0, (total_steps - step - 1) / max(1, total_steps - warm))


@torch.no_grad()
def evaluate_split(
    model: torch.nn.Module,
    obfuscator: torch.nn.Module,
    x: torch.Tensor,
    y_true: torch.Tensor,
    cached_y: torch.Tensor | None,
    *,
    batch_size: int = 256,
    generator: torch.Generator | None = None,
) -> dict[str, float]:
    model.eval()
    obfuscator.eval()
    logits_list: list[torch.Tensor] = []
    for start in range(0, len(x), batch_size):
        if cached_y is not None:
            rel = cached_y[start : start + batch_size]
        elif obfuscator.resamples_each_forward:
            rel = obfuscator(x[start : start + batch_size], generator=generator)
        else:
            rel = obfuscator(x[start : start + batch_size])
        logits_list.append(model(rel))
    logits = torch.cat(logits_list, dim=0)
    loss = float(F.cross_entropy(logits, y_true).item())
    acc = float((logits.argmax(dim=1) == y_true).float().mean().item())
    return {"loss": loss, "accuracy": acc}


def run_language_experiment(
    config: dict[str, Any],
    *,
    splits: PreparedTextSplits | None = None,
    pretrained_backend: bool = True,
) -> dict[str, Any]:
    args = merge_language_config(config)
    if args.method is None:
        raise ValueError("method must be provided.")
    args.method = canonicalize_method_name(args.method)
    if args.method == "Clean" and args.epsilon is not None:
        raise ValueError("Omit epsilon for the Clean reference.")
    delta = effective_delta(args.method, args.delta)
    spec = get_text_task(args.task_name)

    set_seed(int(args.seed), deterministic=bool(args.deterministic))
    desired = str(args.device).lower()
    device = torch.device("cpu" if desired == "cuda" and not torch.cuda.is_available() else desired)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    radius_s = float(getattr(args, "release_radius_s", args.radius_s))
    model_input_radius = math.sqrt(float(spec.input_dim)) * radius_s
    if args.method == "Clean":
        effective_sigma, l2_sens, eps_chi, release_eps_chi = 0.0, None, None, None
    else:
        if args.epsilon is None:
            raise ValueError(f"Method '{args.method}' requires --epsilon.")
        eps_val = float(args.epsilon)
        l2_sens = 2.0 * radius_s
        release_eps_chi = privacy.epsilon_to_epsilon_chi(eps_val, radius_s)
        eps_chi = privacy.epsilon_to_epsilon_chi(eps_val, model_input_radius)
        if args.method == "Add-Gauss":
            effective_sigma = privacy.analytic_gaussian_sigma(eps_val, float(args.delta), l2_sens)
        elif args.method == "Laplace":
            effective_sigma = privacy.laplace_l1_scale(
                eps_val, input_dim=spec.input_dim, radius_s=radius_s
            )
        elif args.method == "DL-LDP":
            effective_sigma = privacy.dlldp_piecewise_alpha(
                eps_val, float(args.delta), input_dim=spec.input_dim
            )
        else:
            effective_sigma = privacy.dpmult_sigma(eps_val, float(args.delta), radius_s=radius_s)

    if splits is None:
        splits = prepare_text_splits(
            spec,
            radius=radius_s,
            device=device,
            local_files_only=bool(args.local_files_only),
        )

    train_x, train_y = splits.train_x.to(device), splits.train_y.to(device)
    val_x, val_y = splits.val_x.to(device), splits.val_y.to(device)
    test_x, test_y = splits.test_x.to(device), splits.test_y.to(device)

    task = spec.archive_name
    frontend = {"cnn": "ag12", "imdbcnn24": "imdb24"}.get(task, task)
    network_task = "ag" if task.startswith("ag") else task
    torch.manual_seed(seed_for("network", spec.architecture, network_task, args.seed))

    stream_key = (frontend, args.seed)
    if args.method in BASELINE_KEYS:
        stream_key = (
            "F2",
            frontend,
            BASELINE_KEYS[args.method],
            budget_key(args.epsilon),
            args.seed,
        )

    def stream(name, target=device):
        return torch.Generator(device=target).manual_seed(seed_for(*stream_key, name))

    model = build_text_backend(
        spec,
        pretrained=pretrained_backend,
        local_files_only=bool(args.local_files_only),
    ).to(device)
    obfuscator = build_obfuscator(
        method=args.method,
        input_dim=spec.input_dim,
        sigma=effective_sigma,
        clip_norm_c=radius_s,
        generator=stream("C", "cpu"),
    ).to(device)

    # Algorithm 1: cache one release per record for Clean and fixed DP-Mult.
    use_cache = not obfuscator.resamples_each_forward
    if use_cache:
        obfuscator.eval()
        with torch.no_grad():
            train_cache = torch.cat([obfuscator(b) for b in train_x.split(1024)], dim=0)
            val_cache = torch.cat([obfuscator(b) for b in val_x.split(1024)], dim=0)
            test_cache = torch.cat([obfuscator(b) for b in test_x.split(1024)], dim=0)
    else:
        train_cache = val_cache = test_cache = None

    base_lr = float(args.lr) if args.lr is not None else spec.default_lr
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=base_lr,
        weight_decay=float(args.weight_decay),
        fused=device.type == "cuda",
    )
    batch_size = int(args.batch_size)
    steps_per_epoch = math.ceil(len(train_x) / batch_size)
    total_steps = steps_per_epoch * int(args.epochs)

    train_gen = stream("train")
    dropout_gen = stream("input_dropout")
    eval_gen = stream("val")

    run_root = ensure_dir(args.out_dir)
    run_name = args.run_name or make_run_name(
        dataset=spec.name,
        model=spec.architecture,
        method=args.method,
        seed=int(args.seed),
        epsilon=args.epsilon,
        delta=delta,
    )
    run_dir = ensure_dir(run_root / run_name)

    step = 0
    best_val_acc = -1.0
    best_epoch = 0
    epoch_rows: list[dict[str, Any]] = []
    t0 = time.time()

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        obfuscator.train()
        order = torch.randperm(
            len(train_x),
            generator=torch.Generator().manual_seed(
                seed_for("batch", spec.split_name, args.seed, epoch, "train")
            ),
        ).to(device)
        for ix in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            scale = lr_scale(step, total_steps, float(args.warmup_ratio))
            for group in optimizer.param_groups:
                group["lr"] = base_lr * scale
            if train_cache is not None:
                rel = train_cache[ix]
            elif isinstance(obfuscator, DLLDPObfuscator):
                rel = obfuscator(train_x[ix], generator=train_gen, dropout_generator=dropout_gen)
            else:
                rel = obfuscator(train_x[ix], generator=train_gen)
            loss = F.cross_entropy(model(rel), train_y[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.max_grad_norm))
            optimizer.step()
            step += 1

        val_metrics = evaluate_split(model, obfuscator, val_x, val_y, val_cache, generator=eval_gen)
        if val_metrics["accuracy"] > best_val_acc:
            best_val_acc = val_metrics["accuracy"]
            best_epoch = epoch
        epoch_rows.append(
            {
                "epoch": epoch,
                "val_loss": val_metrics["loss"],
                "val_acc": val_metrics["accuracy"],
            }
        )

    test_metrics = evaluate_split(
        model, obfuscator, test_x, test_y, test_cache, generator=stream("test"), batch_size=32
    )
    elapsed = time.time() - t0

    if args.save_checkpoint:
        w = obfuscator.get_weight_matrix()
        torch.save(
            {
                "epoch": int(args.epochs),
                "model_state_dict": model.state_dict(),
                "W": None if w is None else w.detach().cpu(),
            },
            run_dir / "checkpoint_final.pt",
        )

    final_metrics = {
        "task_name": spec.name,
        "dataset": spec.dataset,
        "architecture": spec.architecture,
        "method": args.method,
        "seed": int(args.seed),
        "epsilon": args.epsilon,
        "delta": delta,
        "epsilon_chi": eps_chi,
        "release_epsilon_chi": release_eps_chi,
        "radius_s": model_input_radius,
        "release_radius_s": radius_s,
        **mechanism_metadata(args.method, effective_sigma),
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "final_val_acc": epoch_rows[-1]["val_acc"],
        "final_test_acc": test_metrics["accuracy"],
        "final_test_loss": test_metrics["loss"],
        "cached_releases": use_cache,
        "elapsed_seconds": elapsed,
        "run_dir": str(run_dir),
    }

    cfg = vars(args).copy()
    cfg.update(
        protocol=PAPER_PROTOCOL,
        delta=delta,
        input_dim=spec.input_dim,
        seq_len=spec.seq_len,
        hidden_dim=spec.hidden_dim,
        num_classes=spec.num_classes,
        l2_sensitivity=l2_sens if args.method in ("Add-Gauss", "DP-Mult") else None,
        l1_sensitivity=2 * math.sqrt(spec.input_dim) * radius_s
        if args.method == "Laplace"
        else None,
        **mechanism_metadata(args.method, effective_sigma),
        epsilon_chi=eps_chi,
        resolved_lr=base_lr,
        radius_s=model_input_radius,
        release_radius_s=radius_s,
        release_epsilon_chi=release_eps_chi,
        noise_stream_seeds={
            k: seed_for(*stream_key, k) for k in ("train", "val", "test", "input_dropout")
        },
    )
    save_json(run_dir / "config.json", cfg)
    with (run_dir / "epoch_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(epoch_rows[0].keys()))
        writer.writeheader()
        writer.writerows(epoch_rows)
    save_json(run_dir / "final_metrics.json", final_metrics)

    return {"config": cfg, "run_dir": str(run_dir), "final_metrics": final_metrics}
