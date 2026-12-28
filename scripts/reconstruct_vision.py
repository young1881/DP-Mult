#!/usr/bin/env python3
"""Offline CIFAR-10 image reconstruction evaluation (Section 6.4, Figure 5).

Evaluates fixed dense DP-Mult releases at epsilon = 1000 (eps_chi = 7.9) over
2,000 CIFAR-10 test images across 3 seeds:
- Unpaired: raw release, covariance-shrunk whitening (10%, n=16,384),
  Gaussian OT + 300-step sliced Wasserstein matching (16,384 releases &
  10,000 independent public images).
- Known pairs: ridge regression with 80/20 MSE tuning for k in {32, 128, 512, 2048}.

Scored by RGB SSIM against original images and top-1 recognition accuracy of an
independent ResNet-18 trained on clean sphere-projected CIFAR-10 inputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

SEEDS = (0, 1, 2)
PAIRED_COUNTS = (32, 128, 512, 2048)
UNPAIRED_N = 16384
PUBLIC_N = 10000
TEST_N = 2000


def save_grid(path, original, target, recovered):
    """Render the eight fixed seed-zero examples used for the Figure 5 strips."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 8, figsize=(12, 4.8))
    for row, batch in enumerate((original, target, recovered)):
        for ax, image in zip(axes[row], batch[:8].cpu().permute(0, 2, 3, 1)):
            ax.imshow(image.numpy())
            ax.axis("off")
    fig.suptitle(path.stem + " | original / recovery target / recovered")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate_seed(
    vision_dir: Path,
    data_root: Path,
    out_dir: Path,
    *,
    seed: int,
    epsilon: int = 1000,
    device_name: str = "cuda",
) -> dict:
    import torch
    from torchvision.datasets import CIFAR10

    from dpmult.attacks.recovery import (
        blind_distribution_map,
        image_metrics,
        paired_inverse,
        reconstruction_metrics,
        y_only_whitening,
    )
    from dpmult.utils import project_rows_l2, save_json
    from dpmult.vision.loop import normalization_tensors
    from dpmult.vision.models import build_model

    device = torch.device(
        "cpu" if device_name == "cuda" and not torch.cuda.is_available() else device_name
    )
    torch.manual_seed(seed + 700000)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False

    defender_dir = vision_dir / f"cifar10_resnet18_DP-Mult_eps{epsilon}_seed{seed}"
    clean_dir = vision_dir / f"cifar10_resnet18_Clean_clean_seed{seed}"
    cfg = json.loads((defender_dir / "config.json").read_text(encoding="utf-8"))
    radius = float(cfg["privacy_radius_s"])
    w = torch.load(defender_dir / "checkpoint_final.pt", map_location="cpu", weights_only=True)[
        "model_state_dict"
    ]["obfuscator.W"].to(device)

    mean, std = normalization_tensors(cfg["resolved_normalize_mode"], 3, device=device)
    mean, std = mean.view(1, 3, 1, 1), std.view(1, 3, 1, 1)

    def prepare(raw_imgs: torch.Tensor) -> torch.Tensor:
        return project_rows_l2(((raw_imgs - mean) / std).flatten(1), radius)

    def to_rgb(flat: torch.Tensor) -> torch.Tensor:
        return (flat.reshape(-1, 3, 32, 32) * std + mean).clamp(0.0, 1.0)

    train_ds = CIFAR10(str(data_root), train=True, download=False)
    test_ds = CIFAR10(str(data_root), train=False, download=False)
    rng = np.random.default_rng(seed + 800000)
    perm = rng.permutation(len(train_ds))
    public_idx = perm[:PUBLIC_N]
    observed_idx = perm[PUBLIC_N : PUBLIC_N + UNPAIRED_N]
    pair_idx = perm[PUBLIC_N + UNPAIRED_N : PUBLIC_N + UNPAIRED_N + max(PAIRED_COUNTS)]
    eval_idx = np.random.default_rng(900000).permutation(len(test_ds))[:TEST_N]

    def load_rgb(ds, indices: np.ndarray) -> torch.Tensor:
        return (
            torch.tensor(ds.data[indices], device=device, dtype=torch.float32).permute(0, 3, 1, 2)
            / 255.0
        )

    with torch.no_grad():
        public_x = prepare(load_rgb(train_ds, public_idx))
        observed_y = prepare(load_rgb(train_ds, observed_idx)) @ w
        pair_x = prepare(load_rgb(train_ds, pair_idx))
        pair_y = pair_x @ w
        original_rgb = load_rgb(test_ds, eval_idx)
        target_x = prepare(original_rgb)
        target_y = target_x @ w

    clean_state = torch.load(
        clean_dir / "checkpoint_final.pt", map_location="cpu", weights_only=True
    )["model_state_dict"]
    classifier = build_model("resnet18", 3, 10).to(device)
    classifier.load_state_dict(
        {
            k.removeprefix("classifier."): v
            for k, v in clean_state.items()
            if k.startswith("classifier.")
        }
    )
    classifier.eval()
    labels = torch.tensor(np.asarray(test_ds.targets)[eval_idx], device=device)

    @torch.no_grad()
    def score(name: str, pred_flat: torch.Tensor) -> dict:
        rec_rgb = to_rgb(pred_flat)
        if seed == 0 and name not in ("projected_clean_reference", "unpaired_distribution_n16384"):
            save_grid(
                out_dir / "reconstruction" / f"{name}.png",
                original_rgb,
                to_rgb(target_x[:8]),
                rec_rgb,
            )
        correct = 0
        for i in range(0, len(rec_rgb), 128):
            z = prepare(rec_rgb[i : i + 128]).reshape(-1, 3, 32, 32)
            correct += int((classifier(z).argmax(1) == labels[i : i + 128]).sum().item())
        return {
            "attack": name,
            "seed": seed,
            **reconstruction_metrics(pred_flat, target_x),
            **{f"original_{k}": v for k, v in image_metrics(rec_rgb, original_rgb).items()},
            "classifier_pct": 100.0 * correct / len(rec_rgb),
        }

    rows = [
        score("projected_clean_reference", target_x),
        score("raw_release", target_y),
    ]
    b, c, _ = y_only_whitening(observed_y, radius, shrinkage=0.1)
    rows.append(score(f"y_only_whitening_n{UNPAIRED_N}", target_y @ b + c))

    b, c, _ = blind_distribution_map(observed_y, public_x, steps=300, seed=seed)
    rows.append(score(f"unpaired_distribution_n{UNPAIRED_N}", target_y @ b + c))

    for k in PAIRED_COUNTS:
        b, c, _ = paired_inverse(pair_y[:k].double(), pair_x[:k].double())
        rows.append(score(f"paired_ridge_k{k}", (target_y.double() @ b + c).float()))

    payload = {"seed": seed, "epsilon": epsilon, "radius_s": radius, "rows": rows}
    save_json(out_dir / f"seed{seed}_recovery.json", payload)
    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vision-dir", type=Path, default=ROOT / "results" / "vision_suite" / "main"
    )
    parser.add_argument("--data-root", type=Path, default=Path("./data"))
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "vision_recovery")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--check-grid", action="store_true", help="Print evaluation protocol and exit"
    )
    args = parser.parse_args(argv)

    if args.check_grid:
        print(
            json.dumps(
                {
                    "dataset": "cifar10",
                    "epsilon": 1000,
                    "seeds": list(SEEDS),
                    "test_images": TEST_N,
                    "unpaired_n": UNPAIRED_N,
                    "public_n": PUBLIC_N,
                    "paired_k": list(PAIRED_COUNTS),
                },
                indent=2,
            )
        )
        return

    for seed in SEEDS:
        res = evaluate_seed(
            args.vision_dir, args.data_root, args.out_dir, seed=seed, device_name=args.device
        )
        print(f"Completed CIFAR-10 recovery seed={seed} ({len(res['rows'])} attacks)")


if __name__ == "__main__":
    main()
