#!/usr/bin/env python3
"""Render qualitative dense DP-Mult image release examples (Figures 4 and 6).

    python plotting/plot_noise_examples.py --datasets cifar10 cifar100 \
        --out-dir results/qualitative --data-root ./data

Each row shows an original test image alongside its fixed dense DP-Mult release
Y = X_tilde @ (I_p + C) across three approximate ResNet-18 reference budgets
(epsilon in {1000, 2000, 5000}, delta = 1e-5). Images are rescaled and clipped
to [0, 1] in RGB for display only.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dpmult import privacy  # noqa: E402
from dpmult.obfuscators import DPMultObfuscator  # noqa: E402
from dpmult.utils import project_rows_l2, set_seed  # noqa: E402
from dpmult.vision.data import create_datasets  # noqa: E402
from dpmult.vision.loop import CIFAR_MEAN, CIFAR_STD, IMAGENET_MEAN, IMAGENET_STD  # noqa: E402

EPSILONS = (1000, 2000, 5000)
DELTA = 1e-5
NUM_IMAGES = 6
SEED = 42


def _norm_tensors(dataset: str) -> tuple[torch.Tensor, torch.Tensor]:
    if dataset == "eurosat":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    else:
        mean, std = CIFAR_MEAN, CIFAR_STD
    return (
        torch.tensor(mean, dtype=torch.float32).reshape(1, 3, 1, 1),
        torch.tensor(std, dtype=torch.float32).reshape(1, 3, 1, 1),
    )


def _to_hwc(img_chw: torch.Tensor) -> np.ndarray:
    return img_chw.permute(1, 2, 0).clamp(0.0, 1.0).numpy()


def estimate_radius(
    train_ds, mean: torch.Tensor, std: torch.Tensor, max_images: int = 2000
) -> float:
    norms = []
    for idx in range(min(max_images, len(train_ds))):
        image, _ = train_ds[idx]
        normalized = (image.unsqueeze(0) - mean) / std
        norms.append(float(normalized.reshape(1, -1).norm()))
    return float(np.mean(norms))


def render_figure(dataset: str, out_path: Path, data_root: str) -> None:
    set_seed(SEED)
    mean, std = _norm_tensors(dataset)
    train_ds, test_ds, spec = create_datasets(
        dataset=dataset, data_root=data_root, download=True, augment="none"
    )
    radius_s = estimate_radius(train_ds, mean, std)

    obfuscators: dict[int, DPMultObfuscator] = {}
    for eps in EPSILONS:
        sigma = privacy.dpmult_sigma(float(eps), DELTA, radius_s=radius_s)
        gen = torch.Generator().manual_seed(SEED)
        obfuscators[eps] = DPMultObfuscator(input_dim=spec.input_dim, sigma=sigma, generator=gen)

    n_cols = 1 + len(EPSILONS)
    fig, axes = plt.subplots(NUM_IMAGES, n_cols, figsize=(1.7 * n_cols, 1.7 * NUM_IMAGES))
    for row in range(NUM_IMAGES):
        image, _ = test_ds[row]
        normalized = (image.unsqueeze(0) - mean) / std
        raw_norm = normalized.reshape(1, -1).norm()
        x_tilde = project_rows_l2(normalized.reshape(1, -1), radius=radius_s)

        axes[row][0].imshow(_to_hwc(image))
        axes[row][0].axis("off")
        if row == 0:
            axes[row][0].set_title("Original", fontsize=10)

        for col, eps in enumerate(EPSILONS, start=1):
            y = obfuscators[eps](x_tilde)
            y_img = y.reshape(1, *spec.image_shape) * (raw_norm / max(radius_s, 1e-12))
            y_img = y_img * std + mean
            axes[row][col].imshow(_to_hwc(y_img[0]))
            axes[row][col].axis("off")
            if row == 0:
                echi = privacy.epsilon_to_epsilon_chi(eps, radius_s)
                axes[row][col].set_title(rf"$\varepsilon_\chi \approx {echi:.1f}$", fontsize=10)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", default=["cifar10"], choices=["cifar10", "cifar100", "eurosat"]
    )
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "qualitative")
    args = parser.parse_args(argv)
    for dataset in args.datasets:
        render_figure(dataset, args.out_dir / f"noise_examples_{dataset}.png", args.data_root)


if __name__ == "__main__":
    main()
