#!/usr/bin/env python3
"""Render the qualitative release figure: an image and its noised versions.

    python plotting/plot_noise_examples.py [--datasets cifar10] \
        [--sparsities 1.0] [--out-dir DIR] [--data-root DIR]

Each row is one test image: the original on the left, then the released
Y = X_tilde @ W at several budgets. This reuses the same calibration path as
training -- `privacy.dpmult_isotropic_sigma` at Delta_2 = 2s with the
1/sqrt(rho) sparse correction, and `create_sparse_mask` for the pattern -- so
what is drawn is the object a run at that budget would actually hand to the GPU,
not an illustration of it.

Images are shown in denormalized RGB clipped to [0, 1]; the clipping is display
only and does not affect the released tensor.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dpmult import privacy  # noqa: E402
from dpmult.obfuscators import create_sparse_mask  # noqa: E402
from dpmult.utils import project_rows_l2, set_seed  # noqa: E402
from dpmult.vision.data import create_datasets  # noqa: E402

EPSILONS = [1000, 2000, 5000]
DELTA = 1e-5
NUM_IMAGES = 6
SEED = 42

CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).reshape(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).reshape(1, 3, 1, 1)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)


def get_norm(dataset: str) -> tuple[torch.Tensor, torch.Tensor]:
    """EuroSAT follows the ImageNet statistics; CIFAR uses its own."""
    if dataset == "eurosat":
        return IMAGENET_MEAN, IMAGENET_STD
    return CIFAR_MEAN, CIFAR_STD


def to_hwc(img_chw: torch.Tensor) -> np.ndarray:
    return img_chw.permute(1, 2, 0).clamp(0.0, 1.0).numpy()


def compute_radius_s(
    train_ds, mean: torch.Tensor, std: torch.Tensor, max_images: int = 2000
) -> float:
    """Mean L2 norm after normalization: the `avg_norm` radius used in training."""
    norms: list[float] = []
    for idx in range(min(max_images, len(train_ds))):
        image, _ = train_ds[idx]
        normalized = (image.unsqueeze(0) - mean) / std
        norms.append(float(normalized.reshape(1, -1).norm()))
    return float(np.mean(norms))


def build_sparse_W(input_dim: int, sigma_C: float, sparsity: float, seed: int) -> torch.Tensor:
    """W = I + mask * C with C ~ N(0, sigma_C^2), the deployed static matrix."""
    generator = torch.Generator().manual_seed(seed)
    mask = create_sparse_mask(input_dim=input_dim, sparsity=sparsity)
    noise = sigma_C * torch.randn(input_dim, input_dim, generator=generator)
    return torch.eye(input_dim) + (mask * noise)


def render_figure(
    dataset: str,
    sparsity: float,
    out_path: Path,
    data_root: str,
) -> None:
    set_seed(SEED)
    mean, std = get_norm(dataset)
    train_ds, test_ds, spec = create_datasets(
        dataset=dataset,
        data_root=data_root,
        download=True,
        augment="none",
    )
    input_dim = spec.input_dim
    radius_s = compute_radius_s(train_ds, mean, std)
    l2_sensitivity = 2.0 * radius_s

    print(
        f"[{dataset}] p={input_dim} s={radius_s:.2f} Delta_2=2s={l2_sensitivity:.2f} rho={sparsity}"
    )

    matrices: dict[int, torch.Tensor] = {}
    for eps in EPSILONS:
        sigma_C = privacy.dpmult_isotropic_sigma(
            epsilon=float(eps),
            delta=DELTA,
            l2_sensitivity=l2_sensitivity,
            radius_s=radius_s,
            sparsity=sparsity,
        )
        matrices[eps] = build_sparse_W(input_dim, sigma_C, sparsity, seed=SEED)
        print(f"    eps={eps:5d}  sigma_C={sigma_C:.6g}")

    n_cols = 1 + len(EPSILONS)
    fig, axes = plt.subplots(
        NUM_IMAGES,
        n_cols,
        figsize=(1.7 * n_cols, 1.7 * NUM_IMAGES),
    )
    for row in range(NUM_IMAGES):
        image, _ = test_ds[row]
        normalized = (image.unsqueeze(0) - mean) / std
        x_tilde = project_rows_l2(normalized.reshape(1, -1), radius=radius_s)

        axes[row][0].imshow(to_hwc(image))
        axes[row][0].axis("off")
        if row == 0:
            axes[row][0].set_title("Original", fontsize=10)

        for col, eps in enumerate(EPSILONS, start=1):
            y = x_tilde @ matrices[eps]
            # Undo the projection scale, then the channel normalization, so the
            # panel is on the same display scale as the original.
            y_image = y.reshape(1, *spec.image_shape) * (
                normalized.reshape(1, -1).norm() / max(radius_s, 1e-12)
            )
            y_image = (y_image * std) + mean
            axes[row][col].imshow(to_hwc(y_image[0]))
            axes[row][col].axis("off")
            if row == 0:
                axes[row][col].set_title(rf"$\epsilon={eps}$", fontsize=10)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[done] saved {out_path}")


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--datasets", nargs="+", default=["cifar10"], choices=["cifar10", "cifar100", "eurosat"]
    )
    parser.add_argument("--sparsities", nargs="+", type=float, default=[1.0])
    parser.add_argument("--data-root", default="./data")
    parser.add_argument("--out-dir", default=str(here.parent / "figures"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    for dataset in args.datasets:
        for sparsity in args.sparsities:
            tag = f"{int(round(sparsity * 100))}"
            render_figure(
                dataset=dataset,
                sparsity=sparsity,
                out_path=out_dir / f"noise_examples_{dataset}_rho{tag}.png",
                data_root=args.data_root,
            )


if __name__ == "__main__":
    main()
