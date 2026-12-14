"""Vision datasets: CIFAR-10, CIFAR-100, EuroSAT.

All three are fetched from their official torchvision sources on first use
(`download=True`), so no mirror or pre-download step is required. EuroSAT ships
as a single labelled folder, so it is split into train/test here with a fixed
seed; CIFAR-10/100 use their published splits.

Images are resized to 32x32x3 (p = 3072) for every dataset, which is the
released dimension the paper reports. Channel normalization is applied by the
statistics helpers and by the training loop rather than baked into the
transform, so the same dataset object can be scanned under different
normalizations while calibrating.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import datasets, transforms


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    channels: int
    height: int
    width: int
    num_classes: int

    @property
    def input_dim(self) -> int:
        return self.channels * self.height * self.width

    @property
    def image_shape(self) -> tuple[int, int, int]:
        return (self.channels, self.height, self.width)


DATASET_SPECS: dict[str, DatasetSpec] = {
    "cifar10": DatasetSpec("cifar10", channels=3, height=32, width=32, num_classes=10),
    "cifar100": DatasetSpec("cifar100", channels=3, height=32, width=32, num_classes=100),
    "eurosat": DatasetSpec("eurosat", channels=3, height=32, width=32, num_classes=10),
}


def _normalize_dataset_name(name: str) -> str:
    compact = name.strip().lower().replace("-", "").replace("_", "")
    if compact not in DATASET_SPECS:
        supported = ", ".join(sorted(DATASET_SPECS))
        raise ValueError(f"Unsupported vision dataset '{name}'. Supported: {supported}")
    return compact


def _normalize_augment_mode(augment: str) -> str:
    key = augment.strip().lower().replace("-", "_")
    aliases = {"none": "none", "basic": "basic", "randaugment": "randaugment", "ra": "randaugment"}
    if key not in aliases:
        raise ValueError("Unsupported augment mode. Supported: none, basic, randaugment")
    return aliases[key]


def _make_transform(
    dataset_key: str,
    spec: DatasetSpec,
    is_train: bool,
    augment: str,
) -> transforms.Compose:
    aug = _normalize_augment_mode(augment)

    if dataset_key in {"cifar10", "cifar100"}:
        if is_train:
            steps: list[Any] = []
            if aug in {"basic", "randaugment"}:
                steps.append(transforms.RandomCrop(spec.height, padding=4))
                steps.append(transforms.RandomHorizontalFlip())
                if aug == "randaugment":
                    steps.append(transforms.RandAugment(num_ops=2, magnitude=9))
            steps.append(transforms.ToTensor())
            return transforms.Compose(steps)
        return transforms.Compose([transforms.ToTensor()])

    # EuroSAT: 64x64 RGB tiles, resized to the common 32x32 release dimension.
    return transforms.Compose([transforms.Resize((spec.height, spec.width)), transforms.ToTensor()])


def _apply_channel_normalization(
    images: torch.Tensor,
    normalize_mean: torch.Tensor | Sequence[float] | None = None,
    normalize_std: torch.Tensor | Sequence[float] | None = None,
) -> torch.Tensor:
    if normalize_mean is None or normalize_std is None:
        return images
    mean = torch.as_tensor(normalize_mean, dtype=images.dtype, device=images.device).flatten()
    std = torch.as_tensor(normalize_std, dtype=images.dtype, device=images.device).flatten()
    if mean.numel() != images.size(1) or std.numel() != images.size(1):
        raise ValueError("normalization mean/std must match the image channel count")
    return (images - mean.reshape(1, -1, 1, 1)) / std.reshape(1, -1, 1, 1)


def _random_train_test_split(
    dataset: Dataset,
    train_ratio: float,
    split_seed: int,
) -> tuple[Dataset, Dataset]:
    ratio = max(0.0, min(1.0, float(train_ratio)))
    total = len(dataset)
    if total < 2:
        raise RuntimeError("Dataset too small to split into train/test.")
    train_len = int(total * ratio)
    train_len = max(1, min(total - 1, train_len))
    test_len = total - train_len
    generator = torch.Generator().manual_seed(int(split_seed))
    return random_split(dataset, [train_len, test_len], generator=generator)


def get_dataset_spec(name: str) -> DatasetSpec:
    return DATASET_SPECS[_normalize_dataset_name(name)]


def create_datasets(
    dataset: str,
    data_root: str | Path = "data",
    download: bool = True,
    split_seed: int = 42,
    train_ratio: float = 0.8,
    augment: str = "basic",
) -> tuple[Dataset, Dataset, DatasetSpec]:
    dataset_key = _normalize_dataset_name(dataset)
    spec = DATASET_SPECS[dataset_key]
    root = Path(data_root)

    train_transform = _make_transform(dataset_key, spec, is_train=True, augment=augment)
    test_transform = _make_transform(dataset_key, spec, is_train=False, augment=augment)

    if dataset_key == "cifar10":
        train_set = datasets.CIFAR10(
            root=str(root),
            train=True,
            transform=train_transform,
            download=download,
        )
        test_set = datasets.CIFAR10(
            root=str(root),
            train=False,
            transform=test_transform,
            download=download,
        )
    elif dataset_key == "cifar100":
        train_set = datasets.CIFAR100(
            root=str(root),
            train=True,
            transform=train_transform,
            download=download,
        )
        test_set = datasets.CIFAR100(
            root=str(root),
            train=False,
            transform=test_transform,
            download=download,
        )
    else:  # eurosat: one labelled folder, split here
        full_set = datasets.EuroSAT(
            root=str(root),
            transform=train_transform,
            download=download,
        )
        train_set, test_set = _random_train_test_split(
            full_set,
            train_ratio=train_ratio,
            split_seed=split_seed,
        )
    return train_set, test_set, spec


def create_dataloaders(
    dataset: str,
    batch_size: int = 128,
    test_batch_size: int | None = None,
    data_root: str | Path = "data",
    num_workers: int = 2,
    download: bool = True,
    pin_memory: bool = True,
    split_seed: int = 42,
    train_ratio: float = 0.8,
    augment: str = "basic",
) -> tuple[DataLoader, DataLoader, DatasetSpec]:
    train_set, test_set, spec = create_datasets(
        dataset=dataset,
        data_root=data_root,
        download=download,
        split_seed=split_seed,
        train_ratio=train_ratio,
        augment=augment,
    )
    eval_batch = test_batch_size if test_batch_size is not None else batch_size
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=eval_batch,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader, spec


def compute_average_l2_norm(
    dataset: Dataset,
    batch_size: int = 1024,
    num_workers: int = 0,
    normalize_mean: torch.Tensor | Sequence[float] | None = None,
    normalize_std: torch.Tensor | Sequence[float] | None = None,
) -> float:
    """Mean L2 norm of the flattened, normalized training images.

    This is the `avg_norm` radius mode: the projection radius s is set to this
    value, so the worst-case sensitivity is 2s.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    total_norm = 0.0
    total_count = 0
    for images, _ in loader:
        images = _apply_channel_normalization(images, normalize_mean, normalize_std)
        flat = images.reshape(images.size(0), -1)
        norms = torch.linalg.vector_norm(flat, ord=2, dim=1)
        total_norm += norms.sum().item()
        total_count += images.size(0)
    if total_count == 0:
        raise RuntimeError("Dataset is empty when computing average L2 norm.")
    return total_norm / total_count


def estimate_input_residual_covariance_diag(
    dataset: Dataset,
    radius: float,
    *,
    batch_size: int = 1024,
    num_workers: int = 0,
    project_input: bool = True,
    normalize_mean: torch.Tensor | Sequence[float] | None = None,
    normalize_std: torch.Tensor | Sequence[float] | None = None,
) -> torch.Tensor:
    """Per-coordinate residual variance eta_k^2 of the projected inputs.

    The predictor is the coordinate-wise mean over the train split, so the
    returned diagonal is Var(X_tilde[:, j]). It feeds
    `privacy.verify_isotropic_condition` and `privacy.compute_f_of_W`, i.e. it
    is used only for diagnostics, never to relax the calibrated noise.
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    n = 0
    sum_x = None
    sum_x2 = None
    for images, _ in loader:
        images = _apply_channel_normalization(images, normalize_mean, normalize_std)
        flat = images.reshape(images.size(0), -1).double()
        if project_input:
            norms = torch.linalg.vector_norm(flat, ord=2, dim=1, keepdim=True).clamp(min=1e-12)
            flat = flat * (float(radius) / norms)
        if sum_x is None:
            sum_x = torch.zeros(flat.size(1), dtype=torch.float64)
            sum_x2 = torch.zeros(flat.size(1), dtype=torch.float64)
        sum_x += flat.sum(dim=0)
        sum_x2 += (flat * flat).sum(dim=0)
        n += flat.size(0)
    if n == 0:
        raise RuntimeError("Dataset is empty when estimating residual covariance.")
    mean = sum_x / n
    var = (sum_x2 / n) - (mean * mean)
    return var.clamp(min=0.0).to(dtype=torch.float32)
