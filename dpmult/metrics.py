from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class AverageMeter:
    total: float = 0.0
    count: int = 0

    def update(self, value: float, n: int) -> None:
        self.total += float(value) * int(n)
        self.count += int(n)

    @property
    def avg(self) -> float:
        if self.count == 0:
            return 0.0
        return self.total / self.count


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    correct = (preds == targets).sum().item()
    return correct / targets.size(0)


def relative_distortion(x_tilde: torch.Tensor, y: torch.Tensor, eps: float = 1e-12) -> float:
    numerator = torch.linalg.matrix_norm(y - x_tilde, ord="fro")
    denominator = torch.linalg.matrix_norm(x_tilde, ord="fro").clamp(min=eps)
    return float((numerator / denominator).item())


def matrix_metrics(
    w: Optional[torch.Tensor],
    compute_condition: bool = False,
    cond_max_dim: int | None = None,
    eps: float = 1e-12,
) -> dict[str, float]:
    if w is None:
        return {
            "w_fro_norm_diff": 0.0,
            "w_spectral_norm_diff": 0.0,
            "w_spectral_norm": 1.0,
            "w_condition_number": 1.0,
        }
    with torch.no_grad():
        matrix = w.detach().float()
        identity = torch.eye(matrix.size(0), device=matrix.device, dtype=matrix.dtype)
        diff = matrix - identity
        fro_diff = float(torch.linalg.matrix_norm(diff, ord="fro").item())
        spectral_diff = float(torch.linalg.matrix_norm(diff, ord=2).item())
        spectral = float(torch.linalg.matrix_norm(matrix, ord=2).item())
        condition = float("nan")
        if compute_condition and (cond_max_dim is None or matrix.size(0) <= cond_max_dim):
            singular_values = torch.linalg.svdvals(matrix)
            max_sv = singular_values.max()
            min_sv = singular_values.min().clamp(min=eps)
            condition = float((max_sv / min_sv).item())
    return {
        "w_fro_norm_diff": fro_diff,
        "w_spectral_norm_diff": spectral_diff,
        "w_spectral_norm": spectral,
        "w_condition_number": condition,
    }
