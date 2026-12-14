"""Small shared helpers: seeding, JSON I/O, row projection, run naming."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def ensure_dir(path: str | Path) -> Path:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    return str(value)


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    path_obj = Path(path)
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    with path_obj.open("w", encoding="utf-8") as f:
        json.dump(_to_jsonable(payload), f, indent=2, ensure_ascii=False)


def project_rows_l2(x: torch.Tensor, radius: float, eps: float = 1e-12) -> torch.Tensor:
    """Scale each row of `x` to have L2 norm exactly `radius`.

    This is the projection onto the sphere that fixes the release sensitivity:
    once every row has norm s, the worst-case L2 distance between two releases
    is 2s. Rows that are numerically zero are left at zero.
    """
    norms = torch.linalg.vector_norm(x, ord=2, dim=1, keepdim=True)
    safe_norms = norms.clamp(min=eps)
    projected = x * (radius / safe_norms)
    zero_mask = norms <= eps
    if zero_mask.any():
        projected = projected.masked_fill(zero_mask, 0.0)
    return projected


def format_float_token(value: float) -> str:
    """Render a float as a filesystem-safe token ('-' -> 'm', '.' -> 'p')."""
    if math.isfinite(value):
        return f"{value:g}".replace("-", "m").replace(".", "p")
    return "nan"


def make_run_name(
    dataset: str,
    model: str,
    method: str,
    sparsity: float,
    seed: int,
    epsilon: float | None = None,
    delta: float | None = None,
) -> str:
    """Build the per-run directory name.

    The (epsilon, delta) suffix is appended only for budget-calibrated runs, so
    the clean baseline keeps a stable name across a sweep.
    """
    sparsity_token = format_float_token(float(sparsity))
    name = f"{dataset}_{model}_{method}_sparsity{sparsity_token}_seed{seed}"
    if epsilon is not None:
        name = f"{name}_eps{format_float_token(float(epsilon))}"
        if delta is not None:
            name = f"{name}_delta{format_float_token(float(delta))}"
    return name
