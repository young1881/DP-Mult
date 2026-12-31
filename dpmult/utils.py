"""Shared helpers: seeding, JSON I/O, L2 sphere projection, run naming."""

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
    tmp = path_obj.with_suffix(path_obj.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(_to_jsonable(payload), f, indent=2, ensure_ascii=False)
    tmp.replace(path_obj)


def project_rows_l2(x: torch.Tensor, radius: float, eps: float = 1e-12) -> torch.Tensor:
    """Project each nonzero row of ``x`` onto the L2 sphere of radius ``radius``.

    Rows with L2 norm <= ``eps`` map to zero, matching Equation (2) and
    Appendix B of the paper.
    """
    norms = torch.linalg.vector_norm(x, ord=2, dim=1, keepdim=True)
    safe_norms = norms.clamp(min=eps)
    projected = x * (float(radius) / safe_norms)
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
    seed: int,
    epsilon: float | None = None,
    delta: float | None = None,
) -> str:
    """Build a descriptive, filesystem-safe per-run directory name."""
    name = f"{dataset}_{model}_{method}_seed{seed}"
    if epsilon is not None:
        name = f"{name}_eps{format_float_token(float(epsilon))}"
        if delta is not None:
            name = f"{name}_delta{format_float_token(float(delta))}"
    return name


PAPER_PROTOCOL = "shared-84-v1"
BASELINE_KEYS = {"Laplace": "laplace_l1", "DL-LDP": "dlldp_adapt"}


def effective_delta(method, delta):
    if method == "Clean":
        return None
    return 0.0 if method == "Laplace" else float(delta)


def mechanism_metadata(method, parameter):
    """Keep Gaussian standard deviation distinct from the other mechanism parameters."""
    return {
        "effective_sigma": parameter if method in ("Add-Gauss", "DP-Mult") else None,
        "laplace_scale": parameter if method == "Laplace" else None,
        "coordinate_epsilon": parameter if method == "DL-LDP" else None,
    }


def budget_key(epsilon):
    """CLI floats and suite integers must select identical archived RNG streams."""
    return int(epsilon) if float(epsilon).is_integer() else epsilon


def is_complete(run_dir: Path, job: dict[str, Any]) -> bool:
    """Require the final report, training log and any checkpoint needed by recovery."""
    required = ["config.json", "epoch_metrics.csv", "final_metrics.json"]
    if job["save_checkpoint"]:
        required.append("checkpoint_final.pt")
    try:
        if any((run_dir / name).stat().st_size == 0 for name in required):
            return False
        cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        metrics = json.loads((run_dir / "final_metrics.json").read_text(encoding="utf-8"))
        return (
            isinstance(cfg, dict)
            and isinstance(metrics, dict)
            and cfg.get("protocol") == PAPER_PROTOCOL
            and cfg.get("delta") == effective_delta(job["method"], 1e-5)
            and "final_test_acc" in metrics
            and cfg.get("epochs") == job.get("epochs", 6)
            and all(cfg.get(k) == v for k, v in job.items() if k != "group")
        )
    except (OSError, ValueError):
        return False
