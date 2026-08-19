from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

# Make the repository root importable so `dpmult`, `train` and `sweep` resolve
# when pytest is invoked from anywhere.
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def deterministic_seed():
    """Fix the seed for every test: several assertions are statistical."""
    torch.manual_seed(0)


@pytest.fixture
def unit_rows():
    """A batch of rows on the sphere of radius `s`, as the mechanisms see them."""

    def _make(batch: int = 16, dim: int = 32, radius: float = 5.0) -> torch.Tensor:
        x = torch.randn(batch, dim)
        return x / x.norm(dim=1, keepdim=True) * radius

    return _make
