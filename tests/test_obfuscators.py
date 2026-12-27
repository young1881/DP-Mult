"""Unit tests for Clean, Add-Gauss, and fixed dense DP-Mult mechanisms."""

from __future__ import annotations

import pytest
import torch

from dpmult.obfuscators import (
    PAPER_METHODS,
    AddGaussObfuscator,
    CleanObfuscator,
    DPMultObfuscator,
    build_obfuscator,
    canonicalize_method_name,
)
from dpmult.utils import project_rows_l2


def test_only_three_paper_methods_supported():
    assert PAPER_METHODS == ("Clean", "Add-Gauss", "DP-Mult")
    assert canonicalize_method_name("dp-mult") == "DP-Mult"
    assert canonicalize_method_name("add-gauss") == "Add-Gauss"
    assert canonicalize_method_name("clean") == "Clean"
    with pytest.raises(ValueError):
        canonicalize_method_name("DP-Mult-Adapt")


def test_project_rows_l2_and_zero_row():
    x = torch.tensor([[3.0, 4.0], [0.0, 0.0], [1e-15, 0.0]])
    p = project_rows_l2(x, radius=10.0)
    assert torch.allclose(p[0].norm(), torch.tensor(10.0), atol=1e-6)
    assert torch.all(p[1] == 0.0)
    assert torch.all(p[2] == 0.0)


def test_dpmult_fixed_dense_and_single_row_variance():
    torch.manual_seed(0)
    p = 64
    sigma = 0.1
    radius = 5.0
    obf = build_obfuscator("DP-Mult", input_dim=p, sigma=sigma)
    assert isinstance(obf, DPMultObfuscator)
    assert len(list(obf.parameters())) == 0  # W is a fixed buffer, never trained

    x = project_rows_l2(torch.randn(8, p), radius=radius)
    y1 = obf(x)
    y2 = obf(x)
    assert torch.equal(y1, y2)

    # Single-row empirical variance across many independent draws of C matches sigma^2 * s^2.
    x0 = x[:1]
    diffs = []
    for s in range(200):
        g = torch.Generator().manual_seed(s)
        m = DPMultObfuscator(input_dim=p, sigma=sigma, generator=g)
        diffs.append((m(x0) - x0).squeeze(0))
    emp_var = torch.stack(diffs).var().item()
    expected_var = (sigma * radius) ** 2
    assert abs(emp_var - expected_var) / expected_var < 0.08


def test_add_gauss_resamples_and_clean_is_identity():
    x = project_rows_l2(torch.randn(16, 32), radius=4.0)
    clean = build_obfuscator("Clean", input_dim=32, sigma=0.0)
    assert isinstance(clean, CleanObfuscator)
    assert torch.equal(clean(x), x)

    add = build_obfuscator("Add-Gauss", input_dim=32, sigma=0.5, clip_norm_c=4.0)
    assert isinstance(add, AddGaussObfuscator)
    assert not torch.equal(add(x), add(x))
