"""Tests for the four release mechanisms.

The assertions that matter for the paper's claims are the invariants, not the
numbers: every mechanism must perturb at evaluation time as well as at training
time, the multiplicative ones must apply the same W in both modes, and only
`DP-Mult-Adapt` may expose trainable parameters.
"""

from __future__ import annotations

import pytest
import torch

from dpmult.obfuscators import (
    MULTIPLICATIVE_METHODS,
    PAPER_METHODS,
    AddGaussObfuscator,
    DPMultAdaptObfuscator,
    DPMultObfuscator,
    FlatDPMultAdaptObfuscator,
    FlatDPMultObfuscator,
    NoNoiseObfuscator,
    build_flat_obfuscator,
    build_obfuscator,
    canonicalize_method_name,
    create_sparse_mask,
    max_norm_clip_rows,
)

# --------------------------------------------------------------------------
# Naming and dispatch
# --------------------------------------------------------------------------


def test_paper_methods_are_exactly_the_four_reported():
    assert PAPER_METHODS == ("Clean", "Add-Gauss", "DP-Mult", "DP-Mult-Adapt")


def test_multiplicative_methods_are_the_w_mechanisms():
    assert MULTIPLICATIVE_METHODS == {"DP-Mult", "DP-Mult-Adapt"}


@pytest.mark.parametrize(
    "raw,key",
    [
        ("DP-Mult", "DP-Mult"),
        (" dp-mult ", "DP-Mult"),
        ("DP-Mult-Adapt", "DP-Mult-Adapt"),
        ("dp-mult-adapt", "DP-Mult-Adapt"),
        ("Add-Gauss", "Add-Gauss"),
        ("clean", "Clean"),
        *[(name, name) for name in PAPER_METHODS],
    ],
)
def test_paper_names_and_saved_keys(raw, key):
    assert canonicalize_method_name(raw) == key
    assert canonicalize_method_name(key) == key


@pytest.mark.parametrize(
    "unsupported",
    [
        "additive_gaussian",
        "additive_laplace",
        "multiplicative_fixed_w",
        "gaussian",
        "mult",
        "",
        "dp-multiplicative",
    ],
)
def test_unsupported_names_are_rejected_not_silently_aliased(unsupported):
    with pytest.raises(ValueError, match="Unsupported method"):
        canonicalize_method_name(unsupported)


@pytest.mark.parametrize(
    "method,expected",
    [
        ("Clean", NoNoiseObfuscator),
        ("Add-Gauss", AddGaussObfuscator),
        ("DP-Mult", DPMultObfuscator),
        ("DP-Mult-Adapt", DPMultAdaptObfuscator),
    ],
)
def test_build_obfuscator_dispatch(method, expected):
    ob = build_obfuscator(method=method, input_dim=8, sigma=0.1, sparsity=1.0)
    assert isinstance(ob, expected)
    assert ob.method_name == canonicalize_method_name(method)


def test_build_flat_obfuscator_rejects_additive_methods():
    with pytest.raises(ValueError, match="not a flattened multiplicative"):
        build_flat_obfuscator(
            method="Add-Gauss",
            seq_len=4,
            hidden_dim=8,
            sigma=0.1,
            sparsity=0.1,
        )


# --------------------------------------------------------------------------
# The train/eval symmetry invariant
# --------------------------------------------------------------------------


@pytest.mark.parametrize("method", ["Add-Gauss", "DP-Mult", "DP-Mult-Adapt"])
def test_every_mechanism_perturbs_in_eval_mode(method, unit_rows):
    """No mechanism may hand back a clean object at inference."""
    x = unit_rows(batch=8, dim=32, radius=5.0)
    ob = build_obfuscator(
        method=method,
        input_dim=32,
        sigma=0.3,
        sparsity=1.0,
        clip_norm_c=5.0,
    )
    ob.eval()
    y = ob(x)
    assert not torch.allclose(y, x, atol=1e-6), f"{method} is a no-op in eval mode"


@pytest.mark.parametrize("method", ["DP-Mult", "DP-Mult-Adapt"])
def test_multiplicative_release_is_identical_in_both_modes(method, unit_rows):
    """W is deterministic, so train and eval must produce the same release."""
    x = unit_rows(batch=8, dim=32, radius=5.0)
    ob = build_obfuscator(method=method, input_dim=32, sigma=0.3, sparsity=1.0)
    ob.train()
    y_train = ob(x)
    ob.eval()
    y_eval = ob(x)
    torch.testing.assert_close(y_train, y_eval)


def test_add_gauss_redraws_noise_on_every_call(unit_rows):
    x = unit_rows(batch=8, dim=32, radius=5.0)
    ob = AddGaussObfuscator(input_dim=32, sigma=0.5, clip_norm_c=5.0)
    ob.eval()
    assert not torch.allclose(ob(x), ob(x), atol=1e-6)


def test_no_noise_is_the_identity(unit_rows):
    x = unit_rows(batch=8, dim=32)
    ob = NoNoiseObfuscator(input_dim=32)
    for mode in (True, False):
        ob.train(mode)
        torch.testing.assert_close(ob(x), x)


# --------------------------------------------------------------------------
# Trainability: only DP-Mult-Adapt adapts
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "method,expect_params",
    [("Clean", False), ("Add-Gauss", False), ("DP-Mult", False), ("DP-Mult-Adapt", True)],
)
def test_only_adaptive_has_trainable_parameters(method, expect_params):
    ob = build_obfuscator(method=method, input_dim=8, sigma=0.1, sparsity=1.0)
    has_params = any(p.requires_grad for p in ob.parameters())
    assert has_params is expect_params


def test_adaptive_gradient_reaches_the_matrix(unit_rows):
    x = unit_rows(batch=4, dim=16, radius=3.0)
    ob = DPMultAdaptObfuscator(input_dim=16, sigma=0.2, sparsity=1.0)
    ob(x).sum().backward()
    assert ob.V.grad is not None
    assert torch.isfinite(ob.V.grad).all()


def test_adaptive_training_never_changes_the_sparsity_pattern(unit_rows):
    """The mask is a buffer: training moves values, not the pattern."""
    x = unit_rows(batch=4, dim=16, radius=3.0)
    ob = DPMultAdaptObfuscator(input_dim=16, sigma=0.2, sparsity=0.25)
    mask_before = ob.get_mask().clone()
    opt = torch.optim.SGD([ob.V], lr=0.5)
    for _ in range(3):
        opt.zero_grad()
        ob(x).pow(2).sum().backward()
        opt.step()
    torch.testing.assert_close(ob.get_mask(), mask_before)
    # W must stay zero exactly where the mask is zero, off the diagonal.
    w = ob.get_weight_matrix().detach()
    off_diagonal = ~torch.eye(16, dtype=torch.bool)
    assert torch.all(w[off_diagonal & (mask_before == 0).bool()] == 0)


# --------------------------------------------------------------------------
# Structure of W
# --------------------------------------------------------------------------


def test_w_is_identity_plus_perturbation():
    ob = DPMultObfuscator(input_dim=16, sigma=0.1, sparsity=1.0)
    w = ob.get_weight_matrix()
    diag_excess = torch.diagonal(w) - 1.0
    # The diagonal is 1 plus a perturbation of the same scale as everything else,
    # i.e. W = I + C rather than a general random matrix.
    assert diag_excess.abs().mean() < 0.5


def test_zero_sigma_leaves_w_at_the_identity():
    ob = DPMultObfuscator(input_dim=8, sigma=0.0, sparsity=1.0)
    torch.testing.assert_close(ob.get_weight_matrix(), torch.eye(8))


@pytest.mark.parametrize("sparsity", [0.05, 0.25, 1.0])
def test_create_sparse_mask_density_matches_request(sparsity):
    mask = create_sparse_mask(input_dim=40, sparsity=sparsity)
    assert mask.shape == (40, 40)
    assert set(mask.unique().tolist()) <= {0.0, 1.0}
    assert float(mask.mean()) == pytest.approx(sparsity, abs=1e-3)


# --------------------------------------------------------------------------
# Clipping (what bounds the sensitivity of Add-Gauss)
# --------------------------------------------------------------------------


def test_clip_bounds_large_rows_and_leaves_small_ones():
    big = torch.full((2, 9), 10.0)  # norm 30
    small = torch.full((2, 9), 0.01)  # norm 0.03
    x = torch.cat([big, small], dim=0)
    clipped = max_norm_clip_rows(x, norm_c=5.0)
    norms = clipped.norm(dim=1)
    assert torch.all(norms <= 5.0 + 1e-4)
    torch.testing.assert_close(clipped[2:], small, atol=1e-6, rtol=0)


def test_add_gauss_clips_before_adding_noise():
    x = torch.full((4, 16), 100.0)  # far outside the ball
    ob = AddGaussObfuscator(input_dim=16, sigma=0.0, clip_norm_c=2.0)
    y = ob(x)
    assert torch.all(y.norm(dim=1) <= 2.0 + 1e-4)


# --------------------------------------------------------------------------
# Flattened (language) mechanisms
# --------------------------------------------------------------------------


def test_flat_mechanisms_preserve_the_token_block_shape():
    x = torch.randn(3, 4, 8)  # (batch, seq_len, hidden)
    for cls in (FlatDPMultObfuscator, FlatDPMultAdaptObfuscator):
        ob = cls(seq_len=4, hidden_dim=8, sigma=0.1, sparsity=0.5)
        assert ob(x).shape == x.shape


def test_flat_adaptive_matches_between_train_and_eval_paths():
    """The chunked autograd path and the CSR eval path must agree."""
    x = torch.randn(2, 4, 8)
    ob = FlatDPMultAdaptObfuscator(seq_len=4, hidden_dim=8, sigma=0.2, sparsity=0.5)
    ob.train()
    y_train = ob(x)
    ob.eval()
    y_eval = ob(x)
    torch.testing.assert_close(y_train, y_eval, atol=1e-5, rtol=1e-4)


def test_flat_adaptive_gradient_flows_to_delta_values():
    x = torch.randn(2, 4, 8)
    ob = FlatDPMultAdaptObfuscator(seq_len=4, hidden_dim=8, sigma=0.2, sparsity=0.5)
    ob.train()
    ob(x).sum().backward()
    assert ob._delta_values.grad is not None
    assert torch.isfinite(ob._delta_values.grad).all()


def test_flat_mask_stats_report_the_realized_density():
    ob = FlatDPMultObfuscator(seq_len=8, hidden_dim=8, sigma=0.1, sparsity=0.1)
    stats = ob.get_mask_stats()
    # Indices are sampled with replacement and then coalesced, so the realized
    # density is at most the requested one.
    assert 0.0 < stats.nonzero_ratio <= 0.1 + 1e-6
    assert stats.nonzero_ratio + stats.zero_ratio == pytest.approx(1.0)
