"""Tests for the noise calibration.

The load-bearing checks are: the analytic Gaussian is a correct inverse pair
with its epsilon solver, sigma decreases in epsilon and scales linearly in the
sensitivity, and the multiplicative calibration reproduces the sigma_C that the
paper's runs actually used -- including the 1/sqrt(rho) sparse correction, which
is what makes different densities meet the same budget.
"""

from __future__ import annotations

import math

import pytest
import torch

from dpmult.privacy import (
    analytic_gaussian_epsilon_from_sigma,
    analytic_gaussian_sigma,
    compute_f_of_W,
    dpmult_isotropic_sigma,
    verify_isotropic_condition,
)

# --------------------------------------------------------------------------
# Analytic Gaussian
# --------------------------------------------------------------------------


def test_sigma_decreases_in_epsilon():
    sigmas = [
        analytic_gaussian_sigma(epsilon=e, delta=1e-5, l2_sensitivity=1.0)
        for e in (0.5, 1.0, 10.0, 100.0, 1000.0)
    ]
    assert all(a > b for a, b in zip(sigmas, sigmas[1:]))


def test_sigma_is_linear_in_sensitivity():
    base = analytic_gaussian_sigma(epsilon=10.0, delta=1e-5, l2_sensitivity=1.0)
    scaled = analytic_gaussian_sigma(epsilon=10.0, delta=1e-5, l2_sensitivity=7.0)
    assert scaled == pytest.approx(7.0 * base, rel=1e-9)


def test_zero_sensitivity_needs_no_noise():
    assert analytic_gaussian_sigma(epsilon=1.0, delta=1e-5, l2_sensitivity=0.0) == 0.0


@pytest.mark.parametrize("epsilon", [0.1, 1.0, 8.0, 100.0, 5000.0])
def test_epsilon_from_sigma_inverts_sigma_from_epsilon(epsilon):
    delta, sens = 1e-5, 3.0
    sigma = analytic_gaussian_sigma(epsilon=epsilon, delta=delta, l2_sensitivity=sens)
    recovered = analytic_gaussian_epsilon_from_sigma(
        sigma=sigma,
        delta=delta,
        l2_sensitivity=sens,
    )
    assert recovered == pytest.approx(epsilon, rel=1e-3)


def test_smaller_sigma_implies_larger_epsilon():
    delta, sens = 1e-5, 1.0
    loose = analytic_gaussian_epsilon_from_sigma(0.1, delta, sens)
    tight = analytic_gaussian_epsilon_from_sigma(10.0, delta, sens)
    assert loose > tight


@pytest.mark.parametrize(
    "kwargs",
    [
        {"epsilon": 0.0, "delta": 1e-5, "l2_sensitivity": 1.0},
        {"epsilon": -1.0, "delta": 1e-5, "l2_sensitivity": 1.0},
        {"epsilon": 1.0, "delta": 0.0, "l2_sensitivity": 1.0},
        {"epsilon": 1.0, "delta": 1.0, "l2_sensitivity": 1.0},
        {"epsilon": 1.0, "delta": 1e-5, "l2_sensitivity": -1.0},
    ],
)
def test_invalid_arguments_are_rejected(kwargs):
    with pytest.raises(ValueError):
        analytic_gaussian_sigma(**kwargs)


# --------------------------------------------------------------------------
# Multiplicative calibration
# --------------------------------------------------------------------------


def test_dense_sigma_c_is_analytic_sigma_over_radius():
    eps, delta, s = 1000.0, 1e-5, 63.1
    sigma_C = dpmult_isotropic_sigma(
        epsilon=eps,
        delta=delta,
        l2_sensitivity=2 * s,
        radius_s=s,
        sparsity=1.0,
    )
    expected = analytic_gaussian_sigma(eps, delta, 2 * s) / s
    assert sigma_C == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("sparsity", [0.001, 0.01, 0.1, 0.5])
def test_sparse_correction_is_one_over_sqrt_density(sparsity):
    """Omitting this factor would under-noise a sparse mask by sqrt(rho)."""
    eps, delta, s = 1000.0, 1e-5, 63.1
    dense = dpmult_isotropic_sigma(eps, delta, 2 * s, s, sparsity=1.0)
    sparse = dpmult_isotropic_sigma(eps, delta, 2 * s, s, sparsity=sparsity)
    assert sparse == pytest.approx(dense / math.sqrt(sparsity), rel=1e-12)


@pytest.mark.parametrize("sparsity", [0.001, 0.01, 0.1, 1.0])
def test_effective_noise_std_is_equal_across_densities(sparsity):
    """Every density must land on the same (epsilon, delta) target.

    The per-coordinate std of the release is sigma_C * s * sqrt(rho); equalizing
    it across densities is the whole point of the correction.
    """
    eps, delta, s = 1000.0, 1e-5, 63.1
    sigma_C = dpmult_isotropic_sigma(eps, delta, 2 * s, s, sparsity=sparsity)
    effective = sigma_C * s * math.sqrt(sparsity)
    assert effective == pytest.approx(
        analytic_gaussian_sigma(eps, delta, 2 * s),
        rel=1e-12,
    )


def test_language_sigma_c_matches_the_paper_runs():
    """Regression against the values recorded by the paper's language runs.

    At s_F = 100.6983 and Delta_2 = 2 s_F, the runs logged sigma_C = 0.46088 at
    rho = 0.1% and 0.046088 at rho = 10% for epsilon = 10000.
    """
    s_f, eps, delta = 100.6983, 10000.0, 1e-5
    sparse = dpmult_isotropic_sigma(eps, delta, 2 * s_f, s_f, sparsity=0.001)
    dense = dpmult_isotropic_sigma(eps, delta, 2 * s_f, s_f, sparsity=0.1)
    assert sparse == pytest.approx(0.4608803043806315, rel=1e-9)
    assert dense == pytest.approx(0.04608803043806315, rel=1e-9)


@pytest.mark.parametrize("sparsity", [0.0, -0.1, 1.5])
def test_invalid_density_is_rejected(sparsity):
    with pytest.raises(ValueError, match="sparsity"):
        dpmult_isotropic_sigma(1000.0, 1e-5, 2.0, 1.0, sparsity=sparsity)


def test_non_positive_radius_is_rejected():
    with pytest.raises(ValueError, match="radius_s"):
        dpmult_isotropic_sigma(1000.0, 1e-5, 2.0, 0.0, sparsity=1.0)


# --------------------------------------------------------------------------
# Diagnostics
# --------------------------------------------------------------------------


def test_isotropic_check_flags_a_dominated_mechanism():
    """Large mechanism noise relative to the data residual: regime holds."""
    residual = torch.full((32,), 0.01)
    report = verify_isotropic_condition(
        sigma_C=1.0,
        radius_s=10.0,
        sigma_X_diag=residual,
        threshold_ratio=10.0,
    )
    assert report["satisfied"] is True
    assert report["min_ratio"] > 10.0


def test_isotropic_check_flags_a_violated_regime():
    residual = torch.full((32,), 100.0)
    report = verify_isotropic_condition(
        sigma_C=1e-3,
        radius_s=1.0,
        sigma_X_diag=residual,
        threshold_ratio=10.0,
    )
    assert report["satisfied"] is False


def test_isotropic_check_accounts_for_density():
    """A sparse mask lowers the effective variance by exactly rho."""
    residual = torch.full((16,), 1.0)
    dense = verify_isotropic_condition(1.0, 10.0, residual, sparsity=1.0)
    sparse = verify_isotropic_condition(1.0, 10.0, residual, sparsity=0.01)
    assert sparse["mechanism_var"] == pytest.approx(dense["mechanism_var"] * 0.01)


def test_f_of_w_on_the_identity_is_the_smallest_residual_std():
    variances = torch.tensor([4.0, 9.0, 16.0])
    margin = compute_f_of_W(torch.eye(3), variances)
    assert margin == pytest.approx(2.0)  # sqrt(min variance)


def test_f_of_w_is_zero_for_a_singular_matrix():
    w = torch.eye(3)
    w[:, 1] = 0.0  # a degenerate output coordinate: no guarantee is claimed
    assert compute_f_of_W(w, torch.ones(3)) == 0.0


def test_f_of_w_rejects_shape_mismatch():
    with pytest.raises(ValueError, match="W must be a square matrix"):
        compute_f_of_W(torch.ones(3, 4), torch.ones(3))
    with pytest.raises(ValueError, match="sigma_X_diag"):
        compute_f_of_W(torch.eye(3), torch.ones(5))
