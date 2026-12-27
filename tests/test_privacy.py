"""Unit tests for analytic Gaussian calibration and metric-style eps_chi helpers."""

from __future__ import annotations

import math

import pytest

from dpmult import privacy


def test_analytic_gaussian_sigma_monotonic_and_linear():
    s_small = privacy.analytic_gaussian_sigma(epsilon=100.0, delta=1e-5, l2_sensitivity=2.0)
    s_large = privacy.analytic_gaussian_sigma(epsilon=1000.0, delta=1e-5, l2_sensitivity=2.0)
    assert s_small > s_large > 0.0

    # Scales linearly in L2 sensitivity.
    s_scaled = privacy.analytic_gaussian_sigma(epsilon=1000.0, delta=1e-5, l2_sensitivity=10.0)
    assert math.isclose(s_scaled, 5.0 * s_large, rel_tol=1e-10)


def test_dpmult_sigma_invariant_to_radius():
    sig1 = privacy.dpmult_sigma(epsilon=1000.0, delta=1e-5, radius_s=1.0)
    sig63 = privacy.dpmult_sigma(epsilon=1000.0, delta=1e-5, radius_s=63.077084)
    assert math.isclose(sig1, sig63, rel_tol=1e-12)
    assert math.isclose(sig1, 0.04916357, rel_tol=1e-5)

    # Residual ratio theta > 1 scales required sigma proportionally.
    sig_theta = privacy.dpmult_sigma(epsilon=1000.0, delta=1e-5, radius_s=1.0, theta=2.0)
    assert math.isclose(sig_theta, 2.0 * sig1, rel_tol=1e-12)


def test_epsilon_chi_roundtrip():
    radius = 63.077084375
    eps_chi = privacy.epsilon_to_epsilon_chi(1000.0, radius)
    assert math.isclose(eps_chi, 1000.0 / (2.0 * radius), rel_tol=1e-12)
    assert math.isclose(privacy.epsilon_chi_to_epsilon(eps_chi, radius), 1000.0, rel_tol=1e-12)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        privacy.analytic_gaussian_sigma(0.0, 1e-5, 2.0)
    with pytest.raises(ValueError):
        privacy.analytic_gaussian_sigma(1.0, 1.0, 2.0)
    with pytest.raises(ValueError):
        privacy.dpmult_sigma(1.0, 1e-5, radius_s=0.0)
    with pytest.raises(ValueError):
        privacy.dpmult_sigma(1.0, 1e-5, radius_s=1.0, theta=0.5)
