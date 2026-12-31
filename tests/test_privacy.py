"""Unit tests for privacy calibration helpers (Gaussian, Laplace, DL-LDP, eps_chi)."""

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


def test_laplace_l1_scale():
    scale = privacy.laplace_l1_scale(epsilon=1000.0, input_dim=3072, radius_s=63.077084375)
    expected = 2.0 * math.sqrt(3072.0) * 63.077084375 / 1000.0
    assert math.isclose(scale, expected, rel_tol=1e-12)
    assert privacy.laplace_l1_scale(100.0, 768, 1.0) > privacy.laplace_l1_scale(1000.0, 768, 1.0)


def test_dlldp_piecewise_composition_calibration():
    alpha_small = privacy.dlldp_piecewise_alpha(epsilon=100.0, delta=1e-5, input_dim=768)
    alpha_large = privacy.dlldp_piecewise_alpha(epsilon=1000.0, delta=1e-5, input_dim=768)
    assert 0.0 < alpha_small < alpha_large
    assert privacy.dlldp_composed_delta(768, 1000.0, alpha_large) <= 1e-5
    assert privacy.dlldp_composed_delta(768, 100.0, alpha_small) <= 1e-5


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
    with pytest.raises(ValueError):
        privacy.laplace_l1_scale(0.0, 3072, 1.0)
    with pytest.raises(ValueError):
        privacy.dlldp_piecewise_alpha(100.0, 0.0, 768)
