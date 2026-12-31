"""Noise calibration for single-release input-level perturbation mechanisms.

References:
- Balle & Wang (2018), "Improving the Gaussian Mechanism for Differential
  Privacy: Analytical Calibration and Optimal Denoising", ICML (Algorithm 1).
- Chatzikokolakis et al. (2013), metric-style unit-distance budget convention
  eps_chi = eps / (2 * s), where Delta_2 = 2 * s is the sphere diameter.
- Wang et al. (2019), piecewise mechanism for bounded coordinates (ICDE),
  composed across p coordinates for the DL-LDP baseline (Peng et al., 2026).

For a fixed dense multiplicative perturbation W = I_p + C with i.i.d. entries
C_{k,j} ~ N(0, sigma^2) acting on rows projected to radius s (||x||_2 = s),
single-record calibration uses sensitivity Delta_2 = 2 * s and matches an
isotropic Gaussian release of scale sigma_tilde = sigma * s, so sigma depends
only on (epsilon, delta) and not on s or p. Corollary 1 generalizes this to a
residual ratio theta = d_max / d_min >= 1.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit
from scipy.stats import binom, norm


def analytic_gaussian_sigma(
    epsilon: float,
    delta: float,
    l2_sensitivity: float,
    tol: float = 1e-12,
) -> float:
    """Return the Balle-Wang analytic Gaussian noise std for any epsilon > 0."""
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")
    if not (0 < delta < 1):
        raise ValueError("delta must be in (0, 1)")
    if l2_sensitivity < 0:
        raise ValueError("l2_sensitivity must be >= 0")
    if l2_sensitivity == 0:
        return 0.0

    def phi(x: float) -> float:
        return float(norm.cdf(x))

    def exp_epsilon_phi(x: float) -> float:
        log_val = float(epsilon + norm.logcdf(x))
        if log_val < -745.0:
            return 0.0
        if log_val > 709.0:
            return float("inf")
        return math.exp(log_val)

    def b_plus(v: float) -> float:
        return phi(math.sqrt(epsilon * v)) - exp_epsilon_phi(-math.sqrt(epsilon * (v + 2.0)))

    def b_minus(u: float) -> float:
        return phi(-math.sqrt(epsilon * u)) - exp_epsilon_phi(-math.sqrt(epsilon * (u + 2.0)))

    delta_0 = phi(0.0) - exp_epsilon_phi(-math.sqrt(2.0 * epsilon))

    def search_increasing(fn, target: float) -> float:
        lo, hi = 0.0, 1.0
        while fn(hi) < target:
            hi *= 2.0
            if hi > 1e18:
                raise RuntimeError("Balle-Wang increasing search did not converge")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if fn(mid) < target:
                lo = mid
            else:
                hi = mid
            if hi - lo < tol:
                break
        return 0.5 * (lo + hi)

    def search_decreasing(fn, target: float) -> float:
        lo, hi = 0.0, 1.0
        while fn(hi) > target:
            hi *= 2.0
            if hi > 1e18:
                raise RuntimeError("Balle-Wang decreasing search did not converge")
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if fn(mid) > target:
                lo = mid
            else:
                hi = mid
            if hi - lo < tol:
                break
        return 0.5 * (lo + hi)

    if delta >= delta_0:
        v_star = 0.0 if abs(delta - delta_0) <= tol else search_increasing(b_plus, delta)
        alpha = math.sqrt(1.0 + v_star / 2.0) - math.sqrt(v_star / 2.0)
    else:
        u_star = search_decreasing(b_minus, delta)
        alpha = math.sqrt(1.0 + u_star / 2.0) + math.sqrt(u_star / 2.0)

    return alpha * float(l2_sensitivity) / math.sqrt(2.0 * epsilon)


def dpmult_sigma(
    epsilon: float,
    delta: float,
    radius_s: float = 1.0,
    theta: float = 1.0,
) -> float:
    """Calibrate entrywise std sigma for dense W = I_p + C (Corollary 1).

    For an isolated row (theta = 1.0) on a sphere of radius s, Delta_2 = 2 * s
    and the per-coordinate additive-equivalent std is sigma * s, giving
    sigma = analytic_gaussian_sigma(epsilon, delta, 2 * s) / s (independent of s).
    For residual ratio theta = d_max / d_min >= 1, the required std scales by theta.
    """
    if radius_s <= 0:
        raise ValueError("radius_s must be > 0")
    if theta < 1.0:
        raise ValueError("theta must be >= 1.0")
    sigma_add = analytic_gaussian_sigma(
        epsilon=epsilon,
        delta=delta,
        l2_sensitivity=2.0 * float(radius_s) * float(theta),
    )
    return sigma_add / float(radius_s)


def laplace_l1_scale(epsilon: float, input_dim: int, radius_s: float = 1.0) -> float:
    """Return whole-vector pure-epsilon Laplace scale b = 2 * sqrt(p) * s / epsilon."""
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")
    if input_dim <= 0:
        raise ValueError("input_dim must be > 0")
    if radius_s <= 0:
        raise ValueError("radius_s must be > 0")
    l1_sensitivity = 2.0 * math.sqrt(float(input_dim)) * float(radius_s)
    return l1_sensitivity / float(epsilon)


def dlldp_composed_delta(input_dim: int, epsilon: float, alpha: float) -> float:
    """Return the exact p-fold binomial composition delta bound for alpha-LDP coordinates."""
    if input_dim <= 0:
        raise ValueError("input_dim must be > 0")
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")
    if alpha <= 0:
        raise ValueError("alpha must be > 0")
    k = np.arange(input_dim + 1)
    losses = (2 * k - input_dim) * float(alpha) - float(epsilon)
    tail = losses > 0
    if not np.any(tail):
        return 0.0
    probs = binom.pmf(k[tail], input_dim, float(expit(alpha)))
    return float(probs @ (-np.expm1(-losses[tail])))


def dlldp_piecewise_alpha(
    epsilon: float,
    delta: float,
    input_dim: int,
    *,
    safety_factor: float = 0.9999,
) -> float:
    """Solve per-coordinate piecewise budget alpha so p-fold composition satisfies (eps, delta)."""
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")
    if not (0 < delta < 1):
        raise ValueError("delta must be in (0, 1)")
    if input_dim <= 0:
        raise ValueError("input_dim must be > 0")
    target = float(delta) * float(safety_factor)
    lo = float(epsilon) / float(input_dim)
    hi = max(10.0, lo + 1.0)
    while dlldp_composed_delta(input_dim, epsilon, hi) < float(delta):
        hi *= 2.0
        if hi > 1e12:
            raise RuntimeError("DL-LDP composition calibration did not converge")
    alpha = float(
        brentq(
            lambda a: dlldp_composed_delta(input_dim, epsilon, a) - target,
            lo,
            hi,
            xtol=1e-14,
        )
    )
    cert = dlldp_composed_delta(input_dim, epsilon, alpha)
    if cert > float(delta):
        raise RuntimeError(f"Calibrated DL-LDP delta {cert} exceeds target {delta}")
    return alpha


def epsilon_to_epsilon_chi(epsilon: float, radius_s: float) -> float:
    """Convert diameter budget epsilon to unit-distance budget eps_chi = eps / (2 * s)."""
    if radius_s <= 0:
        raise ValueError("radius_s must be > 0")
    return float(epsilon) / (2.0 * float(radius_s))


def epsilon_chi_to_epsilon(epsilon_chi: float, radius_s: float) -> float:
    """Convert unit-distance budget eps_chi to diameter budget eps = 2 * s * eps_chi."""
    if radius_s <= 0:
        raise ValueError("radius_s must be > 0")
    return 2.0 * float(radius_s) * float(epsilon_chi)
