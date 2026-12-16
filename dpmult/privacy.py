"""Noise calibration for the input-level perturbation mechanisms.

All mechanisms in this artifact are calibrated as a SINGLE release: the enclave
draws its noise (or its matrix W) once and reuses it, so there is no
composition over training steps. Budgets are therefore stated for one release
under worst-case sensitivity.

References:
- Balle & Wang (2018), "Improving the Gaussian Mechanism for Differential
  Privacy: Analytical Calibration and Optimal Denoising," ICML, Algorithm 1.
  Implemented by `analytic_gaussian_sigma`; valid for any epsilon > 0, unlike
  the classical (epsilon < 1) closed form.
- The multiplicative release Y = X_tilde @ W with W = I + C and
  C[k, j] ~ N(0, sigma_C^2) is calibrated by `dpmult_isotropic_sigma`: in the
  regime sigma_C^2 s^2 >> rho_j^2 it reduces to a scalar analytic Gaussian with
  L2 sensitivity ||Delta||_2 <= 2s and per-coordinate noise std sigma_C * s.
  `verify_isotropic_condition` checks that regime on real data;
  `compute_f_of_W` reports the per-coordinate margin as a drift diagnostic for
  a trained W.
"""

from __future__ import annotations

import math

import torch
from scipy.stats import norm


def analytic_gaussian_sigma(
    epsilon: float,
    delta: float,
    l2_sensitivity: float,
    tol: float = 1e-12,
) -> float:
    """Return the Balle-Wang analytic Gaussian sigma for any epsilon > 0."""
    if epsilon <= 0:
        raise ValueError("epsilon must be > 0")
    if not (0 < delta < 1):
        raise ValueError("delta must be in (0, 1)")
    if l2_sensitivity < 0:
        raise ValueError("l2_sensitivity must be >= 0")
    if l2_sensitivity == 0:
        return 0.0

    def Phi(x: float) -> float:
        return float(norm.cdf(x))

    def exp_epsilon_phi(x: float) -> float:
        log_val = float(epsilon + norm.logcdf(x))
        if log_val < -745.0:
            return 0.0
        if log_val > 709.0:
            return float("inf")
        return math.exp(log_val)

    def B_plus(v: float) -> float:
        return Phi(math.sqrt(epsilon * v)) - exp_epsilon_phi(-math.sqrt(epsilon * (v + 2.0)))

    def B_minus(u: float) -> float:
        return Phi(-math.sqrt(epsilon * u)) - exp_epsilon_phi(-math.sqrt(epsilon * (u + 2.0)))

    delta_0 = Phi(0.0) - exp_epsilon_phi(-math.sqrt(2.0 * epsilon))

    def search_increasing(fn, target: float) -> float:
        lo = 0.0
        hi = 1.0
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
        lo = 0.0
        hi = 1.0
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
        v_star = 0.0 if abs(delta - delta_0) <= tol else search_increasing(B_plus, delta)
        alpha = math.sqrt(1.0 + v_star / 2.0) - math.sqrt(v_star / 2.0)
    else:
        u_star = search_decreasing(B_minus, delta)
        alpha = math.sqrt(1.0 + u_star / 2.0) + math.sqrt(u_star / 2.0)

    return alpha * float(l2_sensitivity) / math.sqrt(2.0 * epsilon)


def analytic_gaussian_epsilon_from_sigma(
    sigma: float,
    delta: float,
    l2_sensitivity: float,
    *,
    eps_lo: float = 1e-3,
    eps_hi: float = 1e7,
    tol: float = 1e-6,
) -> float:
    """Inverse of `analytic_gaussian_sigma`: the epsilon a given noise std meets.

    `analytic_gaussian_sigma` is strictly decreasing in epsilon, so a smaller
    sigma implies a larger epsilon. Used to report the "implied epsilon" of a
    trained C = W - I whose empirical std has drifted from the calibrated value.
    Returns eps_hi (a finite cap) when sigma is so small that the true epsilon
    exceeds the search range, and eps_lo when sigma already exceeds the noise at
    eps_lo.
    """
    if sigma <= 0 or l2_sensitivity <= 0:
        return float("inf")
    s_at_lo = analytic_gaussian_sigma(eps_lo, delta, l2_sensitivity)  # largest sigma
    s_at_hi = analytic_gaussian_sigma(eps_hi, delta, l2_sensitivity)  # smallest sigma
    if sigma >= s_at_lo:
        return eps_lo
    if sigma <= s_at_hi:
        return eps_hi
    lo, hi = eps_lo, eps_hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if analytic_gaussian_sigma(mid, delta, l2_sensitivity) > sigma:
            lo = mid  # sigma still too large -> need more epsilon
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def dpmult_isotropic_sigma(
    epsilon: float,
    delta: float,
    l2_sensitivity: float,
    radius_s: float,
    sparsity: float = 1.0,
) -> float:
    """Calibrate sigma_C for the multiplicative release in the isotropic regime.

    In the isotropic regime (sigma_C^2 s^2 >> rho_j^2 for all j), the release
    Y = X_tilde @ W with W = I + mask * C and C[k, j] ~ N(0, sigma_C^2) reduces
    to a scalar Gaussian mechanism whose per-output-coordinate noise std is

        dense  (sparsity = 1):  sigma_C * s
        sparse (sparsity < 1):  sigma_C * s * sqrt(sparsity)

    The mask zeroes a (1 - sparsity) fraction of the entries of C per column,
    which lowers the per-column noise variance by that factor, while the signal
    is unchanged because it flows through the identity component. Equating the
    effective std to the analytic Gaussian target therefore gives

        sigma_C = analytic_gaussian_sigma(eps, delta, ||Delta||_2)
                  / (s * sqrt(sparsity))

    so every density meets the same (epsilon, delta) target. Omitting the
    1/sqrt(sparsity) factor would under-noise a sparse mask by sqrt(sparsity).

    Parameters
    ----------
    epsilon, delta : float
        Target privacy budget for the single release.
    l2_sensitivity : float
        ||Delta||_2. The worst case over the projected sphere is 2 * radius_s.
    radius_s : float
        Projection radius s, i.e. ||x_tilde||_2 = s after `project_rows_l2`.
    sparsity : float
        Fraction of non-zero entries of the mask, in (0, 1]. 1.0 is dense.
    """
    if radius_s <= 0:
        raise ValueError("radius_s must be > 0")
    sparsity_val = float(sparsity)
    if sparsity_val <= 0 or sparsity_val > 1.0:
        raise ValueError("sparsity must be in (0, 1]")
    sigma_noise = analytic_gaussian_sigma(
        epsilon=epsilon,
        delta=delta,
        l2_sensitivity=l2_sensitivity,
    )
    return sigma_noise / (radius_s * math.sqrt(sparsity_val))


def verify_isotropic_condition(
    sigma_C: float,
    radius_s: float,
    sigma_X_diag: torch.Tensor,
    threshold_ratio: float = 10.0,
    sparsity: float = 1.0,
) -> dict:
    """Check the isotropic regime that `dpmult_isotropic_sigma` assumes.

    The regime requires the effective mechanism variance to dominate the data
    residual variance eta_k^2 in every coordinate:

        dense:  sigma_C^2 * s^2              >> eta_k^2
        sparse: sigma_C^2 * s^2 * sparsity   >> eta_k^2

    For W close to the identity (small sigma_C) rho_j is approximately eta_j,
    so the check reduces to the ratios below. Reported in each run's
    `diagnostics.json` rather than enforced, so a violated regime is visible.

    Returns
    -------
    dict
        satisfied, mechanism_var, max_residual_var, min_ratio, median_ratio,
        fraction_above_threshold, threshold_ratio.
    """
    sparsity_val = max(1e-30, min(1.0, float(sparsity)))
    mechanism_var = sigma_C**2 * radius_s**2 * sparsity_val
    eta_sq = sigma_X_diag.detach().cpu().to(dtype=torch.float64)
    eta_sq = eta_sq.clamp(min=1e-30)
    max_residual_var = float(eta_sq.max().item())
    median_residual_var = float(eta_sq.median().item())
    ratios = mechanism_var / eta_sq
    min_ratio = float(ratios.min().item())
    median_ratio = float(ratios.median().item())
    fraction_above = float((ratios >= threshold_ratio).float().mean().item())
    return {
        "satisfied": min_ratio >= threshold_ratio,
        "mechanism_var": mechanism_var,
        "max_residual_var": max_residual_var,
        "median_residual_var": median_residual_var,
        "min_ratio": min_ratio,
        "median_ratio": median_ratio,
        "fraction_above_threshold": fraction_above,
        "threshold_ratio": threshold_ratio,
    }


def compute_f_of_W(W: torch.Tensor, sigma_X_diag: torch.Tensor) -> float:
    """Per-coordinate margin m(W) = min_j rho_j(W) / ||w_j||_2.

    For each output coordinate (column) j of W, with w_j = W[:, j] and
    per-coordinate residual std sigma_k = sqrt(Sigma_X[k]),

        rho_j(W) = sqrt(sum_k sigma_k^2 W[k, j]^2),

    so rho_j(W) / ||w_j||_2 is the sigma-weighted RMS over column j. The
    guarantee binds on every column, hence the minimum over j. Returns 0.0 if
    any column of W is degenerate (zero norm, i.e. W singular), a case for
    which no guarantee is claimed.
    """
    W = W.detach().to(dtype=torch.float64)
    sigma_X_diag = sigma_X_diag.detach().to(dtype=torch.float64, device=W.device)
    if W.ndim != 2 or W.shape[0] != W.shape[1]:
        raise ValueError("W must be a square matrix")
    if sigma_X_diag.ndim != 1 or sigma_X_diag.numel() != W.shape[0]:
        raise ValueError("sigma_X_diag must have shape (p,) matching W")

    var = sigma_X_diag.clamp(min=0.0)  # sigma_k^2 per input coordinate k
    w_sq = W * W  # W[k, j]^2
    col_sq_norm = w_sq.sum(dim=0)  # ||w_j||_2^2, shape (p,)
    rho_sq = (var.unsqueeze(1) * w_sq).sum(dim=0)  # rho_j(W)^2, shape (p,)
    if bool((col_sq_norm <= 0).any()):
        return 0.0
    margins = (rho_sq / col_sq_norm).sqrt()
    return float(margins.min().item())
