"""The five input-level mechanisms compared in the paper.

Given a sphere-projected input row x of L2 norm s:

    Clean      y = x                        Sphere-projected baseline (no noise)
    Add-Gauss  y = x + z, z ~ N(0, s_a^2 I) Per-forward isotropic additive Gaussian
    Laplace    y = x + z, z ~ Lap(0, b)     Per-forward whole-vector Laplace (pure eps)
    DL-LDP     y = restore_s(PM(x/||x||oo)) Per-forward coordinate-wise piecewise + 0.5 dropout
    DP-Mult    y = x @ (I_p + C)            Fixed dense matrix C_{k,j} ~ N(0, sigma^2)

For DP-Mult, C is sampled once inside the simulated enclave and held fixed
across training and evaluation. For Add-Gauss, Laplace, and DL-LDP, noise is
redrawn on every forward pass at both training and evaluation time; DL-LDP
additionally applies training-time input dropout (p = 0.5, disabled at eval).
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from dpmult.utils import project_rows_l2


def max_norm_clip_rows(x: torch.Tensor, norm_c: float, eps: float = 1e-6) -> torch.Tensor:
    """Clip each row so its L2 norm is at most ``norm_c`` (idempotent on the sphere)."""
    shape = x.shape
    flat = x.reshape(x.size(0), -1)
    norms = torch.linalg.vector_norm(flat, ord=2, dim=-1)
    coef = torch.clamp(float(norm_c) / (norms.clamp_min(eps)), max=1.0)
    return (flat * coef.unsqueeze(-1)).reshape(shape)


class BaseObfuscator(nn.Module):
    method_name: str
    resamples_each_forward: bool = False

    def __init__(self, input_dim: int, sigma: float):
        super().__init__()
        self.input_dim = int(input_dim)
        self.sigma = float(sigma)

    def get_weight_matrix(self) -> Optional[torch.Tensor]:
        return None

    def prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        return x


class CleanObfuscator(BaseObfuscator):
    """Sphere-projected clean baseline (identity map)."""

    method_name = "Clean"
    resamples_each_forward = False

    def __init__(self, input_dim: int, sigma: float = 0.0):
        super().__init__(input_dim=input_dim, sigma=sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class AddGaussObfuscator(BaseObfuscator):
    """Independently resampled additive isotropic Gaussian perturbation."""

    method_name = "Add-Gauss"
    resamples_each_forward = True

    def __init__(self, input_dim: int, sigma: float, clip_norm_c: float = 1.0):
        super().__init__(input_dim=input_dim, sigma=sigma)
        if clip_norm_c < 0:
            raise ValueError("clip_norm_c must be >= 0")
        self.clip_norm_c = float(clip_norm_c)

    def prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        return max_norm_clip_rows(x, norm_c=self.clip_norm_c)

    def forward(
        self,
        x: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        clipped = self.prepare_input(x)
        if self.sigma == 0.0:
            return clipped
        noise = torch.randn(
            clipped.shape,
            device=clipped.device,
            dtype=clipped.dtype,
            generator=generator,
        )
        return clipped + self.sigma * noise


class LaplaceObfuscator(BaseObfuscator):
    """Independently resampled whole-vector additive Laplace perturbation (pure epsilon)."""

    method_name = "Laplace"
    resamples_each_forward = True

    def __init__(self, input_dim: int, scale: float, clip_norm_c: float = 1.0):
        super().__init__(input_dim=input_dim, sigma=scale)
        if scale < 0:
            raise ValueError("scale must be >= 0")
        if clip_norm_c < 0:
            raise ValueError("clip_norm_c must be >= 0")
        self.scale = float(scale)
        self.clip_norm_c = float(clip_norm_c)

    def prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        return max_norm_clip_rows(x, norm_c=self.clip_norm_c)

    def forward(
        self,
        x: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        clipped = self.prepare_input(x)
        if self.scale == 0.0:
            return clipped
        a = torch.empty_like(clipped).exponential_(generator=generator)
        b = torch.empty_like(clipped).exponential_(generator=generator)
        return clipped + (a - b) * self.scale


def piecewise_perturb(
    u: torch.Tensor,
    alpha: float,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Apply the Wang et al. (2019) piecewise mechanism to coordinates in [-1, 1]."""
    if alpha <= 0:
        raise ValueError("alpha must be > 0")
    u64 = u.double()
    ratio = math.exp(float(alpha) / 2.0)
    c_val = 1.0 + 2.0 / math.expm1(float(alpha) / 2.0)
    width = c_val - 1.0
    left = ((c_val + 1.0) * u64 - width) / 2.0
    inside = torch.rand(
        u64.shape, device=u64.device, dtype=torch.float64, generator=generator
    ) < ratio / (ratio + 1.0)
    uniform = torch.rand(u64.shape, device=u64.device, dtype=torch.float64, generator=generator)
    outside = -c_val + uniform * (c_val + 1.0)
    outside = torch.where(outside < left, outside, outside + width)
    return torch.where(inside, left + uniform * width, outside) / c_val


class DLLDPObfuscator(BaseObfuscator):
    """DL-LDP baseline adapted to arbitrary-range normalized representations.

    Rescales each row by its L_inf norm into [-1, 1]^p, applies the coordinate-wise
    piecewise mechanism with per-coordinate budget alpha, restores the sphere radius,
    and applies inverted input dropout (p = 0.5) during training.
    """

    method_name = "DL-LDP"
    resamples_each_forward = True

    def __init__(
        self,
        input_dim: int,
        alpha: float,
        clip_norm_c: float = 1.0,
        dropout_p: float = 0.5,
    ):
        super().__init__(input_dim=input_dim, sigma=alpha)
        if alpha <= 0:
            raise ValueError("alpha must be > 0")
        if clip_norm_c <= 0:
            raise ValueError("clip_norm_c must be > 0")
        if not (0.0 <= dropout_p < 1.0):
            raise ValueError("dropout_p must be in [0, 1)")
        self.alpha = float(alpha)
        self.clip_norm_c = float(clip_norm_c)
        self.dropout_p = float(dropout_p)

    def prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        return max_norm_clip_rows(x, norm_c=self.clip_norm_c)

    def forward(
        self,
        x: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        dropout_generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        clipped = self.prepare_input(x)
        x64 = clipped.double()
        tiny = torch.finfo(x64.dtype).tiny
        max_abs = x64.abs().amax(dim=1, keepdim=True)
        u = torch.where(max_abs > 0, x64 / max_abs.clamp_min(tiny), torch.zeros_like(x64))
        u = u.clamp(-1.0, 1.0)
        z = piecewise_perturb(u, self.alpha, generator=generator)
        y = project_rows_l2(z, radius=self.clip_norm_c, eps=tiny).to(dtype=clipped.dtype)
        if self.training and self.dropout_p > 0.0:
            gen = dropout_generator if dropout_generator is not None else generator
            keep_mask = (
                torch.rand(y.shape, device=y.device, dtype=y.dtype, generator=gen)
                >= self.dropout_p
            )
            y = y * keep_mask.to(y.dtype) / (1.0 - self.dropout_p)
        return y


class DPMultObfuscator(BaseObfuscator):
    """Fixed dense multiplicative perturbation Y = X_tilde @ (I_p + C)."""

    method_name = "DP-Mult"
    resamples_each_forward = False

    def __init__(
        self,
        input_dim: int,
        sigma: float,
        generator: Optional[torch.Generator] = None,
    ):
        super().__init__(input_dim=input_dim, sigma=sigma)
        identity = torch.eye(self.input_dim, dtype=torch.float32)
        noise = self.sigma * torch.randn(
            (self.input_dim, self.input_dim),
            dtype=torch.float32,
            generator=generator,
        )
        self.register_buffer("W", identity + noise)

    def get_weight_matrix(self) -> Optional[torch.Tensor]:
        return self.W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.W.to(device=x.device, dtype=x.dtype)


PAPER_METHODS = ("Clean", "Add-Gauss", "Laplace", "DL-LDP", "DP-Mult")


def canonicalize_method_name(method: str) -> str:
    """Normalize method names to the paper labels: Clean, Add-Gauss, Laplace, DL-LDP, DP-Mult."""
    key = method.strip().casefold()
    for label in PAPER_METHODS:
        if label.casefold() == key:
            return label
    raise ValueError(f"Unsupported method '{method}'. Supported: {', '.join(PAPER_METHODS)}")


def build_obfuscator(
    method: str,
    input_dim: int,
    sigma: float,
    clip_norm_c: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> BaseObfuscator:
    """Construct the perturbation module for one of the paper's five methods.

    ``sigma`` carries the calibrated mechanism parameter:
    - Add-Gauss / DP-Mult: Gaussian std
    - Laplace: coordinate Laplace scale b
    - DL-LDP: per-coordinate piecewise budget alpha
    """
    key = canonicalize_method_name(method)
    if key == "Clean":
        return CleanObfuscator(input_dim=input_dim, sigma=0.0)
    if key == "Add-Gauss":
        return AddGaussObfuscator(input_dim=input_dim, sigma=sigma, clip_norm_c=clip_norm_c)
    if key == "Laplace":
        return LaplaceObfuscator(input_dim=input_dim, scale=sigma, clip_norm_c=clip_norm_c)
    if key == "DL-LDP":
        return DLLDPObfuscator(input_dim=input_dim, alpha=sigma, clip_norm_c=clip_norm_c)
    if key == "DP-Mult":
        return DPMultObfuscator(input_dim=input_dim, sigma=sigma, generator=generator)
    raise AssertionError(f"unreachable: {key}")
