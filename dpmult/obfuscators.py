"""The three input-level mechanisms compared in the paper.

Given a sphere-projected input row x of L2 norm s:

    Clean      y = x                        No perturbation (sphere-projected baseline)
    Add-Gauss  y = x + z, z ~ N(0, s_a^2 I) Fresh independent Gaussian noise each pass
    DP-Mult    y = x @ (I_p + C)            Fixed dense matrix C_{k,j} ~ N(0, sigma^2)

For DP-Mult, C is sampled once inside the simulated enclave and held fixed
across training and evaluation. For Add-Gauss, noise is redrawn on every
forward pass at both training and evaluation time.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


def max_norm_clip_rows(x: torch.Tensor, norm_c: float, eps: float = 1e-6) -> torch.Tensor:
    """Clip each row so its L2 norm is at most ``norm_c`` (idempotent on the sphere)."""
    shape = x.shape
    flat = x.reshape(x.size(0), -1)
    norms = torch.linalg.vector_norm(flat, ord=2, dim=-1)
    coef = torch.clamp(float(norm_c) / (norms.clamp_min(eps)), max=1.0)
    return (flat * coef.unsqueeze(-1)).reshape(shape)


class BaseObfuscator(nn.Module):
    method_name: str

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

    def __init__(self, input_dim: int, sigma: float = 0.0):
        super().__init__(input_dim=input_dim, sigma=sigma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class AddGaussObfuscator(BaseObfuscator):
    """Independently resampled additive isotropic Gaussian perturbation."""

    method_name = "Add-Gauss"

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


class DPMultObfuscator(BaseObfuscator):
    """Fixed dense multiplicative perturbation Y = X_tilde @ (I_p + C)."""

    method_name = "DP-Mult"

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


PAPER_METHODS = ("Clean", "Add-Gauss", "DP-Mult")


def canonicalize_method_name(method: str) -> str:
    """Normalize method names to the paper labels: Clean, Add-Gauss, DP-Mult."""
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
    """Construct the perturbation module for one of the paper's three methods."""
    key = canonicalize_method_name(method)
    if key == "Clean":
        return CleanObfuscator(input_dim=input_dim, sigma=0.0)
    if key == "Add-Gauss":
        return AddGaussObfuscator(input_dim=input_dim, sigma=sigma, clip_norm_c=clip_norm_c)
    if key == "DP-Mult":
        return DPMultObfuscator(input_dim=input_dim, sigma=sigma, generator=generator)
    raise AssertionError(f"unreachable: {key}")
