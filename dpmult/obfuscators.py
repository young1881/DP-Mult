"""The four release mechanisms compared in the paper.

All four mechanisms first project each input row onto the L₂ sphere of radius s
(paper eq.~1); the `x` in the formulas below is the projected row.

    no_noise      identity; the clean baseline (no noise added)
    add_gauss     y = x + sigma * N(0, I)      additive, per-record draw
    static_mult   y = x @ W,  W = I + mask * C  multiplicative, W fixed
    dp_mult       y = x @ W,  W = I + mask * V  multiplicative, V trained

Two invariants hold throughout and are load-bearing for the threat model:

1. Every mechanism perturbs at BOTH training and evaluation time. The untrusted
   side never sees a cleaner object at inference than it saw during training.
   `add_gauss` redraws its noise on every forward pass; the multiplicative
   mechanisms are deterministic given W, which is drawn once and reused.

2. The multiplicative mechanisms always operate in W-space -- there is no
   `if self.training` branch that would switch W off. `dp_mult` trains the
   entries of V under the fixed mask, so the sparsity pattern never changes.

For the language task the flattened (seq_len * hidden_dim) dimension makes a
dense W infeasible, so `FlatStaticMultObfuscator` / `FlatDPMultObfuscator`
store only the non-zero entries of Delta = W - I in COO form and stream the
product in chunks (see `_IndexedSparseMulFn`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Custom autograd for the sparse trainable W.
#
# torch.sparse.mm materializes a dense (nd x nd) gradient when the sparse
# tensor carries requires_grad values, which is fatal at nd = 49152. Both
# passes below stream over the nnz axis in chunks, so peak memory is
# O(B * chunk) instead of O(B * nnz) -- at B=32 and nnz ~ 1e8 the un-chunked
# (B, nnz) intermediates are several GB each and OOM a 32GB card.
# ---------------------------------------------------------------------------

# Cap the (B, chunk) intermediate at roughly this many elements.
_INDEXED_MUL_ELEM_CAP = 200_000_000


def _resolve_chunk(batch_size: int, nnz: int) -> int:
    if nnz <= 0:
        return 1
    chunk = max(1, _INDEXED_MUL_ELEM_CAP // max(1, batch_size))
    return min(chunk, nnz)


class _IndexedSparseMulFn(torch.autograd.Function):
    """Compute perturbation = x_flat @ Delta with indexed ops only.

    Delta is given in COO form: Delta[rows[k], cols[k]] = values[k], so

        perturbation[b, j] = sum_{k: cols[k] == j} x_flat[b, rows[k]] * values[k]

    The nnz axis is processed in chunks, so no (B, nnz) tensor is materialized.
    Backward computes the gradient w.r.t. `values` (and w.r.t. `x_flat` only if
    required) the same way, never the dense (nd x nd) gradient.
    """

    @staticmethod
    def forward(ctx, x_flat, rows, cols, values, flat_dim, chunk):
        batch_size = x_flat.size(0)
        nnz = values.numel()
        perturbation = torch.zeros(
            batch_size, flat_dim, device=x_flat.device, dtype=x_flat.dtype,
        )
        for s in range(0, nnz, chunk):
            e = min(s + chunk, nnz)
            r, c, v = rows[s:e], cols[s:e], values[s:e]
            contrib = x_flat[:, r] * v.unsqueeze(0)  # (B, e-s)
            perturbation.scatter_add_(1, c.unsqueeze(0).expand(batch_size, -1), contrib)
        ctx.save_for_backward(x_flat, rows, cols, values)
        ctx.flat_dim = flat_dim
        ctx.chunk = chunk
        return perturbation

    @staticmethod
    def backward(ctx, grad_output):
        x_flat, rows, cols, values = ctx.saved_tensors
        batch_size = grad_output.size(0)
        nnz = values.numel()
        chunk = ctx.chunk
        need_x = ctx.needs_input_grad[0]
        need_v = ctx.needs_input_grad[3]

        grad_values = torch.empty_like(values) if need_v else None
        grad_x = (
            torch.zeros(
                batch_size, ctx.flat_dim,
                device=grad_output.device, dtype=grad_output.dtype,
            )
            if need_x else None
        )
        for s in range(0, nnz, chunk):
            e = min(s + chunk, nnz)
            r, c, v = rows[s:e], cols[s:e], values[s:e]
            grad_at_cols = grad_output[:, c]  # (B, e-s)
            if need_v:
                # dL/dvalues[k] = sum_b grad_output[b, cols[k]] * x_flat[b, rows[k]]
                grad_values[s:e] = (grad_at_cols * x_flat[:, r]).sum(dim=0)
            if need_x:
                # dL/dx_flat[b, i] = sum_{k: rows[k] == i} grad_output[b, cols[k]] * values[k]
                grad_scaled = grad_at_cols * v.unsqueeze(0)
                grad_x.scatter_add_(1, r.unsqueeze(0).expand(batch_size, -1), grad_scaled)

        return grad_x, None, None, grad_values, None, None


def _indexed_sparse_mul(x_flat, rows, cols, values, flat_dim):
    chunk = _resolve_chunk(x_flat.size(0), values.numel())
    return _IndexedSparseMulFn.apply(x_flat, rows, cols, values, flat_dim, chunk)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _normalize_method_name(method: str) -> str:
    return method.strip().lower().replace("-", "_")


def _clamp_sparsity(sparsity: float) -> float:
    return max(0.0, min(1.0, float(sparsity)))


def create_sparse_mask(input_dim: int, sparsity: float) -> torch.Tensor:
    """Return a (p, p) 0/1 mask with `sparsity` fraction of entries set.

    Entries are chosen uniformly at random over the whole matrix, so column
    counts are Binomial rather than fixed. The calibration in
    `privacy.dpmult_isotropic_sigma` accounts for the mean density.
    """
    sparsity_value = _clamp_sparsity(sparsity)
    total = input_dim * input_dim
    nonzero = int(total * sparsity_value)
    flat = torch.zeros(total, dtype=torch.float32)
    if nonzero > 0:
        idx = torch.randperm(total)[:nonzero]
        flat[idx] = 1.0
    return flat.reshape(input_dim, input_dim)


def max_norm_clip_rows(x: torch.Tensor, norm_c: float, eps: float = 1e-6) -> torch.Tensor:
    """Scale each record down so its L2 norm is at most `norm_c`.

    Unlike `utils.project_rows_l2` this only shrinks: records already inside the
    ball are untouched. It is what bounds the sensitivity of `add_gauss`.
    """
    shape = x.shape
    flat = x.reshape(x.size(0), -1)
    total_norm = torch.linalg.vector_norm(flat, ord=2, dim=-1)
    clip_coef = float(norm_c) / (total_norm + eps)
    clip_coef_clamped = torch.clamp(clip_coef, max=1.0)
    clipped = flat * clip_coef_clamped.unsqueeze(-1)
    return clipped.reshape(shape)


@dataclass
class MaskStats:
    nonzero_ratio: float
    zero_ratio: float


class BaseObfuscator(nn.Module):
    method_name: str

    def __init__(self, input_dim: int, sigma: float, sparsity: float):
        super().__init__()
        self.input_dim = int(input_dim)
        self.sigma = float(sigma)
        self.sparsity = _clamp_sparsity(sparsity)

    def get_mask(self) -> Optional[torch.Tensor]:
        return None

    def get_weight_matrix(self) -> Optional[torch.Tensor]:
        return None

    def prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        return x

    def get_mask_stats(self) -> MaskStats:
        mask = self.get_mask()
        if mask is None:
            return MaskStats(nonzero_ratio=0.0, zero_ratio=1.0)
        nonzero_ratio = float(mask.mean().item())
        return MaskStats(nonzero_ratio=nonzero_ratio, zero_ratio=1.0 - nonzero_ratio)


# ---------------------------------------------------------------------------
# Mechanisms
# ---------------------------------------------------------------------------


class NoNoiseObfuscator(BaseObfuscator):
    """Clean baseline: releases the projected input unchanged."""

    method_name = "no_noise"

    def __init__(self, input_dim: int, sigma: float = 0.0, sparsity: float = 0.0):
        super().__init__(input_dim=input_dim, sigma=sigma, sparsity=sparsity)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class AddGaussObfuscator(BaseObfuscator):
    """Additive isotropic Gaussian: clip each record to `clip_norm_c`, then noise.

    This is the noise form of forward-pass and local input-level mechanisms, and
    the paper's additive reference. `sigma` is the per-coordinate std calibrated
    by `privacy.analytic_gaussian_sigma` at the worst-case sensitivity.

    The noise is redrawn on every forward pass, at training and at evaluation
    alike: the release is stochastic, so the untrusted side never receives a
    de-noised object at inference.
    """

    method_name = "add_gauss"

    def __init__(self, input_dim: int, sigma: float, sparsity: float = 0.0,
                 clip_norm_c: float = 1.0):
        super().__init__(input_dim=input_dim, sigma=sigma, sparsity=sparsity)
        if clip_norm_c < 0:
            raise ValueError("clip_norm_c must be >= 0")
        self.clip_norm_c = float(clip_norm_c)

    def prepare_input(self, x: torch.Tensor) -> torch.Tensor:
        return max_norm_clip_rows(x, norm_c=self.clip_norm_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        clipped = self.prepare_input(x)
        if self.sigma == 0.0:
            return clipped
        return clipped + (self.sigma * torch.randn_like(clipped))


class StaticMultObfuscator(BaseObfuscator):
    """Multiplicative release with a fixed W = I + mask * C (dense storage).

    W is drawn once at construction and held as a buffer, so the release is a
    single change of basis shared by every record, applied identically at
    training and evaluation.
    """

    method_name = "static_mult"

    def __init__(self, input_dim: int, sigma: float, sparsity: float):
        super().__init__(input_dim=input_dim, sigma=sigma, sparsity=sparsity)
        mask = create_sparse_mask(input_dim=input_dim, sparsity=sparsity)
        identity = torch.eye(input_dim, dtype=torch.float32)
        init_noise = sigma * torch.randn(input_dim, input_dim)
        w = identity + (mask * init_noise)
        self.register_buffer("mask", mask)
        self.register_buffer("W", w)

    def get_mask(self) -> Optional[torch.Tensor]:
        return self.mask

    def get_weight_matrix(self) -> Optional[torch.Tensor]:
        return self.W

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.W.to(device=x.device, dtype=x.dtype)


class DPMultObfuscator(BaseObfuscator):
    """Multiplicative release with a trained W = I + mask * V (dense storage).

    V is initialized from the calibrated Gaussian draw and then optimized by the
    enclave alongside the model. The mask is a fixed buffer, so training changes
    the values of W but never its sparsity pattern; W is applied identically at
    training and evaluation.
    """

    method_name = "dp_mult"

    def __init__(self, input_dim: int, sigma: float, sparsity: float):
        super().__init__(input_dim=input_dim, sigma=sigma, sparsity=sparsity)
        mask = create_sparse_mask(input_dim=input_dim, sparsity=sparsity)
        identity = torch.eye(input_dim, dtype=torch.float32)
        init_v = sigma * torch.randn(input_dim, input_dim) * mask
        self.register_buffer("mask", mask)
        self.register_buffer("identity", identity)
        self.V = nn.Parameter(init_v)

    def get_mask(self) -> Optional[torch.Tensor]:
        return self.mask

    def get_weight_matrix(self) -> Optional[torch.Tensor]:
        return self.identity + (self.mask * self.V)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.identity + (self.mask * self.V)
        return x @ w.to(device=x.device, dtype=x.dtype)


class FlatStaticMultObfuscator(BaseObfuscator):
    """Fixed W on the flattened (seq_len * hidden_dim) token block.

    Uses W = I + Delta with Delta sparse in COO form, so only the non-zero
    entries are stored: a dense W would be (49152 x 49152) at the paper's
    language configuration. Forward is y = x + x @ Delta.
    """

    method_name = "static_mult"

    def __init__(self, seq_len: int, hidden_dim: int, sigma: float, sparsity: float):
        flat_dim = seq_len * hidden_dim
        super().__init__(input_dim=flat_dim, sigma=sigma, sparsity=sparsity)
        self.seq_len = int(seq_len)
        self.hidden_dim = int(hidden_dim)
        self.flat_dim = int(flat_dim)

        # Sample O(nnz) indices directly: materializing a full flat_dim^2
        # permutation would OOM at the target scale.
        total_elements = flat_dim * flat_dim
        num_nonzero = int(total_elements * _clamp_sparsity(sparsity))
        if num_nonzero > 0:
            row_indices = torch.randint(0, flat_dim, (num_nonzero,))
            col_indices = torch.randint(0, flat_dim, (num_nonzero,))
            indices = torch.stack([row_indices, col_indices], dim=0)  # (2, nnz)
            values = sigma * torch.randn(num_nonzero)
        else:
            indices = torch.zeros(2, 0, dtype=torch.long)
            values = torch.zeros(0)

        # coalesce() sums any duplicate (row, col) pairs from the sampling.
        delta = torch.sparse_coo_tensor(indices, values, size=(flat_dim, flat_dim))
        delta = delta.coalesce()
        self.register_buffer("_delta_indices", delta.indices())
        self.register_buffer("_delta_values", delta.values())
        self._num_nonzero = delta.indices().shape[1]

    # Cached CSR transpose, built lazily on first forward.
    _delta_t_csr: Optional[torch.Tensor] = None

    def _get_delta(self) -> torch.Tensor:
        return torch.sparse_coo_tensor(
            self._delta_indices, self._delta_values,
            size=(self.flat_dim, self.flat_dim),
        )

    def _get_delta_t_csr(self, device, dtype) -> torch.Tensor:
        """Delta^T in CSR (cached); CSR kernels are far faster than COO here."""
        if self._delta_t_csr is None or self._delta_t_csr.device != device:
            delta = self._get_delta().to(device=device, dtype=dtype)
            self._delta_t_csr = delta.t().coalesce().to_sparse_csr()
        return self._delta_t_csr

    def get_mask_stats(self) -> MaskStats:
        total = self.flat_dim * self.flat_dim
        ratio = self._num_nonzero / total if total > 0 else 0.0
        return MaskStats(nonzero_ratio=ratio, zero_ratio=1.0 - ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, hidden_dim)
        batch_size = x.size(0)
        x_flat = x.reshape(batch_size, -1)
        delta_t_csr = self._get_delta_t_csr(x_flat.device, x_flat.dtype)
        # x @ Delta = (Delta^T @ x^T)^T
        perturbation = torch.sparse.mm(delta_t_csr, x_flat.t()).t()
        y_flat = x_flat + perturbation
        return y_flat.reshape(batch_size, self.seq_len, self.hidden_dim)


class FlatDPMultObfuscator(BaseObfuscator):
    """Trained W on the flattened token block; only Delta's values are learned.

    The sparse pattern (indices) is fixed at construction; the values are
    parameters. Evaluation takes a gradient-free CSR path, training the chunked
    autograd path, but both apply the same W.
    """

    method_name = "dp_mult"

    def __init__(self, seq_len: int, hidden_dim: int, sigma: float, sparsity: float):
        flat_dim = seq_len * hidden_dim
        super().__init__(input_dim=flat_dim, sigma=sigma, sparsity=sparsity)
        self.seq_len = int(seq_len)
        self.hidden_dim = int(hidden_dim)
        self.flat_dim = int(flat_dim)

        total_elements = flat_dim * flat_dim
        num_nonzero = int(total_elements * _clamp_sparsity(sparsity))
        if num_nonzero > 0:
            row_indices = torch.randint(0, flat_dim, (num_nonzero,))
            col_indices = torch.randint(0, flat_dim, (num_nonzero,))
            indices = torch.stack([row_indices, col_indices], dim=0)
            init_values = sigma * torch.randn(num_nonzero)
        else:
            indices = torch.zeros(2, 0, dtype=torch.long)
            init_values = torch.zeros(0)

        tmp = torch.sparse_coo_tensor(
            indices, init_values, size=(flat_dim, flat_dim),
        ).coalesce()
        self.register_buffer("_delta_indices", tmp.indices())
        self._delta_values = nn.Parameter(tmp.values().clone())
        self._num_nonzero = tmp.indices().shape[1]

    def _get_delta(self) -> torch.Tensor:
        return torch.sparse_coo_tensor(
            self._delta_indices, self._delta_values,
            size=(self.flat_dim, self.flat_dim),
        )

    def get_mask_stats(self) -> MaskStats:
        total = self.flat_dim * self.flat_dim
        ratio = self._num_nonzero / total if total > 0 else 0.0
        return MaskStats(nonzero_ratio=ratio, zero_ratio=1.0 - ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        x_flat = x.reshape(batch_size, -1)

        if not self.training:
            # No gradient needed: use the fast CSR product.
            delta_coo = self._get_delta().to(device=x_flat.device, dtype=x_flat.dtype)
            delta_t_csr = delta_coo.t().coalesce().to_sparse_csr()
            perturbation = torch.sparse.mm(delta_t_csr, x_flat.t()).t()
        else:
            # Chunked autograd, to avoid the dense (nd x nd) gradient.
            rows = self._delta_indices[0].to(device=x_flat.device)
            cols = self._delta_indices[1].to(device=x_flat.device)
            vals = self._delta_values.to(dtype=x_flat.dtype)
            perturbation = _indexed_sparse_mul(x_flat, rows, cols, vals, self.flat_dim)

        y_flat = x_flat + perturbation
        return y_flat.reshape(batch_size, self.seq_len, self.hidden_dim)


# ---------------------------------------------------------------------------
# Registries and factories
# ---------------------------------------------------------------------------

# The four mechanisms the paper reports, in table order.
PAPER_METHODS = ("no_noise", "add_gauss", "static_mult", "dp_mult")

# Mechanisms whose release is x @ W. These are the ones for which sparsity is
# meaningful, for which sigma_C is calibrated by dpmult_isotropic_sigma, and for
# which the f(W) / isotropy diagnostics are reported.
MULTIPLICATIVE_METHODS = frozenset({"static_mult", "dp_mult"})

# Mechanisms dispatched through the flattened (per-sentence) obfuscators in the
# language task. The vision task always uses build_obfuscator with
# input_dim = C*H*W, which is per-record by construction.
FLAT_METHODS = frozenset({"static_mult", "dp_mult"})


def canonicalize_method_name(method: str) -> str:
    """Normalize a CLI method name and reject anything outside PAPER_METHODS.

    No aliases are accepted: this artifact is a fresh snapshot, so legacy names
    would only invite confusion with the paper's terminology.
    """
    key = _normalize_method_name(method)
    if key not in PAPER_METHODS:
        raise ValueError(
            f"Unsupported method '{method}'. Supported: {', '.join(PAPER_METHODS)}"
        )
    return key


def build_obfuscator(
    method: str,
    input_dim: int,
    sigma: float,
    sparsity: float,
    clip_norm_c: float = 1.0,
) -> BaseObfuscator:
    """Build the dense-W obfuscator for a p-dimensional release (vision task)."""
    key = canonicalize_method_name(method)
    if key == "no_noise":
        return NoNoiseObfuscator(input_dim=input_dim, sigma=sigma, sparsity=sparsity)
    if key == "add_gauss":
        return AddGaussObfuscator(
            input_dim=input_dim, sigma=sigma, sparsity=sparsity,
            clip_norm_c=clip_norm_c,
        )
    if key == "static_mult":
        return StaticMultObfuscator(input_dim=input_dim, sigma=sigma, sparsity=sparsity)
    if key == "dp_mult":
        return DPMultObfuscator(input_dim=input_dim, sigma=sigma, sparsity=sparsity)
    raise AssertionError(f"unreachable: {key}")  # canonicalize_method_name guards this


def build_flat_obfuscator(
    method: str,
    seq_len: int,
    hidden_dim: int,
    sigma: float,
    sparsity: float,
) -> BaseObfuscator:
    """Build the COO-sparse obfuscator on the flattened token block (language)."""
    key = canonicalize_method_name(method)
    if key == "static_mult":
        return FlatStaticMultObfuscator(
            seq_len=seq_len, hidden_dim=hidden_dim, sigma=sigma, sparsity=sparsity,
        )
    if key == "dp_mult":
        return FlatDPMultObfuscator(
            seq_len=seq_len, hidden_dim=hidden_dim, sigma=sigma, sparsity=sparsity,
        )
    raise ValueError(
        f"Method '{method}' is not a flattened multiplicative mechanism. "
        f"Supported: {', '.join(sorted(FLAT_METHODS))}"
    )
