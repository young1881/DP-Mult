"""Offline linear reconstruction estimators and metrics for images and text.

No estimator in this module receives evaluation targets, the secret matrix W,
labels, gradients, or classifier access. Rows are records; affine maps act on
the right (``y @ B + c``).
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import nn
from torch.nn import functional as F

# WordPiece special / unknown tokens excluded during no-padding window decoding.
FORBIDDEN_TOKEN_IDS = (0, 100, 101, 102, 103)


def ridge_map(
    source: torch.Tensor,
    target: torch.Tensor,
    relative_alpha: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Centered ridge regression; solves in dual form when n < p and primal otherwise."""
    sm, tm = source.mean(0), target.mean(0)
    s, t = source - sm, target - tm
    alpha = relative_alpha * s.square().sum() / s.shape[1]
    alpha = alpha.clamp_min(torch.finfo(s.dtype).eps)
    if len(s) < s.shape[1]:
        gram = s @ s.T
        gram.diagonal().add_(alpha)
        b = s.T @ torch.linalg.solve(gram, t)
    else:
        gram = s.T @ s
        gram.diagonal().add_(alpha)
        b = torch.linalg.solve(gram, s.T @ t)
    return b, tm - sm @ b


def paired_inverse(
    y: torch.Tensor,
    x: torch.Tensor,
    alphas: Sequence[float] = (1e-5, 1e-3, 0.1, 1.0, 10.0),
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Select the ridge penalty by 80/20 MSE on the k known pairs, then refit all k pairs."""
    cut = max(2, int(len(x) * 0.8))
    if cut >= len(x):
        raise ValueError("Need at least four disclosed pairs")
    scores = []
    for a in alphas:
        b, c = ridge_map(y[:cut], x[:cut], a)
        scores.append(float((y[cut:] @ b + c - x[cut:]).square().mean()))
    alpha = alphas[min(range(len(scores)), key=scores.__getitem__)]
    b, c = ridge_map(y, x, alpha)
    return b, c, {"relative_alpha": alpha, "validation_mse": scores, "disclosed_pairs": len(x)}


def spd_power(matrix: torch.Tensor, power: float) -> torch.Tensor:
    """Symmetric matrix power with a relative eigenvalue floor for numerical stability."""
    values, vectors = torch.linalg.eigh((matrix + matrix.T) * 0.5)
    floor = values.abs().max().clamp_min(1e-12) * 1e-5
    return (vectors * values.clamp_min(floor).pow(power)) @ vectors.T


def gaussian_transport(
    y: torch.Tensor,
    public: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpaired Gaussian optimal transport map between release and public distributions."""
    ym, xm = y.mean(0), public.mean(0)
    yc, xc = y - ym, public - xm
    cy = yc.T @ yc / max(1, len(y) - 1)
    cx = xc.T @ xc / max(1, len(public) - 1)
    root = spd_power(cy, 0.5)
    inverse = spd_power(cy, -0.5)
    b = inverse @ spd_power(root @ cx @ root, 0.5) @ inverse
    return b, xm - ym @ b


def y_only_whitening(
    y: torch.Tensor,
    radius: float,
    shrinkage: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Y-only whitening with fixed covariance shrinkage (10% in the paper)."""
    mean = y.mean(0)
    centered = y - mean
    cov = centered.T @ centered / max(1, len(y) - 1)
    eye = torch.eye(y.shape[1], device=y.device, dtype=y.dtype)
    cov = (1.0 - shrinkage) * cov + shrinkage * eye * cov.diagonal().mean()
    scale = float(radius) / (y.shape[1] ** 0.5)
    b = spd_power(cov, -0.5) * scale
    return b, -mean @ b, spd_power(cov, 0.5) / scale


def sliced_distance(a: torch.Tensor, b: torch.Tensor, directions: torch.Tensor) -> torch.Tensor:
    return ((a @ directions).sort(0).values - (b @ directions).sort(0).values).square().mean()


def blind_distribution_map(
    y: torch.Tensor,
    public: torch.Tensor,
    steps: int = 300,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Gaussian OT initialization refined with 300 Adam steps under sliced Wasserstein loss.

    Model selection uses disjoint, unpaired validation splits of ``y`` and ``public``.
    """
    gen = torch.Generator(device=y.device).manual_seed(seed)
    y = y[torch.randperm(len(y), generator=gen, device=y.device)]
    public = public[torch.randperm(len(public), generator=gen, device=y.device)]
    nval = min(256, len(y) // 5, len(public) // 5)
    yval, pval = y[:nval], public[:nval]
    yt, pt = y[nval:], public[nval:]
    with torch.no_grad():
        initial, offset = gaussian_transport(yt, pt)
    b = nn.Parameter(initial.clone())
    c = nn.Parameter(offset.clone())
    opt = torch.optim.Adam([b, c], lr=1e-4)
    directions = torch.randn(y.shape[1], 128, generator=gen, device=y.device, dtype=y.dtype)
    directions = F.normalize(directions, dim=0)
    with torch.no_grad():
        best_score = float(sliced_distance(yval @ b + c, pval, directions))
        best = (b.detach().clone(), c.detach().clone())
    history = [{"step": 0, "validation": best_score}]
    batch = min(128, len(yt), len(pt))
    scale = pt.square().mean().clamp_min(1e-12)
    for step in range(1, steps + 1):
        yi = yt[torch.randint(len(yt), (batch,), generator=gen, device=y.device)]
        pi = pt[torch.randint(len(pt), (batch,), generator=gen, device=y.device)]
        dirs = F.normalize(
            torch.randn(y.shape[1], 64, generator=gen, device=y.device, dtype=y.dtype),
            dim=0,
        )
        opt.zero_grad()
        loss = sliced_distance(yi @ b + c, pi, dirs) / scale
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite blind attack loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([b, c], 1.0)
        opt.step()
        if step % 25 == 0 or step == steps:
            with torch.no_grad():
                score = float(sliced_distance(yval @ b + c, pval, directions))
                history.append({"step": step, "validation": score})
                if score < best_score:
                    best_score = score
                    best = (b.detach().clone(), c.detach().clone())
    return *best, {"history": history, "selection": "unpaired validation sliced distance"}


def reconstruction_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    error = (pred - target).square().sum(1)
    return {
        "normalized_mse": float((error / target.square().sum(1).clamp_min(1e-12)).mean()),
        "cosine": float(F.cosine_similarity(pred, target, dim=1).mean()),
    }


def image_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """PSNR and 11x11 Gaussian SSIM averaged over RGB channels for inputs in [0, 1]."""
    mse = (pred - target).square().flatten(1).mean(1)
    psnr = -10 * torch.log10(mse.clamp_min(1e-12))
    axis = torch.arange(11, device=pred.device, dtype=pred.dtype) - 5
    kernel = torch.exp(-axis.square() / (2 * 1.5**2))
    kernel /= kernel.sum()
    window = (kernel[:, None] * kernel[None, :]).expand(3, 1, 11, 11)

    def conv(x: torch.Tensor) -> torch.Tensor:
        return F.conv2d(x, window, groups=3)

    mx, my = conv(pred), conv(target)
    vx, vy = conv(pred * pred) - mx * mx, conv(target * target) - my * my
    cov = conv(pred * target) - mx * my
    ssim = (
        (2 * mx * my + 0.01**2)
        * (2 * cov + 0.03**2)
        / ((mx * mx + my * my + 0.01**2) * (vx + vy + 0.03**2))
    )
    return {"psnr_db": float(psnr.mean()), "ssim": float(ssim.mean())}


@torch.inference_mode()
def decode_token_windows(
    vectors: torch.Tensor,
    embeddings: nn.Module,
    seq_len: int,
    hidden_dim: int,
    topk: int = 5,
    batch_size: int = 512,
    forbidden_ids: Sequence[int] = FORBIDDEN_TOKEN_IDS,
) -> torch.Tensor:
    """Decode concatenated ``(N, seq_len * hidden_dim)`` vectors by position-wise cosine match.

    Matches each position slice against the frozen BERT embedding table
    ``LayerNorm(word_embeddings + token_type_embeddings[0] + position_embeddings[pos])``,
    excluding ``forbidden_ids``. Returns top-k token IDs of shape ``(N, seq_len, topk)``.
    """
    words = embeddings.word_embeddings.weight + embeddings.token_type_embeddings.weight[0]
    forbidden = list(forbidden_ids)
    result = torch.empty((len(vectors), seq_len, topk), dtype=torch.long, device="cpu")
    for pos in range(seq_len):
        table = F.normalize(
            embeddings.LayerNorm(words + embeddings.position_embeddings.weight[pos]),
            dim=-1,
        )
        for start in range(0, len(vectors), batch_size):
            chunk = vectors[start : start + batch_size, pos * hidden_dim : (pos + 1) * hidden_dim]
            scores = F.normalize(chunk, dim=-1) @ table.T
            if forbidden:
                scores[:, forbidden] = -torch.inf
            result[start : start + len(chunk), pos] = scores.topk(topk, dim=1).indices.cpu()
    return result


def score_token_windows(
    decoded_topk: torch.Tensor,
    truth_ids: torch.Tensor,
) -> dict[str, float | int]:
    """Score exact full-window recovery (all positions exact in order) and token accuracy."""
    truth = truth_ids.long().cpu()
    top = decoded_topk.long().cpu()
    top1_match = top[:, :, 0] == truth
    topk_match = (top == truth.unsqueeze(-1)).any(dim=-1)
    exact_window = top1_match.all(dim=1)
    return {
        "complete": int(exact_window.sum().item()),
        "records": int(len(truth)),
        "exact_window_rate": float(exact_window.float().mean().item()),
        "token_top1": float(top1_match.float().mean().item()),
        "token_topk": float(topk_match.float().mean().item()),
    }
