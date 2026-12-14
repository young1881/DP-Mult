"""Linear recovery with paired examples or an independent, unpaired prior.

No function in this module receives evaluation targets, private W, or labels.
Rows are records; affine maps act on the right.
"""

import torch
from torch import nn
from torch.nn import functional as F


def ridge_map(source, target, relative_alpha):
    """Centered ridge, dual below feature dimension, primal otherwise."""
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


def paired_inverse(y, x, alphas=(1e-5, 1e-3, 0.1, 1.0, 10.0)):
    """Tune only within the k disclosed pairs, then refit all k pairs."""
    cut = max(2, int(len(x) * 0.8))
    if cut >= len(x):
        raise ValueError("Need at least four disclosed pairs")
    scores = []
    for a in alphas:
        b, c = ridge_map(y[:cut], x[:cut], a)
        scores.append(float((y[cut:] @ b + c - x[cut:]).square().mean()))
    alpha = alphas[min(range(len(scores)), key=scores.__getitem__)]
    b, c = ridge_map(y, x, alpha)
    return b, c, dict(relative_alpha=alpha, validation_mse=scores, disclosed_pairs=len(x))


def spd_power(matrix, power):
    values, vectors = torch.linalg.eigh((matrix + matrix.T) * 0.5)
    floor = values.abs().max().clamp_min(1e-12) * 1e-5
    return (vectors * values.clamp_min(floor).pow(power)) @ vectors.T


def gaussian_transport(y, public):
    """Unpaired Gaussian OT baseline: match moments, no correspondences."""
    ym, xm = y.mean(0), public.mean(0)
    yc, xc = y - ym, public - xm
    cy = yc.T @ yc / max(1, len(y) - 1)
    cx = xc.T @ xc / max(1, len(public) - 1)
    root = spd_power(cy, 0.5)
    inverse = spd_power(cy, -0.5)
    b = inverse @ spd_power(root @ cx @ root, 0.5) @ inverse
    return b, xm - ym @ b


def y_only_whitening(y, radius):
    """Y-only candidate under an explicit zero-mean isotropic-X hypothesis.

    Uses the public projection radius as a scale guess, not a private X norm.
    Even with that hypothesis, the unknown rotation cannot be identified.
    """
    mean = y.mean(0)
    centered = y - mean
    cov = centered.T @ centered / max(1, len(y) - 1)
    # Fixed shrinkage handles n<d; no X is consulted to choose the shrinkage.
    cov = (
        0.9 * cov
        + 0.1 * torch.eye(y.shape[1], device=y.device, dtype=y.dtype) * cov.diagonal().mean()
    )
    scale = radius / (y.shape[1] ** 0.5)
    b = spd_power(cov, -0.5) * scale
    return b, -mean @ b, spd_power(cov, 0.5) / scale


def sliced_distance(a, b, directions):
    return ((a @ directions).sort(0).values - (b @ directions).sort(0).values).square().mean()


def blind_distribution_map(y, public, steps=300, seed=0):
    """Fit inverse from unpaired distributions; hold out unpaired validation.

    Gaussian OT initialization followed by sliced-Wasserstein matching. Best
    iteration uses only disjoint, unpaired public/release validation batches.
    The map is restricted to be linear-affine, like the underlying release.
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
    history = [dict(step=0, validation=best_score)]
    batch = min(128, len(yt), len(pt))
    scale = pt.square().mean().clamp_min(1e-12)
    for step in range(1, steps + 1):
        yi = yt[torch.randint(len(yt), (batch,), generator=gen, device=y.device)]
        pi = pt[torch.randint(len(pt), (batch,), generator=gen, device=y.device)]
        dirs = F.normalize(
            torch.randn(y.shape[1], 64, generator=gen, device=y.device, dtype=y.dtype), dim=0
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
                history.append(dict(step=step, validation=score))
                if score < best_score:
                    best_score = score
                    best = (b.detach().clone(), c.detach().clone())
    return *best, dict(history=history, selection="unpaired validation sliced distance")


def reconstruction_metrics(pred, target):
    error = (pred - target).square().sum(1)
    return dict(
        normalized_mse=float((error / target.square().sum(1).clamp_min(1e-12)).mean()),
        cosine=float(F.cosine_similarity(pred, target, dim=1).mean()),
    )


def image_metrics(pred, target):
    """Inputs in [0,1], standard local 11x11 Gaussian SSIM, RGB average."""
    mse = (pred - target).square().flatten(1).mean(1)
    psnr = -10 * torch.log10(mse.clamp_min(1e-12))
    axis = torch.arange(11, device=pred.device, dtype=pred.dtype) - 5
    kernel = torch.exp(-axis.square() / (2 * 1.5**2))
    kernel /= kernel.sum()
    window = (kernel[:, None] * kernel[None, :]).expand(3, 1, 11, 11)

    def conv(x):
        return F.conv2d(x, window, groups=3)

    mx, my = conv(pred), conv(target)
    vx, vy = conv(pred * pred) - mx * mx, conv(target * target) - my * my
    cov = conv(pred * target) - mx * my
    ssim = (
        (2 * mx * my + 0.01**2)
        * (2 * cov + 0.03**2)
        / ((mx * mx + my * my + 0.01**2) * (vx + vy + 0.03**2))
    )
    return dict(psnr_db=float(psnr.mean()), ssim=float(ssim.mean()))
