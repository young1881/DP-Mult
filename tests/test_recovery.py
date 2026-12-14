import pytest
import torch

from dpmult.attacks.recovery import (
    blind_distribution_map,
    gaussian_transport,
    image_metrics,
    paired_inverse,
    reconstruction_metrics,
    ridge_map,
    y_only_whitening,
)


@pytest.mark.parametrize("n", [7, 30])
def test_ridge_primal_and_dual_agree_with_regularized_objective(n):
    s = torch.randn(n, 12, dtype=torch.float64)
    t = torch.randn(n, 5, dtype=torch.float64)
    b, c = ridge_map(s, t, 0.01)
    sc, tc = s - s.mean(0), t - t.mean(0)
    alpha = 0.01 * sc.square().sum() / 12
    residual = sc.T @ (sc @ b - tc) + alpha * b
    assert residual.abs().max() < 1e-10
    assert torch.allclose(s.mean(0) @ b + c, t.mean(0))


def test_paired_map_recovers_independent_records_without_test_targets():
    x = torch.randn(120, 8, dtype=torch.float64)
    w = torch.randn(8, 8, dtype=torch.float64) + 3 * torch.eye(8)
    b, c, info = paired_inverse(x @ w, x)
    heldout = torch.randn(30, 8, dtype=torch.float64)
    assert (heldout @ w @ b + c - heldout).square().mean() < 1e-5
    assert info["disclosed_pairs"] == 120


def test_unpaired_moment_attack_does_not_depend_on_correspondences():
    x = torch.randn(300, 6, dtype=torch.float64)
    y = x * torch.arange(1, 7, dtype=torch.float64)
    b, c = gaussian_transport(y, x)
    bb, cc = gaussian_transport(y[torch.randperm(len(y))], x[torch.randperm(len(x))])
    assert torch.allclose(b, bb, atol=1e-8)
    assert torch.allclose(c, cc, atol=1e-8)
    assert torch.allclose((y @ b + c).mean(0), x.mean(0), atol=1e-8)


def test_blind_optimizer_and_reconstruction_sanity():
    x = torch.randn(120, 6)
    y = torch.randn(120, 6)
    b, c, info = blind_distribution_map(y, x, steps=3)
    assert torch.isfinite(y @ b + c).all()
    assert len(info["history"]) == 2
    metrics = reconstruction_metrics(x, x)
    assert metrics["normalized_mse"] == 0
    assert metrics["cosine"] == pytest.approx(1.0, abs=1e-6)
    image = torch.rand(4, 3, 32, 32)
    im = image_metrics(image, image)
    assert im["ssim"] == pytest.approx(1.0, abs=1e-6)
    assert im["psnr_db"] > 100


def test_y_alone_has_change_of_basis_ambiguity():
    x = torch.randn(20, 6, dtype=torch.float64)
    w = torch.randn(6, 6, dtype=torch.float64)
    a = torch.randn(6, 6, dtype=torch.float64) + 3 * torch.eye(6)
    assert torch.allclose(x @ w, (x @ a) @ torch.linalg.solve(a, w), atol=1e-10)


def test_y_only_factor_uses_no_private_inputs_and_is_invertible():
    y = torch.randn(40, 12, dtype=torch.float64)
    b, c, w = y_only_whitening(y, 3.0)
    assert torch.allclose(b @ w, torch.eye(12, dtype=torch.float64), atol=1e-8)
    assert torch.allclose((y @ b + c).mean(0), torch.zeros(12, dtype=torch.float64), atol=1e-8)
