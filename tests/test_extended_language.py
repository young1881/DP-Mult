import torch

from dpmult.language.extended import (
    EvaluationCachedFlatDPMultAdapt,
    project_embedding_sphere,
)
from dpmult.obfuscators import FlatDPMultAdaptObfuscator


def test_projection_one_radius_per_sequence_and_zero_pole():
    x = torch.tensor([[[3.0, 0.0], [0.0, 4.0]], [[0.3, 0.0], [0.0, 0.4]], [[0.0, 0.0], [0.0, 0.0]]])
    projected = project_embedding_sphere(x, 2.0)
    torch.testing.assert_close(projected.flatten(1).norm(dim=1), torch.full((3,), 2.0))
    torch.testing.assert_close(projected[0], x[0] * 0.4)
    torch.testing.assert_close(projected[1], projected[0])
    torch.testing.assert_close(projected[2].flatten(), torch.tensor([2.0, 0.0, 0.0, 0.0]))


def test_eval_cache_tracks_updates_and_preserves_training_gradients():
    torch.manual_seed(5)
    original = FlatDPMultAdaptObfuscator(4, 6, 0.2, 0.5)
    torch.manual_seed(5)
    cached = EvaluationCachedFlatDPMultAdapt(4, 6, 0.2, 0.5)
    cached.load_state_dict(original.state_dict())
    x = torch.randn(2, 4, 6)
    original.eval()
    cached.eval()
    with torch.no_grad():
        assert torch.allclose(original(x), cached(x), atol=1e-6)
        first = cached._eval_csr
        cached(x)
        assert cached._eval_csr is first
        original._delta_values.add_(0.1)
        cached._delta_values.add_(0.1)
        assert torch.allclose(original(x), cached(x), atol=1e-6)
        assert cached._eval_csr is not first
    original.train()
    cached.train()
    assert cached._eval_csr is None
    original(x).sum().backward()
    cached(x).sum().backward()
    assert torch.allclose(original._delta_values.grad, cached._delta_values.grad)
