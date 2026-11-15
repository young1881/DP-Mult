import pytest
import torch

from dpmult.language.extended import EvaluationCachedFlatDPMult
from dpmult.obfuscators import FlatDPMultObfuscator


def test_eval_cache_tracks_updates_and_preserves_training_gradients():
    torch.manual_seed(5)
    original = FlatDPMultObfuscator(4, 6, 0.2, 0.5)
    torch.manual_seed(5)
    cached = EvaluationCachedFlatDPMult(4, 6, 0.2, 0.5)
    cached.load_state_dict(original.state_dict())
    x = torch.randn(2, 4, 6)
    original.eval(); cached.eval()
    with torch.no_grad():
        assert torch.allclose(original(x), cached(x), atol=1e-6)
        first = cached._eval_csr
        cached(x)
        assert cached._eval_csr is first
        original._delta_values.add_(0.1)
        cached._delta_values.add_(0.1)
        assert torch.allclose(original(x), cached(x), atol=1e-6)
        assert cached._eval_csr is not first
    original.train(); cached.train()
    assert cached._eval_csr is None
    original(x).sum().backward(); cached(x).sum().backward()
    assert torch.allclose(original._delta_values.grad, cached._delta_values.grad)
