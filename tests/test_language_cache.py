from types import SimpleNamespace

import pytest
import torch

from dpmult.cache import DiskCache
from dpmult.language import loop


@pytest.mark.parametrize("enabled", [True, False])
def test_language_radius_cache_returns_numeric_radius(tmp_path, monkeypatch, enabled):
    calls = []

    def compute(*args):
        calls.append(1)
        return 100.7

    monkeypatch.setattr(loop, "compute_avg_frobenius_norm", compute)
    args = SimpleNamespace(
        radius_value=None,
        radius_mode="avg_norm",
        dataset="sst2",
        tokenizer_model="bert-base-uncased",
        max_seq_length=64,
    )
    cache = DiskCache(tmp_path, enabled=enabled)
    for _ in range(2):
        mode, radius = loop.resolve_radius_cached(cache, args, 768, None, None, "cpu")
        assert mode == "avg_norm"
        assert radius == pytest.approx(100.7)
    assert len(calls) == (1 if enabled else 2)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
        ),
    ],
)
def test_language_percentiles_on_input_device(device):
    values = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
    stats = loop._percentile_stats(values)
    assert stats["p50"] == pytest.approx(2.5)
    assert stats["p95"] == pytest.approx(3.85)
