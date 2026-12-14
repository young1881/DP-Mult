import pytest
import torch

from scripts.nlp_batch import diagnostic_sample_indices


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("size", [0, 1, 17, 4096, 24038972, 229902378])
def test_large_sparse_diagnostics_stay_in_bounds(size, device):
    indices = diagnostic_sample_indices(size, device)
    assert indices.dtype == torch.long
    assert len(indices) == min(4096, size)
    if size:
        assert indices[0] == 0
        assert indices[-1] == size - 1
        assert torch.all((indices >= 0) & (indices < size))
        assert torch.all(indices[1:] > indices[:-1])
