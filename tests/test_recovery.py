"""CPU unit tests for offline image and text reconstruction estimators."""

from __future__ import annotations

import torch
import torch.nn as nn

from dpmult.attacks.recovery import (
    blind_distribution_map,
    decode_token_windows,
    gaussian_transport,
    image_metrics,
    paired_inverse,
    reconstruction_metrics,
    score_token_windows,
    y_only_whitening,
)
from dpmult.obfuscators import DPMultObfuscator
from dpmult.utils import project_rows_l2


def test_paired_ridge_recovers_linear_map():
    torch.manual_seed(0)
    p = 16
    x = project_rows_l2(torch.randn(80, p), radius=4.0)
    w = DPMultObfuscator(input_dim=p, sigma=0.05).W
    y = x @ w

    b, c, info = paired_inverse(y[:60].double(), x[:60].double())
    pred = (y[60:].double() @ b + c).float()
    metrics = reconstruction_metrics(pred, x[60:])
    assert info["disclosed_pairs"] == 60
    assert metrics["cosine"] > 0.999
    assert metrics["normalized_mse"] < 1e-4


def test_unpaired_whitening_ot_and_blind_map():
    torch.manual_seed(1)
    p = 12
    x = project_rows_l2(torch.randn(120, p), radius=3.0)
    public = project_rows_l2(torch.randn(120, p), radius=3.0)
    w = DPMultObfuscator(input_dim=p, sigma=0.1).W
    y = x @ w

    bw, cw, _ = y_only_whitening(y, radius=3.0, shrinkage=0.1)
    assert (y @ bw + cw).shape == x.shape

    bot, cot = gaussian_transport(y, public)
    assert (y @ bot + cot).shape == x.shape

    bb, cb, meta = blind_distribution_map(y, public, steps=10, seed=0)
    assert (y @ bb + cb).shape == x.shape
    assert len(meta["history"]) >= 2


def test_image_ssim_identity():
    imgs = torch.rand(4, 3, 32, 32)
    m = image_metrics(imgs, imgs)
    assert m["ssim"] > 0.9999


def test_exact_token_window_decoding():
    class TinyBertEmb(nn.Module):
        def __init__(self, vocab: int = 200, seq_len: int = 4, dim: int = 16):
            super().__init__()
            self.word_embeddings = nn.Embedding(vocab, dim)
            self.position_embeddings = nn.Embedding(seq_len, dim)
            self.token_type_embeddings = nn.Embedding(2, dim)
            self.LayerNorm = nn.LayerNorm(dim)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            pos = torch.arange(ids.size(1)).unsqueeze(0)
            x = (
                self.word_embeddings(ids)
                + self.position_embeddings(pos)
                + self.token_type_embeddings(torch.zeros_like(ids))
            )
            return self.LayerNorm(x)

    torch.manual_seed(2)
    emb = TinyBertEmb()
    truth = torch.randint(104, 200, (10, 4))
    vecs = project_rows_l2(emb(truth).flatten(1), radius=1.0)
    decoded = decode_token_windows(vecs, emb, seq_len=4, hidden_dim=16)
    scores = score_token_windows(decoded, truth)
    assert scores["complete"] == 10
    assert scores["exact_window_rate"] == 1.0
