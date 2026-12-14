import torch

from dpmult.vision.loop import resolve_normalize_mode
from scripts.nlp_batch import grid
from scripts.recovery_batch import cells
from scripts.text_recovery import hits, paired_prediction


def test_protocol():
    assert {
        resolve_normalize_mode("auto", "eurosat", model) for model in ("resnet18", "vit_b16")
    } == {"imagenet"}
    assert len(set(c["id"] for c in cells())) == 54
    assert len(set(c["id"] for c in grid())) == 198
    selected = [
        c
        for c in grid()
        if c["stage"] == "core" and c["seed"] == 0 and c["epsilon"] in (None, 1000)
    ]
    assert len(selected) == 4


def test_ignore_special_positions_and_empty_sentences():
    ids = torch.tensor([[1, 2, 4], [1, 3, 4], [1, 4, 0]])
    mask = torch.tensor([[0, 1, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.bool)
    top = torch.zeros(3, 3, 5, dtype=torch.long)
    top[0, 1, 0], top[1, 1, 4] = 2, 3
    assert hits(top, ids, mask) == dict(tokens=2, sentences=2, top1=0.5, top5=1.0, exact=0.5)


def test_dual_ridge_recovers_permutation():
    x = torch.randn(64, 8, generator=torch.Generator().manual_seed(17))
    y = x.flip(1)
    pred = paired_prediction(y[48:], x[:48], y[:48])
    assert (pred - x[48:]).norm() / x[48:].norm() < 0.01
