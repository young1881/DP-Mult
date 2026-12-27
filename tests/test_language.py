"""CPU unit tests for the no-padding text front ends, backends, and training loop."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from dpmult.language.data import (
    PreparedTextSplits,
    encode_full_document_features,
    encode_window_features,
    filter_and_deduplicate_windows,
)
from dpmult.language.loop import run_language_experiment
from dpmult.language.models import TEXT_TASKS, build_text_backend, get_text_task
from dpmult.utils import project_rows_l2


def test_text_task_registry_matches_paper():
    assert set(TEXT_TASKS.keys()) == {
        "ag_tiny12",
        "ag_mini12",
        "ag_cnn12",
        "ag_dan",
        "imdb_tiny24",
        "imdb_dan",
    }
    assert get_text_task("ag_tiny12").input_dim == 1536
    assert get_text_task("ag_mini12").input_dim == 3072
    assert get_text_task("ag_cnn12").input_dim == 1536
    assert get_text_task("imdb_tiny24").input_dim == 3072
    assert get_text_task("ag_dan").input_dim == 768
    assert get_text_task("imdb_dan").input_dim == 768


def test_window_filtering_and_deduplication():
    train = np.array(
        [
            [500, 501, 502],
            [500, 501, 502],  # duplicate -> dropped
            [600, 601, 602],  # matches test -> dropped
            [700, 0, 702],    # forbidden pad 0 -> dropped
            [800, 100, 802],  # forbidden [UNK] 100 -> dropped
            [900, 901, 902],
            [910, 911, 912],
            [920, 921, 922],
        ],
        dtype=np.int32,
    )
    train_y = np.zeros(len(train), dtype=np.int64)
    test = np.array([[600, 601, 602], [600, 601, 602], [610, 611, 612]], dtype=np.int32)
    test_y = np.zeros(len(test), dtype=np.int64)

    splits = filter_and_deduplicate_windows(train, train_y, test, test_y, val_ratio=0.25)
    assert len(splits["train"]) + len(splits["val"]) == 4  # rows 0, 5, 6, 7
    assert len(splits["test"]) == 3
    assert len(splits["risk"]) == 2  # deduplicated test windows


def test_window_and_full_doc_encoders_and_backends():
    class DummyEmb(nn.Module):
        def __init__(self, vocab: int = 1000, dim: int = 128):
            super().__init__()
            self.w = nn.Embedding(vocab, dim)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            return self.w(input_ids)

    emb = DummyEmb()
    ids = torch.randint(104, 999, (6, 12))
    win_x = encode_window_features(ids, emb, radius=1.0)
    assert win_x.shape == (6, 1536)
    assert torch.allclose(win_x.norm(dim=1), torch.ones(6), atol=1e-5)

    doc_x = encode_full_document_features([[104, 200, 100], [300, 400]], torch.randn(1000, 768))
    assert doc_x.shape == (2, 768)
    assert torch.allclose(doc_x.norm(dim=1), torch.ones(2), atol=1e-5)

    for task_name in ("ag_cnn12", "ag_dan", "ag_tiny12"):
        spec = get_text_task(task_name)
        backend = build_text_backend(spec, pretrained=False)
        out = backend(torch.randn(4, spec.input_dim))
        assert out.shape == (4, spec.num_classes)


def test_language_loop_smoke_cached_and_additive(tmp_path):
    spec = get_text_task("ag_dan")
    torch.manual_seed(0)
    splits = PreparedTextSplits(
        train_x=project_rows_l2(torch.randn(40, spec.input_dim), 1.0),
        train_y=torch.randint(0, spec.num_classes, (40,)),
        val_x=project_rows_l2(torch.randn(12, spec.input_dim), 1.0),
        val_y=torch.randint(0, spec.num_classes, (12,)),
        test_x=project_rows_l2(torch.randn(12, spec.input_dim), 1.0),
        test_y=torch.randint(0, spec.num_classes, (12,)),
    )
    res_fixed = run_language_experiment(
        {
            "task_name": "ag_dan",
            "method": "DP-Mult",
            "epsilon": 1000.0,
            "epochs": 2,
            "batch_size": 16,
            "device": "cpu",
            "out_dir": str(tmp_path),
            "save_checkpoint": True,
        },
        splits=splits,
        pretrained_backend=False,
    )
    assert res_fixed["final_metrics"]["cached_releases"] is True
    assert res_fixed["final_metrics"]["epsilon_chi"] == 500.0

    res_add = run_language_experiment(
        {
            "task_name": "ag_dan",
            "method": "Add-Gauss",
            "epsilon": 1000.0,
            "epochs": 2,
            "batch_size": 16,
            "device": "cpu",
            "out_dir": str(tmp_path),
        },
        splits=splits,
        pretrained_backend=False,
    )
    assert res_add["final_metrics"]["cached_releases"] is False
