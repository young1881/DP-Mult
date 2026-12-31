"""CPU unit tests for the eight no-padding text front ends, backends, and training loop."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from dpmult.language.data import (
    PreparedTextSplits,
    encode_full_document_features,
    encode_window_features,
    paper_indices,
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
        "imdb_mini24",
        "imdb_cnn24",
        "imdb_dan",
    }
    assert get_text_task("ag_tiny12").input_dim == 1536
    assert get_text_task("ag_mini12").input_dim == 3072
    assert get_text_task("ag_cnn12").input_dim == 1536
    assert get_text_task("imdb_tiny24").input_dim == 3072
    assert get_text_task("imdb_mini24").input_dim == 6144
    assert get_text_task("imdb_cnn24").input_dim == 3072
    assert get_text_task("ag_dan").input_dim == 768
    assert get_text_task("imdb_dan").input_dim == 768


def test_paper_splits():
    sizes = {
        "ag12": (101368, 11264, 7600),
        "imdb24": (18574, 2064, 24989),
        "agfull": (108000, 12000, 7600),
        "imdbfull": (22500, 2500, 25000),
    }
    for spec in TEXT_TASKS.values():
        ix = paper_indices(spec)
        assert tuple(len(ix[k]) for k in ("train", "val", "test")) == sizes[spec.split_name]
        assert not np.intersect1d(ix["train"], ix["val"]).size
    ix = paper_indices(get_text_task("ag_tiny12"))
    assert len(ix["risk"]) == 7590 and np.isin(ix["risk"], ix["test"]).all()
    assert not np.intersect1d(ix["public"], np.r_[ix["train"], ix["val"]]).size
    assert not np.intersect1d(ix["paired"], ix["unpaired"]).size
    for key in ("paired", "unpaired"):
        assert len(ix[key]) == 4096 and np.isin(ix[key], ix["train"]).all()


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

    for task_name in ("ag_cnn12", "ag_dan", "ag_tiny12", "imdb_mini24", "imdb_cnn24"):
        spec = get_text_task(task_name)
        backend = build_text_backend(spec, pretrained=False)
        out = backend(torch.randn(4, spec.input_dim))
        assert out.shape == (4, spec.num_classes)


def test_language_loop_smoke_all_mechanisms(tmp_path):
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
    expected_eps_chi = 1000.0 / (2.0 * math.sqrt(spec.input_dim))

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
    assert math.isclose(res_fixed["final_metrics"]["epsilon_chi"], expected_eps_chi, rel_tol=1e-12)
    assert res_fixed["final_metrics"]["release_epsilon_chi"] == 500.0

    for method in ("Add-Gauss", "Laplace", "DL-LDP"):
        res = run_language_experiment(
            {
                "task_name": "ag_dan",
                "method": method,
                "epsilon": 1000.0,
                "epochs": 2,
                "batch_size": 16,
                "device": "cpu",
                "out_dir": str(tmp_path),
            },
            splits=splits,
            pretrained_backend=False,
        )
        assert res["final_metrics"]["cached_releases"] is False
        assert math.isclose(res["final_metrics"]["epsilon_chi"], expected_eps_chi, rel_tol=1e-12)
        cfg = res["config"]
        assert cfg["radius_s"] == math.sqrt(spec.input_dim) and cfg["release_radius_s"] == 1
        assert cfg["delta"] == res["final_metrics"]["delta"]
        if method == "DL-LDP":
            assert cfg["noise_stream_seeds"]["train"] == 4528328733498117273
            assert cfg["coordinate_epsilon"] > 0 and cfg["delta"] == 1e-5
        if method == "Laplace":
            assert cfg["delta"] == 0 and cfg["l2_sensitivity"] is None
            assert math.isclose(cfg["laplace_scale"], 2 * math.sqrt(spec.input_dim) / 1000)
