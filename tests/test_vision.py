"""CPU unit tests for vision models, preprocessing, baselines, and fixed-view caching."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

from dpmult.obfuscators import build_obfuscator
from dpmult.vision.data import compute_average_l2_norm, get_dataset_spec
from dpmult.vision.loop import (
    ObfuscatedClassifier,
    build_cached_release_loader,
    calibrate_sigma,
    resolve_augment_mode,
    resolve_normalize_mode,
)
from dpmult.vision.models import build_model


def test_vision_specs_and_defaults():
    for name, nc in [("cifar10", 10), ("cifar100", 100), ("eurosat", 10)]:
        spec = get_dataset_spec(name)
        assert spec.input_dim == 3072
        assert spec.num_classes == nc

    assert resolve_normalize_mode("auto", "cifar10", "resnet18") == "cifar"
    assert resolve_normalize_mode("auto", "cifar10", "vit_b16") == "imagenet"
    assert resolve_normalize_mode("auto", "eurosat", "resnet18") == "imagenet"
    assert resolve_augment_mode("auto", "cifar10") == "basic"
    assert resolve_augment_mode("auto", "eurosat") == "none"


def test_vision_calibration_all_methods():
    radius = 63.077084375
    for method in ("Add-Gauss", "Laplace", "DL-LDP", "DP-Mult"):
        param, sens, eps_chi = calibrate_sigma(
            method, epsilon=1000.0, delta=1e-5, radius_s=radius, input_dim=3072
        )
        assert param > 0.0
        assert sens == (2.0 * radius if method in ("Add-Gauss", "DP-Mult") else None)
        assert eps_chi == 1000.0 / (2.0 * radius)


def test_obfuscated_resnet18_forward_and_cached_releases():
    torch.manual_seed(0)
    images = torch.rand(12, 3, 32, 32)
    labels = torch.randint(0, 10, (12,))
    ds = TensorDataset(images, labels)

    mean = torch.tensor([0.5, 0.5, 0.5])
    std = torch.tensor([0.25, 0.25, 0.25])
    radius = compute_average_l2_norm(ds, normalize_mean=mean, normalize_std=std)
    assert radius > 0

    sigma, sens, eps_chi = calibrate_sigma("DP-Mult", epsilon=1000.0, delta=1e-5, radius_s=radius)
    assert sens == 2.0 * radius
    assert eps_chi == 1000.0 / (2.0 * radius)

    clf = build_model("resnet18", in_channels=3, num_classes=10)
    obf = build_obfuscator("DP-Mult", input_dim=3072, sigma=sigma)
    model = ObfuscatedClassifier(
        classifier=clf,
        obfuscator=obf,
        radius=radius,
        image_shape=(3, 32, 32),
        normalize_mode="cifar",
        resize_after_obf=None,
    )

    logits, aux = model(images[:4], return_aux=True)
    assert logits.shape == (4, 10)
    assert torch.allclose(aux["x_tilde"].norm(dim=1), torch.full((4,), radius), atol=1e-4)

    loader = DataLoader(ds, batch_size=6, shuffle=False)
    cached_loader = build_cached_release_loader(
        model, loader, torch.device("cpu"), batch_size=6, shuffle=False
    )
    batch_y, batch_t = next(iter(cached_loader))
    assert batch_y.shape == (6, 3072)
    assert torch.equal(batch_t, labels[:6])
    assert model.classify_release(batch_y).shape == (6, 10)

    # Resampled baselines execute cleanly through ObfuscatedClassifier.
    for method in ("Laplace", "DL-LDP"):
        param, _, _ = calibrate_sigma(
            method, epsilon=1000.0, delta=1e-5, radius_s=radius, input_dim=3072
        )
        m = ObfuscatedClassifier(
            classifier=build_model("resnet18", in_channels=3, num_classes=10),
            obfuscator=build_obfuscator(method, input_dim=3072, sigma=param, clip_norm_c=radius),
            radius=radius,
            image_shape=(3, 32, 32),
            normalize_mode="cifar",
            resize_after_obf=None,
        )
        m.train()
        assert m(images[:4]).shape == (4, 10)
        m.eval()
        assert m(images[:4]).shape == (4, 10)


def test_archived_vision_streams():
    from argparse import Namespace
    from dpmult.vision.loop import baseline_seeds

    args = Namespace(dataset="cifar10", model="resnet18", method="DL-LDP", epsilon=100.0, seed=0)
    assert baseline_seeds(args, 1, "train") == {
        "noise": 1499431395102223200,
        "input_dropout": 1769485355388551184,
        "model_dropout": 8975831486569397470,
        "order": 7720986169204570228,
        "augment": 8491511778205476936,
    }
    assert baseline_seeds(args, 1, "test")["noise"] == 8871860704439437192


def test_baseline_training_and_resume(tmp_path, monkeypatch):
    from dpmult.vision import loop
    from dpmult.utils import is_complete

    ds = TensorDataset(torch.rand(8, 3, 32, 32), torch.arange(8))
    loader = DataLoader(ds, batch_size=4)
    monkeypatch.setattr(
        loop, "create_dataloaders", lambda **kwargs: (loader, loader, get_dataset_spec("cifar10"))
    )
    monkeypatch.setattr(
        loop,
        "build_model",
        lambda **kwargs: torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3072, 10)),
    )
    for method in ("Laplace", "DL-LDP"):
        job = dict(
            method=method,
            epsilon=100,
            seed=0,
            dataset="cifar10",
            model="resnet18",
            epochs=1,
            save_checkpoint=False,
        )
        result = loop.run_experiment(
            dict(
                job,
                device="cpu",
                out_dir=str(tmp_path),
                run_name=method,
                progress=False,
                num_workers=0,
                warmup_epochs=0,
            )
        )
        metrics = result["final_metrics"]
        assert metrics["delta"] == (0 if method == "Laplace" else 1e-5)
        assert metrics["effective_sigma"] is None
        assert not metrics["cached_releases"]
        assert is_complete(tmp_path / method, job)
