from __future__ import annotations

import math

import pytest
import torch
from torch.utils.data import TensorDataset

from dpmult.vision.data import (
    compute_average_l2_norm,
    estimate_input_residual_covariance_diag,
)


def test_dataset_statistics_can_use_normalized_inputs():
    images = torch.tensor(
        [
            [[[[1.0, 3.0]]]],
            [[[[5.0, 7.0]]]],
        ]
    ).reshape(2, 1, 1, 2)
    labels = torch.tensor([0, 1])
    dataset = TensorDataset(images, labels)
    mean = torch.tensor([1.0])
    std = torch.tensor([2.0])

    avg_norm = compute_average_l2_norm(dataset, normalize_mean=mean, normalize_std=std)
    cov_diag = estimate_input_residual_covariance_diag(
        dataset,
        radius=1.0,
        project_input=False,
        normalize_mean=mean,
        normalize_std=std,
    )

    assert avg_norm == pytest.approx((1.0 + math.sqrt(13.0)) / 2.0)
    torch.testing.assert_close(cov_diag, torch.ones(2))
