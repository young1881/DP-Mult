"""DP-Mult: Differentially private outsourced training via multiplicative perturbation.

Package layout:

    privacy.py      Analytic Gaussian calibration and metric-style eps_chi conversion
    obfuscators.py  Clean, Add-Gauss, and fixed dense DP-Mult mechanisms
    utils.py        Seeding, JSON I/O, L2 sphere projection, run naming
    metrics.py      Accuracy, relative distortion, and matrix diagnostics
    cache.py        Small JSON disk cache for dataset radius memoization
    vision/         CIFAR-10/100 & EuroSAT data, ResNet-18 & ViT-B/16, training loop
    language/       No-padding AG News & IMDb front ends, BERT/TextCNN/DAN, training loop
    attacks/        Offline image and text reconstruction estimators and metrics

Task subpackages are imported lazily so importing ``dpmult`` stays lightweight.
"""

from __future__ import annotations

from . import privacy
from .cache import DiskCache, stable_hash
from .metrics import AverageMeter, accuracy, matrix_metrics, relative_distortion
from .obfuscators import (
    PAPER_METHODS,
    AddGaussObfuscator,
    CleanObfuscator,
    DLLDPObfuscator,
    DPMultObfuscator,
    LaplaceObfuscator,
    build_obfuscator,
    canonicalize_method_name,
)
from .utils import (
    ensure_dir,
    format_float_token,
    make_run_name,
    project_rows_l2,
    save_json,
    set_seed,
)

__all__ = [
    "AddGaussObfuscator",
    "AverageMeter",
    "CleanObfuscator",
    "DLLDPObfuscator",
    "DPMultObfuscator",
    "DiskCache",
    "LaplaceObfuscator",
    "PAPER_METHODS",
    "accuracy",
    "build_obfuscator",
    "canonicalize_method_name",
    "ensure_dir",
    "format_float_token",
    "make_run_name",
    "matrix_metrics",
    "privacy",
    "project_rows_l2",
    "relative_distortion",
    "save_json",
    "set_seed",
    "stable_hash",
]
