"""DP-Mult: input-level differentially private perturbation for outsourced training.

The package is organised as

    privacy.py      noise calibration (analytic Gaussian, isotropic sigma_C)
    obfuscators.py  the four input perturbation mechanisms compared in the paper
    utils.py        seeding, JSON I/O, row projection, run naming
    metrics.py      accuracy, relative distortion, matrix diagnostics
    cache.py        disk cache for dataset statistics and f(W) curves
    vision/         CIFAR-10/100 + EuroSAT data, models, training loop
    language/       SST-2 data, BERT split model, training loop

The task subpackages are not imported here: they pull in torchvision and
transformers respectively, so importing `dpmult` stays cheap.
"""

from __future__ import annotations

from . import privacy
from .cache import DiskCache, stable_hash
from .metrics import AverageMeter, accuracy, matrix_metrics, relative_distortion
from .obfuscators import (
    MULTIPLICATIVE_METHODS,
    PAPER_METHODS,
    AddGaussObfuscator,
    DPMultAdaptObfuscator,
    DPMultObfuscator,
    FlatDPMultAdaptObfuscator,
    FlatDPMultObfuscator,
    NoNoiseObfuscator,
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
    "DPMultAdaptObfuscator",
    "DiskCache",
    "FlatDPMultAdaptObfuscator",
    "FlatDPMultObfuscator",
    "MULTIPLICATIVE_METHODS",
    "NoNoiseObfuscator",
    "PAPER_METHODS",
    "DPMultObfuscator",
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
