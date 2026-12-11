"""Unit tests for deterministic image perturbations across severities 1-5."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.perturbations.shift import (
    apply_perturbation,
    apply_perturbation_to_tensor,
    list_perturbations,
)
from src.utils.logging import load_yaml


def _make_sample_image() -> np.ndarray:
    x = np.linspace(0.1, 0.9, 64, dtype=np.float32)
    y = np.linspace(0.2, 0.8, 64, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    r = xx
    g = yy
    b = 0.5 * (xx + yy)
    return np.stack([r, g, b], axis=-1).astype(np.float32)


@pytest.mark.parametrize("perturbation", list_perturbations())
def test_perturbation_determinism_shape_and_range(perturbation: str) -> None:
    cfg = load_yaml("configs/robustness.yaml")
    img = _make_sample_image()

    out1 = apply_perturbation(img, perturbation, severity=3, seed=123, cfg=cfg)
    out2 = apply_perturbation(img, perturbation, severity=3, seed=123, cfg=cfg)

    assert out1.shape == img.shape
    assert out1.dtype == np.float32
    assert 0.0 <= float(out1.min()) <= float(out1.max()) <= 1.0
    np.testing.assert_array_equal(out1, out2)


@pytest.mark.parametrize(
    "perturbation",
    [
        "gaussian_noise",
        "speckle_noise",
        "poisson_noise",
        "jpeg_compression",
        "gaussian_blur",
        "contrast_brightness",
    ],
)
def test_perturbation_severity_increases_distortion(perturbation: str) -> None:
    cfg = load_yaml("configs/robustness.yaml")
    # High-frequency checkerboard pattern ensures blur & JPEG show strong monotonic L1 difference
    coords = np.indices((64, 64))
    checker = ((coords[0] // 2 + coords[1] // 2) % 2).astype(np.float32) * 0.7 + 0.15
    img = np.stack([checker, checker * 0.8, 1.0 - checker], axis=-1).astype(np.float32)

    l1_errors = []
    for sev in range(1, 6):
        out = apply_perturbation(img, perturbation, severity=sev, seed=42, cfg=cfg)
        l1_errors.append(float(np.mean(np.abs(out - img))))

    assert l1_errors[-1] > l1_errors[0]


def test_perturbation_invalid_inputs_and_tensor_wrapper() -> None:
    img = _make_sample_image()
    with pytest.raises(ValueError, match="Severity"):
        apply_perturbation(img, "gaussian_noise", severity=0)
    with pytest.raises(ValueError, match="Unknown perturbation"):
        apply_perturbation(img, "nonexistent", severity=1)

    t = torch.randn(3, 64, 64)
    t_out = apply_perturbation_to_tensor(t, "gaussian_blur", severity=2, seed=7)
    assert t_out.shape == t.shape
