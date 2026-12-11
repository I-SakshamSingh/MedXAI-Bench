"""Deterministic Gaussian blur and contrast/brightness perturbations."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.perturbations.noise import _validate_image, validate_severity

DEFAULT_BLUR_SIGMAS = [0.6, 1.2, 2.0, 3.0, 4.5]
DEFAULT_CONTRAST_FACTORS = [0.85, 0.70, 0.55, 0.40, 0.28]
DEFAULT_BRIGHTNESS_DELTAS = [0.04, 0.08, 0.14, 0.20, 0.28]


def apply_gaussian_blur(
    img: np.ndarray,
    severity: int = 1,
    seed: int = 42,
    cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    """Apply isotropic Gaussian blur at severity 1..5."""
    _ = seed
    sev = validate_severity(severity)
    arr = _validate_image(img)
    sigmas = (
        cfg.get("perturbations", {}).get("gaussian_blur", {}).get("sigmas") if cfg else None
    ) or DEFAULT_BLUR_SIGMAS
    sigma = float(sigmas[sev - 1])
    blurred = cv2.GaussianBlur(arr, ksize=(0, 0), sigmaX=sigma, sigmaY=sigma)
    return np.clip(blurred, 0.0, 1.0).astype(np.float32)


def apply_contrast_brightness(
    img: np.ndarray,
    severity: int = 1,
    seed: int = 42,
    cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    """Apply contrast compression and brightness shift at severity 1..5."""
    _ = seed
    sev = validate_severity(severity)
    arr = _validate_image(img)
    cb_cfg = cfg.get("perturbations", {}).get("contrast_brightness", {}) if cfg else {}
    factors = cb_cfg.get("contrast_factors") or DEFAULT_CONTRAST_FACTORS
    deltas = cb_cfg.get("brightness_deltas") or DEFAULT_BRIGHTNESS_DELTAS

    factor = float(factors[sev - 1])
    delta = float(deltas[sev - 1])
    mean_val = float(np.mean(arr))
    shifted = (arr - mean_val) * factor + mean_val + delta
    return np.clip(shifted, 0.0, 1.0).astype(np.float32)
