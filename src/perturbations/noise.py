"""Deterministic additive, multiplicative, and shot noise perturbations."""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_GAUSSIAN_SIGMAS = [0.02, 0.05, 0.10, 0.18, 0.28]
DEFAULT_SPECKLE_SIGMAS = [0.04, 0.10, 0.18, 0.28, 0.40]
DEFAULT_POISSON_PEAKS = [120.0, 60.0, 30.0, 15.0, 7.0]


def validate_severity(severity: int) -> int:
    """Validate perturbation severity level is an integer in 1..5."""
    sev = int(severity)
    if sev < 1 or sev > 5:
        raise ValueError(f"Severity must be between 1 and 5, got {severity}.")
    return sev


def _validate_image(img: np.ndarray) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB float image, got shape {arr.shape}.")
    return np.clip(arr, 0.0, 1.0)


def add_gaussian_noise(
    img: np.ndarray,
    severity: int = 1,
    seed: int = 42,
    cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    """Apply zero-mean additive Gaussian noise at severity 1..5."""
    sev = validate_severity(severity)
    arr = _validate_image(img)
    sigmas = (
        cfg.get("perturbations", {}).get("gaussian_noise", {}).get("sigmas") if cfg else None
    ) or DEFAULT_GAUSSIAN_SIGMAS
    sigma = float(sigmas[sev - 1])
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    return np.clip(arr + noise, 0.0, 1.0).astype(np.float32)


def add_speckle_noise(
    img: np.ndarray,
    severity: int = 1,
    seed: int = 42,
    cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    """Apply multiplicative speckle noise ``x + x * N(0, sigma)`` at severity 1..5."""
    sev = validate_severity(severity)
    arr = _validate_image(img)
    sigmas = (
        cfg.get("perturbations", {}).get("speckle_noise", {}).get("sigmas") if cfg else None
    ) or DEFAULT_SPECKLE_SIGMAS
    sigma = float(sigmas[sev - 1])
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=arr.shape).astype(np.float32)
    return np.clip(arr + arr * noise, 0.0, 1.0).astype(np.float32)


def add_poisson_noise(
    img: np.ndarray,
    severity: int = 1,
    seed: int = 42,
    cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    """Apply Poisson shot noise scaled by photon count peak at severity 1..5."""
    sev = validate_severity(severity)
    arr = _validate_image(img)
    peaks = (
        cfg.get("perturbations", {}).get("poisson_noise", {}).get("peaks") if cfg else None
    ) or DEFAULT_POISSON_PEAKS
    peak = float(peaks[sev - 1])
    rng = np.random.default_rng(seed)
    noisy = rng.poisson(np.clip(arr, 0.0, 1.0) * peak).astype(np.float32) / peak
    return np.clip(noisy, 0.0, 1.0).astype(np.float32)
