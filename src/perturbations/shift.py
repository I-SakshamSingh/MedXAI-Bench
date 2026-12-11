"""Distribution-shift color/stain perturbation and unified perturbation dispatcher."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import cv2
import numpy as np
import torch

from src.data.transforms import denormalize_to_numpy, normalize_numpy_to_tensor
from src.perturbations.blur_contrast import apply_contrast_brightness, apply_gaussian_blur
from src.perturbations.compression import apply_jpeg_compression
from src.perturbations.noise import (
    _validate_image,
    add_gaussian_noise,
    add_poisson_noise,
    add_speckle_noise,
    validate_severity,
)

DEFAULT_HUE_SHIFTS = [0.03, 0.06, 0.10, 0.15, 0.22]
DEFAULT_SATURATION_SCALES = [1.15, 1.30, 1.50, 1.75, 2.05]
DEFAULT_CHANNEL_GAIN_STD = [0.05, 0.10, 0.16, 0.22, 0.30]


def apply_color_stain_shift(
    img: np.ndarray,
    severity: int = 1,
    seed: int = 42,
    cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    """Simulate scanner/lighting/stain domain shift via deterministic HSV + channel gain jitter."""
    sev = validate_severity(severity)
    arr = _validate_image(img)
    cs_cfg = cfg.get("perturbations", {}).get("color_stain_shift", {}) if cfg else {}

    hue_shifts = cs_cfg.get("hue_shifts") or DEFAULT_HUE_SHIFTS
    sat_scales = cs_cfg.get("saturation_scales") or DEFAULT_SATURATION_SCALES
    gain_stds = cs_cfg.get("channel_gain_std") or DEFAULT_CHANNEL_GAIN_STD

    rng = np.random.default_rng(seed)
    hue_delta = float(hue_shifts[sev - 1]) * 180.0 * rng.choice([-1.0, 1.0])
    sat_scale = float(sat_scales[sev - 1])

    u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 0] = (hsv[:, :, 0] + hue_delta) % 180.0
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0.0, 255.0)
    rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255.0

    gains = 1.0 + rng.normal(0.0, float(gain_stds[sev - 1]), size=(1, 1, 3)).astype(np.float32)
    gains = np.clip(gains, 0.5, 1.6)
    return np.clip(rgb * gains, 0.0, 1.0).astype(np.float32)


PerturbationFn = Callable[[np.ndarray, int, int, dict[str, Any] | None], np.ndarray]

PERTURBATION_REGISTRY: dict[str, PerturbationFn] = {
    "gaussian_noise": add_gaussian_noise,
    "speckle_noise": add_speckle_noise,
    "poisson_noise": add_poisson_noise,
    "jpeg_compression": apply_jpeg_compression,
    "gaussian_blur": apply_gaussian_blur,
    "contrast_brightness": apply_contrast_brightness,
    "color_stain_shift": apply_color_stain_shift,
}


def list_perturbations() -> list[str]:
    """Return all registered synthetic perturbation names."""
    return list(PERTURBATION_REGISTRY.keys())


def apply_perturbation(
    img: np.ndarray,
    perturbation: str,
    severity: int = 1,
    seed: int = 42,
    cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    """Apply a named perturbation to an HxWx3 float32 image in [0, 1]."""
    key = perturbation.lower()
    if key not in PERTURBATION_REGISTRY:
        raise ValueError(
            f"Unknown perturbation '{perturbation}'. Available: {list_perturbations()}"
        )
    return PERTURBATION_REGISTRY[key](img, severity, seed, cfg)


def apply_perturbation_to_tensor(
    tensor: torch.Tensor,
    perturbation: str,
    severity: int = 1,
    seed: int = 42,
    cfg: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Perturb an ImageNet-normalized (3, H, W) tensor deterministically."""
    img_np = denormalize_to_numpy(tensor)
    pert_np = apply_perturbation(
        img_np, perturbation=perturbation, severity=severity, seed=seed, cfg=cfg
    )
    return normalize_numpy_to_tensor(pert_np)
