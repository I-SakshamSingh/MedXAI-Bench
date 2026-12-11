"""Deterministic JPEG compression perturbation."""

from __future__ import annotations

import io
from typing import Any

import numpy as np
from PIL import Image

from src.perturbations.noise import _validate_image, validate_severity

DEFAULT_JPEG_QUALITIES = [85, 65, 45, 25, 12]


def apply_jpeg_compression(
    img: np.ndarray,
    severity: int = 1,
    seed: int = 42,
    cfg: dict[str, Any] | None = None,
) -> np.ndarray:
    """Re-encode image as JPEG at decreasing quality levels for severity 1..5."""
    _ = seed  # JPEG encoding is deterministic; signature kept uniform
    sev = validate_severity(severity)
    arr = _validate_image(img)
    qualities = (
        cfg.get("perturbations", {}).get("jpeg_compression", {}).get("qualities") if cfg else None
    ) or DEFAULT_JPEG_QUALITIES
    quality = int(qualities[sev - 1])

    u8 = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    pil_in = Image.fromarray(u8, mode="RGB")
    buf = io.BytesIO()
    pil_in.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    with Image.open(buf) as pil_out:
        decoded = np.asarray(pil_out.convert("RGB"), dtype=np.float32) / 255.0
    return np.clip(decoded, 0.0, 1.0).astype(np.float32)
