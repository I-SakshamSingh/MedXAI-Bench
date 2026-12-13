"""Explanation consistency metrics (SSIM, Spearman, top-k IoU, Cosine) and bootstrap CIs."""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity


def _prep_map(saliency: np.ndarray) -> np.ndarray:
    arr = np.asarray(saliency, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D saliency map, got shape {arr.shape}.")
    return np.clip(arr, 0.0, 1.0)


def compute_ssim(map_a: np.ndarray, map_b: np.ndarray) -> float:
    """Compute Structural Similarity Index (SSIM) between two ``[0, 1]`` saliency maps."""
    a = _prep_map(map_a)
    b = _prep_map(map_b)
    if a.shape != b.shape:
        raise ValueError(f"Map shapes must match: {a.shape} vs {b.shape}.")
    if np.allclose(a, b):
        return 1.0
    win_size = min(7, a.shape[0], a.shape[1])
    if win_size % 2 == 0:
        win_size = max(3, win_size - 1)
    score = structural_similarity(a, b, data_range=1.0, win_size=win_size)
    return float(score)


def compute_spearman(map_a: np.ndarray, map_b: np.ndarray) -> float:
    """Compute Spearman rank correlation between flattened saliency maps."""
    a = _prep_map(map_a).ravel()
    b = _prep_map(map_b).ravel()
    if np.allclose(a, b):
        return 1.0
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    corr, _ = spearmanr(a, b)
    if np.isnan(corr):
        return 0.0
    return float(corr)


def compute_topk_iou(map_a: np.ndarray, map_b: np.ndarray, k: float = 0.10) -> float:
    """Compute Intersection-over-Union of the top-``k`` fraction of salient pixels."""
    if not (0.0 < k <= 1.0):
        raise ValueError(f"Top-k fraction must be in (0, 1], got {k}.")
    a = _prep_map(map_a).ravel()
    b = _prep_map(map_b).ravel()
    n_pixels = a.size
    count = max(1, int(round(k * n_pixels)))

    idx_a = np.argpartition(a, -count)[-count:]
    idx_b = np.argpartition(b, -count)[-count:]

    mask_a = np.zeros(n_pixels, dtype=bool)
    mask_b = np.zeros(n_pixels, dtype=bool)
    mask_a[idx_a] = True
    mask_b[idx_b] = True

    intersection = int(np.logical_and(mask_a, mask_b).sum())
    union = int(np.logical_or(mask_a, mask_b).sum())
    return float(intersection / union) if union > 0 else 0.0


def compute_cosine_similarity(map_a: np.ndarray, map_b: np.ndarray) -> float:
    """Compute cosine similarity between flattened saliency maps."""
    a = _prep_map(map_a).ravel().astype(np.float64)
    b = _prep_map(map_b).ravel().astype(np.float64)
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1e-12 and norm_b < 1e-12:
        return 1.0
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / (norm_a * norm_b), -1.0, 1.0))


def compute_consistency_metrics(
    clean_map: np.ndarray,
    perturbed_map: np.ndarray,
    top_k: float = 0.10,
) -> dict[str, float]:
    """Compute all consistency metrics comparing clean and perturbed saliency maps."""
    return {
        "ssim": compute_ssim(clean_map, perturbed_map),
        "spearman": compute_spearman(clean_map, perturbed_map),
        "topk_iou": compute_topk_iou(clean_map, perturbed_map, k=top_k),
        "cosine": compute_cosine_similarity(clean_map, perturbed_map),
    }


def bootstrap_ci(
    values: list[float] | np.ndarray,
    n_resamples: int = 500,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Compute sample mean, std, and percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
        }
    if arr.size == 1:
        val = float(arr[0])
        return {"mean": val, "std": 0.0, "ci_low": val, "ci_high": val}

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_resamples, dtype=np.float64)
    n = arr.size
    for i in range(n_resamples):
        sample = arr[rng.integers(0, n, size=n)]
        boot_means[i] = float(np.mean(sample))

    alpha = (1.0 - ci) / 2.0
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)),
        "ci_low": float(np.quantile(boot_means, alpha)),
        "ci_high": float(np.quantile(boot_means, 1.0 - alpha)),
    }


def compute_degradation_onset(
    retention_by_severity: dict[int, float],
    tolerance: float = 0.9,
) -> int | None:
    """Return earliest severity ``s >= 1`` where retention falls below ``tolerance``.

    Implements Section IV-E of the MedXAI-Bench protocol:
    ``s_onset = min{s : R(s) < tau}``, or ``None`` if retention stays >= ``tau``.
    """
    for sev in sorted(retention_by_severity):
        if int(sev) <= 0:
            continue
        val = float(retention_by_severity[sev])
        if np.isfinite(val) and val < tolerance:
            return int(sev)
    return None


def evaluate_explanation_vs_prediction_degradation(
    explanation_retention: dict[int, float],
    prediction_retention: dict[int, float],
    tolerances: tuple[float, ...] = (0.9, 0.8),
) -> list[dict[str, float | int | bool | None]]:
    """Compare explanation onset ``s_E`` against prediction onset ``s_P`` per tolerance.

    Explanation degrades before prediction when ``s_E`` is crossed and either
    ``s_P`` is not crossed by the highest severity or ``s_E < s_P``.
    """
    results: list[dict[str, float | int | bool | None]] = []
    for tau in tolerances:
        s_e = compute_degradation_onset(explanation_retention, tolerance=float(tau))
        s_p = compute_degradation_onset(prediction_retention, tolerance=float(tau))
        degrades_first = s_e is not None and (s_p is None or s_e < s_p)
        results.append(
            {
                "tolerance": float(tau),
                "s_E": s_e,
                "s_P": s_p,
                "degrades_before_prediction": degrades_first,
            }
        )
    return results
