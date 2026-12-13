"""Unit tests for consistency, performance/calibration, and faithfulness metrics."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.metrics.consistency import (
    bootstrap_ci,
    compute_consistency_metrics,
    compute_cosine_similarity,
    compute_degradation_onset,
    compute_spearman,
    compute_ssim,
    compute_topk_iou,
    evaluate_explanation_vs_prediction_degradation,
)
from src.metrics.faithfulness import (
    compute_deletion_insertion_auc,
    compute_explanation_infidelity,
    compute_localization_correctness,
    is_randomization_flagged,
    model_randomization_sanity_check,
)
from src.metrics.performance import (
    compute_classification_metrics,
    compute_ece,
    compute_prediction_stability,
)


def test_consistency_metrics_identical_maps_equal_one() -> None:
    rng = np.random.default_rng(0)
    sal = rng.random((32, 32), dtype=np.float32)

    assert compute_ssim(sal, sal) == pytest.approx(1.0, abs=1e-5)
    assert compute_spearman(sal, sal) == pytest.approx(1.0, abs=1e-5)
    assert compute_topk_iou(sal, sal, k=0.10) == pytest.approx(1.0, abs=1e-5)
    assert compute_cosine_similarity(sal, sal) == pytest.approx(1.0, abs=1e-5)

    summary = compute_consistency_metrics(sal, sal, top_k=0.10)
    assert all(summary[k] == pytest.approx(1.0, abs=1e-5) for k in summary)


def test_consistency_metrics_inverted_and_disjoint_maps() -> None:
    # Monotonically increasing vs decreasing map
    a = np.linspace(0.0, 1.0, 100, dtype=np.float32).reshape(10, 10)
    b = 1.0 - a
    assert compute_spearman(a, b) == pytest.approx(-1.0, abs=1e-5)
    assert compute_topk_iou(a, b, k=0.10) == pytest.approx(0.0, abs=1e-5)

    # Disjoint positive corners -> cosine = 0
    c = np.zeros((10, 10), dtype=np.float32)
    d = np.zeros((10, 10), dtype=np.float32)
    c[:2, :2] = 1.0
    d[-2:, -2:] = 1.0
    assert compute_cosine_similarity(c, d) == pytest.approx(0.0, abs=1e-5)
    assert compute_topk_iou(c, d, k=0.04) == pytest.approx(0.0, abs=1e-5)


def test_bootstrap_ci_bounds() -> None:
    vals = [0.6, 0.7, 0.8, 0.9, 0.75]
    stats = bootstrap_ci(vals, n_resamples=200, ci=0.95, seed=42)
    assert stats["ci_low"] <= stats["mean"] <= stats["ci_high"]
    assert stats["std"] > 0.0


def test_performance_and_stability_metrics() -> None:
    probs = np.array([[0.99, 0.01], [0.95, 0.05], [0.05, 0.95], [0.01, 0.99]])
    labels = np.array([0, 0, 1, 1])
    metrics = compute_classification_metrics(probs, labels, is_logits=False)
    assert metrics["auroc"] == pytest.approx(1.0)
    assert metrics["balanced_accuracy"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)
    assert compute_ece(probs, labels) < 0.05

    pert_probs = np.array([[0.40, 0.60], [0.90, 0.10], [0.10, 0.90], [0.20, 0.80]])
    stab = compute_prediction_stability(probs, pert_probs)
    assert stab["flip_rate"] == pytest.approx(0.25)
    assert stab["mean_conf_change"] < 0.0


class _ToyCornerClassifier(nn.Module):
    """Linear toy model focusing strictly on the top-left 4x4 patch for class 1."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.fc = nn.Linear(3 * 16 * 16, 2)
        with torch.no_grad():
            self.fc.weight.zero_()
            self.fc.bias.zero_()
            # Class 1 rewards high values in top-left 4x4 patch
            mask = torch.zeros(3, 16, 16)
            mask[:, :4, :4] = 2.0
            self.fc.weight[1] = mask.view(-1)
            self.fc.weight[0] = -mask.view(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _ = self.conv(x)
        return self.fc(x.view(x.shape[0], -1))


def test_faithfulness_deletion_insertion_and_randomization() -> None:
    model = _ToyCornerClassifier()
    x = torch.ones(1, 3, 16, 16)
    sal = np.zeros((16, 16), dtype=np.float32)
    sal[:4, :4] = 1.0  # Faithful saliency matches active region

    res = compute_deletion_insertion_auc(model, x, sal, target_class=1, steps=8)
    assert res["insertion_auc"] > res["deletion_auc"]
    assert res["insertion_minus_deletion"] > 0.0

    # Also test model randomization sanity check on a real tiny ResNet via GradCAM
    from src.models.factory import create_model

    res_model, res_cfg = create_model("resnet50", num_classes=2, pretrained=False)
    x_img = torch.randn(1, 3, 224, 224)
    rand_scores = model_randomization_sanity_check(
        res_model, res_cfg, "gradcam", x_img, fast=True, seed=42
    )
    assert set(rand_scores.keys()) == {"ssim", "spearman", "topk_iou", "cosine"}
    assert is_randomization_flagged({"ssim": 0.6, "spearman": 0.1}, ssim_threshold=0.25) is True
    assert is_randomization_flagged({"ssim": 0.05, "spearman": 0.02}, ssim_threshold=0.25) is False

    infid = compute_explanation_infidelity(
        model, x, sal, target_class=1, noise_std=0.05, n_samples=8, seed=42
    )
    assert np.isfinite(infid) and infid >= 0.0


def test_degradation_onset_and_localization_correctness() -> None:
    exp_ret = {1: 0.72, 2: 0.65, 3: 0.58, 4: 0.54, 5: 0.52}
    pred_ret = {1: 1.01, 2: 0.95, 3: 0.92, 4: 0.85, 5: 0.78}
    assert compute_degradation_onset(exp_ret, tolerance=0.9) == 1
    assert compute_degradation_onset(pred_ret, tolerance=0.9) == 4
    assert compute_degradation_onset(pred_ret, tolerance=0.7) is None

    summary = evaluate_explanation_vs_prediction_degradation(
        exp_ret, pred_ret, tolerances=(0.9, 0.8)
    )
    assert summary[0]["s_E"] == 1
    assert summary[0]["s_P"] == 4
    assert summary[0]["degrades_before_prediction"] is True
    assert summary[1]["s_E"] == 1
    assert summary[1]["s_P"] == 5
    assert summary[1]["degrades_before_prediction"] is True

    sal = np.zeros((10, 10), dtype=np.float32)
    sal[:2, :5] = 1.0  # 10 top pixels (top 10%)
    mask = np.zeros((10, 10), dtype=np.uint8)
    mask[:2, :5] = 1
    loc = compute_localization_correctness(sal, mask, top_k=0.10)
    assert loc["pointing_game_hit"] == pytest.approx(1.0)
    assert loc["mask_iou"] == pytest.approx(1.0)
    assert loc["mask_dice"] == pytest.approx(1.0)
