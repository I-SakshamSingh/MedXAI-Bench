"""Unit tests for Grad-CAM, Grad-CAM++, SHAP, Integrated Gradients, and Random explainers."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.explainers.baselines import create_explainer, render_heatmap_overlay
from src.models.factory import create_model


@pytest.mark.parametrize("model_name", ["resnet50", "densenet121", "vit_small"])
@pytest.mark.parametrize(
    "explainer_name", ["gradcam", "gradcam_pp", "integrated_gradients", "random"]
)
def test_explainers_output_shape_and_range_across_models(
    model_name: str,
    explainer_name: str,
) -> None:
    torch.manual_seed(42)
    model, cfg = create_model(model_name, num_classes=2, pretrained=False)
    model.eval()
    x = torch.randn(1, 3, 224, 224)

    explainer = create_explainer(
        name=explainer_name,
        model=model,
        model_cfg=cfg,
        fast=True,
        seed=42,
    )
    saliency = explainer.explain(x, target_class=None)

    assert saliency.shape == (224, 224)
    assert saliency.dtype == np.float32
    assert np.all(np.isfinite(saliency))
    assert 0.0 <= float(saliency.min()) <= float(saliency.max()) <= 1.0
    assert float(saliency.std()) > 0.0


def test_shap_explainer_output_shape_and_range() -> None:
    model, cfg = create_model("resnet50", num_classes=2, pretrained=False)
    model.eval()
    bg = torch.randn(3, 3, 224, 224)
    x = torch.randn(1, 3, 224, 224)

    explainer = create_explainer(
        name="shap",
        model=model,
        model_cfg=cfg,
        background_data=bg,
        fast=True,
        seed=42,
    )
    saliency = explainer.explain(x, target_class=0)
    assert saliency.shape == (224, 224)
    assert np.all(np.isfinite(saliency))
    assert 0.0 <= float(saliency.min()) <= float(saliency.max()) <= 1.0


def test_render_heatmap_overlay() -> None:
    img = np.full((64, 64, 3), 0.5, dtype=np.float32)
    sal = np.linspace(0.0, 1.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    overlay = render_heatmap_overlay(img, sal)
    assert overlay.shape == (64, 64, 3)
    assert overlay.dtype == np.uint8
