"""Integrated Gradients, Random baseline, explainer factory, and heatmap visualization."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
from captum.attr import IntegratedGradients

from src.explainers.gradcam import GradCAMExplainer, normalize_saliency_map
from src.explainers.shap_explainer import SHAPExplainer


class IntegratedGradientsExplainer:
    """Captum Integrated Gradients attribution wrapper."""

    def __init__(self, model: nn.Module, n_steps: int = 24) -> None:
        self.model = model
        self.model.eval()
        self.n_steps = int(n_steps)
        self.ig = IntegratedGradients(self.model)

    def explain(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> np.ndarray:
        """Compute normalized ``(H, W)`` Integrated Gradients saliency map."""
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)
        device = next(self.model.parameters()).device
        x = input_tensor.to(device).detach().requires_grad_(True)

        with torch.no_grad():
            logits = self.model(x)
            cls_idx = (
                int(torch.argmax(logits, dim=1).item())
                if target_class is None
                else int(target_class)
            )

        baseline = torch.zeros_like(x)
        attributions = self.ig.attribute(
            x,
            baselines=baseline,
            target=cls_idx,
            n_steps=self.n_steps,
            internal_batch_size=min(self.n_steps, 8),
        )
        attr_np = np.abs(attributions[0].detach().cpu().numpy()).sum(axis=0)
        return normalize_saliency_map(attr_np)


class RandomBaselineExplainer:
    """Deterministic random saliency baseline sanity check."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = int(seed)
        self._call_idx = 0

    def explain(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> np.ndarray:
        """Return a deterministic uniform ``[0, 1]`` random map matching input spatial size."""
        _ = target_class
        if input_tensor.ndim == 3:
            h, w = input_tensor.shape[1], input_tensor.shape[2]
        else:
            h, w = input_tensor.shape[2], input_tensor.shape[3]
        rng = np.random.default_rng(self.seed + self._call_idx)
        self._call_idx += 1
        return rng.random((h, w), dtype=np.float32)


def create_explainer(
    name: str,
    model: nn.Module,
    model_cfg: dict[str, Any],
    background_data: torch.Tensor | None = None,
    robust_cfg: dict[str, Any] | None = None,
    fast: bool = False,
    target_layer: str | None = None,
    seed: int = 42,
) -> Any:
    """Instantiate an explainer by name (``gradcam``, ``gradcam_pp``, ``shap``, ``integrated_gradients``, ``random``)."""
    key = name.lower()
    if key in {"gradcam", "gradcam_pp"}:
        return GradCAMExplainer(
            model=model,
            model_cfg=model_cfg,
            method=key,
            target_layer=target_layer,
        )
    if key == "shap":
        if background_data is None:
            background_data = torch.zeros(4, 3, 224, 224)
        shap_cfg = (robust_cfg or {}).get("shap", {})
        nsamples = int(shap_cfg.get("fast_nsamples", 8) if fast else shap_cfg.get("nsamples", 16))
        return SHAPExplainer(
            model=model, background_data=background_data, nsamples=nsamples, seed=seed
        )
    if key == "integrated_gradients":
        ig_cfg = (robust_cfg or {}).get("integrated_gradients", {})
        n_steps = int(ig_cfg.get("fast_n_steps", 8) if fast else ig_cfg.get("n_steps", 24))
        return IntegratedGradientsExplainer(model=model, n_steps=n_steps)
    if key == "random":
        return RandomBaselineExplainer(seed=seed)

    raise ValueError(
        f"Unknown explainer '{name}'. Expected one of: "
        "gradcam, gradcam_pp, shap, integrated_gradients, random."
    )


def render_heatmap_overlay(
    img_float01: np.ndarray,
    saliency_map: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a ``[0, 1]`` saliency map onto an ``HxWx3`` float image returning uint8 RGB."""
    base_u8 = np.clip(img_float01 * 255.0, 0, 255).astype(np.uint8)
    sal = normalize_saliency_map(saliency_map)
    if sal.shape != base_u8.shape[:2]:
        sal = cv2.resize(sal, (base_u8.shape[1], base_u8.shape[0]), interpolation=cv2.INTER_LINEAR)
    sal_u8 = np.clip(sal * 255.0, 0, 255).astype(np.uint8)
    heatmap_bgr = cv2.applyColorMap(sal_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * base_u8.astype(np.float32) + alpha * heatmap_rgb.astype(np.float32)
    return np.clip(blended, 0, 255).astype(np.uint8)
