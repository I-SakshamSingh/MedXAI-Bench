"""SHAP GradientExplainer wrapper for PyTorch vision models."""

from __future__ import annotations

import numpy as np
import shap
import torch
import torch.nn as nn

from src.explainers.gradcam import normalize_saliency_map


class SHAPExplainer:
    """SHAP GradientExplainer with configurable background set and subsampling."""

    def __init__(
        self,
        model: nn.Module,
        background_data: torch.Tensor,
        nsamples: int = 16,
        seed: int = 42,
    ) -> None:
        self.model = model
        self.model.eval()
        self.device = next(self.model.parameters()).device
        self.background_data = background_data.to(self.device)
        self.nsamples = int(nsamples)
        self.seed = int(seed)
        self._explainer = shap.GradientExplainer(self.model, self.background_data)

    def explain(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> np.ndarray:
        """Compute normalized ``(H, W)`` SHAP attribution map for a single image."""
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)
        x = input_tensor.to(self.device)

        with torch.no_grad():
            logits = self.model(x)
            cls_idx = (
                int(torch.argmax(logits, dim=1).item())
                if target_class is None
                else int(target_class)
            )

        # Ensure model parameters do not accidentally skip gradients
        shap_values = self._explainer.shap_values(
            x,
            nsamples=self.nsamples,
            rseed=self.seed,
        )

        # Normalize SHAP output format across shap versions (list of arrays or ndarray)
        if isinstance(shap_values, list):
            arr = np.asarray(shap_values[cls_idx])
        else:
            arr = np.asarray(shap_values)
            if arr.ndim == 5:
                # (B, C, H, W, num_classes) in shap>=0.45
                arr = arr[..., cls_idx]

        # arr shape is (1, C, H, W)
        saliency_2d = np.abs(arr[0]).sum(axis=0)
        return normalize_saliency_map(saliency_2d)
