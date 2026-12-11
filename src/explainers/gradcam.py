"""Grad-CAM and Grad-CAM++ explainers for CNNs and Vision Transformers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.factory import resolve_module_by_path


def normalize_saliency_map(saliency: np.ndarray) -> np.ndarray:
    """Normalize a 2D saliency map into ``[0.0, 1.0]`` float32."""
    arr = np.asarray(saliency, dtype=np.float32)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    min_val = float(arr.min())
    max_val = float(arr.max())
    if max_val - min_val < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - min_val) / (max_val - min_val)).astype(np.float32)


def vit_reshape_transform(
    tensor: torch.Tensor,
    grid_size: int | None = None,
    drop_cls_token: bool = True,
) -> torch.Tensor:
    """Reshape ViT token activations ``(B, N, C)`` into spatial ``(B, C, H, W)``."""
    if tensor.ndim == 4:
        return tensor
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D ViT token tensor or 4D feature map, got {tensor.shape}.")

    tokens = tensor[:, 1:, :] if drop_cls_token else tensor
    n_tokens = tokens.shape[1]
    side = (
        grid_size
        if grid_size is not None and grid_size * grid_size == n_tokens
        else int(round(math.sqrt(n_tokens)))
    )
    if side * side != n_tokens:
        raise ValueError(f"Cannot reshape {n_tokens} tokens into a square grid.")
    spatial = tokens.reshape(tokens.shape[0], side, side, tokens.shape[2])
    return spatial.permute(0, 3, 1, 2).contiguous()


class GradCAMExplainer:
    """Grad-CAM and Grad-CAM++ supporting ResNet, DenseNet, and ViT architectures."""

    def __init__(
        self,
        model: nn.Module,
        model_cfg: dict[str, Any],
        method: str = "gradcam",
        target_layer: str | None = None,
    ) -> None:
        if method not in {"gradcam", "gradcam_pp"}:
            raise ValueError(f"Unsupported CAM method '{method}'. Use 'gradcam' or 'gradcam_pp'.")
        self.model = model
        self.model.eval()
        self.model_cfg = model_cfg
        self.method = method
        self.layer_path = target_layer or model_cfg["target_layer"]
        self.target_module = resolve_module_by_path(self.model, self.layer_path)
        self.vit_cfg = model_cfg.get("vit_reshape")

    def _maybe_reshape(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim == 4:
            return tensor
        if self.vit_cfg:
            return vit_reshape_transform(
                tensor,
                grid_size=self.vit_cfg.get("grid_size"),
                drop_cls_token=bool(self.vit_cfg.get("drop_cls_token", True)),
            )
        return vit_reshape_transform(tensor)

    def explain(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> np.ndarray:
        """Compute normalized ``(H, W)`` saliency map for a single ``(1, C, H, W)`` tensor."""
        if input_tensor.ndim == 3:
            input_tensor = input_tensor.unsqueeze(0)

        device = next(self.model.parameters()).device
        x = input_tensor.to(device).detach().requires_grad_(True)

        activations: list[torch.Tensor] = []
        gradients: list[torch.Tensor] = []

        def fwd_hook(_module: nn.Module, _inp: Any, output: torch.Tensor) -> None:
            act = output[0] if isinstance(output, tuple) else output
            activations.append(act)

            def _grad_hook(grad: torch.Tensor) -> None:
                gradients.append(grad)

            if act.requires_grad:
                act.register_hook(_grad_hook)

        handle = self.target_module.register_forward_hook(fwd_hook)
        try:
            self.model.zero_grad(set_to_none=True)
            logits = self.model(x)
            cls_idx = (
                int(torch.argmax(logits, dim=1).item())
                if target_class is None
                else int(target_class)
            )
            score = logits[0, cls_idx]
            score.backward()
        finally:
            handle.remove()

        if not activations or not gradients:
            raise RuntimeError(
                f"Failed to capture activations/gradients for layer '{self.layer_path}'."
            )

        act = self._maybe_reshape(activations[0].detach())
        grad = self._maybe_reshape(gradients[0].detach())

        if self.method == "gradcam":
            weights = grad.mean(dim=(2, 3), keepdim=True)
        else:
            # Grad-CAM++ weighting (Chattopadhay et al., WACV 2018)
            grad_2 = grad.pow(2)
            grad_3 = grad.pow(3)
            sum_act_grad3 = (act * grad_3).sum(dim=(2, 3), keepdim=True)
            denom = 2.0 * grad_2 + sum_act_grad3 + 1e-8
            alpha = grad_2 / denom
            alpha = torch.where(grad != 0, alpha, torch.zeros_like(alpha))
            weights = (alpha * F.relu(grad)).sum(dim=(2, 3), keepdim=True)

        cam = (weights * act).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam_up = F.interpolate(
            cam,
            size=(x.shape[2], x.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam_up[0, 0].detach().cpu().numpy()
        return normalize_saliency_map(cam_np)
