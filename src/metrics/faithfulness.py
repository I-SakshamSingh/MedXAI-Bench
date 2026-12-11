"""Faithfulness metrics: deletion/insertion AUC curves and model-randomization sanity check."""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.explainers.baselines import create_explainer
from src.metrics.consistency import compute_consistency_metrics


@torch.no_grad()
def compute_deletion_insertion_auc(
    model: nn.Module,
    input_tensor: torch.Tensor,
    saliency_map: np.ndarray,
    target_class: int | None = None,
    steps: int = 10,
) -> dict[str, Any]:
    """Compute deletion and insertion faithfulness curves and their AUCs.

    Pixels are ordered from highest to lowest saliency.
    - Deletion removes the most salient pixels first (lower AUC = more faithful).
    - Insertion inserts the most salient pixels first onto a zero baseline (higher AUC = more faithful).
    """
    model.eval()
    device = next(model.parameters()).device
    x = input_tensor.unsqueeze(0) if input_tensor.ndim == 3 else input_tensor
    x = x.to(device)

    logits = model(x)
    probs = torch.softmax(logits, dim=1)
    cls_idx = int(torch.argmax(probs, dim=1).item()) if target_class is None else int(target_class)

    sal = np.asarray(saliency_map, dtype=np.float32)
    h, w = sal.shape
    order = np.argsort(-sal.ravel(), kind="stable")

    baseline = torch.zeros_like(x)
    fractions = np.linspace(0.0, 1.0, steps + 1)

    del_scores: list[float] = []
    ins_scores: list[float] = []

    flat_x = x.view(1, x.shape[1], -1)
    flat_base = baseline.view(1, x.shape[1], -1)
    total_pixels = h * w

    for frac in fractions:
        k = int(round(float(frac) * total_pixels))
        top_idx = torch.from_numpy(order[:k]).to(device=device, dtype=torch.long)

        # Deletion: start from x, replace top_idx with baseline
        del_flat = flat_x.clone()
        if k > 0:
            del_flat[:, :, top_idx] = flat_base[:, :, top_idx]
        del_img = del_flat.view_as(x)
        del_prob = float(torch.softmax(model(del_img), dim=1)[0, cls_idx].item())
        del_scores.append(del_prob)

        # Insertion: start from baseline, insert top_idx from x
        ins_flat = flat_base.clone()
        if k > 0:
            ins_flat[:, :, top_idx] = flat_x[:, :, top_idx]
        ins_img = ins_flat.view_as(x)
        ins_prob = float(torch.softmax(model(ins_img), dim=1)[0, cls_idx].item())
        ins_scores.append(ins_prob)

    trapz_fn = getattr(np, "trapezoid", None) or np.trapz  # NumPy 2.0 compatibility
    deletion_auc = float(trapz_fn(del_scores, fractions))
    insertion_auc = float(trapz_fn(ins_scores, fractions))

    return {
        "deletion_auc": deletion_auc,
        "insertion_auc": insertion_auc,
        "insertion_minus_deletion": insertion_auc - deletion_auc,
        "fractions": fractions.tolist(),
        "deletion_curve": del_scores,
        "insertion_curve": ins_scores,
    }


def _randomize_model_weights(model: nn.Module, seed: int = 42) -> nn.Module:
    """Return a deep copy of ``model`` with re-initialized parameters for sanity checking."""
    torch.manual_seed(seed)
    rand_model = copy.deepcopy(model)
    for module in rand_model.modules():
        if hasattr(module, "reset_parameters"):
            module.reset_parameters()
    rand_model.eval()
    return rand_model


def model_randomization_sanity_check(
    model: nn.Module,
    model_cfg: dict[str, Any],
    explainer_name: str,
    input_tensor: torch.Tensor,
    target_class: int | None = None,
    background_data: torch.Tensor | None = None,
    robust_cfg: dict[str, Any] | None = None,
    fast: bool = True,
    seed: int = 42,
) -> dict[str, float]:
    """Compare explanations from trained vs weight-randomized models (Adebayo et al. sanity check).

    Low similarity indicates the explainer genuinely depends on learned model parameters.
    """
    x = input_tensor.unsqueeze(0) if input_tensor.ndim == 3 else input_tensor
    device = next(model.parameters()).device
    x = x.to(device)

    with torch.no_grad():
        cls_idx = (
            int(torch.argmax(model(x), dim=1).item()) if target_class is None else int(target_class)
        )

    orig_explainer = create_explainer(
        name=explainer_name,
        model=model,
        model_cfg=model_cfg,
        background_data=background_data,
        robust_cfg=robust_cfg,
        fast=fast,
        seed=seed,
    )
    orig_map = orig_explainer.explain(x, target_class=cls_idx)

    rand_model = _randomize_model_weights(model, seed=seed + 999).to(device)
    rand_explainer = create_explainer(
        name=explainer_name,
        model=rand_model,
        model_cfg=model_cfg,
        background_data=background_data,
        robust_cfg=robust_cfg,
        fast=fast,
        seed=seed,
    )
    rand_map = rand_explainer.explain(x, target_class=cls_idx)

    return compute_consistency_metrics(orig_map, rand_map)
