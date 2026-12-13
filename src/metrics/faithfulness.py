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


def is_randomization_flagged(
    rand_scores: dict[str, float],
    ssim_threshold: float = 0.25,
    spearman_threshold: float = 0.25,
) -> bool:
    """Flag an explainer if its map remains overly similar after weight randomization."""
    ssim_val = float(rand_scores.get("ssim", 0.0))
    spearman_val = abs(float(rand_scores.get("spearman", 0.0)))
    return bool(ssim_val >= ssim_threshold or spearman_val >= spearman_threshold)


@torch.no_grad()
def compute_explanation_infidelity(
    model: nn.Module,
    input_tensor: torch.Tensor,
    saliency_map: np.ndarray,
    target_class: int | None = None,
    noise_std: float = 0.05,
    n_samples: int = 16,
    seed: int = 42,
) -> float:
    """Compute scale-invariant explanation infidelity (Yeh et al., NeurIPS 2019).

    Measures ``E[(beta * I^T Phi(x) - (p_c(x) - p_c(x - I)))^2]`` under zero-mean
    Gaussian perturbations ``I ~ N(0, noise_std^2)``, with optimal scalar ``beta``
    so normalized ``[0, 1]`` saliency maps are compared fairly across methods.
    Lower infidelity indicates stronger local faithfulness.
    """
    model.eval()
    device = next(model.parameters()).device
    x = input_tensor.unsqueeze(0) if input_tensor.ndim == 3 else input_tensor
    x = x.to(device)

    base_probs = torch.softmax(model(x), dim=1)
    cls_idx = (
        int(torch.argmax(base_probs, dim=1).item()) if target_class is None else int(target_class)
    )
    base_score = float(base_probs[0, cls_idx].item())

    sal = np.asarray(saliency_map, dtype=np.float32)
    sal = np.nan_to_num(sal, nan=0.0, posinf=0.0, neginf=0.0)
    sal_t = torch.from_numpy(sal).to(device=device, dtype=x.dtype)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    noise = torch.randn((n_samples, *x.shape[1:]), generator=gen, dtype=x.dtype) * float(noise_std)
    noise = noise.to(device)

    pert_x = x - noise
    pert_probs = torch.softmax(model(pert_x), dim=1)[:, cls_idx]
    output_diff = (base_score - pert_probs).detach().cpu().numpy().astype(np.float64)

    # Spatial inner product between perturbation averaged over channels and normalized saliency
    spatial_noise = noise.mean(dim=1)
    inner_prod = (
        (spatial_noise * sal_t.unsqueeze(0))
        .sum(dim=(1, 2))
        .detach()
        .cpu()
        .numpy()
        .astype(np.float64)
    )

    denom = float(np.mean(inner_prod**2))
    if denom < 1e-12:
        return float(np.mean(output_diff**2))
    beta = float(np.mean(inner_prod * output_diff) / denom)
    return float(np.mean((beta * inner_prod - output_diff) ** 2))


def compute_localization_correctness(
    saliency_map: np.ndarray,
    segmentation_mask: np.ndarray,
    top_k: float = 0.10,
) -> dict[str, float]:
    """Evaluate pointing-game hit and top-``k`` overlap against an expert mask.

    Intended for clinical datasets with lesion/pathology segmentation masks
    (Section VI-A of the MedXAI-Bench full protocol).
    """
    if not (0.0 < top_k <= 1.0):
        raise ValueError(f"Top-k fraction must be in (0, 1], got {top_k}.")
    sal = np.asarray(saliency_map, dtype=np.float32)
    mask = np.asarray(segmentation_mask) > 0
    if sal.shape != mask.shape:
        raise ValueError(f"Shape mismatch: saliency {sal.shape} vs mask {mask.shape}.")

    mask_sum = int(mask.sum())
    if mask_sum == 0:
        return {
            "pointing_game_hit": float("nan"),
            "mask_iou": float("nan"),
            "mask_dice": float("nan"),
        }

    peak_y, peak_x = np.unravel_index(int(np.argmax(sal)), sal.shape)
    hit = 1.0 if bool(mask[peak_y, peak_x]) else 0.0

    flat_sal = sal.ravel()
    count = max(1, int(round(top_k * flat_sal.size)))
    top_idx = np.argpartition(flat_sal, -count)[-count:]
    sal_mask = np.zeros(flat_sal.size, dtype=bool)
    sal_mask[top_idx] = True
    sal_mask_2d = sal_mask.reshape(sal.shape)

    inter = int(np.logical_and(sal_mask_2d, mask).sum())
    union = int(np.logical_or(sal_mask_2d, mask).sum())
    iou = float(inter / union) if union > 0 else 0.0
    dice = float((2 * inter) / (int(sal_mask_2d.sum()) + mask_sum))
    return {
        "pointing_game_hit": hit,
        "mask_iou": iou,
        "mask_dice": dice,
    }
