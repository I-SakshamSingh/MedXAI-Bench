"""Classification performance, calibration (ECE), and prediction stability metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax along the last axis."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over predicted max-confidence bins.

    Args:
        probs: Predicted probabilities of shape ``(N, C)``.
        labels: Integer ground-truth labels of shape ``(N,)``.
        n_bins: Number of uniform confidence bins in ``[0, 1]``.

    Returns:
        Scalar ECE value in ``[0, 1]``.
    """
    if len(labels) == 0:
        return 0.0
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(labels))
    for i in range(n_bins):
        low, high = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        if np.any(mask):
            bin_acc = float(np.mean(accuracies[mask]))
            bin_conf = float(np.mean(confidences[mask]))
            ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_classification_metrics(
    outputs: np.ndarray,
    labels: np.ndarray,
    is_logits: bool = True,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute AUROC, balanced accuracy, F1, accuracy, and ECE.

    Args:
        outputs: Model logits or probabilities of shape ``(N, C)``.
        labels: Ground-truth class indices of shape ``(N,)``.
        is_logits: Whether ``outputs`` are unnormalized logits.
        n_bins: Number of bins for ECE.

    Returns:
        Dictionary with ``auroc``, ``balanced_accuracy``, ``f1``, ``accuracy``, ``ece``.
    """
    probs = softmax_np(outputs) if is_logits else np.asarray(outputs, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    preds = np.argmax(probs, axis=1)
    num_classes = probs.shape[1]

    unique_labels = np.unique(labels_arr)
    if len(unique_labels) < 2:
        auroc = float("nan")
    elif num_classes == 2:
        auroc = float(roc_auc_score(labels_arr, probs[:, 1]))
    else:
        auroc = float(
            roc_auc_score(
                labels_arr,
                probs,
                multi_class="ovr",
                average="macro",
                labels=list(range(num_classes)),
            )
        )

    bal_acc = float(balanced_accuracy_score(labels_arr, preds))
    f1_avg = "binary" if num_classes == 2 else "macro"
    f1 = float(f1_score(labels_arr, preds, average=f1_avg, zero_division=0))
    acc = float(accuracy_score(labels_arr, preds))
    ece = compute_ece(probs, labels_arr, n_bins=n_bins)

    return {
        "auroc": auroc,
        "balanced_accuracy": bal_acc,
        "f1": f1,
        "accuracy": acc,
        "ece": ece,
    }


def compute_prediction_stability(
    clean_probs: np.ndarray, perturbed_probs: np.ndarray
) -> dict[str, float]:
    """Compute prediction flip rate and confidence changes between clean and perturbed runs."""
    clean_preds = np.argmax(clean_probs, axis=1)
    pert_preds = np.argmax(perturbed_probs, axis=1)

    flip_rate = float(np.mean(clean_preds != pert_preds))
    clean_conf = clean_probs[np.arange(len(clean_preds)), clean_preds]
    pert_conf_on_clean_pred = perturbed_probs[np.arange(len(clean_preds)), clean_preds]
    conf_delta = pert_conf_on_clean_pred - clean_conf

    return {
        "flip_rate": flip_rate,
        "mean_conf_change": float(np.mean(conf_delta)),
        "mean_abs_conf_change": float(np.mean(np.abs(conf_delta))),
    }
