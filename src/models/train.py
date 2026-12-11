"""Training and evaluation loop with mixed precision, early stopping, and checkpointing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.data.dataset import DatasetBundle
from src.metrics.performance import compute_classification_metrics
from src.models.factory import create_model
from src.utils.logging import ExperimentTracker, get_logger, resolve_path
from src.utils.seed import get_device, set_seed

logger = get_logger(__name__)


@dataclass
class TrainResult:
    """Summary returned after training and test evaluation."""

    dataset_name: str
    model_name: str
    robust_trained: bool
    checkpoint_path: Path
    best_epoch: int
    val_metrics: dict[str, float]
    test_metrics: dict[str, float]


def _maybe_subsample(dataset: Any, max_samples: int | None, seed: int) -> Any:
    if max_samples is None or len(dataset) <= max_samples:
        return dataset
    rng = np.random.default_rng(seed)
    indices = rng.choice(len(dataset), size=max_samples, replace=False)
    return Subset(dataset, indices.tolist())


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Run inference on ``loader`` and compute classification + calibration metrics."""
    model.eval()
    all_logits: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for x, y in loader:
        x = x.to(device)
        logits = model(x)
        all_logits.append(logits.detach().cpu().numpy())
        all_labels.append(y.numpy())

    logits_np = np.concatenate(all_logits, axis=0)
    labels_np = np.concatenate(all_labels, axis=0)
    metrics = compute_classification_metrics(logits_np, labels_np, is_logits=True)
    return metrics, logits_np, labels_np


def train_model(
    bundle: DatasetBundle,
    model_cfg: dict[str, Any],
    epochs: int | None = None,
    batch_size: int | None = None,
    max_samples: int | None = None,
    robust_trained: bool = False,
    pretrained: bool | None = None,
    checkpoint_dir: str | Path | None = None,
    tracker_backend: str | None = None,
    seed: int | None = None,
    device_name: str | None = None,
) -> TrainResult:
    """Train a model on ``bundle`` with early stopping on validation AUROC.

    Args:
        bundle: Loaded ``DatasetBundle`` with train/val/test datasets.
        model_cfg: Parsed model YAML configuration.
        epochs: Optional epoch count override.
        batch_size: Optional batch size override.
        max_samples: Optional cap on samples per split (used by ``--fast`` mode).
        robust_trained: Flag indicating whether robust corruption augmentation was enabled.
        pretrained: Optional override for pretrained ImageNet weights.
        checkpoint_dir: Directory to save best checkpoint.
        tracker_backend: Optional MLflow/W&B backend name.
        seed: Optional random seed override.

    Returns:
        ``TrainResult`` with checkpoint path and final validation/test metrics.
    """
    t_cfg = model_cfg.get("training", {})
    run_seed = int(seed if seed is not None else t_cfg.get("seed", 42))
    set_seed(run_seed)
    device = get_device(device_name)

    n_epochs = int(epochs if epochs is not None else t_cfg.get("epochs", 20))
    bs = int(batch_size if batch_size is not None else t_cfg.get("batch_size", 32))
    lr = float(t_cfg.get("lr", 3e-4))
    wd = float(t_cfg.get("weight_decay", 1e-4))
    patience = int(t_cfg.get("early_stopping_patience", 5))
    num_workers = int(t_cfg.get("num_workers", 0))
    use_amp = bool(t_cfg.get("mixed_precision", True)) and device.type == "cuda"

    if bundle.train is None or bundle.val is None:
        raise ValueError(f"Dataset '{bundle.name}' must provide train and val splits for training.")

    train_ds = _maybe_subsample(bundle.train, max_samples, seed=run_seed)
    val_ds = _maybe_subsample(bundle.val, max_samples, seed=run_seed + 1)
    test_ds = _maybe_subsample(bundle.test, max_samples, seed=run_seed + 2)

    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=bs, shuffle=False, num_workers=num_workers)

    model, _ = create_model(model_cfg, num_classes=bundle.num_classes, pretrained=pretrained)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(weight=bundle.class_weights.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, n_epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    model_name = model_cfg["name"]
    suffix = "_robust" if robust_trained else ""
    ckpt_root = resolve_path(checkpoint_dir or t_cfg.get("checkpoint_dir", "outputs/checkpoints"))
    ckpt_root.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_root / f"{bundle.name}_{model_name}{suffix}.pt"

    tracker = ExperimentTracker(
        backend=tracker_backend,
        run_name=f"{bundle.name}_{model_name}{suffix}",
    )
    tracker.log_params(
        {
            "dataset": bundle.name,
            "model": model_name,
            "epochs": n_epochs,
            "batch_size": bs,
            "lr": lr,
            "robust_trained": robust_trained,
            "seed": run_seed,
        }
    )

    best_score = -1.0
    best_epoch = 0
    best_val_metrics: dict[str, float] = {}
    epochs_no_improve = 0

    for epoch in range(1, n_epochs + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += float(loss.item())
            n_batches += 1

        scheduler.step()
        val_metrics, _, _ = evaluate_model(model, val_loader, device)
        val_auroc = val_metrics["auroc"]
        score = val_metrics["balanced_accuracy"] if np.isnan(val_auroc) else val_auroc
        avg_loss = running_loss / max(1, n_batches)

        logger.info(
            "[%s | %s] Epoch %d/%d | loss=%.4f | val_auroc=%.4f | val_bal_acc=%.4f | val_ece=%.4f",
            bundle.name,
            model_name,
            epoch,
            n_epochs,
            avg_loss,
            val_auroc,
            val_metrics["balanced_accuracy"],
            val_metrics["ece"],
        )
        tracker.log_metrics(
            {"train_loss": avg_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}, step=epoch
        )

        if score > best_score or best_epoch == 0:
            best_score = score
            best_epoch = epoch
            best_val_metrics = val_metrics
            epochs_no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_name": model_name,
                    "model_config": model_cfg,
                    "dataset_name": bundle.name,
                    "num_classes": bundle.num_classes,
                    "class_names": bundle.class_names,
                    "robust_trained": robust_trained,
                    "best_epoch": best_epoch,
                    "val_metrics": val_metrics,
                },
                ckpt_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

    # Evaluate best checkpoint on test split
    best_payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_payload["model_state_dict"])
    test_metrics, _, _ = evaluate_model(model, test_loader, device)

    best_payload["test_metrics"] = test_metrics
    torch.save(best_payload, ckpt_path)
    tracker.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})
    tracker.finish()

    logger.info(
        "[%s | %s] Best epoch=%d | test_auroc=%.4f | test_bal_acc=%.4f | test_f1=%.4f | test_ece=%.4f",
        bundle.name,
        model_name,
        best_epoch,
        test_metrics["auroc"],
        test_metrics["balanced_accuracy"],
        test_metrics["f1"],
        test_metrics["ece"],
    )

    return TrainResult(
        dataset_name=bundle.name,
        model_name=model_name,
        robust_trained=robust_trained,
        checkpoint_path=ckpt_path,
        best_epoch=best_epoch,
        val_metrics=best_val_metrics,
        test_metrics=test_metrics,
    )
