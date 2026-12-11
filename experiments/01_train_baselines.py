"""Experiment 01: Train baseline models across configured medical imaging datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data.registry import build_dataset, build_external_shift_dataset, load_dataset_config
from src.models.factory import load_checkpoint, load_model_config
from src.models.train import evaluate_model, train_model
from src.utils.logging import get_logger, load_yaml, resolve_path
from src.utils.seed import get_device

logger = get_logger("exp01_train")


def main() -> int:
    parser = argparse.ArgumentParser(description="Train baseline medical image classifiers.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help="Datasets to train on (default: ham10000 nih aptos, or MedMNIST with --fast).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["resnet50", "densenet121", "vit_small"],
        help="Model architectures to train.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Cap samples per split (default 96 in --fast mode).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Run fast pipeline verification on MedMNIST (1-2 epochs, capped samples).",
    )
    parser.add_argument(
        "--robust",
        action="store_true",
        help="Enable corruption-augmented robust training ablation.",
    )
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet weights.")
    parser.add_argument(
        "--device", default=None, help="Optional torch device override (cpu, cuda, mps)."
    )
    parser.add_argument("--tracker", default="none", choices=["none", "mlflow", "wandb"])
    args = parser.parse_args()

    robust_cfg = load_yaml("configs/robustness.yaml")
    metrics_dir = resolve_path(robust_cfg["paths"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)

    datasets = args.datasets
    if datasets is None:
        datasets = (
            ["dermamnist", "pneumoniamnist", "retinamnist"]
            if args.fast
            else ["ham10000", "nih", "aptos"]
        )

    max_samples = args.max_samples if args.max_samples is not None else (96 if args.fast else None)
    records: list[dict] = []

    for ds_name in datasets:
        bundle = build_dataset(
            ds_name,
            robust_aug=args.robust,
            robust_cfg=robust_cfg if args.robust else None,
        )
        ds_cfg = load_dataset_config(ds_name)
        ext_ds = build_external_shift_dataset(ds_cfg)

        for model_name in args.models:
            model_cfg = load_model_config(model_name)
            epochs = args.epochs
            if epochs is None:
                epochs = (
                    model_cfg["training"].get("fast_epochs", 2)
                    if args.fast
                    else model_cfg["training"].get("epochs", 20)
                )
            bs = args.batch_size or (
                model_cfg["training"].get("fast_batch_size", 32)
                if args.fast
                else model_cfg["training"].get("batch_size", 32)
            )

            res = train_model(
                bundle=bundle,
                model_cfg=model_cfg,
                epochs=epochs,
                batch_size=bs,
                max_samples=max_samples,
                robust_trained=args.robust,
                pretrained=False if args.no_pretrained else None,
                tracker_backend=args.tracker,
                device_name=args.device,
            )

            row = {
                "dataset": res.dataset_name,
                "model": res.model_name,
                "robust_trained": res.robust_trained,
                "best_epoch": res.best_epoch,
                "checkpoint": str(res.checkpoint_path),
                "is_verification_only": args.fast or ("mnist" in ds_name.lower()),
                **{f"val_{k}": v for k, v in res.val_metrics.items()},
                **{f"test_{k}": v for k, v in res.test_metrics.items()},
            }

            if ext_ds is not None:
                from torch.utils.data import DataLoader

                device = get_device()
                trained_model, _ = load_checkpoint(res.checkpoint_path, device=device)
                ext_loader = DataLoader(ext_ds, batch_size=bs, shuffle=False)
                ext_metrics, _, _ = evaluate_model(trained_model, ext_loader, device)
                for k, v in ext_metrics.items():
                    row[f"ext_{k}"] = v

            records.append(row)

    df = pd.DataFrame(records)
    suffix = "_robust" if args.robust else ""
    csv_path = Path(metrics_dir) / f"01_baseline_training{suffix}.csv"
    json_path = Path(metrics_dir) / f"01_baseline_training{suffix}.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    logger.info("Saved baseline training results to %s", csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
