"""Experiment 02: Evaluate model performance across perturbation types, severities, and external shift sets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.data.registry import build_dataset, build_external_shift_dataset, load_dataset_config
from src.metrics.performance import (
    compute_classification_metrics,
    compute_prediction_stability,
    softmax_np,
)
from src.models.factory import load_checkpoint
from src.perturbations.shift import apply_perturbation_to_tensor, list_perturbations
from src.utils.logging import get_logger, load_yaml, resolve_path
from src.utils.seed import get_device, set_seed

logger = get_logger("exp02_eval")


@torch.no_grad()
def _predict_tensors(
    model: torch.nn.Module,
    tensors: list[torch.Tensor],
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    logits_list: list[np.ndarray] = []
    for i in range(0, len(tensors), batch_size):
        batch = torch.stack(tensors[i : i + batch_size]).to(device)
        logits_list.append(model(batch).detach().cpu().numpy())
    return np.concatenate(logits_list, axis=0)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate performance under perturbations and shift."
    )
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=["resnet50", "densenet121", "vit_small"])
    parser.add_argument("--perturbations", nargs="+", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--fast", action="store_true", help="Fast verification on MedMNIST.")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    robust_cfg = load_yaml("configs/robustness.yaml")
    seed = int(robust_cfg.get("seed", 42))
    set_seed(seed)
    device = get_device(args.device)

    ckpt_dir = resolve_path(robust_cfg["paths"]["checkpoints_dir"])
    metrics_dir = resolve_path(robust_cfg["paths"]["metrics_dir"])
    figures_dir = resolve_path(robust_cfg["paths"]["figures_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    datasets = args.datasets or (
        ["dermamnist", "pneumoniamnist", "retinamnist"]
        if args.fast
        else ["ham10000", "nih", "aptos"]
    )
    perturbations = args.perturbations or list_perturbations()
    severities = [int(s) for s in robust_cfg.get("severities", [1, 2, 3, 4, 5])]
    eval_cfg = robust_cfg.get("evaluation", {})
    cfg_max = (
        eval_cfg.get("fast_eval_max_samples", 24)
        if args.fast
        else eval_cfg.get("eval_max_samples", None)
    )
    max_samples = args.max_samples if args.max_samples is not None else cfg_max

    records: list[dict] = []

    for ds_name in datasets:
        bundle = build_dataset(ds_name)
        test_ds = bundle.test
        n_eval = len(test_ds) if max_samples is None else min(len(test_ds), int(max_samples))
        clean_tensors = [test_ds[i][0] for i in range(n_eval)]
        labels = np.array([test_ds[i][1] for i in range(n_eval)], dtype=np.int64)

        pert_cache: dict[tuple[str, int], list[torch.Tensor]] = {}
        for pert in perturbations:
            for sev in severities:
                pert_cache[(pert, sev)] = [
                    apply_perturbation_to_tensor(
                        t, perturbation=pert, severity=sev, seed=seed + idx, cfg=robust_cfg
                    )
                    for idx, t in enumerate(clean_tensors)
                ]

        ds_cfg = load_dataset_config(ds_name)
        ext_ds = build_external_shift_dataset(ds_cfg)

        for model_name in args.models:
            ckpt_path = ckpt_dir / f"{ds_name}_{model_name}.pt"
            if not ckpt_path.exists():
                logger.warning("Skipping missing checkpoint: %s", ckpt_path)
                continue

            model, _ = load_checkpoint(ckpt_path, device=device)
            clean_logits = _predict_tensors(model, clean_tensors, args.batch_size, device)
            clean_probs = softmax_np(clean_logits)
            clean_m = compute_classification_metrics(clean_logits, labels, is_logits=True)

            records.append(
                {
                    "dataset": ds_name,
                    "model": model_name,
                    "perturbation": "clean",
                    "severity": 0,
                    "n_samples": n_eval,
                    "is_verification_only": args.fast or ("mnist" in ds_name.lower()),
                    **clean_m,
                    "flip_rate": 0.0,
                    "mean_conf_change": 0.0,
                    "mean_abs_conf_change": 0.0,
                }
            )

            for pert in perturbations:
                for sev in severities:
                    pert_tensors = pert_cache[(pert, sev)]
                    pert_logits = _predict_tensors(model, pert_tensors, args.batch_size, device)
                    pert_probs = softmax_np(pert_logits)
                    pert_m = compute_classification_metrics(pert_logits, labels, is_logits=True)
                    stab = compute_prediction_stability(clean_probs, pert_probs)
                    records.append(
                        {
                            "dataset": ds_name,
                            "model": model_name,
                            "perturbation": pert,
                            "severity": sev,
                            "n_samples": n_eval,
                            "is_verification_only": args.fast or ("mnist" in ds_name.lower()),
                            **pert_m,
                            **stab,
                        }
                    )
            logger.info(
                "Evaluated [%s | %s] across %d perturbations.",
                ds_name,
                model_name,
                len(perturbations),
            )

            if ext_ds is not None:
                n_ext = len(ext_ds) if max_samples is None else min(len(ext_ds), int(max_samples))
                ext_tensors = [ext_ds[i][0] for i in range(n_ext)]
                ext_labels = np.array([ext_ds[i][1] for i in range(n_ext)], dtype=np.int64)
                ext_logits = _predict_tensors(model, ext_tensors, args.batch_size, device)
                ext_m = compute_classification_metrics(ext_logits, ext_labels, is_logits=True)
                records.append(
                    {
                        "dataset": ds_name,
                        "model": model_name,
                        "perturbation": "external_shift",
                        "severity": 5,
                        "n_samples": n_ext,
                        "is_verification_only": False,
                        **ext_m,
                        "flip_rate": float("nan"),
                        "mean_conf_change": float("nan"),
                        "mean_abs_conf_change": float("nan"),
                    }
                )

    df = pd.DataFrame(records)
    csv_path = Path(metrics_dir) / "02_eval_under_perturbation.csv"
    json_path = Path(metrics_dir) / "02_eval_under_perturbation.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    # Generate performance vs severity plot
    if not df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        pert_df = df[df["perturbation"] != "external_shift"]
        for model_name, grp in pert_df.groupby("model"):
            by_sev = grp.groupby("severity")[["auroc", "flip_rate"]].mean()
            axes[0].plot(by_sev.index, by_sev["auroc"], marker="o", label=model_name)
            axes[1].plot(by_sev.index, by_sev["flip_rate"], marker="s", label=model_name)
        axes[0].set_title("AUROC vs. Perturbation Severity")
        axes[0].set_xlabel("Severity (0 = Clean)")
        axes[0].set_ylabel("Mean AUROC")
        axes[0].grid(alpha=0.3)
        axes[0].legend()
        axes[1].set_title("Prediction Flip Rate vs. Severity")
        axes[1].set_xlabel("Severity (0 = Clean)")
        axes[1].set_ylabel("Flip Rate")
        axes[1].grid(alpha=0.3)
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(Path(figures_dir) / "02_performance_vs_severity.png", dpi=150)
        plt.close(fig)

    logger.info("Saved Experiment 02 results to %s", csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
