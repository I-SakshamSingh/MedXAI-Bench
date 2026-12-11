"""Experiment 05: Ablations (model, explainer, target layer, top-k IoU, and robust training)."""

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

from src.data.registry import build_dataset
from src.explainers.baselines import create_explainer
from src.metrics.consistency import compute_consistency_metrics
from src.metrics.performance import compute_classification_metrics
from src.models.factory import load_checkpoint, load_model_config
from src.models.train import evaluate_model, train_model
from src.perturbations.shift import apply_perturbation_to_tensor
from src.utils.logging import get_logger, load_yaml, resolve_path
from src.utils.seed import get_device, set_seed

logger = get_logger("exp05_ablations")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run xai-medimg ablations.")
    parser.add_argument("--dataset", default=None, help="Primary dataset for ablations.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--fast", action="store_true")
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

    ds_name = args.dataset or ("dermamnist" if args.fast else "ham10000")
    max_samples = args.max_samples if args.max_samples is not None else (6 if args.fast else 32)
    bundle = build_dataset(ds_name)
    test_ds = bundle.test
    n_eval = min(len(test_ds), max_samples)
    clean_tensors = [test_ds[i][0] for i in range(n_eval)]
    labels = np.array([test_ds[i][1] for i in range(n_eval)], dtype=np.int64)

    ablation_rows: list[dict] = []

    # 1. Target layer & top-k IoU ablations on ResNet50
    resnet_ckpt = ckpt_dir / f"{ds_name}_resnet50.pt"
    if resnet_ckpt.exists():
        model, payload = load_checkpoint(resnet_ckpt, device=device)
        m_cfg = payload["model_config"]
        layers = m_cfg.get("alt_target_layers", [m_cfg["target_layer"]])
        k_values = [
            float(k) for k in robust_cfg["metrics"].get("top_k_fractions", [0.05, 0.10, 0.20])
        ]

        for layer in layers:
            exp = create_explainer("gradcam", model=model, model_cfg=m_cfg, target_layer=layer)
            for k_val in k_values:
                ssims, ious = [], []
                for idx, x in enumerate(clean_tensors):
                    with torch.no_grad():
                        cls_idx = int(torch.argmax(model(x.unsqueeze(0).to(device)), dim=1).item())
                    c_map = exp.explain(x, target_class=cls_idx)
                    p_x = apply_perturbation_to_tensor(
                        x,
                        perturbation="gaussian_noise",
                        severity=3,
                        seed=seed + idx,
                        cfg=robust_cfg,
                    )
                    p_map = exp.explain(p_x, target_class=cls_idx)
                    m = compute_consistency_metrics(c_map, p_map, top_k=k_val)
                    ssims.append(m["ssim"])
                    ious.append(m["topk_iou"])
                ablation_rows.append(
                    {
                        "ablation_type": "layer_and_topk",
                        "dataset": ds_name,
                        "model": "resnet50",
                        "variant": f"layer={layer}|k={k_val}",
                        "ssim": float(np.mean(ssims)),
                        "topk_iou": float(np.mean(ious)),
                        "clean_auroc": float("nan"),
                        "perturbed_auroc": float("nan"),
                        "is_verification_only": args.fast or ("mnist" in ds_name.lower()),
                    }
                )

    # 2. Model & Explainer summary from Experiment 03 if available
    exp03_path = Path(metrics_dir) / "03_explanation_consistency.csv"
    if exp03_path.exists():
        df03 = pd.read_csv(exp03_path)
        for model_name, grp in df03.groupby("model"):
            ablation_rows.append(
                {
                    "ablation_type": "model_architecture",
                    "dataset": "all",
                    "model": model_name,
                    "variant": f"model={model_name}",
                    "ssim": float(grp["ssim_mean"].mean()),
                    "topk_iou": float(grp["topk_iou_mean"].mean()),
                    "clean_auroc": float("nan"),
                    "perturbed_auroc": float("nan"),
                    "is_verification_only": args.fast,
                }
            )
        for exp_name, grp in df03.groupby("explainer"):
            ablation_rows.append(
                {
                    "ablation_type": "explainer_method",
                    "dataset": "all",
                    "model": "all",
                    "variant": f"explainer={exp_name}",
                    "ssim": float(grp["ssim_mean"].mean()),
                    "topk_iou": float(grp["topk_iou_mean"].mean()),
                    "clean_auroc": float("nan"),
                    "perturbed_auroc": float("nan"),
                    "is_verification_only": args.fast,
                }
            )

    # 3. Standard vs Robust (corruption-augmented) training ablation on ResNet50
    robust_ckpt = ckpt_dir / f"{ds_name}_resnet50_robust.pt"
    if not robust_ckpt.exists():
        robust_bundle = build_dataset(ds_name, robust_aug=True, robust_cfg=robust_cfg)
        m_cfg = load_model_config("resnet50")
        epochs = 2 if args.fast else m_cfg["training"].get("epochs", 20)
        train_res = train_model(
            bundle=robust_bundle,
            model_cfg=m_cfg,
            epochs=epochs,
            batch_size=m_cfg["training"].get("fast_batch_size", 32) if args.fast else 32,
            max_samples=96 if args.fast else None,
            robust_trained=True,
            checkpoint_dir=ckpt_dir,
            device_name=args.device,
        )
        robust_ckpt = train_res.checkpoint_path

    for variant_label, ckpt in [
        ("standard_training", resnet_ckpt),
        ("robust_training", robust_ckpt),
    ]:
        if not ckpt.exists():
            continue
        m_obj, p_load = load_checkpoint(ckpt, device=device)
        m_cfg = p_load["model_config"]
        exp = create_explainer("gradcam", model=m_obj, model_cfg=m_cfg)

        from torch.utils.data import DataLoader, TensorDataset

        clean_loader = DataLoader(
            TensorDataset(torch.stack(clean_tensors), torch.tensor(labels)), batch_size=16
        )
        clean_m, _, _ = evaluate_model(m_obj, clean_loader, device)

        pert_tensors = [
            apply_perturbation_to_tensor(
                x, perturbation="gaussian_noise", severity=3, seed=seed + idx, cfg=robust_cfg
            )
            for idx, x in enumerate(clean_tensors)
        ]
        with torch.no_grad():
            pert_logits = m_obj(torch.stack(pert_tensors).to(device)).cpu().numpy()
        pert_m = compute_classification_metrics(pert_logits, labels, is_logits=True)

        ssims, ious = [], []
        for idx in range(n_eval):
            c_map = exp.explain(clean_tensors[idx])
            p_map = exp.explain(pert_tensors[idx])
            c_res = compute_consistency_metrics(c_map, p_map, top_k=0.10)
            ssims.append(c_res["ssim"])
            ious.append(c_res["topk_iou"])

        ablation_rows.append(
            {
                "ablation_type": "training_regime",
                "dataset": ds_name,
                "model": "resnet50",
                "variant": variant_label,
                "ssim": float(np.mean(ssims)),
                "topk_iou": float(np.mean(ious)),
                "clean_auroc": float(clean_m["auroc"]),
                "perturbed_auroc": float(pert_m["auroc"]),
                "is_verification_only": args.fast or ("mnist" in ds_name.lower()),
            }
        )

    df = pd.DataFrame(ablation_rows)
    csv_path = Path(metrics_dir) / "05_ablations.csv"
    json_path = Path(metrics_dir) / "05_ablations.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(ablation_rows, indent=2), encoding="utf-8")

    if not df.empty:
        fig, ax = plt.subplots(figsize=(9.5, 4.5))
        plot_df = df.set_index("variant")[["ssim", "topk_iou"]]
        plot_df.plot(kind="bar", ax=ax, rot=30)
        ax.set_title("Ablation Study: Explanation Consistency Across Variants")
        ax.set_ylabel("Score")
        ax.set_ylim(0.0, 1.05)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(Path(figures_dir) / "05_ablations.png", dpi=150)
        plt.close(fig)

    logger.info("Saved Experiment 05 results to %s", csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
