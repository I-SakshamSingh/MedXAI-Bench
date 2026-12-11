"""Experiment 04: Faithfulness tests (Deletion/Insertion AUC and Model-Randomization sanity check)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.data.registry import build_dataset
from src.explainers.baselines import create_explainer
from src.metrics.faithfulness import (
    compute_deletion_insertion_auc,
    model_randomization_sanity_check,
)
from src.models.factory import load_checkpoint
from src.utils.logging import get_logger, load_yaml, resolve_path
from src.utils.seed import get_device, set_seed

logger = get_logger("exp04_faithfulness")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate explanation faithfulness.")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=["resnet50", "densenet121", "vit_small"])
    parser.add_argument("--explainers", nargs="+", default=None)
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

    datasets = args.datasets or (
        ["dermamnist", "pneumoniamnist", "retinamnist"]
        if args.fast
        else ["ham10000", "nih", "aptos"]
    )
    explainers = args.explainers or list(
        robust_cfg.get(
            "explainers", ["gradcam", "gradcam_pp", "shap", "integrated_gradients", "random"]
        )
    )
    steps = int(
        robust_cfg["metrics"]["fast_faithfulness_steps"]
        if args.fast
        else robust_cfg["metrics"]["faithfulness_steps"]
    )
    max_samples = args.max_samples if args.max_samples is not None else (2 if args.fast else 25)

    rows: list[dict] = []

    for ds_name in datasets:
        bundle = build_dataset(ds_name)
        test_ds = bundle.test
        n_eval = min(len(test_ds), max_samples)
        bg_count = int(
            robust_cfg["shap"]["fast_background_samples"]
            if args.fast
            else robust_cfg["shap"]["background_samples"]
        )
        bg_tensors = torch.stack([test_ds[i][0] for i in range(min(len(test_ds), bg_count))])

        for model_name in args.models:
            ckpt_path = ckpt_dir / f"{ds_name}_{model_name}.pt"
            if not ckpt_path.exists():
                logger.warning("Skipping missing checkpoint: %s", ckpt_path)
                continue

            model, payload = load_checkpoint(ckpt_path, device=device)
            model_cfg = payload["model_config"]

            for exp_name in explainers:
                exp_obj = create_explainer(
                    name=exp_name,
                    model=model,
                    model_cfg=model_cfg,
                    background_data=bg_tensors,
                    robust_cfg=robust_cfg,
                    fast=args.fast,
                    seed=seed,
                )
                del_aucs, ins_aucs, rand_ssims, rand_spearmans = [], [], [], []
                for idx in range(n_eval):
                    x, _ = test_ds[idx]
                    with torch.no_grad():
                        cls_idx = int(torch.argmax(model(x.unsqueeze(0).to(device)), dim=1).item())
                    sal = exp_obj.explain(x, target_class=cls_idx)
                    di = compute_deletion_insertion_auc(
                        model=model,
                        input_tensor=x,
                        saliency_map=sal,
                        target_class=cls_idx,
                        steps=steps,
                    )
                    del_aucs.append(di["deletion_auc"])
                    ins_aucs.append(di["insertion_auc"])

                    # Run randomization sanity check on first 2 samples for speed
                    if idx < 2:
                        rand_m = model_randomization_sanity_check(
                            model=model,
                            model_cfg=model_cfg,
                            explainer_name=exp_name,
                            input_tensor=x,
                            target_class=cls_idx,
                            background_data=bg_tensors,
                            robust_cfg=robust_cfg,
                            fast=args.fast,
                            seed=seed + idx,
                        )
                        rand_ssims.append(rand_m["ssim"])
                        rand_spearmans.append(rand_m["spearman"])

                rows.append(
                    {
                        "dataset": ds_name,
                        "model": model_name,
                        "explainer": exp_name,
                        "n_samples": n_eval,
                        "deletion_auc": float(sum(del_aucs) / len(del_aucs)),
                        "insertion_auc": float(sum(ins_aucs) / len(ins_aucs)),
                        "insertion_minus_deletion": float(
                            (sum(ins_aucs) - sum(del_aucs)) / len(ins_aucs)
                        ),
                        "rand_check_ssim": float(sum(rand_ssims) / len(rand_ssims)),
                        "rand_check_spearman": float(sum(rand_spearmans) / len(rand_spearmans)),
                        "is_verification_only": args.fast or ("mnist" in ds_name.lower()),
                    }
                )
            logger.info("Completed faithfulness checks for [%s | %s].", ds_name, model_name)

    df = pd.DataFrame(rows)
    csv_path = Path(metrics_dir) / "04_faithfulness_tests.csv"
    json_path = Path(metrics_dir) / "04_faithfulness_tests.json"
    df.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    if not df.empty:
        summary = df.groupby("explainer")[
            ["deletion_auc", "insertion_auc", "rand_check_ssim"]
        ].mean()
        ax = summary[["deletion_auc", "insertion_auc"]].plot(kind="bar", figsize=(8.0, 4.2), rot=20)
        ax.set_title("Faithfulness: Deletion vs. Insertion AUC (Lower Del / Higher Ins is Better)")
        ax.set_ylabel("AUC")
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        plt.savefig(Path(figures_dir) / "04_faithfulness_comparison.png", dpi=150)
        plt.close()

    logger.info("Saved Experiment 04 results to %s", csv_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
