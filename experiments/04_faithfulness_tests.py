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
from src.metrics.consistency import bootstrap_ci
from src.metrics.faithfulness import (
    compute_deletion_insertion_auc,
    compute_explanation_infidelity,
    is_randomization_flagged,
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
    n_boot = int(
        robust_cfg["metrics"]["fast_bootstrap_resamples"]
        if args.fast
        else robust_cfg["metrics"]["bootstrap_resamples"]
    )
    eval_cfg = robust_cfg.get("evaluation", {})
    cfg_max = (
        eval_cfg.get("fast_faithfulness_max_samples", 2)
        if args.fast
        else eval_cfg.get("faithfulness_max_samples", None)
    )
    max_samples = args.max_samples if args.max_samples is not None else cfg_max

    sanity_cfg = robust_cfg.get("sanity_and_correctness", {})
    ssim_thresh = float(sanity_cfg.get("randomization_ssim_threshold", 0.25))
    spearman_thresh = float(sanity_cfg.get("randomization_spearman_threshold", 0.25))
    infid_std = float(sanity_cfg.get("infidelity_perturb_std", 0.05))
    infid_samples = int(
        sanity_cfg.get("fast_infidelity_samples", 4)
        if args.fast
        else sanity_cfg.get("infidelity_samples", 16)
    )

    rows: list[dict] = []

    for ds_name in datasets:
        bundle = build_dataset(ds_name)
        test_ds = bundle.test
        n_eval = len(test_ds) if max_samples is None else min(len(test_ds), int(max_samples))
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
                del_aucs, ins_aucs, gap_aucs, infidelities, rand_ssims, rand_spearmans = (
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                )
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
                    gap_aucs.append(di["insertion_minus_deletion"])
                    infidelities.append(
                        compute_explanation_infidelity(
                            model=model,
                            input_tensor=x,
                            saliency_map=sal,
                            target_class=cls_idx,
                            noise_std=infid_std,
                            n_samples=infid_samples,
                            seed=seed + idx,
                        )
                    )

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

                del_ci = bootstrap_ci(del_aucs, n_resamples=n_boot, seed=seed)
                ins_ci = bootstrap_ci(ins_aucs, n_resamples=n_boot, seed=seed)
                gap_ci = bootstrap_ci(gap_aucs, n_resamples=n_boot, seed=seed)
                inf_ci = bootstrap_ci(infidelities, n_resamples=n_boot, seed=seed)
                mean_rand_ssim = float(sum(rand_ssims) / len(rand_ssims)) if rand_ssims else 0.0
                mean_rand_spearman = (
                    float(sum(rand_spearmans) / len(rand_spearmans)) if rand_spearmans else 0.0
                )
                rand_flagged = is_randomization_flagged(
                    {"ssim": mean_rand_ssim, "spearman": mean_rand_spearman},
                    ssim_threshold=ssim_thresh,
                    spearman_threshold=spearman_thresh,
                )

                rows.append(
                    {
                        "dataset": ds_name,
                        "model": model_name,
                        "explainer": exp_name,
                        "n_samples": n_eval,
                        "deletion_auc": del_ci["mean"],
                        "deletion_auc_ci_low": del_ci["ci_low"],
                        "deletion_auc_ci_high": del_ci["ci_high"],
                        "insertion_auc": ins_ci["mean"],
                        "insertion_auc_ci_low": ins_ci["ci_low"],
                        "insertion_auc_ci_high": ins_ci["ci_high"],
                        "insertion_minus_deletion": gap_ci["mean"],
                        "insertion_minus_deletion_ci_low": gap_ci["ci_low"],
                        "insertion_minus_deletion_ci_high": gap_ci["ci_high"],
                        "infidelity": inf_ci["mean"],
                        "infidelity_ci_low": inf_ci["ci_low"],
                        "infidelity_ci_high": inf_ci["ci_high"],
                        "rand_check_ssim": mean_rand_ssim,
                        "rand_check_spearman": mean_rand_spearman,
                        "rand_check_flagged": rand_flagged,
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
