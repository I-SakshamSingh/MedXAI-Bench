"""Experiment 03 (MAIN): Explanation consistency vs. perturbation severity with bootstrap CIs."""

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
from src.metrics.consistency import (
    bootstrap_ci,
    compute_consistency_metrics,
    evaluate_explanation_vs_prediction_degradation,
)
from src.models.factory import load_checkpoint
from src.perturbations.shift import apply_perturbation_to_tensor, list_perturbations
from src.utils.logging import get_logger, load_yaml, resolve_path
from src.utils.seed import get_device, set_seed

logger = get_logger("exp03_consistency")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate explanation consistency under corruption."
    )
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--models", nargs="+", default=["resnet50", "densenet121", "vit_small"])
    parser.add_argument("--explainers", nargs="+", default=None)
    parser.add_argument("--perturbations", nargs="+", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--fast", action="store_true", help="Run fast MedMNIST verification.")
    parser.add_argument(
        "--from-csv",
        action="store_true",
        help="Re-aggregate JSON and regenerate plots from existing per-sample CSV.",
    )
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
    perturbations = args.perturbations or list_perturbations()
    severities = [int(s) for s in robust_cfg.get("severities", [1, 2, 3, 4, 5])]
    top_k = float(robust_cfg.get("metrics", {}).get("default_top_k", 0.10))
    n_boot = int(
        robust_cfg["metrics"]["fast_bootstrap_resamples"]
        if args.fast
        else robust_cfg["metrics"]["bootstrap_resamples"]
    )
    eval_cfg = robust_cfg.get("evaluation", {})
    cfg_max = (
        eval_cfg.get("fast_explanation_max_samples", 2)
        if args.fast
        else eval_cfg.get("explanation_max_samples", None)
    )
    max_samples = args.max_samples if args.max_samples is not None else cfg_max

    raw_csv = Path(metrics_dir) / "03_explanation_consistency_per_sample.csv"
    if args.from_csv and raw_csv.exists():
        logger.info("Loading existing per-sample results from %s", raw_csv)
        raw_df = pd.read_csv(raw_csv)
    else:
        per_sample_rows: list[dict] = []

        for ds_name in datasets:
            bundle = build_dataset(ds_name)
            test_ds = bundle.test
            n_eval = len(test_ds) if max_samples is None else min(len(test_ds), int(max_samples))
            clean_tensors = [test_ds[i][0] for i in range(n_eval)]
            bg_count = int(
                robust_cfg["shap"]["fast_background_samples"]
                if args.fast
                else robust_cfg["shap"]["background_samples"]
            )
            bg_tensors = torch.stack([test_ds[i][0] for i in range(min(len(test_ds), bg_count))])

            pert_cache: dict[tuple[str, int], list[torch.Tensor]] = {}
            for pert in perturbations:
                for sev in severities:
                    pert_cache[(pert, sev)] = [
                        apply_perturbation_to_tensor(
                            clean_tensors[idx],
                            perturbation=pert,
                            severity=sev,
                            seed=seed + idx,
                            cfg=robust_cfg,
                        )
                        for idx in range(n_eval)
                    ]

            for model_name in args.models:
                ckpt_path = ckpt_dir / f"{ds_name}_{model_name}.pt"
                if not ckpt_path.exists():
                    logger.warning("Skipping missing checkpoint: %s", ckpt_path)
                    continue

                model, payload = load_checkpoint(ckpt_path, device=device)
                model_cfg = payload["model_config"]

                # Precompute clean predictions & clean saliency maps once per explainer
                with torch.no_grad():
                    clean_batch = torch.stack(clean_tensors).to(device)
                    clean_probs = torch.softmax(model(clean_batch), dim=1).cpu().numpy()
                    clean_preds = np.argmax(clean_probs, axis=1)

                explainer_objs = {
                    exp_name: create_explainer(
                        name=exp_name,
                        model=model,
                        model_cfg=model_cfg,
                        background_data=bg_tensors,
                        robust_cfg=robust_cfg,
                        fast=args.fast,
                        seed=seed,
                    )
                    for exp_name in explainers
                }

                clean_maps: dict[str, list[np.ndarray]] = {}
                for exp_name, exp_obj in explainer_objs.items():
                    clean_maps[exp_name] = [
                        exp_obj.explain(clean_tensors[idx], target_class=int(clean_preds[idx]))
                        for idx in range(n_eval)
                    ]

                for pert in perturbations:
                    for sev in severities:
                        pert_tensors = pert_cache[(pert, sev)]
                        with torch.no_grad():
                            pert_batch = torch.stack(pert_tensors).to(device)
                            pert_probs = torch.softmax(model(pert_batch), dim=1).cpu().numpy()
                            pert_preds = np.argmax(pert_probs, axis=1)

                        for exp_name, exp_obj in explainer_objs.items():
                            for idx in range(n_eval):
                                c_pred = int(clean_preds[idx])
                                p_pred = int(pert_preds[idx])
                                p_map = exp_obj.explain(pert_tensors[idx], target_class=c_pred)
                                cons = compute_consistency_metrics(
                                    clean_maps[exp_name][idx], p_map, top_k=top_k
                                )
                                conf_delta = float(
                                    pert_probs[idx, c_pred] - clean_probs[idx, c_pred]
                                )
                                per_sample_rows.append(
                                    {
                                        "dataset": ds_name,
                                        "model": model_name,
                                        "explainer": exp_name,
                                        "perturbation": pert,
                                        "severity": int(sev),
                                        "sample_idx": int(idx),
                                        "pred_flipped": int(c_pred != p_pred),
                                        "conf_delta": conf_delta,
                                        "abs_conf_delta": abs(conf_delta),
                                        "is_verification_only": args.fast
                                        or ("mnist" in ds_name.lower()),
                                        **cons,
                                    }
                                )
                logger.info("Completed explanation consistency for [%s | %s].", ds_name, model_name)

        raw_df = pd.DataFrame(per_sample_rows)
        raw_df.to_csv(raw_csv, index=False)

    # Aggregate with bootstrapped CIs
    agg_rows: list[dict] = []
    group_cols = ["dataset", "model", "explainer", "perturbation", "severity"]
    metric_cols = ["ssim", "spearman", "topk_iou", "cosine", "pred_flipped", "abs_conf_delta"]

    if not raw_df.empty:
        for keys, grp in raw_df.groupby(group_cols):
            row = {
                col: (int(val) if col == "severity" else str(val))
                for col, val in zip(group_cols, keys, strict=True)
            }
            row["n_samples"] = int(len(grp))
            row["is_verification_only"] = bool(grp["is_verification_only"].iloc[0])
            for mcol in metric_cols:
                ci_stats = bootstrap_ci(grp[mcol].values, n_resamples=n_boot, seed=seed)
                row[f"{mcol}_mean"] = float(ci_stats["mean"])
                row[f"{mcol}_std"] = float(ci_stats["std"])
                row[f"{mcol}_ci_low"] = float(ci_stats["ci_low"])
                row[f"{mcol}_ci_high"] = float(ci_stats["ci_high"])
            agg_rows.append(row)

    agg_df = pd.DataFrame(agg_rows)
    agg_csv = Path(metrics_dir) / "03_explanation_consistency.csv"
    agg_json = Path(metrics_dir) / "03_explanation_consistency.json"
    agg_df.to_csv(agg_csv, index=False)
    agg_json.write_text(json.dumps(agg_rows, indent=2), encoding="utf-8")

    # Plots: 1) Consistency vs Severity by Explainer
    if not raw_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
        for exp_name, grp in raw_df.groupby("explainer"):
            sevs = sorted(grp["severity"].unique())
            ssim_means, ssim_lo, ssim_hi = [], [], []
            iou_means, iou_lo, iou_hi = [], [], []
            for sev in sevs:
                sub = grp[grp["severity"] == sev]
                s_ci = bootstrap_ci(sub["ssim"].values, n_resamples=n_boot, seed=seed)
                i_ci = bootstrap_ci(sub["topk_iou"].values, n_resamples=n_boot, seed=seed)
                ssim_means.append(s_ci["mean"])
                ssim_lo.append(s_ci["ci_low"])
                ssim_hi.append(s_ci["ci_high"])
                iou_means.append(i_ci["mean"])
                iou_lo.append(i_ci["ci_low"])
                iou_hi.append(i_ci["ci_high"])
            axes[0].plot(sevs, ssim_means, marker="o", label=exp_name)
            axes[0].fill_between(sevs, ssim_lo, ssim_hi, alpha=0.15)
            axes[1].plot(sevs, iou_means, marker="s", label=exp_name)
            axes[1].fill_between(sevs, iou_lo, iou_hi, alpha=0.15)

        axes[0].set_title("Explanation SSIM vs. Severity (95% Bootstrap CI)")
        axes[0].set_xlabel("Severity")
        axes[0].set_ylabel("SSIM")
        axes[0].set_ylim(0.0, 1.05)
        axes[0].grid(alpha=0.3)
        axes[0].legend()

        axes[1].set_title(f"Top-{int(top_k * 100)}% Pixel IoU vs. Severity")
        axes[1].set_xlabel("Severity")
        axes[1].set_ylabel("Top-k IoU")
        axes[1].set_ylim(0.0, 1.05)
        axes[1].grid(alpha=0.3)
        axes[1].legend()
        fig.tight_layout()
        fig.savefig(Path(figures_dir) / "03_consistency_vs_severity.png", dpi=150)
        plt.close(fig)

        # Plot 2: Does explanation degrade before prediction?
        deg_cfg = robust_cfg.get("degradation_protocol", {})
        tolerances = tuple(float(t) for t in deg_cfg.get("tolerances", [0.9, 0.8]))
        default_tau = float(deg_cfg.get("default_tolerance", 0.9))

        non_random = raw_df[raw_df["explainer"] != "random"]

        # Compute AUROC retention ratio R_P(s) = AUROC(s) / AUROC(0) if Exp 02 metrics exist
        eval02_path = Path(metrics_dir) / "02_eval_under_perturbation.csv"
        auroc_ratio_by_pert_sev: dict[tuple[str, int], float] = {}
        if eval02_path.exists():
            df02 = pd.read_csv(eval02_path)
            clean_auroc = (
                df02[df02["severity"] == 0].set_index(["dataset", "model"])["auroc"].to_dict()
            )
            pert02 = df02[
                (df02["severity"] > 0) & (df02["perturbation"] != "external_shift")
            ].copy()
            pert02["clean_auroc"] = [
                clean_auroc.get((d, m), float("nan"))
                for d, m in zip(pert02["dataset"], pert02["model"], strict=True)
            ]
            valid02 = pert02[pert02["clean_auroc"] > 0].copy()
            valid02["auroc_ratio"] = valid02["auroc"] / valid02["clean_auroc"]
            for (p_name, sev), grp02 in valid02.groupby(["perturbation", "severity"]):
                auroc_ratio_by_pert_sev[(str(p_name), int(sev))] = float(
                    grp02["auroc_ratio"].mean()
                )

        onset_rows: list[dict] = []
        for pert_name, p_grp in non_random.groupby("perturbation"):
            exp_ret = {
                int(sev): float(s_grp["ssim"].mean()) for sev, s_grp in p_grp.groupby("severity")
            }
            if any(k[0] == str(pert_name) for k in auroc_ratio_by_pert_sev):
                pred_ret = {
                    int(sev): auroc_ratio_by_pert_sev[(str(pert_name), int(sev))]
                    for sev in sorted(exp_ret)
                    if (str(pert_name), int(sev)) in auroc_ratio_by_pert_sev
                }
                ret_source = "auroc_ratio"
            else:
                pred_ret = {
                    int(sev): float(1.0 - s_grp["pred_flipped"].mean())
                    for sev, s_grp in p_grp.groupby("severity")
                }
                ret_source = "1_minus_flip_rate"

            for item in evaluate_explanation_vs_prediction_degradation(
                exp_ret, pred_ret, tolerances=tolerances
            ):
                onset_rows.append(
                    {
                        "perturbation": str(pert_name),
                        "tolerance": item["tolerance"],
                        "s_E": item["s_E"],
                        "s_P": item["s_P"],
                        "degrades_before_prediction": item["degrades_before_prediction"],
                        "prediction_retention_source": ret_source,
                    }
                )

        onset_df = pd.DataFrame(onset_rows)
        onset_df.to_csv(Path(metrics_dir) / "03_degradation_onsets.csv", index=False)
        (Path(metrics_dir) / "03_degradation_onsets.json").write_text(
            json.dumps(onset_rows, indent=2), encoding="utf-8"
        )

        fig2, ax = plt.subplots(figsize=(7.2, 4.5))
        by_sev = non_random.groupby("severity")[["ssim", "spearman", "pred_flipped"]].mean()
        ax.plot(by_sev.index, by_sev["ssim"], marker="o", label="Explanation SSIM")
        ax.plot(by_sev.index, by_sev["spearman"], marker="^", label="Explanation Spearman")
        ax.plot(
            by_sev.index,
            1.0 - by_sev["pred_flipped"],
            marker="s",
            linestyle="--",
            label="Prediction Retention (1 - Flip Rate)",
        )
        ax.axhline(
            default_tau,
            color="gray",
            linestyle=":",
            linewidth=1.2,
            label=f"Tolerance tau = {default_tau}",
        )
        ax.set_title("Explanation Consistency vs. Prediction Stability Across Severity")
        ax.set_xlabel("Perturbation Severity")
        ax.set_ylabel("Score / Retention")
        ax.set_ylim(0.0, 1.05)
        ax.grid(alpha=0.3)
        ax.legend()
        fig2.tight_layout()
        fig2.savefig(Path(figures_dir) / "03_explanation_vs_prediction_degradation.png", dpi=150)
        plt.close(fig2)

    logger.info("Saved Experiment 03 results to %s", agg_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
