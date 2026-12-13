"""Generate IEEE LaTeX tables from outputs/metrics/ and copy figures to paper/figures/."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

from src.utils.logging import get_logger, load_yaml, resolve_path

logger = get_logger("paper_assets")


def _latex_escape(text: str) -> str:
    return str(text).replace("_", r"\_")


def _write_table_baselines(metrics_dir: Path, tables_dir: Path) -> None:
    csv_path = metrics_dir / "01_baseline_training.csv"
    out_path = tables_dir / "table_baselines.tex"
    if not csv_path.exists():
        out_path.write_text("% Baseline metrics not yet generated.\n", encoding="utf-8")
        return

    df = pd.read_csv(csv_path)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Baseline Classification Performance (Generated from \texttt{01\_baseline\_training.csv}).}",
        r"\label{tab:baselines}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Dataset & Model & AUROC & Bal. Acc & F1 & ECE \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"{_latex_escape(row['dataset'])} & {_latex_escape(row['model'])} & "
            f"{float(row['test_auroc']):.3f} & {float(row['test_balanced_accuracy']):.3f} & "
            f"{float(row['test_f1']):.3f} & {float(row['test_ece']):.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_table_consistency(metrics_dir: Path, tables_dir: Path) -> None:
    csv_path = metrics_dir / "03_explanation_consistency.csv"
    out_path = tables_dir / "table_consistency.tex"
    if not csv_path.exists():
        out_path.write_text("% Consistency metrics not yet generated.\n", encoding="utf-8")
        return

    df = pd.read_csv(csv_path)
    grouped = (
        df.groupby("explainer")[
            ["ssim_mean", "spearman_mean", "topk_iou_mean", "cosine_mean", "pred_flipped_mean"]
        ]
        .mean()
        .reset_index()
    )
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Mean Explanation Consistency and Prediction Flip Rate Across All Corruptions (Generated from \texttt{03\_explanation\_consistency.csv}).}",
        r"\label{tab:consistency}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Explainer & SSIM $\uparrow$ & Spearman $\uparrow$ & Top-$k$ IoU $\uparrow$ & Cosine $\uparrow$ & Flip Rate $\downarrow$ \\",
        r"\midrule",
    ]
    for _, row in grouped.iterrows():
        lines.append(
            f"{_latex_escape(row['explainer'])} & "
            f"{float(row['ssim_mean']):.3f} & {float(row['spearman_mean']):.3f} & "
            f"{float(row['topk_iou_mean']):.3f} & {float(row['cosine_mean']):.3f} & "
            f"{float(row['pred_flipped_mean']):.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_table_faithfulness(metrics_dir: Path, tables_dir: Path) -> None:
    csv_path = metrics_dir / "04_faithfulness_tests.csv"
    out_path = tables_dir / "table_faithfulness.tex"
    if not csv_path.exists():
        out_path.write_text("% Faithfulness metrics not yet generated.\n", encoding="utf-8")
        return

    df = pd.read_csv(csv_path)
    cols = ["deletion_auc", "insertion_auc"]
    if "insertion_minus_deletion" in df.columns:
        cols.append("insertion_minus_deletion")
    cols.extend(["rand_check_ssim", "rand_check_spearman"])
    grouped = df.groupby("explainer")[cols].mean().reset_index()
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Faithfulness AUC, Faithfulness Gap ($\Delta_g = \text{InsAUC} - \text{DelAUC}$), and Model-Randomization Sanity Check (Generated from \texttt{04\_faithfulness\_tests.csv}).}",
        r"\label{tab:faithfulness}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Explainer & Del. AUC $\downarrow$ & Ins. AUC $\uparrow$ & $\Delta_g$ $\uparrow$ & Rand. SSIM & Rand. Spearman \\",
        r"\midrule",
    ]
    for _, row in grouped.iterrows():
        gap = (
            float(row["insertion_minus_deletion"])
            if "insertion_minus_deletion" in row
            else float(row["insertion_auc"]) - float(row["deletion_auc"])
        )
        lines.append(
            f"{_latex_escape(row['explainer'])} & "
            f"{float(row['deletion_auc']):.3f} & {float(row['insertion_auc']):.3f} & "
            f"{gap:.3f} & "
            f"{float(row['rand_check_ssim']):.3f} & {float(row['rand_check_spearman']):.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_table_degradation_onsets(metrics_dir: Path, tables_dir: Path) -> None:
    csv_path = metrics_dir / "03_degradation_onsets.csv"
    out_path = tables_dir / "table_degradation_onsets.tex"
    if not csv_path.exists():
        out_path.write_text("% Degradation onset metrics not yet generated.\n", encoding="utf-8")
        return

    df = pd.read_csv(csv_path)
    if df.empty:
        out_path.write_text("% Degradation onset table is empty.\n", encoding="utf-8")
        return

    def _fmt_onset(val: object) -> str:
        if pd.isna(val):
            return "---"
        return str(int(float(val)))

    perts = list(dict.fromkeys(df["perturbation"].astype(str)))
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Degradation Onsets $s_E$ (Explanation SSIM) and $s_P$ (Prediction Retention); a dash indicates tolerance was not crossed by severity 5.}",
        r"\label{tab:degradation_onsets}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r" & \multicolumn{2}{c}{$\tau = 0.9$} & \multicolumn{2}{c}{$\tau = 0.8$} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
        r"Family & $s_E$ & $s_P$ & $s_E$ & $s_P$ \\",
        r"\midrule",
    ]
    for pert in perts:
        sub = df[df["perturbation"] == pert]
        row_09 = sub[sub["tolerance"].round(2) == 0.9]
        row_08 = sub[sub["tolerance"].round(2) == 0.8]
        se_09 = _fmt_onset(row_09["s_E"].iloc[0]) if not row_09.empty else "---"
        sp_09 = _fmt_onset(row_09["s_P"].iloc[0]) if not row_09.empty else "---"
        se_08 = _fmt_onset(row_08["s_E"].iloc[0]) if not row_08.empty else "---"
        sp_08 = _fmt_onset(row_08["s_P"].iloc[0]) if not row_08.empty else "---"
        lines.append(f"{_latex_escape(pert)} & {se_09} & {sp_09} & {se_08} & {sp_08} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _write_table_ablations(metrics_dir: Path, tables_dir: Path) -> None:
    csv_path = metrics_dir / "05_ablations.csv"
    out_path = tables_dir / "table_ablations.tex"
    if not csv_path.exists():
        out_path.write_text("% Ablation metrics not yet generated.\n", encoding="utf-8")
        return

    df = pd.read_csv(csv_path)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ablation Study Summary Across Target Layers, Top-$k$, Models, and Robust Training (Generated from \texttt{05\_ablations.csv}).}",
        r"\label{tab:ablations}",
        r"\begin{tabular}{llcc}",
        r"\toprule",
        r"Ablation & Variant & SSIM $\uparrow$ & Top-$k$ IoU $\uparrow$ \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        lines.append(
            f"{_latex_escape(row['ablation_type'])} & {_latex_escape(row['variant'])} & "
            f"{float(row['ssim']):.3f} & {float(row['topk_iou']):.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate LaTeX paper tables and copy figures.")
    parser.add_argument("--config", default="configs/robustness.yaml")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    metrics_dir = resolve_path(cfg["paths"]["metrics_dir"])
    figures_dir = resolve_path(cfg["paths"]["figures_dir"])
    paper_figures_dir = resolve_path(cfg["paths"]["paper_figures_dir"])
    paper_tables_dir = resolve_path(cfg["paths"]["paper_tables_dir"])

    paper_figures_dir.mkdir(parents=True, exist_ok=True)
    paper_tables_dir.mkdir(parents=True, exist_ok=True)

    _write_table_baselines(metrics_dir, paper_tables_dir)
    _write_table_consistency(metrics_dir, paper_tables_dir)
    _write_table_faithfulness(metrics_dir, paper_tables_dir)
    _write_table_degradation_onsets(metrics_dir, paper_tables_dir)
    _write_table_ablations(metrics_dir, paper_tables_dir)

    copied = 0
    if figures_dir.exists():
        for png in sorted(figures_dir.glob("*.png")):
            shutil.copy2(png, paper_figures_dir / png.name)
            copied += 1

    logger.info(
        "Generated LaTeX tables in %s and copied %d figures to %s.",
        paper_tables_dir,
        copied,
        paper_figures_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
