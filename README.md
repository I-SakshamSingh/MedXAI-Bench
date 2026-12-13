# xai-medimg: Explainable and Robust Medical Image Classification

> **Medical-Use Disclaimer:** **Research prototype. Not for clinical use.** Models, predictions, and saliency maps produced by this repository are strictly for academic research on explanation robustness and must not be used for medical diagnosis or clinical decision-making.

**Research Question:** *Do Grad-CAM, Grad-CAM++, SHAP, and Integrated Gradients explanations stay consistent when medical images are corrupted by noise, JPEG compression, blur, or distribution shift? Does the explanation degrade before the prediction does?*

---

## Architecture Overview

```mermaid
flowchart LR
    CFG["YAML Configs (configs/*.yaml)"] --> DATA["Data Registry & Leakage-Free Splits (src/data/)"]
    DATA --> TRAIN["Model Factory & Training (src/models/)"]
    TRAIN --> CKPT["Checkpoints (outputs/checkpoints/)"]
    CKPT --> EXP["Experiments 01-05 (experiments/)"]
    PERT["Deterministic Perturbations Sev 1-5 (src/perturbations/)"] --> EXP
    XAI["Explainers: Grad-CAM / ++ / SHAP / IG / Random (src/explainers/)"] --> EXP
    METRICS["Metrics: SSIM, Spearman, IoU, ECE, Del/Ins AUC (src/metrics/)"] --> EXP
    EXP --> OUT["Metrics CSV/JSON & Figures (outputs/)"]
    OUT --> PAPER["IEEE LaTeX Paper Assets (scripts/generate_paper_assets.py)"]
    CKPT --> API["FastAPI Backend (app/backend/)"]
    OUT --> API
    API --> UI["React + Vite + Tailwind UI (app/frontend/)"]
```

---

## Setup

### Prerequisites
- Python `>=3.10` and `uv` (or `pip`)
- Node.js `>=20` and `npm` (for the React frontend)
- Docker & Docker Compose (optional, for containerized deployment)

### Local Environment
```bash
# 1. Create virtualenv and install Python dependencies
make setup

# 2. Install frontend dependencies
cd app/frontend && npm install && cd ../..
```

---

## Datasets & Leakage-Free Splits

All dataset sources, licenses, label mappings, split strategies, limitations, and citations are documented in [`data/README.md`](data/README.md). Raw data is **never** committed to git.

1. **MedMNIST v2 (`dermamnist`, `pneumoniamnist`, `retinamnist`)** — Auto-downloaded via `medmnist` for `--fast` CPU verification, CI, unit tests, and default web demo checkpoints. **Not reported as clinical paper results.**
   ```bash
   make data
   ```
2. **HAM10000 (Primary Dermatology)** — Split strictly by `lesion_id` (70/15/15 stratified) so multiple images of one lesion never straddle splits. External shift set: **PH2** or non-HAM10000 **ISIC 2019** subset.
   ```bash
   .venv/bin/python scripts/download_data.py ham10000
   .venv/bin/python scripts/download_data.py ph2
   .venv/bin/python scripts/make_splits.py --dataset ham10000 --check
   ```
3. **NIH ChestX-ray14 (Secondary Chest X-Ray)** — Split strictly by `Patient ID` using official `train_val_list.txt` / `test_list.txt`. Labels are text-mined and noisy; conclusions measure explanation consistency rather than clinical accuracy. Optional external shift set: **Kermany Pneumonia**.
   ```bash
   .venv/bin/python scripts/download_data.py nih --sample   # or full release
   .venv/bin/python scripts/download_data.py kermany
   .venv/bin/python scripts/make_splits.py --dataset nih --check
   ```
4. **APTOS 2019 (Tertiary Retina)** — Requires Kaggle account + competition rules acceptance. Deduplicated via perceptual hashing (`imagehash.phash`, Hamming distance <= 4) before stratified splitting due to missing patient IDs.
   ```bash
   .venv/bin/python scripts/download_data.py aptos
   .venv/bin/python scripts/make_splits.py --dataset aptos --check
   ```

---

## Reproducing Experiments

### Fast Pipeline Verification (MedMNIST on CPU)
```bash
make train       # 01_train_baselines.py --fast (2 epochs, 3 MedMNIST subsets x 3 models)
make eval        # 02_eval_under_perturbation.py --fast
make robustness  # 03_explanation_consistency.py --fast (with 95% bootstrap CIs)
make explain     # 04_faithfulness_tests.py --fast && 05_ablations.py --fast
make paper       # Generate LaTeX tables + copy figures to paper/
```

### Full Clinical Benchmark Run (GPU Recommended)
After downloading and splitting HAM10000, NIH ChestX-ray14, APTOS 2019, and external shift sets:
```bash
make train FAST=""
make eval FAST=""
make robustness FAST=""
make explain FAST=""
make paper
```

---

## Verification Results (`--fast` MedMNIST Run)

> **Important Note:** The numbers below come directly from the real `--fast` CPU verification outputs in `outputs/metrics/` on **MedMNIST v2** (`64x64` resized to `224x224`, 2 training epochs, subsampled evaluation). They verify end-to-end pipeline functionality and are **not** clinical findings.

### 1. Baseline Classification (`outputs/metrics/01_baseline_training.csv`)
| Dataset | Model | Test AUROC | Balanced Acc | F1 | ECE |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `dermamnist` | `resnet50` | 0.775 | 0.569 | 0.317 | 0.241 |
| `dermamnist` | `densenet121` | 0.533 | 0.487 | 0.000 | 0.115 |
| `dermamnist` | `vit_small` | 0.719 | 0.537 | 0.302 | 0.724 |
| `pneumoniamnist` | `resnet50` | 0.530 | 0.495 | 0.733 | 0.061 |
| `pneumoniamnist` | `densenet121` | 0.820 | 0.517 | 0.747 | 0.181 |
| `pneumoniamnist` | `vit_small` | 0.915 | 0.544 | 0.161 | 0.399 |
| `retinamnist` | `resnet50` | 0.641 | 0.514 | 0.120 | 0.030 |
| `retinamnist` | `densenet121` | 0.773 | 0.672 | 0.559 | 0.090 |
| `retinamnist` | `vit_small` | 0.832 | 0.544 | 0.163 | 0.267 |

### 2. Explanation Consistency & Faithfulness Summary (`03_explanation_consistency.csv`, `04_faithfulness_tests.csv`)
| Explainer | Mean SSIM ↑ | Mean Spearman ↑ | Mean Top-k IoU ↑ | Mean Cosine ↑ | Del. AUC ↓ | Ins. AUC ↑ | $\Delta_g$ ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `gradcam_pp` | 0.620 | 0.543 | 0.284 | 0.766 | 0.629 | 0.644 | 0.015 |
| `gradcam` | 0.526 | 0.508 | 0.275 | 0.772 | 0.605 | 0.648 | 0.043 |
| `shap` | 0.521 | 0.590 | 0.280 | 0.670 | 0.552 | 0.565 | 0.013 |
| `integrated_gradients` | 0.467 | 0.368 | 0.203 | 0.637 | 0.548 | 0.555 | 0.007 |
| `random` | 0.006 | 0.000 | 0.053 | 0.750 | 0.547 | 0.550 | 0.003 |

---

## Technical Requirements & Protocol Specification

Aligned with the MedXAI-Bench paper (*"MedXAI-Bench: Benchmarking the Robustness of Post-Hoc Explanations for Medical Image Classification under Image Corruption"*):

### Functional Requirements
1. **Leakage-free splits**: Strict group splitting by `lesion_id` (HAM10000), `Patient ID` (NIH ChestX-ray14), and perceptual-hash deduplication (`imagehash.phash`, Hamming distance ≤ 4 on APTOS 2019), plus external shift sets (PH2 / non-HAM10000 ISIC 2019, Kermany).
2. **Deterministic perturbations at severities 1–5**: Primary families (`gaussian_noise`, `jpeg_compression`, `gaussian_blur`) plus extended scanner/acquisition corruptions (`speckle_noise`, `poisson_noise`, `contrast_brightness`, `color_stain_shift`) at `224×224` float `[0, 1]`.
3. **Explainers with random control**: Grad-CAM, Grad-CAM++, SHAP, Integrated Gradients, and a random-map control.
4. **Metrics & degradation-onset rule**:
   - *Consistency*: Primary (`SSIM`, `Spearman`), secondary (`top-k IoU` read against random control), diagnostic (`cosine`).
   - *Degradation onsets*: $R_P(s) = \text{AUROC}(s)/\text{AUROC}(0)$, $R_E(s) = M(s)$, and onsets $s_E = \min\{s : R_E(s) < \tau\}$, $s_P = \min\{s : R_P(s) < \tau\}$ for $\tau \in \{0.9, 0.8\}$ (`outputs/metrics/03_degradation_onsets.csv`).
   - *Faithfulness, sanity & correctness*: Deletion/Insertion AUC with faithfulness gap $\Delta_g = \text{InsAUC} - \text{DelAUC}$, scale-invariant explanation infidelity, model-randomization sanity check with explicit flagging (`rand_check_flagged`), and pointing-game / mask-overlap helpers (`compute_localization_correctness`) for clinical datasets with lesion segmentation masks.
5. **Bootstrap confidence intervals**: 95% percentile bootstrap CIs (`100` resamples in `--fast`, `500` in full protocol) across consistency and faithfulness runs.
6. **Ablations & interactive serving**: Target layer, top-$k$, architecture, explainer, and robust training (`05_ablations.py`), plus FastAPI + React inspection UI.

### Verification Run vs. Full Clinical Protocol (`configs/robustness.yaml`)
| Parameter | `--fast` Verification | Full Clinical Protocol |
| :--- | :--- | :--- |
| Datasets | MedMNIST v2 (`64×64 → 224×224`) | HAM10000, NIH ChestX-ray14, APTOS 2019 + external shift |
| Training | 2 epochs, 1 seed (`42`), CPU | Up to 20 epochs (early stopping patience 5), multi-seed (`[42, 123, 456]`), GPU |
| SHAP background / samples | `2 / 4` | `8 / 16` |
| Integrated Gradients steps | `4` | `24` |
| Faithfulness / Infidelity steps | `4` / `4` | `10` / `16` |
| Bootstrap resamples | `100` | `500` (95% CI) |
| Evaluation sample cap | `2` (XAI) / `24` (perf) | Full test set (`null`) |

### Non-Functional Requirements
- Configuration-driven reproducibility (`configs/*.yaml`), CPU-only `--fast` verification mode, automated `pytest` + `ruff` lint/format checks, Docker Compose deployment, and explicit non-clinical research-only labeling.

### Generated Figures (`outputs/figures/`)
- `outputs/figures/02_performance_vs_severity.png` — Model AUROC and flip rate across severities 1–5
- `outputs/figures/03_consistency_vs_severity.png` — SSIM & top-k IoU degradation with 95% bootstrap CIs
- `outputs/figures/03_explanation_vs_prediction_degradation.png` — Explanation consistency vs. prediction retention
- `outputs/figures/04_faithfulness_comparison.png` — Deletion vs. Insertion AUC per explainer
- `outputs/figures/05_ablations.png` — Target layer, top-k, model, explainer, and robust-training ablations

---

## Web Demo & Docker

### Run Locally
```bash
# Terminal 1: FastAPI backend (http://localhost:8000)
make app

# Terminal 2: React + Vite frontend (http://localhost:5173)
make frontend
```
API endpoints: `GET /health`, `GET /models`, `GET /datasets`, `GET /perturbations`, `GET /explainers`, `GET /results`, `GET /sample-image`, `POST /predict`, `POST /explain`, `POST /perturb-compare`.

### Run with Docker Compose
```bash
make docker-up
# Frontend: http://localhost:3000 | Backend API: http://localhost:8000/docs
```

---

## Testing & Code Quality

```bash
make lint   # ruff check & ruff format --check
make test   # pytest suite covering splits/leakage, perturbations, explainers, metrics, models, and FastAPI endpoints
```

---

## Limitations

1. **Verification vs. Clinical Data**: Included checkpoints and numbers in `outputs/` are from MedMNIST v2 (`--fast` CPU verification). Full clinical conclusions require downloading HAM10000, NIH ChestX-ray14, APTOS 2019, PH2/ISIC 2019, and Kermany and running full-epoch GPU training.
2. **Dataset Constraints**: NIH ChestX-ray14 uses noisy text-mined labels; APTOS 2019 lacks patient IDs and relies on perceptual-hash deduplication.
3. **Compute Trade-offs**: Fast-mode SHAP and Integrated Gradients use reduced sample/step budgets (`configs/robustness.yaml`).
4. **Non-Clinical Prototype**: Outputs have not been clinically validated and must never guide patient care.
