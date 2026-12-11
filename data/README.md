# Dataset Documentation (`data/README.md`)

All datasets used in **xai-medimg** are public, de-identified medical imaging benchmarks used strictly for academic research on explanation robustness. Raw datasets are **never committed** to version control.

> **Ethics & Clinical Disclaimer**: All datasets listed below are de-identified public research benchmarks. Nothing in this repository constitutes a medical device or clinical diagnostic tool. Do not deploy trained models or saliency maps for clinical decision-making.

---

## 1. HAM10000 (Primary Dermatology Dataset)
- **Official Source**: Tschandl et al., Harvard Dataverse (`doi:10.7910/DVN/DBW86T`) or Kaggle mirror (`kmader/skin-cancer-mnist-ham10000`).
- **License**: Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0).
- **Size**: 10,015 dermatoscopic RGB images across 7 diagnostic classes (`akiec`, `bcc`, `bkl`, `df`, `mel`, `nv`, `vasc`).
- **Labels Used**:
  - Task A (default): Binary — `mel` (melanoma, positive) vs all other classes.
  - Task B (config `task: multiclass`): 7-class classification.
- **Split Method**: Stratified 70/15/15 train/val/test split grouped strictly by `lesion_id` (`configs/dataset_ham10000.yaml`), preventing multiple images of the same lesion from straddling splits.
- **Known Limitations**: Strong class imbalance (`nv` dominates), predominantly light-skin populations from Austrian/Australian clinics, and potential artifacts (rulers, ink markings, vignetting).
- **Required Citation**:
  > Tschandl, P., Rosendahl, C., & Kittler, H. (2018). The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions. *Scientific Data*, 5, 180161.

---

## 2. NIH ChestX-ray14 (Secondary Chest X-Ray Dataset)
- **Official Source**: NIH Clinical Center (`https://nihcc.app.box.com/v/ChestXray-NIHCC`) or Kaggle mirror (`nih-chest-xrays/data` and `nih-chest-xrays/sample`).
- **License**: CC0 1.0 Universal (Public Domain Dedication) via NIH Clinical Center release.
- **Size**: ~112,120 frontal chest X-rays from 30,805 unique patients (plus ~5,606-image sample subset and configurable `max_samples` e.g. 20,000).
- **Labels Used**: Binary classification of a chosen target finding (default: `Effusion`, configurable in `configs/dataset_nih.yaml`) vs `"No Finding"`.
- **Split Method**: Official `train_val_list.txt` / `test_list.txt` split, with `train` vs `val` further divided strictly by `Patient ID` (zero patient overlap across splits).
- **Known Limitations**: Labels are **text-mined from radiology reports via NLP and contain documented label noise**. Consequently, experimental conclusions concern **explanation consistency under corruption**, not clinical diagnostic accuracy.
- **Required Citation**:
  > Wang, X., Peng, Y., Lu, L., Lu, Z., Bagheri, M., & Summers, R. M. (2017). ChestX-ray8: Hospital-scale chest X-ray database and benchmarks on weakly-supervised classification and localization of common thorax diseases. *IEEE CVPR*.

---

## 3. APTOS 2019 Blindness Detection (Tertiary Retina Dataset)
- **Official Source**: Kaggle Competition (`aptos2019-blindness-detection`, Asia Pacific Tele-Ophthalmology Society). Requires Kaggle login and accepting competition rules.
- **License**: Kaggle Competition Rules (non-commercial research / competition terms; verify current Kaggle terms before redistribution).
- **Size**: 3,662 labeled training fundus photographs graded 0–4 for diabetic retinopathy severity.
- **Labels Used**:
  - Default (`task: binary`): Referable diabetic retinopathy (`diagnosis >= 2`) vs non-referable (`< 2`).
  - Optional (`task: multiclass`): 5-class severity grading (0–4).
- **Split Method**: Since APTOS 2019 does **not** include patient IDs, near-duplicate images (e.g., multiple views or repeated acquisitions) are clustered via perceptual hashing (`imagehash.phash`, Hamming distance <= 4) before stratified 70/15/15 group splitting.
- **Known Limitations**: Absence of patient identifiers means left/right eye pairing from the same patient cannot be guaranteed beyond perceptual similarity; heterogeneous camera fields of view and lighting.
- **Required Citation**:
  > Karthik, M., Dane, S., & APTOS (2019). APTOS 2019 Blindness Detection. Kaggle.

---

## 4. External Distribution-Shift Datasets (Evaluation Only — Never Trained On)

### 4a. PH2 (Dermatology Shift)
- **Official Source**: ADDI / Hospital Pedro Hispano, Matosinhos, Portugal (`https://www.fc.up.pt/addi/ph2%20database.html`).
- **License**: Research-only non-commercial terms on the official PH2 portal.
- **Size**: 200 dermoscopic images (80 common nevi, 80 atypical nevi, 40 melanomas).
- **Labels Used**: Mapped to binary (`melanoma` -> 1, `atypical_nevus` / `common_nevus` -> 0).
- **Alternative (ISIC 2019 Non-HAM Subset)**: `src/data/splits.py` provides `exclude_ham10000_from_isic2019()` to filter out all HAM10000 image IDs before external evaluation.
- **Required Citation**:
  > Mendonça, T., Ferreira, P. M., Marques, J. S., Marcal, A. R. S., & Rozeira, J. (2013). PH2 — A dermoscopic image database for research and benchmarking. *IEEE EMBC*.

### 4b. Kermany Chest X-Ray Pneumonia (Chest X-Ray Shift)
- **Official Source**: Mendeley Data (`doi:10.17632/rscbjbr9sj.2`) or Kaggle mirror (`paultimothymooney/chest-xray-pneumonia`).
- **License**: CC BY 4.0.
- **Size**: 5,856 pediatric chest X-rays (624 in the `test/` split).
- **Labels Used**: Mapped via `configs/dataset_nih.yaml` (`NORMAL` -> 0, `PNEUMONIA` -> 1).
- **Known Limitations**: Pediatric cohort vs NIH adult cohort introduces strong demographic and acquisition shift.
- **Required Citation**:
  > Kermany, D. S., et al. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell*, 172(5), 1122–1131.

---

## 5. MedMNIST v2 (Fast / CI / Pipeline Verification Only)
- **Official Source**: `medmnist` Python package (`DermaMNIST`, `PneumoniaMNIST`, `RetinaMNIST`), auto-downloaded into `data/raw/medmnist/`.
- **License**: CC BY 4.0 / source dataset terms (DermaMNIST derives from HAM10000, PneumoniaMNIST from Kermany, RetinaMNIST from DeepDRiD).
- **Size**: 64x64 or 128x128 standardized benchmark subsets with official train/val/test splits.
- **Important Note**: **MedMNIST results are strictly for pipeline verification, unit tests, `--fast` CPU runs, CI, and default demo checkpoints.** They are **not** reported as the primary clinical/paper benchmark findings.
- **Required Citation**:
  > Yang, J., Shi, R., Wei, D., Liu, Z., Zhao, L., Ke, B., Pfister, H., & Ni, B. (2023). MedMNIST v2 — A large-scale lightweight benchmark for 2D and 3D biomedical image classification. *Scientific Data*, 10, 41.
