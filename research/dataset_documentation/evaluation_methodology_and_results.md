# Cura Ensemble & Individual Model Evaluation Documentation

## 1. Dataset Source, Split, and Current Availability

- **Dataset Source:** `BahaaEldin0/NIH-Chest-Xray-14` (derived from NIH ChestX-ray14).
- **Split Artifact:** [split_documentation.json](../model_evaluation/split_documentation.json)
- **Patient-Disjoint Splits:**
  - **Validation Split (`valid`):** 200 images from 197 unique patients (70 `No Finding` normal images, 130 abnormal images). Used exclusively for threshold profile selection (`youden_j`, `f1_optimized`, `validated_screening`) and calibration fitting (`temperature`, `platt`).
  - **Held-Out Test Split (`test`):** 200 images from 198 unique patients (`offset >= 400`, 70 `No Finding` normal images, 130 abnormal images). Never used for model training or threshold tuning.
  - **Patient Overlap:** `0` shared patient IDs between validation and held-out test splits.
- **Current Local Availability:** The image cache directory (`backend/research_cache/`) is **not present locally** in this workspace. Existing quantitative artifacts in [research/model_evaluation/](../model_evaluation/) were preserved untouched, and no dataset was silently downloaded.

## 2. Evaluation Methodology

- **Task Type:** 14-class multi-label thoracic finding classification (not single-label multi-class).
- **Label Order (fixed to `backend/models/cura/config.json`):**
  `Atelectasis`, `Cardiomegaly`, `Effusion`, `Infiltration`, `Mass`, `Nodule`, `Pneumonia`, `Pleural_Thickening`, `Pneumothorax`, `Consolidation`, `Edema`, `Emphysema`, `Fibrosis`, `Hernia`.
- **Preprocessing:** RGB conversion, `cv2.resize(..., (224, 224), INTER_LINEAR)`, scaling by `/ 255.0`, and normalization (`mean=[0.4967, 0.4967, 0.4967]`, `std=[0.2478, 0.2478, 0.2478]`).
- **Ensemble Rule:** Raw logits from `densenet121`, `densenet169`, and `convnext_tiny` are converted via `torch.sigmoid(logits)` and combined by **probability-space simple averaging**. Outputs are uncalibrated model scores, not calibrated clinical probabilities.
- **Multilabel Metrics (`backend/scripts/evaluate_ensemble.py`):**
  - **Per-Class:** 2×2 confusion matrix `[[TN, FP], [FN, TP]]`, precision, recall (sensitivity), specificity, F1-score, ROC-AUC (AUROC), and PR-AUC.
  - **Macro Metrics:** Unweighted mean across classes. For `macro_precision`, undefined `0/0` precision (`TP + FP == 0`) is treated as `0.0` (consistent with `macro_f1`); `macro_precision_defined_only` is also reported over classes with `(TP + FP) > 0`.
  - **Micro Metrics:** Aggregated over all `N × 14` `(image, disease)` predictions (`total_TP`, `total_FP`, `total_TN`, `total_FN`) to compute `micro_precision`, `micro_recall`, `micro_f1`, and `micro_confusion_matrix`.

## 3. Existing Held-Out Test Results (`n = 200`)

Source: [heldout_test_metrics.json](../model_evaluation/heldout_test_metrics.json) and [heldout_test_comparison.csv](../model_evaluation/heldout_test_comparison.csv).

### 3.1 Individual Models vs. Ensemble (Official Thresholds)

| Model | Macro ROC-AUC | Macro PR-AUC | Mean Sensitivity (Recall) | Mean Specificity | Abnormal Detection Rate (n=130) | Normal Specificity (n=70) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `densenet121` | 0.8508 | 0.4134 | 0.3972 | 0.9320 | 0.7231 | 0.6857 |
| `densenet169` | 0.8756 | 0.4395 | 0.4914 | 0.9312 | 0.7846 | 0.5857 |
| `convnext_tiny` | 0.8527 | 0.4612 | 0.4160 | 0.9387 | 0.7462 | 0.6857 |
| **Ensemble (Simple Average)** | **0.8728** | **0.4509** | **0.3963** | **0.9419** | **0.7154** | **0.6857** |

### 3.2 Ensemble Macro & Micro Multilabel Aggregates Across Profiles

Derived directly from the 14-class confusion counts in `heldout_test_metrics.json` (total `N × 14 = 2,800` binary decisions per profile):

| Profile | Macro Precision (`zero_div=0`) | Macro Recall | Macro F1 | Micro Precision | Micro Recall | Micro F1 | Totals (`TP / FP / TN / FN`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `official` | 0.3305 | 0.3963 | 0.3404 | 0.4146 | 0.5204 | 0.4615 | `102 / 144 / 2460 / 94` |
| `youden_j` | 0.2469 | 0.5502 | 0.3201 | 0.2888 | 0.6735 | 0.4043 | `132 / 325 / 2279 / 64` |
| `f1_optimized` | 0.3334 | 0.3929 | 0.3535 | 0.4522 | 0.5306 | 0.4883 | `104 / 126 / 2478 / 92` |
| `validated_screening` | 0.2615 | 0.5431 | 0.3280 | 0.2924 | 0.6684 | 0.4068 | `131 / 317 / 2287 / 65` |

## 4. Limitations & Re-Evaluation Command

1. **Missing Per-Class Individual-Model Breakdown in Legacy Artifact:** The previously generated `heldout_test_metrics.json` recorded only overall summary metrics for `densenet121`, `densenet169`, and `convnext_tiny`, not their per-class `TP/FP/TN/FN`, precision, recall, F1, or AUROC. Because `backend/research_cache/` is not currently stored locally, those per-class individual-model tables cannot be recalculated offline without the cached images.
2. **Small Subset & Rare Class Support:** Each split contains 200 images; rare findings (`Hernia` n=1, `Cardiomegaly` n=4, `Fibrosis` n=5, `Pneumonia` n=5, `Pleural_Thickening` n=5 in test) have high metric variance.
3. **Dataset Label Noise & Single-Source Scope:** NIH ChestX-ray14 labels are automatically extracted from radiology text reports and do not represent gold-standard clinical ground truth across external hospital populations.

To regenerate complete per-class individual-model + ensemble JSON/CSV outputs when dataset access or a local cache is available:

```bash
cd backend
python scripts/evaluate_ensemble.py
# Or offline if backend/research_cache/ is populated:
python scripts/evaluate_ensemble.py --local-only
```
