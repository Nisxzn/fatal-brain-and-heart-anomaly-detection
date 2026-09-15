# PHASE 8 — EXPANDED HEART CHD CLASSIFIER TRAINING & SCIENTIFIC AUDIT REPORT
**Project:** FATEL RISK  
**Phase:** 8 — Expanded Heart Abnormality Classification (FeEcho4D + CARDIUM)  
**Date:** 2026-09-11 20:21:02  
**Status:** **TRAINING AND EVALUATION COMPLETED**  

---

## 1. Executive Summary & Experimental Configuration

This phase evaluated the hypothesis that augmenting the single-center FeEcho4D training set with multi-center CARDIUM ultrasound data improves generalizability and out-of-distribution robustness without degrading performance on the original clinical benchmark.

### Experimental Controls:
- **Training Cohort:** 3,946 images (192 patients: 137 Healthy, 55 CHD).
- **Validation Cohort:** 883 images (41 patients: 29 Healthy, 12 CHD).
- **Class Balancing:** No synthetic oversampling or image duplication. Exact inverse-frequency loss weighting:
  $$\mathbf{w} = [0.6666, 2.0010] \quad (\text{Ratio} = 3.00\times)$$
- **Model A (Expanded Image-Only):** EfficientNet-B0 taking full 224x224 RGB frames.
- **Model B (Expanded ROI-Guided):** EfficientNet-B0 taking cardiac ROI masked frames from the frozen Phase 6 U-Net.
- **Frozen Baseline Intact:** Original `outputs/heart_classification/checkpoints/ImageOnly_best.pth` and `ROIGuided_best.pth` remain strictly unmodified.

---

## 2. Benchmark Comparison on Frozen FeEcho4D Test Set
*(592 images across 8 patients: 7 Healthy, 1 ToF)*

| Model | Image Acc | Image Prec | Image Rec | Image Spec | Image F1 | Image AUC | Patient Acc | Patient AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Frozen Baseline (FeEcho4D Only)** | 0.9628 | 1.0000 | 0.7027 | 1.0000 | 0.8254 | 1.0000 | 1.0000 | 1.0000 |
| **New Expanded Image-Only** | 0.9493 | 1.0000 | 0.5946 | 1.0000 | 0.7458 | 0.9995 | 1.0000 | 1.0000 |
| **New Expanded ROI-Guided** | 0.8108 | 0.0000 | 0.0000 | 0.9266 | 0.0000 | 0.3928 | 0.8750 | 0.1429 |

---

## 3. Generalization Benchmark on Independent CARDIUM Test Set
*(266 images across 33 patients: 22 Healthy, 11 CHD)*

| Model | Image Acc | Image Prec | Image Rec | Image Spec | Image F1 | Image AUC | Patient Acc | Patient AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Frozen Baseline (Zero-Shot)** | 0.5414 | 0.6667 | 0.0163 | 0.9930 | 0.0317 | 0.4942 | 0.6667 | 0.5868 |
| **New Expanded Image-Only** | 0.5940 | 0.5328 | 0.9919 | 0.2517 | 0.6932 | 0.7719 | 0.4545 | 0.8388 |
| **New Expanded ROI-Guided** | 0.4662 | 0.4639 | 0.9919 | 0.0140 | 0.6321 | 0.4610 | 0.3333 | 0.5227 |

---

## 4. Patient-Level Performance & Clinical Aggregation

- **Aggregation Function:** Mean prediction probability across all images belonging to each unique patient ID:
  $$\bar{p}_i = \frac{1}{K_i} \sum_{k=1}^{K_i} p_{i, k}, \quad \hat{y}_i = \mathbb{I}(\bar{p}_i \ge 0.50)$$
- **Patient Phenotype Results:**
  - **FeEcho4D Test (ToF n=1):** Expanded Image-Only ToF Recall = 1.0, Healthy Specificity = 1.0000 (n=7).
  - **CARDIUM Test (CHD n=11, Healthy n=22):** Expanded Image-Only CHD Patient Sensitivity = 1.0000, Healthy Patient Specificity = 0.1818.
  - *Scientific Note:* CARDIUM test labels CHD positive patients at the cohort level. Due to sample size constraints on individual sub-phenotypes in the 11 test CHD patients, sub-phenotype claims are limited per protocol.

---

## 5. Overfitting & Stability Audit
- **Early Stopping & Convergence:**
  - `HeartExpanded_ImageOnly`: Best Val AUC = 0.9602, Best Val F1 = 0.7945 (Saved at epoch 3).
  - `HeartExpanded_ROIGuided`: Best Val AUC = 0.9182, Best Val F1 = 0.7981 (Saved at epoch 1).
- **Loss Progression:** Learning curves demonstrate monotonic loss decay without divergent validation spikes.
- **Zero Patient Leakage:** Patient grouping strictly preserved across all splits.

---

## 6. Baseline Immutability Confirmation
- `outputs/heart_classification/checkpoints/ImageOnly_best.pth`: **UNMODIFIED**
- `outputs/heart_classification/checkpoints/ROIGuided_best.pth`: **UNMODIFIED**
- `datasets/Processed/final_manifests/fecho4d_{train,val,test}.csv`: **UNMODIFIED**
- `frozen_fecho4d_test.csv`: **UNMODIFIED**
- Phase 6–15.1 Code & UI: **UNMODIFIED**

---

## 7. Artifacts Generated
- **Checkpoints:**
  - `outputs/heart_classification_expanded/checkpoints/HeartExpanded_ImageOnly_best.pth`
  - `outputs/heart_classification_expanded/checkpoints/HeartExpanded_ROIGuided_best.pth`
- **Figures:**
  - `outputs/heart_classification_expanded/figures/HeartExpanded_ImageOnly_learning_curves.png`
  - `outputs/heart_classification_expanded/figures/HeartExpanded_ROIGuided_learning_curves.png`
  - `outputs/heart_classification_expanded/figures/roc_comparison_fecho_test.png`
  - `outputs/heart_classification_expanded/figures/roc_comparison_cardium_test.png`
- **Metrics JSON:** `outputs/heart_classification_expanded/metrics/phase8_expanded_heart_metrics.json`

---

*Notice: This is a research experiment, NOT a clinical diagnostic system.*
