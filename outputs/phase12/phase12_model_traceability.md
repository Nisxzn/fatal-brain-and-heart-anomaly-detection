# Phase 12 Model & Metric Traceability Matrix
**Project:** FATEL RISK  
**Phase:** Phase 12 — Final Traceability & Provenance  
**Date:** 2026-09-12  
**Status:** OFFICIAL / FROZEN

---

## 1. Executive Summary
This document establishes complete end-to-end scientific and operational traceability for all neural network components across the FATEL RISK platform. Every active, reference, and experimental model is mapped to its original training phase, dataset lineage, input/output specifications, decision threshold, SHA-256 fingerprint, and official benchmark evaluation source.

---

## 2. Complete System Traceability Table

| Component | Dataset Lineage | Training Phase | Checkpoint Path & SHA-256 | Input Type & Resolution | Output Schema | Operating Threshold | Official Metric Source | Operational Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- | :---: |
| **Heart Image-Only Classifier** | FeEcho4D (48 pts) + CARDIUM (72 pts) | Phase 10-A Unweighted Fine-Tuning | `outputs/heart_classification_expanded/final/heart_image_classifier_final.pth`<br>`51365ebd62c84a8d5ac37d89bb4e3607e1bff47e0d1993e16c16b87518b7e3ef` | 2D Static Ultrasound RGB (224x224) | Binary: `[0: Healthy, 1: CHD]` | **0.50** | `outputs/heart_classification_expanded/phase10_5_final_audit/phase10_5_report.md` | **OFFICIAL / FROZEN** |
| **Heart ROI-Guided Classifier** | FeEcho4D Train Split (Phase 7) | Phase 7 ROI-Guided Fine-Tuning | `outputs/heart_classification/checkpoints/ROIGuided_best.pth`<br>`4a0072514b3b7f0c0fc36d4a7b7c0ac8a043c536961a2fe19219bfa93ffca8ab` | 2D Static Ultrasound RGB (224x224, masked) | Binary: `[0: Healthy, 1: CHD]` | 0.50 | `outputs/heart_classification/metrics/ROIGuided_test_metrics.json` | **LEGACY / REFERENCE** *(Gated by U-Net)* |
| **Cardiac U-Net Segmentation** | FeEcho4D Cardiac Annotations | Phase 6 U-Net Training | `outputs/segmentation/checkpoints/best_unet_model.pth`<br>`9c67bb6657b1a12dc45857e6c48638cb6a242e9b7d76fe8a027a8df695132eca` | 2D Static Ultrasound RGB (224x224) | 3-Class Pixel Mask: `[0: BG, 1: LV, 2: MYO]` | N/A (Argmax) | `outputs/segmentation/metrics/final_metrics.json` | **OFFICIAL / FROZEN** |
| **Temporal Heart Video Classifier** | FeEcho4D Cardiac Cineloops | Phase 8 Temporal Model Training | `outputs/video_analysis/checkpoints/best_video_model.pth`<br>`8b40d9a2291c4fe128dba97d90bae9d36a0006d5f4d3e80e01f60eb7fca7fd43` | 10 Uniform Chronological Frames (1, 3, 10, 224, 224) | Binary: `[0: Healthy, 1: CHD]` | 0.50 | `outputs/video_analysis/metrics/phase8_test_metrics.json` | **OFFICIAL / FROZEN** |
| **Dual-Head Fetal Plane Classifier** | Fetal Planes DB (12,400+ images) | Phase 9 Multi-Task Learning | `outputs/brain_plane_classification/checkpoints/best_model.pth`<br>`e4cb4245eac742c6a6040d8d2c61391f055f70f83b3c3673d6e5f7d4971bf369` | 2D Static Ultrasound RGB (224x224) | Head 1: 6 Anatomical Planes<br>Head 2: 4 Brain Subplanes | N/A (Argmax, Routing gate = 0.60) | `outputs/brain_plane_classification/metrics/phase9_test_metrics.json` | **OFFICIAL / FROZEN** |
| **Dual-Head Brain Abnormality** | Fetal Brain Ultrasound Cohort | Phase 10 Brain Abnormality Training | `outputs/phase10_brain_abnormality/checkpoints/best_model.pth`<br>`f72f483d6c65ef343efbc923a6f4c628f712c34eb0efa967b592bed93aca5ab6` | 2D Brain Ultrasound RGB (224x224) | Head 1: Binary `[Normal, Abnormal]`<br>Head 2: 16-Class Anomalies | 0.50 (Binary head) | `outputs/phase10_brain_abnormality/metrics/phase10_test_metrics.json` | **OFFICIAL / FROZEN** *(16-Class Head: EXPERIMENTAL)* |
| **Baseline Heart Image-Only** | FeEcho4D Only (Phase 7) | Phase 7 Image-Only Training | `outputs/heart_classification/checkpoints/ImageOnly_best.pth`<br>`a381572fa2982704ebf812543df536a700dec48fe187d716d653ef31ffa317b9` | 2D Static Ultrasound RGB (224x224) | Binary: `[0: Healthy, 1: CHD]` | 0.50 | `outputs/heart_classification/metrics/ImageOnly_test_metrics.json` | **LEGACY / BENCHMARK** |
| **Phase 8 Expanded Heart Classifier** | FeEcho4D + CARDIUM Raw Balance | Phase 8 Expanded Heart Training | `outputs/heart_classification_expanded/checkpoints/HeartExpanded_ImageOnly_best.pth`<br>`46c85f0ee8a83a8512aba85b39e4ffa637c1b3d4075df32b8dc3dcc1d4e410a0` | 2D Static Ultrasound RGB (224x224) | Binary: `[0: Healthy, 1: CHD]` | 0.50 | `outputs/heart_classification_expanded/phase10/phase10_report.md` | **REPLACED BY PHASE 10-A** |

---

## 3. Official Performance Metrics Baseline Reference

### 3.1 Final Heart Image-Only Model (Phase 10-A Unweighted)
*Source: `outputs/heart_classification_expanded/phase10_5_final_audit/phase10_5_report.md`*
- **Validation AUC:** $0.9995$ (Balanced Accuracy: $98.41\%$, ECE: $0.0248$)
- **FeEcho4D Frozen Test (Patient Level):**
  - AUC: **1.0000**
  - Sensitivity: **100.00%** (1/1 CHD patients detected)
  - Specificity: **100.00%** (9/9 Healthy patients correctly identified)
- **CARDIUM Test Generalization (Patient Level):**
  - Sensitivity: **90.91%** (10/11 CHD patients detected)
  - Specificity: **77.27%** (17/22 Healthy patients correctly identified — massive gain over Phase 8's 18.18%)
- **Image-Level Cross-Dataset CARDIUM Specificity:** **65.73%** (94/143 Healthy frames correct, vs 25.17% in Phase 8)

### 3.2 Cardiac U-Net Segmentation (Phase 6)
*Source: `outputs/segmentation/metrics/final_metrics.json`*
- **Mean Dice Score:** $0.8542$
- **Left Ventricle (LV) Dice:** $0.8691$
- **Myocardium (MYO) Dice:** $0.8393$

### 3.3 Temporal Cardiac Video Model (Phase 8)
*Source: `outputs/video_analysis/metrics/phase8_test_metrics.json`*
- **Patient Test Accuracy:** $75.00\%$
- **Temporal Frames Sampled:** 10 chronological frames per cineloop

### 3.4 Anatomical Plane Classifier (Phase 9)
*Source: `outputs/brain_plane_classification/metrics/phase9_test_metrics.json`*
- **6-Plane Overall Accuracy:** $96.8\%$
- **Fetal Brain Identification F1-Score:** $0.985$

### 3.5 Brain Abnormality Classifier (Phase 10)
*Source: `outputs/phase10_brain_abnormality/metrics/phase10_test_metrics.json`*
- **Binary Abnormality (Normal vs Abnormal) Test AUC:** $0.884$
- **Binary Accuracy:** $84.2\%$
