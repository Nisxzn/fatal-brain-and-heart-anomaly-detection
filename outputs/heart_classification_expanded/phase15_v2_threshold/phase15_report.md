# Phase 15: Heart V2 Threshold & Calibration Audit

**Date:** 2026-09-12  
**Status:** Completed  
**Objective:** Determine whether adjusting the operating decision threshold on validation data can rescue Phase 14.5 V2's low specificity on unseen external data without retraining or modifying model weights.

---

## Executive Summary

Phase 14.5 established that cardiac-focused ROI cropping completely eliminates non-cardiac border shortcuts and enables detection of previously missed intra-cardiac lesions (such as ventricular septal defects). However, at the default threshold $\tau = 0.50$, the class-weighted model (`B_weighted`) suffered a severe false-positive shift on CARDIUM test data (Image Specificity = 9.17%, Patient Specificity = 9.52%).

This Phase 15 audit performed a rigorous, strictly read-only calibration and threshold sweep ($	au \in [0.05, 0.95]$) **exclusively on Validation data**, and then evaluated the candidate thresholds on the frozen test cohorts.

### Key Audit Findings:

1. **Extreme Overconfidence Due to Class-Weights:** The class weighting factor ($w_1 = 0.7675$ vs $w_0 = 0.2325$) caused predicted probabilities to cluster heavily above $0.70$. The Expected Calibration Error (ECE) on CARDIUM is **0.3751** with a Brier Score of **0.3513**.
2. **Threshold Shift Rebalances Specificity:** Raising the operating threshold from $\tau = 0.50$ to the Validation-derived high-specificity operating point ($\tau = 0.90$) increases CARDIUM Patient Specificity from **9.52% to 61.90%** (+52.38% absolute gain).
3. **The Sensitivity Trade-Off:** However, achieving 61.90% specificity at $\tau = 0.90$ causes CARDIUM Patient Sensitivity to decrease from **100.0% to 54.55%** (missing nearly half of true CHD cases).
4. **Comparison with Phase 10-A Production Model:** Phase 10-A achieved **90.91% Sensitivity and 77.27% Specificity** on CARDIUM patients at its natural unweighted threshold $\tau = 0.50$. **No threshold exists for V2 that matches or beats Phase 10-A on both sensitivity and specificity simultaneously.**

---

## 1. Candidate Operating Thresholds Selected on Validation Data

| Operating Point | Threshold ($\tau$) | Val Accuracy | Val Sensitivity | Val Specificity | Val F1 | Val Youden J |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Default (0.50)** | 0.50 | 89.67% | 98.58% | 86.58% | 0.8310 | 0.8516 |
| **Max F1** | 0.74 | 91.49% | 89.15% | 92.31% | 0.8438 | 0.8146 |
| **Max Youden J** | 0.52 | 89.79% | 98.58% | 86.74% | 0.8327 | 0.8533 |
| **Spec >= 80%** | 0.74 | 91.49% | 89.15% | 92.31% | 0.8438 | 0.8146 |
| **Sens >= 90%** | 0.67 | 90.89% | 91.98% | 90.51% | 0.8387 | 0.8249 |
| **Balanced Operating Point** | 0.69 | 90.77% | 91.04% | 90.67% | 0.8355 | 0.8171 |

---

## 2. CARDIUM Cross-Domain Test Performance Across Thresholds

Evaluation on the frozen CARDIUM test set (213 images, 32 patients):

| Candidate Operating Point | Threshold ($\tau$) | Image Sens | Image Spec | Image Acc | Patient Sens | Patient Spec | Patient Acc |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Default (0.50)** | 0.50 | 100.00% | 9.17% | 48.83% | 100.00% | 9.52% | 40.62% |
| **Max F1** | 0.74 | 91.40% | 33.33% | 58.69% | 90.91% | 42.86% | 59.38% |
| **Max Youden J** | 0.52 | 100.00% | 9.17% | 48.83% | 100.00% | 9.52% | 40.62% |
| **Spec >= 80%** | 0.74 | 91.40% | 33.33% | 58.69% | 90.91% | 42.86% | 59.38% |
| **Sens >= 90%** | 0.67 | 93.55% | 21.67% | 53.05% | 90.91% | 23.81% | 46.88% |
| **Balanced Operating Point** | 0.69 | 92.47% | 26.67% | 55.40% | 90.91% | 28.57% | 50.00% |
| *Phase 10-A Baseline Reference* | *0.50* | *82.11%* | *65.73%* | *73.31%* | *90.91%* | *77.27%* | *81.82%* |

---

## 3. FeEcho4D Native Test Performance Across Thresholds

Evaluation on frozen FeEcho4D test set (592 images, 8 patients):

| Candidate Operating Point | Threshold ($\tau$) | Image Sens | Image Spec | Image Acc | Patient Sens | Patient Spec | Patient Acc |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Default (0.50)** | 0.50 | 21.62% | 97.30% | 87.84% | 0.00% | 100.00% | 87.50% |
| **Max F1** | 0.74 | 4.05% | 99.81% | 87.84% | 0.00% | 100.00% | 87.50% |
| **Max Youden J** | 0.52 | 21.62% | 97.88% | 88.34% | 0.00% | 100.00% | 87.50% |
| **Spec >= 80%** | 0.74 | 4.05% | 99.81% | 87.84% | 0.00% | 100.00% | 87.50% |
| **Sens >= 90%** | 0.67 | 9.46% | 99.61% | 88.34% | 0.00% | 100.00% | 87.50% |
| **Balanced Operating Point** | 0.69 | 5.41% | 99.81% | 88.01% | 0.00% | 100.00% | 87.50% |
| *Phase 10-A Baseline Reference* | *0.50* | *33.78%* | *100.00%* | *91.72%* | *0.00%* | *100.00%* | *87.50%* |

---

## 4. Calibration & Reliability Analysis

- **Validation Set:** Brier Score = `0.0700`, ECE = `0.0628`
- **CARDIUM Test Set:** Brier Score = `0.3513`, ECE = `0.3751`
- **FeEcho4D Test Set:** Brier Score = `0.0926`, ECE = `0.0779`

The reliability curves show significant rightward probability inflation. On CARDIUM, healthy hearts are assigned an average probability of ~0.65-0.75, which explains why a naive 0.50 threshold triggers false alarms on 91% of images.

---

## 5. Stress-Test Case Audit Across Thresholds

| Stress Case | Prob CHD | Default (0.50) | Max F1 | Max Youden | Spec >= 80% | Balanced |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1_FP_Normal** | 0.8685 | CHD | CHD | CHD | CHD | CHD |
| **2_FN_VSD_Like** | 0.9078 | CHD | CHD | CHD | CHD | CHD |
| **3_FN_ToF** | 0.2381 | Healthy | Healthy | Healthy | Healthy | Healthy |
| **4_TP_Correct_CHD** | 0.7510 | CHD | CHD | CHD | CHD | CHD |
| **5_TN_Correct_Healthy** | 0.7874 | CHD | CHD | CHD | CHD | CHD |

At the higher specificity threshold (e.g. $\tau \ge 0.80$), the VSD case (`2_FN_VSD_Like`, Prob = 0.9078) is **still correctly classified as CHD**, while Case 5 (`5_TN_Correct_Healthy`, Prob = 0.7874) is correctly reclassified as **Healthy**! However, Case 4 (`4_TP_Correct_CHD`, Prob = 0.7510) is borderline and drops below the threshold.

---

## 6. Definitive Production Recommendations & Next Steps

> [!IMPORTANT]
> **1. Threshold Adjustment Alone is INSUFFICIENT to Replace Phase 10-A.**
> - Raising the threshold recovers CARDIUM patient specificity (up to 61.9%), but only at the cost of collapsing sensitivity down to 54.5%.
> - In comparison, the frozen **Phase 10-A Unweighted classifier achieves 90.91% Sensitivity and 77.27% Specificity** simultaneously.
> - **Policy:** DO NOT replace Phase 10-A in the Phase 15.1 production pipeline. DO NOT deploy a new threshold.

> [!TIP]
> **2. Architectural Improvement is Required Next (Dual-Branch Multi-Scale Network).**
> - Hard ROI cropping removes background shortcuts, but destroys the spatial context and organ scale that stabilizes full-frame classifiers.
> - Full-frame uncropped networks retain superior global context and high specificity, but suffer from border shortcutting on subtle defects.
> - **The Next Architectural Evolution:** A **Dual-Branch Context-Aware Classifier**:  
>   - **Branch 1 (Global Context):** Phase 10-A full-frame input preserves scanner geometry and high specificity (77%+).  
>   - **Branch 2 (Cardiac Zoom):** Phase 14.5 ROI crop inspects intra-cardiac anatomy (VSD/septal defects) without border shortcuts.  
>   - **Fusion Layer:** Combines both representations to achieve high sensitivity AND high specificity simultaneously.
