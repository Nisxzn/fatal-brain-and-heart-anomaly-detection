# Phase 13.5: Grad-CAM & Background Shortcut Diagnostic Report

## 1. Overview
This diagnostic assesses whether the Phase 10-A unweighted heart image classifier relies on image background or borders to make predictions, rather than cardiac anatomy.

## 2. Results

| Image | Orig Prob | BG Mask Prob | Border Mask Prob | BG Overlap % | Content Overlap % | Conclusion |
|---|---|---|---|---|---|---|
| 1_FP_Normal | 0.9195 | 0.7930 | 0.8563 | 60.3% | 39.7% | Evidence of background shortcut |
| 2_FN_VSD_Like | 0.0649 | 0.0428 | 0.2072 | 69.1% | 30.9% | Evidence of background shortcut |
| 3_FN_ToF | 0.4096 | 0.0160 | 0.3145 | 47.5% | 52.5% | Evidence of background shortcut |
| 4_TP_Correct_CHD | 0.8591 | 0.6209 | 0.8824 | 68.0% | 32.0% | Evidence of background shortcut |
| 5_TN_Correct_Healthy | 0.0894 | 0.2123 | 0.4111 | 70.2% | 29.8% | Evidence of background shortcut |


## 3. Conclusions

**Significant evidence of background shortcutting was found.** The model relies heavily on non-cardiac regions for predictions in several cases.
**Next Steps:** This outcome strongly justifies the next step of cardiac-focused preprocessing (e.g., tight ROI cropping based on U-Net segmentation) before classification.
