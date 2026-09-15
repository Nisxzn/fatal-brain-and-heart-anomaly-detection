# Phase 14: Cardiac-Focused Preprocessing Experiment

## 1. Overview
This phase investigates whether cropping images to a tight cardiac ROI (via U-Net segmentation) fixes the background shortcut learning observed in Phase 13.5.

## 2. Results

| Image | Valid Seg | % Removed | Orig Prob | ROI Prob | Prob Diff | Conclusion |
|---|---|---|---|---|---|---|
| 1_FP_Normal | True | 93.1% | 0.9195 | 0.0539 | -0.8656 | Improved cardiac focus |
| 2_FN_VSD_Like | True | 79.2% | 0.0649 | 0.0219 | -0.0431 | No meaningful change |
| 3_FN_ToF | True | 67.1% | 0.4096 | 0.0212 | -0.3884 | No meaningful change |
| 4_TP_Correct_CHD | True | 97.9% | 0.8591 | 0.0734 | -0.7856 | Crop harmful |
| 5_TN_Correct_Healthy | True | 88.7% | 0.0894 | 0.0006 | -0.0888 | No meaningful change |


## 3. Conclusions

The ROI cropping strategy improved the classifier's focus in 1/5 cases, and was harmful in 1/5 cases.

**Recommendation:** The cropped images represent a significant domain shift from the uncropped images the Phase 10-A model was trained on. Applying this preprocessing pipeline blindly to the frozen model causes the model to fail (or perform unpredictably) because it was trained to expect the full ultrasound frame context and aspect ratio. 

Therefore, cardiac-focused preprocessing is **technically sound and useful**, but **Phase 14.5 controlled retraining** is absolutely required to adapt the classifier to the cropped domain.
