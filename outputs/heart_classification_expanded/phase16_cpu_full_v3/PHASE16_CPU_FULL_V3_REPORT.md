# PHASE 16.5 CPU FULL TRAINING COMPLETE

## 1. Overview
This report details the execution and results of the full V3 Dual-Branch architecture trained on CPU. This ensures the highest level of scientific integrity matching the intended GPU experiment.

**Best Model**: V3_Unweighted
**Validation Threshold**: 0.3510

## 2. Validation Metrics
- Validation AUC (Image): 0.9749

## 3. FeEcho4D Test
- Image AUC: 1.0000
- Patient AUC: 1.0000
- Patient Specificity: 1.0000
- Patient Sensitivity: 0.0000

## 4. CARDIUM Test
- Image AUC: 0.8331
- Patient AUC: 0.8678
- Patient Specificity: 0.7273
- Patient Sensitivity: 0.9091

## 5. Ablation Results (CARDIUM Patient AUC)
- Full Dual-Branch: 0.8678
- Global-Only: 0.8554
- ROI-Only: 0.6818

## 6. External Stress Test (Probabilities)
- 1_FP_Normal: 0.9430
- 2_FN_VSD_Like: 0.6013
- 3_FN_ToF: 0.3002
- 4_TP_Correct_CHD: 0.9417
- 5_TN_Correct_Healthy: 0.0881

## 7. Production Recommendation
RECOMMENDATION: **Phase 10-A** remains the production model. V3 did not meaningfully outperform without degradation in key safety metrics (specificity/robustness).
