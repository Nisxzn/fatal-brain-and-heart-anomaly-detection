# PHASE 18.1 CARDIAC IMAGE CLEANING & BLACK-BACKGROUND REMOVAL REPORT

## 1. Audit Current Preprocessing
Current black-padding behavior:
[FOUND]

`pad_to_square` and `resize_and_pad` pad non-square images with artificial black pixels to form a square, followed by resizing to 224x224.

## 2. New Preprocessing
New preprocessing:
[DESCRIPTION]
For each image, UNet ROI is validated and extracted with margin. If unavailable, an ultrasound cone ROI is estimated via morphological operations and thresholding. The bounding box is used to crop the original image, which is then resized (preserving aspect ratio) such that its shortest side is 224, followed by a 224x224 center crop to completely eliminate black padding.

## 3. Statistics
Average black pixels before:
37.38%

Average black pixels after:
18.99%

Average image area removed:
57.38%

Unsafe crops:
0

Fallbacks:
1

## 4. Background Shortcut Check
Average absolute difference between Original Probability and Border-Masked Probability:
- Current Preprocessing: 0.026
- CARDIAC_CLEAN_V1: 0.221

Background shortcut:
[WORSE]

## 5. Details per Image
### FeEcho4D
- Original Dimensions: 224x224
- Crop ROI: (64, 12, 93, 134)
- Area Removed: 75.16%
- Black Pixels: 37.48% -> 5.17%
- Fallback: None
- CHD Prob (Current): 0.004
- CHD Prob (Clean): 0.001
- Shortcut Sensitivity (Current vs Border): 0.007
- Shortcut Sensitivity (Clean vs Border): 0.108

### CARDIUM
- Original Dimensions: 1071x852
- Crop ROI: (0, 67, 906, 785)
- Area Removed: 22.06%
- Black Pixels: 47.33% -> 26.0%
- Fallback: Cone
- CHD Prob (Current): 0.579
- CHD Prob (Clean): 0.529
- Shortcut Sensitivity (Current vs Border): 0.042
- Shortcut Sensitivity (Clean vs Border): 0.388

### External_normal
- Original Dimensions: 224x224
- Crop ROI: (69, 37, 88, 143)
- Area Removed: 74.92%
- Black Pixels: 27.33% -> 25.79%
- Fallback: None
- CHD Prob (Current): 0.0
- CHD Prob (Clean): 0.003
- Shortcut Sensitivity (Current vs Border): 0.028
- Shortcut Sensitivity (Clean vs Border): 0.166

## RECOMMENDATION
RECOMMENDATION:
[NEEDS REVISION]
