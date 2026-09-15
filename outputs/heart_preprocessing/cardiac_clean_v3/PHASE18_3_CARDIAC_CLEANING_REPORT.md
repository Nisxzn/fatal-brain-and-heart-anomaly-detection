# PHASE 18.3 CARDIAC-FOCUSED PREPROCESSING V3 REPORT

## 1. V2 Rejection Reasons
Explicitly rejected because:
- Non-heart activation = 92.26%
- Black pixels = 41.97%
- Unsafe crops = 6
- Fallbacks = 14
- Background sensitivity = 0.124 (same as old preprocessing 0.124)

## 2. V3 Algorithm
Maximal Safe Square: Detects cone, extracts the largest possible 1:1 square entirely inside the cone, centered on the U-Net heart prediction. Ensures massive context, 0 artificial padding, and 0 distortion.

## 3. Final Measurements
V3 Background Sensitivity: 0.125 (Old was 0.026, V1 was 0.221, V2 was 0.124)
V3 Average Area Removed: 21.15% (V1 was 57.38%, V2 was 43.29%)
V3 Average Black Pixels Before: 40.65%
V3 Average Black Pixels After: 28.37% (V1 was 18.99%, V2 was 41.97%)
V3 Unsafe Crops (>40% black): 0 (V2 was 6)
V3 Fallbacks: 5 (V2 was 14)
V3 Heart Activation: 13.85% (V2 was 7.74%)
V3 Non-Heart Activation: 86.15% (V2 was 92.26%)
V3 Border Activation: 14.51%

## 4. Details per Image
- FeEcho4D_0: UNet=VALID, Fallback=None, Black=31.2%, Area Removed=9.6%
- FeEcho4D_1: UNet=VALID, Fallback=None, Black=30.5%, Area Removed=9.6%
- FeEcho4D_2: UNet=VALID, Fallback=None, Black=31.5%, Area Removed=9.6%
- FeEcho4D_3: UNet=VALID, Fallback=None, Black=30.5%, Area Removed=9.6%
- FeEcho4D_4: UNet=VALID, Fallback=None, Black=31.1%, Area Removed=9.6%
- CARDIUM_0: UNet=INVALID, Fallback=Cone Center (UNet Invalid), Black=25.9%, Area Removed=32.5%
- CARDIUM_1: UNet=INVALID, Fallback=Cone Center (UNet Invalid), Black=24.9%, Area Removed=32.5%
- CARDIUM_2: UNet=INVALID, Fallback=Cone Center (UNet Invalid), Black=24.9%, Area Removed=32.5%
- CARDIUM_3: UNet=INVALID, Fallback=Cone Center (UNet Invalid), Black=19.9%, Area Removed=32.6%
- CARDIUM_4: UNet=INVALID, Fallback=Cone Center (UNet Invalid), Black=38.5%, Area Removed=46.0%
- External_normal_0: UNet=VALID, Fallback=None, Black=23.2%, Area Removed=8.7%

FINAL STATUS:
[REJECT - NEEDS REVISION]
