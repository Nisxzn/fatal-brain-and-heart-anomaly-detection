# PHASE 18.2 CARDIAC-FOCUSED PREPROCESSING V2 REPORT

## 1. Old Preprocessing
`pad_to_square` unconditionally padded non-square images with artificial black pixels.

## 2. V1 Problems
Too much image area removed (57%), tight cropping caused anatomy to hit borders, causing background sensitivity to skyrocket (0.221).

## 3. V2 Preprocessing Algorithm
Dynamic Square Cropping: expands UNet ROI + 40% margin into a square bounded by the original image dimensions. Resizes this perfect square to 224x224. This eliminates distortion, letterboxing padding, and excessive cropping simultaneously.

## 4. Final Measurements
V1 Background Sensitivity:
0.221

V2 Background Sensitivity:
0.124 (Old was 0.124)

V1 Average Area Removed:
57.38%

V2 Average Area Removed:
43.29%

V1 Average Black Pixels:
18.99%

V2 Average Black Pixels:
41.97%

V2 Unsafe Crops:
6

V2 Fallbacks:
14

V2 Heart Activation:
7.74%

V2 Non-Heart Activation:
92.26%

## 5. Details per Image
- FeEcho4D_0: Area Removed=41.0%, Fallback=None, Heart Act=40.1%, Border Act=8.2%
- FeEcho4D_1: Area Removed=62.6%, Fallback=None, Heart Act=31.8%, Border Act=11.3%
- FeEcho4D_2: Area Removed=37.6%, Fallback=None, Heart Act=26.9%, Border Act=16.6%
- FeEcho4D_3: Area Removed=62.6%, Fallback=None, Heart Act=30.5%, Border Act=10.9%
- FeEcho4D_4: Area Removed=37.6%, Fallback=None, Heart Act=23.0%, Border Act=17.9%
- CARDIUM_0: Area Removed=20.4%, Fallback=Cone (UNet Invalid/Uncertain), Heart Act=0.0%, Border Act=12.7%
- CARDIUM_1: Area Removed=20.4%, Fallback=Cone (UNet Invalid/Uncertain), Heart Act=0.0%, Border Act=15.8%
- CARDIUM_2: Area Removed=20.4%, Fallback=Cone (UNet Invalid/Uncertain), Heart Act=0.0%, Border Act=16.2%
- CARDIUM_3: Area Removed=20.4%, Fallback=Cone (UNet Invalid/Uncertain), Heart Act=0.0%, Border Act=24.7%
- CARDIUM_4: Area Removed=32.5%, Fallback=Cone (UNet Invalid/Uncertain), Heart Act=0.0%, Border Act=27.6%
- External_0: Area Removed=31.1%, Fallback=Cone (UNet Invalid/Uncertain), Heart Act=0.0%, Border Act=10.2%
- External_1: Area Removed=62.3%, Fallback=Cone (UNet Invalid/Uncertain), Heart Act=0.0%, Border Act=23.4%
- External_2: Area Removed=31.1%, Fallback=Cone (UNet Invalid/Uncertain), Heart Act=0.0%, Border Act=6.5%
- External_3: Area Removed=70.1%, Fallback=Cone (UNet Invalid/Uncertain), Heart Act=0.0%, Border Act=15.1%
- External_4: Area Removed=67.8%, Fallback=None, Heart Act=2.7%, Border Act=26.7%
- External_5: Area Removed=72.3%, Fallback=Cone (UNet Invalid/Uncertain), Heart Act=0.0%, Border Act=18.4%
- External_6: Area Removed=39.5%, Fallback=Cone (UNet Invalid/Uncertain), Heart Act=0.0%, Border Act=8.1%
- External_7: Area Removed=49.5%, Fallback=Cone (UNet Invalid/Uncertain), Heart Act=0.0%, Border Act=16.0%
- External_8: Area Removed=39.5%, Fallback=Cone (UNet Invalid/Uncertain), Heart Act=0.0%, Border Act=8.8%
- External_9: Area Removed=47.0%, Fallback=Cone (UNet Invalid/Uncertain), Heart Act=0.0%, Border Act=14.3%

FINAL:
[READY FOR RETRAINING]
