import os
import sys
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import glob
import json
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.inference.model_loader import ModelManager
from app.inference.heart_pipeline import validate_heart_segmentation
import albumentations as A
from albumentations.pytorch import ToTensorV2

OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'heart_preprocessing', 'cardiac_clean_v1')
DATASET_DIR = os.path.join(PROJECT_ROOT, 'datasets', 'Processed', 'cardiac_clean_v1')

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(DATASET_DIR, exist_ok=True)

def pad_to_square(image, pad_value=0):
    h, w = image.shape[:2]
    if h == w: return image, (0, 0, 0, 0)
    diff = abs(h - w)
    top, bottom, left, right = 0, 0, 0, 0
    if h > w:
        left = diff // 2
        right = diff - left
    else:
        top = diff // 2
        bottom = diff - top
    if len(image.shape) == 3:
        padded = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[pad_value]*3)
    else:
        padded = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_value)
    return padded, (top, bottom, left, right)

def get_unet_roi(img_rgb, mgr):
    """
    Run UNet to get Cardiac ROI. 
    Returns bbox (x, y, w, h) in original image coordinates if valid, else None.
    """
    unet = mgr.get_model('heart_unet')
    if unet is None: return None
    
    # Pad to square and resize to 224 to match training
    h, w = img_rgb.shape[:2]
    padded, pad_info = pad_to_square(img_rgb, 0)
    top, bottom, left, right = pad_info
    
    padded_resized = cv2.resize(padded, (224, 224))
    
    # Normalize
    img_float = padded_resized.astype(np.float32) / 255.0
    img_norm = (img_float - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
    tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).float().to(mgr.device)
    
    with torch.no_grad():
        logits = unet(tensor)
        seg_preds = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        
    val_result = validate_heart_segmentation(seg_preds)
    if val_result["status"] != "VALID":
        return None
        
    # Scale bbox back to original
    rx, ry, rw, rh = val_result["roi_bbox"]
    scale_x = padded.shape[1] / 224.0
    scale_y = padded.shape[0] / 224.0
    
    px = int(rx * scale_x)
    py = int(ry * scale_y)
    pw = int(rw * scale_x)
    ph = int(rh * scale_y)
    
    # Remove padding
    orig_x = px - left
    orig_y = py - top
    
    # Add 20% margin
    margin_x = int(pw * 0.2)
    margin_y = int(ph * 0.2)
    
    new_x = max(0, orig_x - margin_x)
    new_y = max(0, orig_y - margin_y)
    new_w = min(w - new_x, pw + 2 * margin_x)
    new_h = min(h - new_y, ph + 2 * margin_y)
    
    return (new_x, new_y, new_w, new_h)

def get_ultrasound_cone_roi(img_rgb):
    """Fallback: Find the meaningful ultrasound region (non-black)"""
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    
    # Morphological operations to close small gaps
    kernel = np.ones((5,5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        return None
        
    largest_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)
    img_area = img_rgb.shape[0] * img_rgb.shape[1]
    
    if area < 0.1 * img_area: # If cone is too small, likely failed
        return None
        
    x, y, w, h = cv2.boundingRect(largest_contour)
    return (x, y, w, h)

def resize_clean(cropped_img):
    """
    Aspect-preserving resize such that the shortest dimension is 224,
    then center crop to 224x224.
    """
    h, w = cropped_img.shape[:2]
    scale = 224.0 / min(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    
    resized = cv2.resize(cropped_img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    # Center crop
    top = (new_h - 224) // 2
    left = (new_w - 224) // 2
    
    final_img = resized[top:top+224, left:left+224]
    return final_img

def count_black_pixels(img, thresh=15):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    black_pixels = np.sum(gray < thresh)
    total_pixels = gray.size
    return black_pixels, total_pixels

def process_image(img_path, mgr):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    h, w = img_rgb.shape[:2]
    orig_area = h * w
    
    black_before, total_before = count_black_pixels(img_rgb)
    
    # 1. Try UNet
    roi = get_unet_roi(img_rgb, mgr)
    fallback_used = "None"
    
    # 2. Try Ultrasound Cone
    if not roi:
        roi = get_ultrasound_cone_roi(img_rgb)
        fallback_used = "Cone"
        
    # 3. Fallback to full image
    if not roi:
        roi = (0, 0, w, h)
        fallback_used = "Full Image"
        
    x, y, crop_w, crop_h = roi
    crop_area = crop_w * crop_h
    
    # Safety Check: if crop area is too small, fallback to full image
    if crop_area < 0.1 * orig_area:
        roi = (0, 0, w, h)
        x, y, crop_w, crop_h = roi
        fallback_used = "Full Image (Safety)"
        crop_area = orig_area
        
    cropped_img = img_rgb[y:y+crop_h, x:x+crop_w]
    
    # Clean Resize
    clean_img = resize_clean(cropped_img)
    
    black_after, total_after = count_black_pixels(clean_img)
    
    return {
        "original_img": img_rgb,
        "cropped_img": cropped_img,
        "clean_img": clean_img,
        "roi": roi,
        "fallback": fallback_used,
        "orig_dims": (w, h),
        "area_removed_pct": 100.0 * (1.0 - (crop_area / orig_area)),
        "black_pct_before": 100.0 * black_before / total_before,
        "black_pct_after": 100.0 * black_after / total_after
    }

def detect_background(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5,5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    return cv2.bitwise_not(thresh)

def run_diagnostic(img_rgb, mgr, transform):
    io_model = mgr.get_model('heart_image_only')
    
    # original prob
    input_t = transform(image=img_rgb)["image"].unsqueeze(0).to(mgr.device)
    with torch.no_grad():
        orig_prob = torch.softmax(io_model(input_t), dim=1)[0, 1].item()
        
    # background masked prob
    bg_mask = detect_background(img_rgb)
    img_bg_masked = img_rgb.copy()
    img_bg_masked[bg_mask > 0] = (128, 128, 128)
    input_bg = transform(image=img_bg_masked)["image"].unsqueeze(0).to(mgr.device)
    with torch.no_grad():
        bg_prob = torch.softmax(io_model(input_bg), dim=1)[0, 1].item()
        
    # border masked prob
    border_size = int(224 * 0.05)
    img_border = img_rgb.copy()
    img_border[:border_size, :] = (128,128,128)
    img_border[-border_size:, :] = (128,128,128)
    img_border[:, :border_size] = (128,128,128)
    img_border[:, -border_size:] = (128,128,128)
    input_border = transform(image=img_border)["image"].unsqueeze(0).to(mgr.device)
    with torch.no_grad():
        border_prob = torch.softmax(io_model(input_border), dim=1)[0, 1].item()
        
    return orig_prob, bg_prob, border_prob

def get_test_images():
    images = {}
    from pathlib import Path
    
    # FeEcho4D
    fecho = list(Path(PROJECT_ROOT).rglob('datasets/Processed/preprocessed/fecho4d/images/test/*.png'))
    if fecho: images['FeEcho4D'] = str(fecho[0])
    
    # CARDIUM
    cardium = list(Path(PROJECT_ROOT).rglob('datasets/Raw/cardium/**/*.png'))
    if cardium: images['CARDIUM'] = str(cardium[0])
    
    # External
    for diag in ['normal', 'VSD', 'ToF', 'Ebstein', 'AVSD', 'other_CHD']:
        ext = list(Path(PROJECT_ROOT).rglob(f'datasets/External_Test/heart/{diag}/**/*.png'))
        if not ext: ext = list(Path(PROJECT_ROOT).rglob(f'datasets/External_Test/heart/{diag}/**/*.jpg'))
        if ext: images[f'External_{diag}'] = str(ext[0])
        
    return images

def main():
    print("Initializing ModelManager...")
    mgr = ModelManager(base_dir=PROJECT_ROOT)
    
    images = get_test_images()
    print(f"Found {len(images)} representative images.")
    
    transform = A.Compose([A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensorV2()])
    
    stats = []
    
    for name, path in images.items():
        print(f"Processing {name}...")
        res = process_image(path, mgr)
        if res is None: continue
        
        # Save visualization
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(res["original_img"])
        x, y, w, h = res["roi"]
        rect = plt.Rectangle((x, y), w, h, fill=False, color='red', linewidth=2)
        axes[0].add_patch(rect)
        axes[0].set_title(f"Original\n({res['orig_dims'][0]}x{res['orig_dims'][1]})")
        
        # Current preprocessing (pad to square + resize)
        padded, _ = pad_to_square(res["original_img"], 0)
        current_img = cv2.resize(padded, (224, 224))
        axes[1].imshow(current_img)
        axes[1].set_title(f"Current (Padded)\n(224x224)")
        
        axes[2].imshow(res["clean_img"])
        axes[2].set_title(f"CARDIAC_CLEAN_V1\n(224x224)\nFallback: {res['fallback']}")
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{name}_comparison.png"))
        plt.close()
        
        # Save output image
        out_name = f"{name}.png"
        cv2.imwrite(os.path.join(DATASET_DIR, out_name), cv2.cvtColor(res["clean_img"], cv2.COLOR_RGB2BGR))
        
        # Background Diagnostic
        orig_old, bg_old, border_old = run_diagnostic(current_img, mgr, transform)
        orig_new, bg_new, border_new = run_diagnostic(res["clean_img"], mgr, transform)
        
        stats.append({
            "Name": name,
            "Original Dimensions": f"{res['orig_dims'][0]}x{res['orig_dims'][1]}",
            "Crop ROI": res["roi"],
            "Area Removed %": round(res["area_removed_pct"], 2),
            "Black % Before": round(res["black_pct_before"], 2),
            "Black % After": round(res["black_pct_after"], 2),
            "Fallback": res["fallback"],
            "Shortcut_Old_Diff": round(abs(orig_old - border_old), 3),
            "Shortcut_New_Diff": round(abs(orig_new - border_new), 3),
            "Orig_Prob_Current": round(orig_old, 3),
            "Orig_Prob_Clean": round(orig_new, 3)
        })
        
    # Generate Report
    if len(stats) == 0:
        print("No images processed.")
        return
        
    avg_black_before = np.mean([s["Black % Before"] for s in stats])
    avg_black_after = np.mean([s["Black % After"] for s in stats])
    avg_area_removed = np.mean([s["Area Removed %"] for s in stats])
    fallbacks_count = sum([1 for s in stats if s["Fallback"] != "None"])
    unsafe_crops = sum([1 for s in stats if s["Fallback"] == "Full Image (Safety)"])
    
    avg_diff_old = np.mean([s["Shortcut_Old_Diff"] for s in stats])
    avg_diff_new = np.mean([s["Shortcut_New_Diff"] for s in stats])
    
    # We want less difference in prob when border is masked. So lower is better.
    if avg_diff_new < avg_diff_old * 0.95:  # at least 5% improvement to call it IMPROVED
        shortcut_status = "IMPROVED"
    elif avg_diff_new > avg_diff_old * 1.05:
        shortcut_status = "WORSE"
    else:
        shortcut_status = "UNCHANGED"
    
    report_path = os.path.join(OUTPUT_DIR, "PHASE18_1_CARDIAC_CLEANING_REPORT.md")
    with open(report_path, "w") as f:
        f.write("# PHASE 18.1 CARDIAC IMAGE CLEANING & BLACK-BACKGROUND REMOVAL REPORT\n\n")
        
        f.write("## 1. Audit Current Preprocessing\n")
        f.write("Current black-padding behavior:\n[FOUND]\n\n")
        f.write("`pad_to_square` and `resize_and_pad` pad non-square images with artificial black pixels to form a square, followed by resizing to 224x224.\n\n")
        
        f.write("## 2. New Preprocessing\n")
        f.write("New preprocessing:\n[DESCRIPTION]\n")
        f.write("For each image, UNet ROI is validated and extracted with margin. If unavailable, an ultrasound cone ROI is estimated via morphological operations and thresholding. The bounding box is used to crop the original image, which is then resized (preserving aspect ratio) such that its shortest side is 224, followed by a 224x224 center crop to completely eliminate black padding.\n\n")
        
        f.write("## 3. Statistics\n")
        f.write(f"Average black pixels before:\n{avg_black_before:.2f}%\n\n")
        f.write(f"Average black pixels after:\n{avg_black_after:.2f}%\n\n")
        f.write(f"Average image area removed:\n{avg_area_removed:.2f}%\n\n")
        f.write(f"Unsafe crops:\n{unsafe_crops}\n\n")
        f.write(f"Fallbacks:\n{fallbacks_count}\n\n")
        
        f.write("## 4. Background Shortcut Check\n")
        f.write("Average absolute difference between Original Probability and Border-Masked Probability:\n")
        f.write(f"- Current Preprocessing: {avg_diff_old:.3f}\n")
        f.write(f"- CARDIAC_CLEAN_V1: {avg_diff_new:.3f}\n\n")
        f.write(f"Background shortcut:\n[{shortcut_status}]\n\n")
        
        f.write("## 5. Details per Image\n")
        for s in stats:
            f.write(f"### {s['Name']}\n")
            f.write(f"- Original Dimensions: {s['Original Dimensions']}\n")
            f.write(f"- Crop ROI: {s['Crop ROI']}\n")
            f.write(f"- Area Removed: {s['Area Removed %']}%\n")
            f.write(f"- Black Pixels: {s['Black % Before']}% -> {s['Black % After']}%\n")
            f.write(f"- Fallback: {s['Fallback']}\n")
            f.write(f"- CHD Prob (Current): {s['Orig_Prob_Current']}\n")
            f.write(f"- CHD Prob (Clean): {s['Orig_Prob_Clean']}\n")
            f.write(f"- Shortcut Sensitivity (Current vs Border): {s['Shortcut_Old_Diff']}\n")
            f.write(f"- Shortcut Sensitivity (Clean vs Border): {s['Shortcut_New_Diff']}\n\n")
            
        f.write("## RECOMMENDATION\n")
        f.write("RECOMMENDATION:\n")
        if shortcut_status == "IMPROVED":
            f.write("[READY FOR CONTROLLED RETRAINING]\n")
        else:
            f.write("[NEEDS REVISION]\n")

    print(f"\nReport written to {report_path}")

if __name__ == '__main__':
    main()
