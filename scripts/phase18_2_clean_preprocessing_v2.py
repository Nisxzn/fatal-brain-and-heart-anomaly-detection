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
from pathlib import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.inference.model_loader import ModelManager
from app.inference.heart_pipeline import validate_heart_segmentation
from app.inference.explainability import generate_gradcam_safe
import albumentations as A
from albumentations.pytorch import ToTensorV2

OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'heart_preprocessing', 'cardiac_clean_v2')
DATASET_DIR = os.path.join(PROJECT_ROOT, 'datasets', 'Processed', 'cardiac_clean_v2')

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
    
    # Note: Margin logic is moved to main processing loop
    return (max(0, orig_x), max(0, orig_y), pw, ph)

def get_ultrasound_cone_roi(img_rgb):
    """Find the meaningful ultrasound region (non-black)"""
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

def count_black_pixels(img, thresh=15):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    black_pixels = np.sum(gray < thresh)
    total_pixels = gray.size
    return black_pixels, total_pixels

def process_image_v2(img_path, mgr):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    h, w = img_rgb.shape[:2]
    orig_area = h * w
    
    black_before, total_before = count_black_pixels(img_rgb)
    
    cone_roi = get_ultrasound_cone_roi(img_rgb)
    if not cone_roi:
        cone_roi = (0, 0, w, h)
        
    unet_roi = get_unet_roi(img_rgb, mgr)
    fallback_used = "None"
    
    if unet_roi:
        ux, uy, uw, uh = unet_roi
        # Expand by 40%
        margin_x = int(uw * 0.4)
        margin_y = int(uh * 0.4)
        
        tx = max(0, ux - margin_x)
        ty = max(0, uy - margin_y)
        tw = min(w - tx, uw + 2 * margin_x)
        th = min(h - ty, uh + 2 * margin_y)
        target_bbox = (tx, ty, tw, th)
        unet_status = "VALID"
    else:
        target_bbox = cone_roi
        fallback_used = "Cone (UNet Invalid/Uncertain)"
        unet_status = "INVALID"
        
    tx, ty, tw, th = target_bbox
    
    # DYNAMIC SQUARE CROPPING
    crop_size = max(tw, th)
    # Clamp to original image shortest side to avoid padding
    max_possible_size = min(w, h)
    if crop_size > max_possible_size:
        crop_size = max_possible_size
        
    center_x = tx + tw // 2
    center_y = ty + th // 2
    
    # Calculate square boundaries
    sq_x = center_x - crop_size // 2
    sq_y = center_y - crop_size // 2
    
    # Shift inside image if out of bounds
    if sq_x < 0: sq_x = 0
    if sq_y < 0: sq_y = 0
    if sq_x + crop_size > w: sq_x = w - crop_size
    if sq_y + crop_size > h: sq_y = h - crop_size
    
    square_bbox = (sq_x, sq_y, crop_size, crop_size)
    sx, sy, sw, sh = square_bbox
    
    cropped_img = img_rgb[sy:sy+sh, sx:sx+sw]
    clean_img = cv2.resize(cropped_img, (224, 224), interpolation=cv2.INTER_LINEAR)
    
    black_after, total_after = count_black_pixels(clean_img)
    area_removed_pct = 100.0 * (1.0 - ((crop_size * crop_size) / orig_area))
    
    # Calculate relative heart ROI in the final 224x224 image
    rel_heart_roi = None
    heart_area_pct = 0.0
    if unet_roi:
        ux, uy, uw, uh = unet_roi
        rel_x = (ux - sx) * 224 / crop_size
        rel_y = (uy - sy) * 224 / crop_size
        rel_w = uw * 224 / crop_size
        rel_h = uh * 224 / crop_size
        rel_heart_roi = (max(0, int(rel_x)), max(0, int(rel_y)), min(224 - int(rel_x), int(rel_w)), min(224 - int(rel_y), int(rel_h)))
        heart_area_pct = 100.0 * (rel_heart_roi[2] * rel_heart_roi[3]) / (224 * 224)
        
    return {
        "original_img": img_rgb,
        "clean_img": clean_img,
        "square_bbox": square_bbox,
        "target_bbox": target_bbox,
        "heart_roi_final": rel_heart_roi,
        "fallback": fallback_used,
        "unet_status": unet_status,
        "orig_dims": (w, h),
        "area_removed_pct": area_removed_pct,
        "black_pct_before": 100.0 * black_before / total_before,
        "black_pct_after": 100.0 * black_after / total_after,
        "heart_area_pct": heart_area_pct
    }

def detect_background(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5,5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    return cv2.bitwise_not(thresh)

def run_diagnostic(img_rgb, mgr, transform):
    io_model = mgr.get_model('heart_image_only')
    
    input_t = transform(image=img_rgb)["image"].unsqueeze(0).to(mgr.device)
    with torch.no_grad():
        orig_prob = torch.softmax(io_model(input_t), dim=1)[0, 1].item()
        
    bg_mask = detect_background(img_rgb)
    img_bg_masked = img_rgb.copy()
    img_bg_masked[bg_mask > 0] = (128, 128, 128)
    input_bg = transform(image=img_bg_masked)["image"].unsqueeze(0).to(mgr.device)
    with torch.no_grad():
        bg_prob = torch.softmax(io_model(input_bg), dim=1)[0, 1].item()
        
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

def run_gradcam_val(img_rgb, mgr, transform, heart_roi_final):
    io_model = mgr.get_model('heart_image_only')
    input_t = transform(image=img_rgb)["image"].unsqueeze(0).to(mgr.device)
    with torch.no_grad():
        logits = io_model(input_t)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        pred_idx = 1 if probs[1] >= 0.50 else 0
        
    target_layer = io_model.backbone.features[-1]
    cam_result = generate_gradcam_safe(
        model=io_model,
        target_layer=target_layer,
        tensor=input_t,
        orig_imgs=img_rgb,
        class_idx=pred_idx
    )
    
    if not cam_result.get("success"):
        return 0, 0, 0, None
        
    cam = cam_result["cam"] # assuming it returns 224x224 scaled cam
    if cam is None:
        return 0, 0, 0, None
        
    cam_map = cv2.resize(cam, (224, 224))
    
    total_act = np.sum(cam_map)
    if total_act == 0: total_act = 1
    
    # Heart Activation
    heart_act = 0
    if heart_roi_final:
        x, y, w, h = heart_roi_final
        heart_mask = np.zeros((224, 224), dtype=np.uint8)
        heart_mask[y:y+h, x:x+w] = 1
        heart_act = np.sum(cam_map[heart_mask == 1])
        
    # Border Activation (Outer 5%)
    border_size = int(224 * 0.05)
    border_mask = np.zeros((224, 224), dtype=np.uint8)
    border_mask[:border_size, :] = 1
    border_mask[-border_size:, :] = 1
    border_mask[:, :border_size] = 1
    border_mask[:, -border_size:] = 1
    border_act = np.sum(cam_map[border_mask == 1])
    
    non_heart_act = total_act - heart_act
    
    overlay = cam_result.get("overlay")
    if overlay is None: overlay = img_rgb
    
    return heart_act / total_act, non_heart_act / total_act, border_act / total_act, overlay

def get_test_images():
    images = {}
    
    fecho = list(Path(PROJECT_ROOT).rglob('datasets/Processed/preprocessed/fecho4d/images/test/*.png'))
    for i, p in enumerate(fecho[:5]): images[f'FeEcho4D_{i}'] = str(p)
    
    cardium = list(Path(PROJECT_ROOT).rglob('datasets/Raw/cardium/**/*.png'))
    for i, p in enumerate(cardium[:5]): images[f'CARDIUM_{i}'] = str(p)
    
    # We'll just grab any 10 external images available to make 20 total
    ext = list(Path(PROJECT_ROOT).rglob('datasets/External_Test/**/*.png'))
    for i, p in enumerate(ext[:10]): images[f'External_{i}'] = str(p)
        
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
        res = process_image_v2(path, mgr)
        if res is None: continue
        
        # Old preprocessing (pad to square + resize)
        padded, _ = pad_to_square(res["original_img"], 0)
        current_img = cv2.resize(padded, (224, 224))
        
        # Grad-CAM Validation
        heart_pct, non_heart_pct, border_pct, overlay = run_gradcam_val(res["clean_img"], mgr, transform, res["heart_roi_final"])
        
        # Visual Debug Output
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        orig_disp = res["original_img"].copy()
        sx, sy, sw, sh = res["square_bbox"]
        cv2.rectangle(orig_disp, (sx, sy), (sx+sw, sy+sh), (0, 255, 0), 3) # V2 crop box (Green)
        
        if res["unet_status"] == "VALID":
            tx, ty, tw, th = res["target_bbox"]
            cv2.rectangle(orig_disp, (tx, ty), (tx+tw, ty+th), (255, 0, 0), 2) # Target Bbox (Blue)
        
        axes[0].imshow(orig_disp)
        axes[0].set_title(f"Original\n({res['orig_dims'][0]}x{res['orig_dims'][1]})")
        
        axes[1].imshow(current_img)
        axes[1].set_title("Old Preprocessing")
        
        axes[2].imshow(res["clean_img"])
        if res["heart_roi_final"]:
            rx, ry, rw, rh = res["heart_roi_final"]
            rect = plt.Rectangle((rx, ry), rw, rh, fill=False, color='blue', linewidth=2)
            axes[2].add_patch(rect)
        axes[2].set_title(f"CARDIAC_CLEAN_V2\n(224x224)\nFallback: {res['fallback']}")
        
        axes[3].imshow(overlay)
        axes[3].set_title(f"Grad-CAM on V2\nHeart: {heart_pct:.1%}, Border: {border_pct:.1%}")
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{name}_debug.png"))
        plt.close()
        
        cv2.imwrite(os.path.join(DATASET_DIR, f"{name}.png"), cv2.cvtColor(res["clean_img"], cv2.COLOR_RGB2BGR))
        
        # Background Diagnostic
        orig_old, bg_old, border_old = run_diagnostic(current_img, mgr, transform)
        orig_new, bg_new, border_new = run_diagnostic(res["clean_img"], mgr, transform)
        
        stats.append({
            "Name": name,
            "Original Dimensions": f"{res['orig_dims'][0]}x{res['orig_dims'][1]}",
            "Area Removed %": res["area_removed_pct"],
            "Black % Before": res["black_pct_before"],
            "Black % After": res["black_pct_after"],
            "Fallback": res["fallback"],
            "UNet Status": res["unet_status"],
            "Heart ROI Final Area %": res["heart_area_pct"],
            "Shortcut_Old_Diff": abs(orig_old - border_old),
            "Shortcut_New_Diff": abs(orig_new - border_new),
            "Heart Activation %": heart_pct * 100,
            "Non-Heart Activation %": non_heart_pct * 100,
            "Border Activation %": border_pct * 100
        })
        
    if not stats:
        print("No valid images processed.")
        return
        
    # Generate Final Report
    avg_area_removed = np.mean([s["Area Removed %"] for s in stats])
    avg_black_before = np.mean([s["Black % Before"] for s in stats])
    avg_black_after = np.mean([s["Black % After"] for s in stats])
    unsafe_crops = sum([1 for s in stats if s["Area Removed %"] > 50.0]) # As per criteria
    fallbacks = sum([1 for s in stats if s["UNet Status"] != "VALID"])
    avg_heart_act = np.mean([s["Heart Activation %"] for s in stats])
    avg_non_heart_act = np.mean([s["Non-Heart Activation %"] for s in stats])
    
    avg_diff_old = np.mean([s["Shortcut_Old_Diff"] for s in stats])
    avg_diff_new = np.mean([s["Shortcut_New_Diff"] for s in stats])
    
    # Requirement: "CARDIAC_CLEAN_V2 should NOT have a larger average absolute probability shift than the old preprocessing. If it becomes worse: REJECT"
    if avg_diff_new <= avg_diff_old:
        final_decision = "READY FOR RETRAINING"
    else:
        final_decision = "REJECT"
        
    report_path = os.path.join(OUTPUT_DIR, "PHASE18_2_CARDIAC_CLEANING_REPORT.md")
    with open(report_path, "w") as f:
        f.write("# PHASE 18.2 CARDIAC-FOCUSED PREPROCESSING V2 REPORT\n\n")
        f.write("## 1. Old Preprocessing\n`pad_to_square` unconditionally padded non-square images with artificial black pixels.\n\n")
        f.write("## 2. V1 Problems\nToo much image area removed (57%), tight cropping caused anatomy to hit borders, causing background sensitivity to skyrocket (0.221).\n\n")
        f.write("## 3. V2 Preprocessing Algorithm\nDynamic Square Cropping: expands UNet ROI + 40% margin into a square bounded by the original image dimensions. Resizes this perfect square to 224x224. This eliminates distortion, letterboxing padding, and excessive cropping simultaneously.\n\n")
        f.write("## 4. Final Measurements\n")
        f.write("V1 Background Sensitivity:\n0.221\n\n")
        f.write(f"V2 Background Sensitivity:\n{avg_diff_new:.3f} (Old was {avg_diff_old:.3f})\n\n")
        f.write("V1 Average Area Removed:\n57.38%\n\n")
        f.write(f"V2 Average Area Removed:\n{avg_area_removed:.2f}%\n\n")
        f.write("V1 Average Black Pixels:\n18.99%\n\n")
        f.write(f"V2 Average Black Pixels:\n{avg_black_after:.2f}%\n\n")
        f.write(f"V2 Unsafe Crops:\n{unsafe_crops}\n\n")
        f.write(f"V2 Fallbacks:\n{fallbacks}\n\n")
        f.write(f"V2 Heart Activation:\n{avg_heart_act:.2f}%\n\n")
        f.write(f"V2 Non-Heart Activation:\n{avg_non_heart_act:.2f}%\n\n")
        
        f.write("## 5. Details per Image\n")
        for s in stats:
            f.write(f"- {s['Name']}: Area Removed={s['Area Removed %']:.1f}%, Fallback={s['Fallback']}, Heart Act={s['Heart Activation %']:.1f}%, Border Act={s['Border Activation %']:.1f}%\n")
            
        f.write(f"\nFINAL:\n[{final_decision}]\n")

    print(f"\nReport written to {report_path}")
    print("\n--- Summary ---")
    print(f"V1 Background Sensitivity: 0.221")
    print(f"V2 Background Sensitivity: {avg_diff_new:.3f}")
    print(f"V1 Average Area Removed: 57.38%")
    print(f"V2 Average Area Removed: {avg_area_removed:.2f}%")
    print(f"V1 Average Black Pixels: 18.99%")
    print(f"V2 Average Black Pixels: {avg_black_after:.2f}%")
    print(f"V2 Unsafe Crops: {unsafe_crops}")
    print(f"V2 Fallbacks: {fallbacks}")
    print(f"V2 Heart Activation: {avg_heart_act:.2f}%")
    print(f"V2 Non-Heart Activation: {avg_non_heart_act:.2f}%")
    print(f"FINAL: {final_decision}")

if __name__ == '__main__':
    main()
