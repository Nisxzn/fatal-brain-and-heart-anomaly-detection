import os
import sys
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import glob
from pathlib import Path
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.inference.model_loader import ModelManager
from app.inference.heart_pipeline import validate_heart_segmentation
from app.inference.explainability import generate_gradcam_safe
import albumentations as A
from albumentations.pytorch import ToTensorV2

OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'heart_preprocessing', 'cardiac_clean_v3')
DATASET_DIR = os.path.join(PROJECT_ROOT, 'datasets', 'Processed', 'cardiac_clean_v3')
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
    unet = mgr.get_model('heart_unet')
    if unet is None: return None
    
    padded, pad_info = pad_to_square(img_rgb, 0)
    top, _, left, _ = pad_info
    padded_resized = cv2.resize(padded, (224, 224))
    
    img_float = padded_resized.astype(np.float32) / 255.0
    img_norm = (img_float - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
    tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).float().to(mgr.device)
    
    with torch.no_grad():
        logits = unet(tensor)
        seg_preds = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)
        
    val_result = validate_heart_segmentation(seg_preds)
    if val_result["status"] != "VALID":
        return None
        
    rx, ry, rw, rh = val_result["roi_bbox"]
    scale_x = padded.shape[1] / 224.0
    scale_y = padded.shape[0] / 224.0
    
    px = int(rx * scale_x)
    py = int(ry * scale_y)
    pw = int(rw * scale_x)
    ph = int(rh * scale_y)
    
    return (max(0, px - left), max(0, py - top), pw, ph)

def get_ultrasound_cone_roi(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    kernel = np.ones((5,5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours: return None
    largest_contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(largest_contour)
    if area < 0.1 * (img_rgb.shape[0] * img_rgb.shape[1]): return None
    return cv2.boundingRect(largest_contour)

def count_black_pixels(img, thresh=15):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return np.sum(gray < thresh), gray.size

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
    cam_result = generate_gradcam_safe(io_model, target_layer, input_t, img_rgb, class_idx=pred_idx)
    
    if not cam_result.get("success"):
        return 0, 0, 0, img_rgb
        
    cam_map = cv2.resize(cam_result["cam"], (224, 224))
    total_act = np.sum(cam_map)
    if total_act == 0: total_act = 1
    
    heart_act = 0
    if heart_roi_final:
        x, y, w, h = heart_roi_final
        if w > 0 and h > 0:
            heart_act = np.sum(cam_map[y:y+h, x:x+w])
        
    border_size = int(224 * 0.05)
    border_mask = np.zeros((224, 224), dtype=np.uint8)
    border_mask[:border_size, :] = 1
    border_mask[-border_size:, :] = 1
    border_mask[:, :border_size] = 1
    border_mask[:, -border_size:] = 1
    border_act = np.sum(cam_map[border_mask == 1])
    
    non_heart_act = total_act - heart_act
    return heart_act / total_act, non_heart_act / total_act, border_act / total_act, cam_result.get("overlay", img_rgb)

def process_image_v3(img_path, mgr):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None: return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    h, w = img_rgb.shape[:2]
    orig_area = h * w
    black_before, total_before = count_black_pixels(img_rgb)
    
    cone_roi = get_ultrasound_cone_roi(img_rgb)
    fallback = "None"
    if not cone_roi:
        cone_roi = (0, 0, w, h)
        fallback = "Original Image"
    else:
        cx, cy, cw, ch = cone_roi
        if cw * ch < 0.1 * orig_area:
            cone_roi = (0, 0, w, h)
            fallback = "Original Image (Cone too small)"
            
    cx, cy, cw, ch = cone_roi
    
    sq_size = min(cw, ch)
    unet_roi = get_unet_roi(img_rgb, mgr)
    unet_status = "VALID" if unet_roi else "INVALID"
    
    if unet_roi:
        ux, uy, uw, uh = unet_roi
        heart_cx = ux + uw // 2
        heart_cy = uy + uh // 2
    else:
        heart_cx = cx + cw // 2
        heart_cy = cy + ch // 2
        fallback = "Cone Center (UNet Invalid)" if fallback == "None" else fallback
        
    sq_x = heart_cx - sq_size // 2
    sq_y = heart_cy - sq_size // 2
    
    # Clamp inside Cone
    if sq_x < cx: sq_x = cx
    if sq_y < cy: sq_y = cy
    if sq_x + sq_size > cx + cw: sq_x = cx + cw - sq_size
    if sq_y + sq_size > cy + ch: sq_y = cy + ch - sq_size
    
    clean_img = img_rgb[sq_y:sq_y+sq_size, sq_x:sq_x+sq_size]
    clean_img = cv2.resize(clean_img, (224, 224), interpolation=cv2.INTER_LINEAR)
    
    rel_heart_roi = None
    heart_area_pct = 0.0
    if unet_roi:
        fx = (ux - sq_x) * 224.0 / sq_size
        fy = (uy - sq_y) * 224.0 / sq_size
        fw = uw * 224.0 / sq_size
        fh = uh * 224.0 / sq_size
        ix = max(0, min(224, int(fx)))
        iy = max(0, min(224, int(fy)))
        iw = max(0, min(224 - ix, int(fw)))
        ih = max(0, min(224 - iy, int(fh)))
        rel_heart_roi = (ix, iy, iw, ih)
        heart_area_pct = 100.0 * (iw * ih) / (224 * 224)
        
    black_after, total_after = count_black_pixels(clean_img)
    black_pct_after = 100.0 * black_after / total_after
    
    if black_pct_after > 40.0 and fallback == "None":
        fallback = "Original Image (Rejected >40% black)"
        sq_size = min(w, h)
        sq_x = (w - sq_size) // 2
        sq_y = (h - sq_size) // 2
        clean_img = img_rgb[sq_y:sq_y+sq_size, sq_x:sq_x+sq_size]
        clean_img = cv2.resize(clean_img, (224, 224), interpolation=cv2.INTER_LINEAR)
        rel_heart_roi = None
        heart_area_pct = 0.0
        black_after, _ = count_black_pixels(clean_img)
        black_pct_after = 100.0 * black_after / (224*224)

    area_removed_pct = 100.0 * (1.0 - ((sq_size * sq_size) / orig_area))

    return {
        "original_img": img_rgb,
        "clean_img": clean_img,
        "heart_roi_final": rel_heart_roi,
        "fallback": fallback,
        "unet_status": unet_status,
        "orig_dims": (w, h),
        "area_removed_pct": area_removed_pct,
        "black_pct_before": 100.0 * black_before / total_before,
        "black_pct_after": black_pct_after,
        "heart_area_pct": heart_area_pct
    }

def get_test_images():
    images = {}
    for d in ['fecho4d/images/test']:
        for i, p in enumerate(list(Path(PROJECT_ROOT).rglob(f'datasets/Processed/preprocessed/{d}/*.png'))[:5]):
            images[f'FeEcho4D_{i}'] = str(p)
            
    for i, p in enumerate(list(Path(PROJECT_ROOT).rglob('datasets/Raw/cardium/**/*.png'))[:5]):
        images[f'CARDIUM_{i}'] = str(p)
        
    for diag in ['normal', 'VSD', 'ToF', 'Ebstein']:
        for i, p in enumerate(list(Path(PROJECT_ROOT).rglob(f'datasets/External_Test/heart/{diag}/**/*.png'))[:5]):
            images[f'External_{diag}_{i}'] = str(p)
            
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
        res = process_image_v3(path, mgr)
        if not res: continue
        
        padded, _ = pad_to_square(res["original_img"], 0)
        old_img = cv2.resize(padded, (224, 224))
        
        heart_pct, non_heart_pct, border_pct, overlay = run_gradcam_val(res["clean_img"], mgr, transform, res["heart_roi_final"])
        
        orig_old, bg_old, border_old = run_diagnostic(old_img, mgr, transform)
        orig_new, bg_new, border_new = run_diagnostic(res["clean_img"], mgr, transform)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(res["original_img"])
        axes[0].set_title(f"Original\n({res['orig_dims'][0]}x{res['orig_dims'][1]})")
        
        axes[1].imshow(res["clean_img"])
        if res["heart_roi_final"]:
            rx, ry, rw, rh = res["heart_roi_final"]
            rect = plt.Rectangle((rx, ry), rw, rh, fill=False, color='blue', linewidth=2)
            axes[1].add_patch(rect)
        axes[1].set_title(f"CARDIAC_CLEAN_V3\nFallback: {res['fallback']}")
        
        axes[2].imshow(overlay)
        axes[2].set_title(f"Grad-CAM (Heart: {heart_pct:.1%})")
        
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, f"{name}_debug.png"))
        plt.close()
        
        cv2.imwrite(os.path.join(DATASET_DIR, f"{name}.png"), cv2.cvtColor(res["clean_img"], cv2.COLOR_RGB2BGR))
        
        stats.append({
            "Name": name,
            "Black % Before": res["black_pct_before"],
            "Black % After": res["black_pct_after"],
            "Area Removed %": res["area_removed_pct"],
            "Fallback": res["fallback"],
            "UNet Status": res["unet_status"],
            "Shortcut_Old_Diff": abs(orig_old - border_old),
            "Shortcut_New_Diff": abs(orig_new - border_new),
            "Heart Activation %": heart_pct * 100,
            "Non-Heart Activation %": non_heart_pct * 100,
            "Border Activation %": border_pct * 100
        })
        
    avg_black_before = np.mean([s["Black % Before"] for s in stats])
    avg_black_after = np.mean([s["Black % After"] for s in stats])
    avg_area = np.mean([s["Area Removed %"] for s in stats])
    unsafe = sum([1 for s in stats if s["Black % After"] > 40.0])
    fallbacks = sum([1 for s in stats if s["UNet Status"] != "VALID"])
    avg_heart = np.mean([s["Heart Activation %"] for s in stats])
    avg_non_heart = np.mean([s["Non-Heart Activation %"] for s in stats])
    avg_border = np.mean([s["Border Activation %"] for s in stats])
    avg_old_diff = np.mean([s["Shortcut_Old_Diff"] for s in stats])
    avg_new_diff = np.mean([s["Shortcut_New_Diff"] for s in stats])
    
    if unsafe == 0 and avg_new_diff <= avg_old_diff:
        decision = "READY FOR RETRAINING"
    else:
        decision = "REJECT - NEEDS REVISION"
        
    report = os.path.join(OUTPUT_DIR, "PHASE18_3_CARDIAC_CLEANING_REPORT.md")
    with open(report, "w") as f:
        f.write("# PHASE 18.3 CARDIAC-FOCUSED PREPROCESSING V3 REPORT\n\n")
        f.write("## 1. V2 Rejection Reasons\n")
        f.write("Explicitly rejected because:\n- Non-heart activation = 92.26%\n- Black pixels = 41.97%\n- Unsafe crops = 6\n- Fallbacks = 14\n- Background sensitivity = 0.124 (same as old preprocessing 0.124)\n\n")
        f.write("## 2. V3 Algorithm\nMaximal Safe Square: Detects cone, extracts the largest possible 1:1 square entirely inside the cone, centered on the U-Net heart prediction. Ensures massive context, 0 artificial padding, and 0 distortion.\n\n")
        f.write("## 3. Final Measurements\n")
        f.write(f"V3 Background Sensitivity: {avg_new_diff:.3f} (Old was {avg_old_diff:.3f}, V1 was 0.221, V2 was 0.124)\n")
        f.write(f"V3 Average Area Removed: {avg_area:.2f}% (V1 was 57.38%, V2 was 43.29%)\n")
        f.write(f"V3 Average Black Pixels Before: {avg_black_before:.2f}%\n")
        f.write(f"V3 Average Black Pixels After: {avg_black_after:.2f}% (V1 was 18.99%, V2 was 41.97%)\n")
        f.write(f"V3 Unsafe Crops (>40% black): {unsafe} (V2 was 6)\n")
        f.write(f"V3 Fallbacks: {fallbacks} (V2 was 14)\n")
        f.write(f"V3 Heart Activation: {avg_heart:.2f}% (V2 was 7.74%)\n")
        f.write(f"V3 Non-Heart Activation: {avg_non_heart:.2f}% (V2 was 92.26%)\n")
        f.write(f"V3 Border Activation: {avg_border:.2f}%\n\n")
        
        f.write("## 4. Details per Image\n")
        for s in stats:
            f.write(f"- {s['Name']}: UNet={s['UNet Status']}, Fallback={s['Fallback']}, Black={s['Black % After']:.1f}%, Area Removed={s['Area Removed %']:.1f}%\n")
            
        f.write(f"\nFINAL STATUS:\n[{decision}]\n")

    print(f"\nReport written to {report}")
    print("\n--- Summary ---")
    print(f"V3 Average Area Removed: {avg_area:.2f}%")
    print(f"V3 Average Black Pixels Before: {avg_black_before:.2f}%")
    print(f"V3 Average Black Pixels After: {avg_black_after:.2f}%")
    print(f"V3 Unsafe Crops: {unsafe}")
    print(f"V3 Fallbacks: {fallbacks}")
    print(f"V3 Background Sensitivity: {avg_new_diff:.3f}")
    print(f"V3 Heart Activation: {avg_heart:.2f}%")
    print(f"V3 Non-Heart Activation: {avg_non_heart:.2f}%")
    print(f"V3 Border Activation: {avg_border:.2f}%")
    print(f"FINAL STATUS: {decision}")
    print(f"V3 Non-Heart Activation: {avg_non_heart:.2f}%")
    print(f"FINAL STATUS: {decision}")

if __name__ == '__main__':
    main()
