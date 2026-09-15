import os
import sys
import cv2
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.inference.model_loader import ModelManager
from app.inference.heart_pipeline import validate_heart_segmentation

OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'datasets', 'Processed', 'phase19_clean_v3_full')
os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_unet_roi(img_rgb, mgr):
    unet = mgr.get_model('heart_unet')
    if unet is None: return None
    
    h, w = img_rgb.shape[:2]
    diff = abs(h - w)
    top, bottom, left, right = 0, 0, 0, 0
    if h > w:
        left = diff // 2
        right = diff - left
    else:
        top = diff // 2
        bottom = diff - top
    padded = cv2.copyMakeBorder(img_rgb, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0,0,0])
    padded_resized = cv2.resize(padded, (224, 224))
    
    import torch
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

def process_image_v3(img_path, mgr):
    img_bgr = cv2.imread(img_path)
    if img_bgr is None: return None
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    
    h, w = img_rgb.shape[:2]
    orig_area = h * w
    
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
    
    if sq_x < cx: sq_x = cx
    if sq_y < cy: sq_y = cy
    if sq_x + sq_size > cx + cw: sq_x = cx + cw - sq_size
    if sq_y + sq_size > cy + ch: sq_y = cy + ch - sq_size
    
    clean_img = img_rgb[sq_y:sq_y+sq_size, sq_x:sq_x+sq_size]
    clean_img = cv2.resize(clean_img, (224, 224), interpolation=cv2.INTER_LINEAR)
    
    black_after, total_after = count_black_pixels(clean_img)
    black_pct_after = 100.0 * black_after / total_after
    
    if black_pct_after > 40.0 and fallback == "None":
        fallback = "Original Image (Rejected >40% black)"
        sq_size = min(w, h)
        sq_x = (w - sq_size) // 2
        sq_y = (h - sq_size) // 2
        clean_img = img_rgb[sq_y:sq_y+sq_size, sq_x:sq_x+sq_size]
        clean_img = cv2.resize(clean_img, (224, 224), interpolation=cv2.INTER_LINEAR)
        
    return clean_img

def main():
    print("Initializing ModelManager for offline dataset preprocessing...")
    mgr = ModelManager(base_dir=PROJECT_ROOT)
    
    csvs = [
        'expanded_train.csv', 'cardium_train.csv',
        'expanded_val.csv', 'cardium_val.csv',
        'frozen_fecho4d_test.csv', 'cardium_test.csv'
    ]
    
    csv_dir = os.path.join(PROJECT_ROOT, 'datasets', 'Processed', 'expanded_v1')
    
    for csv_file in csvs:
        csv_path = os.path.join(csv_dir, csv_file)
        if not os.path.exists(csv_path):
            print(f"Skipping {csv_file}, not found.")
            continue
            
        print(f"Processing {csv_file}...")
        df = pd.read_csv(csv_path)
        
        new_paths = []
        for idx, row in tqdm(df.iterrows(), total=len(df)):
            orig_path = row['image_path']
            
            # Construct new path preserving directory structure relative to datasets
            try:
                rel_path = os.path.relpath(orig_path, os.path.join(PROJECT_ROOT, 'datasets'))
            except ValueError:
                # If path is already relative or just a filename
                rel_path = orig_path.replace('datasets/', '') if 'datasets/' in orig_path else orig_path
                
            new_path = os.path.join(OUTPUT_DIR, rel_path)
            os.makedirs(os.path.dirname(new_path), exist_ok=True)
            
            # Process only if doesn't exist
            if not os.path.exists(new_path):
                full_orig_path = orig_path if os.path.isabs(orig_path) else os.path.join(PROJECT_ROOT, orig_path)
                clean_img = process_image_v3(full_orig_path, mgr)
                if clean_img is not None:
                    cv2.imwrite(new_path, cv2.cvtColor(clean_img, cv2.COLOR_RGB2BGR))
                else:
                    print(f"Failed to read {full_orig_path}")
            
            # Save relative path for CSV
            new_paths.append(os.path.join('datasets', 'Processed', 'phase19_clean_v3_full', rel_path))
            
        df['image_path'] = new_paths
        df.to_csv(os.path.join(OUTPUT_DIR, csv_file), index=False)
        print(f"Saved updated CSV to {os.path.join(OUTPUT_DIR, csv_file)}")
        
    print("Processing External Holdout Set...")
    ext_dir = os.path.join(PROJECT_ROOT, 'datasets', 'External_Test', 'heart')
    if os.path.exists(ext_dir):
        ext_files = list(Path(ext_dir).rglob('*.png'))
        for p in tqdm(ext_files):
            orig_path = str(p)
            rel_path = os.path.relpath(orig_path, os.path.join(PROJECT_ROOT, 'datasets'))
            new_path = os.path.join(OUTPUT_DIR, rel_path)
            os.makedirs(os.path.dirname(new_path), exist_ok=True)
            if not os.path.exists(new_path):
                clean_img = process_image_v3(orig_path, mgr)
                if clean_img is not None:
                    cv2.imwrite(new_path, cv2.cvtColor(clean_img, cv2.COLOR_RGB2BGR))
                    
    print("Phase 19 Dataset Preparation Complete!")

if __name__ == '__main__':
    main()
