import os
import sys
import json
import hashlib
import cv2
import pandas as pd
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FOCUS_DIR = os.path.join(PROJECT_ROOT, 'datasets', 'External_Test', 'FOCUS')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'heart_external_testing')
os.makedirs(OUTPUT_DIR, exist_ok=True)

def hash_file(filepath):
    h = hashlib.sha256()
    try:
        with open(filepath, 'rb') as f:
            while chunk := f.read(8192):
                h.update(chunk)
    except Exception:
        return None
    return h.hexdigest()

def check_leakage(focus_hashes, focus_map):
    print("Checking internal datasets for leakage (optimized size pre-filtering)...")
    internal_dirs = [
        os.path.join(PROJECT_ROOT, 'datasets', 'Processed'),
        os.path.join(PROJECT_ROOT, 'datasets', 'Raw', 'CARDIUM')
    ]
    
    # Precompute file sizes of all FOCUS images
    focus_sizes = set()
    for paths in focus_map.values():
        for p in paths:
            try:
                focus_sizes.add(os.path.getsize(p))
            except Exception:
                pass
                
    focus_hashes_set = set(focus_hashes)
    leakages = []
    internal_checked = 0
    internal_hashed = 0
    
    for d in internal_dirs:
        if os.path.exists(d):
            for root, _, files in os.walk(d):
                for file in files:
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                        internal_checked += 1
                        fp = os.path.join(root, file)
                        try:
                            sz = os.path.getsize(fp)
                        except Exception:
                            continue
                        if sz in focus_sizes:
                            internal_hashed += 1
                            h = hash_file(fp)
                            if h and h in focus_hashes_set:
                                leakages.extend(focus_map[h])
                        
    report = {
        "focus_images_checked": len(focus_map),
        "internal_files_scanned": internal_checked,
        "internal_files_candidate_hashed": internal_hashed,
        "leakages_found": len(leakages),
        "leaked_files": leakages,
        "status": "PASS" if len(leakages) == 0 else "FAIL"
    }
    with open(os.path.join(OUTPUT_DIR, 'focus_leakage_report.json'), 'w') as f:
        json.dump(report, f, indent=4)
        
    return report

def main():
    print("==================================================")
    print("2. AUDIT FOCUS DATASET & CREATE MANIFEST")
    print("==================================================")
    
    if not os.path.exists(FOCUS_DIR):
        print(f"Error: {FOCUS_DIR} not found.")
        return
        
    formats_found = defaultdict(int)
    dimensions = set()
    corrupted = []
    
    manifest_records = []
    global_hashes = defaultdict(list)
    
    image_count = 0
    ann_count = 0
    
    for split in ['training', 'testing', 'validation']:
        img_dir = os.path.join(FOCUS_DIR, split, 'images')
        ann_rect = os.path.join(FOCUS_DIR, split, 'annfiles_rectangle')
        ann_ell = os.path.join(FOCUS_DIR, split, 'annfiles_ellipse')
        ann_mask = os.path.join(FOCUS_DIR, split, 'annfiles_mask')
        
        if not os.path.exists(img_dir): continue
        
        for img_file in os.listdir(img_dir):
            if img_file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                img_path = os.path.join(img_dir, img_file)
                
                # Check corruption and dims
                try:
                    img = cv2.imread(img_path)
                    if img is None:
                        corrupted.append(img_path)
                        continue
                    h, w, c = img.shape
                    dimensions.add(f"{w}x{h}x{c}")
                except Exception:
                    corrupted.append(img_path)
                    continue
                    
                image_count += 1
                formats_found[Path(img_file).suffix.lower()] += 1
                
                h_val = hash_file(img_path)
                if h_val: global_hashes[h_val].append(img_path)
                
                # Check annotations
                base_name = Path(img_file).stem
                has_ann = False
                for a_dir in [ann_rect, ann_ell, ann_mask]:
                    if os.path.exists(os.path.join(a_dir, base_name + '.txt')):
                        has_ann = True
                        ann_count += 1
                        break
                        
                manifest_records.append({
                    "image_id": base_name,
                    "image_path": os.path.relpath(img_path, PROJECT_ROOT),
                    "case_id": "UNKNOWN",
                    "source": f"FOCUS-{split}",
                    "view": "UNKNOWN",
                    "annotation_available": has_ann,
                    "license": "UNKNOWN",
                    "diagnosis": "UNKNOWN",
                    "notes": ""
                })

    duplicates = 0
    for k, v in global_hashes.items():
        if len(v) > 1:
            duplicates += (len(v) - 1)
            
    print(f"Number of images: {image_count}")
    print(f"Image formats: {dict(formats_found)}")
    print(f"Image dimensions: {dimensions}")
    print(f"Annotations found: {ann_count}")
    print(f"Duplicate images (same hash): {duplicates}")
    print(f"Corrupted images: {len(corrupted)}")
    
    df = pd.DataFrame(manifest_records)
    manifest_path = os.path.join(FOCUS_DIR, 'focus_manifest.csv')
    df.to_csv(manifest_path, index=False)
    print(f"Manifest created: {manifest_path}")
    
    print("\n==================================================")
    print("4. DATA LEAKAGE CHECK")
    print("==================================================")
    report = check_leakage(list(global_hashes.keys()), global_hashes)
    print(f"Leakage status: {report['status']}")
    if report['status'] == 'FAIL':
        print(f"Found {report['leakages_found']} leaked files.")

if __name__ == "__main__":
    main()
