#!/usr/bin/env python3
"""
Phase 2: Data Cleaning, Case Recovery & Leakage-Safe Splitting
Author: Antigravity Assistant
Description:
    Implements patient-level and case-level splitting, manifest generation,
    and cross-dataset safety checks for the Fatel2 project.
"""

import os
import sys
import glob
import re
import csv
import json
import shutil
import hashlib
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import yaml

# =====================================================================
# UTILITIES
# =====================================================================
def get_file_hash(filepath, block_size=65536):
    hasher = hashlib.md5()
    try:
        with open(filepath, 'rb') as f:
            for chunk in iter(lambda: f.read(block_size), b''):
                hasher.update(chunk)
    except Exception:
        pass
    return hasher.hexdigest()

def load_config():
    with open("configs/paths.yaml", "r") as f:
        return yaml.safe_load(f)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)

# =====================================================================
# DATASET A: FeEcho4D
# =====================================================================
def process_fecho4d(config):
    print("\n--- Processing FeEcho4D ---")
    img_meta_path = config['datasets']['processed']['image_metadata_csv']
    df = pd.read_csv(img_meta_path)
    
    # 1. Verify required columns
    required = ['patient_id', 'diagnosis', 'phase', 'image_path', 'mask_path']
    for req in required:
        if req not in df.columns:
            raise ValueError(f"Missing column {req} in FeEcho4D metadata.")
    
    # 2. Map binary label: Healthy = 0, CHD = 1
    df['binary_label'] = df['diagnosis'].apply(lambda x: 0 if x.lower() == 'healthy' else 1)
    
    # 3. Patient-level split
    patients = df[['patient_id', 'binary_label']].drop_duplicates()
    
    # 70/15/15 split. With only 52 patients, stratified split might fail if class size < 3.
    # We have 5 abnormal patients (ToF+dTGA).
    # Stratification might be tough, but let's try. 
    try:
        train_p, test_val_p = train_test_split(patients, test_size=0.30, random_state=42, stratify=patients['binary_label'])
        val_p, test_p = train_test_split(test_val_p, test_size=0.50, random_state=42, stratify=test_val_p['binary_label'])
    except ValueError:
        print("Warning: Stratified split failed for FeEcho4D, falling back to random split.")
        train_p, test_val_p = train_test_split(patients, test_size=0.30, random_state=42)
        val_p, test_p = train_test_split(test_val_p, test_size=0.50, random_state=42)
        
    train_ids = set(train_p['patient_id'])
    val_ids = set(val_p['patient_id'])
    test_ids = set(test_p['patient_id'])
    
    def get_split(pid):
        if pid in train_ids: return 'train'
        if pid in val_ids: return 'val'
        if pid in test_ids: return 'test'
        return 'unknown'
        
    df['split'] = df['patient_id'].apply(get_split)
    
    # 4. Verify no patient leakage
    assert len(train_ids.intersection(val_ids)) == 0
    assert len(train_ids.intersection(test_ids)) == 0
    assert len(val_ids.intersection(test_ids)) == 0
    
    # 5. Create manifests
    ensure_dir("datasets/Processed/splits")
    manifest_cols = ['image_path', 'mask_path', 'patient_id', 'diagnosis', 'binary_label', 'phase', 'split']
    
    df_train = df[df['split'] == 'train'][manifest_cols]
    df_val = df[df['split'] == 'val'][manifest_cols]
    df_test = df[df['split'] == 'test'][manifest_cols]
    
    df_train.to_csv("datasets/Processed/splits/fecho4d_train.csv", index=False)
    df_val.to_csv("datasets/Processed/splits/fecho4d_val.csv", index=False)
    df_test.to_csv("datasets/Processed/splits/fecho4d_test.csv", index=False)
    
    print(f"FeEcho4D Split - Train: {len(df_train)} imgs ({len(train_ids)} pats), Val: {len(df_val)} imgs ({len(val_ids)} pats), Test: {len(df_test)} imgs ({len(test_ids)} pats)")
    
    return {
        "train_patients": len(train_ids), "val_patients": len(val_ids), "test_patients": len(test_ids),
        "train_images": len(df_train), "val_images": len(df_val), "test_images": len(df_test),
        "train_chd_patients": int(train_p['binary_label'].sum()),
        "val_chd_patients": int(val_p['binary_label'].sum()),
        "test_chd_patients": int(test_p['binary_label'].sum())
    }, list(df['image_path'])

# =====================================================================
# DATASET B: FETAL_PLANES_DB
# =====================================================================
def process_fetal_planes(config):
    print("\n--- Processing FETAL_PLANES_DB ---")
    csv_path = os.path.join(config['datasets']['raw']['fetal_planes_db'], "FETAL_PLANES_DB_data.csv")
    with open(csv_path, 'r', encoding='utf-8', errors='ignore') as f:
        delim = ';' if ';' in f.readline() else ','
    df = pd.read_csv(csv_path, sep=delim)
    df.columns = [c.strip() for c in df.columns]
    
    # Map paths
    img_dir = os.path.join(config['datasets']['raw']['fetal_planes_db'], "Images")
    df['image_path'] = df['Image_name'].apply(lambda x: os.path.join(img_dir, f"{x}.png").replace("\\", "/"))
    df['patient_id'] = df['Patient_num']
    df['plane'] = df['Plane']
    df['brain_plane'] = df['Brain_plane']
    
    # 3. Patient-level split
    patients = df[['patient_id']].drop_duplicates()
    
    train_p, test_val_p = train_test_split(patients, test_size=0.30, random_state=42)
    val_p, test_p = train_test_split(test_val_p, test_size=0.50, random_state=42)
    
    train_ids = set(train_p['patient_id'])
    val_ids = set(val_p['patient_id'])
    test_ids = set(test_p['patient_id'])
    
    def get_split(pid):
        if pid in train_ids: return 'train'
        if pid in val_ids: return 'val'
        if pid in test_ids: return 'test'
        return 'unknown'
        
    df['split'] = df['patient_id'].apply(get_split)
    
    # Leakage check
    assert len(train_ids.intersection(val_ids)) == 0
    assert len(train_ids.intersection(test_ids)) == 0
    
    manifest_cols = ['image_path', 'patient_id', 'plane', 'brain_plane', 'split']
    df_train = df[df['split'] == 'train'][manifest_cols]
    df_val = df[df['split'] == 'val'][manifest_cols]
    df_test = df[df['split'] == 'test'][manifest_cols]
    
    df_train.to_csv("datasets/Processed/splits/fetal_planes_train.csv", index=False)
    df_val.to_csv("datasets/Processed/splits/fetal_planes_val.csv", index=False)
    df_test.to_csv("datasets/Processed/splits/fetal_planes_test.csv", index=False)
    
    print(f"FETAL_PLANES_DB Split - Train: {len(df_train)} imgs ({len(train_ids)} pats), Val: {len(df_val)} imgs ({len(val_ids)} pats), Test: {len(df_test)} imgs ({len(test_ids)} pats)")
    
    return {
        "train_patients": len(train_ids), "val_patients": len(val_ids), "test_patients": len(test_ids),
        "train_images": len(df_train), "val_images": len(df_val), "test_images": len(df_test)
    }, list(df['image_path'])

# =====================================================================
# DATASET C: fetal_brain_abnormalities
# =====================================================================
def process_brain_abnormalities(config):
    print("\n--- Processing fetal_brain_abnormalities ---")
    brain_dir = config['datasets']['raw']['fetal_brain_abnormalities']
    
    all_imgs = []
    for s in ['train', 'valid', 'test']:
        s_path = os.path.join(brain_dir, s)
        imgs = glob.glob(os.path.join(s_path, "*", "*.*"))
        all_imgs.extend([x for x in imgs if x.lower().endswith(('.jpg', '.png', '.jpeg'))])
        
    print(f"Found {len(all_imgs)} images.")
    
    # Compute hashes
    file_hashes = defaultdict(list)
    for p in all_imgs:
        h = get_file_hash(p)
        file_hashes[h].append(p)
        
    records = []
    case_clusters = defaultdict(list)
    
    for p in all_imgs:
        fn = os.path.basename(p)
        cls_name = os.path.basename(os.path.dirname(p))
        orig_split = os.path.basename(os.path.dirname(os.path.dirname(p)))
        
        is_aug = "_aug_" in fn.lower()
        h = get_file_hash(p)
        is_dup = len(file_hashes[h]) > 1
        
        clean_name = re.sub(r"^Copy-of-", "", fn, flags=re.IGNORECASE)
        base_match = re.match(r"^(.*?)(?:_aug_\d+)?(?:_png|_jpg)?(?:\.rf\.[a-f0-9]+)?\.(?:jpg|png|jpeg)$", clean_name, re.IGNORECASE)
        base_case = base_match.group(1) if base_match else clean_name
        
        case_clusters[base_case].append({
            'image_path': p.replace("\\", "/"),
            'abnormality_class': cls_name,
            'original_split': orig_split,
            'is_augmented': is_aug,
            'is_duplicate': is_dup,
            'filename': fn,
            'hash': h
        })
        
    # Assign Case IDs and select representatives
    clean_records = []
    case_keys = sorted(list(case_clusters.keys()))
    
    clean_out_dir = "datasets/Processed/brain_abnormalities_clean"
    ensure_dir(clean_out_dir)
    
    case_data = []
    for i, base_case in enumerate(case_keys):
        case_id = f"BRAIN_CASE_{i+1:04d}"
        cluster = case_clusters[base_case]
        
        # Select representative
        non_aug = [x for x in cluster if not x['is_augmented'] and not x['filename'].lower().startswith("copy-of")]
        if non_aug:
            rep = sorted(non_aug, key=lambda x: x['filename'])[0]
            sel_method = "Original unaugmented file"
        else:
            rep = sorted(cluster, key=lambda x: x['filename'])[0]
            sel_method = "Deterministic fallback (alphabetical)"
            
        binary_label = 0 if rep['abnormality_class'].lower() == 'normal' else 1
        
        # Save to clean dir
        ext = os.path.splitext(rep['image_path'])[1]
        clean_path = os.path.join(clean_out_dir, f"{case_id}{ext}").replace("\\", "/")
        shutil.copy2(rep['image_path'], clean_path)
        
        case_record = {
            'case_id': case_id,
            'abnormality_class': rep['abnormality_class'],
            'binary_label': binary_label,
            'original_split': rep['original_split'],
            'is_augmented': rep['is_augmented'],
            'is_duplicate': rep['is_duplicate'],
            'representative_selection_method': sel_method,
            'original_image_path': rep['image_path'],
            'image_path': clean_path
        }
        clean_records.append(case_record)
        
    df_clean = pd.DataFrame(clean_records)
    
    # Case-level split 70/15/15
    # Do not stratify to avoid failure on small classes
    train_c, test_val_c = train_test_split(df_clean, test_size=0.30, random_state=42)
    val_c, test_c = train_test_split(test_val_c, test_size=0.50, random_state=42)
    
    train_ids = set(train_c['case_id'])
    val_ids = set(val_c['case_id'])
    test_ids = set(test_c['case_id'])
    
    df_clean['split'] = df_clean['case_id'].apply(lambda x: 'train' if x in train_ids else ('val' if x in val_ids else 'test'))
    
    # Leakage check
    assert len(train_ids.intersection(val_ids)) == 0
    assert len(train_ids.intersection(test_ids)) == 0
    
    manifest_cols = ['image_path', 'case_id', 'abnormality_class', 'binary_label', 'original_split', 'is_augmented', 'is_duplicate', 'representative_selection_method', 'split']
    
    df_train = df_clean[df_clean['split'] == 'train'][manifest_cols]
    df_val = df_clean[df_clean['split'] == 'val'][manifest_cols]
    df_test = df_clean[df_clean['split'] == 'test'][manifest_cols]
    
    df_train.to_csv("datasets/Processed/splits/brain_abnormalities_train.csv", index=False)
    df_val.to_csv("datasets/Processed/splits/brain_abnormalities_val.csv", index=False)
    df_test.to_csv("datasets/Processed/splits/brain_abnormalities_test.csv", index=False)
    
    print(f"Brain Abnormalities Split - Train: {len(df_train)} cases, Val: {len(df_val)} cases, Test: {len(df_test)} cases")
    
    return {
        "total_images_original": len(all_imgs),
        "total_case_clusters": len(case_clusters),
        "train_cases": len(train_ids),
        "val_cases": len(val_ids),
        "test_cases": len(test_ids)
    }, list(df_clean['original_image_path'])

# =====================================================================
# CROSS-DATASET CHECK
# =====================================================================
def check_cross_dataset_leakage(fecho_paths, planes_paths, brain_paths):
    print("\n--- Checking Cross-Dataset Duplicate Hashes ---")
    
    def get_hashes(paths):
        hashes = {}
        for p in paths:
            if os.path.exists(p):
                hashes[get_file_hash(p)] = p
        return hashes
        
    fecho_hashes = get_hashes(fecho_paths)
    planes_hashes = get_hashes(planes_paths)
    brain_hashes = get_hashes(brain_paths)
    
    f_p_leak = set(fecho_hashes.keys()).intersection(set(planes_hashes.keys()))
    f_b_leak = set(fecho_hashes.keys()).intersection(set(brain_hashes.keys()))
    p_b_leak = set(planes_hashes.keys()).intersection(set(brain_hashes.keys()))
    
    print(f"FeEcho4D vs FETAL_PLANES_DB exact hash matches: {len(f_p_leak)}")
    print(f"FeEcho4D vs brain abnormalities exact hash matches: {len(f_b_leak)}")
    print(f"FETAL_PLANES_DB vs brain abnormalities exact hash matches: {len(p_b_leak)}")
    
    return {
        "fecho4d_vs_fetal_planes": len(f_p_leak),
        "fecho4d_vs_brain_abnormalities": len(f_b_leak),
        "fetal_planes_vs_brain_abnormalities": len(p_b_leak)
    }

# =====================================================================
# PLOTTING
# =====================================================================
def plot_distributions(fecho_stats, planes_stats, brain_stats):
    ensure_dir("outputs/figures/phase2")
    
    # 1. FeEcho4D
    fig, ax = plt.subplots(figsize=(6,4))
    splits = ['Train', 'Val', 'Test']
    counts = [fecho_stats['train_patients'], fecho_stats['val_patients'], fecho_stats['test_patients']]
    ax.bar(splits, counts, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    ax.set_title("FeEcho4D Patient Split Distribution")
    ax.set_ylabel("Patients")
    for i, v in enumerate(counts):
        ax.text(i, v + 0.5, str(v), ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig("outputs/figures/phase2/fecho4d_split_distribution.png")
    plt.close()
    
    # 2. FETAL_PLANES_DB
    fig, ax = plt.subplots(figsize=(6,4))
    counts = [planes_stats['train_patients'], planes_stats['val_patients'], planes_stats['test_patients']]
    ax.bar(splits, counts, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    ax.set_title("FETAL_PLANES_DB Patient Split Distribution")
    ax.set_ylabel("Patients")
    for i, v in enumerate(counts):
        ax.text(i, v + 5, str(v), ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig("outputs/figures/phase2/fetal_planes_split_distribution.png")
    plt.close()
    
    # 3. Brain Abnormalities
    fig, ax = plt.subplots(figsize=(6,4))
    counts = [brain_stats['train_cases'], brain_stats['val_cases'], brain_stats['test_cases']]
    ax.bar(splits, counts, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
    ax.set_title("Brain Abnormalities Case Split Distribution")
    ax.set_ylabel("Cases")
    for i, v in enumerate(counts):
        ax.text(i, v + 5, str(v), ha='center', fontweight='bold')
    plt.tight_layout()
    plt.savefig("outputs/figures/phase2/brain_abnormalities_split_distribution.png")
    plt.close()

# =====================================================================
# MAIN
# =====================================================================
def main():
    config = load_config()
    
    fecho_stats, fecho_paths = process_fecho4d(config)
    planes_stats, planes_paths = process_fetal_planes(config)
    brain_stats, brain_paths = process_brain_abnormalities(config)
    
    leakage_stats = check_cross_dataset_leakage(fecho_paths, planes_paths, brain_paths)
    
    plot_distributions(fecho_stats, planes_stats, brain_stats)
    
    report = {
        "fecho4d": fecho_stats,
        "fetal_planes": planes_stats,
        "brain_abnormalities": brain_stats,
        "cross_dataset_leakage": leakage_stats
    }
    
    ensure_dir("outputs/logs")
    with open("outputs/logs/phase2_data_preparation.json", "w") as f:
        json.dump(report, f, indent=4)
        
    report_txt = f"""==================================================
PHASE 2 DATA PREPARATION REPORT
==================================================

1. Original dataset counts:
   - FeEcho4D (images): {fecho_stats['train_images'] + fecho_stats['val_images'] + fecho_stats['test_images']}
   - FETAL_PLANES_DB (images): {planes_stats['train_images'] + planes_stats['val_images'] + planes_stats['test_images']}
   - fetal_brain_abnormalities (images): {brain_stats['total_images_original']}

2. Clean/derived dataset counts:
   - Brain abnormalities recovered cases: {brain_stats['total_case_clusters']}

5. Recovered case clusters: {brain_stats['total_case_clusters']}
6. Representative brain images retained: {brain_stats['total_case_clusters']}

7. Train/validation/test counts:
   - FeEcho4D images: {fecho_stats['train_images']}/{fecho_stats['val_images']}/{fecho_stats['test_images']}
   - Planes images: {planes_stats['train_images']}/{planes_stats['val_images']}/{planes_stats['test_images']}
   - Brain cases: {brain_stats['train_cases']}/{brain_stats['val_cases']}/{brain_stats['test_cases']}

8. Patient counts per split:
   - FeEcho4D: {fecho_stats['train_patients']} Train, {fecho_stats['val_patients']} Val, {fecho_stats['test_patients']} Test
   - Planes: {planes_stats['train_patients']} Train, {planes_stats['val_patients']} Val, {planes_stats['test_patients']} Test

9. Case counts per split (Brain):
   - {brain_stats['train_cases']} Train, {brain_stats['val_cases']} Val, {brain_stats['test_cases']} Test
   "Case-level split was used because reliable patient IDs were unavailable."

11. Leakage verification:
   - Cross-split patient leakage in FeEcho4D: 0
   - Cross-split patient leakage in FETAL_PLANES_DB: 0
   - Cross-split case leakage in Brain: 0
   - Cross-dataset exact hash duplicates:
     * FeEcho4D vs Planes: {leakage_stats['fecho4d_vs_fetal_planes']}
     * FeEcho4D vs Brain: {leakage_stats['fecho4d_vs_brain_abnormalities']}
     * Planes vs Brain: {leakage_stats['fetal_planes_vs_brain_abnormalities']}

13. Final recommendation for each dataset:
   FeEcho4D: PRIMARY — heart segmentation + CHD classification
   FETAL_PLANES_DB: PRIMARY — anatomical plane + fetal brain plane classification
   fetal_brain_abnormalities: SECONDARY/EXPERIMENTAL — brain abnormality classification

PHASE 2 COMPLETE
"""

    with open("outputs/logs/phase2_data_preparation.txt", "w") as f:
        f.write(report_txt)
        
    print("\n" + report_txt)

if __name__ == "__main__":
    main()
