import os
import cv2
import pandas as pd
import numpy as np
import hashlib
import matplotlib.pyplot as plt
import json
from collections import defaultdict
from tqdm import tqdm

# Paths
BASE_DIR = os.getcwd()
SPLITS_DIR = os.path.join(BASE_DIR, 'outputs', 'metrics', 'phase2_splits')
FEECHO4D_DIR = os.path.join(BASE_DIR, 'datasets', 'Processed', 'preprocessed', 'fecho4d')
FINAL_MANIFESTS_DIR = os.path.join(BASE_DIR, 'datasets', 'Processed', 'final_manifests')
METRICS_DIR = os.path.join(BASE_DIR, 'outputs', 'metrics')
FIGURES_DIR = os.path.join(BASE_DIR, 'outputs', 'figures', 'phase4')
LOG_DIR = os.path.join(BASE_DIR, 'outputs', 'logs')

os.makedirs(FINAL_MANIFESTS_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

cleaning_log = []

def log_clean(dataset, filepath, status, reason, orig_split, final_split):
    cleaning_log.append({
        'dataset': dataset,
        'file/image': filepath,
        'status': status,
        'reason': reason,
        'original_split': orig_split,
        'final_split': final_split
    })

def get_hash(filepath):
    hasher = hashlib.md5()
    try:
        with open(filepath, 'rb') as f:
            buf = f.read()
            hasher.update(buf)
        return hasher.hexdigest()
    except:
        return None

def validate_image_file(filepath):
    if not os.path.exists(filepath):
        return False, "File not found"
    if os.path.getsize(filepath) == 0:
        return False, "Zero size"
    
    img = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
    if img is None:
        return False, "Unreadable format"
    if img.size == 0:
        return False, "Zero dimensions"
    if np.any(np.isnan(img)) or np.any(np.isinf(img)):
        return False, "NaN/Inf present"
        
    return True, ""

def process_fecho4d():
    print("Processing FeEcho4D...")
    dfs = []
    
    # Load outliers if exists
    outliers_path = os.path.join(METRICS_DIR, 'phase3_mask_outliers.csv')
    outliers = {}
    if os.path.exists(outliers_path):
        out_df = pd.read_csv(outliers_path)
        for _, row in out_df.iterrows():
            # In outliers, image_path has datasets/Processed/FeEcho4D_reduced/...
            # Let's standardize keys to basename
            basename = os.path.basename(row['image_path'])
            outliers[basename] = row['reason_for_flagging']
            
    stats_data = {'Dataset': 'FeEcho4D'}
            
    for split in ['train', 'val', 'test']:
        split_path = os.path.join(SPLITS_DIR, f'fecho4d_{split}.csv')
        if not os.path.exists(split_path): continue
        df = pd.read_csv(split_path)
        
        valid_rows = []
        for _, row in df.iterrows():
            img_rel = row['image_path']
            mask_rel = row['mask_path']
            
            img_path = os.path.join(FEECHO4D_DIR, img_rel)
            mask_path = os.path.join(FEECHO4D_DIR, mask_rel)
            
            basename = os.path.basename(img_path)
            
            img_valid, img_reason = validate_image_file(img_path)
            mask_valid, mask_reason = validate_image_file(mask_path)
            
            status = 'KEEP'
            reason = ''
            
            if not img_valid:
                status = 'INVALID'
                reason = f"Image: {img_reason}"
            elif not mask_valid:
                status = 'INVALID'
                reason = f"Mask: {mask_reason}"
            else:
                # Check for empty mask
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                if np.sum(mask) == 0:
                    status = 'INVALID'
                    reason = "Empty mask"
                else:
                    # Check outlier flags
                    if basename in outliers:
                        flags = outliers[basename]
                        if 'extremely small' in flags or 'too large' in flags:
                            status = 'REVIEW'
                            reason = flags
                        elif 'disconnected' in flags:
                            status = 'KEEP'  # Valid as per instructions
                            reason = flags
                        else:
                            status = 'REVIEW'
                            reason = flags
            
            log_clean('FeEcho4D', img_rel, status, reason, split, split if status != 'INVALID' else '')
            
            if status != 'INVALID':
                # Apply label policy
                binary_label = 0 if row['diagnosis'] == 'healthy' else 1
                row_dict = row.to_dict()
                row_dict['binary_label'] = binary_label
                row_dict['image_path'] = os.path.normpath(os.path.join('datasets/Processed/preprocessed/fecho4d/images', split, os.path.basename(img_rel))).replace('\\', '/')
                row_dict['mask_path'] = os.path.normpath(os.path.join('datasets/Processed/preprocessed/fecho4d/masks', split, os.path.basename(mask_rel))).replace('\\', '/')
                
                valid_rows.append(row_dict)
                
        df_valid = pd.DataFrame(valid_rows)
        if not df_valid.empty:
            df_valid = df_valid[['image_path', 'mask_path', 'patient_id', 'diagnosis', 'binary_label', 'phase']]
            df_valid.to_csv(os.path.join(FINAL_MANIFESTS_DIR, f'fecho4d_{split}.csv'), index=False)
        dfs.append((split, df_valid))
        
    return dfs

def process_fetal_planes():
    print("Processing FETAL_PLANES_DB...")
    dfs = []
    
    valid_anat_classes = ['Fetal brain', 'Fetal thorax', 'Fetal abdomen', 'Fetal femur', 'Maternal cervix', 'Other']
    
    for split in ['train', 'val', 'test']:
        split_path = os.path.join(SPLITS_DIR, f'fetal_planes_{split}.csv')
        if not os.path.exists(split_path): continue
        df = pd.read_csv(split_path)
        
        valid_rows = []
        for _, row in df.iterrows():
            img_path = os.path.join(BASE_DIR, row['image_path'])
            
            img_valid, img_reason = validate_image_file(img_path)
            status = 'KEEP'
            reason = ''
            
            if not img_valid:
                status = 'INVALID'
                reason = img_reason
            elif row['plane'] not in valid_anat_classes:
                status = 'INVALID'
                reason = f"Invalid plane class: {row['plane']}"
            else:
                if row['plane'] != 'Fetal brain' and row.get('brain_plane', 'Not A Brain') not in ['Not A Brain', 'Other']:
                    # Force correct non-brain label
                    row['brain_plane'] = 'Not A Brain'
            
            log_clean('FETAL_PLANES_DB', row['image_path'], status, reason, split, split if status != 'INVALID' else '')
            
            if status != 'INVALID':
                valid_rows.append(row)
                
        df_valid = pd.DataFrame(valid_rows)
        if not df_valid.empty:
            df_valid = df_valid[['image_path', 'patient_id', 'plane', 'brain_plane']]
            df_valid.to_csv(os.path.join(FINAL_MANIFESTS_DIR, f'fetal_planes_{split}.csv'), index=False)
        dfs.append((split, df_valid))
    return dfs

def process_brain_abnormalities():
    print("Processing Brain Abnormalities...")
    dfs = []
    
    for split in ['train', 'val', 'test']:
        split_path = os.path.join(SPLITS_DIR, f'brain_abnormalities_{split}.csv')
        if not os.path.exists(split_path): continue
        df = pd.read_csv(split_path)
        
        valid_rows = []
        for _, row in df.iterrows():
            img_path = os.path.join(BASE_DIR, row['image_path'])
            
            img_valid, img_reason = validate_image_file(img_path)
            status = 'KEEP'
            reason = ''
            
            if not img_valid:
                status = 'INVALID'
                reason = img_reason
            elif pd.isna(row['case_id']):
                status = 'INVALID'
                reason = "Missing case_id"
                
            log_clean('Brain_Abnormalities', row['image_path'], status, reason, split, split if status != 'INVALID' else '')
            
            if status != 'INVALID':
                row_dict = row.to_dict()
                row_dict['binary_label'] = 0 if row_dict['abnormality_class'].lower() == 'normal' else 1
                valid_rows.append(row_dict)
                
        df_valid = pd.DataFrame(valid_rows)
        if not df_valid.empty:
            df_valid = df_valid[['image_path', 'case_id', 'abnormality_class', 'binary_label', 'is_augmented', 'original_split']]
            df_valid.to_csv(os.path.join(FINAL_MANIFESTS_DIR, f'brain_abnormalities_{split}.csv'), index=False)
        dfs.append((split, df_valid))
    return dfs

def check_leakage(dfs, id_col, dataset_name):
    print(f"Checking leakage for {dataset_name}...")
    splits = {}
    hashes = {}
    leakage = False
    
    for split, df in dfs:
        splits[split] = set(df[id_col].unique())
        
        # Check hashes
        print(f"  Hashing {split} images...")
        for img_path in tqdm(df['image_path']):
            full_path = os.path.join(BASE_DIR, img_path)
            h = get_hash(full_path)
            if h:
                if h in hashes and hashes[h] != split:
                    print(f"  [!] Cross-split hash leakage: {img_path} ({split}) matches image in {hashes[h]}")
                    leakage = True
                hashes[h] = split
                
    # Check id overlap
    split_names = list(splits.keys())
    for i in range(len(split_names)):
        for j in range(i+1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            overlap = splits[s1].intersection(splits[s2])
            if len(overlap) > 0:
                print(f"  [!] ID Leakage between {s1} and {s2}: {len(overlap)} IDs")
                leakage = True
                
    if not leakage:
        print(f"  No leakage found in {dataset_name}.")
    return leakage

def generate_stats(fe_dfs, fp_dfs, ba_dfs):
    stats = []
    
    for df_list, name, id_col, class_col in [(fe_dfs, 'FeEcho4D', 'patient_id', 'diagnosis'), 
                                            (fp_dfs, 'FETAL_PLANES_DB', 'patient_id', 'plane'), 
                                            (ba_dfs, 'Brain_Abnormalities', 'case_id', 'binary_label')]:
        for split, df in df_list:
            n_ids = df[id_col].nunique()
            n_imgs = len(df)
            
            # Count healthy/abnormal
            if name == 'FeEcho4D':
                healthy = len(df[df['binary_label'] == 0])
                abnormal = len(df[df['binary_label'] == 1])
                ed = len(df[df['phase'] == 'ED'])
                es = len(df[df['phase'] == 'ES'])
                extra = f"ED:{ed}|ES:{es}"
            elif name == 'FETAL_PLANES_DB':
                healthy = 'N/A'
                abnormal = 'N/A'
                extra = ''
            else:
                healthy = len(df[df['binary_label'] == 0])
                abnormal = len(df[df['binary_label'] == 1])
                extra = ''
                
            class_dist = dict(df[class_col].value_counts())
            
            # Count invalid/review
            inv_count = len([x for x in cleaning_log if x['dataset'] == name and x['original_split'] == split and x['status'] == 'INVALID'])
            rev_count = len([x for x in cleaning_log if x['dataset'] == name and x['original_split'] == split and x['status'] == 'REVIEW'])
            
            stats.append({
                'Dataset': name,
                'Split': split,
                'Patients/Cases': n_ids,
                'Images': n_imgs,
                'Healthy': healthy,
                'Abnormal': abnormal,
                'Class distribution': str(class_dist),
                'Invalid count': inv_count,
                'Review count': rev_count,
                'Extra': extra
            })
            
    pd.DataFrame(stats).to_csv(os.path.join(METRICS_DIR, 'phase4_final_dataset_statistics.csv'), index=False)

def create_visualizations(fe_dfs, fp_dfs, ba_dfs):
    # Just grab some representative images and plot them.
    # We will pick first image of each category if it exists
    print("Generating Visualizations...")
    
    # FeEcho4D
    if fe_dfs and len(fe_dfs[0][1]) > 0:
        df = fe_dfs[0][1]
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        img_path = os.path.join(BASE_DIR, df.iloc[0]['image_path'])
        mask_path = os.path.join(BASE_DIR, df.iloc[0]['mask_path'])
        axes[0].imshow(cv2.imread(img_path, cv2.IMREAD_GRAYSCALE), cmap='gray')
        axes[0].set_title("FeEcho4D Normal Image")
        axes[1].imshow(cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE), cmap='gray')
        axes[1].set_title("Mask")
        plt.savefig(os.path.join(FIGURES_DIR, 'fecho4d_representative.png'))
        plt.close()

    # Fetal Planes
    if fp_dfs and len(fp_dfs[0][1]) > 0:
        df = fp_dfs[0][1]
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        for i, idx in enumerate(df.index[:2]):
            img_path = os.path.join(BASE_DIR, df.loc[idx, 'image_path'])
            axes[i].imshow(cv2.imread(img_path, cv2.IMREAD_GRAYSCALE), cmap='gray')
            axes[i].set_title(f"Plane: {df.loc[idx, 'plane']}")
        plt.savefig(os.path.join(FIGURES_DIR, 'fetal_planes_representative.png'))
        plt.close()

    # Brain Abnormalities
    if ba_dfs and len(ba_dfs[0][1]) > 0:
        df = ba_dfs[0][1]
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        normals = df[df['binary_label'] == 0]
        abnormals = df[df['binary_label'] == 1]
        
        if not normals.empty:
            axes[0].imshow(cv2.imread(os.path.join(BASE_DIR, normals.iloc[0]['image_path'])))
            axes[0].set_title("Normal Brain")
        if not abnormals.empty:
            axes[1].imshow(cv2.imread(os.path.join(BASE_DIR, abnormals.iloc[0]['image_path'])))
            axes[1].set_title("Abnormal Brain")
        plt.savefig(os.path.join(FIGURES_DIR, 'brain_abnormalities_representative.png'))
        plt.close()

def main():
    print("Starting Phase 4: Data Cleaning...")
    fe_dfs = process_fecho4d()
    fp_dfs = process_fetal_planes()
    ba_dfs = process_brain_abnormalities()
    
    pd.DataFrame(cleaning_log).to_csv(os.path.join(FINAL_MANIFESTS_DIR, 'cleaning_log.csv'), index=False)
    
    leakage_fe = check_leakage(fe_dfs, 'patient_id', 'FeEcho4D')
    leakage_fp = check_leakage(fp_dfs, 'patient_id', 'FETAL_PLANES_DB')
    leakage_ba = check_leakage(ba_dfs, 'case_id', 'Brain_Abnormalities')
    
    if leakage_fe or leakage_fp or leakage_ba:
        print("WARNING: Data Leakage Detected! Do not proceed to training.")
    
    generate_stats(fe_dfs, fp_dfs, ba_dfs)
    create_visualizations(fe_dfs, fp_dfs, ba_dfs)
    
    with open(os.path.join(LOG_DIR, 'phase4_data_cleaning.json'), 'w') as f:
        json.dump({'status': 'completed', 'leakage_fe': leakage_fe, 'leakage_fp': leakage_fp, 'leakage_ba': leakage_ba}, f)
        
    with open(os.path.join(LOG_DIR, 'phase4_data_cleaning.txt'), 'w') as f:
        f.write("PHASE 4 COMPLETE\n\n")
        f.write("FINAL DATA STATUS:\n")
        f.write(f"FeEcho4D: {'NEEDS REVIEW' if leakage_fe else 'READY'}\n")
        f.write(f"FETAL_PLANES_DB: {'NEEDS REVIEW' if leakage_fp else 'READY'}\n")
        f.write(f"Brain abnormalities: {'NEEDS REVIEW' if leakage_ba else 'READY FOR EXPERIMENTAL USE'}\n")
        
    print("\nPHASE 4 COMPLETE")
    print("\nFINAL DATA STATUS:")
    print(f"FeEcho4D: {'NEEDS REVIEW' if leakage_fe else 'READY'}")
    print(f"FETAL_PLANES_DB: {'NEEDS REVIEW' if leakage_fp else 'READY'}")
    print(f"Brain abnormalities: {'NEEDS REVIEW' if leakage_ba else 'READY FOR EXPERIMENTAL USE'}")

if __name__ == '__main__':
    main()
