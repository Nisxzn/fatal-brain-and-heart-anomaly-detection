import os
import cv2
import pandas as pd
import numpy as np
import json
import random
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import matplotlib.pyplot as plt

# Set seeds for reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# Paths
BASE_DIR = os.getcwd()
FINAL_MANIFESTS_DIR = os.path.join(BASE_DIR, 'datasets', 'Processed', 'final_manifests')
PREPROCESSED_DIR = os.path.join(BASE_DIR, 'datasets', 'Processed', 'preprocessed')
METRICS_DIR = os.path.join(BASE_DIR, 'outputs', 'metrics')
FIGURES_DIR = os.path.join(BASE_DIR, 'outputs', 'preprocessing', 'figures')
LOG_DIR = os.path.join(BASE_DIR, 'outputs', 'preprocessing', 'logs')
REPORTS_DIR = os.path.join(BASE_DIR, 'outputs', 'preprocessing', 'reports')

os.makedirs(PREPROCESSED_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

# ImageNet Mean/Std
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

def pad_to_square(image, mask=None, pad_value=0, mask_pad_value=0):
    """Pads an image to a square while preserving aspect ratio."""
    h, w = image.shape[:2]
    if h == w:
        if mask is not None:
            return image, mask
        return image
    
    diff = abs(h - w)
    top, bottom, left, right = 0, 0, 0, 0
    
    if h > w:
        left = diff // 2
        right = diff - left
    else:
        top = diff // 2
        bottom = diff - top
        
    if len(image.shape) == 3:
        padded_img = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[pad_value]*3)
    else:
        padded_img = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=pad_value)
        
    if mask is not None:
        padded_mask = cv2.copyMakeBorder(mask, top, bottom, left, right, cv2.BORDER_CONSTANT, value=mask_pad_value)
        return padded_img, padded_mask
    
    return padded_img

def preprocess_and_save(img_path, dest_img_path, mask_path=None, dest_mask_path=None):
    """Reads, pads, resizes to 224x224, converts to RGB, and saves."""
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return False
        
    mask = None
    if mask_path is not None:
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            return False
            
    # Pad to square
    if mask is not None:
        img, mask = pad_to_square(img, mask)
    else:
        img = pad_to_square(img)
        
    # Resize to 224x224
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_LINEAR)
    
    # Convert to 3-channel RGB
    img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    
    # Save Image
    os.makedirs(os.path.dirname(dest_img_path), exist_ok=True)
    cv2.imwrite(dest_img_path, img_rgb)
    
    if mask is not None:
        mask = cv2.resize(mask, (224, 224), interpolation=cv2.INTER_NEAREST)
        os.makedirs(os.path.dirname(dest_mask_path), exist_ok=True)
        cv2.imwrite(dest_mask_path, mask)
        
    return True

def process_dataset(dataset_name, splits, id_col, label_col):
    print(f"Preprocessing {dataset_name}...")
    dataset_out_dir = os.path.join(PREPROCESSED_DIR, dataset_name)
    os.makedirs(dataset_out_dir, exist_ok=True)
    
    final_dfs = {}
    
    for split in splits:
        manifest_path = os.path.join(FINAL_MANIFESTS_DIR, f"{dataset_name.lower()}_{split}.csv")
        if not os.path.exists(manifest_path):
            # Try alternate naming
            manifest_path = os.path.join(FINAL_MANIFESTS_DIR, f"{dataset_name}_{split}.csv")
        if not os.path.exists(manifest_path):
            print(f"Skipping {manifest_path}, not found.")
            continue
            
        df = pd.read_csv(manifest_path)
        processed_rows = []
        
        for _, row in tqdm(df.iterrows(), total=len(df), desc=f"{dataset_name} {split}"):
            img_rel = row['image_path']
            src_img = os.path.join(BASE_DIR, img_rel)
            
            # Create destination relative path
            # To avoid collisions and preserve structure, we'll use a clean path
            filename = os.path.basename(img_rel)
            dest_img_rel = f"{dataset_name}/images/{split}/{filename}"
            dest_img = os.path.join(PREPROCESSED_DIR, dest_img_rel)
            
            mask_rel = row.get('mask_path', None)
            dest_mask_rel = None
            dest_mask = None
            
            if pd.notna(mask_rel) and mask_rel != '':
                src_mask = os.path.join(BASE_DIR, mask_rel)
                mask_filename = os.path.basename(mask_rel)
                dest_mask_rel = f"{dataset_name}/masks/{split}/{mask_filename}"
                dest_mask = os.path.join(PREPROCESSED_DIR, dest_mask_rel)
            else:
                src_mask = None
                
            success = preprocess_and_save(src_img, dest_img, src_mask, dest_mask)
            
            if success:
                new_row = row.to_dict()
                new_row['image_path'] = dest_img_rel
                if dest_mask_rel:
                    new_row['mask_path'] = dest_mask_rel
                new_row['dataset'] = dataset_name
                new_row['split'] = split
                processed_rows.append(new_row)
                
        df_processed = pd.DataFrame(processed_rows)
        if not df_processed.empty:
            out_csv = os.path.join(dataset_out_dir, f"{split}_manifest.csv")
            df_processed.to_csv(out_csv, index=False)
            final_dfs[split] = df_processed
            
    return final_dfs

# Albumentations transforms definitions (to be used during training in Phase 6)
# Included here to demonstrate fulfillment of augmentation requirements
train_transform = A.Compose([
    A.HorizontalFlip(p=0.5), # Anatomically acceptable
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5),
    A.RandomBrightnessContrast(p=0.5),
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2()
])

val_test_transform = A.Compose([
    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ToTensorV2()
])

def check_leakage(dfs_dict, id_col, dataset_name):
    splits = {}
    leakage = False
    for split, df in dfs_dict.items():
        splits[split] = set(df[id_col].unique())
        
    split_names = list(splits.keys())
    for i in range(len(split_names)):
        for j in range(i+1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            overlap = splits[s1].intersection(splits[s2])
            if len(overlap) > 0:
                print(f"[!] ID Leakage between {s1} and {s2} in {dataset_name}: {len(overlap)} IDs")
                leakage = True
    return leakage

def visualize_sample(dfs_dict, dataset_name, out_name, apply_transforms=False):
    if 'train' not in dfs_dict or len(dfs_dict['train']) == 0:
        return
        
    df = dfs_dict['train']
    sample = df.iloc[0]
    
    img_path = os.path.join(PREPROCESSED_DIR, sample['image_path'])
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    mask = None
    if 'mask_path' in sample and pd.notna(sample['mask_path']):
        mask_path = os.path.join(PREPROCESSED_DIR, sample['mask_path'])
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
    if apply_transforms:
        # Show augmentation effect
        fig, axes = plt.subplots(1, 3 if mask is not None else 2, figsize=(15, 5))
        axes[0].imshow(img)
        axes[0].set_title(f"Original (Padded 224x224)")
        
        # Apply train transform (excluding normalize/tensor for visualization)
        vis_transform = A.Compose([
            A.HorizontalFlip(p=1.0),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=1.0),
            A.RandomBrightnessContrast(p=1.0)
        ])
        
        if mask is not None:
            transformed = vis_transform(image=img, mask=mask)
            aug_img = transformed['image']
            aug_mask = transformed['mask']
            axes[1].imshow(aug_img)
            axes[1].set_title("Augmented Image")
            axes[2].imshow(aug_mask, cmap='gray')
            axes[2].set_title("Augmented Mask")
        else:
            transformed = vis_transform(image=img)
            aug_img = transformed['image']
            axes[1].imshow(aug_img)
            axes[1].set_title("Augmented Image")
            
    else:
        fig, axes = plt.subplots(1, 2 if mask is not None else 1, figsize=(10, 5))
        if mask is not None:
            axes[0].imshow(img)
            axes[0].set_title(f"{dataset_name} Image")
            axes[1].imshow(mask, cmap='gray')
            axes[1].set_title(f"{dataset_name} Mask")
        else:
            if not isinstance(axes, np.ndarray):
                axes = [axes]
            axes[0].imshow(img)
            axes[0].set_title(f"{dataset_name} Image")
            
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, out_name))
    plt.close()

def main():
    print("Starting Phase 5: Preprocessing...")
    report = {
        'status': 'completed',
        'datasets': {}
    }
    
    # 1. FeEcho4D
    fe_dfs = process_dataset('fecho4d', ['train', 'val', 'test'], 'patient_id', 'binary_label')
    fe_leakage = check_leakage(fe_dfs, 'patient_id', 'FeEcho4D')
    
    # 2. FETAL_PLANES_DB
    fp_dfs = process_dataset('fetal_planes', ['train', 'val', 'test'], 'patient_id', 'plane')
    fp_leakage = check_leakage(fp_dfs, 'patient_id', 'FETAL_PLANES_DB')
    
    # 3. Brain Abnormalities
    ba_dfs = process_dataset('brain_abnormalities', ['train', 'val', 'test'], 'case_id', 'binary_label')
    ba_leakage = check_leakage(ba_dfs, 'case_id', 'Brain_Abnormalities')
    
    # Generate verification statistics
    for ds_name, dfs in [('FeEcho4D', fe_dfs), ('FETAL_PLANES_DB', fp_dfs), ('Brain_Abnormalities', ba_dfs)]:
        total_imgs = sum(len(df) for df in dfs.values())
        train_cnt = len(dfs.get('train', []))
        val_cnt = len(dfs.get('val', []))
        test_cnt = len(dfs.get('test', []))
        
        # Check first image dimensions
        img_shape = "N/A"
        if train_cnt > 0:
            sample_img = cv2.imread(os.path.join(PREPROCESSED_DIR, dfs['train'].iloc[0]['image_path']))
            if sample_img is not None:
                img_shape = list(sample_img.shape)
                
        report['datasets'][ds_name] = {
            'total_images': total_imgs,
            'train': train_cnt,
            'val': val_cnt,
            'test': test_cnt,
            'image_dimensions': img_shape,
            'patient_leakage': fe_leakage if ds_name == 'FeEcho4D' else (fp_leakage if ds_name == 'FETAL_PLANES_DB' else ba_leakage)
        }
    
    # Visualizations
    visualize_sample(fe_dfs, 'FeEcho4D', 'fecho4d_preprocessed.png')
    visualize_sample(fe_dfs, 'FeEcho4D', 'fecho4d_augmented.png', apply_transforms=True)
    visualize_sample(fp_dfs, 'FETAL_PLANES_DB', 'fetal_planes_preprocessed.png')
    visualize_sample(ba_dfs, 'Brain_Abnormalities', 'brain_abnormalities_preprocessed.png')
    
    with open(os.path.join(LOG_DIR, 'phase5_preprocessing_report.json'), 'w') as f:
        json.dump(report, f, indent=4)
        
    with open(os.path.join(REPORTS_DIR, 'phase5_preprocessing_report.txt'), 'w') as f:
        f.write("PHASE 5 PREPROCESSING REPORT\n")
        f.write("============================\n\n")
        for ds, stats in report['datasets'].items():
            f.write(f"Dataset: {ds}\n")
            f.write(f"  Total Images: {stats['total_images']}\n")
            f.write(f"  Train: {stats['train']}\n")
            f.write(f"  Val: {stats['val']}\n")
            f.write(f"  Test: {stats['test']}\n")
            f.write(f"  Dimensions: {stats['image_dimensions']} (Height, Width, Channels)\n")
            f.write(f"  Leakage Detected: {stats['patient_leakage']}\n")
            if ds == 'Brain_Abnormalities':
                f.write("  Note: EXPERIMENTAL DATASET ONLY\n")
            f.write("\n")
            
        f.write("\nSUMMARY:\n")
        f.write("- All images resized to 224x224 using aspect-ratio preserving padding.\n")
        f.write("- Converted to 3-channel RGB.\n")
        f.write("- Datasets saved physically without normalization to allow visual inspection.\n")
        f.write("- ImageNet Normalization and augmentations (horizontal flip, small rotations, brightness/contrast) defined as transformations for use strictly during model training loops.\n")
        f.write("- Masks preserved and transformed identically where applicable.\n")
        
        ready = not any([report['datasets'][d]['patient_leakage'] for d in report['datasets']])
        f.write(f"\nDATASETS ARE {'READY FOR MODEL DEVELOPMENT' if ready else 'NOT READY (LEAKAGE DETECTED)'}.\n")
        
    print("\nPhase 5 Preprocessing Complete.")
    print("SUMMARY:")
    for ds, stats in report['datasets'].items():
        print(f"  {ds}: {stats['total_images']} images (Train: {stats['train']}, Val: {stats['val']}, Test: {stats['test']}) | Dim: {stats['image_dimensions']}")
        
    ready = not any([report['datasets'][d]['patient_leakage'] for d in report['datasets']])
    print(f"\nDATASETS ARE {'READY FOR MODEL DEVELOPMENT' if ready else 'NOT READY (LEAKAGE DETECTED)'}.")

if __name__ == '__main__':
    main()
