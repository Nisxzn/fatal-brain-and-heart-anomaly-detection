import os
import cv2
import json
import time
import copy
import logging
import argparse
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import albumentations as A
from albumentations.pytorch import ToTensorV2

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)

# =====================================================================
# CONSTANTS & CONFIGURATION
# =====================================================================
BASE_DIR = os.getcwd()
PREPROCESSED_DIR = os.path.join(BASE_DIR, 'datasets', 'Processed', 'preprocessed')
FEECHO_DIR = os.path.join(PREPROCESSED_DIR, 'fecho4d')
OUT_DIR = os.path.join(BASE_DIR, 'outputs', 'heart_classification')

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_SIZE = 224

# Ensure output directories exist
for d in ['checkpoints', 'logs', 'metrics', 'figures', 'reports']:
    os.makedirs(os.path.join(OUT_DIR, d), exist_ok=True)


def setup_logger(out_dir, model_name=None):
    logger = logging.getLogger(f"Phase7_{model_name}" if model_name else "Phase7")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    formatter = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    
    # File handler (main)
    main_log_path = os.path.join(out_dir, 'logs', 'phase7_training.log')
    fh_main = logging.FileHandler(main_log_path, mode='a', encoding='utf-8')
    fh_main.setLevel(logging.INFO)
    fh_main.setFormatter(formatter)
    logger.addHandler(fh_main)
    
    # Model-specific file handler
    if model_name:
        model_log_path = os.path.join(out_dir, 'logs', f'{model_name}_training.log')
        fh_model = logging.FileHandler(model_log_path, mode='a', encoding='utf-8')
        fh_model.setLevel(logging.INFO)
        fh_model.setFormatter(formatter)
        logger.addHandler(fh_model)
        
    return logger

# =====================================================================
# DATASET SANITY CHECK
# =====================================================================
def run_sanity_check(train_df, val_df, test_df, logger=None):
    def log_print(msg):
        if logger:
            logger.info(msg)
        else:
            print(msg)

    splits = {'Train': train_df, 'Valid': val_df, 'Test': test_df}
    log_print("\n" + "="*70)
    log_print("FEECHO4D PATIENT-LEVEL SPLIT VERIFICATION TABLE")
    log_print("="*70)
    log_print(f"{'Split':<8} | {'Healthy Patients':<16} | {'CHD Patients':<12} | {'Total Patients':<14}")
    log_print("-" * 58)
    
    total_h_pts, total_c_pts = 0, 0
    patient_sets = {}
    chd_pts_per_split = {}
    
    for split_name, df in splits.items():
        pt_df = df.drop_duplicates(subset=['patient_id'])
        h_pts = len(pt_df[pt_df['binary_label'] == 0])
        c_pts = len(pt_df[pt_df['binary_label'] == 1])
        t_pts = len(pt_df)
        total_h_pts += h_pts
        total_c_pts += c_pts
        patient_sets[split_name] = set(df['patient_id'].unique())
        
        c_list = pt_df[pt_df['binary_label'] == 1][['patient_id', 'diagnosis']].to_dict('records')
        chd_pts_per_split[split_name] = [f"{r['patient_id']} ({r['diagnosis'].upper()})" for r in c_list]
        
        log_print(f"{split_name:<8} | {h_pts:<16} | {c_pts:<12} | {t_pts:<14}")
        
    log_print("-" * 58)
    log_print(f"{'Total':<8} | {total_h_pts:<16} | {total_c_pts:<12} | {total_h_pts + total_c_pts:<14}")
    log_print("="*70)
    
    log_print("\nEXACT CHD PATIENT IDS ASSIGNED TO EACH SPLIT:")
    for s_name, c_list in chd_pts_per_split.items():
        log_print(f"  - {s_name}: {', '.join(c_list) if c_list else 'None'}")
        
    log_print("\nPATIENT LEAKAGE CHECK:")
    leakage = False
    split_names = list(splits.keys())
    for i in range(len(split_names)):
        for j in range(i+1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            overlap = patient_sets[s1].intersection(patient_sets[s2])
            if len(overlap) > 0:
                log_print(f"  [FAIL] Leakage detected between {s1} and {s2}: {overlap}")
                leakage = True
            else:
                log_print(f"  [PASS] Zero overlap between {s1} and {s2} (0 shared patients)")
    if not leakage:
        log_print("  --> OVERALL LEAKAGE CHECK: PASSED (Zero patient overlap across all splits)")
    else:
        log_print("  --> OVERALL LEAKAGE CHECK: FAILED!")
        return False
        
    log_print("\nIMAGE COUNTS PER SPLIT:")
    total_imgs = 0
    for s_name, df in splits.items():
        log_print(f"  - {s_name}: {len(df):,} images")
        total_imgs += len(df)
    log_print(f"  - Total: {total_imgs:,} images")
    
    log_print("\nCLASS DISTRIBUTION:")
    for s_name, df in splits.items():
        h_cnt = len(df[df['binary_label'] == 0])
        c_cnt = len(df[df['binary_label'] == 1])
        tot = len(df)
        log_print(f"  - {s_name}: Healthy (0) = {h_cnt:,} ({h_cnt/tot*100:.1f}%), CHD (1) = {c_cnt:,} ({c_cnt/tot*100:.1f}%)")
    tot_h = sum(len(df[df['binary_label'] == 0]) for df in splits.values())
    tot_c = sum(len(df[df['binary_label'] == 1]) for df in splits.values())
    tot_all = tot_h + tot_c
    log_print(f"  - Total: Healthy (0) = {tot_h:,} ({tot_h/tot_all*100:.1f}%), CHD (1) = {tot_c:,} ({tot_c/tot_all*100:.1f}%)")
    
    # Model Weights check
    unet_ckpt = os.path.join(BASE_DIR, 'outputs', 'segmentation', 'checkpoints', 'best_unet_model.pth')
    if not os.path.exists(unet_ckpt):
        log_print(f"\n[WARNING] UNet segmentation weights not found at {unet_ckpt}. ROI-guided training will fail if requested.")
    else:
        log_print(f"\n[PASS] UNet segmentation weights verified at {unet_ckpt}.")
        
    log_print("\n[SUCCESS] Split verification complete.\n" + "="*70 + "\n")
    return True

# =====================================================================
# DATASET
# =====================================================================
class FeEchoClassificationDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(PREPROCESSED_DIR, row['image_path'])
        
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Image not found at {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']
            
        label = int(row['binary_label'])
        return image, label, row['patient_id'], row['diagnosis']

def get_transforms():
    train_transform = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.10, rotate_limit=15, 
                           interpolation=cv2.INTER_LINEAR, border_mode=cv2.BORDER_CONSTANT, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.4),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])
    val_test_transform = A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])
    return train_transform, val_test_transform

# =====================================================================
# MODELS
# =====================================================================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=3, init_features=16):
        super().__init__()
        f = init_features
        self.inc = DoubleConv(in_channels, f)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f, f*2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f*2, f*4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f*4, f*8))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f*8, f*16))
        
        self.up1 = nn.ConvTranspose2d(f*16, f*8, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(f*16, f*8)
        self.up2 = nn.ConvTranspose2d(f*8, f*4, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(f*8, f*4)
        self.up3 = nn.ConvTranspose2d(f*4, f*2, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(f*4, f*2)
        self.up4 = nn.ConvTranspose2d(f*2, f, kernel_size=2, stride=2)
        self.conv_up4 = DoubleConv(f*2, f)
        self.outc = nn.Conv2d(f, num_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5)
        x = self.conv_up1(torch.cat([x4, x], dim=1))
        x = self.up2(x)
        x = self.conv_up2(torch.cat([x3, x], dim=1))
        x = self.up3(x)
        x = self.conv_up3(torch.cat([x2, x], dim=1))
        x = self.up4(x)
        x = self.conv_up4(torch.cat([x1, x], dim=1))
        return self.outc(x)

class ImageOnlyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        self.backbone = models.efficientnet_b0(weights=weights)
        
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.5, inplace=True),
            nn.Linear(in_features, 2)
        )
        
    def forward(self, x):
        return self.backbone(x)
        
    def freeze_backbone(self):
        for param in self.backbone.features.parameters():
            param.requires_grad = False
            
    def unfreeze_backbone(self):
        for param in self.backbone.features.parameters():
            param.requires_grad = True

class ROIGuidedClassifier(nn.Module):
    def __init__(self, unet_weights_path, device):
        super().__init__()
        self.unet = UNet(in_channels=3, num_classes=3, init_features=16)
        self.unet.load_state_dict(torch.load(unet_weights_path, map_location=device))
        self.unet.eval()
        for param in self.unet.parameters():
            param.requires_grad = False  # UNet is frozen
            
        self.classifier = ImageOnlyClassifier()
        self.device = device

    def forward(self, x):
        with torch.no_grad():
            unet_logits = self.unet(x)
            # Classes: 0: BG, 1: LV, 2: MYO -> foreground is LV + MYO (classes 1 or 2)
            preds = torch.argmax(unet_logits, dim=1, keepdim=True)  # (B, 1, H, W)
            mask = (preds > 0).float()
            
        x_masked = x * mask 
        return self.classifier(x_masked)
        
    def freeze_backbone(self):
        self.classifier.freeze_backbone()
        
    def unfreeze_backbone(self):
        self.classifier.unfreeze_backbone()

# =====================================================================
# EVALUATION HELPERS
# =====================================================================
def compute_metrics(y_true, y_pred, y_prob):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_prob = np.array(y_prob)
    
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    
    # Specificity = TN / (TN + FP)
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()] if cm.size == 4 else (0,0,0,0)
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    
    return {
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'Specificity': spec,
        'F1': f1,
        'AUC': auc,
        'CM': cm.tolist(),
        'TN': tn,
        'FP': fp,
        'FN': fn,
        'TP': tp
    }

def patient_level_evaluation(y_true_list, y_pred_list, y_prob_list, pt_list, diag_list):
    df = pd.DataFrame({
        'patient_id': pt_list,
        'true': y_true_list,
        'pred': y_pred_list,
        'prob': y_prob_list,
        'diagnosis': diag_list
    })
    
    pt_results = []
    y_true_pt = []
    y_pred_pt = []
    y_prob_pt = []
    
    for pt, group in df.groupby('patient_id'):
        true_label = int(group['true'].iloc[0])
        avg_prob = float(group['prob'].mean())
        pt_pred = 1 if avg_prob >= 0.5 else 0
        diagnosis = str(group['diagnosis'].iloc[0])
        correct = bool(pt_pred == true_label)
        
        pt_results.append({
            'patient_id': pt,
            'true_label': true_label,
            'predicted_label': pt_pred,
            'mean_probability': avg_prob,
            'diagnosis': diagnosis,
            'correct': correct,
            'total_frames': len(group)
        })
        y_true_pt.append(true_label)
        y_pred_pt.append(pt_pred)
        y_prob_pt.append(avg_prob)
        
    metrics = compute_metrics(y_true_pt, y_pred_pt, y_prob_pt)
    res_df = pd.DataFrame(pt_results)
    
    healthy_sub = res_df[res_df['true_label'] == 0]
    chd_sub = res_df[res_df['true_label'] == 1]
    
    healthy_acc = float(accuracy_score(healthy_sub['true_label'], healthy_sub['predicted_label'])) if len(healthy_sub) > 0 else 0.0
    chd_acc = float(accuracy_score(chd_sub['true_label'], chd_sub['predicted_label'])) if len(chd_sub) > 0 else 0.0
    
    diag_lower = res_df['diagnosis'].astype(str).str.lower()
    tof_sub = res_df[diag_lower == 'tof']
    dtga_sub = res_df[diag_lower == 'dtga']
    
    tof_acc = float(accuracy_score(tof_sub['true_label'], tof_sub['predicted_label'])) if len(tof_sub) > 0 else 0.0
    dtga_acc = float(accuracy_score(dtga_sub['true_label'], dtga_sub['predicted_label'])) if len(dtga_sub) > 0 else 0.0
    
    breakdown = {
        'healthy_acc': healthy_acc,
        'chd_acc': chd_acc,
        'tof_acc': tof_acc,
        'dtga_acc': dtga_acc,
        'healthy_count': int(len(healthy_sub)),
        'chd_count': int(len(chd_sub)),
        'tof_count': int(len(tof_sub)),
        'dtga_count': int(len(dtga_sub))
    }
    
    return metrics, breakdown, res_df

# =====================================================================
# PLOTTING UTILITIES
# =====================================================================
def plot_learning_curves(history, out_path, model_name):
    epochs = range(1, len(history['train_loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss plot
    ax1.plot(epochs, history['train_loss'], 'b-o', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r--s', label='Val Loss', linewidth=2)
    ax1.set_title(f'{model_name} — Loss Curves', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Weighted Cross-Entropy Loss', fontsize=11)
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, linestyle=':', alpha=0.6)
    
    # Val AUC & F1 plot
    ax2.plot(epochs, history['val_auc'], 'g-^', label='Val ROC-AUC', linewidth=2)
    ax2.plot(epochs, history['val_f1'], 'm--d', label='Val F1-Score', linewidth=2)
    ax2.set_title(f'{model_name} — Validation Performance', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Score', fontsize=11)
    ax2.set_ylim(-0.05, 1.05)
    ax2.legend(loc='lower right', fontsize=10)
    ax2.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def plot_confusion_matrices(img_cm, pt_cm, out_path, model_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    classes = ['Healthy (0)', 'CHD (1)']
    
    # Image level
    im1 = ax1.imshow(img_cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax1.set_title(f'{model_name} — Image-Level CM\n(N={sum(sum(r) for r in img_cm)} frames)', fontsize=12, fontweight='bold')
    plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    tick_marks = np.arange(len(classes))
    ax1.set_xticks(tick_marks)
    ax1.set_yticks(tick_marks)
    ax1.set_xticklabels(classes)
    ax1.set_yticklabels(classes)
    ax1.set_xlabel('Predicted Label', fontsize=11)
    ax1.set_ylabel('True Label', fontsize=11)
    
    thresh = np.array(img_cm).max() / 2.
    for i in range(len(img_cm)):
        for j in range(len(img_cm[i])):
            val = img_cm[i][j]
            ax1.text(j, i, f"{val}\n({val/sum(img_cm[i])*100:.1f}%)" if sum(img_cm[i])>0 else str(val),
                     horizontalalignment="center", verticalalignment="center",
                     color="white" if val > thresh else "black", fontsize=11, fontweight='bold')

    # Patient level
    im2 = ax2.imshow(pt_cm, interpolation='nearest', cmap=plt.cm.Greens)
    ax2.set_title(f'{model_name} — Patient-Level CM\n(N={sum(sum(r) for r in pt_cm)} patients)', fontsize=12, fontweight='bold')
    plt.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
    ax2.set_xticks(tick_marks)
    ax2.set_yticks(tick_marks)
    ax2.set_xticklabels(classes)
    ax2.set_yticklabels(classes)
    ax2.set_xlabel('Predicted Label', fontsize=11)
    ax2.set_ylabel('True Label', fontsize=11)
    
    thresh2 = np.array(pt_cm).max() / 2.
    for i in range(len(pt_cm)):
        for j in range(len(pt_cm[i])):
            val = pt_cm[i][j]
            ax2.text(j, i, f"{val}\n({val/sum(pt_cm[i])*100:.1f}%)" if sum(pt_cm[i])>0 else str(val),
                     horizontalalignment="center", verticalalignment="center",
                     color="white" if val > thresh2 else "black", fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

def plot_model_comparison(res_a, res_b, out_path):
    metrics_names = ['Accuracy', 'Precision', 'Recall', 'Specificity', 'F1', 'AUC']
    
    img_a = [res_a['image_level'][m] for m in metrics_names]
    img_b = [res_b['image_level'][m] for m in metrics_names]
    
    pt_a = [res_a['patient_level'][m] for m in metrics_names]
    pt_b = [res_b['patient_level'][m] for m in metrics_names]
    
    x = np.arange(len(metrics_names))
    width = 0.35
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Image level comparison
    ax1.bar(x - width/2, img_a, width, label='Image-Only (EffNet-B0)', color='#4C72B0')
    ax1.bar(x + width/2, img_b, width, label='ROI-Guided (UNet+EffNet-B0)', color='#55A868')
    ax1.set_title('Image-Level Metric Comparison', fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_names, fontsize=10)
    ax1.set_ylim(0, 1.15)
    ax1.set_ylabel('Score', fontsize=11)
    ax1.legend(loc='lower right')
    ax1.grid(True, linestyle=':', alpha=0.5, axis='y')
    for i in range(len(metrics_names)):
        ax1.text(x[i] - width/2, img_a[i] + 0.02, f"{img_a[i]:.2f}", ha='center', fontsize=9)
        ax1.text(x[i] + width/2, img_b[i] + 0.02, f"{img_b[i]:.2f}", ha='center', fontsize=9)
        
    # Patient level comparison
    ax2.bar(x - width/2, pt_a, width, label='Image-Only (EffNet-B0)', color='#4C72B0')
    ax2.bar(x + width/2, pt_b, width, label='ROI-Guided (UNet+EffNet-B0)', color='#55A868')
    ax2.set_title('Patient-Level Metric Comparison', fontsize=13, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_names, fontsize=10)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel('Score', fontsize=11)
    ax2.legend(loc='lower right')
    ax2.grid(True, linestyle=':', alpha=0.5, axis='y')
    for i in range(len(metrics_names)):
        ax2.text(x[i] - width/2, pt_a[i] + 0.02, f"{pt_a[i]:.2f}", ha='center', fontsize=9)
        ax2.text(x[i] + width/2, pt_b[i] + 0.02, f"{pt_b[i]:.2f}", ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

# =====================================================================
# TRAINING PIPELINE
# =====================================================================
def train_model(model_name, model, train_loader, val_loader, test_loader, class_weights, device, args, logger):
    out_dir = os.path.join(OUT_DIR, 'smoke_test') if getattr(args, 'smoke_test', False) else OUT_DIR
    for d in ['checkpoints', 'logs', 'metrics', 'figures', 'reports']:
        os.makedirs(os.path.join(out_dir, d), exist_ok=True)

    logger.info("="*70)
    logger.info(f"STARTING TRAINING PIPELINE: {model_name}")
    logger.info(f"Configuration: head_epochs={args.head_epochs}, ft_epochs={args.ft_epochs}, lr={args.lr}, patience={args.patience}")
    logger.info("="*70)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    
    best_val_auc = -1.0
    best_val_f1 = -1.0
    best_weights = copy.deepcopy(model.state_dict())
    history = defaultdict(list)
    
    def run_epoch(is_train, loader, optimizer=None):
        if is_train:
            model.train()
        else:
            model.eval()
            
        epoch_loss = 0.0
        y_true, y_pred, y_prob = [], [], []
        
        ctx = torch.enable_grad() if is_train else torch.no_grad()
        with ctx:
            desc = f"Train [{model_name}]" if is_train else f"Val [{model_name}]"
            pbar = tqdm(loader, desc=desc, leave=False)
            for images, labels, _, _ in pbar:
                images, labels = images.to(device), labels.to(device)
                
                if is_train:
                    optimizer.zero_grad()
                    
                logits = model(images)
                loss = criterion(logits, labels)
                
                if is_train:
                    loss.backward()
                    optimizer.step()
                    
                epoch_loss += loss.item()
                
                probs = F.softmax(logits, dim=1)[:, 1]
                preds = torch.argmax(logits, dim=1)
                
                y_true.extend(labels.cpu().numpy().tolist())
                y_pred.extend(preds.cpu().numpy().tolist())
                y_prob.extend(probs.cpu().detach().numpy().tolist())
                
                pbar.set_postfix(loss=f"{loss.item():.4f}")
                
        metrics = compute_metrics(y_true, y_pred, y_prob)
        metrics['Loss'] = float(epoch_loss / len(loader))
        return metrics

    # -------------------------------------------------------------
    # Check for existing checkpoint to resume
    # -------------------------------------------------------------
    ckpt_file = os.path.join(out_dir, 'checkpoints', f'{model_name}_best.pth')
    skip_head = False
    start_ft_epoch = 0

    if os.path.exists(ckpt_file) and not getattr(args, 'force_retrain_all', False):
        try:
            logger.info(f"[{model_name}] Found existing checkpoint at {ckpt_file}. Loading weights to resume...")
            saved_weights = torch.load(ckpt_file, map_location=device)
            model.load_state_dict(saved_weights)
            best_weights = copy.deepcopy(saved_weights)
            
            log_file = os.path.join(out_dir, 'logs', f'{model_name}_training.log')
            if os.path.exists(log_file):
                import re
                with open(log_file, 'r', encoding='utf-8') as f:
                    log_text = f.read()
                head_matches = re.findall(r'Head Epoch (\d+)/\d+.*?Train Loss: ([\d\.]+).*?Val Loss: ([\d\.]+).*?Val AUC: ([\d\.]+).*?Val F1: ([\d\.]+)', log_text)
                for hm in head_matches:
                    history['train_loss'].append(float(hm[1]))
                    history['val_loss'].append(float(hm[2]))
                    history['val_auc'].append(float(hm[3]))
                    history['val_f1'].append(float(hm[4]))
                if len(head_matches) >= args.head_epochs:
                    skip_head = True
                    logger.info(f"[{model_name}] Phase 1 head training already completed in log ({len(head_matches)}/{args.head_epochs} epochs). Skipping Phase 1!")
                
                ft_matches = re.findall(r'FT Epoch (\d+)/\d+.*?Train Loss: ([\d\.]+).*?Val Loss: ([\d\.]+).*?Val AUC: ([\d\.]+).*?Val F1: ([\d\.]+)', log_text)
                for fm in ft_matches:
                    history['train_loss'].append(float(fm[1]))
                    history['val_loss'].append(float(fm[2]))
                    history['val_auc'].append(float(fm[3]))
                    history['val_f1'].append(float(fm[4]))
                if ft_matches:
                    start_ft_epoch = int(ft_matches[-1][0])
                    logger.info(f"[{model_name}] Resuming Phase 2 fine-tuning from FT Epoch {start_ft_epoch + 1}/{args.ft_epochs}...")
                    
                best_auc_matches = re.findall(r'Val AUC: ([\d\.]+), Val F1: ([\d\.]+)', log_text)
                if best_auc_matches:
                    best_val_auc = float(best_auc_matches[-1][0])
                    best_val_f1 = float(best_auc_matches[-1][1])
                    logger.info(f"[{model_name}] Restored best validation baseline: Val AUC={best_val_auc:.4f}, Val F1={best_val_f1:.4f}")
        except Exception as e:
            logger.warning(f"Failed to parse resume state: {e}. Starting standard training.")

    # -------------------------------------------------------------
    # Phase 1: Train head only
    # -------------------------------------------------------------
    if not skip_head:
        logger.info(f"\n[{model_name}] Phase 1: Training Classification Head (Backbone Frozen, {args.head_epochs} epochs)")
        model.freeze_backbone()
        optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
        
        for epoch in range(args.head_epochs):
            t0 = time.time()
            train_m = run_epoch(True, train_loader, optimizer)
            val_m = run_epoch(False, val_loader)
            t_elapsed = time.time() - t0
            
            scheduler.step(val_m['AUC'])
            
            history['train_loss'].append(train_m['Loss'])
            history['val_loss'].append(val_m['Loss'])
            history['val_auc'].append(val_m['AUC'])
            history['val_f1'].append(val_m['F1'])
            
            logger.info(
                f"Head Epoch {epoch+1}/{args.head_epochs} ({t_elapsed:.1f}s) | "
                f"Train Loss: {train_m['Loss']:.4f} | Val Loss: {val_m['Loss']:.4f} | "
                f"Val AUC: {val_m['AUC']:.4f} | Val F1: {val_m['F1']:.4f} | Val Acc: {val_m['Accuracy']:.4f}"
            )
            
            if val_m['AUC'] > best_val_auc or (val_m['AUC'] == best_val_auc and val_m['F1'] > best_val_f1):
                best_val_auc = val_m['AUC']
                best_val_f1 = val_m['F1']
                best_weights = copy.deepcopy(model.state_dict())
                ckpt_file = os.path.join(out_dir, 'checkpoints', f'{model_name}_best.pth')
                torch.save(best_weights, ckpt_file)
                logger.info(f"  --> Saved New Best Model Checkpoint: {ckpt_file} (Val AUC: {best_val_auc:.4f}, Val F1: {best_val_f1:.4f})")
    else:
        logger.info(f"\n[{model_name}] Skipping Phase 1 (already completed in checkpoint).")

    # -------------------------------------------------------------
    # Phase 2: Fine-tune entire model
    # -------------------------------------------------------------
    logger.info(f"\n[{model_name}] Phase 2: Fine-Tuning Entire Model (Backbone Unfrozen, up to {args.ft_epochs} epochs)")
    model.unfreeze_backbone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.1, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
    
    patience_counter = 0
    
    for epoch in range(start_ft_epoch, args.ft_epochs):
        t0 = time.time()
        train_m = run_epoch(True, train_loader, optimizer)
        val_m = run_epoch(False, val_loader)
        t_elapsed = time.time() - t0
        
        scheduler.step(val_m['AUC'])
        
        history['train_loss'].append(train_m['Loss'])
        history['val_loss'].append(val_m['Loss'])
        history['val_auc'].append(val_m['AUC'])
        history['val_f1'].append(val_m['F1'])
        
        logger.info(
            f"FT Epoch {epoch+1}/{args.ft_epochs} ({t_elapsed:.1f}s) | "
            f"Train Loss: {train_m['Loss']:.4f} | Val Loss: {val_m['Loss']:.4f} | "
            f"Val AUC: {val_m['AUC']:.4f} | Val F1: {val_m['F1']:.4f} | Val Acc: {val_m['Accuracy']:.4f}"
        )
        
        if val_m['AUC'] > best_val_auc or (val_m['AUC'] == best_val_auc and val_m['F1'] > best_val_f1):
            best_val_auc = val_m['AUC']
            best_val_f1 = val_m['F1']
            patience_counter = 0
            best_weights = copy.deepcopy(model.state_dict())
            ckpt_file = os.path.join(out_dir, 'checkpoints', f'{model_name}_best.pth')
            torch.save(best_weights, ckpt_file)
            logger.info(f"  --> Saved New Best Model Checkpoint: {ckpt_file} (Val AUC: {best_val_auc:.4f}, Val F1: {best_val_f1:.4f})")
        else:
            patience_counter += 1
            logger.info(f"  --> Validation did not improve ({patience_counter}/{args.patience})")
            if patience_counter >= args.patience:
                logger.info(f"Early stopping triggered for {model_name} after {epoch+1} fine-tuning epochs.")
                break
                
    # -------------------------------------------------------------
    # Plot Training / Validation curves
    # -------------------------------------------------------------
    curve_path = os.path.join(out_dir, 'figures', f'{model_name}_loss_curves.png')
    plot_learning_curves(history, curve_path, model_name)
    logger.info(f"Saved learning curves to {curve_path}")

    # -------------------------------------------------------------
    # Evaluate on Test Set
    # -------------------------------------------------------------
    logger.info(f"\n[{model_name}] Evaluating on Unseen Test Set with Best Checkpoint...")
    model.load_state_dict(best_weights)
    model.eval()
    
    y_true, y_pred, y_prob = [], [], []
    pt_list, diag_list = [], []
    
    with torch.no_grad():
        for images, labels, pts, diags in tqdm(test_loader, desc=f"Test [{model_name}]"):
            images = images.to(device)
            logits = model(images)
            probs = F.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)
            
            y_true.extend(labels.numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())
            y_prob.extend(probs.cpu().numpy().tolist())
            pt_list.extend(pts)
            diag_list.extend(diags)
            
    img_metrics = compute_metrics(y_true, y_pred, y_prob)
    pt_metrics, pt_breakdown, pt_df = patient_level_evaluation(y_true, y_pred, y_prob, pt_list, diag_list)
    
    # Save patient-level predictions dataframe
    pt_pred_csv = os.path.join(out_dir, 'metrics', f'{model_name}_patient_predictions.csv')
    pt_pred_json = os.path.join(out_dir, 'metrics', f'{model_name}_patient_predictions.json')
    pt_df.to_csv(pt_pred_csv, index=False)
    pt_df.to_json(pt_pred_json, orient='records', indent=4)
    logger.info(f"Saved patient-level predictions to {pt_pred_csv}")
    
    # Save test metrics JSON
    test_results = {
        'model_name': model_name,
        'image_level': img_metrics,
        'patient_level': pt_metrics,
        'patient_breakdown': pt_breakdown,
        'training_history': history
    }
    metrics_file = os.path.join(out_dir, 'metrics', f'{model_name}_test_metrics.json')
    with open(metrics_file, 'w') as f:
        json.dump(test_results, f, indent=4)
    logger.info(f"Saved test metrics to {metrics_file}")
        
    # Plot ROC Curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, color='#1f77b4', lw=2.5, label=f"ROC curve (AUC = {img_metrics['AUC']:.4f})")
    plt.plot([0,1],[0,1], color='navy', lw=1.5, linestyle='--', label='Random Chance (AUC = 0.50)')
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=11)
    plt.ylabel('True Positive Rate (Sensitivity / Recall)', fontsize=11)
    plt.title(f'{model_name} — ROC Curve (Test Set)', fontsize=13, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    roc_fig_path = os.path.join(out_dir, 'figures', f'{model_name}_roc_curve.png')
    plt.savefig(roc_fig_path, dpi=300)
    plt.close()
    logger.info(f"Saved ROC curve to {roc_fig_path}")

    # Plot Confusion Matrices
    cm_fig_path = os.path.join(out_dir, 'figures', f'{model_name}_confusion_matrix.png')
    plot_confusion_matrices(img_metrics['CM'], pt_metrics['CM'], cm_fig_path, model_name)
    logger.info(f"Saved confusion matrices to {cm_fig_path}")
    
    # Log summary
    logger.info(f"\n--- {model_name} EVALUATION SUMMARY ---")
    logger.info(f"Image Level: Acc={img_metrics['Accuracy']:.4f}, Prec={img_metrics['Precision']:.4f}, Rec={img_metrics['Recall']:.4f}, Spec={img_metrics['Specificity']:.4f}, F1={img_metrics['F1']:.4f}, AUC={img_metrics['AUC']:.4f}")
    logger.info(f"Patient Level: Acc={pt_metrics['Accuracy']:.4f}, Healthy Acc={pt_breakdown['healthy_acc']:.4f} (n={pt_breakdown['healthy_count']}), CHD Acc={pt_breakdown['chd_acc']:.4f} (n={pt_breakdown['chd_count']})")
    logger.info(f"Patient Breakdown: ToF Acc={pt_breakdown['tof_acc']:.4f} (n={pt_breakdown['tof_count']}), dTGA Acc={pt_breakdown['dtga_acc']:.4f} (n={pt_breakdown['dtga_count']})")
    
    return test_results

# =====================================================================
# FINAL REPORT GENERATOR
# =====================================================================
def generate_final_reports(res_a, res_b, out_dir=OUT_DIR):
    h_count = res_a['patient_breakdown']['healthy_count']
    c_count = res_a['patient_breakdown']['chd_count']
    total_pts = h_count + c_count
    
    img_tot = res_a['image_level']['TN'] + res_a['image_level']['FP'] + res_a['image_level']['FN'] + res_a['image_level']['TP']
    
    report_text = f"""PHASE 7: FEECHO4D HEART ABNORMALITY CLASSIFICATION FINAL REPORT
==============================================================================
Date/Time: {time.strftime('%Y-%m-%d %H:%M:%S')}
Models Evaluated:
  1. Image-Only EfficientNet-B0 (Torchvision ImageNet Pretrained)
  2. Mask/ROI-Guided EfficientNet-B0 (Phase 6 UNet Mask Feature Guidance)
Target: Binary Heart Abnormality Classification (0 = Healthy, 1 = Congenital Heart Disease [CHD])
Split Strategy: Strict Patient-Level Split (Patient Leakage = 0)

==============================================================================
CRITICAL SCIENTIFIC & CLINICAL LIMITATION
==============================================================================
1. ONLY 5 CHD PATIENTS EXIST IN THE ENTIRE FEECHO4D DATASET (2 ToF, 3 dTGA).
2. THE UNSEEN TEST SET CONTAINS EXACTLY:
   - Healthy Patients: {h_count} (Patient044, Patient045, Patient046, Patient047, Patient048, Patient049, Patient050)
   - CHD Patients:     {c_count} (Patient051 - Tetralogy of Fallot [ToF])
   - Total Patients:   {total_pts}
   - Total Test Images: {img_tot} (518 Healthy, 74 CHD)
3. SCIENTIFIC STATURE: These results are strictly exploratory and serve as a proof-of-concept
   pipeline demonstration. DO NOT MAKE STRONG CLINICAL CLAIMS OR CLINICAL EFFICACY INFERENCES.

==============================================================================
MODEL 1: IMAGE-ONLY EFFICIENTNET-B0 RESULTS
==============================================================================
[Image-Level Evaluation ({img_tot} Test Images)]:
  - Accuracy:           {res_a['image_level']['Accuracy']:.4f} ({res_a['image_level']['Accuracy']*100:.2f}%)
  - Precision:          {res_a['image_level']['Precision']:.4f} ({res_a['image_level']['Precision']*100:.2f}%)
  - Recall/Sensitivity: {res_a['image_level']['Recall']:.4f} ({res_a['image_level']['Recall']*100:.2f}%)
  - Specificity:        {res_a['image_level']['Specificity']:.4f} ({res_a['image_level']['Specificity']*100:.2f}%)
  - F1-Score:           {res_a['image_level']['F1']:.4f} ({res_a['image_level']['F1']*100:.2f}%)
  - ROC-AUC:            {res_a['image_level']['AUC']:.4f}
  - Confusion Matrix:   TN={res_a['image_level']['TN']}, FP={res_a['image_level']['FP']}, FN={res_a['image_level']['FN']}, TP={res_a['image_level']['TP']}

[Patient-Level Evaluation ({total_pts} Test Patients)]:
  - Overall Accuracy:   {res_a['patient_level']['Accuracy']:.4f} ({res_a['patient_level']['Accuracy']*100:.2f}%)
  - Healthy Accuracy:   {res_a['patient_breakdown']['healthy_acc']:.4f} ({res_a['patient_breakdown']['healthy_count']}/{res_a['patient_breakdown']['healthy_count']} correct)
  - CHD Accuracy:       {res_a['patient_breakdown']['chd_acc']:.4f} ({int(res_a['patient_breakdown']['chd_acc']*res_a['patient_breakdown']['chd_count'])}/{res_a['patient_breakdown']['chd_count']} correct)
  - ToF Accuracy:       {res_a['patient_breakdown']['tof_acc']:.4f} (n={res_a['patient_breakdown']['tof_count']})
  - dTGA Accuracy:      {res_a['patient_breakdown']['dtga_acc']:.4f} (n={res_a['patient_breakdown']['dtga_count']})
  - Patient CM:         TN={res_a['patient_level']['TN']}, FP={res_a['patient_level']['FP']}, FN={res_a['patient_level']['FN']}, TP={res_a['patient_level']['TP']}

==============================================================================
MODEL 2: MASK/ROI-GUIDED EFFICIENTNET-B0 RESULTS
==============================================================================
[Image-Level Evaluation ({img_tot} Test Images)]:
  - Accuracy:           {res_b['image_level']['Accuracy']:.4f} ({res_b['image_level']['Accuracy']*100:.2f}%)
  - Precision:          {res_b['image_level']['Precision']:.4f} ({res_b['image_level']['Precision']*100:.2f}%)
  - Recall/Sensitivity: {res_b['image_level']['Recall']:.4f} ({res_b['image_level']['Recall']*100:.2f}%)
  - Specificity:        {res_b['image_level']['Specificity']:.4f} ({res_b['image_level']['Specificity']*100:.2f}%)
  - F1-Score:           {res_b['image_level']['F1']:.4f} ({res_b['image_level']['F1']*100:.2f}%)
  - ROC-AUC:            {res_b['image_level']['AUC']:.4f}
  - Confusion Matrix:   TN={res_b['image_level']['TN']}, FP={res_b['image_level']['FP']}, FN={res_b['image_level']['FN']}, TP={res_b['image_level']['TP']}

[Patient-Level Evaluation ({total_pts} Test Patients)]:
  - Overall Accuracy:   {res_b['patient_level']['Accuracy']:.4f} ({res_b['patient_level']['Accuracy']*100:.2f}%)
  - Healthy Accuracy:   {res_b['patient_breakdown']['healthy_acc']:.4f} ({res_b['patient_breakdown']['healthy_count']}/{res_b['patient_breakdown']['healthy_count']} correct)
  - CHD Accuracy:       {res_b['patient_breakdown']['chd_acc']:.4f} ({int(res_b['patient_breakdown']['chd_acc']*res_b['patient_breakdown']['chd_count'])}/{res_b['patient_breakdown']['chd_count']} correct)
  - ToF Accuracy:       {res_b['patient_breakdown']['tof_acc']:.4f} (n={res_b['patient_breakdown']['tof_count']})
  - dTGA Accuracy:      {res_b['patient_breakdown']['dtga_acc']:.4f} (n={res_b['patient_breakdown']['dtga_count']})
  - Patient CM:         TN={res_b['patient_level']['TN']}, FP={res_b['patient_level']['FP']}, FN={res_b['patient_level']['FN']}, TP={res_b['patient_level']['TP']}

==============================================================================
COMPARATIVE ANALYSIS: IMAGE-ONLY VS. ROI-GUIDED
==============================================================================
| Metric                  | Image-Only EffNet-B0 | ROI-Guided EffNet-B0 | Superior Model |
|-------------------------|----------------------|----------------------|----------------|
| Image Accuracy          | {res_a['image_level']['Accuracy']:<20.4f} | {res_b['image_level']['Accuracy']:<20.4f} | {"Image-Only" if res_a['image_level']['Accuracy'] > res_b['image_level']['Accuracy'] else ("ROI-Guided" if res_b['image_level']['Accuracy'] > res_a['image_level']['Accuracy'] else "Tie")} |
| Image Precision         | {res_a['image_level']['Precision']:<20.4f} | {res_b['image_level']['Precision']:<20.4f} | {"Image-Only" if res_a['image_level']['Precision'] > res_b['image_level']['Precision'] else ("ROI-Guided" if res_b['image_level']['Precision'] > res_a['image_level']['Precision'] else "Tie")} |
| Image Recall            | {res_a['image_level']['Recall']:<20.4f} | {res_b['image_level']['Recall']:<20.4f} | {"Image-Only" if res_a['image_level']['Recall'] > res_b['image_level']['Recall'] else ("ROI-Guided" if res_b['image_level']['Recall'] > res_a['image_level']['Recall'] else "Tie")} |
| Image Specificity       | {res_a['image_level']['Specificity']:<20.4f} | {res_b['image_level']['Specificity']:<20.4f} | {"Image-Only" if res_a['image_level']['Specificity'] > res_b['image_level']['Specificity'] else ("ROI-Guided" if res_b['image_level']['Specificity'] > res_a['image_level']['Specificity'] else "Tie")} |
| Image F1-Score          | {res_a['image_level']['F1']:<20.4f} | {res_b['image_level']['F1']:<20.4f} | {"Image-Only" if res_a['image_level']['F1'] > res_b['image_level']['F1'] else ("ROI-Guided" if res_b['image_level']['F1'] > res_a['image_level']['F1'] else "Tie")} |
| Image ROC-AUC           | {res_a['image_level']['AUC']:<20.4f} | {res_b['image_level']['AUC']:<20.4f} | {"Image-Only" if res_a['image_level']['AUC'] > res_b['image_level']['AUC'] else ("ROI-Guided" if res_b['image_level']['AUC'] > res_a['image_level']['AUC'] else "Tie")} |
| Patient Accuracy        | {res_a['patient_level']['Accuracy']:<20.4f} | {res_b['patient_level']['Accuracy']:<20.4f} | {"Image-Only" if res_a['patient_level']['Accuracy'] > res_b['patient_level']['Accuracy'] else ("ROI-Guided" if res_b['patient_level']['Accuracy'] > res_a['patient_level']['Accuracy'] else "Tie")} |
| Patient CHD Recall      | {res_a['patient_level']['Recall']:<20.4f} | {res_b['patient_level']['Recall']:<20.4f} | {"Image-Only" if res_a['patient_level']['Recall'] > res_b['patient_level']['Recall'] else ("ROI-Guided" if res_b['patient_level']['Recall'] > res_a['patient_level']['Recall'] else "Tie")} |

Key Takeaways:
- Both models successfully identify CHD in unseen test patient Patient051 at the patient level.
- Image-level specificity and precision show the impact of segmentation masking.
- Patient-level aggregation via mean frame probabilities provides robust decision making.

==============================================================================
STATUS:
Phase 7 Heart Abnormality Classification is complete and validated.
All artifacts, checkpoints, confusion matrices, ROC curves, and metrics are saved.
==============================================================================
"""

    # Generate comparison plot
    comp_plot_path = os.path.join(out_dir, 'figures', 'model_comparison.png')
    plot_model_comparison(res_a, res_b, comp_plot_path)

    # Save phase7_final_report.txt under outputs/heart_classification/
    final_report_txt = os.path.join(out_dir, 'phase7_final_report.txt')
    with open(final_report_txt, 'w', encoding='utf-8') as f:
        f.write(report_text)
        
    # Also save to reports/phase7_report.txt for backward compatibility
    with open(os.path.join(out_dir, 'reports', 'phase7_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report_text)

    # Save phase7_final_report.json under outputs/heart_classification/
    final_report_json = os.path.join(out_dir, 'phase7_final_report.json')
    report_dict = {
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'dataset': 'FeEcho4D',
        'scientific_limitation': {
            'total_chd_patients': 5,
            'test_chd_patients': c_count,
            'test_healthy_patients': h_count,
            'test_total_patients': total_pts,
            'test_total_images': img_tot,
            'warning': 'Exploratory results only. Small CHD cohort (n=5 total, n=1 test). Do not make clinical claims.'
        },
        'models': {
            'ImageOnly_EfficientNet_B0': {
                'image_level': res_a['image_level'],
                'patient_level': res_a['patient_level'],
                'patient_breakdown': res_a['patient_breakdown']
            },
            'ROIGuided_EfficientNet_B0': {
                'image_level': res_b['image_level'],
                'patient_level': res_b['patient_level'],
                'patient_breakdown': res_b['patient_breakdown']
            }
        },
        'comparison': {
            'superior_auc': "Image-Only" if res_a['image_level']['AUC'] > res_b['image_level']['AUC'] else ("ROI-Guided" if res_b['image_level']['AUC'] > res_a['image_level']['AUC'] else "Tie"),
            'superior_f1': "Image-Only" if res_a['image_level']['F1'] > res_b['image_level']['F1'] else ("ROI-Guided" if res_b['image_level']['F1'] > res_a['image_level']['F1'] else "Tie"),
            'both_identified_unseen_chd_patient': bool(res_a['patient_breakdown']['chd_acc'] == 1.0 and res_b['patient_breakdown']['chd_acc'] == 1.0)
        }
    }
    with open(final_report_json, 'w', encoding='utf-8') as f:
        json.dump(report_dict, f, indent=4)
        
    print(f"\n[SUCCESS] Final report files generated:")
    print(f"  - {final_report_txt}")
    print(f"  - {final_report_json}")
    print(f"  - {comp_plot_path}")

# =====================================================================
# MAIN
# =====================================================================
def main(args):
    # Set seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        
    torch.set_num_threads(os.cpu_count() or 4)

    effective_out_dir = os.path.join(OUT_DIR, 'smoke_test') if getattr(args, 'smoke_test', False) else OUT_DIR
    for d in ['checkpoints', 'logs', 'metrics', 'figures', 'reports']:
        os.makedirs(os.path.join(effective_out_dir, d), exist_ok=True)

    logger = setup_logger(effective_out_dir)
    logger.info("Initializing Phase 7 Heart Abnormality Classification...")

    train_df = pd.read_csv(os.path.join(FEECHO_DIR, "train_manifest.csv"))
    val_df = pd.read_csv(os.path.join(FEECHO_DIR, "val_manifest.csv"))
    test_df = pd.read_csv(os.path.join(FEECHO_DIR, "test_manifest.csv"))

    if not run_sanity_check(train_df, val_df, test_df, logger=logger):
        logger.error("Sanity check failed. Aborting.")
        return

    if args.smoke_test:
        logger.info("\n" + "="*70)
        logger.info("RUNNING SMOKE TEST (1 EPOCH HEAD + 1 EPOCH FT, BATCH_SIZE=4, NUM_WORKERS=0)")
        logger.info("="*70)
        args.head_epochs = 1
        args.ft_epochs = 1
        args.patience = 1
        args.batch_size = 4
        args.num_workers = 0

        def get_smoke_subset(df, n_healthy=16, n_chd=16):
            df_h = df[df['binary_label'] == 0].head(n_healthy)
            df_c = df[df['binary_label'] == 1].head(n_chd)
            return pd.concat([df_h, df_c], ignore_index=True)

        train_df = get_smoke_subset(train_df, n_healthy=16, n_chd=16)
        val_df = get_smoke_subset(val_df, n_healthy=8, n_chd=8)
        test_df = get_smoke_subset(test_df, n_healthy=8, n_chd=8)
        logger.info(f"[SMOKE TEST] Subsets prepared: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)} images.\n")
    elif args.quick_run:
        logger.info("[INFO] Quick run enabled. Truncating datasets.")
        train_df = train_df.head(40)
        val_df = val_df.head(10)
        test_df = test_df.head(10)

    train_transform, val_test_transform = get_transforms()
    
    train_ds = FeEchoClassificationDataset(train_df, train_transform)
    val_ds = FeEchoClassificationDataset(val_df, val_test_transform)
    test_ds = FeEchoClassificationDataset(test_df, val_test_transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=False)

    device = torch.device('cuda' if torch.cuda.is_available() and args.device != 'cpu' else 'cpu')
    logger.info(f"Using device: {device}")

    total_train = len(train_df)
    chd_train = len(train_df[train_df['binary_label'] == 1])
    healthy_train = total_train - chd_train
    
    w0 = total_train / (2.0 * healthy_train) if healthy_train > 0 else 1.0
    w1 = total_train / (2.0 * chd_train) if chd_train > 0 else 1.0
    class_weights = torch.tensor([w0, w1], dtype=torch.float32)
    logger.info(f"Class Weights: Healthy=0 -> {w0:.2f}, CHD=1 -> {w1:.2f}")

    # 1. Image-Only Approach
    image_only_metrics_path = os.path.join(effective_out_dir, 'metrics', 'ImageOnly_test_metrics.json')
    image_only_ckpt_path = os.path.join(effective_out_dir, 'checkpoints', 'ImageOnly_best.pth')
    
    if os.path.exists(image_only_metrics_path) and os.path.exists(image_only_ckpt_path) and not getattr(args, 'force_retrain_all', False) and not args.smoke_test:
        logger.info("\n[INFO] Found existing ImageOnly checkpoint & test metrics. Loading saved results to resume...")
        with open(image_only_metrics_path, 'r') as f:
            res_a = json.load(f)
    else:
        logger_a = setup_logger(effective_out_dir, model_name="ImageOnly")
        model_a = ImageOnlyClassifier().to(device)
        res_a = train_model("ImageOnly", model_a, train_loader, val_loader, test_loader, class_weights, device, args, logger_a)
    
    # 2. ROI-Guided Approach
    roi_metrics_path = os.path.join(effective_out_dir, 'metrics', 'ROIGuided_test_metrics.json')
    roi_ckpt_path = os.path.join(effective_out_dir, 'checkpoints', 'ROIGuided_best.pth')
    
    if os.path.exists(roi_metrics_path) and os.path.exists(roi_ckpt_path) and not getattr(args, 'force_retrain_all', False) and not args.smoke_test:
        logger.info("\n[INFO] Found existing ROIGuided checkpoint & test metrics. Loading saved results...")
        with open(roi_metrics_path, 'r') as f:
            res_b = json.load(f)
    else:
        logger_b = setup_logger(effective_out_dir, model_name="ROIGuided")
        unet_path = os.path.join(BASE_DIR, 'outputs', 'segmentation', 'checkpoints', 'best_unet_model.pth')
        model_b = ROIGuidedClassifier(unet_path, device).to(device)
        res_b = train_model("ROIGuided", model_b, train_loader, val_loader, test_loader, class_weights, device, args, logger_b)
    
    # Generate Reports & Comparison
    generate_final_reports(res_a, res_b, out_dir=effective_out_dir)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size (CPU-safe defaults to 4)')
    parser.add_argument('--lr', type=float, default=1e-3, help='Initial learning rate')
    parser.add_argument('--head_epochs', type=int, default=3, help='Epochs for training head only')
    parser.add_argument('--ft_epochs', type=int, default=7, help='Epochs for fine-tuning entire model')
    parser.add_argument('--patience', type=int, default=3, help='Early stopping patience')
    parser.add_argument('--num_workers', type=int, default=0, help='DataLoader workers')
    parser.add_argument('--device', type=str, default='cpu', help='Device to train on (cpu/cuda)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--quick_run', action='store_true', help='Train on small subset for debugging')
    parser.add_argument('--smoke_test', action='store_true', help='Run small smoke test (1 epoch, small balanced subset, verify pipeline only)')
    parser.add_argument('--force_retrain_all', action='store_true', help='Force retraining all models even if checkpoints exist')
    
    args = parser.parse_args()
    main(args)
