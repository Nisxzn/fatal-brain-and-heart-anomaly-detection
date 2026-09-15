import os
import sys
import json
import time
import copy
import logging
import argparse
import random
import cv2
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
    roc_auc_score, confusion_matrix, roc_curve, precision_recall_curve,
    average_precision_score
)

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
EXPANDED_DATA_DIR = os.path.join(BASE_DIR, 'datasets', 'Processed', 'expanded_v1')
OUT_DIR = os.path.join(BASE_DIR, 'outputs', 'heart_classification_expanded', 'phase16_dual_branch_v3')

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_SIZE = 224

for d in ['checkpoints', 'logs', 'metrics', 'figures', 'reports']:
    os.makedirs(os.path.join(OUT_DIR, d), exist_ok=True)

def setup_logger(out_dir, model_name=None):
    logger = logging.getLogger(model_name or "Phase16")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    formatter = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    log_file = os.path.join(out_dir, 'logs', f'{model_name}_training.log' if model_name else 'phase16_main.log')
    fh = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    return logger

class DualBranchDataset(Dataset):
    def __init__(self, global_df, roi_df, transform=None):
        self.global_df = global_df.reset_index(drop=True)
        self.roi_df = roi_df.reset_index(drop=True)
        self.transform = transform
        
        self.images_global = []
        self.images_roi = []
        self.roi_valid = []
        
        for idx in tqdm(range(len(self.global_df)), desc="Preloading", leave=False):
            g_path = self.global_df.iloc[idx]['image_path']
            r_path = self.roi_df.iloc[idx]['image_path']
            r_valid = self.roi_df.iloc[idx]['roi_valid']
            
            img_g = cv2.imread(os.path.join(BASE_DIR, g_path))
            img_g = cv2.cvtColor(img_g, cv2.COLOR_BGR2RGB)
            img_g = self.pad_to_square(img_g)
            img_g = cv2.resize(img_g, (IMG_SIZE, IMG_SIZE))
            self.images_global.append(img_g)
            
            if r_valid:
                img_r = cv2.imread(os.path.join(BASE_DIR, r_path))
                img_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB)
            else:
                img_r = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            self.images_roi.append(img_r)
            self.roi_valid.append(r_valid)
            
    def pad_to_square(self, img):
        h, w = img.shape[:2]
        max_dim = max(h, w)
        pad_y = (max_dim - h) // 2
        pad_x = (max_dim - w) // 2
        return cv2.copyMakeBorder(img, pad_y, max_dim - h - pad_y, pad_x, max_dim - w - pad_x, cv2.BORDER_CONSTANT, value=[0, 0, 0])

    def __len__(self):
        return len(self.global_df)
        
    def __getitem__(self, idx):
        img_g = self.images_global[idx].copy()
        img_r = self.images_roi[idx].copy()
        
        if self.transform:
            res_g = self.transform(image=img_g)
            img_g = res_g['image']
            res_r = self.transform(image=img_r)
            img_r = res_r['image']
            
        row = self.global_df.iloc[idx]
        diag = str(row.get('diagnosis', 'unknown'))
        return img_g, img_r, int(row['binary_label']), str(row['patient_id']), diag, self.roi_valid[idx]

def get_train_transform():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.10, rotate_limit=15, border_mode=cv2.BORDER_CONSTANT, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.4),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

def get_val_transform():
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

class DualBranchV3(nn.Module):
    def __init__(self):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        self.branch_global = models.efficientnet_b0(weights=weights)
        self.branch_roi = models.efficientnet_b0(weights=weights)
        
        in_features = self.branch_global.classifier[1].in_features
        self.branch_global.classifier = nn.Identity()
        self.branch_roi.classifier = nn.Identity()
        
        self.fusion = nn.Sequential(
            nn.Linear(in_features * 2, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(512, 2)
        )
        self.in_features = in_features
        
    def forward(self, img_global, img_roi, mode='full'):
        if mode == 'roi_only':
            feat_global = torch.zeros(img_roi.shape[0], self.in_features, device=img_roi.device)
        else:
            feat_global = self.branch_global(img_global)
            
        if mode == 'global_only':
            feat_roi = torch.zeros(img_global.shape[0], self.in_features, device=img_global.device)
        else:
            feat_roi = self.branch_roi(img_roi)
            
        fused = torch.cat([feat_global, feat_roi], dim=1)
        return self.fusion(fused)
        
    def freeze_backbones(self):
        for p in self.branch_global.parameters(): p.requires_grad = False
        for p in self.branch_roi.parameters(): p.requires_grad = False
            
    def unfreeze_backbones(self):
        for p in self.branch_global.parameters(): p.requires_grad = True
        for p in self.branch_roi.parameters(): p.requires_grad = True

def compute_metrics(y_true, y_pred, y_prob):
    y_true, y_pred, y_prob = np.array(y_true), np.array(y_pred), np.array(y_prob)
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    try: auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    except: auc = 0.5
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'Specificity': spec, 'F1': f1, 'AUC': auc, 'CM': cm.tolist()}

def evaluate_loader(model, loader, device, mode='full', desc="Eval"):
    model.eval()
    y_true, y_pred, y_prob, pids, diags = [], [], [], [], []
    with torch.no_grad():
        for ig, ir, lbl, p, d, _ in tqdm(loader, desc=desc, leave=False):
            ig, ir = ig.to(device), ir.to(device)
            logits = model(ig, ir, mode)
            probs = F.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)
            y_true.extend(lbl.tolist())
            y_pred.extend(preds.cpu().tolist())
            y_prob.extend(probs.cpu().tolist())
            pids.extend(p)
            diags.extend(d)
    
    img_m = compute_metrics(y_true, y_pred, y_prob)
    
    # pt metrics
    df = pd.DataFrame({'pid': pids, 'true': y_true, 'prob': y_prob, 'diag': diags})
    pt_true, pt_prob, pt_pred = [], [], []
    for pid, g in df.groupby('pid'):
        pt_true.append(g['true'].iloc[0])
        mp = g['prob'].mean()
        pt_prob.append(mp)
        pt_pred.append(1 if mp >= 0.5 else 0)
    pt_m = compute_metrics(pt_true, pt_pred, pt_prob)
    return img_m, pt_m

def train_model(model_name, model, train_loader, val_loader, cw, device, args, logger):
    crit = nn.CrossEntropyLoss(weight=cw.to(device) if cw is not None else None)
    best_auc = -1.0
    best_weights = None
    ckpt_path = os.path.join(OUT_DIR, 'checkpoints', f'{model_name}_best.pth')
    
    def run_epoch(is_train, loader, opt=None):
        model.train() if is_train else model.eval()
        ep_loss = 0.0
        y_true, y_pred, y_prob = [], [], []
        with torch.set_grad_enabled(is_train):
            for ig, ir, lbl, _, _, _ in tqdm(loader, leave=False):
                ig, ir, lbl = ig.to(device), ir.to(device), lbl.to(device)
                if is_train: opt.zero_grad()
                logits = model(ig, ir)
                loss = crit(logits, lbl)
                if is_train: loss.backward(); opt.step()
                ep_loss += loss.item()
                y_true.extend(lbl.cpu().tolist())
                y_prob.extend(F.softmax(logits, dim=1)[:, 1].detach().cpu().tolist())
                y_pred.extend(torch.argmax(logits, dim=1).cpu().tolist())
        m = compute_metrics(y_true, y_pred, y_prob)
        m['Loss'] = ep_loss / len(loader)
        return m
        
    model.freeze_backbones()
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    for epoch in range(args.head_epochs):
        tm = run_epoch(True, train_loader, opt)
        vm = run_epoch(False, val_loader)
        logger.info(f"Head Ep {epoch+1} | TLoss {tm['Loss']:.4f} | VLoss {vm['Loss']:.4f} | VAUC {vm['AUC']:.4f}")
        if vm['AUC'] > best_auc:
            best_auc = vm['AUC']
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, ckpt_path)
            
    model.unfreeze_backbones()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.1)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=1)
    patience = 0
    for epoch in range(args.ft_epochs):
        tm = run_epoch(True, train_loader, opt)
        vm = run_epoch(False, val_loader)
        sch.step(vm['AUC'])
        logger.info(f"FT Ep {epoch+1} | TLoss {tm['Loss']:.4f} | VLoss {vm['Loss']:.4f} | VAUC {vm['AUC']:.4f}")
        if vm['AUC'] > best_auc:
            best_auc = vm['AUC']
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, ckpt_path)
            patience = 0
        else:
            patience += 1
            if patience >= args.patience: break
            
    return best_weights

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--head_epochs', type=int, default=1)
    parser.add_argument('--ft_epochs', type=int, default=1)
    parser.add_argument('--patience', type=int, default=3)
    args = parser.parse_args()
    
    logger = setup_logger(OUT_DIR, "V3_Main")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Device: {device}")
    
    # Load DF (Subset for CPU dry-run)
    tr_df = pd.read_csv(os.path.join(EXPANDED_DATA_DIR, 'expanded_train.csv')).head(64)
    tr_r_df = pd.read_csv(os.path.join(EXPANDED_DATA_DIR, 'expanded_train_roi.csv')).head(64)
    va_df = pd.read_csv(os.path.join(EXPANDED_DATA_DIR, 'expanded_val.csv')).head(64)
    va_r_df = pd.read_csv(os.path.join(EXPANDED_DATA_DIR, 'expanded_val_roi.csv')).head(64)
    te_df = pd.read_csv(os.path.join(EXPANDED_DATA_DIR, 'frozen_fecho4d_test.csv')).head(64)
    te_r_df = pd.read_csv(os.path.join(EXPANDED_DATA_DIR, 'frozen_fecho4d_test_roi.csv')).head(64)
    ca_df = pd.read_csv(os.path.join(EXPANDED_DATA_DIR, 'preprocessed', 'cardium', 'test_manifest.csv')).head(64)
    ca_r_df = pd.read_csv(os.path.join(EXPANDED_DATA_DIR, 'preprocessed', 'cardium', 'test_manifest_roi.csv')).head(64)
    
    logger.info(f"Invalid ROIs in Train: {(tr_r_df['roi_valid']==False).sum()}")
    
    # Class weights
    n_h = (tr_df['binary_label']==0).sum()
    n_c = (tr_df['binary_label']==1).sum()
    cw = torch.tensor([len(tr_df)/(2*n_h), len(tr_df)/(2*n_c)], dtype=torch.float32)
    
    # Datasets
    tt, vt = get_train_transform(), get_val_transform()
    tr_ds = DualBranchDataset(tr_df, tr_r_df, tt)
    va_ds = DualBranchDataset(va_df, va_r_df, vt)
    te_ds = DualBranchDataset(te_df, te_r_df, vt)
    ca_ds = DualBranchDataset(ca_df, ca_r_df, vt)
    
    tr_ld = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True)
    va_ld = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False)
    te_ld = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False)
    ca_ld = DataLoader(ca_ds, batch_size=args.batch_size, shuffle=False)
    
    # Train Unweighted
    logger.info("Training V3 Unweighted...")
    modelA = DualBranchV3().to(device)
    wA = train_model('V3_Unweighted', modelA, tr_ld, va_ld, None, device, args, logger)
    
    # Train Weighted
    logger.info("Training V3 Weighted...")
    modelB = DualBranchV3().to(device)
    wB = train_model('V3_Weighted', modelB, tr_ld, va_ld, cw, device, args, logger)
    
    # Ablation & Eval on best model (assume Unweighted is best for now)
    modelA.load_state_dict(wA)
    im_full, pt_full = evaluate_loader(modelA, ca_ld, device, 'full', "CARDIUM Full")
    im_g, pt_g = evaluate_loader(modelA, ca_ld, device, 'global_only', "CARDIUM Global Only")
    im_r, pt_r = evaluate_loader(modelA, ca_ld, device, 'roi_only', "CARDIUM ROI Only")
    
    logger.info(f"CARDIUM Ablation Full       -> AUC: {im_full['AUC']:.4f}")
    logger.info(f"CARDIUM Ablation Global-Only-> AUC: {im_g['AUC']:.4f}")
    logger.info(f"CARDIUM Ablation ROI-Only   -> AUC: {im_r['AUC']:.4f}")

    im_fe, pt_fe = evaluate_loader(modelA, te_ld, device, 'full', "FeEcho4D Full")
    
    with open(os.path.join(OUT_DIR, 'reports', 'ablation.json'), 'w') as f:
        json.dump({'Full': im_full, 'Global': im_g, 'ROI': im_r}, f, indent=2)
        
    logger.info("DONE!")

if __name__ == '__main__':
    main()
