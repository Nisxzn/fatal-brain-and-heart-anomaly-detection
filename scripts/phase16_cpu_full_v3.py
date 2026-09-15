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
import platform

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import albumentations as A
from albumentations.pytorch import ToTensorV2

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, precision_recall_curve
)

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
EXPANDED_DATA_DIR = os.path.join(BASE_DIR, 'datasets', 'Processed', 'expanded_v1')
OUT_DIR = os.path.join(BASE_DIR, 'outputs', 'heart_classification_expanded', 'phase16_cpu_full_v3')

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_SIZE = 224

for d in ['checkpoints', 'logs', 'metrics', 'gradcam_results', 'plots']:
    os.makedirs(os.path.join(OUT_DIR, d), exist_ok=True)

def setup_logger(out_dir, model_name=None):
    logger = logging.getLogger(model_name or "Phase16CPU")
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

logger = setup_logger(OUT_DIR, "V3_Main")

# ---------------------------------------------------------
# Seed & Reproducibility
# ---------------------------------------------------------
def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(42)

# ---------------------------------------------------------
# Dataset
# ---------------------------------------------------------
class DualBranchDataset(Dataset):
    def __init__(self, global_df, roi_df, transform=None):
        self.global_df = global_df.reset_index(drop=True)
        self.roi_df = roi_df.reset_index(drop=True)
        self.transform = transform
        
    def pad_to_square(self, img):
        h, w = img.shape[:2]
        max_dim = max(h, w)
        pad_y = (max_dim - h) // 2
        pad_x = (max_dim - w) // 2
        return cv2.copyMakeBorder(img, pad_y, max_dim - h - pad_y, pad_x, max_dim - w - pad_x, cv2.BORDER_CONSTANT, value=[0, 0, 0])

    def __len__(self):
        return len(self.global_df)
        
    def __getitem__(self, idx):
        row_g = self.global_df.iloc[idx]
        row_r = self.roi_df.iloc[idx]
        
        g_path = row_g['image_path']
        r_path = row_r['image_path']
        r_valid = row_r['roi_valid']
        
        img_g = cv2.imread(os.path.join(BASE_DIR, g_path))
        if img_g is None:
            img_g = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        else:
            img_g = cv2.cvtColor(img_g, cv2.COLOR_BGR2RGB)
            img_g = self.pad_to_square(img_g)
            img_g = cv2.resize(img_g, (IMG_SIZE, IMG_SIZE))
            
        if r_valid:
            img_r = cv2.imread(os.path.join(BASE_DIR, r_path))
            if img_r is None:
                img_r = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            else:
                img_r = cv2.cvtColor(img_r, cv2.COLOR_BGR2RGB)
        else:
            img_r = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            
        if self.transform:
            res_g = self.transform(image=img_g)
            img_g = res_g['image']
            res_r = self.transform(image=img_r)
            img_r = res_r['image']
            
        diag = str(row_g.get('diagnosis', 'unknown'))
        return img_g, img_r, int(row_g['binary_label']), str(row_g['patient_id']), diag, r_valid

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

# ---------------------------------------------------------
# Architecture V3 Dual Branch
# ---------------------------------------------------------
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

# ---------------------------------------------------------
# Evaluation
# ---------------------------------------------------------
def compute_metrics(y_true, y_pred, y_prob):
    y_true, y_pred, y_prob = np.array(y_true), np.array(y_pred), np.array(y_prob)
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    try: auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    except: auc = 0.5
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = 0, 0, 0, 0
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {'Accuracy': acc, 'Precision': prec, 'Recall': rec, 'Specificity': spec, 'F1': f1, 'AUC': auc, 'CM': cm.tolist()}

def evaluate_loader(model, loader, device, mode='full', desc="Eval", threshold=0.5):
    model.eval()
    y_true, y_prob, pids, diags = [], [], [], []
    with torch.no_grad():
        for ig, ir, lbl, p, d, _ in tqdm(loader, desc=desc, leave=False):
            ig, ir = ig.to(device), ir.to(device)
            logits = model(ig, ir, mode)
            probs = F.softmax(logits, dim=1)[:, 1]
            y_true.extend(lbl.tolist())
            y_prob.extend(probs.cpu().tolist())
            pids.extend(p)
            diags.extend(d)
    
    y_pred = [1 if p >= threshold else 0 for p in y_prob]
    img_m = compute_metrics(y_true, y_pred, y_prob)
    
    # pt metrics
    df = pd.DataFrame({'pid': pids, 'true': y_true, 'prob': y_prob, 'diag': diags})
    pt_true, pt_prob, pt_pred = [], [], []
    for pid, g in df.groupby('pid'):
        pt_true.append(g['true'].iloc[0])
        mp = g['prob'].mean()
        pt_prob.append(mp)
        pt_pred.append(1 if mp >= threshold else 0)
    pt_m = compute_metrics(pt_true, pt_pred, pt_prob)
    return img_m, pt_m, y_true, y_prob

def select_threshold(y_true, y_prob):
    # Select threshold maximizing F1 score on validation set
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    fscore = (2 * precision * recall) / (precision + recall + 1e-10)
    idx = np.argmax(fscore)
    if idx < len(thresholds):
        return thresholds[idx]
    return 0.5

# ---------------------------------------------------------
# Training Loop
# ---------------------------------------------------------
def train_model(model_name, model, train_loader, val_loader, cw, device, args):
    crit = nn.CrossEntropyLoss(weight=cw.to(device) if cw is not None else None)
    best_auc = -1.0
    best_weights = None
    ckpt_path = os.path.join(OUT_DIR, 'checkpoints', f'{model_name}_best.pth')
    
    history = []
    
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
        
    # Stage 1: Head Only
    model.freeze_backbones()
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    for epoch in range(args.head_epochs):
        tm = run_epoch(True, train_loader, opt)
        vm = run_epoch(False, val_loader)
        logger.info(f"Head Ep {epoch+1} | TLoss {tm['Loss']:.4f} | VLoss {vm['Loss']:.4f} | VAUC {vm['AUC']:.4f}")
        history.append({'epoch': epoch+1, 'stage': 'head', 'train_loss': tm['Loss'], 'val_loss': vm['Loss'], 'val_auc': vm['AUC']})
        if vm['AUC'] > best_auc:
            best_auc = vm['AUC']
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, ckpt_path)
            
    # Stage 2: Full Fine-tuning
    model.unfreeze_backbones()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr * 0.1)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=1)
    patience = 0
    for epoch in range(args.ft_epochs):
        tm = run_epoch(True, train_loader, opt)
        vm = run_epoch(False, val_loader)
        sch.step(vm['AUC'])
        logger.info(f"FT Ep {epoch+1} | TLoss {tm['Loss']:.4f} | VLoss {vm['Loss']:.4f} | VAUC {vm['AUC']:.4f}")
        history.append({'epoch': args.head_epochs + epoch+1, 'stage': 'ft', 'train_loss': tm['Loss'], 'val_loss': vm['Loss'], 'val_auc': vm['AUC']})
        if vm['AUC'] > best_auc:
            best_auc = vm['AUC']
            best_weights = copy.deepcopy(model.state_dict())
            torch.save(best_weights, ckpt_path)
            patience = 0
        else:
            patience += 1
            if patience >= args.patience: 
                logger.info("Early stopping triggered.")
                break
                
    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(OUT_DIR, f"{model_name}_training_history.csv"), index=False)
            
    return best_weights

# ---------------------------------------------------------
# GradCAM
# ---------------------------------------------------------
class DualBranchGradCAM:
    def __init__(self, model):
        self.model = model
        # Attach to the last conv layer of the branches
        self.target_layer_global = model.branch_global.features[-1]
        self.target_layer_roi = model.branch_roi.features[-1]
        
        self.gradients_g = None
        self.activations_g = None
        self.gradients_r = None
        self.activations_r = None
        
        self.target_layer_global.register_forward_hook(self.save_activation_g)
        self.target_layer_global.register_full_backward_hook(self.save_gradient_g)
        
        self.target_layer_roi.register_forward_hook(self.save_activation_r)
        self.target_layer_roi.register_full_backward_hook(self.save_gradient_r)
        
    def save_activation_g(self, module, input, output): self.activations_g = output
    def save_gradient_g(self, module, grad_input, grad_output): self.gradients_g = grad_output[0]
    
    def save_activation_r(self, module, input, output): self.activations_r = output
    def save_gradient_r(self, module, grad_input, grad_output): self.gradients_r = grad_output[0]

    def generate(self, img_g, img_r, target_class=1):
        self.model.eval()
        self.model.zero_grad()
        
        img_g.requires_grad = True
        img_r.requires_grad = True
        
        output = self.model(img_g, img_r)
        target = output[:, target_class]
        target.backward()
        
        prob = torch.softmax(output, dim=1)[0, 1].item()
        
        def get_cam(acts, grads, img_tensor):
            if acts is None or grads is None:
                return np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
            gradients = grads.cpu().data.numpy()[0]
            activations = acts.cpu().data.numpy()[0]
            weights = np.mean(gradients, axis=(1, 2))
            cam = np.zeros(activations.shape[1:], dtype=np.float32)
            for i, w in enumerate(weights):
                cam += w * activations[i]
            cam = np.maximum(cam, 0)
            cam = cv2.resize(cam, (img_tensor.shape[3], img_tensor.shape[2]))
            cam_min, cam_max = np.min(cam), np.max(cam)
            if cam_max - cam_min > 0:
                cam = (cam - cam_min) / (cam_max - cam_min)
            else:
                cam = np.zeros_like(cam)
            return cam

        cam_g = get_cam(self.activations_g, self.gradients_g, img_g)
        cam_r = get_cam(self.activations_r, self.gradients_r, img_r)
        return cam_g, cam_r, prob

def run_gradcam(model, images_dict, device, out_dir):
    cam_tool = DualBranchGradCAM(model)
    transform = get_val_transform()
    
    results = {}
    
    for name, item in images_dict.items():
        g_path = os.path.join(BASE_DIR, item['global'])
        r_path = os.path.join(BASE_DIR, item['roi'])
        
        if not os.path.exists(g_path): continue
            
        img_g_bgr = cv2.imread(g_path)
        img_g_rgb = cv2.cvtColor(img_g_bgr, cv2.COLOR_BGR2RGB)
        img_g_sq = cv2.copyMakeBorder(img_g_rgb, 0, max(0, img_g_rgb.shape[1]-img_g_rgb.shape[0]), 0, max(0, img_g_rgb.shape[0]-img_g_rgb.shape[1]), cv2.BORDER_CONSTANT, value=[0,0,0])
        img_g_resized = cv2.resize(img_g_sq, (IMG_SIZE, IMG_SIZE))
        
        if os.path.exists(r_path):
            img_r_bgr = cv2.imread(r_path)
            img_r_rgb = cv2.cvtColor(img_r_bgr, cv2.COLOR_BGR2RGB)
        else:
            img_r_rgb = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
            
        tensor_g = transform(image=img_g_resized)["image"].unsqueeze(0).to(device)
        tensor_g.requires_grad = True
        tensor_r = transform(image=img_r_rgb)["image"].unsqueeze(0).to(device)
        tensor_r.requires_grad = True
        
        cam_g, cam_r, prob = cam_tool.generate(tensor_g, tensor_r, target_class=1)
        results[name] = prob
        
        fig, axs = plt.subplots(1, 4, figsize=(20, 5))
        axs[0].imshow(img_g_resized)
        axs[0].set_title("Global Image")
        
        hm_g = cv2.applyColorMap(np.uint8(255 * cam_g), cv2.COLORMAP_JET)
        hm_g = cv2.cvtColor(hm_g, cv2.COLOR_BGR2RGB)
        axs[1].imshow(cv2.addWeighted(img_g_resized, 0.5, hm_g, 0.5, 0))
        axs[1].set_title("Global CAM")
        
        axs[2].imshow(img_r_rgb)
        axs[2].set_title("ROI Image")
        
        hm_r = cv2.applyColorMap(np.uint8(255 * cam_r), cv2.COLORMAP_JET)
        hm_r = cv2.cvtColor(hm_r, cv2.COLOR_BGR2RGB)
        axs[3].imshow(cv2.addWeighted(img_r_rgb, 0.5, hm_r, 0.5, 0))
        axs[3].set_title(f"ROI CAM (Prob: {prob:.4f})")
        
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, 'gradcam_results', f"{name}.png"))
        plt.close()
        
    return results

# ---------------------------------------------------------
# Main
# ---------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--head_epochs', type=int, default=1)
    parser.add_argument('--ft_epochs', type=int, default=10)
    parser.add_argument('--patience', type=int, default=3)
    args = parser.parse_args()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Save training config
    config = vars(args)
    config['device'] = str(device)
    config['platform'] = platform.platform()
    with open(os.path.join(OUT_DIR, 'training_config.json'), 'w') as f:
        json.dump(config, f, indent=4)
    
    logger.info("Loading Datasets...")
    
    try:
        tr_df = pd.read_csv(os.path.join(EXPANDED_DATA_DIR, 'expanded_train.csv'))
        tr_r_df = pd.read_csv(os.path.join(EXPANDED_DATA_DIR, 'expanded_train_roi.csv'))
        va_df = pd.read_csv(os.path.join(EXPANDED_DATA_DIR, 'expanded_val.csv'))
        va_r_df = pd.read_csv(os.path.join(EXPANDED_DATA_DIR, 'expanded_val_roi.csv'))
        te_df = pd.read_csv(os.path.join(EXPANDED_DATA_DIR, 'frozen_fecho4d_test.csv'))
        te_r_df = pd.read_csv(os.path.join(EXPANDED_DATA_DIR, 'frozen_fecho4d_test_roi.csv'))
        
        ca_test_csv = os.path.join(EXPANDED_DATA_DIR, 'preprocessed', 'cardium', 'test_manifest.csv')
        ca_test_roi_csv = os.path.join(EXPANDED_DATA_DIR, 'preprocessed', 'cardium', 'test_manifest_roi.csv')
        ca_df = pd.read_csv(ca_test_csv)
        ca_r_df = pd.read_csv(ca_test_roi_csv)
        
        logger.info(f"Train: {len(tr_df)} images, Val: {len(va_df)}, FeEcho: {len(te_df)}, Cardium: {len(ca_df)}")
    except Exception as e:
        logger.error(f"Failed to load datasets: {e}")
        return
        
    n_h = (tr_df['binary_label']==0).sum()
    n_c = (tr_df['binary_label']==1).sum()
    cw = torch.tensor([len(tr_df)/(2*n_h), len(tr_df)/(2*n_c)], dtype=torch.float32)
    logger.info(f"Class weights: {cw.tolist()}")
    
    tt, vt = get_train_transform(), get_val_transform()
    tr_ds = DualBranchDataset(tr_df, tr_r_df, tt)
    va_ds = DualBranchDataset(va_df, va_r_df, vt)
    te_ds = DualBranchDataset(te_df, te_r_df, vt)
    ca_ds = DualBranchDataset(ca_df, ca_r_df, vt)
    
    tr_ld = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    va_ld = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    te_ld = DataLoader(te_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    ca_ld = DataLoader(ca_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    logger.info("Training V3 Dual Branch (Unweighted)...")
    model_unweighted = DualBranchV3().to(device)
    unweighted_ckpt = os.path.join(OUT_DIR, 'checkpoints', 'V3_Unweighted_best.pth')
    if os.path.exists(unweighted_ckpt):
        logger.info(f"Found existing checkpoint {unweighted_ckpt}. Skipping training for Unweighted.")
        w_unweighted = torch.load(unweighted_ckpt, map_location=device)
    else:
        w_unweighted = train_model('V3_Unweighted', model_unweighted, tr_ld, va_ld, None, device, args)
    
    logger.info("Training V3 Dual Branch (Weighted)...")
    model_weighted = DualBranchV3().to(device)
    # Since Weighted training was interrupted, we restart it from scratch
    w_weighted = train_model('V3_Weighted', model_weighted, tr_ld, va_ld, cw, device, args)
    
    # ---------------------------------------------------------
    # Evaluation & Model Selection
    # ---------------------------------------------------------
    model_unweighted.load_state_dict(w_unweighted)
    model_weighted.load_state_dict(w_weighted)
    
    logger.info("Evaluating on Validation set to select best configuration and threshold...")
    im_u, pt_u, yu_true, yu_prob = evaluate_loader(model_unweighted, va_ld, device, desc="Val Unweighted")
    im_w, pt_w, yw_true, yw_prob = evaluate_loader(model_weighted, va_ld, device, desc="Val Weighted")
    
    best_model = None
    best_name = ""
    best_threshold = 0.5
    
    if im_u['AUC'] >= im_w['AUC']:
        best_model = model_unweighted
        best_name = "V3_Unweighted"
        best_threshold = select_threshold(yu_true, yu_prob)
        logger.info(f"Selected Unweighted Model (Val AUC: {im_u['AUC']:.4f}). Optimized threshold: {best_threshold:.4f}")
    else:
        best_model = model_weighted
        best_name = "V3_Weighted"
        best_threshold = select_threshold(yw_true, yw_prob)
        logger.info(f"Selected Weighted Model (Val AUC: {im_w['AUC']:.4f}). Optimized threshold: {best_threshold:.4f}")
        
    with open(os.path.join(OUT_DIR, 'validation_results.json'), 'w') as f:
        json.dump({
            'Unweighted': im_u,
            'Weighted': im_w,
            'Selected_Model': best_name,
            'Selected_Threshold': best_threshold
        }, f, indent=4)
        
    # ---------------------------------------------------------
    # Test Evaluation
    # ---------------------------------------------------------
    logger.info("Evaluating on Test sets...")
    te_im, te_pt, _, _ = evaluate_loader(best_model, te_ld, device, desc="Test FeEcho", threshold=best_threshold)
    with open(os.path.join(OUT_DIR, 'fecho4d_test_results.json'), 'w') as f:
        json.dump({'Image_Level': te_im, 'Patient_Level': te_pt}, f, indent=4)
        
    ca_im, ca_pt, _, _ = evaluate_loader(best_model, ca_ld, device, desc="Test CARDIUM", threshold=best_threshold)
    with open(os.path.join(OUT_DIR, 'cardium_test_results.json'), 'w') as f:
        json.dump({'Image_Level': ca_im, 'Patient_Level': ca_pt}, f, indent=4)
        
    # ---------------------------------------------------------
    # Ablation
    # ---------------------------------------------------------
    logger.info("Running Ablation on CARDIUM...")
    im_full, pt_full, _, _ = evaluate_loader(best_model, ca_ld, device, mode='full', desc="CARDIUM Full", threshold=best_threshold)
    im_g, pt_g, _, _ = evaluate_loader(best_model, ca_ld, device, mode='global_only', desc="CARDIUM Global Only", threshold=best_threshold)
    im_r, pt_r, _, _ = evaluate_loader(best_model, ca_ld, device, mode='roi_only', desc="CARDIUM ROI Only", threshold=best_threshold)
    
    with open(os.path.join(OUT_DIR, 'ablation_results.json'), 'w') as f:
        json.dump({'Full': im_full, 'Global': im_g, 'ROI': im_r}, f, indent=4)
        
    # ---------------------------------------------------------
    # GradCAM External Stress Test
    # ---------------------------------------------------------
    logger.info("Running External Stress Test with GradCAM...")
    stress_images = {
        "1_FP_Normal": {
            "global": "datasets/Processed/expanded_v1/preprocessed/cardium/test/3_aedxf00925rrfgkl0.png",
            "roi": "datasets/Processed/expanded_v1/preprocessed/cardium/test_roi/3_aedxf00925rrfgkl0.png"
        },
        "2_FN_VSD_Like": {
            "global": "datasets/Processed/expanded_v1/preprocessed/cardium/test/1_aedxf00014rrfgkl0.png",
            "roi": "datasets/Processed/expanded_v1/preprocessed/cardium/test_roi/1_aedxf00014rrfgkl0.png"
        },
        "3_FN_ToF": {
            "global": "datasets/Processed/preprocessed/fecho4d/images/val/Patient051_slice001time025.png",
            "roi": "datasets/Processed/expanded_v1/preprocessed/fecho4d/images/val_roi/Patient051_slice001time025.png"
        },
        "4_TP_Correct_CHD": {
            "global": "datasets/Processed/expanded_v1/preprocessed/cardium/test/7_aedxf00029rrfgkl0.png",
            "roi": "datasets/Processed/expanded_v1/preprocessed/cardium/test_roi/7_aedxf00029rrfgkl0.png"
        },
        "5_TN_Correct_Healthy": {
            "global": "datasets/Processed/expanded_v1/preprocessed/cardium/test/24_aedxf00925rrfgkl0.png",
            "roi": "datasets/Processed/expanded_v1/preprocessed/cardium/test_roi/24_aedxf00925rrfgkl0.png"
        }
    }
    stress_res = run_gradcam(best_model, stress_images, device, OUT_DIR)
    with open(os.path.join(OUT_DIR, 'external_stress_test_results.json'), 'w') as f:
        json.dump(stress_res, f, indent=4)
        
    # ---------------------------------------------------------
    # Final Report
    # ---------------------------------------------------------
    logger.info("Generating Final Report...")
    report_path = os.path.join(OUT_DIR, "PHASE16_CPU_FULL_V3_REPORT.md")
    with open(report_path, "w") as f:
        f.write("# PHASE 16.5 CPU FULL TRAINING COMPLETE\n\n")
        f.write("## 1. Overview\n")
        f.write("This report details the execution and results of the full V3 Dual-Branch architecture trained on CPU. "
                "This ensures the highest level of scientific integrity matching the intended GPU experiment.\n\n")
        f.write(f"**Best Model**: {best_name}\n")
        f.write(f"**Validation Threshold**: {best_threshold:.4f}\n\n")
        
        f.write("## 2. Validation Metrics\n")
        f.write(f"- Validation AUC (Image): {im_u['AUC'] if best_name=='V3_Unweighted' else im_w['AUC']:.4f}\n\n")
        
        f.write("## 3. FeEcho4D Test\n")
        f.write(f"- Image AUC: {te_im['AUC']:.4f}\n")
        f.write(f"- Patient AUC: {te_pt['AUC']:.4f}\n")
        f.write(f"- Patient Specificity: {te_pt['Specificity']:.4f}\n")
        f.write(f"- Patient Sensitivity: {te_pt['Recall']:.4f}\n\n")
        
        f.write("## 4. CARDIUM Test\n")
        f.write(f"- Image AUC: {ca_im['AUC']:.4f}\n")
        f.write(f"- Patient AUC: {ca_pt['AUC']:.4f}\n")
        f.write(f"- Patient Specificity: {ca_pt['Specificity']:.4f}\n")
        f.write(f"- Patient Sensitivity: {ca_pt['Recall']:.4f}\n\n")
        
        f.write("## 5. Ablation Results (CARDIUM Patient AUC)\n")
        f.write(f"- Full Dual-Branch: {pt_full['AUC']:.4f}\n")
        f.write(f"- Global-Only: {pt_g['AUC']:.4f}\n")
        f.write(f"- ROI-Only: {pt_r['AUC']:.4f}\n\n")
        
        f.write("## 6. External Stress Test (Probabilities)\n")
        for k, v in stress_res.items():
            f.write(f"- {k}: {v:.4f}\n")
        f.write("\n")
        
        f.write("## 7. Production Recommendation\n")
        if te_pt['AUC'] > 0.95 and ca_pt['AUC'] > 0.95 and te_pt['Specificity'] >= 0.8:
            f.write("RECOMMENDATION: **V3 Model (Dual Branch)** demonstrates significant improvement without loss of specificity. Replace Phase 10-A.\n")
        else:
            f.write("RECOMMENDATION: **Phase 10-A** remains the production model. V3 did not meaningfully outperform without degradation in key safety metrics (specificity/robustness).\n")
            
    logger.info("PHASE 16.5 CPU FULL TRAINING COMPLETE")
    with open(report_path, "r") as f:
        print(f.read())

if __name__ == '__main__':
    main()
