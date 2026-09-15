import os
import sys
import time
import argparse
import json
import random
import signal
import numpy as np
import pandas as pd
import cv2
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# =====================================================================
# PATHS & CONSTANTS
# =====================================================================
BASE_DIR = os.getcwd()
PREPROCESSED_DIR = os.path.join(BASE_DIR, 'datasets', 'Processed', 'preprocessed')
FETAL_PLANES_DIR = os.path.join(PREPROCESSED_DIR, 'fetal_planes')
OUT_DIR = os.path.join(BASE_DIR, 'outputs', 'brain_plane_classification')

CHECKPOINTS_DIR = os.path.join(OUT_DIR, 'checkpoints')
LOGS_DIR = os.path.join(OUT_DIR, 'logs')
METRICS_DIR = os.path.join(OUT_DIR, 'metrics')
REPORTS_DIR = os.path.join(OUT_DIR, 'reports')

for d in [CHECKPOINTS_DIR, LOGS_DIR, METRICS_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

LOG_FILE = os.path.join(LOGS_DIR, 'phase9_training.log')
LATEST_CKPT_PATH = os.path.join(CHECKPOINTS_DIR, 'latest_checkpoint.pth')
BEST_MODEL_PATH = os.path.join(CHECKPOINTS_DIR, 'best_model.pth')

IMG_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# =====================================================================
# LOGGING UTILITY
# =====================================================================
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

def log_msg(msg):
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    formatted = f"[{timestamp}] {msg}"
    try:
        print(formatted, flush=True)
    except UnicodeEncodeError:
        safe_str = formatted.encode('ascii', errors='replace').decode('ascii')
        print(safe_str, flush=True)
    try:
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(formatted + '\n')
            f.flush()
    except Exception:
        pass

# =====================================================================
# CLASS MAPPINGS
# =====================================================================
PLANE_CLASSES = [
    'Fetal brain', 'Fetal thorax', 'Fetal abdomen',
    'Fetal femur', 'Maternal cervix', 'Other'
]
PLANE_TO_IDX = {cls: idx for idx, cls in enumerate(PLANE_CLASSES)}

BRAIN_PLANE_CLASSES = [
    'Trans-thalamic', 'Trans-cerebellum', 'Trans-ventricular', 'Other'
]
BRAIN_PLANE_TO_IDX = {cls: idx for idx, cls in enumerate(BRAIN_PLANE_CLASSES)}

# =====================================================================
# SPLIT LOADING & PATIENT LEAKAGE CHECK
# =====================================================================
def load_and_verify_splits():
    splits = {}
    patients = {}
    plane_dist = defaultdict(lambda: defaultdict(int))
    brain_dist = defaultdict(lambda: defaultdict(int))

    for s_name in ['train', 'val', 'test']:
        manifest_path = os.path.join(FETAL_PLANES_DIR, f'{s_name}_manifest.csv')
        if not os.path.exists(manifest_path):
            log_msg(f"ERROR: Manifest not found: {manifest_path}")
            return None

        df = pd.read_csv(manifest_path)
        splits[s_name] = df
        patients[s_name] = set(df['patient_id'].unique())

        for p in df['plane']:
            plane_dist[s_name][p] += 1

        for bp in df[df['plane'] == 'Fetal brain']['brain_plane']:
            brain_dist[s_name][bp] += 1

    # Leakage check
    log_msg("--- PATIENT LEAKAGE CHECK ---")
    leakage = False
    overlap_tr_val = patients['train'].intersection(patients['val'])
    overlap_tr_te = patients['train'].intersection(patients['test'])
    overlap_val_te = patients['val'].intersection(patients['test'])

    if overlap_tr_val:
        log_msg(f"[FAIL] Train/Val patient overlap detected: {len(overlap_tr_val)} patients")
        leakage = True
    else:
        log_msg("[PASS] Zero patient overlap between Train and Val")

    if overlap_tr_te:
        log_msg(f"[FAIL] Train/Test patient overlap detected: {len(overlap_tr_te)} patients")
        leakage = True
    else:
        log_msg("[PASS] Zero patient overlap between Train and Test")

    if overlap_val_te:
        log_msg(f"[FAIL] Val/Test patient overlap detected: {len(overlap_val_te)} patients")
        leakage = True
    else:
        log_msg("[PASS] Zero patient overlap between Val and Test")

    if leakage:
        return None

    log_msg("\n--- DATASET DISTRIBUTION ---")
    for s_name in ['train', 'val', 'test']:
        log_msg(f"[{s_name.upper()}] Images: {len(splits[s_name])}, Patients: {len(patients[s_name])}")
        log_msg(f"  Planes: {dict(plane_dist[s_name])}")
        log_msg(f"  Brain Sub-Planes: {dict(brain_dist[s_name])}")

    return splits

# =====================================================================
# DATASET
# =====================================================================
class FetalPlanesDataset(Dataset):
    def __init__(self, df, is_train=False):
        self.df = df.reset_index(drop=True)
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(PREPROCESSED_DIR, row['image_path'])

        img = cv2.imread(img_path)
        if img is None:
            raise RuntimeError(f"Failed to read image: {img_path}")

        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if img.shape[0] != IMG_SIZE or img.shape[1] != IMG_SIZE:
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

        # Augmentation for training
        if self.is_train:
            if random.random() > 0.5:
                img = cv2.flip(img, 1)  # Horizontal flip

        # Normalize with ImageNet mean and std
        img = img.astype(np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        img_tensor = torch.from_numpy(img).permute(2, 0, 1)  # (C, H, W)

        # Plane label
        plane_str = row['plane']
        plane_idx = PLANE_TO_IDX.get(plane_str, PLANE_TO_IDX['Other'])

        # Brain plane label (only supervised if plane is 'Fetal brain')
        brain_plane_str = row.get('brain_plane', 'Other')
        if plane_str == 'Fetal brain':
            brain_idx = BRAIN_PLANE_TO_IDX.get(brain_plane_str, BRAIN_PLANE_TO_IDX['Other'])
        else:
            brain_idx = -1  # Ignore index

        return img_tensor, plane_idx, brain_idx, row['patient_id'], row['image_path']

# =====================================================================
# DUAL-HEAD ARCHITECTURE
# =====================================================================
class DualHeadFetalPlaneModel(nn.Module):
    def __init__(self):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        self.backbone = models.efficientnet_b0(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()

        # Primary Head: 6 Anatomical Planes
        self.plane_head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, len(PLANE_CLASSES))
        )

        # Secondary Head: 4 Brain Sub-Planes
        self.brain_head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, len(BRAIN_PLANE_CLASSES))
        )

    def forward(self, x):
        features = self.backbone(x)
        plane_logits = self.plane_head(features)
        brain_logits = self.brain_head(features)
        return plane_logits, brain_logits

# =====================================================================
# SEEDING
# =====================================================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

# =====================================================================
# EVALUATION ROUTINE
# =====================================================================
def evaluate(model, loader, criterion_plane, criterion_brain, device, max_batches=None):
    model.eval()
    total_loss = 0.0
    total_plane_loss = 0.0
    total_brain_loss = 0.0
    batch_count = 0

    plane_preds, plane_trues, plane_probs = [], [], []
    brain_preds, brain_trues, brain_probs = [], [], []
    meta_pids, meta_paths = [], []

    with torch.no_grad():
        for batch_idx, (imgs, p_labels, b_labels, pids, paths) in enumerate(loader, 1):
            imgs = imgs.to(device)
            p_labels = p_labels.to(device)
            b_labels = b_labels.to(device)

            p_logits, b_logits = model(imgs)

            l_p = criterion_plane(p_logits, p_labels)
            has_brain = (b_labels != -1).sum() > 0
            if has_brain:
                l_b = criterion_brain(b_logits, b_labels)
                loss = l_p + l_b
                total_brain_loss += l_b.item()
            else:
                loss = l_p

            total_loss += loss.item()
            total_plane_loss += l_p.item()
            batch_count += 1

            p_prob = F.softmax(p_logits, dim=1).cpu().numpy()
            b_prob = F.softmax(b_logits, dim=1).cpu().numpy()

            plane_preds.extend(np.argmax(p_prob, axis=1))
            plane_trues.extend(p_labels.cpu().numpy())
            plane_probs.extend(p_prob)

            # Brain sub-plane predictions
            b_labels_np = b_labels.cpu().numpy()
            for i in range(len(b_labels_np)):
                if b_labels_np[i] != -1:
                    brain_trues.append(b_labels_np[i])
                    brain_preds.append(np.argmax(b_prob[i]))
                    brain_probs.append(b_prob[i])

            meta_pids.extend(pids)
            meta_paths.extend(paths)

            if max_batches and batch_idx >= max_batches:
                break

    avg_loss = total_loss / max(1, batch_count)
    avg_plane_loss = total_plane_loss / max(1, batch_count)
    avg_brain_loss = total_brain_loss / max(1, batch_count)

    # Plane metrics
    plane_acc = accuracy_score(plane_trues, plane_preds)
    plane_macro_f1 = f1_score(plane_trues, plane_preds, average='macro', zero_division=0)
    plane_weighted_f1 = f1_score(plane_trues, plane_preds, average='weighted', zero_division=0)

    # Brain plane metrics
    if len(brain_trues) > 0:
        brain_acc = accuracy_score(brain_trues, brain_preds)
        brain_macro_f1 = f1_score(brain_trues, brain_preds, average='macro', zero_division=0)
        brain_weighted_f1 = f1_score(brain_trues, brain_preds, average='weighted', zero_division=0)
    else:
        brain_acc = 0.0
        brain_macro_f1 = 0.0
        brain_weighted_f1 = 0.0

    # Composite metric for model selection: harmonic mean or average macro F1
    composite_f1 = 0.6 * plane_macro_f1 + 0.4 * brain_macro_f1

    metrics = {
        'loss': avg_loss,
        'plane_loss': avg_plane_loss,
        'brain_loss': avg_brain_loss,
        'plane_acc': plane_acc,
        'plane_macro_f1': plane_macro_f1,
        'plane_weighted_f1': plane_weighted_f1,
        'brain_acc': brain_acc,
        'brain_macro_f1': brain_macro_f1,
        'brain_weighted_f1': brain_weighted_f1,
        'composite_f1': composite_f1,
        'plane_trues': plane_trues,
        'plane_preds': plane_preds,
        'brain_trues': brain_trues,
        'brain_preds': brain_preds,
        'meta_pids': meta_pids,
        'meta_paths': meta_paths,
    }
    return metrics

# =====================================================================
# RESUME & CHECKPOINT UTILS
# =====================================================================
def save_checkpoint(filepath, epoch, model, optimizer, scheduler, best_score, best_epoch, history, total_epochs):
    state = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
        'best_score': best_score,
        'best_epoch': best_epoch,
        'history': history,
        'total_epochs': total_epochs,
        'timestamp': time.time()
    }
    torch.save(state, filepath)

def load_checkpoint(filepath, model, optimizer=None, scheduler=None):
    if not os.path.exists(filepath):
        return None
    try:
        ckpt = torch.load(filepath, map_location='cpu')
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
            if optimizer and 'optimizer_state_dict' in ckpt and ckpt['optimizer_state_dict']:
                optimizer.load_state_dict(ckpt['optimizer_state_dict'])
            if scheduler and 'scheduler_state_dict' in ckpt and ckpt['scheduler_state_dict']:
                scheduler.load_state_dict(ckpt['scheduler_state_dict'])
            return ckpt
        elif isinstance(ckpt, dict):
            # Pure state dict
            model.load_state_dict(ckpt)
            return {'model_state_dict': ckpt}
        return None
    except Exception as e:
        log_msg(f"[WARNING] Failed to load checkpoint {filepath}: {e}")
        return None

# =====================================================================
# FINAL TEST EVALUATION & REPORTING
# =====================================================================
def run_final_test_evaluation(model, test_loader, criterion_plane, criterion_brain, device):
    log_msg("\n" + "="*70)
    log_msg("PHASE 9: EVALUATING BEST MODEL ON UNSEEN TEST SET")
    log_msg("="*70)

    test_metrics = evaluate(model, test_loader, criterion_plane, criterion_brain, device)

    # 1. Plane Classification Report
    plane_rep = classification_report(
        test_metrics['plane_trues'],
        test_metrics['plane_preds'],
        target_names=PLANE_CLASSES,
        digits=4,
        output_dict=True,
        zero_division=0
    )
    plane_rep_str = classification_report(
        test_metrics['plane_trues'],
        test_metrics['plane_preds'],
        target_names=PLANE_CLASSES,
        digits=4,
        zero_division=0
    )

    # 2. Brain Plane Classification Report
    brain_rep = classification_report(
        test_metrics['brain_trues'],
        test_metrics['brain_preds'],
        target_names=BRAIN_PLANE_CLASSES,
        digits=4,
        output_dict=True,
        zero_division=0
    )
    brain_rep_str = classification_report(
        test_metrics['brain_trues'],
        test_metrics['brain_preds'],
        target_names=BRAIN_PLANE_CLASSES,
        digits=4,
        zero_division=0
    )

    # 3. Confusion Matrices
    plane_cm = confusion_matrix(test_metrics['plane_trues'], test_metrics['plane_preds'])
    brain_cm = confusion_matrix(test_metrics['brain_trues'], test_metrics['brain_preds'])

    # Save Confusion Matrices to CSV
    plane_cm_df = pd.DataFrame(plane_cm, index=PLANE_CLASSES, columns=PLANE_CLASSES)
    plane_cm_df.to_csv(os.path.join(METRICS_DIR, 'confusion_matrix_plane.csv'))

    brain_cm_df = pd.DataFrame(brain_cm, index=BRAIN_PLANE_CLASSES, columns=BRAIN_PLANE_CLASSES)
    brain_cm_df.to_csv(os.path.join(METRICS_DIR, 'confusion_matrix_brain.csv'))

    # Save Test Metrics JSON
    metrics_summary = {
        'plane_accuracy': float(test_metrics['plane_acc']),
        'plane_macro_f1': float(test_metrics['plane_macro_f1']),
        'plane_weighted_f1': float(test_metrics['plane_weighted_f1']),
        'brain_plane_accuracy': float(test_metrics['brain_acc']),
        'brain_plane_macro_f1': float(test_metrics['brain_macro_f1']),
        'brain_plane_weighted_f1': float(test_metrics['brain_weighted_f1']),
        'composite_f1': float(test_metrics['composite_f1']),
        'plane_classification_report': plane_rep,
        'brain_plane_classification_report': brain_rep,
    }
    metrics_json_path = os.path.join(METRICS_DIR, 'phase9_test_metrics.json')
    with open(metrics_json_path, 'w') as f:
        json.dump(metrics_summary, f, indent=2)

    # Log to Console
    log_msg("\n--- PRIMARY TASK: 6 ANATOMICAL PLANES (TEST SET) ---")
    log_msg(f"Accuracy:    {test_metrics['plane_acc']*100:.2f}%")
    log_msg(f"Macro F1:    {test_metrics['plane_macro_f1']:.4f}")
    log_msg(f"Weighted F1: {test_metrics['plane_weighted_f1']:.4f}")
    log_msg("\nDetailed Classification Report (Planes):\n" + plane_rep_str)

    log_msg("\n--- SECONDARY TASK: 4 BRAIN SUB-PLANES (TEST SET) ---")
    log_msg(f"Accuracy:    {test_metrics['brain_acc']*100:.2f}%")
    log_msg(f"Macro F1:    {test_metrics['brain_macro_f1']:.4f}")
    log_msg(f"Weighted F1: {test_metrics['brain_weighted_f1']:.4f}")
    log_msg("\nDetailed Classification Report (Brain Planes):\n" + brain_rep_str)

    # Save Final Report
    final_report_path = os.path.join(REPORTS_DIR, 'phase9_final_report.txt')
    with open(final_report_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("PHASE 9: FETAL BRAIN PLANE CLASSIFICATION — FINAL REPORT\n")
        f.write("="*70 + "\n\n")
        f.write("Primary Task: 6 Anatomical Planes\n")
        f.write(f"Accuracy:    {test_metrics['plane_acc']*100:.2f}%\n")
        f.write(f"Macro F1:    {test_metrics['plane_macro_f1']:.4f}\n")
        f.write(f"Weighted F1: {test_metrics['plane_weighted_f1']:.4f}\n\n")
        f.write(plane_rep_str + "\n\n")
        f.write("Secondary Task: 4 Brain Sub-Planes\n")
        f.write(f"Accuracy:    {test_metrics['brain_acc']*100:.2f}%\n")
        f.write(f"Macro F1:    {test_metrics['brain_macro_f1']:.4f}\n")
        f.write(f"Weighted F1: {test_metrics['brain_weighted_f1']:.4f}\n\n")
        f.write(brain_rep_str + "\n\n")
        f.write("Artifacts Generated:\n")
        f.write(f" - Best Checkpoint: {BEST_MODEL_PATH}\n")
        f.write(f" - Test Metrics:    {metrics_json_path}\n")
        f.write(f" - Plane Confusion: {os.path.join(METRICS_DIR, 'confusion_matrix_plane.csv')}\n")
        f.write(f" - Brain Confusion: {os.path.join(METRICS_DIR, 'confusion_matrix_brain.csv')}\n")

    log_msg(f"[SUCCESS] Final test evaluation report saved to: {final_report_path}")
    log_msg(f"[SUCCESS] Test metrics saved to: {metrics_json_path}")
    return metrics_summary

# =====================================================================
# MAIN TRAINING PIPELINE
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="Phase 9 Fetal Brain Plane Classification")
    parser.add_argument('--smoke-test', action='store_true', help='Run a quick 1-epoch smoke test')
    parser.add_argument('--epochs', type=int, default=5, help='Total training epochs (default: 5)')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size (default: 32)')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate (default: 1e-4)')
    parser.add_argument('--force-restart', action='store_true', help='Ignore existing checkpoint and restart from epoch 1')
    parser.add_argument('--eval-only', action='store_true', help='Only evaluate on test set with best checkpoint')
    args = parser.parse_args()

    set_seed(42)

    total_epochs = 1 if args.smoke_test else args.epochs
    mode_str = "SMOKE TEST" if args.smoke_test else f"FULL TRAINING ({total_epochs} EPOCHS)"

    log_msg("="*70)
    log_msg(f"PHASE 9: FETAL BRAIN PLANE CLASSIFICATION — {mode_str}")
    log_msg("="*70)

    # 1. Verification
    splits = load_and_verify_splits()
    if not splits:
        log_msg("ABORTING: Sanity checks failed.")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log_msg(f"Compute Device: {device}")

    # 2. Datasets & Loaders
    log_msg("\n--- BUILDING DATASETS ---")
    train_ds = FetalPlanesDataset(splits['train'], is_train=True)
    val_ds = FetalPlanesDataset(splits['val'], is_train=False)
    test_ds = FetalPlanesDataset(splits['test'], is_train=False)

    batch_size = 4 if args.smoke_test else args.batch_size
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    # 3. Model Architecture
    model = DualHeadFetalPlaneModel().to(device)

    # Class Weights for Imbalance
    train_df = splits['train']

    # Plane weights
    p_counts = train_df['plane'].value_counts()
    p_weights = torch.tensor([
        len(train_df) / max(1, p_counts.get(cls, 1)) for cls in PLANE_CLASSES
    ], dtype=torch.float32).to(device)
    p_weights = p_weights / p_weights.sum()

    # Brain plane weights
    brain_df = train_df[train_df['plane'] == 'Fetal brain']
    b_counts = brain_df['brain_plane'].value_counts()
    b_weights = torch.tensor([
        len(brain_df) / max(1, b_counts.get(cls, 1)) for cls in BRAIN_PLANE_CLASSES
    ], dtype=torch.float32).to(device)
    b_weights = b_weights / b_weights.sum()

    criterion_plane = nn.CrossEntropyLoss(weight=p_weights)
    criterion_brain = nn.CrossEntropyLoss(weight=b_weights, ignore_index=-1)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=1
    )

    # 4. Check for Evaluation Only
    if args.eval_only:
        log_msg("--- RUNNING IN EVAL-ONLY MODE ---")
        if os.path.exists(BEST_MODEL_PATH):
            load_checkpoint(BEST_MODEL_PATH, model)
            log_msg(f"Loaded weights from {BEST_MODEL_PATH}")
        elif os.path.exists(LATEST_CKPT_PATH):
            load_checkpoint(LATEST_CKPT_PATH, model)
            log_msg(f"Loaded weights from {LATEST_CKPT_PATH}")
        else:
            log_msg("No checkpoint found. Evaluating initialized model.")
        run_final_test_evaluation(model, test_loader, criterion_plane, criterion_brain, device)
        return

    # 5. Checkpoint & Resume Logic
    start_epoch = 1
    best_score = -1.0
    best_epoch = 0
    history = {
        'train_loss': [], 'val_loss': [],
        'val_plane_acc': [], 'val_plane_f1': [],
        'val_brain_acc': [], 'val_brain_f1': [],
        'val_composite_f1': []
    }

    if not args.force_restart and os.path.exists(LATEST_CKPT_PATH):
        ckpt = load_checkpoint(LATEST_CKPT_PATH, model, optimizer, scheduler)
        if ckpt:
            start_epoch = ckpt.get('epoch', 0) + 1
            best_score = ckpt.get('best_score', -1.0)
            best_epoch = ckpt.get('best_epoch', 0)
            history = ckpt.get('history', history)
            log_msg("\n" + "="*70)
            log_msg(f"[RESUME DETECTED] Found checkpoint at: {LATEST_CKPT_PATH}")
            log_msg(f"[RESUME] Successfully restored state up to completed Epoch {ckpt.get('epoch', 0)}.")
            log_msg(f"[RESUME] Best validation score so far: {best_score:.4f} (Epoch {best_epoch})")
            log_msg(f"[RESUME] Resuming training from Epoch {start_epoch} of {total_epochs}...")
            log_msg("="*70 + "\n")

    if start_epoch > total_epochs:
        log_msg(f"[INFO] All {total_epochs} epochs have already completed!")
        log_msg("[INFO] Loading best model checkpoint and proceeding to test set evaluation...")
        if os.path.exists(BEST_MODEL_PATH):
            load_checkpoint(BEST_MODEL_PATH, model)
        run_final_test_evaluation(model, test_loader, criterion_plane, criterion_brain, device)
        return

    # 6. Training Loop with Graceful KeyboardInterrupt
    num_train_batches = len(train_loader)

    log_msg(f"Starting Training Run: Epochs {start_epoch} to {total_epochs} | Batch Size: {batch_size}")
    log_msg(f"Train Batches: {num_train_batches} | Val Batches: {len(val_loader)}")

    current_epoch = start_epoch

    try:
        for epoch in range(start_epoch, total_epochs + 1):
            current_epoch = epoch
            epoch_start_time = time.time()
            model.train()

            train_loss = 0.0
            plane_train_loss = 0.0
            brain_train_loss = 0.0
            batch_count = 0

            log_msg(f"\n>>> Epoch [{epoch}/{total_epochs}] Starting...")

            for batch_idx, (imgs, p_labels, b_labels, pids, paths) in enumerate(train_loader, 1):
                batch_start = time.time()
                imgs = imgs.to(device)
                p_labels = p_labels.to(device)
                b_labels = b_labels.to(device)

                optimizer.zero_grad()
                p_logits, b_logits = model(imgs)

                l_p = criterion_plane(p_logits, p_labels)
                has_brain = (b_labels != -1).sum() > 0
                if has_brain:
                    l_b = criterion_brain(b_logits, b_labels)
                    loss = l_p + l_b
                    brain_train_loss += l_b.item()
                else:
                    loss = l_p

                loss.backward()
                optimizer.step()

                train_loss += loss.item()
                plane_train_loss += l_p.item()
                batch_count += 1
                batch_time = time.time() - batch_start

                # Live progress update every 10 batches (or every batch if smoke test)
                if args.smoke_test or batch_idx % 10 == 0 or batch_idx == num_train_batches:
                    pct = (batch_idx / num_train_batches) * 100.0
                    bar_len = 20
                    filled = int(round(bar_len * batch_idx / float(num_train_batches)))
                    bar = '=' * filled + '-' * (bar_len - filled)
                    eta_sec = batch_time * (num_train_batches - batch_idx)
                    eta_str = f"{int(eta_sec // 60)}m {int(eta_sec % 60)}s" if eta_sec >= 60 else f"{int(eta_sec)}s"

                    log_msg(
                        f"Epoch [{epoch}/{total_epochs}] |[{bar}]| {batch_idx:3d}/{num_train_batches} ({pct:5.1f}%) "
                        f"| Loss: {loss.item():.4f} | Speed: {batch_time:.2f}s/bt | ETA: {eta_str}"
                    )

                if args.smoke_test and batch_idx >= 5:
                    log_msg(" [Smoke Test] Truncating epoch for quick validation.")
                    break

            avg_train_loss = train_loss / max(1, batch_count)
            history['train_loss'].append(avg_train_loss)

            # Validation
            val_start = time.time()
            val_metrics = evaluate(
                model, val_loader, criterion_plane, criterion_brain, device,
                max_batches=3 if args.smoke_test else None
            )
            val_duration = time.time() - val_start

            val_comp_f1 = val_metrics['composite_f1']
            scheduler.step(val_comp_f1)

            history['val_loss'].append(val_metrics['loss'])
            history['val_plane_acc'].append(val_metrics['plane_acc'])
            history['val_plane_f1'].append(val_metrics['plane_macro_f1'])
            history['val_brain_acc'].append(val_metrics['brain_acc'])
            history['val_brain_f1'].append(val_metrics['brain_macro_f1'])
            history['val_composite_f1'].append(val_comp_f1)

            epoch_time = time.time() - epoch_start_time

            log_msg(
                f"--> Epoch [{epoch}/{total_epochs}] Completed ({epoch_time:.1f}s) | "
                f"Train Loss: {avg_train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
                f"Plane Acc: {val_metrics['plane_acc']*100:.1f}% | Plane F1: {val_metrics['plane_macro_f1']:.4f} | "
                f"Brain Acc: {val_metrics['brain_acc']*100:.1f}% | Brain F1: {val_metrics['brain_macro_f1']:.4f} | "
                f"Composite F1: {val_comp_f1:.4f}"
            )

            # Check for best model
            is_best = val_comp_f1 > best_score
            if is_best:
                best_score = val_comp_f1
                best_epoch = epoch
                torch.save(model.state_dict(), BEST_MODEL_PATH)
                log_msg(f"  [*] New Best Model saved! (Composite F1: {best_score:.4f} at Epoch {epoch})")

            # Always save latest checkpoint after each epoch
            save_checkpoint(
                LATEST_CKPT_PATH,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_score=best_score,
                best_epoch=best_epoch,
                history=history,
                total_epochs=total_epochs
            )
            log_msg(f"  [CKPT] Latest checkpoint saved to: {LATEST_CKPT_PATH}")

            if args.smoke_test:
                break

    except KeyboardInterrupt:
        log_msg("\n" + "!"*70)
        log_msg(f"[INTERRUPT] Caught Ctrl+C / KeyboardInterrupt during Epoch {current_epoch}!")
        log_msg("[INTERRUPT] Saving safe recovery checkpoint before exit...")
        save_checkpoint(
            LATEST_CKPT_PATH,
            epoch=current_epoch - 1,  # Last completed epoch
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_score=best_score,
            best_epoch=best_epoch,
            history=history,
            total_epochs=total_epochs
        )
        log_msg(f"[INTERRUPT] State successfully saved to '{LATEST_CKPT_PATH}'.")
        log_msg(f"[INTERRUPT] Completed epochs safely preserved: {current_epoch - 1}")
        log_msg("[INTERRUPT] You can resume anytime! Simply run the script again.")
        log_msg("!"*70 + "\n")
        sys.exit(0)

    # 7. Final Evaluation on Test Set
    if not args.smoke_test:
        log_msg("\n" + "="*70)
        log_msg("ALL TRAINING EPOCHS COMPLETED! LOADING BEST MODEL...")
        log_msg("="*70)
        if os.path.exists(BEST_MODEL_PATH):
            model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
            log_msg(f"Loaded Best Model weights from Epoch {best_epoch} (Composite F1: {best_score:.4f})")
        else:
            log_msg("Best model not found, using current model weights.")

        run_final_test_evaluation(model, test_loader, criterion_plane, criterion_brain, device)
    else:
        log_msg("\n[SMOKE TEST] Completed successfully without errors.")

if __name__ == '__main__':
    main()
