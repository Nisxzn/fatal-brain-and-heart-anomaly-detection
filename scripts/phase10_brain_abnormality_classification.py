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
BRAIN_ABN_DIR = os.path.join(PREPROCESSED_DIR, 'brain_abnormalities')
OUT_DIR = os.path.join(BASE_DIR, 'outputs', 'phase10_brain_abnormality')

CHECKPOINTS_DIR = os.path.join(OUT_DIR, 'checkpoints')
LOGS_DIR = os.path.join(OUT_DIR, 'logs')
METRICS_DIR = os.path.join(OUT_DIR, 'metrics')
REPORTS_DIR = os.path.join(OUT_DIR, 'reports')

for d in [CHECKPOINTS_DIR, LOGS_DIR, METRICS_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

LOG_FILE = os.path.join(LOGS_DIR, 'phase10_training.log')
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
BINARY_CLASSES = ['Normal', 'Abnormal']
BINARY_TO_IDX = {cls: idx for idx, cls in enumerate(BINARY_CLASSES)}

# The 16 multiclass categories
MULTI_CLASSES = [
    'normal', 'mild-ventriculomegaly', 'moderate-ventriculomegaly', 
    'encephalocele', 'arachnoid-cyst', 'cerebellah-hypoplasia', 
    'severe-ventriculomegaly', 'polencephaly', 'colphocephaly', 
    'intracranial-hemorrdge', 'anold-chiari-malformation', 'm-magna', 
    'hydracenphaly', 'holoprosencephaly', 'intracranial-tumor', 'vein-of-galen'
]
MULTI_TO_IDX = {cls: idx for idx, cls in enumerate(MULTI_CLASSES)}

# =====================================================================
# DATASET & LEAKAGE CHECK
# =====================================================================
def load_and_verify_splits():
    splits = {}
    cases = {}
    binary_dist = defaultdict(lambda: defaultdict(int))
    multi_dist = defaultdict(lambda: defaultdict(int))

    for s_name in ['train', 'val', 'test']:
        manifest_path = os.path.join(BRAIN_ABN_DIR, f'{s_name}_manifest.csv')
        if not os.path.exists(manifest_path):
            log_msg(f"ERROR: Manifest not found: {manifest_path}")
            return None
        
        df = pd.read_csv(manifest_path)
        splits[s_name] = df
        cases[s_name] = set(df['case_id'])
        
        for _, row in df.iterrows():
            b_label = int(row['binary_label'])
            m_label = row['abnormality_class']
            binary_dist[s_name][b_label] += 1
            multi_dist[s_name][m_label] += 1

    # Leakage check
    train_cases = cases['train']
    val_cases = cases['val']
    test_cases = cases['test']

    t_v = train_cases.intersection(val_cases)
    t_t = train_cases.intersection(test_cases)
    v_t = val_cases.intersection(test_cases)

    log_msg("=== SPLIT VERIFICATION ===")
    log_msg(f"Train images: {len(splits['train'])}")
    log_msg(f"Val images  : {len(splits['val'])}")
    log_msg(f"Test images : {len(splits['test'])}")
    
    if len(t_v) > 0 or len(t_t) > 0 or len(v_t) > 0:
        log_msg("FATAL: CASE LEAKAGE DETECTED!")
        log_msg(f"Train/Val intersection: {len(t_v)}")
        log_msg(f"Train/Test intersection: {len(t_t)}")
        log_msg(f"Val/Test intersection: {len(v_t)}")
        return None
    else:
        log_msg("SUCCESS: Zero case leakage between splits.")

    log_msg("--- Binary Distribution (Normal=0, Abnormal=1) ---")
    for s in ['train', 'val', 'test']:
        log_msg(f"{s.upper()}: Normal={binary_dist[s][0]}, Abnormal={binary_dist[s][1]}")

    return splits

class BrainAbnormalityDataset(Dataset):
    def __init__(self, df, base_dir, augment=False):
        self.df = df.reset_index(drop=True)
        self.base_dir = base_dir
        self.augment = augment

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.base_dir, row['image_path'])
        
        if not os.path.exists(img_path):
            img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
            log_msg(f"Warning: Image not found: {img_path}")
        else:
            img = cv2.imread(img_path)
            if img is None:
                img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.float32)
            else:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img.astype(np.float32) / 255.0
                img = (img - IMAGENET_MEAN) / IMAGENET_STD

        b_label = int(row['binary_label'])
        m_label_str = row['abnormality_class']
        m_label = MULTI_TO_IDX.get(m_label_str, 0) # Fallback to normal if unknown

        img_tensor = torch.tensor(img).permute(2, 0, 1)
        b_tensor = torch.tensor(b_label, dtype=torch.long)
        m_tensor = torch.tensor(m_label, dtype=torch.long)

        return img_tensor, b_tensor, m_tensor

# =====================================================================
# MODEL ARCHITECTURE
# =====================================================================
class DualHeadBrainModel(nn.Module):
    def __init__(self):
        super(DualHeadBrainModel, self).__init__()
        # EfficientNet-B0 base
        self.backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        
        # Primary head (Binary: Normal=0, Abnormal=1)
        self.binary_head = nn.Sequential(
            nn.Dropout(p=0.2, inplace=False),
            nn.Linear(in_features, 2)
        )
        
        # Secondary head (Multiclass: 16 classes)
        self.multi_head = nn.Sequential(
            nn.Dropout(p=0.2, inplace=False),
            nn.Linear(in_features, len(MULTI_CLASSES))
        )

    def forward(self, x):
        features = self.backbone(x)
        b_out = self.binary_head(features)
        m_out = self.multi_head(features)
        return b_out, m_out

# =====================================================================
# METRIC COMPUTATION
# =====================================================================
def compute_metrics(y_true, y_pred, prefix=""):
    return {
        f'{prefix}accuracy': accuracy_score(y_true, y_pred),
        f'{prefix}precision': precision_score(y_true, y_pred, average='macro', zero_division=0),
        f'{prefix}recall': recall_score(y_true, y_pred, average='macro', zero_division=0),
        f'{prefix}f1': f1_score(y_true, y_pred, average='macro', zero_division=0)
    }

# =====================================================================
# TRAINING PIPELINE
# =====================================================================
class Trainer:
    def __init__(self, model, train_loader, val_loader, device, class_weights_b, class_weights_m):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        
        self.criterion_b = nn.CrossEntropyLoss(weight=class_weights_b)
        self.criterion_m = nn.CrossEntropyLoss(weight=class_weights_m)
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
        
        self.start_epoch = 0
        self.best_val_loss = float('inf')
        self.metrics_history = {'train': [], 'val': []}
        self.interrupted = False

    def load_checkpoint(self, path):
        if not os.path.exists(path):
            return False
        try:
            ckpt = torch.load(path, map_location=self.device)
            if 'model_state_dict' in ckpt:
                self.model.load_state_dict(ckpt['model_state_dict'])
                self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
                self.start_epoch = ckpt['epoch']
                self.best_val_loss = ckpt['best_val_loss']
                if 'metrics_history' in ckpt:
                    self.metrics_history = ckpt['metrics_history']
            else:
                self.model.load_state_dict(ckpt)
            log_msg(f"Successfully loaded checkpoint from {path} (epoch {self.start_epoch})")
            return True
        except Exception as e:
            log_msg(f"Failed to load checkpoint: {e}")
            return False

    def save_checkpoint(self, path, epoch):
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'metrics_history': self.metrics_history
        }, path)

    def train_epoch(self, epoch):
        self.model.train()
        running_loss = 0.0
        running_b_loss = 0.0
        running_m_loss = 0.0
        
        b_preds, b_trues = [], []
        m_preds, m_trues = [], []

        for batch_idx, (imgs, b_labels, m_labels) in enumerate(self.train_loader):
            if self.interrupted:
                break
                
            imgs = imgs.to(self.device)
            b_labels = b_labels.to(self.device)
            m_labels = m_labels.to(self.device)

            self.optimizer.zero_grad()
            b_out, m_out = self.model(imgs)
            
            loss_b = self.criterion_b(b_out, b_labels)
            loss_m = self.criterion_m(m_out, m_labels)
            
            # Combine losses (1:1 ratio)
            loss = loss_b + loss_m
            
            loss.backward()
            self.optimizer.step()

            running_loss += loss.item()
            running_b_loss += loss_b.item()
            running_m_loss += loss_m.item()

            _, b_pred = torch.max(b_out, 1)
            b_preds.extend(b_pred.cpu().numpy())
            b_trues.extend(b_labels.cpu().numpy())
            
            _, m_pred = torch.max(m_out, 1)
            m_preds.extend(m_pred.cpu().numpy())
            m_trues.extend(m_labels.cpu().numpy())

            if (batch_idx + 1) % 10 == 0:
                log_msg(f"Epoch {epoch} [{batch_idx+1}/{len(self.train_loader)}] Loss: {loss.item():.4f} (B:{loss_b.item():.4f}, M:{loss_m.item():.4f})")

        b_metrics = compute_metrics(b_trues, b_preds, prefix="bin_")
        m_metrics = compute_metrics(m_trues, m_preds, prefix="mul_")
        
        epoch_loss = running_loss / len(self.train_loader)
        metrics = {'loss': epoch_loss, **b_metrics, **m_metrics}
        self.metrics_history['train'].append(metrics)
        return metrics

    def val_epoch(self, epoch):
        self.model.eval()
        running_loss = 0.0
        
        b_preds, b_trues = [], []
        m_preds, m_trues = [], []

        with torch.no_grad():
            for imgs, b_labels, m_labels in self.val_loader:
                imgs = imgs.to(self.device)
                b_labels = b_labels.to(self.device)
                m_labels = m_labels.to(self.device)

                b_out, m_out = self.model(imgs)
                
                loss_b = self.criterion_b(b_out, b_labels)
                loss_m = self.criterion_m(m_out, m_labels)
                loss = loss_b + loss_m

                running_loss += loss.item()

                _, b_pred = torch.max(b_out, 1)
                b_preds.extend(b_pred.cpu().numpy())
                b_trues.extend(b_labels.cpu().numpy())
                
                _, m_pred = torch.max(m_out, 1)
                m_preds.extend(m_pred.cpu().numpy())
                m_trues.extend(m_labels.cpu().numpy())

        b_metrics = compute_metrics(b_trues, b_preds, prefix="bin_")
        m_metrics = compute_metrics(m_trues, m_preds, prefix="mul_")
        
        epoch_loss = running_loss / len(self.val_loader)
        metrics = {'loss': epoch_loss, **b_metrics, **m_metrics}
        self.metrics_history['val'].append(metrics)
        return metrics

    def train(self, num_epochs):
        log_msg(f"Starting training for {num_epochs} epochs (from epoch {self.start_epoch})...")
        
        for epoch in range(self.start_epoch + 1, num_epochs + 1):
            if self.interrupted:
                log_msg("Training interrupted. Saving current state...")
                self.save_checkpoint(LATEST_CKPT_PATH, epoch - 1)
                break

            log_msg(f"\n--- Epoch {epoch}/{num_epochs} ---")
            train_metrics = self.train_epoch(epoch)
            
            if self.interrupted:
                self.save_checkpoint(LATEST_CKPT_PATH, epoch - 1)
                log_msg(f"Interrupted during epoch {epoch}. Saved checkpoint at epoch {epoch - 1} so it will restart this epoch upon resuming.")
                break

            val_metrics = self.val_epoch(epoch)
            
            log_msg(f"Train Loss: {train_metrics['loss']:.4f} | Val Loss: {val_metrics['loss']:.4f}")
            log_msg(f"Train Bin Acc: {train_metrics['bin_accuracy']:.4f} | Val Bin Acc: {val_metrics['bin_accuracy']:.4f}")
            log_msg(f"Train Mul Acc: {train_metrics['mul_accuracy']:.4f} | Val Mul Acc: {val_metrics['mul_accuracy']:.4f}")

            # Save latest
            self.save_checkpoint(LATEST_CKPT_PATH, epoch)
            
            # Save best
            if val_metrics['loss'] < self.best_val_loss:
                self.best_val_loss = val_metrics['loss']
                self.save_checkpoint(BEST_MODEL_PATH, epoch)
                log_msg(f"--> Saved new best model (Val Loss: {self.best_val_loss:.4f})")

        if not self.interrupted:
            log_msg("Training completed normally.")
            with open(os.path.join(METRICS_DIR, 'phase10_metrics_history.json'), 'w') as f:
                json.dump(self.metrics_history, f, indent=4)

    def evaluate_test(self, test_loader):
        log_msg("\n" + "="*50)
        log_msg(" EVALUATING BEST MODEL ON UNSEEN TEST SET ")
        log_msg("="*50)
        
        if os.path.exists(BEST_MODEL_PATH):
            self.load_checkpoint(BEST_MODEL_PATH)
            log_msg("Loaded best model weights for test evaluation.")
        else:
            log_msg("Warning: Best model checkpoint not found, evaluating with current weights.")

        self.model.eval()
        b_preds, b_trues = [], []
        m_preds, m_trues = [], []

        with torch.no_grad():
            for imgs, b_labels, m_labels in test_loader:
                imgs = imgs.to(self.device)
                b_out, m_out = self.model(imgs)

                _, b_pred = torch.max(b_out, 1)
                b_preds.extend(b_pred.cpu().numpy())
                b_trues.extend(b_labels.numpy())

                _, m_pred = torch.max(m_out, 1)
                m_preds.extend(m_pred.cpu().numpy())
                m_trues.extend(m_labels.numpy())

        # Primary Binary Metrics
        b_acc = accuracy_score(b_trues, b_preds)
        b_f1_macro = f1_score(b_trues, b_preds, average='macro', zero_division=0)
        b_f1_weighted = f1_score(b_trues, b_preds, average='weighted', zero_division=0)
        b_labels_idx = list(range(len(BINARY_CLASSES)))
        b_rep = classification_report(b_trues, b_preds, labels=b_labels_idx, target_names=BINARY_CLASSES, output_dict=True, zero_division=0)
        b_rep_str = classification_report(b_trues, b_preds, labels=b_labels_idx, target_names=BINARY_CLASSES, zero_division=0)
        b_cm = confusion_matrix(b_trues, b_preds, labels=b_labels_idx)

        # Secondary Multiclass Metrics
        m_acc = accuracy_score(m_trues, m_preds)
        m_f1_macro = f1_score(m_trues, m_preds, average='macro', zero_division=0)
        m_f1_weighted = f1_score(m_trues, m_preds, average='weighted', zero_division=0)
        m_labels_idx = list(range(len(MULTI_CLASSES)))
        m_rep = classification_report(m_trues, m_preds, labels=m_labels_idx, target_names=MULTI_CLASSES, output_dict=True, zero_division=0)
        m_rep_str = classification_report(m_trues, m_preds, labels=m_labels_idx, target_names=MULTI_CLASSES, zero_division=0)
        m_cm = confusion_matrix(m_trues, m_preds, labels=m_labels_idx)

        # Save Confusion Matrices
        b_cm_df = pd.DataFrame(b_cm, index=BINARY_CLASSES, columns=BINARY_CLASSES)
        b_cm_df.to_csv(os.path.join(METRICS_DIR, 'confusion_matrix_binary.csv'))

        m_cm_df = pd.DataFrame(m_cm, index=MULTI_CLASSES, columns=MULTI_CLASSES)
        m_cm_df.to_csv(os.path.join(METRICS_DIR, 'confusion_matrix_multiclass.csv'))

        # Save Metrics JSON
        test_summary = {
            'binary_accuracy': float(b_acc),
            'binary_macro_f1': float(b_f1_macro),
            'binary_weighted_f1': float(b_f1_weighted),
            'binary_classification_report': b_rep,
            'multiclass_accuracy': float(m_acc),
            'multiclass_macro_f1': float(m_f1_macro),
            'multiclass_weighted_f1': float(m_f1_weighted),
            'multiclass_classification_report': m_rep
        }
        with open(os.path.join(METRICS_DIR, 'phase10_test_metrics.json'), 'w') as f:
            json.dump(test_summary, f, indent=4)

        # Log to Console
        log_msg("\n--- PRIMARY TASK: BINARY BRAIN ABNORMALITY (TEST SET) ---")
        log_msg(f"Accuracy:    {b_acc*100:.2f}%")
        log_msg(f"Macro F1:    {b_f1_macro:.4f}")
        log_msg(f"Weighted F1: {b_f1_weighted:.4f}")
        log_msg("\nClassification Report (Binary):\n" + b_rep_str)

        log_msg("\n--- SECONDARY TASK: 16-CLASS ABNORMALITIES (TEST SET) ---")
        log_msg(f"Accuracy:    {m_acc*100:.2f}%")
        log_msg(f"Macro F1:    {m_f1_macro:.4f}")
        log_msg(f"Weighted F1: {m_f1_weighted:.4f}")
        log_msg("\nClassification Report (Multiclass):\n" + m_rep_str)

        # Save Final Text Report
        final_report_path = os.path.join(REPORTS_DIR, 'phase10_final_report.txt')
        with open(final_report_path, 'w') as f:
            f.write("="*70 + "\n")
            f.write("PHASE 10: FETAL BRAIN ABNORMALITY CLASSIFICATION - FINAL REPORT\n")
            f.write("="*70 + "\n\n")
            f.write("PRIMARY TASK: BINARY (Normal vs Abnormal)\n")
            f.write(f"Accuracy:    {b_acc*100:.2f}%\n")
            f.write(f"Macro F1:    {b_f1_macro:.4f}\n")
            f.write(f"Weighted F1: {b_f1_weighted:.4f}\n\n")
            f.write(b_rep_str + "\n\n")
            f.write("SECONDARY TASK: 16-CLASS ABNORMALITY (EXPERIMENTAL)\n")
            f.write(f"Accuracy:    {m_acc*100:.2f}%\n")
            f.write(f"Macro F1:    {m_f1_macro:.4f}\n")
            f.write(f"Weighted F1: {m_f1_weighted:.4f}\n\n")
            f.write(m_rep_str + "\n")
        log_msg(f"Final evaluation report saved to {final_report_path}")

def calculate_class_weights(df, label_col, num_classes):
    counts = df[label_col].value_counts().to_dict()
    total = len(df)
    weights = []
    for i in range(num_classes):
        c = counts.get(i, 0)
        w = total / (num_classes * c) if c > 0 else 0.0
        weights.append(w)
    
    # Normalize weights so they sum to num_classes
    sum_w = sum(weights)
    if sum_w > 0:
        weights = [w * num_classes / sum_w for w in weights]
    return torch.tensor(weights, dtype=torch.float32)

def handle_interrupt(signum, frame):
    global trainer_instance
    log_msg("\n[INTERRUPT] Caught signal. Attempting graceful shutdown...")
    if trainer_instance is not None:
        trainer_instance.interrupted = True

trainer_instance = None

def main():
    global trainer_instance
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--reset', action='store_true', help='Reset checkpoints and start from scratch')
    parser.add_argument('--eval_only', action='store_true', help='Run evaluation only on test set')
    args = parser.parse_args()

    log_msg("="*50)
    log_msg(" PHASE 10: FETAL BRAIN ABNORMALITY CLASSIFICATION ")
    log_msg("="*50)

    # Register interrupt handler
    signal.signal(signal.SIGINT, handle_interrupt)

    splits = load_and_verify_splits()
    if not splits:
        sys.exit(1)

    train_df = splits['train']
    
    # Add mapped multiclass indices to dataframe for weight calculation
    train_df['multi_label_idx'] = train_df['abnormality_class'].apply(lambda x: MULTI_TO_IDX.get(x, 0))
    
    weights_b = calculate_class_weights(train_df, 'binary_label', len(BINARY_CLASSES))
    weights_m = calculate_class_weights(train_df, 'multi_label_idx', len(MULTI_CLASSES))
    
    log_msg(f"Binary Class Weights: {weights_b.numpy()}")

    train_ds = BrainAbnormalityDataset(splits['train'], PREPROCESSED_DIR, augment=True)
    val_ds = BrainAbnormalityDataset(splits['val'], PREPROCESSED_DIR, augment=False)
    test_ds = BrainAbnormalityDataset(splits['test'], PREPROCESSED_DIR, augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log_msg(f"Using device: {device}")

    model = DualHeadBrainModel()
    
    trainer_instance = Trainer(model, train_loader, val_loader, device, weights_b.to(device), weights_m.to(device))
    
    if args.reset:
        log_msg("--reset specified: Ignoring existing checkpoints.")
        for p in [LATEST_CKPT_PATH, BEST_MODEL_PATH]:
            if os.path.exists(p):
                try:
                    os.remove(p)
                    log_msg(f"Removed old checkpoint: {p}")
                except Exception as e:
                    log_msg(f"Could not remove {p}: {e}")
    else:
        # Try to resume from latest checkpoint
        trainer_instance.load_checkpoint(LATEST_CKPT_PATH)

    if not args.eval_only:
        try:
            trainer_instance.train(args.epochs)
        except Exception as e:
            log_msg(f"Exception during training: {e}")
            import traceback
            traceback.print_exc()

    # Final evaluation on test set only if training was not interrupted
    if trainer_instance.interrupted:
        log_msg("Training was interrupted. Checkpoint saved. Run again to resume.")
        sys.exit(0)

    trainer_instance.evaluate_test(test_loader)

if __name__ == '__main__':
    main()

