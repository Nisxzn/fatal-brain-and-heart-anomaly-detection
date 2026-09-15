import os
import zipfile
import re
import csv
import json
import time
import argparse
import configparser
from collections import defaultdict
import numpy as np
import cv2
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# =====================================================================
# CONSTANTS & CONFIGURATION
# =====================================================================
BASE_DIR = os.getcwd()
RAW_DIR = os.path.join(BASE_DIR, 'datasets', 'Raw')
ZIP_PATH = os.path.join(RAW_DIR, 'FeEcho4D.zip')
PREPROCESSED_DIR = os.path.join(BASE_DIR, 'datasets', 'Processed', 'preprocessed', 'fecho4d')
OUT_DIR = os.path.join(BASE_DIR, 'outputs', 'video_analysis')

IMG_SIZE = 224
NUM_FRAMES_SAMPLE = 10  # Number of frames to uniformly sample from a sequence
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

for d in ['checkpoints', 'logs', 'metrics', 'reports']:
    os.makedirs(os.path.join(OUT_DIR, d), exist_ok=True)

LOG_FILE = os.path.join(OUT_DIR, 'logs', 'phase8_training.log')

def log_msg(msg):
    timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
    formatted = f"[{timestamp}] {msg}"
    print(formatted, flush=True)
    try:
        with open(LOG_FILE, 'a', encoding='utf-8') as f:
            f.write(formatted + '\n')
            f.flush()
    except Exception:
        pass

def normalize_diagnosis(diag):
    diag_lower = diag.lower().strip()
    if diag_lower == 'healthy': 
        return 0
    if diag_lower in ['tof', 't-of', 'dtga', 'd-tga', 'tga']: 
        return 1
    return -1

# =====================================================================
# SPLIT EXTRACTION (PRESERVE PHASE 7 PATIENTS)
# =====================================================================
def load_patient_splits():
    splits = {'train': set(), 'val': set(), 'test': set()}
    chd_patients = set()
    
    for split_name in splits.keys():
        manifest_path = os.path.join(PREPROCESSED_DIR, f'{split_name}_manifest.csv')
        if not os.path.exists(manifest_path):
            log_msg(f"ERROR: Phase 7 manifest {manifest_path} not found.")
            return None, None
            
        df = pd.read_csv(manifest_path)
        for _, row in df.iterrows():
            splits[split_name].add(row['patient_id'])
            if row['binary_label'] == 1:
                chd_patients.add(row['patient_id'])
                
    return splits, chd_patients

def check_leakage(splits):
    log_msg("--- PATIENT LEAKAGE CHECK ---")
    leakage = False
    split_names = list(splits.keys())
    for i in range(len(split_names)):
        for j in range(i+1, len(split_names)):
            s1, s2 = split_names[i], split_names[j]
            overlap = splits[s1].intersection(splits[s2])
            if len(overlap) > 0:
                log_msg(f"[FAIL] Leakage detected between {s1} and {s2}: {overlap}")
                leakage = True
            else:
                log_msg(f"[PASS] Zero overlap between {s1} and {s2} (0 shared patients)")
    return not leakage

# =====================================================================
# TEMPORAL DATASET (PERSISTENT ZIP HANDLE FOR HIGH PERFORMANCE)
# =====================================================================
class FeEchoTemporalDataset(Dataset):
    def __init__(self, patient_list, zip_path, num_samples=10, is_train=False):
        self.patient_list = sorted(list(patient_list))
        self.zip_path = zip_path
        self.num_samples = num_samples
        self.is_train = is_train
        self.zf = None
        
        self.valid_sequences = []
        
        log_msg(f"Indexing sequences for {len(self.patient_list)} patients...")
        with zipfile.ZipFile(self.zip_path, 'r') as zf:
            all_files = zf.namelist()
            patient_files = defaultdict(list)
            
            for f in all_files:
                if 'image' in f and f.endswith('.png'):
                    match = re.search(r'(Patient\d+)_slice(\d+)time(\d+)', f)
                    if match:
                        pat, slc, tm = match.groups()
                        patient_files[pat].append((int(slc), int(tm), f))
                        
            for pat in self.patient_list:
                cfg_path = f"FeEcho4D/FeEcho4D_Annotated/{pat}/{pat}_info.cfg"
                if cfg_path not in all_files:
                    continue
                    
                cfg_content = zf.read(cfg_path).decode('utf-8')
                if not cfg_content.lstrip().startswith('['):
                    cfg_content = "[metadata]\n" + cfg_content
                
                config = configparser.ConfigParser()
                try:
                    config.read_string(cfg_content)
                    raw_diag = config.get('condition', 'diagnosis', fallback=None)
                    num_frames = config.getint('temporal', 'num_frames', fallback=None)
                except Exception:
                    continue
                    
                if not raw_diag or not num_frames:
                    continue
                    
                label = normalize_diagnosis(raw_diag)
                if label == -1:
                    continue
                
                pat_images = patient_files.get(pat, [])
                slices = defaultdict(dict)
                for slc, tm, fpath in pat_images:
                    slices[slc][tm] = fpath
                    
                best_slice = None
                max_frames = 0
                for slc, times in slices.items():
                    if len(times) > max_frames and len(times) >= self.num_samples:
                        max_frames = len(times)
                        best_slice = slc
                
                if best_slice is not None:
                    sorted_times = sorted(slices[best_slice].keys())
                    if len(sorted_times) >= self.num_samples:
                        indices = np.linspace(0, len(sorted_times) - 1, self.num_samples, dtype=int)
                        sampled_frames = [slices[best_slice][sorted_times[i]] for i in indices]
                        
                        self.valid_sequences.append({
                            'patient_id': pat,
                            'diagnosis': raw_diag,
                            'label': label,
                            'frames': sampled_frames,
                            'total_frames': len(sorted_times)
                        })

    def __len__(self):
        return len(self.valid_sequences)

    def __getitem__(self, idx):
        item = self.valid_sequences[idx]
        
        if self.zf is None:
            self.zf = zipfile.ZipFile(self.zip_path, 'r')
            
        frames_tensor = []
        for fpath in item['frames']:
            img_data = self.zf.read(fpath)
            nparr = np.frombuffer(img_data, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            
            # Simple data augmentation for training
            if self.is_train and np.random.rand() > 0.5:
                img = cv2.flip(img, 1)
                
            img = img.astype(np.float32) / 255.0
            img = (img - IMAGENET_MEAN) / IMAGENET_STD
            
            img_tensor = torch.from_numpy(img).permute(2, 0, 1)
            frames_tensor.append(img_tensor)
            
        video_tensor = torch.stack(frames_tensor, dim=1)  # (C, T, H, W)
        label_tensor = torch.tensor(item['label'], dtype=torch.long)
        
        return video_tensor, label_tensor, item['patient_id'], item['diagnosis']

# =====================================================================
# TEMPORAL MODEL (LIGHTWEIGHT)
# =====================================================================
class VideoClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT
        self.backbone = models.efficientnet_b0(weights=weights)
        
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        B, C, T, H, W = x.size()
        x = x.permute(0, 2, 1, 3, 4).reshape(B*T, C, H, W)
        
        features = self.backbone(x)
        F_dim = features.size(1)
        
        features = features.view(B, T, F_dim).permute(0, 2, 1)
        agg_features = self.temporal_pool(features).squeeze(-1)
        
        out = self.classifier(agg_features)
        return out

# =====================================================================
# METRICS CALCULATION
# =====================================================================
def calc_metrics(y_true, y_pred, y_prob):
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()] if cm.size == 4 else (0, 0, 0, 0)
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.5
    
    return {
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'Specificity': spec,
        'F1': f1,
        'AUC': auc,
        'TN': tn, 'FP': fp, 'FN': fn, 'TP': tp
    }

# =====================================================================
# MAIN ROUTINE
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="Phase 8 FeEcho4D Temporal Video Analysis")
    parser.add_argument('--smoke-test', action='store_true', help='Run a quick 1-epoch smoke test')
    parser.add_argument('--epochs', type=int, default=10, help='Total training epochs')
    parser.add_argument('--batch-size', type=int, default=2, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    args = parser.parse_args()

    mode_title = "SMOKE TEST" if args.smoke_test else f"FULL TRAINING ({args.epochs} EPOCHS)"
    log_msg("="*70)
    log_msg(f"PHASE 8: TEMPORAL VIDEO ANALYSIS — {mode_title}")
    log_msg("="*70)

    # 1. Load Splits
    splits, chd_patients = load_patient_splits()
    if not splits:
        return
        
    if not check_leakage(splits):
        log_msg("ABORTING: Leakage detected.")
        return
        
    log_msg("--- PHASE 7 SPLIT VERIFICATION ---")
    for s_name, p_set in splits.items():
        chd_count = len(p_set.intersection(chd_patients))
        log_msg(f"{s_name.capitalize()}: {len(p_set)} patients (CHD: {chd_count}, Healthy: {len(p_set) - chd_count})")
        if s_name == 'test':
            test_chd = list(p_set.intersection(chd_patients))
            log_msg(f"   Test CHD patient(s): {test_chd}")

    # 2. Build Datasets
    log_msg("--- BUILDING TEMPORAL DATASETS (Reading from ZIP) ---")
    train_ds = FeEchoTemporalDataset(splits['train'], ZIP_PATH, num_samples=NUM_FRAMES_SAMPLE, is_train=True)
    val_ds = FeEchoTemporalDataset(splits['val'], ZIP_PATH, num_samples=NUM_FRAMES_SAMPLE, is_train=False)
    test_ds = FeEchoTemporalDataset(splits['test'], ZIP_PATH, num_samples=NUM_FRAMES_SAMPLE, is_train=False)
    
    log_msg("--- DATASET REPORT ---")
    log_msg(f"Train Sequences: {len(train_ds)}")
    log_msg(f"Val Sequences:   {len(val_ds)}")
    log_msg(f"Test Sequences:  {len(test_ds)}")
    log_msg(f"Sampled Frames per Sequence: {NUM_FRAMES_SAMPLE}")
    
    if len(train_ds) == 0 or len(val_ds) == 0 or len(test_ds) == 0:
        log_msg("ABORTING: Missing valid sequences in one or more splits.")
        return

    # DataLoaders
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    log_msg(f"Compute Device: {device}")

    # Calculate class weights to handle imbalance (33 Healthy : 3 CHD in train)
    train_labels = [item['label'] for item in train_ds.valid_sequences]
    h_count = sum(1 for l in train_labels if l == 0)
    c_count = sum(1 for l in train_labels if l == 1)
    weight_chd = float(h_count) / max(1, c_count)
    class_weights = torch.tensor([1.0, weight_chd], dtype=torch.float32).to(device)
    log_msg(f"Train Class Balance: Healthy={h_count}, CHD={c_count} | Class Weights: {class_weights.tolist()}")

    model = VideoClassifier(num_classes=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

    total_epochs = 1 if args.smoke_test else args.epochs
    best_val_auc = -1.0
    best_val_f1 = -1.0
    best_weights = None

    history = {'train_loss': [], 'val_loss': [], 'val_auc': [], 'val_f1': [], 'val_acc': []}

    # 3. Training Loop
    log_msg("="*70)
    log_msg(f"STARTING TRAINING: {total_epochs} Epochs | Batch Size: {args.batch_size}")
    log_msg("="*70)

    for epoch in range(1, total_epochs + 1):
        epoch_start = time.time()
        model.train()
        train_loss = 0.0
        num_batches = len(train_loader)
        
        for batch_idx, (videos, labels, pids, diags) in enumerate(train_loader, 1):
            batch_start = time.time()
            videos, labels = videos.to(device), labels.to(device)
            optimizer.zero_grad()
            out = model(videos)
            loss = criterion(out, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            
            pct = (batch_idx / num_batches) * 100.0
            bar_len = 20
            filled = int(round(bar_len * batch_idx / float(num_batches)))
            bar = '=' * filled + '-' * (bar_len - filled)
            batch_time = time.time() - batch_start
            
            # Live Progress Bar & Percentage
            log_msg(f"Epoch [{epoch}/{total_epochs}] |[{bar}]| {batch_idx}/{num_batches} ({pct:5.1f}%) | Loss: {loss.item():.4f} | Speed: {batch_time:.2f}s/batch")
            
            if args.smoke_test and batch_idx >= 2:
                log_msg(" [Smoke Test] Truncating training for quick verification.")
                break
                
        actual_train_batches = 2 if args.smoke_test else num_batches
        avg_train_loss = train_loss / actual_train_batches
        history['train_loss'].append(avg_train_loss)

        # Validation
        model.eval()
        val_loss = 0.0
        y_true, y_pred, y_prob = [], [], []
        val_batches = len(val_loader)
        
        with torch.no_grad():
            for batch_idx, (videos, labels, pids, diags) in enumerate(val_loader, 1):
                videos, labels = videos.to(device), labels.to(device)
                out = model(videos)
                loss = criterion(out, labels)
                val_loss += loss.item()
                
                probs = F.softmax(out, dim=1)[:, 1]
                preds = torch.argmax(out, dim=1)
                
                y_true.extend(labels.cpu().numpy().tolist())
                y_pred.extend(preds.cpu().numpy().tolist())
                y_prob.extend(probs.cpu().numpy().tolist())
                
                if args.smoke_test and batch_idx >= 1:
                    break

        actual_val_batches = 1 if args.smoke_test else val_batches
        avg_val_loss = val_loss / actual_val_batches
        val_m = calc_metrics(y_true, y_pred, y_prob)
        
        history['val_loss'].append(avg_val_loss)
        history['val_auc'].append(val_m['AUC'])
        history['val_f1'].append(val_m['F1'])
        history['val_acc'].append(val_m['Accuracy'])
        
        scheduler.step(val_m['AUC'])
        elapsed = time.time() - epoch_start
        
        log_msg(
            f"--> Epoch [{epoch}/{total_epochs}] Completed ({elapsed:.1f}s) | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | "
            f"Val AUC: {val_m['AUC']:.4f} | Val F1: {val_m['F1']:.4f} | Val Acc: {val_m['Accuracy']:.4f}"
        )

        # Checkpoint
        if val_m['AUC'] > best_val_auc or (val_m['AUC'] == best_val_auc and val_m['F1'] >= best_val_f1):
            best_val_auc = val_m['AUC']
            best_val_f1 = val_m['F1']
            best_weights = model.state_dict().copy()
            ckpt_path = os.path.join(OUT_DIR, 'checkpoints', 'best_video_model.pth')
            torch.save(best_weights, ckpt_path)
            log_msg(f"  --> Saved New Best Model Checkpoint: {ckpt_path} (Val AUC: {best_val_auc:.4f}, Val F1: {best_val_f1:.4f})")

    # 4. Final Evaluation on Unseen Test Set
    if not args.smoke_test and best_weights is not None:
        log_msg("="*70)
        log_msg("FINAL EVALUATION ON UNSEEN TEST SET (8 Patients)")
        log_msg("="*70)
        model.load_state_dict(best_weights)
        model.eval()
        
        t_true, t_pred, t_prob = [], [], []
        t_pts, t_diags = [], []
        
        with torch.no_grad():
            for videos, labels, pids, diags in test_loader:
                videos = videos.to(device)
                out = model(videos)
                probs = F.softmax(out, dim=1)[:, 1]
                preds = torch.argmax(out, dim=1)
                
                t_true.extend(labels.numpy().tolist())
                t_pred.extend(preds.cpu().numpy().tolist())
                t_prob.extend(probs.cpu().numpy().tolist())
                t_pts.extend(pids)
                t_diags.extend(diags)

        test_m = calc_metrics(t_true, t_pred, t_prob)
        log_msg(f"Test Accuracy:    {test_m['Accuracy']:.4f}")
        log_msg(f"Test ROC-AUC:     {test_m['AUC']:.4f}")
        log_msg(f"Test F1-Score:    {test_m['F1']:.4f}")
        log_msg(f"Test Specificity: {test_m['Specificity']:.4f}")
        log_msg(f"Test Recall:      {test_m['Recall']:.4f}")
        
        # Save Patient Predictions CSV
        pred_df = pd.DataFrame({
            'patient_id': t_pts,
            'diagnosis': t_diags,
            'true_label': t_true,
            'predicted_label': t_pred,
            'chd_probability': t_prob
        })
        pred_csv = os.path.join(OUT_DIR, 'metrics', 'patient_predictions.csv')
        pred_df.to_csv(pred_csv, index=False)
        log_msg(f"Saved patient-level predictions to {pred_csv}")

        # Save Metrics JSON
        metrics_json = os.path.join(OUT_DIR, 'metrics', 'phase8_test_metrics.json')
        with open(metrics_json, 'w') as f:
            json.dump({
                'test_metrics': test_m,
                'training_history': history
            }, f, indent=4)
        log_msg(f"Saved test metrics to {metrics_json}")

    log_msg("="*70)
    log_msg("PHASE 8 TRAINING PIPELINE COMPLETE.")
    log_msg("="*70)

if __name__ == "__main__":
    main()
