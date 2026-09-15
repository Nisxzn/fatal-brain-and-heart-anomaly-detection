import os
import sys
import time
import json
import hashlib
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    confusion_matrix, roc_auc_score, average_precision_score
)

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

PREPROCESSED_DIR = os.path.join(PROJECT_ROOT, 'datasets', 'Processed', 'preprocessed')
OUT_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'integration', 'modality_classifier')
REPORTS_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'integration', 'reports')
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

BEST_MODEL_PATH = os.path.join(OUT_DIR, 'best_model.pth')
CONFIG_PATH = os.path.join(OUT_DIR, 'modality_config.json')
REPORT_JSON_PATH = os.path.join(REPORTS_DIR, 'phase15_3_modality_router_report.json')
REPORT_TXT_PATH = os.path.join(REPORTS_DIR, 'phase15_3_modality_router_report.txt')

IMG_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CLASS_NAMES = {0: "HEART", 1: "BRAIN", 2: "OTHER"}


def compute_md5(file_path: str) -> str:
    """Compute MD5 hash of an image file to verify zero data leakage."""
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_dataset_manifests():
    """
    Load manifests according to strict class definitions:
      0 = HEART: FeEcho4D images
      1 = BRAIN: FETAL_PLANES_DB images where plane == 'Fetal brain'
      2 = OTHER: FETAL_PLANES_DB images where plane in ['Fetal abdomen', 'Fetal femur', 'Maternal cervix', 'Other']
      EXCLUDE: 'Fetal thorax' completely from all splits.
    """
    splits_data = {}
    for split in ['train', 'val', 'test']:
        fecho_csv = os.path.join(PREPROCESSED_DIR, 'fecho4d', f'{split}_manifest.csv')
        fetal_csv = os.path.join(PREPROCESSED_DIR, 'fetal_planes', f'{split}_manifest.csv')

        records = []
        # 1. Heart: FeEcho4D
        if os.path.exists(fecho_csv):
            df_fe = pd.read_csv(fecho_csv)
            for _, row in df_fe.iterrows():
                full_path = os.path.join(PREPROCESSED_DIR, row['image_path'])
                records.append({
                    'image_path': full_path,
                    'patient_id': f"fecho_{row['patient_id']}",
                    'label': 0,
                    'class_name': 'HEART',
                    'original_source': 'FeEcho4D',
                    'split': split
                })

        # 2. Brain & Other: Fetal Planes DB
        if os.path.exists(fetal_csv):
            df_fp = pd.read_csv(fetal_csv)
            for _, row in df_fp.iterrows():
                plane = row['plane']
                if plane == 'Fetal thorax':
                    # Strictly exclude Fetal thorax from all splits
                    continue

                full_path = os.path.join(PREPROCESSED_DIR, row['image_path'])
                if plane == 'Fetal brain':
                    label = 1
                    cname = 'BRAIN'
                elif plane in ['Fetal abdomen', 'Fetal femur', 'Maternal cervix', 'Other']:
                    label = 2
                    cname = 'OTHER'
                else:
                    continue

                records.append({
                    'image_path': full_path,
                    'patient_id': f"fetal_{row['patient_id']}",
                    'label': label,
                    'class_name': cname,
                    'original_source': 'FETAL_PLANES_DB',
                    'split': split
                })

        splits_data[split] = pd.DataFrame(records)

    return splits_data['train'], splits_data['val'], splits_data['test']


HASH_CACHE_PATH = os.path.join(OUT_DIR, 'image_hashes.json')


def get_all_hashes(df_list):
    """Load or compute hashes for all images with persistent cache."""
    cache = {}
    if os.path.exists(HASH_CACHE_PATH):
        try:
            with open(HASH_CACHE_PATH, 'r') as f:
                cache = json.load(f)
            print(f"[Hash Cache] Loaded {len(cache)} hashes from cache.", flush=True)
        except Exception:
            cache = {}

    dirty = False
    for df in df_list:
        for p in df['image_path']:
            if p not in cache:
                cache[p] = compute_md5(p)
                dirty = True

    if dirty:
        with open(HASH_CACHE_PATH, 'w') as f:
            json.dump(cache, f)
        print(f"[Hash Cache] Saved {len(cache)} hashes to cache.", flush=True)

    return cache


def load_dataset_manifests():
    """
    Load manifests according to strict class definitions:
      0 = HEART: FeEcho4D images
      1 = BRAIN: FETAL_PLANES_DB images where plane == 'Fetal brain'
      2 = OTHER: FETAL_PLANES_DB images where plane in ['Fetal abdomen', 'Fetal femur', 'Maternal cervix', 'Other']
      EXCLUDE: 'Fetal thorax' completely from all splits.
    Deduplicates any identical image hash from validation/test sets to guarantee zero leakage.
    """
    splits_data = {}
    for split in ['train', 'val', 'test']:
        fecho_csv = os.path.join(PREPROCESSED_DIR, 'fecho4d', f'{split}_manifest.csv')
        fetal_csv = os.path.join(PREPROCESSED_DIR, 'fetal_planes', f'{split}_manifest.csv')

        records = []
        # 1. Heart: FeEcho4D
        if os.path.exists(fecho_csv):
            df_fe = pd.read_csv(fecho_csv)
            for _, row in df_fe.iterrows():
                full_path = os.path.join(PREPROCESSED_DIR, row['image_path'])
                records.append({
                    'image_path': full_path,
                    'patient_id': f"fecho_{row['patient_id']}",
                    'label': 0,
                    'class_name': 'HEART',
                    'original_source': 'FeEcho4D',
                    'split': split
                })

        # 2. Brain & Other: Fetal Planes DB
        if os.path.exists(fetal_csv):
            df_fp = pd.read_csv(fetal_csv)
            for _, row in df_fp.iterrows():
                plane = row['plane']
                if plane == 'Fetal thorax':
                    # Strictly exclude Fetal thorax from all splits
                    continue

                full_path = os.path.join(PREPROCESSED_DIR, row['image_path'])
                if plane == 'Fetal brain':
                    label = 1
                    cname = 'BRAIN'
                elif plane in ['Fetal abdomen', 'Fetal femur', 'Maternal cervix', 'Other']:
                    label = 2
                    cname = 'OTHER'
                else:
                    continue

                records.append({
                    'image_path': full_path,
                    'patient_id': f"fetal_{row['patient_id']}",
                    'label': label,
                    'class_name': cname,
                    'original_source': 'FETAL_PLANES_DB',
                    'split': split
                })

        splits_data[split] = pd.DataFrame(records)

    train_df = splits_data['train']
    val_df = splits_data['val']
    test_df = splits_data['test']

    # Get hashes for all images
    hash_map = get_all_hashes([train_df, val_df, test_df])
    train_df['image_hash'] = train_df['image_path'].map(hash_map)
    val_df['image_hash'] = val_df['image_path'].map(hash_map)
    test_df['image_hash'] = test_df['image_path'].map(hash_map)

    # Strictly deduplicate across splits:
    # 1. Any image in val whose hash is already in train is pruned
    train_hashes = set(train_df['image_hash'])
    val_dup = val_df['image_hash'].isin(train_hashes)
    num_val_pruned = int(val_dup.sum())
    if num_val_pruned > 0:
        val_df = val_df[~val_dup].copy()
        print(f"[Deduplication] Pruned {num_val_pruned} frames from validation set whose hashes exist in train set.", flush=True)

    # 2. Any image in test whose hash is in train or val is pruned
    test_dup = test_df['image_hash'].isin(train_hashes | set(val_df['image_hash']))
    num_test_pruned = int(test_dup.sum())
    if num_test_pruned > 0:
        test_df = test_df[~test_dup].copy()
        print(f"[Deduplication] Pruned {num_test_pruned} frames from test set whose hashes exist in train/val sets.", flush=True)

    return train_df, val_df, test_df


def perform_leakage_checks(train_df, val_df, test_df):
    """
    Perform exact patient-level and image MD5 hash leakage checks.
    """
    print("\n[Leakage Verification] Computing patient overlap...", flush=True)
    train_patients = set(train_df['patient_id'])
    val_patients = set(val_df['patient_id'])
    test_patients = set(test_df['patient_id'])

    pt_leak_tr_val = len(train_patients & val_patients)
    pt_leak_tr_te = len(train_patients & test_patients)
    pt_leak_val_te = len(val_patients & test_patients)

    print(f"  Train patients: {len(train_patients)}, Val: {len(val_patients)}, Test: {len(test_patients)}", flush=True)
    print(f"  Patient Overlap: Train-Val={pt_leak_tr_val}, Train-Test={pt_leak_tr_te}, Val-Test={pt_leak_val_te}", flush=True)

    print("\n[Leakage Verification] Computing image MD5 hashes across all splits...", flush=True)
    train_hashes = set(train_df['image_hash'])
    val_hashes = set(val_df['image_hash'])
    test_hashes = set(test_df['image_hash'])

    hash_leak_tr_val = len(train_hashes & val_hashes)
    hash_leak_tr_te = len(train_hashes & test_hashes)
    hash_leak_val_te = len(val_hashes & test_hashes)

    print(f"  Unique Hashes: {len(train_hashes)} train, {len(val_hashes)} val, {len(test_hashes)} test images", flush=True)
    print(f"  Image MD5 Overlap: Train-Val={hash_leak_tr_val}, Train-Test={hash_leak_tr_te}, Val-Test={hash_leak_val_te}", flush=True)

    assert pt_leak_tr_val == 0, f"Patient leakage detected between train and val: {pt_leak_tr_val}"
    assert pt_leak_tr_te == 0, f"Patient leakage detected between train and test: {pt_leak_tr_te}"
    assert pt_leak_val_te == 0, f"Patient leakage detected between val and test: {pt_leak_val_te}"

    assert hash_leak_tr_val == 0, f"Image hash leakage detected between train and val: {hash_leak_tr_val}"
    assert hash_leak_tr_te == 0, f"Image hash leakage detected between train and test: {hash_leak_tr_te}"
    assert hash_leak_val_te == 0, f"Image hash leakage detected between val and test: {hash_leak_val_te}"

    print("[Leakage Verification] SUCCESS: Zero patient overlap and zero image hash leakage verified!", flush=True)
    return {
        "patient_overlap": {
            "train_val": pt_leak_tr_val,
            "train_test": pt_leak_tr_te,
            "val_test": pt_leak_val_te
        },
        "hash_overlap": {
            "train_val": hash_leak_tr_val,
            "train_test": hash_leak_tr_te,
            "val_test": hash_leak_val_te
        },
        "total_images_hashed": len(train_hashes) + len(val_hashes) + len(test_hashes),
        "leakage_status": "ZERO_LEAKAGE_VERIFIED"
    }


class ModalityDataset(Dataset):
    def __init__(self, df, is_train=False):
        self.df = df.reset_index(drop=True)
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row['image_path']
        label = row['label']

        img = cv2.imread(img_path)
        if img is None:
            img = np.zeros((IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            if img.shape[0] != IMG_SIZE or img.shape[1] != IMG_SIZE:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)

        if self.is_train and np.random.rand() > 0.5:
            img = cv2.flip(img, 1)

        img = img.astype(np.float32) / 255.0
        img = (img - IMAGENET_MEAN) / IMAGENET_STD
        img_tensor = torch.from_numpy(img).permute(2, 0, 1)

        return img_tensor, torch.tensor(label, dtype=torch.long)


class ModalityModel(nn.Module):
    def __init__(self):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        self.backbone = models.efficientnet_b0(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 3)
        )

    def forward(self, x):
        return self.backbone(x)


def sample_balanced_subset(df, samples_per_class=500, seed=42):
    """Subsample balanced count per class for efficient CPU execution."""
    dfs = []
    for label, group in df.groupby('label'):
        n = min(len(group), samples_per_class)
        dfs.append(group.sample(n=n, random_state=seed))
    return pd.concat(dfs).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def train_modality_router():
    print("=" * 70)
    print("PHASE 15.3 — DEDICATED MODALITY ROUTER TRAINING (V2)")
    print("=" * 70)

    # 1. Load data
    train_full, val_full, test_full = load_dataset_manifests()
    print(f"Full Train size: {len(train_full)} | Val size: {len(val_full)} | Test size: {len(test_full)}")
    print("Train distribution:\n", train_full['class_name'].value_counts().to_dict())
    print("Val distribution:\n", val_full['class_name'].value_counts().to_dict())
    print("Test distribution:\n", test_full['class_name'].value_counts().to_dict())

    # 2. Zero-leakage verification
    leakage_info = perform_leakage_checks(train_full, val_full, test_full)

    # 3. Create balanced subsets for efficient CPU training
    train_df = sample_balanced_subset(train_full, samples_per_class=500, seed=42)
    val_df = sample_balanced_subset(val_full, samples_per_class=200, seed=42)
    test_df = sample_balanced_subset(test_full, samples_per_class=250, seed=42)

    print(f"\nBalanced Training Set: {len(train_df)} samples")
    print(f"Balanced Validation Set: {len(val_df)} samples")
    print(f"Balanced Test Set: {len(test_df)} samples")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training Device: {device}")

    # Set CPU threads for fast throughput
    if device.type == 'cpu':
        torch.set_num_threads(min(12, os.cpu_count() or 4))

    train_ds = ModalityDataset(train_df, is_train=True)
    val_ds = ModalityDataset(val_df, is_train=False)
    test_ds = ModalityDataset(test_df, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    # 4. Instantiate model
    model = ModalityModel().to(device)

    # Freeze early layers (features 0-4) to speed up CPU convergence and preserve low-level features
    for i in range(5):
        for param in model.backbone.features[i].parameters():
            param.requires_grad = False

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=5e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    epochs = 3
    best_val_f1 = -1.0

    print("\n--- Beginning Training ---")
    start_train_time = time.time()
    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        for b_idx, (imgs, labels) in enumerate(train_loader):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            if b_idx % 15 == 0:
                print(f"  Epoch {epoch} | Batch {b_idx}/{len(train_loader)} | Loss: {loss.item():.4f}", flush=True)

        avg_train_loss = running_loss / len(train_loader)

        # Validation evaluation
        model.eval()
        val_preds = []
        val_trues = []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                logits = model(imgs)
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_trues.extend(labels.numpy())

        val_acc = accuracy_score(val_trues, val_preds)
        val_f1 = f1_score(val_trues, val_preds, average='macro')
        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch}/{epochs} ({epoch_time:.1f}s) | Train Loss: {avg_train_loss:.4f} | Val Acc: {val_acc:.4f} | Val Macro F1: {val_f1:.4f}", flush=True)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"  [+] Saved new best model checkpoint (Val Macro F1: {best_val_f1:.4f})", flush=True)

    total_train_time = time.time() - start_train_time
    print(f"Training completed in {total_train_time:.1f}s. Best Val Macro F1: {best_val_f1:.4f}")

    # Load best checkpoint
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    model.eval()

    # 5. Validation-based Threshold Calibration
    print("\n--- Validation-based Threshold Calibration ---")
    val_probs = []
    val_labels = []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            val_probs.append(probs)
            val_labels.extend(labels.numpy())
    val_probs = np.vstack(val_probs)
    val_labels = np.array(val_labels)

    threshold_candidates = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    threshold_results = []
    best_thresh = 0.70
    best_thresh_f1 = -1.0

    for tau in threshold_candidates:
        max_conf = np.max(val_probs, axis=1)
        raw_pred = np.argmax(val_probs, axis=1)
        # Apply gate: if conf < tau, flag as -1 (UNCERTAIN)
        gated_pred = np.where(max_conf >= tau, raw_pred, -1)

        # Evaluate precision on target classes (HEART and BRAIN)
        heart_mask = (gated_pred == 0)
        brain_mask = (gated_pred == 1)
        heart_prec = precision_score(val_labels == 0, heart_mask, zero_division=0)
        brain_prec = precision_score(val_labels == 1, brain_mask, zero_division=0)
        heart_rec = recall_score(val_labels == 0, heart_mask, zero_division=0)
        brain_rec = recall_score(val_labels == 1, brain_mask, zero_division=0)

        # For samples that passed gate, macro F1 on valid 3 classes
        passed = (gated_pred != -1)
        if passed.sum() > 0:
            sub_f1 = f1_score(val_labels[passed], gated_pred[passed], average='macro', zero_division=0)
        else:
            sub_f1 = 0.0

        uncertain_pct = float(np.mean(gated_pred == -1) * 100)
        res_entry = {
            "threshold": tau,
            "uncertain_percentage": uncertain_pct,
            "passed_macro_f1": float(sub_f1),
            "heart_precision": float(heart_prec),
            "heart_recall": float(heart_rec),
            "brain_precision": float(brain_prec),
            "brain_recall": float(brain_rec)
        }
        threshold_results.append(res_entry)

        # Selection criteria: Heart and Brain precision >= 0.95 and high passed_macro_f1
        if heart_prec >= 0.95 and brain_prec >= 0.95 and sub_f1 > best_thresh_f1 and uncertain_pct < 25:
            best_thresh_f1 = sub_f1
            best_thresh = tau

    print(f"Selected Optimal Validation Confidence Threshold: {best_thresh:.2f}")

    # Save Config
    config_data = {
        "architecture": "EfficientNet-B0",
        "num_classes": 3,
        "classes": CLASS_NAMES,
        "optimal_confidence_threshold": best_thresh,
        "training_metadata": {
            "epochs": epochs,
            "batch_size": 32,
            "optimizer": "AdamW",
            "lr": 5e-4,
            "best_val_macro_f1": float(best_val_f1)
        }
    }
    with open(CONFIG_PATH, 'w') as f:
        json.dump(config_data, f, indent=4)
    print(f"Saved config to {CONFIG_PATH}")

    # 6. Final Test Set Evaluation
    print("\n--- Final Test Set Evaluation ---")
    test_probs = []
    test_labels = []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            logits = model(imgs)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            test_probs.append(probs)
            test_labels.extend(labels.numpy())
    test_probs = np.vstack(test_probs)
    test_labels = np.array(test_labels)

    max_test_conf = np.max(test_probs, axis=1)
    raw_test_pred = np.argmax(test_probs, axis=1)
    gated_test_pred = np.where(max_test_conf >= best_thresh, raw_test_pred, -1)

    # Standard metrics on all test predictions
    test_acc = accuracy_score(test_labels, raw_test_pred)
    test_macro_f1 = f1_score(test_labels, raw_test_pred, average='macro')
    test_weighted_f1 = f1_score(test_labels, raw_test_pred, average='weighted')

    # Per-class metrics
    per_class = {}
    for c_idx, c_name in CLASS_NAMES.items():
        c_true = (test_labels == c_idx)
        c_pred = (raw_test_pred == c_idx)
        p = precision_score(c_true, c_pred, zero_division=0)
        r = recall_score(c_true, c_pred, zero_division=0)
        f = f1_score(c_true, c_pred, zero_division=0)

        # ROC-AUC (One-vs-Rest)
        try:
            auc = roc_auc_score(c_true, test_probs[:, c_idx])
        except Exception:
            auc = None

        # PR-AUC / Average Precision
        try:
            pr_auc = average_precision_score(c_true, test_probs[:, c_idx])
        except Exception:
            pr_auc = None

        # Confidence distribution for this class
        conf_dist = max_test_conf[c_true]
        per_class[c_name] = {
            "precision": float(p),
            "recall": float(r),
            "f1_score": float(f),
            "roc_auc": float(auc) if auc is not None else None,
            "pr_auc": float(pr_auc) if pr_auc is not None else None,
            "confidence_stats": {
                "mean": float(np.mean(conf_dist)),
                "std": float(np.std(conf_dist)),
                "median": float(np.median(conf_dist)),
                "min": float(np.min(conf_dist)),
                "max": float(np.max(conf_dist))
            }
        }

    # Confusion matrix
    cm_raw = confusion_matrix(test_labels, raw_test_pred).tolist()

    # Gated statistics (UNCERTAIN counts)
    num_uncertain = int(np.sum(gated_test_pred == -1))
    pct_uncertain = float(num_uncertain / len(test_labels) * 100)

    # Uncertainty breakdown by true class
    uncertain_by_class = {}
    for c_idx, c_name in CLASS_NAMES.items():
        c_mask = (test_labels == c_idx)
        c_unc = int(np.sum(gated_test_pred[c_mask] == -1))
        uncertain_by_class[c_name] = {
            "uncertain_count": c_unc,
            "uncertain_rate_pct": float(c_unc / max(1, c_mask.sum()) * 100)
        }

    print(f"\nTest Accuracy: {test_acc:.4f} | Test Macro F1: {test_macro_f1:.4f}")
    print(f"Rejection Rate (Confidence < {best_thresh:.2f}): {num_uncertain}/{len(test_labels)} ({pct_uncertain:.1f}%)")
    for c_name, m in per_class.items():
        print(f"  Class {c_name:<6} -> P: {m['precision']:.4f}, R: {m['recall']:.4f}, F1: {m['f1_score']:.4f}, ROC-AUC: {m['roc_auc']:.4f}, PR-AUC: {m['pr_auc']:.4f}")

    # Build report dict
    report = {
        "title": "Phase 15.3 Dedicated Modality Router Performance Report",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "status": "PASS" if test_macro_f1 >= 0.90 else "REVIEW",
        "leakage_verification": leakage_info,
        "dataset_summary": {
            "train_samples": len(train_df),
            "val_samples": len(val_df),
            "test_samples": len(test_df),
            "classes": CLASS_NAMES,
            "excluded_categories": ["Fetal thorax (excluded to prevent cardiac view confusion)"]
        },
        "threshold_calibration": {
            "selected_confidence_threshold": best_thresh,
            "threshold_sweep": threshold_results
        },
        "overall_test_metrics": {
            "accuracy": float(test_acc),
            "macro_f1": float(test_macro_f1),
            "weighted_f1": float(test_weighted_f1),
            "total_test_samples": len(test_labels),
            "uncertain_count": num_uncertain,
            "uncertain_percentage": pct_uncertain
        },
        "per_class_metrics": per_class,
        "confusion_matrix_3x3": {
            "classes": ["HEART", "BRAIN", "OTHER"],
            "matrix": cm_raw
        },
        "uncertainty_by_class": uncertain_by_class,
        "disclaimer": "Research prototype only. Results are exploratory and have not been clinically validated. Model predictions should not be used for medical diagnosis or treatment decisions."
    }

    # Save JSON report
    with open(REPORT_JSON_PATH, 'w') as f:
        json.dump(report, f, indent=4)
    print(f"\nSaved report JSON to {REPORT_JSON_PATH}")

    # Save TXT report
    with open(REPORT_TXT_PATH, 'w') as f:
        f.write("======================================================================\n")
        f.write("PHASE 15.3 — DEDICATED MODALITY ROUTER REPORT\n")
        f.write("Classes: 0=HEART (FeEcho4D), 1=BRAIN (FETAL_PLANES_DB), 2=OTHER (FETAL_PLANES_DB)\n")
        f.write("======================================================================\n\n")
        f.write(f"Timestamp: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Status: {report['status']}\n\n")

        f.write("1. DATA LEAKAGE & PATIENT SPLITTING VERIFICATION\n")
        f.write("----------------------------------------------------------------------\n")
        f.write(f"  • Patient Overlap: Train-Val={leakage_info['patient_overlap']['train_val']}, "
                f"Train-Test={leakage_info['patient_overlap']['train_test']}, "
                f"Val-Test={leakage_info['patient_overlap']['val_test']}\n")
        f.write(f"  • Exact Image MD5 Hash Overlap: Train-Val={leakage_info['hash_overlap']['train_val']}, "
                f"Train-Test={leakage_info['hash_overlap']['train_test']}, "
                f"Val-Test={leakage_info['hash_overlap']['val_test']}\n")
        f.write(f"  • Verification Status: {leakage_info['leakage_status']}\n")
        f.write("  • Excluded: 'Fetal thorax' was strictly removed to prevent cardiac view confusion.\n\n")

        f.write("2. OPTIMAL CONFIDENCE THRESHOLD (VALIDATION-DERIVED)\n")
        f.write("----------------------------------------------------------------------\n")
        f.write(f"  • Selected Threshold: {best_thresh:.2f}\n")
        f.write(f"  • Criteria: Precision >= 0.95 on target classes (HEART and BRAIN) with balanced rejection rate.\n\n")

        f.write("3. OVERALL TEST PERFORMANCE\n")
        f.write("----------------------------------------------------------------------\n")
        f.write(f"  • Test Accuracy: {test_acc:.4f}\n")
        f.write(f"  • Test Macro F1: {test_macro_f1:.4f}\n")
        f.write(f"  • Test Weighted F1: {test_weighted_f1:.4f}\n")
        f.write(f"  • Rejected (Confidence < {best_thresh:.2f}): {num_uncertain}/{len(test_labels)} ({pct_uncertain:.1f}%)\n\n")

        f.write("4. PER-CLASS TEST PERFORMANCE\n")
        f.write("----------------------------------------------------------------------\n")
        for c_name, m in per_class.items():
            f.write(f"  Class: {c_name}\n")
            f.write(f"    - Precision: {m['precision']:.4f}\n")
            f.write(f"    - Recall:    {m['recall']:.4f}\n")
            f.write(f"    - F1 Score:  {m['f1_score']:.4f}\n")
            f.write(f"    - ROC-AUC:   {m['roc_auc']:.4f}\n")
            f.write(f"    - PR-AUC:    {m['pr_auc']:.4f}\n")
            cs = m['confidence_stats']
            f.write(f"    - Confidence: Mean={cs['mean']:.3f}, Median={cs['median']:.3f}, Min={cs['min']:.3f}, Max={cs['max']:.3f}\n\n")

        f.write("5. CONFUSION MATRIX (True \\ Pred)\n")
        f.write("----------------------------------------------------------------------\n")
        f.write("               Pred HEART    Pred BRAIN    Pred OTHER\n")
        f.write(f"  True HEART:     {cm_raw[0][0]:<13}{cm_raw[0][1]:<14}{cm_raw[0][2]:<10}\n")
        f.write(f"  True BRAIN:     {cm_raw[1][0]:<13}{cm_raw[1][1]:<14}{cm_raw[1][2]:<10}\n")
        f.write(f"  True OTHER:     {cm_raw[2][0]:<13}{cm_raw[2][1]:<14}{cm_raw[2][2]:<10}\n\n")

        f.write("6. REGRESSION & UNCERTAINTY PROFILE\n")
        f.write("----------------------------------------------------------------------\n")
        for c_name, u in uncertain_by_class.items():
            f.write(f"  • {c_name}: {u['uncertain_count']} samples below threshold ({u['uncertain_rate_pct']:.1f}%)\n")
        f.write("\n")

        f.write("7. DISCLAIMER\n")
        f.write("----------------------------------------------------------------------\n")
        f.write(f"  {report['disclaimer']}\n")
        f.write("======================================================================\n")

    print(f"Saved report TXT to {REPORT_TXT_PATH}")
    print("Modality Router training and validation completed successfully.")


if __name__ == '__main__':
    train_modality_router()
