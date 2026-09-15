import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
import sys
import copy
import json
import logging
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix
import cv2
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'heart_classification_expanded', 'phase19_clean_v3')
os.makedirs(OUTPUT_DIR, exist_ok=True)
DATA_DIR = os.path.join(PROJECT_ROOT, 'datasets', 'Processed', 'phase19_clean_v3_full')

class ExpandedHeartDataset(Dataset):
    def __init__(self, dfs, base_dir, transform=None):
        self.df = pd.concat(dfs, ignore_index=True)
        self.base_dir = base_dir
        self.transform = transform
        self.image_paths = [os.path.join(PROJECT_ROOT, p) for p in self.df['image_path'].tolist()]
        self.labels = [int(l) for l in self.df['binary_label'].tolist()]
        self.patient_ids = self.df['patient_id'].tolist()

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        patient_id = self.patient_ids[idx]
        
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            # Fallback
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if self.transform:
            augmented = self.transform(image=img)
            img = augmented['image']

        return img, label, patient_id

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

def compute_metrics(y_true, y_pred, y_prob):
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
    except:
        auc, pr_auc = 0.5, 0.5
        
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    return {'Accuracy': acc, 'Precision': prec, 'Sensitivity': rec, 'Specificity': spec, 'F1': f1, 'AUC': auc, 'PR_AUC': pr_auc}

def train_experiment(exp_name, train_loader, val_loader, class_weights=None, epochs=20, device='cuda'):
    print(f"\n--- Starting Experiment {exp_name} ---")
    best_path = os.path.join(OUTPUT_DIR, f"{exp_name}_best.pth")
    hist_path = os.path.join(OUTPUT_DIR, f"training_history_{exp_name}.csv")
    if os.path.exists(best_path) and os.path.exists(hist_path):
        hist_df = pd.read_csv(hist_path)
        if len(hist_df) > 0 and (len(hist_df) >= 20 or (hist_df['epoch'].max() > 5)):
            print(f"--- Found existing checkpoint for {exp_name} (AUC: {hist_df['AUC'].max():.4f}). Loading... ---")
            model = ImageOnlyClassifier().to(device)
            model.load_state_dict(torch.load(best_path, map_location=device))
            model.eval()
            return model, float(hist_df['AUC'].max())

    model = ImageOnlyClassifier().to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)
    
    best_val_auc = 0.0
    best_model_state = None
    early_stop_patience = 5
    early_stop_counter = 0
    
    history = []
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        for imgs, labels, _ in pbar:
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        model.eval()
        val_loss = 0.0
        all_labels, all_probs, all_preds = [], [], []
        with torch.no_grad():
            pbar_val = tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
            for imgs, labels, _ in pbar_val:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                
                probs = F.softmax(outputs, dim=1)[:, 1]
                preds = torch.argmax(outputs, dim=1)
                
                all_labels.extend(labels.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                all_preds.extend(preds.cpu().numpy())
                
        val_loss /= len(val_loader.dataset)
        metrics = compute_metrics(all_labels, all_preds, all_probs)
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f} - Val AUC: {metrics['AUC']:.4f} - Val F1: {metrics['F1']:.4f}")
        
        history.append({
            'epoch': epoch+1, 'train_loss': train_loss, 'val_loss': val_loss,
            **metrics
        })
        
        scheduler.step(metrics['AUC'])
        
        if metrics['AUC'] > best_val_auc:
            best_val_auc = metrics['AUC']
            best_model_state = copy.deepcopy(model.state_dict())
            torch.save(best_model_state, best_path)
            early_stop_counter = 0
        else:
            early_stop_counter += 1
            
        pd.DataFrame(history).to_csv(hist_path, index=False)
            
        if early_stop_counter >= early_stop_patience:
            print("Early stopping triggered.")
            break
            
    # Reload best model and evaluate
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    elif os.path.exists(best_path):
        model.load_state_dict(torch.load(best_path, map_location=device))
    model.eval()
    return model, best_val_auc

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    transform_train = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, p=0.5),
        A.ColorJitter(brightness=0.2, contrast=0.2, p=0.5),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    
    transform_val = A.Compose([
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    
    train_dfs = [
        pd.read_csv(os.path.join(DATA_DIR, 'expanded_train.csv')),
        pd.read_csv(os.path.join(DATA_DIR, 'cardium_train.csv'))
    ]
    val_dfs = [
        pd.read_csv(os.path.join(DATA_DIR, 'expanded_val.csv')),
        pd.read_csv(os.path.join(DATA_DIR, 'cardium_val.csv'))
    ]
    
    train_dataset = ExpandedHeartDataset(train_dfs, DATA_DIR, transform=transform_train)
    val_dataset = ExpandedHeartDataset(val_dfs, DATA_DIR, transform=transform_val)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    
    # Experiment A: Unweighted
    model_a, auc_a = train_experiment("Exp_A_Unweighted", train_loader, val_loader, device=device)
    
    # Experiment B: Moderate Class Weighting
    train_labels = pd.concat(train_dfs)['binary_label'].values
    counts = np.bincount(train_labels)
    weight_0 = 1.0
    weight_1 = min(3.0, float(counts[0]) / counts[1])  # Cap at 3.0
    class_weights = torch.tensor([weight_0, weight_1], dtype=torch.float32).to(device)
    print(f"\nClass weights for Exp B: {class_weights}")
    
    model_b, auc_b = train_experiment("Exp_B_Weighted", train_loader, val_loader, class_weights=class_weights, device=device)
    
    if auc_a >= auc_b:
        print("\nSelecting Experiment A (Unweighted) as best model.")
        best_model = model_a
        best_name = "Exp_A_Unweighted"
    else:
        print("\nSelecting Experiment B (Weighted) as best model.")
        best_model = model_b
        best_name = "Exp_B_Weighted"
        
    torch.save(best_model.state_dict(), os.path.join(OUTPUT_DIR, 'Phase19_CleanV3_best.pth'))
    with open(os.path.join(OUTPUT_DIR, 'training_config.json'), 'w') as f:
        json.dump({'best_experiment': best_name, 'auc': auc_a if best_name == "Exp_A_Unweighted" else auc_b}, f)

if __name__ == '__main__':
    main()
