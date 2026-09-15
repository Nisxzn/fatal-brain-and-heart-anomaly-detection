import os
import sys
import time
import pandas as pd
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PREPROCESSED_DIR = os.path.join(BASE_DIR, 'datasets', 'Processed', 'preprocessed')

OUT_DIR = os.path.join(BASE_DIR, 'outputs', 'integration', 'modality_classifier')
os.makedirs(OUT_DIR, exist_ok=True)
BEST_MODEL_PATH = os.path.join(OUT_DIR, 'best_model.pth')

IMG_SIZE = 224
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

def load_data(split):
    fecho_path = os.path.join(PREPROCESSED_DIR, 'fecho4d', f'{split}_manifest.csv')
    fetal_path = os.path.join(PREPROCESSED_DIR, 'fetal_planes', f'{split}_manifest.csv')
    
    data = []
    
    if os.path.exists(fecho_path):
        df_fecho = pd.read_csv(fecho_path)
        for _, row in df_fecho.iterrows():
            path = os.path.join(PREPROCESSED_DIR, row['image_path'])
            data.append({'image_path': path, 'label': 0})
            
    if os.path.exists(fetal_path):
        df_fetal = pd.read_csv(fetal_path)
        for _, row in df_fetal.iterrows():
            path = os.path.join(PREPROCESSED_DIR, row['image_path'])
            plane = row['plane']
            if plane == 'Fetal thorax':
                label = 0
            elif plane == 'Fetal brain':
                label = 1
            else:
                label = 2
            data.append({'image_path': path, 'label': label})
            
    df = pd.DataFrame(data)
    # Subset to max 400 per class for training speed on CPU
    if len(df) > 0:
        df = df.groupby('label').apply(lambda x: x.sample(min(len(x), 400), random_state=42)).reset_index(drop=True)
    return df

class ModalityDataset(Dataset):
    def __init__(self, df, is_train=False):
        self.df = df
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
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))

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

def main():
    print("Loading datasets...")
    train_df = load_data('train')
    val_df = load_data('val')
    test_df = load_data('test')
    
    print(f"Train size: {len(train_df)}")
    print(f"Val size: {len(val_df)}")
    print(f"Test size: {len(test_df)}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    train_ds = ModalityDataset(train_df, is_train=True)
    val_ds = ModalityDataset(val_df, is_train=False)
    test_ds = ModalityDataset(test_df, is_train=False)
    
    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=64, shuffle=False, num_workers=0)
    
    model = ModalityModel().to(device)
    
    counts = train_df['label'].value_counts()
    weights = [len(train_df) / counts.get(i, 1) for i in range(3)]
    weights = torch.tensor(weights, dtype=torch.float32).to(device)
    weights = weights / weights.sum()
    
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    
    epochs = 1
    best_f1 = -1
    
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        for batch_idx, (imgs, labels) in enumerate(train_loader):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
            if batch_idx % 20 == 0:
                print(f"Epoch {epoch} | Batch {batch_idx}/{len(train_loader)} | Loss: {loss.item():.4f}")
                
        model.eval()
        val_preds = []
        val_trues = []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                outputs = model(imgs)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                val_preds.extend(preds)
                val_trues.extend(labels.numpy())
                
        val_f1 = f1_score(val_trues, val_preds, average='macro')
        print(f"Epoch {epoch} Val F1: {val_f1:.4f}")
        
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print("Saved new best model.")
            
    print("Evaluating on test set...")
    model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=device))
    model.eval()
    test_preds = []
    test_trues = []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            test_preds.extend(preds)
            test_trues.extend(labels.numpy())
            
    test_f1 = f1_score(test_trues, test_preds, average='macro')
    test_acc = accuracy_score(test_trues, test_preds)
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Macro F1: {test_f1:.4f}")
    
    report_path = os.path.join(OUT_DIR, "modality_test_report.txt")
    with open(report_path, "w") as f:
        f.write(f"Test Accuracy: {test_acc:.4f}\n")
        f.write(f"Test Macro F1: {test_f1:.4f}\n")
        
    print("Modality training completed.")

if __name__ == '__main__':
    main()
