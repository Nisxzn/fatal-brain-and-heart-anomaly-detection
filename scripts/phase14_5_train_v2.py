import os
import sys
import json
import time
import copy
import logging
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, average_precision_score

sys.stdout.reconfigure(encoding='utf-8')

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
EXPANDED_DATA_DIR = os.path.join(BASE_DIR, 'datasets', 'Processed', 'expanded_v1')
ROI_DATA_DIR = os.path.join(EXPANDED_DATA_DIR, 'roi_cropped')
OUT_DIR = os.path.join(BASE_DIR, 'outputs', 'heart_classification_expanded', 'phase14_5_roi_v2')

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_SIZE = 224

def setup_logger(out_dir, log_filename='training.log'):
    os.makedirs(out_dir, exist_ok=True)
    logger = logging.getLogger(log_filename)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter('[%(asctime)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)
    log_path = os.path.join(out_dir, log_filename)
    fh = logging.FileHandler(log_path, mode='a', encoding='utf-8')
    fh.setLevel(logging.INFO)
    fh.setFormatter(formatter)
    logger.addHandler(fh)
    return logger

class ROIHeartDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.cached_images = []
        print(f"Preloading {len(self.df)} images into RAM...")
        import cv2
        for idx in tqdm(range(len(self.df)), desc="Preloading", leave=False):
            img_rel = self.df.iloc[idx]['image_path']
            img_path = os.path.join(BASE_DIR, img_rel) if not os.path.isabs(img_rel) else img_rel
            image = cv2.imread(img_path)
            if image is None:
                raise FileNotFoundError(f"Image not found at: {img_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            self.cached_images.append(image)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        image = self.cached_images[idx].copy()
        if self.transform:
            augmented = self.transform(image=image)
            image = augmented['image']

        label = int(self.df.iloc[idx]['binary_label'])
        return image, label

def get_train_transform():
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.10, rotate_limit=15, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

def get_val_transform():
    return A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])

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

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for inputs, labels in tqdm(dataloader, desc="Training", leave=False):
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
    return running_loss / len(dataloader.dataset)

def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_probs, all_targets = [], [], []
    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc="Validation", leave=False):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * inputs.size(0)
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            preds = np.argmax(outputs.cpu().numpy(), axis=1)
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_targets.extend(labels.cpu().numpy())
            
    val_loss = running_loss / len(dataloader.dataset)
    try:
        auc = roc_auc_score(all_targets, all_probs)
    except:
        auc = 0.5
    return val_loss, auc

def run_experiment(exp_name, train_df, val_df, use_weights, args):
    exp_dir = os.path.join(OUT_DIR, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    logger = setup_logger(exp_dir, f'{exp_name}_training.log')
    logger.info(f"Starting {exp_name} Experiment")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_ds = ROIHeartDataset(train_df, get_train_transform())
    val_ds = ROIHeartDataset(val_df, get_val_transform())
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    
    model = ImageOnlyClassifier().to(device)
    
    if use_weights:
        neg_count = sum(train_df['binary_label'] == 0)
        pos_count = sum(train_df['binary_label'] == 1)
        w0 = pos_count / (neg_count + pos_count)
        w1 = neg_count / (neg_count + pos_count)
        weights = torch.tensor([w0, w1], dtype=torch.float32).to(device)
        logger.info(f"Using class weights: {weights.tolist()}")
        criterion = nn.CrossEntropyLoss(weight=weights)
    else:
        criterion = nn.CrossEntropyLoss()
        
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=1)
    
    start_head_epoch = 0
    start_ft_epoch = 0
    best_auc = 0.0
    patience_counter = 0
    phase = 'head'
    
    ckpt_path = os.path.join(exp_dir, 'latest_checkpoint.pth')
    flag_path = os.path.join(exp_dir, 'completed.flag')
    
    if args.resume and os.path.exists(flag_path):
        logger.info(f"Experiment {exp_name} is already marked as completed. Skipping!")
        return

    if args.resume and os.path.exists(ckpt_path):
        logger.info(f"Resuming from checkpoint: {ckpt_path}")
        checkpoint = torch.load(ckpt_path, map_location=device)
        if checkpoint.get('completed', False):
            logger.info(f"Experiment {exp_name} is already completed according to checkpoint. Skipping!")
            return
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        best_auc = checkpoint['best_auc']
        patience_counter = checkpoint['patience_counter']
        phase = checkpoint['phase']
        
        if phase == 'head':
            start_head_epoch = checkpoint['epoch'] + 1
            logger.info(f"Resuming Head training from epoch {start_head_epoch+1}")
        elif phase == 'ft':
            start_head_epoch = args.head_epochs # skip head
            start_ft_epoch = checkpoint['epoch'] + 1
            logger.info(f"Resuming Fine-tuning from epoch {start_ft_epoch+1}")
            
    # Head training
    if phase == 'head' and start_head_epoch < args.head_epochs:
        logger.info("Freezing backbone for head training...")
        model.freeze_backbone()
        for epoch in range(start_head_epoch, args.head_epochs):
            train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_auc = validate(model, val_loader, criterion, device)
            logger.info(f"Head Epoch {epoch+1}/{args.head_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}")
            
            torch.save({
                'epoch': epoch,
                'phase': 'head',
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_auc': best_auc,
                'patience_counter': patience_counter,
                'completed': False
            }, ckpt_path)
            
        phase = 'ft'
        start_ft_epoch = 0
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr * 0.1)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

    elif phase == 'head' and start_head_epoch >= args.head_epochs:
        # Head was finished exactly, need to transition to FT
        phase = 'ft'
        start_ft_epoch = 0
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr * 0.1)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

    # Full fine-tuning
    if phase == 'ft' and start_ft_epoch < args.ft_epochs:
        logger.info("Unfreezing backbone for fine-tuning...")
        model.unfreeze_backbone()
        
        for epoch in range(start_ft_epoch, args.ft_epochs):
            train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_auc = validate(model, val_loader, criterion, device)
            logger.info(f"FT Epoch {epoch+1}/{args.ft_epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUC: {val_auc:.4f}")
            
            scheduler.step(val_auc)
            
            if val_auc > best_auc:
                best_auc = val_auc
                patience_counter = 0
                torch.save({'model_state_dict': model.state_dict()}, os.path.join(exp_dir, 'best_model.pth'))
                logger.info(f" -> Best model saved with AUC: {best_auc:.4f}")
            else:
                patience_counter += 1
                
            torch.save({
                'epoch': epoch,
                'phase': 'ft',
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'best_auc': best_auc,
                'patience_counter': patience_counter,
                'completed': False
            }, ckpt_path)
                
            if patience_counter >= args.patience:
                logger.info("Early stopping triggered.")
                break
            
    logger.info(f"Experiment {exp_name} finished. Best Val AUC: {best_auc:.4f}")
    with open(flag_path, 'w') as f:
        f.write(f"Completed with Best Val AUC: {best_auc:.4f}\n")
    if os.path.exists(ckpt_path):
        try:
            ckpt = torch.load(ckpt_path, map_location='cpu')
            ckpt['completed'] = True
            torch.save(ckpt, ckpt_path)
        except Exception:
            pass
    
def main(args):
    train_csv = 'datasets/Processed/expanded_v1/expanded_train_roi.csv'
    val_csv = 'datasets/Processed/expanded_v1/expanded_val_roi.csv'
    
    if not os.path.exists(train_csv):
        print("Preprocessed ROI datasets not found!")
        sys.exit(1)
        
    train_df = pd.read_csv(train_csv)
    val_df = pd.read_csv(val_csv)
    
    print(f"Total training rows: {len(train_df)}")
    train_df = train_df[train_df['roi_valid'] == True]
    val_df = val_df[val_df['roi_valid'] == True]
    print(f"Valid ROI training rows: {len(train_df)}")
    
    run_experiment('A_unweighted', train_df, val_df, use_weights=False, args=args)
    run_experiment('B_weighted', train_df, val_df, use_weights=True, args=args)
    
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--head_epochs', type=int, default=2)
    parser.add_argument('--ft_epochs', type=int, default=10)
    parser.add_argument('--patience', type=int, default=3)
    parser.add_argument('--resume', action='store_true', help='Resume from latest_checkpoint.pth')
    args = parser.parse_args()
    main(args)
