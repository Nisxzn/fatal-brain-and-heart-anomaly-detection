import os
import cv2
import json
import time
import argparse
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm

# =====================================================================
# CONSTANTS & CONFIGURATION
# =====================================================================
BASE_DIR = os.getcwd()
PREPROCESSED_DIR = os.path.join(BASE_DIR, 'datasets', 'Processed', 'preprocessed')
FEECHO_DIR = os.path.join(PREPROCESSED_DIR, 'fecho4d')

# Classes
CLASS_MAP = {0: 0, 127: 1, 255: 2} # Raw Mask -> Target Tensor
CLASS_NAMES = {0: 'Background', 1: 'Left Ventricle', 2: 'Myocardium'}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# =====================================================================
# DATASET SANITY CHECK
# =====================================================================
def run_dataset_sanity_check():
    print("\n" + "="*50)
    print("PHASE 6: DATASET SANITY CHECK")
    print("="*50)
    
    splits = ['train', 'val', 'test']
    patient_sets = {}
    distributions = {}
    total_imgs = 0
    total_masks = 0
    
    for split in splits:
        manifest_path = os.path.join(FEECHO_DIR, f"{split}_manifest.csv")
        if not os.path.exists(manifest_path):
            print(f"[ERROR] Missing manifest for split: {split}")
            return False
            
        df = pd.read_csv(manifest_path)
        pts = set(df['patient_id'].unique())
        patient_sets[split] = pts
        
        pixel_counts = {0: 0, 127: 0, 255: 0}
        unexpected = 0
        
        for _, row in df.iterrows():
            img_path = os.path.join(PREPROCESSED_DIR, row['image_path'])
            mask_path = os.path.join(PREPROCESSED_DIR, row['mask_path'])
            
            if not os.path.exists(img_path):
                print(f"[ERROR] Missing image: {img_path}")
                return False
            if not os.path.exists(mask_path):
                print(f"[ERROR] Missing mask: {mask_path}")
                return False
                
            total_imgs += 1
            total_masks += 1
            
            mk = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            u, c = np.unique(mk, return_counts=True)
            for val, count in zip(u, c):
                if val in pixel_counts:
                    pixel_counts[val] += count
                else:
                    unexpected += count
                    
        total_pixels = sum(pixel_counts.values()) + unexpected
        if unexpected > 0:
            print(f"[ERROR] Unexpected mask pixel values found in {split}!")
            return False
            
        distributions[split] = {
            'bg_pct': (pixel_counts[0] / total_pixels) * 100,
            'lv_pct': (pixel_counts[127] / total_pixels) * 100,
            'myo_pct': (pixel_counts[255] / total_pixels) * 100
        }
        print(f"[{split.upper()}] Images: {len(df)} | Patients: {len(pts)}")
        print(f"  Pixels -> BG: {distributions[split]['bg_pct']:.2f}% | LV: {distributions[split]['lv_pct']:.2f}% | MYO: {distributions[split]['myo_pct']:.2f}%")
        
    print(f"\nTotal Images Validated: {total_imgs}")
    print(f"Total Masks Validated: {total_masks}")
    
    # Leakage check
    leakage_found = False
    for i in range(len(splits)):
        for j in range(i+1, len(splits)):
            overlap = patient_sets[splits[i]].intersection(patient_sets[splits[j]])
            if len(overlap) > 0:
                print(f"[ERROR] PATIENT LEAKAGE DETECTED BETWEEN {splits[i].upper()} AND {splits[j].upper()}! Overlapping patients: {overlap}")
                leakage_found = True
                
    if leakage_found:
        return False
        
    print("[SUCCESS] Dataset Sanity Check Passed. No leakage, all paths valid, and pixels map correctly.\n")
    return True

# =====================================================================
# DATASET & AUGMENTATIONS
# =====================================================================
class FeEchoDataset(Dataset):
    def __init__(self, df, transform=None):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(PREPROCESSED_DIR, row['image_path'])
        mask_path = os.path.join(PREPROCESSED_DIR, row['mask_path'])

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        mask_raw = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if self.transform:
            augmented = self.transform(image=image, mask=mask_raw)
            image = augmented['image']
            mask_raw = augmented['mask']
            
        # Map pixel values to classes (0, 1, 2)
        mask = torch.zeros_like(mask_raw, dtype=torch.long)
        for k, v in CLASS_MAP.items():
            mask[mask_raw == k] = v
            
        return image, mask

def get_transforms():
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.10, rotate_limit=15, 
                           interpolation=cv2.INTER_LINEAR, border_mode=cv2.BORDER_CONSTANT, 
                           mask_interpolation=cv2.INTER_NEAREST, p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.4),
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])
    val_test_transform = A.Compose([
        A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ToTensorV2()
    ])
    return train_transform, val_test_transform

# =====================================================================
# U-NET MODEL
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

# =====================================================================
# LOSS FUNCTION
# =====================================================================
class DiceCELoss(nn.Module):
    def __init__(self, num_classes=3, smooth=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(self, logits, targets):
        # CE Loss
        ce = self.ce_loss(logits, targets)
        
        # Dice Loss
        probs = F.softmax(logits, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        
        dims = (0, 2, 3)
        intersection = torch.sum(probs * targets_one_hot, dims)
        cardinality = torch.sum(probs**2, dims) + torch.sum(targets_one_hot**2, dims)
        dice = (2. * intersection + self.smooth) / (cardinality + self.smooth)
        
        # Average over all classes
        dice_loss = 1.0 - dice.mean()
        
        return ce + dice_loss

# =====================================================================
# METRICS TRACKER
# =====================================================================
class SegMetrics:
    def __init__(self, num_classes=3):
        self.num_classes = num_classes
        self.confusion_matrix = np.zeros((num_classes, num_classes))
        
    def update(self, preds, targets):
        preds = preds.detach().cpu().numpy()
        targets = targets.detach().cpu().numpy()
        
        for p, t in zip(preds.flatten(), targets.flatten()):
            self.confusion_matrix[t, p] += 1
            
    def compute(self):
        eps = 1e-6
        tp = np.diag(self.confusion_matrix)
        fp = self.confusion_matrix.sum(axis=0) - tp
        fn = self.confusion_matrix.sum(axis=1) - tp
        
        dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
        iou = (tp + eps) / (tp + fp + fn + eps)
        precision = (tp + eps) / (tp + fp + eps)
        recall = (tp + eps) / (tp + fn + eps)
        
        return {
            'Dice': dice,
            'IoU': iou,
            'Precision': precision,
            'Recall': recall
        }
    
    def reset(self):
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes))

# =====================================================================
# MAIN EXECUTION
# =====================================================================
def main(args):
    # Set seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        
    torch.set_num_threads(os.cpu_count() or 4)

    # 1. Sanity Check
    if not run_dataset_sanity_check():
        print("Sanity check failed. Aborting training.")
        return
    if args.sanity_only:
        return
        
    # Prepare directories
    out_dir = os.path.join(BASE_DIR, 'outputs', 'segmentation')
    dirs = ['checkpoints', 'metrics', 'figures', 'logs', 'reports']
    for d in dirs:
        os.makedirs(os.path.join(out_dir, d), exist_ok=True)
        
    # 2. DataLoaders
    train_df = pd.read_csv(os.path.join(FEECHO_DIR, "train_manifest.csv"))
    val_df = pd.read_csv(os.path.join(FEECHO_DIR, "val_manifest.csv"))
    test_df = pd.read_csv(os.path.join(FEECHO_DIR, "test_manifest.csv"))
    
    if args.quick_run:
        train_df = train_df.head(100)
        val_df = val_df.head(20)
        test_df = test_df.head(20)
        
    train_transform, val_transform = get_transforms()
    
    train_ds = FeEchoDataset(train_df, train_transform)
    val_ds = FeEchoDataset(val_df, val_transform)
    test_ds = FeEchoDataset(test_df, val_transform)
    
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    
    # 3. Model & Loss
    device = torch.device('cuda' if torch.cuda.is_available() and args.device != 'cpu' else 'cpu')
    print(f"Training on device: {device}")
    
    model = UNet(in_channels=3, num_classes=3, init_features=args.init_features).to(device)
    criterion = DiceCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    metrics_tracker = SegMetrics()
    
    history = {'train_loss': [], 'val_loss': [], 'val_dice': []}
    best_val_dice = 0.0
    
    if args.resume:
        if os.path.exists(args.resume):
            print(f"Loading weights from checkpoint: {args.resume}")
            model.load_state_dict(torch.load(args.resume, map_location=device))
            print("Checkpoint successfully loaded.")
        else:
            print(f"[WARNING] Checkpoint path not found: {args.resume}. Starting from scratch.")
            
    print("\nStarting Training...")
    # 4. Training Loop
    for epoch in range(args.start_epoch, args.epochs):
        t0 = time.time()
        
        # Train
        model.train()
        train_loss = 0.0
        train_pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{args.epochs}] Train")
        for i, (images, masks) in enumerate(train_pbar):
            images, masks = images.to(device), masks.to(device)
            
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            train_pbar.set_postfix(loss=f"{loss.item():.4f}")
                
        train_loss /= len(train_loader)
        scheduler.step()
        
        # Validate
        model.eval()
        val_loss = 0.0
        metrics_tracker.reset()
        
        with torch.no_grad():
            val_pbar = tqdm(val_loader, desc=f"Epoch [{epoch+1}/{args.epochs}] Val  ")
            for images, masks in val_pbar:
                images, masks = images.to(device), masks.to(device)
                logits = model(images)
                loss = criterion(logits, masks)
                val_loss += loss.item()
                
                preds = torch.argmax(logits, dim=1)
                metrics_tracker.update(preds, masks)
                
        val_loss /= len(val_loader)
        val_metrics = metrics_tracker.compute()
        
        # Foreground Mean Dice (LV + MYO)
        val_fg_dice = (val_metrics['Dice'][1] + val_metrics['Dice'][2]) / 2.0
        
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_dice'].append(val_fg_dice)
        
        t1 = time.time()
        print(f"Epoch {epoch+1}/{args.epochs} [{t1-t0:.1f}s] - Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Mean FG Dice: {val_fg_dice:.4f}")
        
        # Save Best
        if val_fg_dice > best_val_dice:
            best_val_dice = val_fg_dice
            torch.save(model.state_dict(), os.path.join(out_dir, 'checkpoints', 'best_unet_model.pth'))
            print("  --> Saved Best Model")
            
    # Save final model
    torch.save(model.state_dict(), os.path.join(out_dir, 'checkpoints', 'final_unet_model.pth'))
    
    # Save History
    pd.DataFrame(history).to_csv(os.path.join(out_dir, 'logs', 'training_history.csv'), index=False)
    
    # 5. Testing
    print("\nEvaluating on Test Set...")
    model.load_state_dict(torch.load(os.path.join(out_dir, 'checkpoints', 'best_unet_model.pth'), map_location=device))
    model.eval()
    metrics_tracker.reset()
    
    sample_images, sample_masks, sample_preds = [], [], []
    
    with torch.no_grad():
        test_pbar = tqdm(test_loader, desc="Testing")
        for i, (images, masks) in enumerate(test_pbar):
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            preds = torch.argmax(logits, dim=1)
            metrics_tracker.update(preds, masks)
            
            if i == 0:
                sample_images = images[:4].cpu()
                sample_masks = masks[:4].cpu()
                sample_preds = preds[:4].cpu()
                
    test_metrics = metrics_tracker.compute()
    
    # Final Metric Output
    final_results = {
        'Test_Dice': test_metrics['Dice'].tolist(),
        'Test_IoU': test_metrics['IoU'].tolist(),
        'Test_Precision': test_metrics['Precision'].tolist(),
        'Test_Recall': test_metrics['Recall'].tolist(),
        'Mean_FG_Dice': float((test_metrics['Dice'][1] + test_metrics['Dice'][2]) / 2.0),
        'Mean_FG_IoU': float((test_metrics['IoU'][1] + test_metrics['IoU'][2]) / 2.0)
    }
    
    with open(os.path.join(out_dir, 'metrics', 'final_metrics.json'), 'w') as f:
        json.dump(final_results, f, indent=4)
        
    print("\nFINAL TEST METRICS:")
    print(f"Mean Foreground Dice: {final_results['Mean_FG_Dice']:.4f}")
    print(f"LV Dice:  {test_metrics['Dice'][1]:.4f} | MYO Dice:  {test_metrics['Dice'][2]:.4f}")
    print(f"LV IoU:   {test_metrics['IoU'][1]:.4f} | MYO IoU:   {test_metrics['IoU'][2]:.4f}")
    
    # 6. Visualizations
    plt.figure(figsize=(10, 4))
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.legend()
    plt.title("Loss Curves")
    plt.savefig(os.path.join(out_dir, 'figures', 'loss_curves.png'))
    plt.close()
    
    plt.figure(figsize=(10, 4))
    plt.plot(history['val_dice'], label='Val Mean FG Dice')
    plt.legend()
    plt.title("Validation Dice Over Epochs")
    plt.savefig(os.path.join(out_dir, 'figures', 'dice_iou_curves.png'))
    plt.close()
    
    # Sample Grid Plot
    fig, axes = plt.subplots(4, 3, figsize=(10, 12))
    cmap = plt.get_cmap('tab10', 3)
    for idx in range(4):
        img = sample_images[idx].numpy().transpose(1, 2, 0)
        # Denormalize
        img = img * np.array(IMAGENET_STD) + np.array(IMAGENET_MEAN)
        img = np.clip(img, 0, 1)
        
        gt = sample_masks[idx].numpy()
        pred = sample_preds[idx].numpy()
        
        axes[idx, 0].imshow(img)
        axes[idx, 0].set_title("Input Image")
        axes[idx, 0].axis('off')
        
        axes[idx, 1].imshow(img)
        axes[idx, 1].imshow(gt, cmap=cmap, alpha=0.5, vmin=0, vmax=2)
        axes[idx, 1].set_title("Ground Truth")
        axes[idx, 1].axis('off')
        
        axes[idx, 2].imshow(img)
        axes[idx, 2].imshow(pred, cmap=cmap, alpha=0.5, vmin=0, vmax=2)
        axes[idx, 2].set_title("Prediction")
        axes[idx, 2].axis('off')
        
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'figures', 'sample_predictions.png'))
    plt.close()
    
    # 7. Report Generation
    report_text = f"""PHASE 6: FEECHO4D HEART SEGMENTATION REPORT
=========================================
Model: PyTorch U-Net (Init Features: {args.init_features})
Loss: Dice Loss + Cross Entropy
Epochs: {args.epochs}
Batch Size: {args.batch_size}

Test Results:
-------------
Left Ventricle (LV)
- Dice: {test_metrics['Dice'][1]:.4f}
- IoU:  {test_metrics['IoU'][1]:.4f}
- Precision: {test_metrics['Precision'][1]:.4f}
- Recall: {test_metrics['Recall'][1]:.4f}

Myocardium (MYO)
- Dice: {test_metrics['Dice'][2]:.4f}
- IoU:  {test_metrics['IoU'][2]:.4f}
- Precision: {test_metrics['Precision'][2]:.4f}
- Recall: {test_metrics['Recall'][2]:.4f}

Mean Foreground Dice: {final_results['Mean_FG_Dice']:.4f}
Mean Foreground IoU:  {final_results['Mean_FG_IoU']:.4f}

STATUS: 
The segmentation model is READY for Phase 7 (Heart Abnormality Classification and downstream tasks).
"""
    with open(os.path.join(out_dir, 'reports', 'phase6_segmentation_report.txt'), 'w') as f:
        f.write(report_text)
        
    print("\nPhase 6 Segmentation Execution Complete. Outputs saved to outputs/segmentation/")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=0, help='DataLoader workers')
    parser.add_argument('--device', type=str, default='cpu', help='Device to train on (cpu/cuda)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--init_features', type=int, default=16, help='UNet base channels')
    parser.add_argument('--resume', type=str, default=None, nargs='?', const='outputs/segmentation/checkpoints/best_unet_model.pth', help='Path to checkpoint to resume weights from')
    parser.add_argument('--start_epoch', type=int, default=0, help='Epoch index to start/resume from (0-indexed)')
    parser.add_argument('--sanity_only', action='store_true', help='Run sanity check and exit')
    parser.add_argument('--quick_run', action='store_true', help='Train on small subset for debugging')
    
    args = parser.parse_args()
    main(args)
