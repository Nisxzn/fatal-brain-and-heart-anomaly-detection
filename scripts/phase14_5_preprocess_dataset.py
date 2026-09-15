import os
import cv2
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
import albumentations as A
from albumentations.pytorch import ToTensorV2
from app.inference.model_loader import UNet

def preprocess_cardiac_roi(img_rgb, unet_model, device, margin_pct=0.15):
    h_orig, w_orig = img_rgb.shape[:2]
    
    seg_transform = A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    
    input_t = seg_transform(image=img_rgb)["image"].unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = unet_model(input_t)
        pred_mask = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()
        
    cardiac_pixels = np.sum((pred_mask == 1) | (pred_mask == 2))
    if cardiac_pixels < 50:
        return img_rgb, False
        
    y_idx, x_idx = np.where((pred_mask == 1) | (pred_mask == 2))
    ymin, ymax = np.min(y_idx), np.max(y_idx)
    xmin, xmax = np.min(x_idx), np.max(x_idx)
    
    scale_y = h_orig / 256.0
    scale_x = w_orig / 256.0
    
    ymin_orig = int(ymin * scale_y)
    ymax_orig = int(ymax * scale_y)
    xmin_orig = int(xmin * scale_x)
    xmax_orig = int(xmax * scale_x)
    
    box_h = ymax_orig - ymin_orig
    box_w = xmax_orig - xmin_orig
    
    margin_y = int(box_h * margin_pct)
    margin_x = int(box_w * margin_pct)
    
    ymin_orig = max(0, ymin_orig - margin_y)
    ymax_orig = min(h_orig, ymax_orig + margin_y)
    xmin_orig = max(0, xmin_orig - margin_x)
    xmax_orig = min(w_orig, xmax_orig + margin_x)
    
    cropped = img_rgb[ymin_orig:ymax_orig, xmin_orig:xmax_orig]
    
    ch, cw = cropped.shape[:2]
    max_dim = max(ch, cw)
    pad_y = (max_dim - ch) // 2
    pad_x = (max_dim - cw) // 2
    
    padded = cv2.copyMakeBorder(cropped, pad_y, max_dim - ch - pad_y, pad_x, max_dim - cw - pad_x, cv2.BORDER_CONSTANT, value=[0,0,0])
    final_roi = cv2.resize(padded, (224, 224))
    
    return final_roi, True

def process_manifest(csv_path, unet_model, device, out_dir):
    df = pd.read_csv(csv_path)
    base_name = os.path.basename(csv_path)
    new_csv_name = base_name.replace('.csv', '_roi.csv')
    new_csv_path = os.path.join(os.path.dirname(csv_path), new_csv_name)
    
    # We want to create the output directory for cropped images
    split_name = base_name.replace('.csv', '')
    img_out_dir = os.path.join(out_dir, split_name)
    os.makedirs(img_out_dir, exist_ok=True)
    
    new_rows = []
    
    print(f"Processing {csv_path}...")
    for idx, row in tqdm(df.iterrows(), total=len(df)):
        img_path = row['image_path']
        if not os.path.exists(img_path):
            print(f"File not found: {img_path}")
            continue
            
        img_bgr = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        roi_img, is_valid = preprocess_cardiac_roi(img_rgb, unet_model, device)
        
        new_row = row.copy()
        new_row['roi_valid'] = is_valid
        
        if is_valid:
            # Save cropped image
            out_img_name = f"{idx}_{os.path.basename(img_path)}"
            out_img_path = os.path.join(img_out_dir, out_img_name)
            roi_bgr = cv2.cvtColor(roi_img, cv2.COLOR_RGB2BGR)
            cv2.imwrite(out_img_path, roi_bgr)
            new_row['image_path'] = out_img_path.replace('\\', '/')
            
        new_rows.append(new_row)
        
    new_df = pd.DataFrame(new_rows)
    new_df.to_csv(new_csv_path, index=False)
    print(f"Saved {new_csv_path}")

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    unet = UNet(in_channels=3, num_classes=3, init_features=16).to(device)
    unet.load_state_dict(torch.load('outputs/segmentation/checkpoints/best_unet_model.pth', map_location=device))
    unet.eval()
    
    out_dir = 'datasets/Processed/expanded_v1/roi_cropped'
    os.makedirs(out_dir, exist_ok=True)
    
    csvs = [
        'datasets/Processed/expanded_v1/expanded_train.csv',
        'datasets/Processed/expanded_v1/expanded_val.csv',
        'datasets/Processed/expanded_v1/frozen_fecho4d_test.csv',
        'datasets/Processed/expanded_v1/preprocessed/cardium/test_manifest.csv'
    ]
    
    for c in csvs:
        if os.path.exists(c):
            process_manifest(c, unet, device, out_dir)
        else:
            print(f"CSV not found: {c}")

if __name__ == '__main__':
    main()
