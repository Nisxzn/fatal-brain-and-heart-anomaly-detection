import os
import cv2
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, average_precision_score

from phase14_5_train_v2 import ImageOnlyClassifier, ROIHeartDataset, get_val_transform, OUT_DIR, BASE_DIR

def compute_metrics(y_true, y_pred, y_prob):
    y_true = np.array(y_true, dtype=int)
    y_pred = np.array(y_pred, dtype=int)
    y_prob = np.array(y_prob, dtype=float)

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    try:
        if len(np.unique(y_true)) > 1:
            auc = float(roc_auc_score(y_true, y_prob))
        else:
            auc = 1.0 if (y_true[0] == 1 and y_prob.mean() > 0.5) or (y_true[0] == 0 and y_prob.mean() <= 0.5) else 0.5
    except Exception:
        auc = 0.5

    try:
        if len(np.unique(y_true)) > 1:
            pr_auc = float(average_precision_score(y_true, y_prob))
        else:
            pr_auc = 1.0 if y_true[0] == 1 else 0.0
    except Exception:
        pr_auc = 0.5

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    youden = float(rec + spec - 1.0)

    return {
        'Accuracy': acc,
        'Precision': prec,
        'Recall': rec,
        'Sensitivity': rec,
        'Specificity': spec,
        'F1': f1,
        'AUC': auc,
        'PR_AUC': pr_auc,
        'Youden_J': youden,
        'CM': cm.tolist(),
        'TN': int(tn), 'FP': int(fp), 'FN': int(fn), 'TP': int(tp)
    }

def evaluate_dataset(model, df, device, desc=""):
    print(f"Evaluating {desc} ({len(df)} images)...")
    dataset = ROIHeartDataset(df, get_val_transform())
    loader = DataLoader(dataset, batch_size=16, shuffle=False)
    
    model.eval()
    all_probs, all_preds, all_targets = [], [], []
    
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc=desc):
            inputs = inputs.to(device)
            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)[:, 1].cpu().numpy()
            preds = np.argmax(outputs.cpu().numpy(), axis=1)
            
            all_probs.extend(probs)
            all_preds.extend(preds)
            all_targets.extend(labels.numpy())
            
    # Image level metrics
    img_metrics = compute_metrics(all_targets, all_preds, all_probs)
    
    # Patient level metrics
    df['v2_prob'] = all_probs
    patient_probs = df.groupby('patient_id')['v2_prob'].mean()
    patient_targets = df.groupby('patient_id')['binary_label'].first()
    
    pt_preds = (patient_probs.values > 0.5).astype(int)
    pt_metrics = compute_metrics(patient_targets.values, pt_preds, patient_probs.values)
    
    return img_metrics, pt_metrics

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Loading V2 Model from: {args.model_path}")
    model = ImageOnlyClassifier().to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device)['model_state_dict'])
    model.eval()
    
    fecho_csv = 'datasets/Processed/expanded_v1/frozen_fecho4d_test_roi.csv'
    cardium_csv = 'datasets/Processed/expanded_v1/preprocessed/cardium/test_manifest_roi.csv'
    
    fecho_df = pd.read_csv(fecho_csv)
    cardium_df = pd.read_csv(cardium_csv)
    
    fecho_df = fecho_df[fecho_df['roi_valid'] == True]
    cardium_df = cardium_df[cardium_df['roi_valid'] == True]
    
    fecho_img, fecho_pt = evaluate_dataset(model, fecho_df, device, desc="FeEcho4D Test")
    cardium_img, cardium_pt = evaluate_dataset(model, cardium_df, device, desc="CARDIUM Test")
    
    print("\n" + "="*50)
    print("ROI-FOCUSED HEART CLASSIFIER V2 METRICS")
    print("="*50)
    print(f"FeEcho4D Image AUC:  {fecho_img['AUC']:.4f}")
    print(f"FeEcho4D Image Acc:  {fecho_img['Accuracy']:.4f}")
    print(f"FeEcho4D Patient Acc: {fecho_pt['Accuracy']:.4f}")
    print("-" * 50)
    print(f"CARDIUM Image AUC:   {cardium_img['AUC']:.4f}")
    print(f"CARDIUM Image Spec:  {cardium_img['Specificity']:.4f}")
    print(f"CARDIUM Patient Acc: {cardium_pt['Accuracy']:.4f}")
    print(f"CARDIUM Patient Spec: {cardium_pt['Specificity']:.4f}")
    print("="*50)
    
    # Save results to JSON
    results = {
        'fecho_img': fecho_img,
        'fecho_pt': fecho_pt,
        'cardium_img': cardium_img,
        'cardium_pt': cardium_pt
    }
    
    with open(os.path.join(OUT_DIR, 'v2_metrics.json'), 'w') as f:
        json.dump(results, f, indent=4)
        
    print(f"Metrics saved to {os.path.join(OUT_DIR, 'v2_metrics.json')}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_path', type=str, required=True, help="Path to best_model.pth")
    args = parser.parse_args()
    main(args)
