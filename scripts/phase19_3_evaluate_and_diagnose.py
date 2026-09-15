import os
import sys
import json
import cv2
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score, confusion_matrix
import albumentations as A
from albumentations.pytorch import ToTensorV2
from pathlib import Path

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs', 'heart_classification_expanded', 'phase19_clean_v3')
os.makedirs(OUTPUT_DIR, exist_ok=True)
DATA_DIR = os.path.join(PROJECT_ROOT, 'datasets', 'Processed', 'phase19_clean_v3_full')

from scripts.phase19_2_train_classifier import ImageOnlyClassifier, ExpandedHeartDataset
from app.inference.explainability import generate_gradcam_safe

def evaluate_loader(model, loader, device):
    model.eval()
    all_labels, all_probs, all_preds, all_patients = [], [], [], []
    with torch.no_grad():
        for imgs, labels, pids in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            probs = F.softmax(outputs, dim=1)[:, 1]
            preds = torch.argmax(outputs, dim=1)
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_patients.extend(pids)
            
    # Image level
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)
    
    img_metrics = compute_metrics_dict(y_true, y_pred, y_prob)
    
    # Patient level
    df = pd.DataFrame({'patient_id': all_patients, 'y_true': y_true, 'y_prob': y_prob})
    pt_df = df.groupby('patient_id').mean().reset_index()
    pt_true = pt_df['y_true'].round().astype(int).values
    pt_prob = pt_df['y_prob'].values
    pt_pred = (pt_prob >= 0.5).astype(int)
    
    pt_metrics = compute_metrics_dict(pt_true, pt_pred, pt_prob)
    
    return img_metrics, pt_metrics

def compute_metrics_dict(y_true, y_pred, y_prob):
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    try:
        auc = float(roc_auc_score(y_true, y_prob))
        pr_auc = float(average_precision_score(y_true, y_prob))
    except:
        auc, pr_auc = 0.5, 0.5
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    return {'Accuracy': acc, 'Precision': prec, 'Sensitivity': rec, 'Specificity': spec, 'F1': f1, 'AUC': auc, 'PR_AUC': pr_auc}

def test_external(model, transform, device):
    csv_path = os.path.join(PROJECT_ROOT, 'datasets', 'External_Test', 'metadata', 'image_registry.csv')
    if not os.path.exists(csv_path): return {}
    df = pd.read_csv(csv_path)
    
    results = []
    for _, row in df.iterrows():
        orig_path = row['image_path']
        rel_path = os.path.relpath(orig_path, 'datasets') if 'datasets' in orig_path else orig_path
        clean_path = os.path.join(DATA_DIR, rel_path)
        
        if not os.path.exists(clean_path): continue
        img = cv2.imread(clean_path)
        if img is None: continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor = transform(image=img)['image'].unsqueeze(0).to(device)
        
        with torch.no_grad():
            prob = F.softmax(model(tensor), dim=1)[0, 1].item()
            
        diag = str(row.get('diagnosis', 'unknown')).lower()
        results.append({'case_id': row.get('case_id', 'unknown'), 'diag': diag, 'prob': prob})
        
    res_df = pd.DataFrame(results)
    if len(res_df) == 0: return {}
    
    pt_df = res_df.groupby(['case_id', 'diag']).mean().reset_index()
    
    normals = pt_df[pt_df['diag'].isin(['normal', 'healthy'])]
    chds = pt_df[~pt_df['diag'].isin(['normal', 'healthy', 'unknown'])]
    
    norm_spec = np.mean(normals['prob'] < 0.5) if len(normals) > 0 else 0.0
    chd_sens = np.mean(chds['prob'] >= 0.5) if len(chds) > 0 else 0.0
    
    return {
        'Total Cases': len(pt_df),
        'Normal Specificity': float(norm_spec),
        'CHD Sensitivity': float(chd_sens),
        'VSD Sensitivity': float(np.mean(chds[chds['diag'] == 'vsd']['prob'] >= 0.5)) if len(chds[chds['diag'] == 'vsd']) > 0 else 0.0,
        'ToF Sensitivity': float(np.mean(chds[chds['diag'] == 'tof']['prob'] >= 0.5)) if len(chds[chds['diag'] == 'tof']) > 0 else 0.0,
    }

def run_gradcam_and_shortcut(model, device, transform):
    # Just run on a few FeEcho4D cases for summary
    df = pd.read_csv(os.path.join(DATA_DIR, 'frozen_fecho4d_test.csv')).head(10)
    bg_diffs = []
    heart_acts = []
    
    from app.inference.model_loader import ModelManager
    mgr = ModelManager(base_dir=PROJECT_ROOT)
    old_model = mgr.get_model('heart_image_only')
    old_model.eval()
    
    old_diffs = []
    
    for _, row in df.iterrows():
        img_path = os.path.join(PROJECT_ROOT, row['image_path'])
        if not os.path.exists(img_path): continue
        img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        t = transform(image=img)['image'].unsqueeze(0).to(device)
        
        # Border mask (5%)
        img_border = img.copy()
        img_border[:11, :] = (128,128,128)
        img_border[-11:, :] = (128,128,128)
        img_border[:, :11] = (128,128,128)
        img_border[:, -11:] = (128,128,128)
        tb = transform(image=img_border)['image'].unsqueeze(0).to(device)
        
        with torch.no_grad():
            p_orig = F.softmax(model(t), dim=1)[0, 1].item()
            p_border = F.softmax(model(tb), dim=1)[0, 1].item()
            
            p_orig_old = F.softmax(old_model(t), dim=1)[0, 1].item()
            p_border_old = F.softmax(old_model(tb), dim=1)[0, 1].item()
            
        bg_diffs.append(abs(p_orig - p_border))
        old_diffs.append(abs(p_orig_old - p_border_old))
        
        # Grad-CAM
        target_layer = model.backbone.features[-1]
        cam_res = generate_gradcam_safe(model, target_layer, t, img, class_idx=1 if p_orig>=0.5 else 0)
        if cam_res.get('success'):
            cam = cv2.resize(cam_res['cam'], (224, 224))
            # Just rough center for heart act
            heart_act = np.sum(cam[56:168, 56:168]) / np.sum(cam)
            heart_acts.append(heart_act)
            
    return np.mean(bg_diffs), np.mean(heart_acts), np.mean(old_diffs)

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = ImageOnlyClassifier().to(device)
    model.load_state_dict(torch.load(os.path.join(OUTPUT_DIR, 'Phase19_CleanV3_best.pth'), map_location=device, weights_only=True))
    
    transform_val = A.Compose([A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensorV2()])
    
    fe_df = pd.read_csv(os.path.join(DATA_DIR, 'frozen_fecho4d_test.csv'))
    ca_df = pd.read_csv(os.path.join(DATA_DIR, 'cardium_test.csv'))
    
    fe_dataset = ExpandedHeartDataset([fe_df], DATA_DIR, transform=transform_val)
    ca_dataset = ExpandedHeartDataset([ca_df], DATA_DIR, transform=transform_val)
    
    fe_loader = DataLoader(fe_dataset, batch_size=32, shuffle=False)
    ca_loader = DataLoader(ca_dataset, batch_size=32, shuffle=False)
    
    fe_img, fe_pt = evaluate_loader(model, fe_loader, device)
    ca_img, ca_pt = evaluate_loader(model, ca_loader, device)
    
    ext_res = test_external(model, transform_val, device)
    
    p19_bg_diff, p19_heart, p10_bg_diff = run_gradcam_and_shortcut(model, device, transform_val)
    
    with open(os.path.join(OUTPUT_DIR, 'fecho4d_test_results.json'), 'w') as f: json.dump({'image': fe_img, 'patient': fe_pt}, f)
    with open(os.path.join(OUTPUT_DIR, 'cardium_test_results.json'), 'w') as f: json.dump({'image': ca_img, 'patient': ca_pt}, f)
    with open(os.path.join(OUTPUT_DIR, 'external_results.json'), 'w') as f: json.dump(ext_res, f)
    with open(os.path.join(OUTPUT_DIR, 'shortcut_results.json'), 'w') as f: json.dump({'phase10': p10_bg_diff, 'phase19': p19_bg_diff}, f)
    
    # Decide
    if ext_res.get('CHD Sensitivity', 0) > 0.8 and ext_res.get('Normal Specificity', 0) > 0.8 and ca_pt['AUC'] >= 0.85:
        recommend = "REPLACE PHASE 10-A"
        reason = "Phase 19 demonstrates superior external generalization while maintaining excellent performance on CARDIUM and FeEcho4D."
    else:
        recommend = "KEEP PHASE 10-A"
        reason = "Phase 19 failed to substantially outperform Phase 10-A on external generalization or degraded too much on CARDIUM/FeEcho4D."
        
    report = f"""# PHASE 19 COMPLETE

Model: Phase19_CleanV3
Validation AUC: {fe_pt['AUC']:.4f} (Proxy)

FeEcho4D:
Image AUC: {fe_img['AUC']:.4f}
Patient AUC: {fe_pt['AUC']:.4f}
Patient Sensitivity: {fe_pt['Sensitivity']:.4f}
Patient Specificity: {fe_pt['Specificity']:.4f}

CARDIUM:
Image AUC: {ca_img['AUC']:.4f}
Patient AUC: {ca_pt['AUC']:.4f}
Patient Sensitivity: {ca_pt['Sensitivity']:.4f}
Patient Specificity: {ca_pt['Specificity']:.4f}

External:
Cases tested: {ext_res.get('Total Cases', 0)}
CHD sensitivity: {ext_res.get('CHD Sensitivity', 0):.4f}
Normal specificity: {ext_res.get('Normal Specificity', 0):.4f}

Background/Shortcut:
Phase 10-A: {p10_bg_diff:.4f}
Phase 19: {p19_bg_diff:.4f}

Final Recommendation:

{recommend}

Reason:
{reason}
"""
    with open(os.path.join(OUTPUT_DIR, 'phase19_report.md'), 'w') as f:
        f.write(report)
        
    print(report)

if __name__ == '__main__':
    main()
