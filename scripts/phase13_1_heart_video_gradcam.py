import os
import sys
import cv2
import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import zipfile
import re

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from phase8_video_analysis import VideoClassifier

BASE_DIR = os.getcwd()
OUT_DIR = os.path.join(BASE_DIR, 'outputs', 'explainability')
ZIP_PATH = os.path.join(BASE_DIR, 'datasets', 'Raw', 'FeEcho4D.zip')

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG_SIZE = 224

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        self.hook_handles.append(self.target_layer.register_forward_hook(self.save_activation))
        self.hook_handles.append(self.target_layer.register_full_backward_hook(self.save_gradient))

    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def remove_hooks(self):
        for handle in self.hook_handles:
            handle.remove()

    def generate(self, x, class_idx=None):
        self.model.eval()
        self.model.zero_grad()
        
        logits = self.model(x)
        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()
            
        score = logits[0, class_idx]
        score.backward()
        
        gradients = self.gradients.cpu().data.numpy()
        activations = self.activations.cpu().data.numpy()
        
        cams = []
        for i in range(activations.shape[0]):
            weights = np.mean(gradients[i], axis=(1, 2))
            cam = np.zeros(activations[i].shape[1:], dtype=np.float32)
            
            for j, w in enumerate(weights):
                cam += w * activations[i][j]
                
            cam = np.maximum(cam, 0)
            cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
            
            if np.max(cam) != 0:
                cam = cam - np.min(cam)
                cam = cam / np.max(cam)
            cams.append(cam)
            
        prob = F.softmax(logits, dim=1)[0, class_idx].item()
        return cams, class_idx, prob, logits

def overlay_cam(img_np, cam, alpha=0.5):
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_np, 1 - alpha, heatmap, alpha, 0)
    return overlay, heatmap

def load_image_from_bytes(img_bytes):
    nparr = np.frombuffer(img_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    
    img_float = img_resized.astype(np.float32) / 255.0
    img_norm = (img_float - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).float()
    return img_resized, tensor

def save_gradcam_figure(original, heatmap, overlay, title, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(original)
    axes[0].set_title('Original')
    axes[0].axis('off')
    axes[1].imshow(heatmap)
    axes[1].set_title('Grad-CAM')
    axes[1].axis('off')
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    plt.suptitle(title, fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def extract_frames_from_zip(zip_path, patient_id):
    from collections import defaultdict
    with zipfile.ZipFile(zip_path, 'r') as zf:
        all_files = zf.namelist()
        
        slices = defaultdict(dict)
        for f in all_files:
            if patient_id in f and 'image' in f and f.endswith('.png'):
                match = re.search(r'slice(\d+)time(\d+)', f)
                if match:
                    slc, tm = int(match.group(1)), int(match.group(2))
                    slices[slc][tm] = f
                    
        if not slices: return []
        
        best_slice = max(slices.keys(), key=lambda k: len(slices[k]))
        time_indices = sorted(slices[best_slice].keys())
        
        frames = []
        for tm in time_indices:
            fpath = slices[best_slice][tm]
            img_bytes = zf.read(fpath)
            orig, t = load_image_from_bytes(img_bytes)
            frames.append({'orig': orig, 'tensor': t.squeeze(0), 'time': tm, 'slice': best_slice})
            
        return frames

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    p8_ckpt = os.path.join(BASE_DIR, 'outputs', 'video_analysis', 'checkpoints', 'best_video_model.pth')
    if not os.path.exists(p8_ckpt):
        print("Model checkpoint missing")
        return
        
    model8 = VideoClassifier(num_classes=2).to(device)
    ckpt = torch.load(p8_ckpt, map_location=device)
    model8.load_state_dict(ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt)
    model8.eval()
    
    target_layer = model8.backbone.features[-1]
    gradcam8 = GradCAM(model8, target_layer)
    
    preds_path = os.path.join(BASE_DIR, 'outputs', 'video_analysis', 'metrics', 'patient_predictions.csv')
    df = pd.read_csv(preds_path)
    
    targets = []
    targets.append(('False_Positive', df[df['patient_id'] == 'Patient047']))
    targets.append(('False_Negative', df[df['patient_id'] == 'Patient051']))
    targets.append(('Correct_Healthy', df[(df['true_label'] == 0) & (df['predicted_label'] == 0)].head(1)))
    targets.append(('Correct_CHD', df[(df['true_label'] == 1) & (df['predicted_label'] == 1)].head(1)))
    
    report_data = {
        'sequences_analyzed': 0,
        'frames_analyzed': 0,
        'successful_visualizations': 0,
        'failed_cases': 0,
        'observations': []
    }
    
    for label_name, pt_df in targets:
        if pt_df.empty: continue
        
        pid = pt_df.iloc[0]['patient_id']
        true_lbl = pt_df.iloc[0]['true_label']
        pred_lbl = pt_df.iloc[0]['predicted_label']
        
        frames = extract_frames_from_zip(ZIP_PATH, pid)
        if not frames:
            print(f"No frames found for {pid}")
            continue
            
        step = max(1, len(frames) // 5)
        sel_frames = frames[::step][:5]
        
        tensors = [f['tensor'] for f in sel_frames]
        origs = [f['orig'] for f in sel_frames]
        times = [f['time'] for f in sel_frames]
        
        if tensors:
            report_data['sequences_analyzed'] += 1
            report_data['frames_analyzed'] += len(tensors)
            
            video_tensor = torch.stack(tensors, dim=1).unsqueeze(0).to(device)
            cams, pred_idx, prob, _ = gradcam8.generate(video_tensor, class_idx=pred_lbl)
            
            fig, axes = plt.subplots(2, len(tensors), figsize=(15, 6))
            if len(tensors) == 1: axes = [axes]
            
            for i in range(len(tensors)):
                overlay, heatmap = overlay_cam(origs[i], cams[i])
                ax_top = axes[0][i] if len(tensors) > 1 else axes[0]
                ax_bot = axes[1][i] if len(tensors) > 1 else axes[1]
                
                ax_top.imshow(origs[i])
                ax_top.axis('off')
                ax_top.set_title(f"Time {times[i]}")
                
                ax_bot.imshow(overlay)
                ax_bot.axis('off')
                
                frame_out = os.path.join(OUT_DIR, 'heart_video', 'temporal_frames', f'Phase8_{label_name}_{pid}_time{times[i]}.png')
                save_gradcam_figure(origs[i], heatmap, overlay, f"Time {times[i]} (Patient {pid})", frame_out)
                
            plt.suptitle(f"Phase 8 Temporal: {label_name} ({pid})\nTrue: {true_lbl} | Pred: {pred_idx} (Prob: {prob:.4f})", fontsize=14, fontweight='bold')
            plt.tight_layout()
            out_file = os.path.join(OUT_DIR, 'heart_video', 'sequences', f'Phase8_{label_name}_{pid}.png')
            plt.savefig(out_file, dpi=150)
            plt.close()
            
            report_data['successful_visualizations'] += 1
            report_data['observations'].append({
                'type': label_name,
                'patient_id': pid,
                'true': int(true_lbl),
                'pred': int(pred_idx),
                'prob': float(prob),
                'file': out_file
            })
            
    report_txt_path = os.path.join(OUT_DIR, 'reports', 'phase13_gradcam_report.txt')
    with open(report_txt_path, 'a') as f:
        f.write("\n[HEART_VIDEO_OBSERVATIONS_UPDATED]\n")
        f.write("-" * 50 + "\n")
        f.write("SCIENTIFIC NOTE: The visualization indicates regions that contributed to the model's prediction.\n")
        f.write(f"Sequences Analyzed: {report_data['sequences_analyzed']}\n")
        f.write(f"Frames Analyzed: {report_data['frames_analyzed']}\n")
        f.write(f"Successful Visualizations: {report_data['successful_visualizations']}\n")
        f.write(f"Failed Cases: {report_data['failed_cases']}\n\n")
        
        for item in report_data['observations']:
            f.write(f"Sample: {item['type']}\n")
            f.write(f"  Patient ID: {item['patient_id']}\n")
            f.write(f"  True Label: {item['true']} | Pred Label: {item['pred']}\n")
            f.write(f"  Confidence: {item['prob']:.4f}\n")
            f.write(f"  Saved to: {item['file']}\n\n")
            
    print("Phase 13.1 complete.")

if __name__ == "__main__":
    main()
