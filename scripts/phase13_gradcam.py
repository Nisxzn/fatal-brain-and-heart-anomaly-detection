import os
import sys
import cv2
import json
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from phase7_fecho4d_classification import ImageOnlyClassifier, ROIGuidedClassifier
from phase8_video_analysis import VideoClassifier
from phase9_brain_plane_classification import DualHeadFetalPlaneModel
from phase10_brain_abnormality_classification import DualHeadBrainModel

BASE_DIR = os.getcwd()
OUT_DIR = os.path.join(BASE_DIR, 'outputs', 'explainability')
for d in ['heart_image', 'heart_video', 'brain_plane', 'brain_abnormality', 'figures', 'reports']:
    os.makedirs(os.path.join(OUT_DIR, d), exist_ok=True)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_SIZE = 224

class GradCAM:
    def __init__(self, model, target_layer, is_video=False):
        self.model = model
        self.target_layer = target_layer
        self.is_video = is_video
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

    def generate(self, x, class_idx=None, head_idx=0):
        self.model.eval()
        self.model.zero_grad()
        
        logits = self.model(x)
        
        if isinstance(logits, tuple):
            logits = logits[head_idx]
            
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
            
        prob = torch.sigmoid(logits)[0, 0].item() if logits.shape[1]==1 else F.softmax(logits, dim=1)[0, class_idx].item()
        
        return cams, class_idx, prob, logits

def overlay_cam(img_np, cam, alpha=0.5):
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(img_np, 1 - alpha, heatmap, alpha, 0)
    return overlay, heatmap

def load_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    
    img_float = img_resized.astype(np.float32) / 255.0
    img_norm = (img_float - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).float()
    
    return img_resized, tensor

def save_gradcam_figure(original, heatmap, overlay, title, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(original)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    axes[1].imshow(heatmap)
    axes[1].set_title('Grad-CAM Heatmap')
    axes[1].axis('off')
    
    axes[2].imshow(overlay)
    axes[2].set_title('Overlay')
    axes[2].axis('off')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    report_data = {
        'phase7_heart_image': [],
        'phase8_heart_video': [],
        'phase9_brain_plane': [],
        'phase10_brain_abnormality': []
    }
    
    # ---------------------------------------------------------
    # 1. Phase 7: Heart Image
    # ---------------------------------------------------------
    print("\n--- Running Phase 7 Grad-CAM ---")
    p7_ckpt = os.path.join(BASE_DIR, 'outputs', 'heart_classification', 'checkpoints', 'ImageOnly_best.pth')
    if os.path.exists(p7_ckpt):
        model7 = ImageOnlyClassifier().to(device)
        ckpt = torch.load(p7_ckpt, map_location=device)
        model7.load_state_dict(ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt)
        model7.eval()
        
        target_layer = model7.backbone.features[-1]
        gradcam7 = GradCAM(model7, target_layer)
        
        p7_preds_path = os.path.join(BASE_DIR, 'outputs', 'heart_classification', 'metrics', 'ImageOnly_patient_predictions.csv')
        if os.path.exists(p7_preds_path):
            df7 = pd.read_csv(p7_preds_path)
            
            samples = {
                'Correct_Healthy': df7[(df7['true_label'] == 0) & (df7['predicted_label'] == 0)].head(1),
                'Correct_CHD': df7[(df7['true_label'] == 1) & (df7['predicted_label'] == 1)].head(1),
                'False_Positive': df7[(df7['true_label'] == 0) & (df7['predicted_label'] == 1)].head(1),
                'False_Negative': df7[(df7['true_label'] == 1) & (df7['predicted_label'] == 0)].head(1)
            }
            
            full_df_path = os.path.join(BASE_DIR, 'datasets', 'Processed', 'preprocessed', 'fecho4d', 'test_manifest.csv')
            if os.path.exists(full_df_path):
                full_df = pd.read_csv(full_df_path)
                
                for label_name, df_subset in samples.items():
                    if len(df_subset) == 0: continue
                    pid = df_subset.iloc[0]['patient_id']
                    
                    try:
                        img_path_rel = full_df[full_df['patient_id'] == pid].iloc[0]['image_path']
                        img_path = os.path.join(BASE_DIR, 'datasets', 'Processed', 'preprocessed', img_path_rel)
                        
                        if os.path.exists(img_path):
                            orig_img, tensor = load_image(img_path)
                            tensor = tensor.to(device)
                            
                            cams, pred_idx, prob, _ = gradcam7.generate(tensor, class_idx=1)
                            overlay, heatmap = overlay_cam(orig_img, cams[0])
                            
                            out_file = os.path.join(OUT_DIR, 'heart_image', f'Phase7_{label_name}_{pid}.png')
                            title = f"Phase 7: {label_name} (Patient {pid})\nPredicted CHD Prob: {prob:.4f}"
                            save_gradcam_figure(orig_img, heatmap, overlay, title, out_file)
                            
                            report_data['phase7_heart_image'].append({
                                'sample_type': label_name,
                                'patient_id': pid,
                                'predicted_prob_chd': prob,
                                'output_file': out_file
                            })
                    except Exception as e:
                        print(f"Error processing Phase 7 {label_name} ({pid}): {e}")
        gradcam7.remove_hooks()
    else:
        print(f"Phase 7 checkpoint not found at {p7_ckpt}")

    # ---------------------------------------------------------
    # 2. Phase 8: Heart Video
    # ---------------------------------------------------------
    print("\n--- Running Phase 8 Grad-CAM ---")
    p8_ckpt = os.path.join(BASE_DIR, 'outputs', 'video_analysis', 'checkpoints', 'best_video_model.pth')
    if os.path.exists(p8_ckpt):
        model8 = VideoClassifier(num_classes=2).to(device)
        ckpt = torch.load(p8_ckpt, map_location=device)
        model8.load_state_dict(ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt)
        model8.eval()
        
        target_layer = model8.backbone.features[-1]
        gradcam8 = GradCAM(model8, target_layer, is_video=True)
        
        p8_preds_path = os.path.join(BASE_DIR, 'outputs', 'video_analysis', 'metrics', 'video_test_metrics.json')
        if os.path.exists(p8_preds_path):
            with open(p8_preds_path, 'r') as f:
                p8_metrics = json.load(f)
            
            pt_df = pd.DataFrame(p8_metrics.get('patient_level_predictions', []))
            if not pt_df.empty:
                samples = {
                    'Correct_Healthy': pt_df[(pt_df['true_label'] == 0) & (pt_df['predicted_label'] == 0)].head(1),
                    'Correct_CHD': pt_df[(pt_df['true_label'] == 1) & (pt_df['predicted_label'] == 1)].head(1),
                    'False_Positive': pt_df[(pt_df['true_label'] == 0) & (pt_df['predicted_label'] == 1)].head(1),
                    'False_Negative': pt_df[(pt_df['true_label'] == 1) & (pt_df['predicted_label'] == 0)].head(1)
                }
                
                temp_dict_path = os.path.join(BASE_DIR, 'outputs', 'video_analysis', 'temporal_data_dict.json')
                if os.path.exists(temp_dict_path):
                    with open(temp_dict_path, 'r') as f:
                        temp_dict = json.load(f)
                        
                    for label_name, df_subset in samples.items():
                        if len(df_subset) == 0: continue
                        pid = df_subset.iloc[0]['patient_id']
                        
                        if pid in temp_dict:
                            try:
                                seq = temp_dict[pid]
                                vid_id = list(seq.keys())[0]
                                frames = seq[vid_id]['frames']
                                
                                step = max(1, len(frames) // 5)
                                sel_frames = frames[::step][:5]
                                
                                tensors = []
                                orig_imgs = []
                                for frame_rel_path in sel_frames:
                                    img_path = os.path.join(BASE_DIR, 'datasets', 'Processed', 'preprocessed', frame_rel_path)
                                    if os.path.exists(img_path):
                                        orig, t = load_image(img_path)
                                        orig_imgs.append(orig)
                                        tensors.append(t.squeeze(0))
                                        
                                if tensors:
                                    video_tensor = torch.stack(tensors, dim=1).unsqueeze(0).to(device)
                                    cams, pred_idx, prob, _ = gradcam8.generate(video_tensor, class_idx=1)
                                    
                                    fig, axes = plt.subplots(2, len(tensors), figsize=(15, 6))
                                    if len(tensors) == 1: axes = [axes]
                                    
                                    for i in range(len(tensors)):
                                        overlay, heatmap = overlay_cam(orig_imgs[i], cams[i])
                                        ax_top = axes[0][i] if len(tensors) > 1 else axes[0]
                                        ax_bot = axes[1][i] if len(tensors) > 1 else axes[1]
                                        
                                        ax_top.imshow(orig_imgs[i])
                                        ax_top.axis('off')
                                        ax_top.set_title(f"Frame {i+1}")
                                        
                                        ax_bot.imshow(overlay)
                                        ax_bot.axis('off')
                                    
                                    plt.suptitle(f"Phase 8: {label_name} (Patient {pid})\nPredicted CHD Prob: {prob:.4f}", fontsize=14, fontweight='bold')
                                    plt.tight_layout()
                                    out_file = os.path.join(OUT_DIR, 'heart_video', f'Phase8_{label_name}_{pid}.png')
                                    plt.savefig(out_file, dpi=150)
                                    plt.close()
                                    
                                    report_data['phase8_heart_video'].append({
                                        'sample_type': label_name,
                                        'patient_id': pid,
                                        'predicted_prob_chd': prob,
                                        'output_file': out_file
                                    })
                            except Exception as e:
                                print(f"Error processing Phase 8 {label_name} ({pid}): {e}")
        gradcam8.remove_hooks()
    else:
        print(f"Phase 8 checkpoint not found at {p8_ckpt}")

    # ---------------------------------------------------------
    # 3. Phase 9: Brain Plane
    # ---------------------------------------------------------
    print("\n--- Running Phase 9 Grad-CAM ---")
    p9_ckpt = os.path.join(BASE_DIR, 'outputs', 'brain_plane_classification', 'checkpoints', 'best_model.pth')
    if os.path.exists(p9_ckpt):
        model9 = DualHeadFetalPlaneModel().to(device)
        ckpt = torch.load(p9_ckpt, map_location=device)
        model9.load_state_dict(ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt)
        model9.eval()
        
        target_layer = model9.backbone.features[-1]
        gradcam9 = GradCAM(model9, target_layer)
        
        p9_df_path = os.path.join(BASE_DIR, 'datasets', 'Processed', 'preprocessed', 'fetal_planes', 'test_manifest.csv')
        if os.path.exists(p9_df_path):
            df9 = pd.read_csv(p9_df_path)
            PLANE_CLASSES = ["Transventricular", "Transthalamic", "Transcerebellar", "Coronal", "Sagittal", "Other"]
            
            for pt in ['Transventricular', 'Transthalamic', 'Transcerebellar', 'Other']:
                sub_df = df9[df9['plane'] == pt]
                if sub_df.empty: continue
                
                try:
                    img_path_rel = sub_df.iloc[0]['image_path']
                    img_path = os.path.join(BASE_DIR, 'datasets', 'Processed', 'preprocessed', img_path_rel)
                    
                    if os.path.exists(img_path):
                        orig_img, tensor = load_image(img_path)
                        tensor = tensor.to(device)
                        
                        cams, pred_idx, prob, _ = gradcam9.generate(tensor, head_idx=0)
                        overlay, heatmap = overlay_cam(orig_img, cams[0])
                        
                        pred_label = PLANE_CLASSES[pred_idx] if pred_idx < len(PLANE_CLASSES) else str(pred_idx)
                        
                        out_file = os.path.join(OUT_DIR, 'brain_plane', f'Phase9_Plane_{pt}.png')
                        title = f"Phase 9: Brain Plane ({pt})\nPredicted: {pred_label} (Prob: {prob:.4f})"
                        save_gradcam_figure(orig_img, heatmap, overlay, title, out_file)
                        
                        report_data['phase9_brain_plane'].append({
                            'sample_type': pt,
                            'predicted_plane': pred_label,
                            'predicted_prob': prob,
                            'output_file': out_file
                        })
                except Exception as e:
                    print(f"Error processing Phase 9 {pt}: {e}")
        gradcam9.remove_hooks()
    else:
        print(f"Phase 9 checkpoint not found at {p9_ckpt}")

    # ---------------------------------------------------------
    # 4. Phase 10: Brain Abnormality
    # ---------------------------------------------------------
    print("\n--- Running Phase 10 Grad-CAM ---")
    p10_ckpt = os.path.join(BASE_DIR, 'outputs', 'phase10_brain_abnormality', 'checkpoints', 'best_model.pth')
    if os.path.exists(p10_ckpt):
        model10 = DualHeadBrainModel().to(device)
        ckpt = torch.load(p10_ckpt, map_location=device)
        model10.load_state_dict(ckpt['model_state_dict'] if 'model_state_dict' in ckpt else ckpt)
        model10.eval()
        
        target_layer = model10.backbone.features[-1]
        gradcam10 = GradCAM(model10, target_layer)
        
        p10_df_path = os.path.join(BASE_DIR, 'datasets', 'Processed', 'preprocessed', 'brain_abnormalities', 'test_manifest.csv')
        if os.path.exists(p10_df_path):
            df10 = pd.read_csv(p10_df_path)
            labels = {
                'Normal': df10[df10['binary_label'] == 0].head(1),
                'Abnormal': df10[df10['binary_label'] == 1].head(1)
            }
            
            for lbl, sub_df in labels.items():
                if sub_df.empty: continue
                try:
                    img_path_rel = sub_df.iloc[0]['image_path']
                    img_path = os.path.join(BASE_DIR, 'datasets', 'Processed', 'preprocessed', img_path_rel)
                    
                    if os.path.exists(img_path):
                        orig_img, tensor = load_image(img_path)
                        tensor = tensor.to(device)
                        
                        cams, pred_idx, prob, _ = gradcam10.generate(tensor, head_idx=0, class_idx=1) 
                        
                        overlay, heatmap = overlay_cam(orig_img, cams[0])
                        
                        out_file = os.path.join(OUT_DIR, 'brain_abnormality', f'Phase10_{lbl}.png')
                        title = f"Phase 10: {lbl}\nPredicted Abnormal Prob: {prob:.4f}"
                        save_gradcam_figure(orig_img, heatmap, overlay, title, out_file)
                        
                        report_data['phase10_brain_abnormality'].append({
                            'sample_type': lbl,
                            'predicted_prob_abnormal': prob,
                            'output_file': out_file
                        })
                except Exception as e:
                    print(f"Error processing Phase 10 {lbl}: {e}")
        gradcam10.remove_hooks()
    else:
        print(f"Phase 10 checkpoint not found at {p10_ckpt}")

    # ---------------------------------------------------------
    # Save Report
    # ---------------------------------------------------------
    report_json_path = os.path.join(OUT_DIR, 'reports', 'phase13_gradcam_report.json')
    with open(report_json_path, 'w') as f:
        json.dump(report_data, f, indent=4)
        
    report_txt_path = os.path.join(OUT_DIR, 'reports', 'phase13_gradcam_report.txt')
    with open(report_txt_path, 'w') as f:
        f.write("===============================================================\n")
        f.write("PHASE 13: GRAD-CAM EXPLAINABILITY REPORT\n")
        f.write("===============================================================\n\n")
        
        f.write("SCIENTIFIC NOTE & LIMITATIONS:\n")
        f.write("The models evaluated in this phase are exploratory proof-of-concept models.\n")
        f.write("Due to the limited dataset size (e.g., 5 annotated CHD cases in FeEcho4D),\n")
        f.write("these models and their explainability visualizations (Grad-CAM) should not\n")
        f.write("be interpreted as clinically validated tools. The highlighted regions\n")
        f.write("indicate features the model uses for classification, which may include\n")
        f.write("confounding features rather than genuine anatomical markers of disease.\n\n")
        
        for phase, items in report_data.items():
            f.write(f"\n[{phase.upper()}]\n")
            f.write("-" * 50 + "\n")
            for item in items:
                f.write(f"Sample: {item.get('sample_type', 'N/A')}\n")
                if 'patient_id' in item:
                    f.write(f"  Patient ID: {item['patient_id']}\n")
                if 'predicted_prob_chd' in item:
                    f.write(f"  Pred Prob CHD: {item['predicted_prob_chd']:.4f}\n")
                if 'predicted_plane' in item:
                    f.write(f"  Pred Plane: {item['predicted_plane']} (Prob: {item['predicted_prob']:.4f})\n")
                if 'predicted_prob_abnormal' in item:
                    f.write(f"  Pred Prob Abnormal: {item['predicted_prob_abnormal']:.4f}\n")
                f.write(f"  Saved to: {item['output_file']}\n\n")
                
    print(f"\nPhase 13 complete. Reports saved to {OUT_DIR}/reports/")

if __name__ == "__main__":
    main()
