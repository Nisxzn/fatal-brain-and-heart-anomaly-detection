import os
import cv2
import json
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torchvision.models as models
import albumentations as A
from albumentations.pytorch import ToTensorV2
from app.inference.model_loader import UNet
from phase14_5_train_v2 import ImageOnlyClassifier

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_full_backward_hook(self.save_gradient)
        
    def save_activation(self, module, input, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor, target_class=1):
        self.model.eval()
        self.model.zero_grad()
        
        output = self.model(input_tensor)
        prob = torch.softmax(output, dim=1)[0, target_class].item()
        
        target = output[:, target_class]
        target.backward()
        
        gradients = self.gradients.cpu().data.numpy()[0]
        activations = self.activations.cpu().data.numpy()[0]
        
        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        
        for i, w in enumerate(weights):
            cam += w * activations[i]
            
        cam = np.maximum(cam, 0)
        if np.max(cam) > 0:
            cam = cam / np.max(cam)
        cam = cv2.resize(cam, (224, 224))
        return cam, prob

def preprocess_cardiac_roi(img_rgb, unet, device):
    h_orig, w_orig = img_rgb.shape[:2]
    
    seg_transform = A.Compose([
        A.Resize(256, 256),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    
    input_seg = seg_transform(image=img_rgb)['image'].unsqueeze(0).to(device)
    
    with torch.no_grad():
        seg_output = unet(input_seg)
        seg_mask = torch.argmax(seg_output, dim=1).squeeze(0).cpu().numpy()
        
    cardiac_mask = (seg_mask == 1) | (seg_mask == 2)
    cardiac_pixels = np.sum(cardiac_mask)
    total_pixels = 256 * 256
    cardiac_ratio = cardiac_pixels / total_pixels
    
    if cardiac_ratio < 0.005 or cardiac_ratio > 0.80:
        return None, False, None, 0.0
        
    y_indices, x_indices = np.where(cardiac_mask)
    if len(y_indices) == 0 or len(x_indices) == 0:
        return None, False, None, 0.0
        
    ymin, ymax = y_indices.min(), y_indices.max()
    xmin, xmax = x_indices.min(), x_indices.max()
    
    ymin_orig = int(ymin * (h_orig / 256.0))
    ymax_orig = int(ymax * (h_orig / 256.0))
    xmin_orig = int(xmin * (w_orig / 256.0))
    xmax_orig = int(xmax * (w_orig / 256.0))
    
    w_box = xmax_orig - xmin_orig
    h_box = ymax_orig - ymin_orig
    
    pad_w = int(w_box * 0.15)
    pad_h = int(h_box * 0.15)
    
    ymin_orig = max(0, ymin_orig - pad_h)
    ymax_orig = min(h_orig, ymax_orig + pad_h)
    xmin_orig = max(0, xmin_orig - pad_w)
    xmax_orig = min(w_orig, xmax_orig + pad_w)
    
    cropped = img_rgb[ymin_orig:ymax_orig, xmin_orig:xmax_orig]
    if cropped.size == 0:
        return None, False, None, 0.0
        
    c_h, c_w = cropped.shape[:2]
    max_side = max(c_h, c_w)
    padded = np.zeros((max_side, max_side, 3), dtype=np.uint8)
    y_offset = (max_side - c_h) // 2
    x_offset = (max_side - c_w) // 2
    padded[y_offset:y_offset+c_h, x_offset:x_offset+c_w] = cropped
    
    final_roi = cv2.resize(padded, (224, 224))
    
    orig_area = h_orig * w_orig
    crop_area = (ymax_orig - ymin_orig) * (xmax_orig - xmin_orig)
    pct_removed = (1.0 - (crop_area / orig_area)) * 100
    
    bbox = (xmin_orig, ymin_orig, xmax_orig, ymax_orig)
    return final_roi, True, bbox, pct_removed

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load U-Net
    unet = UNet(in_channels=3, num_classes=3, init_features=16).to(device)
    unet.load_state_dict(torch.load('outputs/segmentation/checkpoints/best_unet_model.pth', map_location=device))
    unet.eval()
    
    # Load Phase 10-A Classifier
    clf_10a = ImageOnlyClassifier().to(device)
    ckpt_10a = torch.load('outputs/heart_classification_expanded/final/heart_image_classifier_final.pth', map_location=device)
    if 'model_state_dict' in ckpt_10a:
        clf_10a.load_state_dict(ckpt_10a['model_state_dict'])
    else:
        clf_10a.load_state_dict(ckpt_10a)
    clf_10a.eval()
    grad_cam_10a = GradCAM(clf_10a, clf_10a.backbone.features[-1])
    
    # Load Phase 14.5 V2 Classifier
    clf_v2 = ImageOnlyClassifier().to(device)
    ckpt_v2 = torch.load('outputs/heart_classification_expanded/phase14_5_roi_v2/B_weighted/best_model.pth', map_location=device)
    clf_v2.load_state_dict(ckpt_v2['model_state_dict'])
    clf_v2.eval()
    grad_cam_v2 = GradCAM(clf_v2, clf_v2.backbone.features[-1])
    
    clf_transform = A.Compose([
        A.Resize(224, 224),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ])
    
    images_to_test = {
        "1_FP_Normal": "datasets/Processed/expanded_v1/preprocessed/cardium/test/3_aedxf00925rrfgkl0.png",
        "2_FN_VSD_Like": "datasets/Processed/expanded_v1/preprocessed/cardium/test/1_aedxf00014rrfgkl0.png", 
        "3_FN_ToF": "datasets/Processed/preprocessed/fecho4d/images/val/Patient051_slice001time025.png",
        "4_TP_Correct_CHD": "datasets/Processed/expanded_v1/preprocessed/cardium/test/7_aedxf00029rrfgkl0.png",
        "5_TN_Correct_Healthy": "datasets/Processed/expanded_v1/preprocessed/cardium/test/24_aedxf00925rrfgkl0.png"
    }
    
    out_dir = 'outputs/heart_classification_expanded/phase14_5_roi_v2/gradcam_eval'
    os.makedirs(out_dir, exist_ok=True)
    
    results = []
    
    for label, path in images_to_test.items():
        if not os.path.exists(path):
            continue
            
        print(f"Processing {label}...")
        img_bgr = cv2.imread(path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # 10-A Full frame
        img_orig_resized = cv2.resize(img_rgb, (224, 224))
        input_orig = clf_transform(image=img_orig_resized)["image"].unsqueeze(0).to(device)
        input_orig.requires_grad = True
        cam_10a, prob_10a = grad_cam_10a.generate(input_orig, target_class=1)
        
        # V2 ROI crop
        roi_img, is_valid, bbox, pct_removed = preprocess_cardiac_roi(img_rgb, unet, device)
        if is_valid:
            input_v2 = clf_transform(image=roi_img)["image"].unsqueeze(0).to(device)
            input_v2.requires_grad = True
            cam_v2, prob_v2 = grad_cam_v2.generate(input_v2, target_class=1)
        else:
            roi_img = img_orig_resized.copy()
            cam_v2, prob_v2 = cam_10a, prob_10a
            
        # Visualization
        fig, axs = plt.subplots(1, 4, figsize=(20, 5))
        axs[0].imshow(img_orig_resized)
        axs[0].set_title(f"Original Full Frame")
        
        cam_10a_hm = cv2.applyColorMap(np.uint8(255 * cam_10a), cv2.COLORMAP_JET)
        cam_10a_hm = cv2.cvtColor(cam_10a_hm, cv2.COLOR_BGR2RGB)
        axs[1].imshow(cv2.addWeighted(img_orig_resized, 0.5, cam_10a_hm, 0.5, 0))
        axs[1].set_title(f"Phase 10-A (Prob CHD: {prob_10a:.4f})")
        
        axs[2].imshow(roi_img)
        axs[2].set_title(f"Cardiac ROI Crop ({pct_removed:.1f}% cut)")
        
        cam_v2_hm = cv2.applyColorMap(np.uint8(255 * cam_v2), cv2.COLORMAP_JET)
        cam_v2_hm = cv2.cvtColor(cam_v2_hm, cv2.COLOR_BGR2RGB)
        axs[3].imshow(cv2.addWeighted(roi_img, 0.5, cam_v2_hm, 0.5, 0))
        axs[3].set_title(f"Phase 14.5 V2 (Prob CHD: {prob_v2:.4f})")
        
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{label}_10a_vs_v2.png"))
        plt.close()
        
        results.append({
            "Case": label,
            "10A_Prob": prob_10a,
            "10A_Pred": "CHD" if prob_10a >= 0.5 else "Healthy",
            "V2_Prob": prob_v2,
            "V2_Pred": "CHD" if prob_v2 >= 0.5 else "Healthy",
            "ROI_Valid": is_valid
        })
        
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(out_dir, "gradcam_comparison_summary.csv"), index=False)
    print("\nGradCAM Comparison Results:")
    print(df.to_string())

if __name__ == "__main__":
    main()
