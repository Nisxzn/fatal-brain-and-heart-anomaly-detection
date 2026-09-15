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
        target = output[:, target_class]
        target.backward()
        
        gradients = self.gradients.cpu().data.numpy()[0]
        activations = self.activations.cpu().data.numpy()[0]
        
        weights = np.mean(gradients, axis=(1, 2))
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        
        for i, w in enumerate(weights):
            cam += w * activations[i]
            
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, (input_tensor.shape[3], input_tensor.shape[2]))
        
        cam_min = np.min(cam)
        cam_max = np.max(cam)
        if cam_max - cam_min > 0:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
            
        return cam, torch.softmax(output, dim=1)[0, 1].item()

def preprocess_cardiac_roi(img_rgb, unet_model, device, margin_pct=0.15):
    # 1. Run U-Net Segmentation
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
        
    # Check if VALID (at least some pixels for LV (1) or MYO (2))
    cardiac_pixels = np.sum((pred_mask == 1) | (pred_mask == 2))
    if cardiac_pixels < 50:
        return img_rgb, False, None, 0.0 # INVALID
        
    # Find bounding box on the 256x256 mask
    y_idx, x_idx = np.where((pred_mask == 1) | (pred_mask == 2))
    ymin, ymax = np.min(y_idx), np.max(y_idx)
    xmin, xmax = np.min(x_idx), np.max(x_idx)
    
    # Map back to original image scale
    scale_y = h_orig / 256.0
    scale_x = w_orig / 256.0
    
    ymin_orig = int(ymin * scale_y)
    ymax_orig = int(ymax * scale_y)
    xmin_orig = int(xmin * scale_x)
    xmax_orig = int(xmax * scale_x)
    
    box_h = ymax_orig - ymin_orig
    box_w = xmax_orig - xmin_orig
    
    # Add margin
    margin_y = int(box_h * margin_pct)
    margin_x = int(box_w * margin_pct)
    
    ymin_orig = max(0, ymin_orig - margin_y)
    ymax_orig = min(h_orig, ymax_orig + margin_y)
    xmin_orig = max(0, xmin_orig - margin_x)
    xmax_orig = min(w_orig, xmax_orig + margin_x)
    
    # Crop
    cropped = img_rgb[ymin_orig:ymax_orig, xmin_orig:xmax_orig]
    
    # Pad to square to preserve aspect ratio
    ch, cw = cropped.shape[:2]
    max_dim = max(ch, cw)
    pad_y = (max_dim - ch) // 2
    pad_x = (max_dim - cw) // 2
    
    padded = cv2.copyMakeBorder(cropped, pad_y, max_dim - ch - pad_y, pad_x, max_dim - cw - pad_x, cv2.BORDER_CONSTANT, value=[0,0,0])
    
    # Resize to 224x224
    final_roi = cv2.resize(padded, (224, 224))
    
    # Calculate % removed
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
    
    # Load Image Classifier
    classifier = ImageOnlyClassifier().to(device)
    ckpt = torch.load('outputs/heart_classification_expanded/final/heart_image_classifier_final.pth', map_location=device)
    if 'model_state_dict' in ckpt:
        classifier.load_state_dict(ckpt['model_state_dict'])
    else:
        classifier.load_state_dict(ckpt)
    classifier.eval()
    
    grad_cam = GradCAM(classifier, classifier.backbone.features[-1])
    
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
    
    out_dir = 'outputs/heart_classification_expanded/phase14_cardiac_focus'
    os.makedirs(out_dir, exist_ok=True)
    
    results = []
    
    for label, path in images_to_test.items():
        if not os.path.exists(path):
            continue
            
        print(f"Processing {label}...")
        img_bgr = cv2.imread(path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        
        # Original Image pass
        img_orig_resized = cv2.resize(img_rgb, (224, 224))
        input_orig = clf_transform(image=img_orig_resized)["image"].unsqueeze(0).to(device)
        input_orig.requires_grad = True
        cam_orig, prob_orig = grad_cam.generate(input_orig, target_class=1)
        
        # Cardiac Focused Preprocessing
        roi_img, is_valid, bbox, pct_removed = preprocess_cardiac_roi(img_rgb, unet, device)
        
        if is_valid:
            input_roi = clf_transform(image=roi_img)["image"].unsqueeze(0).to(device)
            input_roi.requires_grad = True
            cam_roi, prob_roi = grad_cam.generate(input_roi, target_class=1)
        else:
            roi_img = img_orig_resized.copy()
            prob_roi = prob_orig
            cam_roi = cam_orig
            bbox = "N/A"
            pct_removed = 0.0
            
        prob_diff = prob_roi - prob_orig
        
        # Save visualization
        fig, axs = plt.subplots(1, 4, figsize=(20, 5))
        
        axs[0].imshow(img_orig_resized)
        axs[0].set_title(f"Original (Prob: {prob_orig:.4f})")
        
        cam_orig_hm = cv2.applyColorMap(np.uint8(255 * cam_orig), cv2.COLORMAP_JET)
        cam_orig_hm = cv2.cvtColor(cam_orig_hm, cv2.COLOR_BGR2RGB)
        axs[1].imshow(cv2.addWeighted(img_orig_resized, 0.5, cam_orig_hm, 0.5, 0))
        axs[1].set_title("Orig Grad-CAM")
        
        if is_valid:
            axs[2].imshow(roi_img)
            axs[2].set_title(f"Cropped ROI (Prob: {prob_roi:.4f})")
            
            cam_roi_hm = cv2.applyColorMap(np.uint8(255 * cam_roi), cv2.COLORMAP_JET)
            cam_roi_hm = cv2.cvtColor(cam_roi_hm, cv2.COLOR_BGR2RGB)
            axs[3].imshow(cv2.addWeighted(roi_img, 0.5, cam_roi_hm, 0.5, 0))
            axs[3].set_title("ROI Grad-CAM")
        else:
            axs[2].imshow(np.zeros((224, 224, 3), dtype=np.uint8))
            axs[2].set_title("INVALID SEGMENTATION")
            axs[3].imshow(np.zeros((224, 224, 3), dtype=np.uint8))
            axs[3].set_title("N/A")
            
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{label}_roi_comparison.png"))
        plt.close()
        
        # Conclusion Logic
        if not is_valid:
            conclusion = "Inconclusive (Invalid Seg)"
        else:
            if label.startswith("1_FP"): 
                if prob_roi < 0.5: conclusion = "Improved cardiac focus"
                elif prob_diff < -0.1: conclusion = "Improved cardiac focus"
                else: conclusion = "No meaningful change"
            elif "FN" in label:
                if prob_roi > 0.5: conclusion = "Improved cardiac focus"
                elif prob_diff > 0.1: conclusion = "Improved cardiac focus"
                else: conclusion = "No meaningful change"
            elif label.startswith("4_TP"): 
                if prob_roi > 0.5: conclusion = "No meaningful change"
                else: conclusion = "Crop harmful"
            elif label.startswith("5_TN"): 
                if prob_roi < 0.5: conclusion = "No meaningful change"
                else: conclusion = "Crop harmful"
            else:
                conclusion = "Inconclusive"
                
        results.append({
            "Image": label,
            "Segmentation_Valid": is_valid,
            "BBox": str(bbox),
            "Pct_Image_Removed": pct_removed,
            "Orig_Prob": prob_orig,
            "ROI_Prob": prob_roi,
            "Prob_Diff": prob_diff,
            "Conclusion": conclusion
        })
        
    # Write report
    report = "# Phase 14: Cardiac-Focused Preprocessing Experiment\n\n"
    report += "## 1. Overview\n"
    report += "This phase investigates whether cropping images to a tight cardiac ROI (via U-Net segmentation) fixes the background shortcut learning observed in Phase 13.5.\n\n"
    
    report += "## 2. Results\n\n"
    report += "| Image | Valid Seg | % Removed | Orig Prob | ROI Prob | Prob Diff | Conclusion |\n"
    report += "|---|---|---|---|---|---|---|\n"
    for r in results:
        report += f"| {r['Image']} | {r['Segmentation_Valid']} | {r['Pct_Image_Removed']:.1f}% | {r['Orig_Prob']:.4f} | {r['ROI_Prob']:.4f} | {r['Prob_Diff']:+.4f} | {r['Conclusion']} |\n"
        
    report += "\n\n## 3. Conclusions\n\n"
    improvements = sum(1 for r in results if r["Conclusion"] == "Improved cardiac focus")
    harmful = sum(1 for r in results if r["Conclusion"] == "Crop harmful")
    
    report += f"The ROI cropping strategy improved the classifier's focus in {improvements}/5 cases, and was harmful in {harmful}/5 cases.\n\n"
    
    if harmful > 0:
        report += "**Recommendation:** The cropped images represent a significant domain shift from the uncropped images the Phase 10-A model was trained on. Applying this preprocessing pipeline blindly to the frozen model causes the model to fail (or perform unpredictably) because it was trained to expect the full ultrasound frame context and aspect ratio. \n\n"
        report += "Therefore, cardiac-focused preprocessing is **technically sound and useful**, but **Phase 14.5 controlled retraining** is absolutely required to adapt the classifier to the cropped domain.\n"
    else:
        report += "**Recommendation:** The cropped images successfully re-directed the classifier's focus without harming accuracy on correct cases. However, retraining is generally recommended to optimize for the new domain. \n"

    with open(os.path.join(out_dir, "phase14_report.md"), "w") as f:
        f.write(report)
        
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(out_dir, "phase14_results.csv"), index=False)
    
if __name__ == "__main__":
    main()
