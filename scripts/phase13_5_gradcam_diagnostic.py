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
        
        # normalize
        cam_min = np.min(cam)
        cam_max = np.max(cam)
        if cam_max - cam_min > 0:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
            
        return cam, torch.softmax(output, dim=1)[0, 1].item()

def detect_background(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    # Detect near-black
    _, thresh = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY_INV)
    h, w = gray.shape
    
    bg_mask = np.zeros((h, w), np.uint8)
    
    corners = [(0,0), (0,w-1), (h-1,0), (h-1,w-1), (h//2, 0), (h//2, w-1), (0, w//2), (h-1, w//2)]
    for pt in corners:
        if thresh[pt[0], pt[1]] == 255:
            temp_mask = np.zeros((h+2, w+2), np.uint8)
            cv2.floodFill(thresh.copy(), temp_mask, (pt[1], pt[0]), 255)
            bg_mask = cv2.bitwise_or(bg_mask, temp_mask[1:-1, 1:-1])
            
    # Clean up
    kernel = np.ones((5,5), np.uint8)
    bg_mask = cv2.morphologyEx(bg_mask, cv2.MORPH_CLOSE, kernel)
    return bg_mask

def occlusion_test(model, img_rgb, transform, device, patch_size=32, stride=16):
    h, w = img_rgb.shape[:2]
    heatmap = np.zeros((h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)
    
    input_t = transform(image=img_rgb)["image"].unsqueeze(0).to(device)
    with torch.no_grad():
        base_prob = torch.softmax(model(input_t), dim=1)[0, 1].item()
        
    for y in range(0, h - patch_size + 1, stride):
        for x in range(0, w - patch_size + 1, stride):
            occ_img = img_rgb.copy()
            occ_img[y:y+patch_size, x:x+patch_size] = (128, 128, 128)
            
            inp = transform(image=occ_img)["image"].unsqueeze(0).to(device)
            with torch.no_grad():
                prob = torch.softmax(model(inp), dim=1)[0, 1].item()
                
            diff = base_prob - prob 
            heatmap[y:y+patch_size, x:x+patch_size] += diff
            counts[y:y+patch_size, x:x+patch_size] += 1
            
    counts[counts == 0] = 1
    heatmap = heatmap / counts
    return heatmap, base_prob

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = ImageOnlyClassifier().to(device)
    
    ckpt_path = 'outputs/heart_classification_expanded/final/heart_image_classifier_final.pth'
    checkpoint = torch.load(ckpt_path, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    
    grad_cam = GradCAM(model, model.backbone.features[-1])
    
    transform = A.Compose([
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
    
    out_dir = 'outputs/heart_classification_expanded/diagnostics/phase13_5_gradcam_background'
    os.makedirs(out_dir, exist_ok=True)
    
    results = []
    
    for label, path in images_to_test.items():
        if not os.path.exists(path):
            print(f"Skipping {label}, path not found: {path}")
            continue
            
        print(f"Processing {label}...")
        img_bgr = cv2.imread(path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (224, 224))
        
        # 1. ORIGINAL
        input_t = transform(image=img_resized)["image"].unsqueeze(0).to(device)
        input_t.requires_grad = True
        cam_orig, prob_orig = grad_cam.generate(input_t, target_class=1)
        
        # 2. BACKGROUND MASK
        bg_mask = detect_background(img_resized)
        img_bg_masked = img_resized.copy()
        img_bg_masked[bg_mask > 0] = (128, 128, 128)
        
        input_bg = transform(image=img_bg_masked)["image"].unsqueeze(0).to(device)
        input_bg.requires_grad = True
        cam_bg, prob_bg = grad_cam.generate(input_bg, target_class=1)
        
        # 3. BORDER MASK
        border_size = int(224 * 0.05) # 5%
        img_border_masked = img_resized.copy()
        img_border_masked[:border_size, :] = (128,128,128)
        img_border_masked[-border_size:, :] = (128,128,128)
        img_border_masked[:, :border_size] = (128,128,128)
        img_border_masked[:, -border_size:] = (128,128,128)
        
        border_mask = np.zeros((224, 224), np.uint8)
        border_mask[:border_size, :] = 255
        border_mask[-border_size:, :] = 255
        border_mask[:, :border_size] = 255
        border_mask[:, -border_size:] = 255
        
        input_border = transform(image=img_border_masked)["image"].unsqueeze(0).to(device)
        with torch.no_grad():
            prob_border = torch.softmax(model(input_border), dim=1)[0, 1].item()
            
        # 4. OCCLUSION TEST
        occ_heatmap, _ = occlusion_test(model, img_resized, transform, device)
        
        # 5. GRAD-CAM OVERLAP
        cam_in_bg = np.sum(cam_orig[bg_mask > 0])
        cam_in_content = np.sum(cam_orig[bg_mask == 0])
        total_cam = cam_in_bg + cam_in_content + 1e-8
        
        bg_overlap_pct = (cam_in_bg / total_cam) * 100
        content_overlap_pct = (cam_in_content / total_cam) * 100
        
        cam_in_border = np.sum(cam_orig[border_mask > 0])
        border_overlap_pct = (cam_in_border / total_cam) * 100
        
        # Save plots
        fig, axs = plt.subplots(2, 3, figsize=(15, 10))
        axs[0,0].imshow(img_resized)
        axs[0,0].set_title(f"Original (Prob: {prob_orig:.3f})")
        
        cam_heatmap = cv2.applyColorMap(np.uint8(255 * cam_orig), cv2.COLORMAP_JET)
        cam_heatmap = cv2.cvtColor(cam_heatmap, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(img_resized, 0.5, cam_heatmap, 0.5, 0)
        axs[0,1].imshow(overlay)
        axs[0,1].set_title(f"Orig Grad-CAM")
        
        axs[0,2].imshow(bg_mask, cmap='gray')
        axs[0,2].set_title(f"BG Mask ({bg_overlap_pct:.1f}% CAM Overlap)")
        
        axs[1,0].imshow(img_bg_masked)
        axs[1,0].set_title(f"BG Masked (Prob: {prob_bg:.3f})")
        
        axs[1,1].imshow(img_border_masked)
        axs[1,1].set_title(f"Border Masked (Prob: {prob_border:.3f})")
        
        # Normalize occlusion heatmap for display
        occ_heatmap_norm = occ_heatmap - np.min(occ_heatmap)
        if np.max(occ_heatmap_norm) > 0:
            occ_heatmap_norm = occ_heatmap_norm / np.max(occ_heatmap_norm)
        occ_colored = cv2.applyColorMap(np.uint8(255 * occ_heatmap_norm), cv2.COLORMAP_JET)
        occ_colored = cv2.cvtColor(occ_colored, cv2.COLOR_BGR2RGB)
        axs[1,2].imshow(cv2.addWeighted(img_resized, 0.5, occ_colored, 0.5, 0))
        axs[1,2].set_title(f"Occlusion Heatmap")
        
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{label}_analysis.png"))
        plt.close()
        
        prob_change_bg = prob_bg - prob_orig
        prob_change_border = prob_border - prob_orig
        
        conclusion = "Inconclusive"
        if bg_overlap_pct > 30 and (abs(prob_change_bg) > 0.1 or abs(prob_change_border) > 0.1):
            conclusion = "Evidence of background shortcut"
        elif content_overlap_pct > 70 and abs(prob_change_bg) < 0.05:
            conclusion = "Evidence of cardiac/content focus"
            
        results.append({
            "Image": label,
            "Original_Prob_CHD": prob_orig,
            "BG_Masked_Prob_CHD": prob_bg,
            "Border_Masked_Prob_CHD": prob_border,
            "Prob_Change_BG": prob_change_bg,
            "Prob_Change_Border": prob_change_border,
            "GradCAM_BG_Overlap_%": bg_overlap_pct,
            "GradCAM_Content_Overlap_%": content_overlap_pct,
            "GradCAM_Border_Overlap_%": border_overlap_pct,
            "Conclusion": conclusion
        })
        
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(out_dir, "phase13_5_results.csv"), index=False)
    
    report = "# Phase 13.5: Grad-CAM & Background Shortcut Diagnostic Report\n\n"
    report += "## 1. Overview\n"
    report += "This diagnostic assesses whether the Phase 10-A unweighted heart image classifier relies on image background or borders to make predictions, rather than cardiac anatomy.\n\n"
    report += "## 2. Results\n\n"
    report += "| Image | Orig Prob | BG Mask Prob | Border Mask Prob | BG Overlap % | Content Overlap % | Conclusion |\n"
    report += "|---|---|---|---|---|---|---|\n"
    for r in results:
        report += f"| {r['Image']} | {r['Original_Prob_CHD']:.4f} | {r['BG_Masked_Prob_CHD']:.4f} | {r['Border_Masked_Prob_CHD']:.4f} | {r['GradCAM_BG_Overlap_%']:.1f}% | {r['GradCAM_Content_Overlap_%']:.1f}% | {r['Conclusion']} |\n"
    report += "\n\n## 3. Conclusions\n\n"
    
    shortcut_found = any([r["Conclusion"] == "Evidence of background shortcut" for r in results])
    if shortcut_found:
        report += "**Significant evidence of background shortcutting was found.** The model relies heavily on non-cardiac regions for predictions in several cases.\n"
        report += "**Next Steps:** This outcome strongly justifies the next step of cardiac-focused preprocessing (e.g., tight ROI cropping based on U-Net segmentation) before classification.\n"
    else:
        report += "**The model appears to primarily focus on the ultrasound content rather than background shortcuts.**\n"
        report += "**Next Steps:** Cardiac-focused preprocessing might still offer marginal robustness improvements, but the classifier is currently well-behaved regarding background shortcuts.\n"
        
    with open(os.path.join(out_dir, "phase13_5_report.md"), "w") as f:
        f.write(report)
        
if __name__ == "__main__":
    main()
