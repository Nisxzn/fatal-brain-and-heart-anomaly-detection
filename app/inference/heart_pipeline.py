import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Any, Optional

from .model_loader import ModelManager, HEART_CLASSES, HEART_SEG_CLASSES
from .explainability import generate_gradcam_safe


def generate_segmentation_overlay(
    img_rgb: np.ndarray,
    mask_2d: np.ndarray,
    alpha: float = 0.4
) -> tuple:
    """
    Creates a clear color-coded overlay for heart segmentation:
      Class 0 (Background): uncolored
      Class 1 (Left Ventricle): Red [255, 50, 50]
      Class 2 (Myocardium): Cyan [0, 220, 220]
    """
    h, w = img_rgb.shape[:2]
    if mask_2d.shape[:2] != (h, w):
        mask_2d = cv2.resize(mask_2d, (w, h), interpolation=cv2.INTER_NEAREST)

    color_mask = np.zeros_like(img_rgb, dtype=np.uint8)
    # LV: Red
    color_mask[mask_2d == 1] = [230, 45, 45]
    # MYO: Cyan/Green
    color_mask[mask_2d == 2] = [40, 210, 180]

    has_fg = (mask_2d > 0)
    overlay = img_rgb.copy()
    overlay[has_fg] = cv2.addWeighted(img_rgb, 1.0 - alpha, color_mask, alpha, 0)[has_fg]

    # Individual binary masks
    lv_mask = (mask_2d == 1).astype(np.uint8) * 255
    myo_mask = (mask_2d == 2).astype(np.uint8) * 255

    return overlay, color_mask, lv_mask, myo_mask


def validate_heart_segmentation(mask_2d: np.ndarray) -> Dict[str, Any]:
    """
    Validates the predicted heart segmentation mask to prevent unsafe 
    downstream ROI-guided inferences when the mask is empty or malformed.
    """
    total_pixels = mask_2d.size
    lv_pixels = int(np.sum(mask_2d == 1))
    myo_pixels = int(np.sum(mask_2d == 2))
    
    lv_area_ratio = lv_pixels / total_pixels if total_pixels > 0 else 0.0
    myo_area_ratio = myo_pixels / total_pixels if total_pixels > 0 else 0.0
    
    # 1. Check for complete failure
    if lv_pixels == 0 or myo_pixels == 0:
        return {
            "status": "INVALID",
            "valid": False,
            "lv_area_ratio": lv_area_ratio,
            "myo_area_ratio": myo_area_ratio,
            "lv_pixels": lv_pixels,
            "myo_pixels": myo_pixels,
            "roi_available": False,
            "roi_bbox": None,
            "reason": "Heart ROI could not be reliably localized by the segmentation model."
        }
        
    # 2. Check bounding box geometry
    coords = cv2.findNonZero((mask_2d > 0).astype(np.uint8))
    if coords is None:
        return {
            "status": "INVALID",
            "valid": False,
            "lv_area_ratio": lv_area_ratio,
            "myo_area_ratio": myo_area_ratio,
            "lv_pixels": lv_pixels,
            "myo_pixels": myo_pixels,
            "roi_available": False,
            "roi_bbox": None,
            "reason": "No usable cardiac ROI detected."
        }
        
    x, y, w, h = cv2.boundingRect(coords)
    
    # Check if ROI has reasonable dimensions (at least 10x10)
    if w < 10 or h < 10:
        return {
            "status": "INVALID",
            "valid": False,
            "lv_area_ratio": lv_area_ratio,
            "myo_area_ratio": myo_area_ratio,
            "lv_pixels": lv_pixels,
            "myo_pixels": myo_pixels,
            "roi_available": False,
            "roi_bbox": [x, y, w, h],
            "reason": "Cardiac ROI dimensions are too small/invalid."
        }
        
    # 3. Check for extreme statistical outliers (but avoid over-rejecting)
    # Using 0.1% as an absolute minimum sanity check (0.001)
    if lv_area_ratio < 0.001 or myo_area_ratio < 0.001:
        return {
            "status": "UNCERTAIN",
            "valid": True,
            "lv_area_ratio": lv_area_ratio,
            "myo_area_ratio": myo_area_ratio,
            "lv_pixels": lv_pixels,
            "myo_pixels": myo_pixels,
            "roi_available": True,
            "roi_bbox": [x, y, w, h],
            "reason": "Segmentation is unusually small. Prediction may be unreliable."
        }
        
    return {
        "status": "VALID",
        "valid": True,
        "lv_area_ratio": lv_area_ratio,
        "myo_area_ratio": myo_area_ratio,
        "lv_pixels": lv_pixels,
        "myo_pixels": myo_pixels,
        "roi_available": True,
        "roi_bbox": [x, y, w, h],
        "reason": "Segmentation validated successfully."
    }


def run_heart_image_pipeline(
    rgb_disp: np.ndarray,
    tensor: torch.Tensor,
    model_mgr: Optional[ModelManager] = None
) -> Dict[str, Any]:
    """
    Executes the complete heart image analysis pipeline:
    1. U-Net Segmentation (LV + MYO masks & overlay)
    2. ROI-Guided EfficientNet-B0 Classification
    3. Image-Only EfficientNet-B0 Classification (for clinical comparison)
    4. Grad-CAM Explainability on ROI-Guided model
    """
    if model_mgr is None:
        model_mgr = ModelManager()

    device = model_mgr.device
    tensor = tensor.to(device)

    # 1. Heart U-Net Segmentation
    unet = model_mgr.get_model('heart_unet')
    with torch.no_grad():
        unet_logits = unet(tensor)
        seg_preds = torch.argmax(unet_logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    # Foreground area statistics
    val_result = validate_heart_segmentation(seg_preds)
    lv_pct = float(val_result["lv_area_ratio"] * 100.0)
    myo_pct = float(val_result["myo_area_ratio"] * 100.0)
    fg_detected = (val_result["lv_pixels"] + val_result["myo_pixels"]) > 20

    overlay_img, color_mask, lv_mask, myo_mask = generate_segmentation_overlay(rgb_disp, seg_preds)

    # 3. Image-Only Heart Classification (Final Frozen Phase 10-A Unweighted EfficientNet-B0)
    io_model = model_mgr.get_model('heart_image_only')
    threshold = 0.50
    with torch.no_grad():
        io_logits = io_model(tensor)
        io_probs = F.softmax(io_logits, dim=1).squeeze(0).cpu().numpy()
        io_pred_idx = 1 if float(io_probs[1]) >= threshold else 0

    # Image-Only Grad-CAM generated on the final frozen Heart model
    io_target_layer = io_model.backbone.features[-1]
    io_cam_result = generate_gradcam_safe(
        model=io_model,
        target_layer=io_target_layer,
        tensor=tensor,
        orig_imgs=rgb_disp,
        class_idx=io_pred_idx
    )
    if io_cam_result.get("success"):
        io_cam_result["message"] = "Heart Image-Only Grad-CAM (Phase 10-A Unweighted)"
        
        cam = io_cam_result["cam"]
        # Calculate overlap with UNet mask
        mask_resized = cv2.resize((seg_preds > 0).astype(np.float32), (cam.shape[1], cam.shape[0]), interpolation=cv2.INTER_NEAREST)
        cam_in = np.sum(cam * mask_resized)
        cam_out = np.sum(cam * (1 - mask_resized))
        total_cam = cam_in + cam_out
        
        io_cam_result["cardiac_overlap_pct"] = float(round((cam_in / total_cam * 100.0) if total_cam > 0 else 0.0, 1))
        io_cam_result["background_overlap_pct"] = float(round((cam_out / total_cam * 100.0) if total_cam > 0 else 0.0, 1))
        
        # Generate Cardiac Region + AI Highlights overlay
        heatmap = io_cam_result["heatmap"]
        roi_contour_overlay = rgb_disp.copy()
        contours, _ = cv2.findContours((seg_preds > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(roi_contour_overlay, contours, -1, (0, 255, 0), 2)
        io_cam_result["overlay_with_roi"] = cv2.addWeighted(roi_contour_overlay, 0.5, heatmap, 0.5, 0)

    image_only_data = {
        "status": "SUCCESS",
        "predicted_class": HEART_CLASSES[io_pred_idx],
        "class_index": io_pred_idx,
        "probability": float(io_probs[io_pred_idx]),
        "chd_probability": float(io_probs[1]),
        "confidence_percentage": round(float(io_probs[io_pred_idx]) * 100.0, 1),
        "healthy_prob": float(io_probs[0]),
        "chd_prob": float(io_probs[1]),
        "threshold": threshold,
        "model_version": "Phase 10-A Unweighted EfficientNet-B0 Image-Only",
        "explainability": io_cam_result,
        "disclaimer": "Model prediction: research prototype result — not a clinical diagnosis."
    }

    # 2. ROI-Guided Heart Classification (Removed)
    roi_guided_data = {
        "status": "NOT_AVAILABLE",
        "predicted_class": None,
        "class_index": None,
        "probability": None,
        "chd_probability": None,
        "confidence_percentage": None,
        "healthy_prob": None,
        "chd_prob": None
    }
    
    print("="*50)
    print("[PRODUCTION VERIFICATION]")
    print("Classifier:\nPhase 10-A Image-Only")
    print("Checkpoint:\noutputs/heart_classification_expanded/final/heart_image_classifier_final.pth")
    print("Architecture:\nEfficientNet-B0 Image-Only")
    print("Masking:\nU-Net masking NOT applied to classifier input")
    print("="*50)
    
    cam_result = io_cam_result

    result = {
        "status": "success",
        "segmentation": {
            "available": True,
            "status": val_result["status"],
            "reason": val_result["reason"],
            "roi_available": val_result["roi_available"],
            "roi_bbox": val_result["roi_bbox"],
            "mask": seg_preds,
            "overlay": overlay_img,
            "color_mask": color_mask,
            "lv_mask": lv_mask,
            "myo_mask": myo_mask,
            "lv_pixel_percentage": round(lv_pct, 2),
            "myo_pixel_percentage": round(myo_pct, 2),
            "cardiac_structure_detected": fg_detected
        },
        "roi_guided": roi_guided_data,
        "image_only": image_only_data,
        "explainability": cam_result,
        "disclaimer": "Model prediction: research prototype result — not a clinical diagnosis."
    }
    return result
