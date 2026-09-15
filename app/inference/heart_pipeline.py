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

    image_only_data = {
        "status": "REFERENCE_ONLY",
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

    # 2. ROI-Guided Heart Classification (Primary) - Only run if valid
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
    
    cam_result = {"success": False, "message": "Explainability not generated"}

    if val_result["status"] != "INVALID":
        roi_model = model_mgr.get_model('heart_roi_guided')
        with torch.no_grad():
            roi_logits = roi_model(tensor)
            roi_probs = F.softmax(roi_logits, dim=1).squeeze(0).cpu().numpy()
            roi_pred_idx = int(np.argmax(roi_probs))

        primary_pred_label = HEART_CLASSES[roi_pred_idx]
        primary_prob = float(roi_probs[roi_pred_idx])
        chd_prob = float(roi_probs[1])
        
        roi_guided_data.update({
            "status": "SUCCESS",
            "predicted_class": primary_pred_label,
            "class_index": roi_pred_idx,
            "probability": primary_prob,
            "chd_probability": chd_prob,
            "confidence_percentage": round(primary_prob * 100.0, 1),
            "healthy_prob": float(roi_probs[0]),
            "chd_prob": float(roi_probs[1])
        })

        # 4. Grad-CAM Explainability - Only on ROI-Guided if valid
        target_layer = roi_model.classifier.backbone.features[-1]
        cam_result = generate_gradcam_safe(
            model=roi_model,
            target_layer=target_layer,
            tensor=tensor,
            orig_imgs=rgb_disp,
            class_idx=roi_pred_idx
        )
    else:
        # Invalid segmentation blocks ROI classifier and ROI Grad-CAM.
        # Fall back to Image-Only Grad-CAM from the final frozen model.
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
