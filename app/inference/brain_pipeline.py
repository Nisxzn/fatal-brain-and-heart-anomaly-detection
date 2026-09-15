import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Any, Optional

from .model_loader import (
    ModelManager,
    PLANE_6_CLASSES,
    BRAIN_SUBPLANE_4_CLASSES,
    BRAIN_BINARY_CLASSES,
    BRAIN_16_CLASSES
)
from .explainability import generate_gradcam_safe


def run_brain_pipeline(
    rgb_disp: np.ndarray,
    tensor: torch.Tensor,
    model_mgr: Optional[ModelManager] = None
) -> Dict[str, Any]:
    """
    Executes the complete fetal brain analysis pipeline:
    1. Phase 9: 6 Anatomical Planes Classification
    2. Phase 9: 4 Brain Sub-Planes Conditional Classification
    3. Phase 10: Binary Abnormality Classification (Normal vs Abnormal)
    4. Phase 10: Experimental 16-Class Abnormality Classification
    5. Grad-CAM Explainability on Brain Abnormality and Anatomical Plane
    """
    if model_mgr is None:
        model_mgr = ModelManager()

    device = model_mgr.device
    tensor = tensor.to(device)

    # 1 & 2: Phase 9 Dual-Head Plane Model
    plane_model = model_mgr.get_model('brain_plane')
    with torch.no_grad():
        plane_logits, brain_sub_logits = plane_model(tensor)
        plane_probs = F.softmax(plane_logits, dim=1).squeeze(0).cpu().numpy()
        sub_probs = F.softmax(brain_sub_logits, dim=1).squeeze(0).cpu().numpy()

    pred_plane_idx = int(np.argmax(plane_probs))
    pred_plane_name = PLANE_6_CLASSES[pred_plane_idx]
    plane_confidence = float(plane_probs[pred_plane_idx])

    pred_sub_idx = int(np.argmax(sub_probs))
    pred_sub_name = BRAIN_SUBPLANE_4_CLASSES[pred_sub_idx]
    sub_confidence = float(sub_probs[pred_sub_idx])

    # 3 & 4: Phase 10 Dual-Head Brain Abnormality Model
    abn_model = model_mgr.get_model('brain_abnormality')
    with torch.no_grad():
        bin_logits, multi_logits = abn_model(tensor)
        bin_probs = F.softmax(bin_logits, dim=1).squeeze(0).cpu().numpy()
        multi_probs = F.softmax(multi_logits, dim=1).squeeze(0).cpu().numpy()

    pred_bin_idx = int(np.argmax(bin_probs))
    pred_bin_name = BRAIN_BINARY_CLASSES[pred_bin_idx]
    bin_confidence = float(bin_probs[pred_bin_idx])
    abnormal_probability = float(bin_probs[1])

    pred_16_idx = int(np.argmax(multi_probs))
    pred_16_name = BRAIN_16_CLASSES[pred_16_idx]
    multi_confidence = float(multi_probs[pred_16_idx])

    # 5. Explainability (Grad-CAM on Abnormality Binary Head)
    target_layer_abn = abn_model.backbone.features[-1]
    cam_abn = generate_gradcam_safe(
        model=abn_model,
        target_layer=target_layer_abn,
        tensor=tensor,
        orig_imgs=rgb_disp,
        class_idx=pred_bin_idx,
        head_idx=0
    )

    # Explainability on Anatomical Plane Head
    target_layer_plane = plane_model.backbone.features[-1]
    cam_plane = generate_gradcam_safe(
        model=plane_model,
        target_layer=target_layer_plane,
        tensor=tensor,
        orig_imgs=rgb_disp,
        class_idx=pred_plane_idx,
        head_idx=0
    )

    result = {
        "status": "success",
        "anatomical_plane": {
            "plane": pred_plane_name,
            "plane_index": pred_plane_idx,
            "confidence": plane_confidence,
            "confidence_percentage": round(plane_confidence * 100.0, 1),
            "all_plane_probabilities": {
                PLANE_6_CLASSES[i]: round(float(plane_probs[i]), 4) for i in range(len(PLANE_6_CLASSES))
            },
            "is_fetal_brain": (pred_plane_name == 'Fetal brain')
        },
        "brain_subplane": {
            "subplane": pred_sub_name,
            "subplane_index": pred_sub_idx,
            "confidence": sub_confidence,
            "confidence_percentage": round(sub_confidence * 100.0, 1),
            "all_subplane_probabilities": {
                BRAIN_SUBPLANE_4_CLASSES[i]: round(float(sub_probs[i]), 4) for i in range(len(BRAIN_SUBPLANE_4_CLASSES))
            }
        },
        "abnormality_binary": {
            "prediction": pred_bin_name,
            "class_index": pred_bin_idx,
            "confidence": bin_confidence,
            "abnormal_probability": abnormal_probability,
            "confidence_percentage": round(bin_confidence * 100.0, 1),
            "normal_probability": float(bin_probs[0])
        },
        "abnormality_experimental_16class": {
            "predicted_class": pred_16_name,
            "class_index": pred_16_idx,
            "confidence": multi_confidence,
            "confidence_percentage": round(multi_confidence * 100.0, 1),
            "label_note": "Experimental multi-class prediction (exploratory, not clinically validated)"
        },
        "explainability": {
            "abnormality_cam": cam_abn,
            "plane_cam": cam_plane
        },
        "disclaimer": "Research prototype result — exploratory and not for medical diagnosis."
    }
    return result
