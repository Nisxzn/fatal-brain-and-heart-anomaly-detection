import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, Any, Optional, List, Union

from .model_loader import ModelManager, HEART_CLASSES
from .preprocessing import extract_video_frames
from .explainability import generate_gradcam_safe, overlay_cam


def run_heart_video_pipeline(
    video_input: Union[str, bytes],
    num_samples: int = 10,
    model_mgr: Optional[ModelManager] = None
) -> Dict[str, Any]:
    """
    Executes the genuine ultrasound video analysis pipeline:
    1. Extracts genuine temporal frames preserving sequence order.
    2. Runs the Phase 8 Temporal EfficientNet-B0 Model.
    3. Generates class prediction (Healthy vs CHD) and temporal confidence.
    4. Produces representative temporal frames and Grad-CAM overlays.
    """
    if model_mgr is None:
        model_mgr = ModelManager()

    device = model_mgr.device

    # 1. Extract frames
    orig_frames, video_tensor, total_raw_frames = extract_video_frames(
        video_input=video_input,
        num_samples=num_samples,
        min_required_frames=3
    )

    video_tensor = video_tensor.to(device)
    actual_samples = len(orig_frames)

    # 2. Phase 8 Temporal Model Inference
    video_model = model_mgr.get_model('heart_video')
    with torch.no_grad():
        logits = video_model(video_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        pred_idx = int(np.argmax(probs))

    predicted_label = HEART_CLASSES[pred_idx]
    pred_prob = float(probs[pred_idx])
    chd_prob = float(probs[1])

    # 3. Grad-CAM Explainability across temporal frames
    target_layer = video_model.backbone.features[-1]
    cam_result = generate_gradcam_safe(
        model=video_model,
        target_layer=target_layer,
        tensor=video_tensor,
        orig_imgs=orig_frames,
        class_idx=pred_idx
    )

    result = {
        "status": "success",
        "video_metadata": {
            "total_frames_in_video": total_raw_frames,
            "frames_analyzed": actual_samples,
            "temporal_sampling_strategy": f"Uniform temporal sampling ({actual_samples} ordered frames)",
            "temporal_ordering_preserved": True,
            "note": "Analysis evaluates temporal dynamics of a single video examination; frame count does not represent patient count."
        },
        "temporal_prediction": {
            "predicted_class": predicted_label,
            "class_index": pred_idx,
            "confidence": pred_prob,
            "confidence_percentage": round(pred_prob * 100.0, 1),
            "chd_probability": chd_prob,
            "healthy_probability": float(probs[0]),
            "chd_percentage": round(chd_prob * 100.0, 1)
        },
        "frames": {
            "representative_frames": orig_frames,
            "frame_indices": list(range(1, actual_samples + 1))
        },
        "explainability": cam_result,
        "disclaimer": "Research prototype result — exploratory and not for medical diagnosis."
    }
    return result
