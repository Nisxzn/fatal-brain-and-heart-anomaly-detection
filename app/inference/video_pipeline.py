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
    num_samples: Optional[int] = None,
    sampling_mode: str = "enhanced",
    generate_gradcam: bool = True,
    model_mgr: Optional[ModelManager] = None
) -> Dict[str, Any]:
    """
    Executes the genuine ultrasound video analysis pipeline:
    1. Supports two operational modes:
       - RESEARCH MODE: Exactly 10 uniformly sampled frames (preserves Phase 8 benchmark).
       - ENHANCED MODE: Adaptive uniform sampling based on clip duration, per-frame probabilities, and Grad-CAM.
    2. Runs the Phase 8 Temporal EfficientNet-B0 Model for authoritative sequence-level prediction.
    3. Computes per-frame Healthy/CHD probabilities via the same VideoClassifier head.
    4. Produces aligned Grad-CAM explainability overlays across sampled temporal frames.
    """
    if model_mgr is None:
        model_mgr = ModelManager()

    device = model_mgr.device

    # Normalize sampling mode
    mode = "research" if str(sampling_mode).lower().strip() == "research" else "enhanced"
    if mode == "research":
        target_sample_count = 10
    else:
        target_sample_count = int(num_samples) if num_samples is not None and num_samples > 0 else None

    # 1. Extract frames (uniform sampling, preserving temporal ordering)
    orig_frames, video_tensor, total_raw_frames, video_meta = extract_video_frames(
        video_input=video_input,
        num_samples=target_sample_count,
        min_required_frames=3,
        return_metadata=True
    )

    video_tensor = video_tensor.to(device)
    actual_samples = len(orig_frames)
    fps = video_meta.get("fps", 25.0)
    duration_seconds = video_meta.get("duration_seconds", round(total_raw_frames / fps, 2))
    sample_indices = video_meta.get("sample_indices", list(range(actual_samples)))
    timestamps = video_meta.get("timestamps", [round(i * 0.1, 2) for i in range(actual_samples)])

    # 2. Phase 8 Temporal Model Inference
    video_model = model_mgr.get_model('heart_video')
    with torch.no_grad():
        # Authoritative video-level temporal prediction (temporally aggregated features)
        logits = video_model(video_tensor)
        probs = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()
        pred_idx = int(np.argmax(probs))

        # Per-frame inference using the exact same VideoClassifier backbone features and classification head
        B, C, T, H, W = video_tensor.size()
        x_frames = video_tensor.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        frame_features = video_model.backbone(x_frames)
        frame_logits = video_model.classifier(frame_features)
        frame_probs = F.softmax(frame_logits, dim=1).cpu().numpy()

    predicted_label = HEART_CLASSES[pred_idx]
    pred_prob = float(probs[pred_idx])
    chd_prob = float(probs[1])

    # 3. Grad-CAM Explainability across temporal frames
    cam_result = None
    if generate_gradcam:
        target_layer = video_model.backbone.features[-1]
        cam_result = generate_gradcam_safe(
            model=video_model,
            target_layer=target_layer,
            tensor=video_tensor,
            orig_imgs=orig_frames,
            class_idx=pred_idx
        )

    overlays = cam_result.get("overlays", []) if (cam_result and cam_result.get("success")) else []

    # 4. Construct rich per-frame responses
    frame_probabilities = []
    for i in range(actual_samples):
        f_healthy = float(frame_probs[i][0])
        f_chd = float(frame_probs[i][1])
        f_pred_idx = int(np.argmax(frame_probs[i]))
        f_conf = float(frame_probs[i][f_pred_idx])
        ts = timestamps[i] if i < len(timestamps) else round(i * 0.1, 2)
        ov = overlays[i] if i < len(overlays) else None

        frame_probabilities.append({
            "frame_index": i + 1,
            "raw_frame_index": int(sample_indices[i]) if i < len(sample_indices) else i + 1,
            "timestamp": ts,
            "timestamp_display": f"{ts:.2f}s",
            "image": orig_frames[i],
            "predicted_class": HEART_CLASSES[f_pred_idx],
            "healthy_probability": f_healthy,
            "chd_probability": f_chd,
            "confidence": f_conf,
            "chd_percentage": round(f_chd * 100.0, 1),
            "confidence_percentage": round(f_conf * 100.0, 1),
            "gradcam_available": ov is not None,
            "gradcam_overlay": ov
        })

    result = {
        "status": "success",
        "video_metadata": {
            "total_frames": total_raw_frames,
            "total_frames_in_video": total_raw_frames,
            "fps": fps,
            "duration_seconds": duration_seconds,
            "sampled_frame_count": actual_samples,
            "frames_analyzed": actual_samples,
            "sampling_mode": mode,
            "temporal_sampling_strategy": (
                f"Research Mode: Uniform temporal sampling (exactly 10 frames from {total_raw_frames} total frames)"
                if mode == "research"
                else f"Enhanced Mode: Adaptive uniform sampling ({actual_samples} frames from {total_raw_frames} total frames, duration: {duration_seconds}s)"
            ),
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
            "frame_indices": list(range(1, actual_samples + 1)),
            "frame_probabilities": frame_probabilities
        },
        "explainability": cam_result if cam_result else {
            "success": False,
            "message": "Grad-CAM explainability was not requested or failed."
        },
        "xai_disclaimer": "AI Highlights indicate image regions that contributed to the model prediction. They are provided for interpretability and do not represent a clinical diagnosis or definitive anatomical localization.",
        "disclaimer": "Research prototype result — exploratory and not for medical diagnosis."
    }
    return result
