import os
import cv2
import numpy as np
import torch
from typing import Tuple, List, Optional, Union, Dict, Any
import io

IMG_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

VALID_IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.bmp'}
VALID_VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov'}


def is_valid_image_file(filename: str) -> bool:
    ext = os.path.splitext(filename)[1].lower()
    return ext in VALID_IMAGE_EXTENSIONS


def is_valid_video_file(filename: str) -> bool:
    ext = os.path.splitext(filename)[1].lower()
    return ext in VALID_VIDEO_EXTENSIONS


def resize_and_pad(image: np.ndarray, target_size: int = IMG_SIZE) -> np.ndarray:
    """
    Resize image preserving aspect ratio with black letterbox padding to (target_size, target_size).
    """
    h, w = image.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    
    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    
    padded = np.zeros((target_size, target_size, 3), dtype=np.uint8) if len(image.shape) == 3 else np.zeros((target_size, target_size), dtype=np.uint8)
    
    top = (target_size - new_h) // 2
    left = (target_size - new_w) // 2
    
    padded[top:top + new_h, left:left + new_w] = resized
    return padded


def preprocess_image(
    image_input: Union[str, bytes, np.ndarray, io.BytesIO], 
    use_letterbox: bool = True
) -> Tuple[np.ndarray, torch.Tensor]:
    """
    Loads and preprocesses an image for classification and segmentation inference.
    Returns:
        rgb_disp: uint8 RGB image of shape (224, 224, 3) suitable for visualization.
        tensor: float32 torch.Tensor of shape (1, 3, 224, 224) normalized by ImageNet mean & std.
    """
    img_bgr = None
    if isinstance(image_input, str):
        if not os.path.exists(image_input):
            raise FileNotFoundError(f"Image path does not exist: {image_input}")
        img_bgr = cv2.imread(image_input)
    elif isinstance(image_input, bytes):
        nparr = np.frombuffer(image_input, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    elif hasattr(image_input, 'read'):
        nparr = np.frombuffer(image_input.read(), np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    elif isinstance(image_input, np.ndarray):
        img_bgr = image_input

    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Failed to decode or load image. File may be corrupted or unsupported.")

    # Convert to RGB
    if len(img_bgr.shape) == 2:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2RGB)
    elif img_bgr.shape[2] == 4:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2RGB)
    else:
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    if use_letterbox:
        rgb_disp = resize_and_pad(img_rgb, IMG_SIZE)
    else:
        rgb_disp = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)

    # Normalize to [0, 1] then ImageNet mean/std
    img_float = rgb_disp.astype(np.float32) / 255.0
    img_norm = (img_float - IMAGENET_MEAN) / IMAGENET_STD
    
    tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).float()
    return rgb_disp, tensor


# =====================================================================
# ADAPTIVE VIDEO SAMPLING POLICY (ENHANCED MODE)
# =====================================================================
ADAPTIVE_SAMPLING_RULES = [
    (3.0, 8),            # <= 3 seconds -> 8 frames
    (6.0, 10),           # > 3 and <= 6 seconds -> 10 frames
    (10.0, 15),          # > 6 and <= 10 seconds -> 15 frames
    (20.0, 20),          # > 10 and <= 20 seconds -> 20 frames
    (float('inf'), 24)   # > 20 seconds -> 24 frames maximum
]
MAX_ADAPTIVE_SAMPLES = 24
RESEARCH_MODE_SAMPLES = 10


def get_adaptive_sample_count(duration_seconds: float) -> int:
    """
    Determines the number of frames to uniformly sample based on video duration.
    Preserves computational efficiency while providing richer temporal context for longer clips.
    """
    if duration_seconds <= 0:
        return 10
    for max_duration, num_samples in ADAPTIVE_SAMPLING_RULES:
        if duration_seconds <= max_duration:
            return min(num_samples, MAX_ADAPTIVE_SAMPLES)
    return MAX_ADAPTIVE_SAMPLES


def extract_video_frames(
    video_input: Union[str, bytes],
    num_samples: Optional[int] = 10,
    min_required_frames: int = 3,
    return_metadata: bool = False
) -> Union[Tuple[List[np.ndarray], torch.Tensor, int], Tuple[List[np.ndarray], torch.Tensor, int, Dict[str, Any]]]:
    """
    Extracts ordered frames from a video, preserving temporal sequence ordering.
    Supports fixed sampling (Research Mode) and adaptive sampling (Enhanced Mode).
    
    Returns:
        orig_frames: List of RGB frames (uint8 numpy arrays, 224x224x3).
        video_tensor: Shape (1, 3, T, 224, 224) where T = len(orig_frames).
        total_frames: Total number of frames in the raw video.
        (optional) video_metadata: Dictionary with fps, duration, sample indices, and timestamps.
    """
    temp_path = None
    if isinstance(video_input, bytes):
        import tempfile
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4')
        tfile.write(video_input)
        tfile.flush()
        tfile.close()
        temp_path = tfile.name
        vid_source = temp_path
    else:
        vid_source = video_input

    if not os.path.exists(vid_source):
        raise FileNotFoundError(f"Video file not found: {vid_source}")

    cap = cv2.VideoCapture(vid_source)
    raw_frames = []
    fps = 25.0
    
    try:
        raw_fps = cap.get(cv2.CAP_PROP_FPS)
        if raw_fps and not np.isnan(raw_fps) and raw_fps > 0:
            fps = float(raw_fps)
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            raw_frames.append(frame)
    finally:
        cap.release()
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass

    total_frames = len(raw_frames)
    if total_frames < min_required_frames:
        raise ValueError(
            f"Video contains only {total_frames} frames. Minimum {min_required_frames} frames required for temporal analysis."
        )

    duration_seconds = round(float(total_frames) / fps, 2) if fps > 0 else 0.0

    # Determine frame count (adaptive if num_samples is None, or explicit count)
    if num_samples is None:
        target_sample_count = get_adaptive_sample_count(duration_seconds)
    else:
        target_sample_count = int(num_samples)

    sample_count = min(target_sample_count, total_frames)
    indices = np.linspace(0, total_frames - 1, sample_count, dtype=int)
    timestamps = [round(float(idx) / fps, 2) if fps > 0 else round(float(i) * 0.1, 2) for i, idx in enumerate(indices)]
    
    orig_frames = []
    tensors = []
    
    for idx in indices:
        bgr = raw_frames[idx]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb_resized = resize_and_pad(rgb, IMG_SIZE)
        orig_frames.append(rgb_resized)
        
        float_img = rgb_resized.astype(np.float32) / 255.0
        norm_img = (float_img - IMAGENET_MEAN) / IMAGENET_STD
        t = torch.from_numpy(norm_img).permute(2, 0, 1).float()
        tensors.append(t)

    # Shape: (3, T, H, W) -> unsqueeze batch -> (1, 3, T, H, W)
    video_tensor = torch.stack(tensors, dim=1).unsqueeze(0)

    if return_metadata:
        video_meta = {
            "fps": round(fps, 2),
            "duration_seconds": duration_seconds,
            "sample_indices": [int(idx) for idx in indices],
            "timestamps": timestamps,
            "sample_count": sample_count
        }
        return orig_frames, video_tensor, total_frames, video_meta

    return orig_frames, video_tensor, total_frames
