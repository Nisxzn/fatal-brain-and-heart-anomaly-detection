import os
import cv2
import numpy as np
import torch
from typing import Tuple, List, Optional, Union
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


def extract_video_frames(
    video_input: Union[str, bytes],
    num_samples: int = 10,
    min_required_frames: int = 3
) -> Tuple[List[np.ndarray], torch.Tensor, int]:
    """
    Extracts ordered frames from a video, preserving temporal sequence ordering.
    Returns:
        orig_frames: List of RGB frames (uint8 numpy arrays, 224x224x3).
        video_tensor: Shape (1, 3, T, 224, 224) where T = len(orig_frames).
        total_frames: Total number of frames in the raw video.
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
    
    try:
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

    # Sample uniformly across the video preserving temporal sequence ordering
    sample_count = min(num_samples, total_frames)
    indices = np.linspace(0, total_frames - 1, sample_count, dtype=int)
    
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
    return orig_frames, video_tensor, total_frames
