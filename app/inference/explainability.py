import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple, List, Optional, Union

IMG_SIZE = 224


class GradCAM:
    """
    Modular Grad-CAM generator for convolutional neural networks and dual-head models.
    """
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []

        self.hook_handles.append(self.target_layer.register_forward_hook(self._save_activation))
        self.hook_handles.append(self.target_layer.register_full_backward_hook(self._save_gradient))

    def _save_activation(self, module, input, output):
        self.activations = output

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def remove_hooks(self):
        for handle in self.hook_handles:
            try:
                handle.remove()
            except Exception:
                pass
        self.hook_handles.clear()

    def generate(
        self,
        x: torch.Tensor,
        class_idx: Optional[int] = None,
        head_idx: int = 0
    ) -> Tuple[List[np.ndarray], int, float]:
        """
        Generates Grad-CAM activation heatmaps.
        Args:
            x: Input tensor (1, 3, H, W) or (1, 3, T, H, W).
            class_idx: Target class index to backpropagate.
            head_idx: Head index for multi-head models (0 or 1).
        Returns:
            cams: List of 2D float32 numpy arrays in [0, 1] of size (IMG_SIZE, IMG_SIZE).
            pred_idx: Predicted class index.
            prob: Probability of the predicted or selected class.
        """
        self.model.eval()
        self.model.zero_grad()

        # Handle video vs image forward pass
        is_video = (x.dim() == 5)
        logits = self.model(x)

        if isinstance(logits, tuple):
            logits = logits[head_idx]

        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())

        score = logits[0, class_idx]
        score.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Gradients or activations not captured by Grad-CAM hooks.")

        gradients = self.gradients.cpu().data.numpy()
        activations = self.activations.cpu().data.numpy()

        cams = []
        batch_size = activations.shape[0]

        for i in range(batch_size):
            weights = np.mean(gradients[i], axis=(1, 2))
            cam = np.zeros(activations[i].shape[1:], dtype=np.float32)

            for j, w in enumerate(weights):
                cam += w * activations[i][j]

            cam = np.maximum(cam, 0)
            cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))

            if np.max(cam) > 0:
                cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam) + 1e-8)
            else:
                cam = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)

            cams.append(cam)

        if logits.shape[1] == 1:
            prob = float(torch.sigmoid(logits)[0, 0].item())
        else:
            prob = float(F.softmax(logits, dim=1)[0, class_idx].item())

        return cams, class_idx, prob


def overlay_cam(img_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies a Jet colormap heatmap overlay onto the original RGB image.
    Returns:
        overlay: uint8 RGB image with blended heatmap.
        heatmap: uint8 RGB heatmap image.
    """
    cam_uint8 = np.uint8(255 * np.clip(cam, 0, 1))
    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    
    if img_rgb.shape[:2] != (IMG_SIZE, IMG_SIZE):
        img_rgb = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))
        
    overlay = cv2.addWeighted(img_rgb, 1.0 - alpha, heatmap_rgb, alpha, 0)
    return overlay, heatmap_rgb


def generate_gradcam_safe(
    model: torch.nn.Module,
    target_layer: torch.nn.Module,
    tensor: torch.Tensor,
    orig_imgs: Union[np.ndarray, List[np.ndarray]],
    class_idx: Optional[int] = None,
    head_idx: int = 0
) -> dict:
    """
    Safely executes Grad-CAM with fallback when explainability fails.
    """
    gradcam = None
    try:
        gradcam = GradCAM(model, target_layer)
        cams, pred_idx, prob = gradcam.generate(tensor, class_idx=class_idx, head_idx=head_idx)
        
        if isinstance(orig_imgs, list):
            overlays = []
            heatmaps = []
            for i in range(len(orig_imgs)):
                ov, hm = overlay_cam(orig_imgs[i], cams[i])
                overlays.append(ov)
                heatmaps.append(hm)
            return {
                "success": True,
                "cams": cams,
                "overlays": overlays,
                "heatmaps": heatmaps,
                "class_idx": pred_idx,
                "probability": prob,
                "message": "Explainability generated successfully."
            }
        else:
            overlay, heatmap = overlay_cam(orig_imgs, cams[0])
            return {
                "success": True,
                "cam": cams[0],
                "overlay": overlay,
                "heatmap": heatmap,
                "class_idx": pred_idx,
                "probability": prob,
                "message": "Explainability generated successfully."
            }
    except Exception as e:
        return {
            "success": False,
            "message": f"Explainability unavailable for this sample: {str(e)}"
        }
    finally:
        if gradcam is not None:
            gradcam.remove_hooks()
