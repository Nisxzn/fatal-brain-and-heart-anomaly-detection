import os
import torch
import torch.nn as nn
from torchvision import models
from typing import Dict, Any, Optional

# =====================================================================
# LABEL DEFINITIONS
# =====================================================================
# Phase 6 Heart Segmentation Classes
HEART_SEG_CLASSES = {0: 'Background', 1: 'Left Ventricle', 2: 'Myocardium'}

# Phase 7 & 8 Heart Classification Classes
HEART_CLASSES = ['Healthy', 'CHD']

# Phase 9 Brain Plane Classes
PLANE_6_CLASSES = [
    'Fetal brain', 'Fetal thorax', 'Fetal abdomen',
    'Fetal femur', 'Maternal cervix', 'Other'
]
BRAIN_SUBPLANE_4_CLASSES = [
    'Trans-thalamic', 'Trans-cerebellum', 'Trans-ventricular', 'Other'
]

# Phase 10 Brain Abnormality Classes
BRAIN_BINARY_CLASSES = ['Normal', 'Abnormal']
BRAIN_16_CLASSES = [
    'normal', 'mild-ventriculomegaly', 'moderate-ventriculomegaly', 
    'encephalocele', 'arachnoid-cyst', 'cerebellah-hypoplasia', 
    'severe-ventriculomegaly', 'polencephaly', 'colphocephaly', 
    'intracranial-hemorrdge', 'anold-chiari-malformation', 'm-magna', 
    'hydracenphaly', 'holoprosencephaly', 'intracranial-tumor', 'vein-of-galen'
]


# =====================================================================
# MODEL ARCHITECTURES
# =====================================================================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels=3, num_classes=3, init_features=16):
        super().__init__()
        f = init_features
        self.inc = DoubleConv(in_channels, f)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f, f*2))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f*2, f*4))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f*4, f*8))
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(f*8, f*16))
        
        self.up1 = nn.ConvTranspose2d(f*16, f*8, kernel_size=2, stride=2)
        self.conv_up1 = DoubleConv(f*16, f*8)
        self.up2 = nn.ConvTranspose2d(f*8, f*4, kernel_size=2, stride=2)
        self.conv_up2 = DoubleConv(f*8, f*4)
        self.up3 = nn.ConvTranspose2d(f*4, f*2, kernel_size=2, stride=2)
        self.conv_up3 = DoubleConv(f*4, f*2)
        self.up4 = nn.ConvTranspose2d(f*2, f, kernel_size=2, stride=2)
        self.conv_up4 = DoubleConv(f*2, f)
        self.outc = nn.Conv2d(f, num_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        x = self.up1(x5)
        x = self.conv_up1(torch.cat([x4, x], dim=1))
        x = self.up2(x)
        x = self.conv_up2(torch.cat([x3, x], dim=1))
        x = self.up3(x)
        x = self.conv_up3(torch.cat([x2, x], dim=1))
        x = self.up4(x)
        x = self.conv_up4(torch.cat([x1, x], dim=1))
        return self.outc(x)


class ImageOnlyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.efficientnet_b0(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.5, inplace=True),
            nn.Linear(in_features, 2)
        )

    def forward(self, x):
        return self.backbone(x)


class ROIGuidedClassifier(nn.Module):
    def __init__(self, unet_model: nn.Module):
        super().__init__()
        self.unet = unet_model
        for param in self.unet.parameters():
            param.requires_grad = False
        self.classifier = ImageOnlyClassifier()

    def forward(self, x):
        with torch.no_grad():
            unet_logits = self.unet(x)
            preds = torch.argmax(unet_logits, dim=1, keepdim=True)
            # Foregound is LV (1) or MYO (2)
            mask = (preds > 0).float()
        x_masked = x * mask
        return self.classifier(x_masked)


class VideoClassifier(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.backbone = models.efficientnet_b0(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.temporal_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        # x: (B, C, T, H, W)
        B, C, T, H, W = x.size()
        x = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H, W)
        features = self.backbone(x)
        F_dim = features.size(1)
        features = features.view(B, T, F_dim).permute(0, 2, 1)
        agg_features = self.temporal_pool(features).squeeze(-1)
        return self.classifier(agg_features)


class DualHeadFetalPlaneModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.efficientnet_b0(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.plane_head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, len(PLANE_6_CLASSES))
        )
        self.brain_head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, len(BRAIN_SUBPLANE_4_CLASSES))
        )

    def forward(self, x):
        features = self.backbone(x)
        plane_logits = self.plane_head(features)
        brain_logits = self.brain_head(features)
        return plane_logits, brain_logits


class DualHeadBrainModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.efficientnet_b0(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.binary_head = nn.Sequential(
            nn.Dropout(p=0.2, inplace=False),
            nn.Linear(in_features, 2)
        )
        self.multi_head = nn.Sequential(
            nn.Dropout(p=0.2, inplace=False),
            nn.Linear(in_features, len(BRAIN_16_CLASSES))
        )

    def forward(self, x):
        features = self.backbone(x)
        b_out = self.binary_head(features)
        m_out = self.multi_head(features)
        return b_out, m_out


# =====================================================================
# MODEL MANAGER (SINGLETON)
# =====================================================================
class ModelManager:
    _instance = None

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            cls._instance = super(ModelManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self, base_dir: Optional[str] = None):
        if self._initialized:
            return
            
        if base_dir is None:
            # Look relative to project root
            curr_dir = os.path.dirname(os.path.abspath(__file__))
            self.base_dir = os.path.abspath(os.path.join(curr_dir, '..', '..'))
        else:
            self.base_dir = base_dir

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.models: Dict[str, nn.Module] = {}
        self.checkpoint_paths = {
            'heart_unet': os.path.join(self.base_dir, 'outputs', 'segmentation', 'checkpoints', 'best_unet_model.pth'),
            'heart_image_only': os.path.join(self.base_dir, 'outputs', 'heart_classification_expanded', 'final', 'heart_image_classifier_final.pth'),
            'heart_roi_guided': os.path.join(self.base_dir, 'outputs', 'heart_classification', 'checkpoints', 'ROIGuided_best.pth'),
            'heart_video': os.path.join(self.base_dir, 'outputs', 'video_analysis', 'checkpoints', 'best_video_model.pth'),
            'brain_plane': os.path.join(self.base_dir, 'outputs', 'brain_plane_classification', 'checkpoints', 'best_model.pth'),
            'brain_abnormality': os.path.join(self.base_dir, 'outputs', 'phase10_brain_abnormality', 'checkpoints', 'best_model.pth'),
        }
        self._load_all_models()
        self._initialized = True

    def _load_checkpoint(self, path: str) -> Dict[str, Any]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Checkpoint file not found: {path}")
        ckpt = torch.load(path, map_location=self.device)
        return ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt

    def _load_all_models(self):
        print(f"[ModelManager] Initializing on device: {self.device}")
        
        # 1. Heart U-Net
        unet_path = self.checkpoint_paths['heart_unet']
        unet = UNet(in_channels=3, num_classes=3, init_features=16).to(self.device)
        unet.load_state_dict(self._load_checkpoint(unet_path))
        unet.eval()
        self.models['heart_unet'] = unet

        # 2. Heart Image-Only
        io_path = self.checkpoint_paths['heart_image_only']
        io_model = ImageOnlyClassifier().to(self.device)
        io_model.load_state_dict(self._load_checkpoint(io_path))
        io_model.eval()
        self.models['heart_image_only'] = io_model

        # 3. Heart ROI-Guided
        roi_path = self.checkpoint_paths['heart_roi_guided']
        roi_model = ROIGuidedClassifier(unet_model=unet).to(self.device)
        roi_model.load_state_dict(self._load_checkpoint(roi_path))
        roi_model.eval()
        self.models['heart_roi_guided'] = roi_model

        # 4. Heart Video
        video_path = self.checkpoint_paths['heart_video']
        video_model = VideoClassifier(num_classes=2).to(self.device)
        video_model.load_state_dict(self._load_checkpoint(video_path))
        video_model.eval()
        self.models['heart_video'] = video_model

        # 5. Brain Plane
        plane_path = self.checkpoint_paths['brain_plane']
        plane_model = DualHeadFetalPlaneModel().to(self.device)
        plane_model.load_state_dict(self._load_checkpoint(plane_path))
        plane_model.eval()
        self.models['brain_plane'] = plane_model

        # 6. Brain Abnormality
        abn_path = self.checkpoint_paths['brain_abnormality']
        abn_model = DualHeadBrainModel().to(self.device)
        abn_model.load_state_dict(self._load_checkpoint(abn_path))
        abn_model.eval()
        self.models['brain_abnormality'] = abn_model


        print("[ModelManager] All required model components loaded successfully into memory cache.")

    def get_model(self, name: str) -> nn.Module:
        if name not in self.models:
            raise KeyError(f"Requested model '{name}' not found. Available: {list(self.models.keys())}")
        return self.models[name]

    def get_status(self) -> Dict[str, Any]:
        return {
            "device": str(self.device),
            "models_loaded": list(self.models.keys()),
            "checkpoint_paths": self.checkpoint_paths
        }
