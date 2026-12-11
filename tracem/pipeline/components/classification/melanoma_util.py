"""Metadata-free ADAE inference architectures and released preprocessing.

Source: haqishen/SIIM-ISIC-Melanoma-Classification-1st-Place-Solution,
revision 8250ca417635aba9b1b0f5c2afa25f1f4f0db467, models.py and dataset.py.
The five dropout heads in upstream models are identical in eval mode, so one
linear call is sufficient here. Parameter names/shapes are preserved; no CAM
or training/metadata path is needed by this companion.
"""
import cv2
import numpy as np
import torch
from torch import nn

# Albumentations 0.4.6 Normalize defaults and functional.normalize arithmetic.
# https://github.com/albumentations-team/albumentations/blob/0.4.6/albumentations/augmentations/functional.py
_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32) * 255.0
_INV_STD = np.reciprocal(
    np.array((0.229, 0.224, 0.225), dtype=np.float32) * 255.0,
    dtype=np.float32,
)


def preprocess(image_bgr, image_size):
    """Released validation pipeline: uint8 BGR → RGB, linear resize, normalize."""
    if (not isinstance(image_bgr, np.ndarray) or image_bgr.dtype != np.uint8
            or image_bgr.ndim != 3 or image_bgr.shape[2] != 3
            or not image_bgr.size):
        raise ValueError("ADAE expects a nonempty uint8 H×W×3 BGR image")
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    normalized = resized.astype(np.float32)
    normalized -= _MEAN
    normalized *= _INV_STD
    return torch.from_numpy(normalized.transpose(2, 0, 1)).unsqueeze(0)


class Effnet_Melanoma(nn.Module):
    def __init__(self, enet_type, out_dim):
        super().__init__()
        import geffnet

        self.enet = geffnet.create_model(enet_type, pretrained=False)
        self.myfc = nn.Linear(self.enet.classifier.in_features, out_dim)
        self.enet.classifier = nn.Identity()

    def forward(self, x):
        return self.myfc(self.enet(x).flatten(1))


class Resnest_Melanoma(nn.Module):
    def __init__(self, enet_type, out_dim):
        super().__init__()
        from resnest.torch import resnest101

        self.enet = resnest101(pretrained=False)
        self.myfc = nn.Linear(self.enet.fc.in_features, out_dim)
        self.enet.fc = nn.Identity()

    def forward(self, x):
        return self.myfc(self.enet(x).flatten(1))


class Seresnext_Melanoma(nn.Module):
    def __init__(self, enet_type, out_dim):
        super().__init__()
        from pretrainedmodels import se_resnext101_32x4d

        self.enet = se_resnext101_32x4d(num_classes=1000, pretrained=None)
        self.enet.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.myfc = nn.Linear(self.enet.last_linear.in_features, out_dim)
        self.enet.last_linear = nn.Identity()

    def forward(self, x):
        return self.myfc(self.enet(x).flatten(1))
