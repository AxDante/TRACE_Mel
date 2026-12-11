"""Image preprocessing variants for local inference and GUI analysis runs."""

import cv2
import numpy as np
from PIL import Image

from components.segmentation.hair_removal import (
    DEFAULT_CLINICAL_ROI_HAIR_REMOVAL_METHOD,
    DEFAULT_HAIR_REMOVAL_METHOD,
    DEFAULT_SEGMENTATION_HAIR_REMOVAL_METHOD,
    HAIR_REMOVAL_METHOD_CHOICES,
    HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_NAVIER_STOKES,
    HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_TELEA,
    HAIR_REMOVAL_METHOD_SIMPLE_BLACKHAT_TELEA,
    apply_hair_removal as _apply_hair_removal,
    normalize_hair_removal_method,
    remove_hair_multiscale_blackhat_navier_stokes as _remove_hair_multiscale_blackhat_navier_stokes,
    remove_hair_multiscale_blackhat_telea as _remove_hair_multiscale_blackhat_telea,
    remove_hair_simple_blackhat_telea as _remove_hair_simple_blackhat_telea,
)


DEFAULT_CC_TARGET_MEAN = 150.0
DEFAULT_CC_TARGET_STD = 24.0
DEFAULT_CC_GAIN_CLIP = (0.7, 1.3)










def remove_hair_simple_blackhat_telea(img):
    """Apply the original single-kernel black-hat + Telea method."""
    return _remove_hair_simple_blackhat_telea(img)


def remove_hair_multiscale_blackhat_telea(img):
    """Apply multi-scale black-hat hair detection with Telea inpainting."""
    return _remove_hair_multiscale_blackhat_telea(img)


def remove_hair_multiscale_blackhat_navier_stokes(img):
    """Apply multi-scale black-hat hair detection with Navier-Stokes inpainting."""
    return _remove_hair_multiscale_blackhat_navier_stokes(img)


def apply_hair_removal(img, method=None, default=DEFAULT_HAIR_REMOVAL_METHOD):
    """Apply a named hair removal method using descriptive method keys."""
    return _apply_hair_removal(img, method=method, default=default)


def remove_hair_for_clinical_roi(img, method=None):
    """Apply the hair-removal method used before clinical ROI localization."""
    return apply_hair_removal(
        img,
        method=method,
        default=DEFAULT_CLINICAL_ROI_HAIR_REMOVAL_METHOD,
    )
