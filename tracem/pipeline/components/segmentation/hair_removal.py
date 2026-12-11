"""Hair artifact suppression methods for segmentation preprocessing."""

from __future__ import annotations

import cv2
import numpy as np

from components.segmentation.data_aug import hair_removal as _simple_blackhat_telea


HAIR_REMOVAL_METHOD_SIMPLE_BLACKHAT_TELEA = "simple_blackhat_telea"
HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_TELEA = "multiscale_blackhat_telea"
HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_NAVIER_STOKES = "multiscale_blackhat_navier_stokes"

DEFAULT_HAIR_REMOVAL_METHOD = HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_NAVIER_STOKES
DEFAULT_SEGMENTATION_HAIR_REMOVAL_METHOD = HAIR_REMOVAL_METHOD_SIMPLE_BLACKHAT_TELEA
DEFAULT_CLINICAL_ROI_HAIR_REMOVAL_METHOD = HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_TELEA

HAIR_REMOVAL_METHOD_CHOICES = (
    HAIR_REMOVAL_METHOD_SIMPLE_BLACKHAT_TELEA,
    HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_TELEA,
    HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_NAVIER_STOKES,
)

_METHOD_ALIASES = {
    "": HAIR_REMOVAL_METHOD_SIMPLE_BLACKHAT_TELEA,
    "v1": HAIR_REMOVAL_METHOD_SIMPLE_BLACKHAT_TELEA,
    "hr": HAIR_REMOVAL_METHOD_SIMPLE_BLACKHAT_TELEA,
    "simple": HAIR_REMOVAL_METHOD_SIMPLE_BLACKHAT_TELEA,
    "simple_blackhat": HAIR_REMOVAL_METHOD_SIMPLE_BLACKHAT_TELEA,
    "simple_blackhat_telea": HAIR_REMOVAL_METHOD_SIMPLE_BLACKHAT_TELEA,
    "v2": HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_TELEA,
    "hr2": HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_TELEA,
    "telea": HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_TELEA,
    "multiscale": HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_TELEA,
    "multiscale_blackhat": HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_TELEA,
    "multiscale_blackhat_telea": HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_TELEA,
    "v2_ns": HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_NAVIER_STOKES,
    "v2-ns": HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_NAVIER_STOKES,
    "hr2_ns": HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_NAVIER_STOKES,
    "hr2-ns": HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_NAVIER_STOKES,
    "ns": HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_NAVIER_STOKES,
    "navier": HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_NAVIER_STOKES,
    "navier_stokes": HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_NAVIER_STOKES,
    "navier-stokes": HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_NAVIER_STOKES,
    "multiscale_blackhat_navier_stokes": HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_NAVIER_STOKES,
    "multiscale_blackhat_navier-stokes": HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_NAVIER_STOKES,
}


def normalize_hair_removal_method(method=None, default=DEFAULT_HAIR_REMOVAL_METHOD):
    """Return a stable descriptive method key from UI/API aliases."""
    if method is None:
        return default
    key = str(method).strip().lower().replace("-", "_")
    normalized = _METHOD_ALIASES.get(key)
    if normalized:
        return normalized
    if key in HAIR_REMOVAL_METHOD_CHOICES:
        return key
    raise ValueError(
        f"Unknown hair removal method '{method}'. "
        f"Expected one of: {', '.join(HAIR_REMOVAL_METHOD_CHOICES)}"
    )


def remove_hair_simple_blackhat_telea(img):
    """Apply the original single-kernel black-hat + Telea inpainting method."""
    return _simple_blackhat_telea(img)


def detect_multiscale_linear_hair_mask(img):
    """Detect likely hair pixels using multi-scale, multi-orientation black-hat filters."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    responses = []

    for length in (9, 15, 21, 31):
        kernels = [
            cv2.getStructuringElement(cv2.MORPH_RECT, (length, 1)),
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, length)),
        ]
        diag = np.eye(length, dtype=np.uint8)
        kernels.extend([diag, np.fliplr(diag)])
        for kernel in kernels:
            responses.append(cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel))

    blackhat = np.maximum.reduce(responses)
    thresh_value = max(5, int(np.percentile(blackhat, 94.5)))
    _, hair_mask = cv2.threshold(blackhat, thresh_value, 255, cv2.THRESH_BINARY)

    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(hair_mask, connectivity=8)
    filtered = np.zeros_like(hair_mask)
    image_area = img.shape[0] * img.shape[1]
    for label_id in range(1, n_labels):
        x, y, w, h, area = stats[label_id]
        if area < 2 or area > 0.05 * image_area:
            continue
        aspect = max(w, h) / max(1, min(w, h))
        fill = area / max(1, w * h)
        if aspect >= 1.8 or fill <= 0.50:
            filtered[labels == label_id] = 255

    if np.count_nonzero(filtered) == 0:
        return None

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.dilate(filtered, kernel, iterations=1)


def remove_hair_multiscale_blackhat_telea(img):
    """Apply multi-scale black-hat hair detection with Telea inpainting."""
    filtered = detect_multiscale_linear_hair_mask(img)
    if filtered is None:
        return remove_hair_simple_blackhat_telea(img)
    return cv2.inpaint(img, filtered, 3, cv2.INPAINT_TELEA)


def remove_hair_multiscale_blackhat_navier_stokes(img):
    """Apply multi-scale black-hat hair detection with Navier-Stokes inpainting."""
    filtered = detect_multiscale_linear_hair_mask(img)
    if filtered is None:
        return remove_hair_simple_blackhat_telea(img)
    return cv2.inpaint(img, filtered, 3, cv2.INPAINT_NS)


def apply_hair_removal(img, method=None, default=DEFAULT_HAIR_REMOVAL_METHOD):
    """Apply the selected hair removal method to an RGB uint8 numpy image."""
    normalized = normalize_hair_removal_method(method, default=default)
    if normalized == HAIR_REMOVAL_METHOD_SIMPLE_BLACKHAT_TELEA:
        return remove_hair_simple_blackhat_telea(img)
    if normalized == HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_TELEA:
        return remove_hair_multiscale_blackhat_telea(img)
    if normalized == HAIR_REMOVAL_METHOD_MULTISCALE_BLACKHAT_NAVIER_STOKES:
        return remove_hair_multiscale_blackhat_navier_stokes(img)
    raise AssertionError(f"Unhandled normalized hair removal method: {normalized}")
