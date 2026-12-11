import numpy as np
import cv2

def is_dermoscopic_vignette(img_array):
    """
    Analyzes the 4 absolute corners of an image to detect if it possesses a dark camera lens vignette.
    Uses a strict threshold (< 40) as per the gold-standard heuristic to prevent 
    false positives on clinical scanner images.
    """
    gray = cv2.cvtColor(np.array(img_array), cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    
    # Check the absolute 40x40 corners
    edge = min(40, h//10, w//10)
    tl = np.mean(gray[0:edge, 0:edge])
    tr = np.mean(gray[0:edge, w-edge:w])
    bl = np.mean(gray[h-edge:h, 0:edge])
    br = np.mean(gray[h-edge:h, w-edge:w])
    
    corners = [tl, tr, bl, br]
    
    # Stricter threshold for pitch-black vignette corners
    dark_corners = sum(1 for c in corners if c < 40)
    
    return dark_corners >= 3

def remove_padding(image_pil, threshold=15):
    """
    Detects and removes black padding from the edges of an image.
    """
    img_np = np.array(image_pil)
    gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
    
    # Binary mask of non-black pixels
    mask = gray > threshold
    coords = np.argwhere(mask)
    
    if coords.size == 0:
        return image_pil, False, (0, 0, image_pil.width, image_pil.height)
    
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    
    original_area = image_pil.width * image_pil.height
    cropped_area = (x1 - x0) * (y1 - y0)
    
    # Significant if > 0.5%
    padding_removed = (original_area - cropped_area) > (0.005 * original_area)
    
    if padding_removed:
        cropped_pil = image_pil.crop((x0, y0, x1, y1))
        return cropped_pil, True, (x0, y0, x1, y1)
    
    return image_pil, False, (0, 0, image_pil.width, image_pil.height)
