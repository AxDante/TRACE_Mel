import logging
import threading
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from components.segmentation.feat import ViTFeat
from components.segmentation.cut import cut_postprocess
from components.segmentation.crf import densecrf
from components.segmentation.data_aug import clahe_f
from components.segmentation.cutseg_utils import resize_pil
from components.segmentation.preprocessing import remove_padding, is_dermoscopic_vignette
from components.segmentation.clinical_localization import (
    center_color_lesion_fallback_mask,
    crop_mask_touches_border,
    detect_clinical_lesion_roi,
    detector_component_ellipse_mask,
    paste_crop_mask,
)
from components.abcd_analysis.abcd_analyzer import AbcdAnalyzer
from services.device_utils import choose_torch_device
from services.preprocessing_service import (
    DEFAULT_CLINICAL_ROI_HAIR_REMOVAL_METHOD,
    DEFAULT_SEGMENTATION_HAIR_REMOVAL_METHOD,
    apply_hair_removal,
    normalize_hair_removal_method,
    remove_hair_for_clinical_roi,
)

logger = logging.getLogger(__name__)

# Guards singleton initialization. Prevents multiple threads from loading the
# model simultaneously when workers start up at the same time.
_model_init_lock = threading.Lock()

# Serializes the ML critical section (ViT inference + ABCD analysis) so that
# the shared model and analyzer singletons are never accessed concurrently.
# Callers (not this module's functions) are responsible for acquiring this
# before calling run_cutseg_single / ABCDAnalyzer.analyze_in_memory.
inference_sem = threading.Semaphore(1)

CONFIG = {
    "vit_arch": "base",
    "vit_feat": "k",
    "patch_size": 16,
    "vit_model": "dino",
    "fixed_size": 480,
    "laplacian": "comb",
    "clahe": False,
    "hair": False,
    "crf_params": {"alpha": 4, "beta": 13, "gamma": 3, "w1": 10, "w2": 3}
}

cutseg_model = None
abcd_analyzer = None
device = None


def get_model(device_type="auto"):
    """Load the CutSeg backbone once and return (model, device)."""
    global cutseg_model, device
    if cutseg_model is not None:
        return cutseg_model, device

    with _model_init_lock:
        # Re-check after acquiring the lock to avoid double-initialization.
        if cutseg_model is None:
            device = torch.device(
                choose_torch_device("auto") if device_type == "auto" else device_type)
            logger.info(f"Loading CutSeg model on {device}...")
            cutseg_model = ViTFeat(
                CONFIG["vit_arch"],
                CONFIG["vit_feat"],
                CONFIG["patch_size"],
                CONFIG["vit_model"]
            )
            cutseg_model.eval()
            cutseg_model.to(device)
            logger.info("CutSeg model loaded.")

    return cutseg_model, device


def get_abcd_analyzer():
    """Return the AbcdAnalyzer singleton.

    pixel_per_mm and fov_diameter_mm are intentionally omitted from the config
    so the caller can supply them per-request via analyze_in_memory(pixel_per_mm=...).
    """
    global abcd_analyzer
    if abcd_analyzer is not None:
        return abcd_analyzer
    with _model_init_lock:
        if abcd_analyzer is None:
            logger.info("Loading ABCD Analyzer...")
            abcd_analyzer = AbcdAnalyzer({
                'verbosity': 1,
                'color_area_thresh': 5.0,
            })
    return abcd_analyzer


def clean_binary_lesion_mask(mask_np):
    """Keep the largest component and fill enclosed holes in the binary lesion mask."""
    binary = (mask_np > 127).astype(np.uint8)
    if binary.size == 0 or np.count_nonzero(binary) == 0:
        return binary.astype(np.uint8) * 255, {
            "largest_component_area": 0,
            "holes_filled_pixels": 0,
            "hole_fraction_before_fill": 0.0,
        }

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if num_labels > 2:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        component = (labels == largest_label).astype(np.uint8)
    elif num_labels == 2:
        component = (labels == 1).astype(np.uint8)
    else:
        component = binary

    component_area = int(np.count_nonzero(component))
    padded = np.pad(component, 1, mode="constant", constant_values=0)
    flood = padded.copy()
    flood_mask = np.zeros((flood.shape[0] + 2, flood.shape[1] + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 1)
    holes = (flood == 0).astype(np.uint8)
    filled = np.maximum(padded, holes)[1:-1, 1:-1]
    holes_filled = int(np.count_nonzero(filled) - component_area)

    stats_out = {
        "largest_component_area": component_area,
        "holes_filled_pixels": holes_filled,
        "hole_fraction_before_fill": float(holes_filled / max(1, component_area)),
    }
    return filled.astype(np.uint8) * 255, stats_out


def run_cutseg_single(
    image_pil,
    use_fallback=True,
    selection_mode="lesion_qc",
    device_type="auto",
    hair_removal=None,
    hair_removal_method=None,
    clinical_localization=False,
    clinical_localization_mode="detector",
    clinical_fallback_mask=True,
    clinical_roi_hair_removal_method=None,
):
    """Run CutSeg segmentation on a single image.

    NOTE: The caller must hold inference_sem before calling this function to
    prevent concurrent access to the shared model singleton.
    """
    model, dev = get_model(device_type)

    image_pil, padding_removed, _ = remove_padding(image_pil)
    full_image_pil = image_pil
    input_is_dermoscopic = is_dermoscopic_vignette(full_image_pil)
    crop_box = None
    localization_meta = {
        "enabled": bool(clinical_localization),
        "applied": False,
        "mode": clinical_localization_mode,
        "input_is_dermoscopic": bool(input_is_dermoscopic),
    }
    if clinical_localization and not input_is_dermoscopic:
        roi_detector_pil = full_image_pil
        roi_preprocessing = "none"
        roi_hair_method = normalize_hair_removal_method(
            clinical_roi_hair_removal_method,
            default=DEFAULT_CLINICAL_ROI_HAIR_REMOVAL_METHOD,
        )
        try:
            roi_detector_np = remove_hair_for_clinical_roi(
                np.array(full_image_pil.convert("RGB"), dtype=np.uint8),
                method=roi_hair_method,
            )
            roi_detector_pil = Image.fromarray(roi_detector_np, "RGB")
            roi_preprocessing = roi_hair_method
        except Exception as exc:
            logger.warning("Clinical ROI hair-removal preprocessing failed: %s", exc)
        crop_box, localization_meta = detect_clinical_lesion_roi(
            roi_detector_pil,
            mode=clinical_localization_mode,
        )
        localization_meta["enabled"] = True
        localization_meta["applied"] = True
        localization_meta["input_is_dermoscopic"] = False
        localization_meta["roi_preprocessing"] = roi_preprocessing
        image_pil = full_image_pil.crop(crop_box)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    fixed_size = CONFIG["fixed_size"]
    I_new = image_pil.resize((fixed_size, fixed_size), Image.LANCZOS)
    I_resize, w, h, feat_w, feat_h = resize_pil(I_new, CONFIG["patch_size"])

    hair_enabled = CONFIG["hair"] if hair_removal is None else bool(hair_removal)
    hair_method = normalize_hair_removal_method(
        hair_removal_method,
        default=DEFAULT_SEGMENTATION_HAIR_REMOVAL_METHOD,
    )
    image_aug_np = np.array(I_resize, dtype=np.uint8)
    if hair_enabled:
        image_aug_np = apply_hair_removal(
            image_aug_np,
            method=hair_method,
            default=DEFAULT_SEGMENTATION_HAIR_REMOVAL_METHOD,
        )
    if CONFIG["clahe"]:
        image_aug_np = clahe_f(image_aug_np)
    image_aug = Image.fromarray(image_aug_np, "RGB")
    tensor = transform(image_aug).unsqueeze(0)
    if dev.type != 'cpu':
        tensor = tensor.to(dev)

    with torch.no_grad():
        feat = model(tensor)[0]

    bipartition, _, _, eigenvecs, decision_vars = cut_postprocess(
        feat=feat,
        image=image_aug,
        I_resize=I_resize,
        w=w, h=h,
        feat_w=feat_w, feat_h=feat_h,
        patch_size=CONFIG["patch_size"],
        cpu=(dev.type == 'cpu'),
        laplacian=CONFIG["laplacian"],
        I_new=I_new,
        use_fallback=use_fallback,
        selection_mode=selection_mode
    )
    decision_vars['padding_removed'] = padding_removed
    decision_vars['hair_removal'] = hair_enabled
    decision_vars['hair_removal_method'] = hair_method if hair_enabled else None
    decision_vars['input_is_dermoscopic'] = bool(input_is_dermoscopic)
    decision_vars['clinical_localization'] = localization_meta

    pseudo_mask = densecrf(np.array(I_new), bipartition, CONFIG["crf_params"])
    pseudo_mask = np.where(pseudo_mask >= 0.5, 1, 0).astype(np.uint8) * 255

    mask_pil = Image.fromarray(pseudo_mask).resize(image_pil.size, Image.BICUBIC)
    mask_np = np.array(mask_pil)
    mask_np = (mask_np > 127).astype(np.uint8) * 255
    if crop_box is not None:
        crop_edge_touch = crop_mask_touches_border(mask_np)
        decision_vars['clinical_localization']['roi_edge_touch_before_fallback'] = crop_edge_touch
        full_cutseg_mask = paste_crop_mask(mask_np, full_image_pil.size, crop_box)
        mask_np = full_cutseg_mask
        image_pil = full_image_pil
        selected_qc_flags = decision_vars.get('selected_qc_flags') or []
        low_contrast_roi = 'low_contrast' in selected_qc_flags and float(localization_meta.get('roi_confidence') or 0.0) >= 0.45
        if crop_edge_touch.get('any') or low_contrast_roi:
            fallback_mask, fallback_meta = center_color_lesion_fallback_mask(
                full_image_pil,
                full_cutseg_mask,
                crop_box,
                localization_meta,
            )
            decision_vars['clinical_localization']['center_color_fallback'] = fallback_meta
            decision_vars['clinical_localization']['center_color_fallback_trigger'] = (
                'roi_edge_touch' if crop_edge_touch.get('any') else 'low_contrast'
            )
            if fallback_mask is not None and fallback_meta.get('applied'):
                mask_np = fallback_mask
                decision_vars['clinical_localization']['fallback_mask'] = (
                    'center_color_roi_edge_touch' if crop_edge_touch.get('any') else 'center_color_low_contrast'
                )
                decision_vars['clinical_localization']['fallback_search_box'] = fallback_meta.get('search_box')
                decision_vars['clinical_localization']['fallback_original_roi_box'] = fallback_meta.get('original_roi_box')
                if fallback_meta.get('search_box'):
                    decision_vars['clinical_localization']['box'] = fallback_meta.get('search_box')
                    decision_vars['clinical_localization']['crop_fraction'] = (
                        max(
                            fallback_meta['search_box'][2] - fallback_meta['search_box'][0],
                            fallback_meta['search_box'][3] - fallback_meta['search_box'][1],
                        ) / max(1, min(full_image_pil.size))
                    )
                decision_vars['cutseg_selected_qc_flags_before_fallback'] = decision_vars.get('selected_qc_flags', [])
                decision_vars['cutseg_selected_qc_score_before_fallback'] = decision_vars.get('selected_qc_score')
                decision_vars['selected_qc_flags'] = []
                decision_vars['selected_qc_score'] = fallback_meta.get('score', decision_vars.get('selected_qc_score'))
                decision_vars['no_valid_mask'] = False
            elif crop_edge_touch.get('any'):
                detector_mask = detector_component_ellipse_mask(full_image_pil.size, localization_meta)
                if np.count_nonzero(detector_mask) > 0:
                    mask_np = detector_mask
                    decision_vars['clinical_localization']['fallback_mask'] = 'detector_ellipse_roi_edge_touch'
                    decision_vars['clinical_localization']['center_color_fallback_failed'] = fallback_meta
                    decision_vars['cutseg_selected_qc_flags_before_fallback'] = decision_vars.get('selected_qc_flags', [])
                    decision_vars['cutseg_selected_qc_score_before_fallback'] = decision_vars.get('selected_qc_score')
                    decision_vars['selected_qc_flags'] = []
                    decision_vars['no_valid_mask'] = False
        full_area = float(np.mean(mask_np > 127))
        if clinical_fallback_mask and full_area < 0.002:
            detector_mask = detector_component_ellipse_mask(full_image_pil.size, localization_meta)
            if np.count_nonzero(detector_mask) > 0:
                mask_np = detector_mask
                decision_vars['clinical_localization']['fallback_mask'] = 'detector_ellipse_too_small'
                decision_vars['clinical_localization']['cutseg_area_before_fallback'] = full_area

    mask_np, mask_cleanup = clean_binary_lesion_mask(mask_np)
    decision_vars['mask_postprocessing'] = mask_cleanup

    ev_masks = {'ev1_raw': None, 'ev1_proc': None, 'ev2_raw': None, 'ev2_proc': None}
    
    if len(eigenvecs) > 1:
        ev1_raw = eigenvecs[1].numpy().reshape(feat_h, feat_w)
        ev_masks['ev1_raw'] = (ev1_raw > np.mean(ev1_raw)).astype(float)
        
        if decision_vars.get('ev1_flipped'):
            ev1_proc = -ev1_raw
            ev_masks['ev1_proc'] = (ev1_proc > np.mean(ev1_proc)).astype(float)
        else:
            ev_masks['ev1_proc'] = ev_masks['ev1_raw']

    if len(eigenvecs) > 2:
        ev2_raw = eigenvecs[2].numpy().reshape(feat_h, feat_w)
        ev_masks['ev2_raw'] = (ev2_raw > np.mean(ev2_raw)).astype(float)
        
        if decision_vars.get('ev2_flipped'):
            ev2_proc = -ev2_raw
            ev_masks['ev2_proc'] = (ev2_proc > np.mean(ev2_proc)).astype(float)
        else:
            ev_masks['ev2_proc'] = ev_masks['ev2_raw']

    return mask_np, ev_masks, decision_vars, I_new, image_pil




def make_overlay(orig_pil, mask_np):
    orig_rgba = orig_pil.convert('RGBA')
    orig_arr = np.array(orig_rgba, dtype=np.float32)

    mask_resized = cv2.resize(mask_np, (orig_pil.width, orig_pil.height), interpolation=cv2.INTER_NEAREST)
    fg = mask_resized > 0

    overlay = orig_arr.copy()
    overlay[fg, 0] = overlay[fg, 0] * 0.6 + 0 * 0.4
    overlay[fg, 1] = overlay[fg, 1] * 0.6 + 200 * 0.4
    overlay[fg, 2] = overlay[fg, 2] * 0.6 + 100 * 0.4

    return Image.fromarray(overlay.astype(np.uint8), 'RGBA').convert('RGB')
