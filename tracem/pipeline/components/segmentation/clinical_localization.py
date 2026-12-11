"""Clinical-photo lesion localization helpers for CutSeg.

The default CutSeg path works best when the lesion is a dominant object.  In
clinical photos the lesion can be a small center-biased target, so this module
finds a conservative crop before running CutSeg.  It is opt-in and should not
be used for dermoscopic-vignette images.
"""

import math

import cv2
import numpy as np


def _box_area(box):
    left, top, right, bottom = box
    return max(0.0, float(right - left)) * max(0.0, float(bottom - top))


def _box_iou(box_a, box_b):
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    inter = _box_area([ix0, iy0, ix1, iy1])
    union = _box_area(box_a) + _box_area(box_b) - inter
    return float(inter / union) if union > 0 else 0.0


def _box_center(box):
    left, top, right, bottom = box
    return [(left + right) / 2.0, (top + bottom) / 2.0]


def _clip01(value):
    return float(max(0.0, min(1.0, value)))


def _agreement_metrics(box_a, box_b, image_size):
    full_w, full_h = image_size
    center_a = _box_center(box_a)
    center_b = _box_center(box_b)
    min_dim = max(1.0, float(min(full_w, full_h)))
    center_distance_frac = float(np.hypot(center_a[0] - center_b[0], center_a[1] - center_b[1]) / min_dim)
    iou = _box_iou(box_a, box_b)
    area_a = _box_area(box_a)
    area_b = _box_area(box_b)
    area_ratio = float(min(area_a, area_b) / max(area_a, area_b)) if max(area_a, area_b) > 0 else 0.0
    center_agreement = _clip01(1.0 - center_distance_frac / 0.18)
    agreement = _clip01(0.55 * center_agreement + 0.25 * iou + 0.20 * math.sqrt(area_ratio))
    return {
        "agreement": agreement,
        "iou": float(iou),
        "center_distance_frac": center_distance_frac,
        "area_ratio": area_ratio,
    }


def _confidence_label(confidence):
    if confidence >= 0.72:
        return "high"
    if confidence >= 0.45:
        return "medium"
    return "low"


def _detect_simple_blob_candidate(blob_signal, scale, full_size):
    """Find a significant dark/saturated blob independent of connected-component thresholding."""
    nh, nw = blob_signal.shape[:2]
    if nh <= 0 or nw <= 0 or float(blob_signal.max()) <= 1e-6:
        return None

    min_dim = min(nw, nh)
    min_diameter = max(10.0, min_dim * 0.026)
    u8 = (np.clip(blob_signal / (float(blob_signal.max()) + 1e-6), 0.0, 1.0) * 255).astype(np.uint8)
    open_size = max(3, int(round(min_diameter * 0.45)))
    if open_size % 2 == 0:
        open_size += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_size, open_size))
    u8 = cv2.morphologyEx(u8, cv2.MORPH_OPEN, kernel, iterations=1)
    if int(u8.max()) > 0:
        u8 = (u8.astype(np.float32) / float(u8.max()) * 255).astype(np.uint8)

    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold = 20
    params.maxThreshold = 230
    params.thresholdStep = 8
    params.filterByColor = True
    params.blobColor = 255
    params.filterByArea = True
    params.minArea = float(math.pi * (min_diameter / 2.0) ** 2)
    params.maxArea = float(max(30.0, 0.08 * nw * nh))
    params.minDistBetweenBlobs = float(max(4.0, min_dim * 0.035))
    params.filterByCircularity = False
    params.filterByConvexity = False
    params.filterByInertia = False

    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = detector.detect(u8)

    cx = (nw - 1) / 2.0
    cy = (nh - 1) / 2.0
    image_area = max(1.0, float(nw * nh))
    best = None
    for kp in keypoints:
        x, y = kp.pt
        size = max(float(kp.size), min_diameter)
        radius = max(2.0, size / 2.0)
        x0 = max(0, int(round(x - radius)))
        y0 = max(0, int(round(y - radius)))
        x1 = min(nw, int(round(x + radius)))
        y1 = min(nh, int(round(y + radius)))
        if x1 <= x0 or y1 <= y0:
            continue
        patch = blob_signal[y0:y1, x0:x1]
        mean_score = float(patch.mean()) if patch.size else 0.0
        norm_center_dist = float(np.hypot((x - cx) / max(1, nw), (y - cy) / max(1, nh)))
        candidate_score = mean_score * 4.0 + math.log(size + 1.0) * 0.16 - norm_center_dist * 0.90
        full_box = [
            int(round(x0 / max(scale, 1e-6))),
            int(round(y0 / max(scale, 1e-6))),
            int(round(x1 / max(scale, 1e-6))),
            int(round(y1 / max(scale, 1e-6))),
        ]
        candidate = {
            "score": float(candidate_score),
            "mean_score": mean_score,
            "small_center": [float(x), float(y)],
            "center": [float(x / max(scale, 1e-6)), float(y / max(scale, 1e-6))],
            "small_box": [int(x0), int(y0), int(x1), int(y1)],
            "box": full_box,
            "diameter": float(size / max(scale, 1e-6)),
            "area_fraction": float((math.pi * (size / 2.0) ** 2) / image_area),
            "center_distance": norm_center_dist,
        }
        if best is None or candidate["score"] > best["score"]:
            best = candidate

    if best is None:
        threshold = max(20, int(np.percentile(u8[u8 > 0], 92))) if np.count_nonzero(u8) else 255
        binary = (u8 >= threshold).astype(np.uint8)
        n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        for label_id in range(1, n_labels):
            x0, y0, bw, bh, area = stats[label_id]
            if area < params.minArea or area > params.maxArea:
                continue
            x1 = int(x0 + bw)
            y1 = int(y0 + bh)
            patch = blob_signal[y0:y1, x0:x1]
            mean_score = float(patch[labels[y0:y1, x0:x1] == label_id].mean()) if patch.size else 0.0
            comp_cx, comp_cy = centroids[label_id]
            diameter = float(max(bw, bh))
            norm_center_dist = float(np.hypot((comp_cx - cx) / max(1, nw), (comp_cy - cy) / max(1, nh)))
            candidate_score = mean_score * 4.0 + math.log(diameter + 1.0) * 0.16 - norm_center_dist * 0.90
            candidate = {
                "score": float(candidate_score),
                "mean_score": mean_score,
                "small_center": [float(comp_cx), float(comp_cy)],
                "center": [float(comp_cx / max(scale, 1e-6)), float(comp_cy / max(scale, 1e-6))],
                "small_box": [int(x0), int(y0), int(x1), int(y1)],
                "box": [
                    int(round(x0 / max(scale, 1e-6))),
                    int(round(y0 / max(scale, 1e-6))),
                    int(round(x1 / max(scale, 1e-6))),
                    int(round(y1 / max(scale, 1e-6))),
                ],
                "diameter": float(diameter / max(scale, 1e-6)),
                "area_fraction": float(area / image_area),
                "center_distance": norm_center_dist,
                "fallback": "connected_component",
            }
            if best is None or candidate["score"] > best["score"]:
                best = candidate
    return best


def detect_clinical_lesion_roi(
    image_pil,
    max_size=480,
    min_crop_frac=0.36,
    max_crop_frac=0.62,
    mode="detector",
):
    """Return a center-biased square ROI likely to contain a small lesion.

    The detector is deliberately simple and deterministic.  It looks for small
    dark/saturated/brown blobs under a central prior, then expands the selected
    component so CutSeg sees the lesion as a larger object.
    """
    mode = (mode or "detector").lower()
    img = np.array(image_pil.convert("RGB"))
    h, w = img.shape[:2]
    if h < 8 or w < 8:
        return (0, 0, w, h), {"source": "full_image_too_small"}

    scale = min(float(max_size) / max(w, h), 1.0)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    small = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    lightness = lab[..., 0].astype(np.float32) / 255.0
    a_chan = lab[..., 1].astype(np.float32)
    b_chan = lab[..., 2].astype(np.float32)
    saturation = hsv[..., 1].astype(np.float32) / 255.0

    ksize = int(max(nw, nh) * 0.18)
    if ksize % 2 == 0:
        ksize += 1
    ksize = max(9, ksize)
    bg_lightness = cv2.GaussianBlur(lightness, (ksize, ksize), 0)
    bg_saturation = cv2.GaussianBlur(saturation, (ksize, ksize), 0)

    dark = np.clip(bg_lightness - lightness, 0.0, 1.0)
    saturation_excess = np.clip(saturation - bg_saturation, 0.0, 1.0)
    brown = np.clip(((a_chan - 128.0) / 40.0) + ((b_chan - 128.0) / 45.0), 0.0, 1.0)

    yy, xx = np.mgrid[0:nh, 0:nw]
    cx = (nw - 1) / 2.0
    cy = (nh - 1) / 2.0
    center_dist = np.sqrt(((xx - cx) / max(1.0, 0.50 * nw)) ** 2 + ((yy - cy) / max(1.0, 0.55 * nh)) ** 2)
    center_prior = np.exp(-(center_dist ** 2) * 1.15)

    score = (1.30 * dark + 0.45 * saturation_excess + 0.30 * brown) * center_prior
    score = cv2.GaussianBlur(score.astype(np.float32), (5, 5), 0)
    blob_signal = (0.75 * dark + 0.20 * saturation_excess + 0.45 * brown) * center_prior
    blob_signal = cv2.GaussianBlur(blob_signal.astype(np.float32), (5, 5), 0)
    simple_blob = _detect_simple_blob_candidate(blob_signal, scale, (w, h))

    threshold = max(float(np.percentile(score, 98.7)), float(score.max()) * 0.38, 0.025)
    binary = (score >= threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)

    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    best = None
    image_area = max(1, nw * nh)
    for label_id in range(1, n_labels):
        x, y, bw, bh, area = stats[label_id]
        if area < max(5, 0.00008 * image_area) or area > 0.12 * image_area:
            continue
        component = labels == label_id
        mean_score = float(score[component].mean())
        comp_cx, comp_cy = centroids[label_id]
        norm_center_dist = float(np.hypot((comp_cx - cx) / max(1, nw), (comp_cy - cy) / max(1, nh)))
        edge_touch = int(x <= 1) + int(y <= 1) + int(x + bw >= nw - 1) + int(y + bh >= nh - 1)
        compactness = float(area / max(1, bw * bh))
        candidate_score = (
            mean_score * 5.0
            + math.log(float(area) + 1.0) * 0.08
            + compactness * 0.25
            - norm_center_dist * 1.2
            - edge_touch * 2.0
        )
        if best is None or candidate_score > best["score"]:
            best = {
                "score": float(candidate_score),
                "small_bbox": [int(x), int(y), int(x + bw), int(y + bh)],
                "small_centroid": [float(comp_cx), float(comp_cy)],
                "area_fraction": float(area / image_area),
                "mean_score": mean_score,
                "edge_touch": edge_touch,
            }

    heuristic_component_box = None
    if best is None:
        crop_size = min(w, h) * (0.60 if mode == "adjusted" else 0.48)
        center_x = w / 2.0
        center_y = h / 2.0
        meta = {
            "source": "adjusted_center_fallback" if mode == "adjusted" else "center_fallback",
            "threshold": threshold,
        }
    else:
        x0, y0, x1, y1 = best["small_bbox"]
        bw = (x1 - x0) / max(scale, 1e-6)
        bh = (y1 - y0) / max(scale, 1e-6)
        component_box = [
            int(round(x0 / max(scale, 1e-6))),
            int(round(y0 / max(scale, 1e-6))),
            int(round(x1 / max(scale, 1e-6))),
            int(round(y1 / max(scale, 1e-6))),
        ]
        heuristic_component_box = component_box
        detector_center_x = best["small_centroid"][0] / max(scale, 1e-6)
        detector_center_y = best["small_centroid"][1] / max(scale, 1e-6)
        agreement = _agreement_metrics(component_box, simple_blob["box"], (w, h)) if simple_blob else None
        if mode == "adjusted":
            use_simple_blob = False
            if simple_blob:
                heuristic_extent = max(bw, bh)
                simple_extent = simple_blob["diameter"]
                simple_is_larger = simple_extent >= heuristic_extent * 1.35
                heuristic_is_tiny = heuristic_extent <= min(w, h) * 0.035
                low_agreement = agreement["agreement"] < 0.38
                use_simple_blob = low_agreement and (simple_is_larger or heuristic_is_tiny)

            if use_simple_blob:
                center_x, center_y = simple_blob["center"]
                crop_extent = simple_blob["diameter"]
                crop_size = max(crop_extent * 4.0, min(w, h) * 0.50)
                source = "adjusted_simpleblob"
                component_box = simple_blob["box"]
            elif simple_blob and agreement and agreement["agreement"] >= 0.55:
                center_x = detector_center_x * 0.65 + simple_blob["center"][0] * 0.35
                center_y = detector_center_y * 0.65 + simple_blob["center"][1] * 0.35
                crop_size = max(max(bw, bh, simple_blob["diameter"] * 0.8) * 6.0, min(w, h) * 0.50)
                source = "adjusted_fused_blob"
            else:
                center_x = detector_center_x
                center_y = detector_center_y
                crop_size = max(max(bw, bh) * 6.8, min(w, h) * 0.50)
                source = "adjusted_padded_blob"
            crop_size = min(crop_size, min(w, h) * 0.70)
            meta = {
                "source": source,
                "threshold": threshold,
                "detector_center": [float(detector_center_x), float(detector_center_y)],
                **best,
            }
        else:
            center_x = detector_center_x
            center_y = detector_center_y
            crop_size = max(bw, bh) * 5.5
            crop_size = max(crop_size, min(w, h) * min_crop_frac)
            crop_size = min(crop_size, min(w, h) * max_crop_frac)
            meta = {"source": "blob_detector", "threshold": threshold, **best}

    if best is None and simple_blob and mode == "adjusted":
        center_x, center_y = simple_blob["center"]
        crop_size = max(simple_blob["diameter"] * 4.0, min(w, h) * 0.60)
        crop_size = min(crop_size, min(w, h) * 0.70)
        component_box = simple_blob["box"]
        meta = {
            "source": "adjusted_simpleblob_fallback",
            "threshold": threshold,
            "score": simple_blob["score"],
            "mean_score": simple_blob["mean_score"],
            "area_fraction": simple_blob["area_fraction"],
        }

    half = crop_size / 2.0
    left = int(round(center_x - half))
    top = int(round(center_y - half))
    right = int(round(center_x + half))
    bottom = int(round(center_y + half))

    left = max(0, min(w - 2, left))
    top = max(0, min(h - 2, top))
    right = min(w, max(left + 2, right))
    bottom = min(h, max(top + 2, bottom))

    box = (left, top, right, bottom)
    meta.update({
        "mode": mode,
        "box": list(box),
        "image_size": [int(w), int(h)],
        "crop_fraction": float(max(right - left, bottom - top) / max(1, min(w, h))),
    })
    if best is not None:
        meta["component_box"] = component_box
    elif simple_blob and mode == "adjusted":
        meta["component_box"] = component_box
    if heuristic_component_box is not None:
        meta["heuristic_component_box"] = heuristic_component_box
    if simple_blob is not None:
        meta["simple_blob"] = simple_blob
    if heuristic_component_box is not None and simple_blob is not None:
        meta["detector_blob_agreement"] = _agreement_metrics(heuristic_component_box, simple_blob["box"], (w, h))

    heuristic_strength = _clip01((float(meta.get("mean_score") or 0.0)) / 0.42)
    blob_strength = _clip01((float(simple_blob.get("mean_score") if simple_blob else 0.0)) / 0.08)
    agreement_strength = float((meta.get("detector_blob_agreement") or {}).get("agreement", 0.35 if simple_blob else 0.0))
    confidence = _clip01(0.55 * agreement_strength + 0.25 * heuristic_strength + 0.20 * blob_strength)
    meta["roi_confidence"] = confidence
    meta["roi_confidence_label"] = _confidence_label(confidence)
    return box, meta


def paste_crop_mask(mask_crop_np, full_size, crop_box):
    """Place a crop mask back into full-image coordinates."""
    full_w, full_h = full_size
    left, top, right, bottom = crop_box
    crop_w = max(1, right - left)
    crop_h = max(1, bottom - top)
    resized = cv2.resize(mask_crop_np, (crop_w, crop_h), interpolation=cv2.INTER_NEAREST)
    full = np.zeros((full_h, full_w), dtype=np.uint8)
    full[top:bottom, left:right] = (resized > 127).astype(np.uint8) * 255
    return full


def crop_mask_touches_border(mask_crop_np, tolerance=3):
    """Return edge-touch flags for a crop-space binary mask."""
    arr = np.asarray(mask_crop_np)
    mask = arr if arr.dtype == bool else arr > 127
    if mask.size == 0:
        return {"left": False, "right": False, "top": False, "bottom": False, "any": False}
    h, w = mask.shape[:2]
    t = max(1, min(int(tolerance), max(1, h // 2), max(1, w // 2)))
    flags = {
        "left": bool(mask[:, :t].any()),
        "right": bool(mask[:, -t:].any()),
        "top": bool(mask[:t, :].any()),
        "bottom": bool(mask[-t:, :].any()),
    }
    flags["any"] = any(flags.values())
    return flags


def _expand_box(box, full_size, scale=1.24, max_frac=0.92):
    full_w, full_h = full_size
    left, top, right, bottom = [float(v) for v in box]
    cx = (left + right) / 2.0
    cy = (top + bottom) / 2.0
    side = max(right - left, bottom - top) * float(scale)
    side = min(side, min(full_w, full_h) * float(max_frac))

    left = max(0.0, min(full_w - 2.0, cx - side / 2.0))
    top = max(0.0, min(full_h - 2.0, cy - side / 2.0))
    right = min(float(full_w), max(left + 2.0, cx + side / 2.0))
    bottom = min(float(full_h), max(top + 2.0, cy + side / 2.0))

    if right - left < side and left <= 0:
        right = min(float(full_w), side)
    if bottom - top < side and top <= 0:
        bottom = min(float(full_h), side)
    if right - left < side and right >= full_w:
        left = max(0.0, float(full_w) - side)
    if bottom - top < side and bottom >= full_h:
        top = max(0.0, float(full_h) - side)
    return [int(round(left)), int(round(top)), int(round(right)), int(round(bottom))]


def _clean_component_mask(mask):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    h, w = mask.shape[:2]
    flood = mask.copy()
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    return cv2.bitwise_or(mask, cv2.bitwise_not(flood))


def _seed_points_for_center_color(meta, crop_box, search_box, current_mask_np=None):
    left, top, right, bottom = crop_box
    search_left, search_top, _, _ = search_box
    seeds = []

    if meta.get("detector_center"):
        cx, cy = meta["detector_center"]
        seeds.append(("detector", cx - search_left, cy - search_top))
    simple_blob = meta.get("simple_blob") or {}
    if simple_blob.get("center"):
        cx, cy = simple_blob["center"]
        seeds.append(("simple_blob", cx - search_left, cy - search_top))
    component_box = meta.get("component_box")
    if component_box:
        cx, cy = _box_center(component_box)
        seeds.append(("component", cx - search_left, cy - search_top))

    seeds.append(("roi_center", (left + right) / 2.0 - search_left, (top + bottom) / 2.0 - search_top))

    if current_mask_np is not None:
        mask = np.asarray(current_mask_np) > 127
        crop_left, crop_top, crop_right, crop_bottom = [int(round(v)) for v in crop_box]
        crop_mask = mask[crop_top:crop_bottom, crop_left:crop_right]
        crop_touch = crop_mask_touches_border(crop_mask)
        touches_corner = (
            (crop_touch["top"] and crop_touch["left"])
            or (crop_touch["top"] and crop_touch["right"])
            or (crop_touch["bottom"] and crop_touch["left"])
            or (crop_touch["bottom"] and crop_touch["right"])
        )
        if not touches_corner:
            ys, xs = np.nonzero(mask[search_top:search_box[3], search_left:search_box[2]])
            if len(xs) > 0:
                seeds.append(("cutseg_centroid", float(xs.mean()), float(ys.mean())))

    deduped = []
    seen = set()
    for label, sx, sy in seeds:
        key = (label, int(round(sx / 4.0)), int(round(sy / 4.0)))
        if key in seen:
            continue
        seen.add(key)
        deduped.append((label, float(sx), float(sy)))
    return deduped


def center_color_lesion_fallback_mask(full_image_pil, current_mask_np, crop_box, localization_meta, search_scale=1.24):
    """Build a color-guided clinical fallback when CutSeg leaks to the ROI edge.

    The fallback samples likely lesion colors near the localized centre and
    searches a modestly expanded box, so a slightly tight ROI does not clip the
    final mask.
    """
    full_w, full_h = full_image_pil.size
    crop_box = [int(round(v)) for v in crop_box]
    search_box = _expand_box(crop_box, (full_w, full_h), scale=search_scale)
    search_left, search_top, search_right, search_bottom = search_box
    if search_right <= search_left or search_bottom <= search_top:
        return None, {"applied": False, "reason": "invalid_search_box"}

    search_rgb = np.array(full_image_pil.crop(tuple(search_box)).convert("RGB"))
    h, w = search_rgb.shape[:2]
    if h < 12 or w < 12:
        return None, {"applied": False, "reason": "search_box_too_small", "search_box": search_box}

    lab = cv2.cvtColor(search_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(search_rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    lightness = lab[..., 0] / 255.0
    a_chan = lab[..., 1]
    b_chan = lab[..., 2]
    saturation = hsv[..., 1] / 255.0

    ksize = int(max(h, w) * 0.18)
    if ksize % 2 == 0:
        ksize += 1
    ksize = max(9, ksize)
    bg_lightness = cv2.GaussianBlur(lightness, (ksize, ksize), 0)
    dark = np.clip(bg_lightness - lightness, 0.0, 1.0)
    brown = np.clip(((a_chan - 128.0) / 42.0) + ((b_chan - 128.0) / 50.0), 0.0, 1.0)
    red = np.clip((a_chan - 128.0) / 38.0, 0.0, 1.0)

    yy, xx = np.mgrid[0:h, 0:w]
    candidates = []
    seeds = _seed_points_for_center_color(localization_meta, crop_box, search_box, current_mask_np)
    seed_priority = {
        "simple_blob": 0.18,
        "detector": 0.12,
        "component": 0.10,
        "cutseg_centroid": 0.05,
        "roi_center": 0.0,
    }

    for seed_label, sx, sy in seeds:
        sx = float(np.clip(sx, 0, w - 1))
        sy = float(np.clip(sy, 0, h - 1))
        center_dist = np.sqrt(((xx - sx) / max(1.0, 0.28 * w)) ** 2 + ((yy - sy) / max(1.0, 0.28 * h)) ** 2)
        center_prior = np.exp(-(center_dist ** 2) * 1.8)
        lesionness = (1.50 * dark + 0.35 * saturation + 0.45 * brown + 0.20 * red) * center_prior

        win_radius = max(8, int(round(min(h, w) * 0.16)))
        seed_window = ((xx - sx) ** 2 + (yy - sy) ** 2) <= win_radius ** 2
        values = lesionness[seed_window]
        if values.size and float(values.max()) > 1e-6:
            threshold = max(float(np.percentile(values, 82)), float(values.max()) * 0.45)
            sample = seed_window & (lesionness >= threshold)
        else:
            sample = seed_window
        if int(np.count_nonzero(sample)) < 8:
            sample = seed_window

        weights = (lesionness[sample] + 0.05).reshape(-1, 1)
        seed_lab = (lab[sample].reshape(-1, 3) * weights).sum(axis=0) / max(float(weights.sum()), 1e-6)
        color_dist = np.sqrt(
            ((lab[..., 0] - seed_lab[0]) / 18.0) ** 2
            + ((lab[..., 1] - seed_lab[1]) / 10.0) ** 2
            + ((lab[..., 2] - seed_lab[2]) / 10.0) ** 2
        )
        color_similarity = np.exp(-(color_dist ** 2) * 0.5)
        score_map = (0.50 * color_similarity + 0.50 * (lesionness / (float(lesionness.max()) + 1e-6))).astype(np.float32)
        score_map = cv2.GaussianBlur(score_map, (5, 5), 0)

        for quantile in (70, 75, 80, 84, 88, 91, 94):
            threshold = max(float(np.percentile(score_map, quantile)), float(score_map.max()) * 0.34)
            binary = _clean_component_mask((score_map >= threshold).astype(np.uint8) * 255)
            n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats((binary > 127).astype(np.uint8), 8)
            for label_id in range(1, n_labels):
                area = int(stats[label_id, cv2.CC_STAT_AREA])
                area_fraction = float(area / max(1, h * w))
                if area_fraction < 0.001 or area_fraction > 0.20:
                    continue
                x = int(stats[label_id, cv2.CC_STAT_LEFT])
                y = int(stats[label_id, cv2.CC_STAT_TOP])
                bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
                bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
                touches = x <= 2 or y <= 2 or x + bw >= w - 3 or y + bh >= h - 3
                cx, cy = centroids[label_id]
                seed_distance = float(np.hypot((cx - sx) / max(1, w), (cy - sy) / max(1, h)))
                if seed_distance > 0.24:
                    continue
                component = labels == label_id
                mean_score = float(score_map[component].mean())
                mean_lesionness = float(lesionness[component].mean())
                mean_dark = float(dark[component].mean())
                mean_saturation = float(saturation[component].mean())
                compactness = float(area / max(1, bw * bh))
                area_preference = math.exp(-((math.log(max(area_fraction, 1e-6)) - math.log(0.025)) ** 2) / (2 * 1.0 ** 2))
                low_contrast_penalty = 0.75 if mean_dark < 0.012 and mean_saturation < 0.50 and mean_lesionness < 0.55 else 0.0
                candidate_score = (
                    mean_score * 2.0
                    + mean_lesionness * 1.0
                    + mean_dark * 2.0
                    + mean_saturation * 0.25
                    + compactness * 0.25
                    + area_preference * 0.35
                    - seed_distance * 2.5
                    - (2.0 if touches else 0.0)
                    - low_contrast_penalty
                    + seed_priority.get(seed_label, 0.0)
                )
                candidates.append({
                    "score": float(candidate_score),
                    "seed_label": seed_label,
                    "seed": [float(sx), float(sy)],
                    "area_fraction": area_fraction,
                    "touches_search_border": bool(touches),
                    "bbox": [x, y, x + bw, y + bh],
                    "mean_score": mean_score,
                    "mean_lesionness": mean_lesionness,
                    "mean_dark": mean_dark,
                    "mean_saturation": mean_saturation,
                    "seed_distance": seed_distance,
                    "mask": (labels == label_id).astype(np.uint8) * 255,
                })

    if not candidates:
        return None, {"applied": False, "reason": "no_center_color_candidate", "search_box": search_box}

    candidates.sort(key=lambda item: item["score"], reverse=True)
    best = next((candidate for candidate in candidates if not candidate["touches_search_border"]), None)
    if best is None:
        return None, {
            "applied": False,
            "reason": "all_candidates_touch_search_border",
            "search_box": search_box,
            "best_candidate": {k: v for k, v in candidates[0].items() if k != "mask"},
        }

    mask_crop = _clean_component_mask(best["mask"])
    full_mask = np.zeros((full_h, full_w), dtype=np.uint8)
    full_mask[search_top:search_bottom, search_left:search_right] = (mask_crop > 127).astype(np.uint8) * 255
    meta = {k: v for k, v in best.items() if k != "mask"}
    meta.update({
        "applied": True,
        "source": "center_color_roi_edge_fallback",
        "search_box": search_box,
        "original_roi_box": crop_box,
        "candidate_count": len(candidates),
    })
    return full_mask, meta


def detector_component_ellipse_mask(full_size, meta, expand=1.35, min_diameter_frac=0.08):
    """Build a conservative ellipse from the detector component bbox."""
    full_w, full_h = full_size
    component_box = meta.get("component_box") or meta.get("box")
    if not component_box:
        return np.zeros((full_h, full_w), dtype=np.uint8)

    left, top, right, bottom = [int(v) for v in component_box]
    cx = (left + right) / 2.0
    cy = (top + bottom) / 2.0
    min_diameter = max(6.0, min(full_w, full_h) * min_diameter_frac)
    width = max(min_diameter, (right - left) * expand)
    height = max(min_diameter, (bottom - top) * expand)
    half = max(width, height) / 2.0

    x0 = int(round(max(0, cx - half)))
    y0 = int(round(max(0, cy - half)))
    x1 = int(round(min(full_w, cx + half)))
    y1 = int(round(min(full_h, cy + half)))
    mask = np.zeros((full_h, full_w), dtype=np.uint8)
    if x1 <= x0 or y1 <= y0:
        return mask

    center = (int(round(cx)), int(round(cy)))
    axes = (max(3, int(round((x1 - x0) / 2.0))), max(3, int(round((y1 - y0) / 2.0))))
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, thickness=-1)
    return mask
