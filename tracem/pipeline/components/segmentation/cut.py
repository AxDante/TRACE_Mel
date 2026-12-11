import os
import tempfile

# pymatting/numba can fail to import when site-packages is not writable.
# Keep its compiled cache in a predictable writable location for CLI/server runs.
os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "tracem_numba_cache"))

import numpy as np
import torch
import torch.nn.functional as F
from torchvision import transforms
import cv2
from PIL import Image

from .cutseg_utils import resize_pil
from .object_discovery import detect_box
from .preprocessing import is_dermoscopic_vignette, remove_padding
from .spectral import graph_laplacian, laplacian_modes, pixel_affinity

try:
    from services.device_utils import choose_torch_device
except ImportError:
    choose_torch_device = None

def calculate_roundness(mask_np):
    """Calculates roundness of the largest component in a mask."""
    if mask_np is None or np.sum(mask_np) == 0: return 0.0
    mask_8u = (mask_np > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_8u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return 0.0
    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    perimeter = cv2.arcLength(cnt, True)
    if perimeter == 0: return 0.0
    roundness = (4 * np.pi * area) / (perimeter ** 2)
    return float(min(1.0, roundness))


def cut_postprocess(feat, image, I_resize, w, h, feat_w, feat_h, patch_size, cpu=False, laplacian="comb", I_new=None, use_fallback=False, selection_mode="heuristic"):
    feats_t = torch.t(feat)
    H_patch, W_patch = image.size[0] // patch_size, image.size[1] // patch_size
    img_low = np.array(image.resize((H_patch, W_patch), Image.BILINEAR)) / 255.0
    W_feat = (feats_t @ feats_t.T); W_feat = (W_feat * (W_feat > 0)); W_feat = W_feat / (W_feat.max() + 1e-12)
    W_color = pixel_affinity(img_low, neighbors=(20, 10, 5), spatial_weights=(0.1, 1.0, 2.0))
    W_comb = W_feat.cpu().numpy() + (np.array(W_color.todense()) * 5.0)
    L, D = graph_laplacian(W_comb, mode=laplacian)
    eigenvecs = laplacian_modes(L, D, count=5)
    
    dims, scales, init_size = [feat_h, feat_w], [patch_size, patch_size], [h, w]
    is_derm = is_dermoscopic_vignette(I_new)

    img_low_u8 = np.clip(img_low * 255.0, 0, 255).astype(np.uint8)
    lab_low = cv2.cvtColor(img_low_u8, cv2.COLOR_RGB2LAB)
    hsv_low = cv2.cvtColor(img_low_u8, cv2.COLOR_RGB2HSV)

    def candidate_geometry(mask):
        mask_bool = mask.astype(bool)
        gh, gw = mask_bool.shape
        area = float(np.mean(mask_bool))
        out = {
            'area': area,
            'bbox_area': 0.0,
            'bbox_long_short_ratio': 0.0,
            'edge_touch_count': 0,
            'edge_mask_fraction': 0.0,
            'centroid_distance': 1.0,
            'ring_minus_mask_l': 0.0,
            'mask_minus_ring_saturation': 0.0,
        }
        if not mask_bool.any():
            return out

        ys, xs = np.where(mask_bool)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        bw = x1 - x0 + 1
        bh = y1 - y0 + 1
        edge_touch_count = (
            int(y0 <= 0)
            + int(y1 >= gh - 1)
            + int(x0 <= 0)
            + int(x1 >= gw - 1)
        )
        boundary = np.concatenate([
            mask_bool[0, :],
            mask_bool[-1, :],
            mask_bool[:, 0],
            mask_bool[:, -1],
        ])
        cx = float(xs.mean()) / max(1, gw - 1)
        cy = float(ys.mean()) / max(1, gh - 1)
        center_distance = float(np.hypot(cx - 0.5, cy - 0.5) / np.hypot(0.5, 0.5))

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        dilated = cv2.dilate(mask_bool.astype(np.uint8), kernel, iterations=2).astype(bool)
        ring = dilated & ~mask_bool
        if not ring.any():
            ring = ~mask_bool

        mask_l = float(np.mean(lab_low[..., 0][mask_bool])) / 255.0
        ring_l = float(np.mean(lab_low[..., 0][ring])) / 255.0 if ring.any() else mask_l
        mask_s = float(np.mean(hsv_low[..., 1][mask_bool])) / 255.0
        ring_s = float(np.mean(hsv_low[..., 1][ring])) / 255.0 if ring.any() else mask_s

        out.update({
            'bbox_area': float((bw * bh) / max(1, gh * gw)),
            'bbox_long_short_ratio': float(max(bw, bh) / max(1, min(bw, bh))),
            'edge_touch_count': edge_touch_count,
            'edge_mask_fraction': float(np.mean(boundary)),
            'centroid_distance': center_distance,
            'ring_minus_mask_l': ring_l - mask_l,
            'mask_minus_ring_saturation': mask_s - ring_s,
        })
        return out

    def candidate_qc_flags(candidate):
        area = candidate['area']
        bbox_area = candidate['bbox_area']
        flags = []
        if area <= 0.0:
            flags.append('empty')
        elif area < 0.006:
            flags.append('too_small')
        if area > 0.54 or bbox_area > 0.78:
            flags.append('too_large')
        elif area > 0.46 or bbox_area > 0.70:
            flags.append('large')
        if area > 0.03 and candidate['edge_touch_count'] >= 2:
            flags.append('edge_touch')
        if area > 0.025 and candidate['ring_minus_mask_l'] < 0.015 and candidate['mask_minus_ring_saturation'] < 0.025:
            flags.append('low_contrast')
        if area > 0.08 and candidate['edge_mask_fraction'] > 0.28:
            flags.append('border_connected')
        return flags

    def candidate_qc_score(candidate):
        area = candidate['area']
        bbox_area = candidate['bbox_area']
        score = 0.70 * candidate['rnd']
        if 0.012 <= area <= 0.46:
            score += 0.65
        elif area < 0.012:
            score -= 1.40
        score -= max(0.0, area - 0.40) * 4.0
        score -= max(0.0, bbox_area - 0.62) * 3.5
        score -= candidate['edge_touch_count'] * 0.65
        score -= candidate['edge_mask_fraction'] * 1.4
        score -= candidate['centroid_distance'] * 0.25
        score += float(np.clip(candidate['ring_minus_mask_l'] * 7.0, -1.6, 1.6))
        score += float(np.clip(candidate['mask_minus_ring_saturation'] * 1.8, -0.5, 0.5))
        score -= len(candidate['qc_flags']) * 1.2
        if 'too_small' in candidate['qc_flags']:
            score -= 1.2
        if 'too_large' in candidate['qc_flags']:
            score -= 1.4
        return float(score)

    def build_candidate(vec_idx, ev_signed, flipped):
        bip = ev_signed > np.mean(ev_signed)
        seed = np.argmax(ev_signed)
        bip_res = bip.reshape(dims).astype(float)
        _, _, _, cc = detect_box(bip_res, seed, dims, scales=scales, initial_im_size=init_size)
        cc_mask = np.zeros(dims)
        cc_mask[cc[0], cc[1]] = 1
        candidate = {
            'vec_idx': vec_idx,
            'cc': cc,
            'mask': cc_mask,
            'rnd': calculate_roundness(cc_mask),
            'flipped': bool(flipped),
        }
        candidate.update(candidate_geometry(cc_mask))
        candidate['qc_flags'] = candidate_qc_flags(candidate)
        candidate['qc_score'] = candidate_qc_score(candidate)
        return candidate
    
    def process_ev(vec_idx, is_dermoscopic_mode=False):
        ev = eigenvecs[vec_idx].numpy()
        avg = np.mean(ev)
        bip = ev > avg
        is_flipped = False

        bip_view = bip.reshape(dims)
        boundary = np.concatenate([bip_view[0,:], bip_view[-1,:], bip_view[:,0], bip_view[:,-1]])
        boundary_ratio = np.mean(boundary)

        # Check 1: Border check 

        # Dermoscopic images often split into border (A), skin (B), and lesion (C). 
        # Since eigenvector sign is arbitrary, flip border-heavy positives.
        if is_dermoscopic_mode and vec_idx == 2:
            # EV2 often separates lesion from skin; prefer the center-positive
            # sign as a weak lesion prior.
            cy, cx = dims[0]//2, dims[1]//2
            win = bip_view[max(0,cy-1):cy+2, max(0,cx-1):cx+2]
            if np.mean(win) < 0.5: # Dark center
                ev = -ev; bip = np.logical_not(bip); is_flipped = True
        else:
            # Border-heavy EV1 usually means A or A+B; after flipping it becomes
            # either B+C or C.
            if boundary_ratio > 0.45:
                ev = -ev; bip = np.logical_not(bip); is_flipped = True

        return build_candidate(vec_idx, ev, is_flipped)

    ev1 = process_ev(1, is_derm)
    ev2 = process_ev(2, is_derm) if len(eigenvecs) > 2 else None

    decision_vars = {
        'is_dermoscopic': bool(is_derm),
        'ev1_roundness': ev1['rnd'],
        'ev2_roundness': ev2['rnd'] if ev2 else 0.0,
        'ev1_area': ev1['area'],
        'ev2_area': ev2['area'] if ev2 else 0.0,
        'ev1_bbox_area': ev1['bbox_area'],
        'ev2_bbox_area': ev2['bbox_area'] if ev2 else 0.0,
        'ev1_edge_touch_count': ev1['edge_touch_count'],
        'ev2_edge_touch_count': ev2['edge_touch_count'] if ev2 else 0,
        'ev1_ring_minus_mask_l': ev1['ring_minus_mask_l'],
        'ev2_ring_minus_mask_l': ev2['ring_minus_mask_l'] if ev2 else 0.0,
        'ev1_qc_score': ev1['qc_score'],
        'ev2_qc_score': ev2['qc_score'] if ev2 else 0.0,
        'ev1_qc_flags': ev1['qc_flags'],
        'ev2_qc_flags': ev2['qc_flags'] if ev2 else [],
        'ev1_flipped': ev1['flipped'],
        'ev2_flipped': ev2['flipped'] if ev2 else False,
        'used_ev2': False,
        'no_valid_mask': False,
        'selected_ev_index': 1,
        'selected_ev_flipped': ev1['flipped'],
        'selected_qc_flags': ev1['qc_flags'],
        'selected_qc_score': ev1['qc_score'],
        'selection_mode': selection_mode
    }

    final_cc = ev1['cc']
    final_candidate = ev1

    def choose_roundness_candidate():
        candidate = ev1
        used_ev2 = False
        no_valid = False
        if ev2:
            if is_derm and ev1['flipped'] and ev1['area'] > 0.38:
                candidate = ev2
                used_ev2 = True
            elif ev1['rnd'] > 0.5 and ev2['rnd'] > 0.5:
                candidate = ev1
            else:
                valid_options = []
                if ev1['rnd'] > 0.5:
                    valid_options.append((ev1['rnd'], ev1))
                if ev2['rnd'] > 0.5:
                    valid_options.append((ev2['rnd'], ev2))
                if not valid_options:
                    no_valid = True
                    if ev2['rnd'] > ev1['rnd']:
                        candidate = ev2
                        used_ev2 = True
                else:
                    valid_options.sort(key=lambda x: x[0], reverse=True)
                    candidate = valid_options[0][1]
                    used_ev2 = candidate['vec_idx'] == 2
        return candidate, used_ev2, no_valid

    # Check 2: Roundness check
    
    if selection_mode == "lesion_qc":
        roundness_candidate, roundness_used_ev2, roundness_no_valid = choose_roundness_candidate()
        candidates = []
        for vec_idx in range(1, min(len(eigenvecs), 5)):
            ev = eigenvecs[vec_idx].numpy()
            candidates.append(build_candidate(vec_idx, ev, False))
            candidates.append(build_candidate(vec_idx, -ev, True))
        candidates.sort(key=lambda c: (len(c['qc_flags']), -c['qc_score']))

        if not roundness_candidate['qc_flags']:
            final_candidate = roundness_candidate
            decision_vars['lesion_qc_action'] = 'kept_roundness'
            decision_vars['no_valid_mask'] = roundness_no_valid
        else:
            admissible = [
                c for c in candidates
                if 'too_small' not in c['qc_flags']
                and not (c['area'] < 0.025 and roundness_candidate['area'] > 0.18)
            ]
            final_candidate = (admissible or candidates)[0]
            decision_vars['lesion_qc_action'] = 'replaced_roundness'
            decision_vars['roundness_qc_flags'] = roundness_candidate['qc_flags']
            decision_vars['roundness_qc_score'] = roundness_candidate['qc_score']
        final_cc = final_candidate['cc']
        decision_vars['used_ev2'] = final_candidate['vec_idx'] == 2
        decision_vars['no_valid_mask'] = bool(final_candidate['qc_flags'])
        decision_vars['selected_ev_index'] = int(final_candidate['vec_idx'])
        decision_vars['selected_ev_flipped'] = bool(final_candidate['flipped'])
        decision_vars['selected_qc_flags'] = final_candidate['qc_flags']
        decision_vars['selected_qc_score'] = final_candidate['qc_score']
        decision_vars['candidate_scores'] = [
            {
                'ev': int(c['vec_idx']),
                'flipped': bool(c['flipped']),
                'area': c['area'],
                'bbox_area': c['bbox_area'],
                'edge_touch_count': c['edge_touch_count'],
                'contrast_l': c['ring_minus_mask_l'],
                'roundness': c['rnd'],
                'qc_flags': c['qc_flags'],
                'qc_score': c['qc_score'],
            }
            for c in candidates
        ]

    elif selection_mode == "roundness" and ev2:
        # If flipped EV1 is large, it is often B+C rather than the lesion; EV2
        # may isolate C better. However there is a caveat that large true lesions 
        # can also be EV1 (use of 0.38 here may need to be adjusted)
        if is_derm and ev1['flipped'] and ev1['area'] > 0.38:
            decision_vars['used_ev2'] = True
            final_cc = ev2['cc']
            final_candidate = ev2
        # priortize EV1 roundness (this is generic case and not dermascopic only)
        elif ev1['rnd'] > 0.5 and ev2['rnd'] > 0.5:
            final_cc = ev1['cc']
            decision_vars['used_ev2'] = False
        else:
            valid_options = []
            if ev1['rnd'] > 0.5: valid_options.append((ev1['rnd'], 1, ev1['cc']))
            if ev2['rnd'] > 0.5: valid_options.append((ev2['rnd'], 2, ev2['cc']))
            
            if not valid_options:
                # Low-confidence fallback: choose the relatively rounder mask.
                decision_vars['no_valid_mask'] = True
                if ev2['rnd'] > ev1['rnd']:
                    decision_vars['used_ev2'] = True; final_cc = ev2['cc']; final_candidate = ev2
                else:
                    final_cc = ev1['cc']
            else:
                # Prefer compact masks over elongated border/background pieces.
                valid_options.sort(key=lambda x: x[0], reverse=True)
                if valid_options[0][1] == 2:
                    decision_vars['used_ev2'] = True; final_cc = ev2['cc']; final_candidate = ev2
                else:
                    final_cc = ev1['cc']
                
    elif selection_mode == "heuristic" and use_fallback and ev2:
        if is_derm:
            gray = cv2.resize(cv2.cvtColor(np.array(I_new), cv2.COLOR_RGB2GRAY), (feat_w, feat_h))
            # Large, not-darker EV1 is more likely B+C than C; try EV2.
            if (np.mean(gray[ev1['mask']==1]) >= np.mean(gray[ev1['mask']==0])) and (ev1['area'] > 0.3):
                decision_vars['used_ev2'] = True; final_cc = ev2['cc']; final_candidate = ev2
        else:
            # Non-dermoscopic fallback: use EV2 only if EV1 is irregular.
            if (ev1['rnd'] < 0.3 and ev2['rnd'] > ev1['rnd'] + 0.15) or (ev1['rnd'] < 0.1 and ev2['rnd'] > 0.2):
                decision_vars['used_ev2'] = True; final_cc = ev2['cc']; final_candidate = ev2

    if selection_mode != "lesion_qc":
        decision_vars['selected_ev_index'] = int(final_candidate['vec_idx'])
        decision_vars['selected_ev_flipped'] = bool(final_candidate['flipped'])
        decision_vars['selected_qc_flags'] = final_candidate['qc_flags']
        decision_vars['selected_qc_score'] = final_candidate['qc_score']

    pseudo = np.zeros(dims); pseudo[final_cc[0], final_cc[1]] = 1
    bipartition = F.interpolate(torch.from_numpy(pseudo).unsqueeze(0).unsqueeze(0), size=init_size, mode='nearest').squeeze().numpy()
    return bipartition, None, I_new, eigenvecs, decision_vars

def cut(img_path, backbone, patch_size, fixed_size=480, cpu=False, laplacian="comb", use_fallback=True, selection_mode="heuristic"):
    I = Image.open(img_path).convert('RGB')
    I, padding_removed, _ = remove_padding(I)
    I_new = I.resize((int(fixed_size), int(fixed_size)), Image.LANCZOS)
    I_resize, w, h, feat_w, feat_h = resize_pil(I_new, patch_size)
    tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])(I_resize).unsqueeze(0)
    if not cpu and torch.cuda.is_available():
        device = torch.device(choose_torch_device("auto") if choose_torch_device else "cuda")
        backbone.to(device)
        tensor = tensor.to(device)
    with torch.no_grad(): feat = backbone(tensor)[0]
    mask, _, img, eigs, d_vars = cut_postprocess(feat, I_resize, I_resize, w, h, feat_w, feat_h, patch_size, cpu, laplacian, I_new, use_fallback, selection_mode)
    d_vars['padding_removed'] = padding_removed
    return mask, None, img, eigs, d_vars
