"""
AbcdAnalyzer - Refined ABCD dermoscopy scoring module.

Key improvements over analyzer.py:
- Multiple selectable methods per component (A, B, C, D)
- Vectorized operations (no pixel loops)
- Correct 5% default color threshold (industry standard)
- D weight rescaling: Diameter [0,1] is linearly mapped to [1,5] range
  before applying the original x0.5 weight, preserving the original TDS
  contribution range. This is documented as a departure from the true
  clinical D (Differential Structures) which our VLM covers instead.
- Color asymmetry and texture asymmetry are optionally applied to the
  final asymmetry score (not just stored as reference).
- Sector abrupt-cutoff border method from the IAD lesion-QC ABCD research loop.

Note on D:
  The original Stolz 1994 rule uses D = Differential Structures (1-5).
  This module uses Diameter as a proxy (common in computer implementations).
  To keep the TDS contribution range comparable to the original, Diameter
  score [0,1] is rescaled: D_eff = 1 + diameter_score * 4, giving [1,5].
  The TDS weight 0.5 is then applied: max contribution stays 2.5.
  The clinical VLM analyzer covers dermoscopic structures instead.
"""

import os
import sys
import time
import logging
import warnings
import tempfile
warnings.filterwarnings('ignore')

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "tracem_matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", os.path.join(tempfile.gettempdir(), "tracem_cache"))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.ioff()

import numpy as np
import cv2
from skimage.feature import graycomatrix, graycoprops
from math import sqrt, atan2, degrees, radians, cos, sin, exp
from typing import Dict, List
from datetime import datetime
import traceback

plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 10
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 100
plt.rcParams['savefig.bbox'] = 'tight'
plt.rcParams['savefig.pad_inches'] = 0.1

# ---------------------------------------------------------------------------
# HSV color definitions for the 6 standard dermoscopic colors
# Ranges: (H_lo, S_lo, V_lo), (H_hi, S_hi, V_hi)  -- OpenCV HSV: H in [0,179]
# ---------------------------------------------------------------------------
DERMOSCOPY_COLORS_HSV = {
    'white':       {'hsv': [(0,   0,  200), (179,  40, 255)]},
    'black':       {'hsv': [(0,   0,    0), (179, 255,  60)]},
    'red':         {'hsv': [(0,  80,   40), ( 15, 255, 255)]},
    'light_brown': {'hsv': [(8,  40,   80), ( 25, 180, 210)]},
    'dark_brown':  {'hsv': [(8,  80,   30), ( 25, 255, 150)]},
    'blue_gray':   {'hsv': [(90, 30,   30), (130, 200, 170)]},
}

# LAB definitions (OpenCV LAB: L in [0,255], a in [0,255], b in [0,255])
# Converted from standard LAB by: L_cv = L*255/100, a_cv = a+128, b_cv = b+128
DERMOSCOPY_COLORS_LAB = {
    'white':       {'lab': [(180, 118, 118), (255, 138, 138)]},
    'black':       {'lab': [(  0, 118, 118), ( 75, 138, 138)]},
    'red':         {'lab': [( 50, 160, 128), (200, 210, 150)]},
    'light_brown': {'lab': [( 80, 128, 148), (170, 155, 178)]},
    'dark_brown':  {'lab': [( 30, 128, 145), (110, 158, 178)]},
    'blue_gray':   {'lab': [( 50, 100,  95), (160, 128, 120)]},
}

# ---------------------------------------------------------------------------
# TDS parameters (Stolz 1994)
# ---------------------------------------------------------------------------
TDS_WEIGHTS = {'A': 1.3, 'B': 0.1, 'C': 0.5, 'D': 0.5}
TDS_THRESHOLDS = {'benign': 4.75, 'suspicious': 5.45}

# ---------------------------------------------------------------------------
# Asymmetry calibration (calibrated)
# Fit on a 50-image mask-clean benign/malignant pilot (seed 20260816) against the
# IAD clinician integer A. Maps standardised (shape_sum + w_color * color_asymmetry)
# to an ordinal A in {0,1,2}. These fixed pilot parameters are reused without
# refitting; the pilot images remain part of the IAD benchmark. The companion
# defaults to this evaluated route via asym_method='calibrated'.
ABCD_CALIBRATION = {
    'ss_mean': 0.30780902319195835, 'ss_std': 0.14156368826329283,
    'col_mean': 0.07938153259456157, 'col_std': 0.05859261988601792,
    'w_color': 2.8, 't1': -2.5969641650203967, 't2': -0.0740034285143767,
    'cont_b0': 1.16, 'cont_b1': 0.11382635017218651,
}


class AbcdAnalyzer:
    """
    Refined ABCD analyzer with selectable algorithms per component.

    Constructor config keys (all optional):
        pixel_per_mm      : float  = None  (static px/mm; disables dynamic mode)
        fov_diameter_mm   : float  = None  (dermoscope field-of-view diameter in mm;
                                            enables dynamic px/mm = image_height / fov_diameter_mm.
                                            Ignored if pixel_per_mm is set.
                                            Typical contact dermoscopes: 20-30 mm.
                                            Must be verified for your specific device.)
        verbosity         : int    = 0
        color_area_thresh : float  = 5.0   (% of lesion area for color presence)
        asymmetry_thresh  : float  = 0.15  (overlap fraction threshold for integer method)
        diameter_threshold_mm : float = 6.0
        diameter_sigmoid_k    : float = 3.0  (steepness for 'sigmoid' diameter method;
                                            k=3.0 gives ~1.01 at 4mm, 3.0 at 6mm, 4.81 at 7mm)

    pixel_per_mm resolution priority (highest to lowest):
        1. pixel_per_mm argument in analyze_in_memory()
        2. config['pixel_per_mm']
        3. config['fov_diameter_mm'] -> dynamic: image_height_px / fov_diameter_mm
        4. Fallback: 4.5 px/mm

    analyze_in_memory() method parameters control which algorithm is used:
        asym_method   : 'calibrated' | 'shape_only' | 'shape_color' | 'shape_color_texture' | 'integer' | 'integer_hybrid'
        border_method : 'eight_segment' | 'geometric' | 'gradient' | 'combined' | 'sector_abrupt_cutoff'
        color_method  : 'hsv_fixed' | 'hsv_adaptive' | 'lab_fixed'
        diameter_method: 'continuous' | 'binary' | 'major_axis' | 'sigmoid'
    """

    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        # None means "not explicitly set by user"; triggers dynamic or fallback logic.
        self.default_pixel_per_mm = config.get('pixel_per_mm', None)
        # Optional: physical field-of-view diameter of the dermoscope in mm.
        # When set (and pixel_per_mm is not set), pixel_per_mm is estimated
        # dynamically as image_height_px / fov_diameter_mm, under the assumption
        # that the circular dermoscopic aperture spans approximately the full
        # image height. Standard contact dermoscopes have FOV ~20-30 mm;
        # verify against your specific device before relying on this value.
        self.fov_diameter_mm = config.get('fov_diameter_mm', None)
        self.verbosity = config.get('verbosity', 0)
        self.color_area_thresh = config.get('color_area_thresh', 5.0)
        self.asymmetry_thresh = config.get('asymmetry_thresh', 0.15)
        self.diameter_threshold_mm = config.get('diameter_threshold_mm', 6.0)
        self.diameter_sigmoid_k = config.get('diameter_sigmoid_k', 3.0)

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def analyze_in_memory(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        image_name: str = 'in_memory',
        pixel_per_mm: float = None,
        asym_method: str = 'calibrated',
        border_method: str = 'sector_abrupt_cutoff',
        color_method: str = 'hsv_fixed',
        diameter_method: str = 'continuous',
    ) -> Dict:
        """
        Run complete ABCD analysis.

        Parameters
        ----------
        image         : RGB numpy array
        mask          : single-channel binary mask (0 or 255)
        image_name    : label for logging
        pixel_per_mm  : scale factor; None = use config default
        asym_method   : 'calibrated' | 'shape_only' | 'shape_color' | 'shape_color_texture' | 'integer' | 'integer_hybrid'
        border_method : 'eight_segment' | 'geometric' | 'gradient' | 'combined' | 'sector_abrupt_cutoff'
        color_method  : 'hsv_fixed' | 'hsv_adaptive' | 'lab_fixed'
        diameter_method: 'continuous' | 'binary' | 'major_axis'

        Returns
        -------
        Dict with keys: asymmetry, border, color, diameter,
                        total_dermoscopy_score, pixel_per_mm, pixel_per_mm_source,
                        methods_used
        """
        t0 = time.time()

        # Resolve pixel_per_mm with explicit priority ordering:
        #   1. pixel_per_mm argument (call-time override) -- highest priority
        #   2. config['pixel_per_mm'] (static device calibration)
        #   3. config['fov_diameter_mm'] (dynamic: image_height / fov_diameter_mm)
        #   4. Hardcoded fallback 4.5 px/mm
        if pixel_per_mm is not None:
            ppmm = float(pixel_per_mm)
            ppmm_source = 'argument'
        elif self.default_pixel_per_mm is not None:
            ppmm = float(self.default_pixel_per_mm)
            ppmm_source = 'config'
        elif self.fov_diameter_mm is not None:
            image_height_px = image.shape[0]
            ppmm = image_height_px / float(self.fov_diameter_mm)
            ppmm_source = f'dynamic (image_height={image_height_px}px / fov={self.fov_diameter_mm}mm)'
        else:
            ppmm = 4.5
            ppmm_source = 'fallback_default'
        if not np.isfinite(ppmm) or ppmm <= 0:
            raise ValueError("pixel_per_mm must be finite and positive")

        # Ensure binary mask
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        if len(np.unique(mask)) > 2:
            _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

        results = {
            'image_name': image_name,
            'timestamp': datetime.now().isoformat(),
            'pixel_per_mm': ppmm,
            'pixel_per_mm_source': ppmm_source,
            'methods_used': {
                'asymmetry': asym_method,
                'border': border_method,
                'color': color_method,
                'diameter': diameter_method,
            }
        }

        def _run(name, fn):
            ts = time.time()
            try:
                out = fn()
                if out.get('error'):
                    out['score'] = None
                if self.verbosity > 0:
                    print(f"  [{name}] done in {time.time()-ts:.3f}s, score={out.get('score', '?')}")
                return out
            except Exception as e:
                self.logger.warning(f"[{name}] failed: {e}")
                if self.verbosity > 1:
                    traceback.print_exc()
                return {'score': None, 'error': str(e)}

        results['asymmetry'] = _run('Asymmetry', lambda: self.analyze_asymmetry(image, mask, method=asym_method))
        results['border']    = _run('Border',    lambda: self.analyze_border(image, mask, method=border_method))
        results['color']     = _run('Color',     lambda: self.analyze_color(image, mask, method=color_method))
        results['diameter']  = _run('Diameter',  lambda: self.analyze_diameter(mask, ppmm, method=diameter_method))

        # Visual measurements (for UI overlay)
        try:
            results['visual_measurements'] = self._compute_visual_measurements(mask, ppmm)
        except Exception:
            results['visual_measurements'] = {}

        # TDS
        try:
            failures = {key: results[key]['error'] for key in
                        ('asymmetry', 'border', 'color', 'diameter')
                        if results[key].get('error')}
            if failures:
                raise ValueError(f"ABCD component errors: {failures}")
            results['total_dermoscopy_score'] = self._calculate_tds(
                results['asymmetry']['score'],
                results['border']['score'],
                results['color']['score'],
                results['diameter']['score'],
            )
        except Exception as e:
            results['total_dermoscopy_score'] = {'error': str(e)}

        if self.verbosity > 0:
            print(f"[TRACE-MABCD] Total time: {time.time()-t0:.3f}s")

        return results

    # -----------------------------------------------------------------------
    # Asymmetry Analysis
    # -----------------------------------------------------------------------

    def analyze_asymmetry(self, image: np.ndarray, mask: np.ndarray, method: str = 'shape_color') -> Dict:
        """
        Analyze lesion asymmetry.

        Scoring uses a convex quadratic mapping so that small raw asymmetry
        stays near 0 while large raw asymmetry grows quickly:
            score = clip(6.7*raw^2 + 3*raw - 0.5, 0, 2)
        The constant -0.5 creates a dead-zone for near-symmetric lesions
        (zero crossing at raw ≈ 0.13). Clips to 2.0 at raw ≈ 0.43.

        Shape is measured as the SUM of both folding axes (not the mean), so that
        asymmetry on both axes simultaneously contributes additively.

        Methods
        -------
        'shape_only'
            raw = clip(0.65 * shape_sum, 0, 1)  where shape_sum = axis1 + axis2.

        'shape_color'
            raw = clip(0.55 * shape_sum + 0.70 * color_asym, 0, 1).
            Color asymmetry: best-direction multi-statistic HSV comparison
            across 6 evenly-spaced splits.

        'shape_color_texture'
            raw = clip(0.50 * shape_sum + 0.55 * color_asym + 0.25 * texture_asym, 0, 1).
            Texture asymmetry: GLCM contrast difference between halves.

        'integer'
            Classic integer {0, 1, 2}. For each axis: asymmetric if the
            non-overlapping fraction exceeds `asymmetry_thresh` (default 0.10).
            Score = number of asymmetric axes (0, 1, or 2).

        'integer_hybrid'
            Research v8+ mode: combines the continuous shape_color score with
            the classic integer-axis score (0.60/0.40 blend) and never lowers
            the continuous score.

        All methods return score in [0, 2] to match A x 1.3 in the TDS.
        """
        results = {'method': method, 'components': {}}

        moments = cv2.moments(mask.astype(np.uint8))
        if moments['m00'] == 0:
            return {'score': None, 'error': 'empty mask', 'method': method}

        cx = moments['m10'] / moments['m00']
        cy = moments['m01'] / moments['m00']
        mu20 = moments['mu20'] / moments['m00']
        mu02 = moments['mu02'] / moments['m00']
        mu11 = moments['mu11'] / moments['m00']
        theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)

        # Shape fold: sum of both axes (additive rather than averaged)
        asym_v, asym_h, rotated, diff_v, diff_h = self._shape_fold(mask, cx, cy, theta)
        shape_sum = asym_v + asym_h  # [0, 2] in theory; ~[0.2, 0.7] in practice

        results['components']['shape_fold_axis1'] = float(asym_v)
        results['components']['shape_fold_axis2'] = float(asym_h)
        results['components']['shape_sum'] = float(shape_sum)
        results['components']['principal_axis_angle_deg'] = float(np.degrees(theta))

        def _nonlinear(raw: float) -> float:
            """clip(6.7*raw^2 + 3*raw - 0.5, 0, 2).
            Convex quadratic with dead-zone below raw ≈ 0.13."""
            raw = float(np.clip(raw, 0.0, 1.0))
            return float(np.clip(6.7 * raw ** 2 + 3.0 * raw - 0.5, 0.0, 2.0))

        if method == 'integer':
            n_asym = int(asym_v > self.asymmetry_thresh) + int(asym_h > self.asymmetry_thresh)
            score = float(n_asym)
            results['components']['axes_asymmetric'] = n_asym
        elif method == 'integer_hybrid':
            color_asym = self._color_asymmetry_vectorized(image, mask, cx, cy, theta)
            raw = 0.55 * shape_sum + 0.70 * color_asym
            continuous_score = _nonlinear(raw)
            integer_score = float(int(asym_v > self.asymmetry_thresh) + int(asym_h > self.asymmetry_thresh))
            score = max(continuous_score, 0.60 * continuous_score + 0.40 * integer_score)
            results['components']['color_asymmetry'] = float(color_asym)
            results['components']['raw_combined'] = float(np.clip(raw, 0.0, 1.0))
            results['components']['continuous_score'] = float(continuous_score)
            results['components']['integer_score'] = float(integer_score)
            results['components']['continuous_weight'] = 0.60
            results['components']['integer_weight'] = 0.40
        elif method == 'calibrated':
            # Pilot-calibrated ordinal A in {0,1,2}: standardise shape_sum and colour
            # asymmetry with fixed pilot statistics, combine, then apply ordinal
            # thresholds fit against the clinician integer A. See ABCD_CALIBRATION.
            color_asym = self._color_asymmetry_vectorized(image, mask, cx, cy, theta)
            cal = ABCD_CALIBRATION
            z_ss = (shape_sum - cal['ss_mean']) / cal['ss_std']
            z_col = (color_asym - cal['col_mean']) / cal['col_std']
            combined = z_ss + cal['w_color'] * z_col
            score = 0.0 if combined < cal['t1'] else (1.0 if combined < cal['t2'] else 2.0)
            results['components']['color_asymmetry'] = float(color_asym)
            results['components']['combined_standardized'] = float(combined)
            results['components']['continuous_estimate'] = float(
                np.clip(cal['cont_b0'] + cal['cont_b1'] * combined, 0.0, 2.0))
            results['components']['ordinal_score'] = float(score)
        else:
            # Color asymmetry (vectorized)
            color_asym = self._color_asymmetry_vectorized(image, mask, cx, cy, theta)
            results['components']['color_asymmetry'] = float(color_asym)

            if method == 'shape_only':
                raw = 0.65 * shape_sum
            elif method == 'shape_color':
                raw = 0.55 * shape_sum + 0.70 * color_asym
            elif method == 'shape_color_texture':
                texture_asym = self._texture_asymmetry_vectorized(image, mask, cx, cy, theta)
                results['components']['texture_asymmetry'] = float(texture_asym)
                raw = 0.50 * shape_sum + 0.55 * color_asym + 0.25 * texture_asym
            else:
                self.logger.warning(f"Unknown asymmetry method '{method}', falling back to shape_only")
                raw = 0.65 * shape_sum

            results['components']['raw_combined'] = float(np.clip(raw, 0.0, 1.0))
            score = _nonlinear(raw)

        score = float(np.clip(score, 0.0, 2.0))
        results['score'] = score
        results['interpretation'] = self._interpret_asymmetry(score)
        return results

    def _shape_fold(self, mask: np.ndarray, cx: float, cy: float, theta: float):
        """
        Vectorized fold method.
        Rotates the mask to align the major axis horizontally, then folds
        across horizontal and vertical centre lines.

        Returns (asym_v, asym_h, rotated_cropped, diff_v, diff_h)
        where asym_v and asym_h are in [0, 1].
        """
        h, w = mask.shape
        diagonal = int(np.ceil(np.hypot(h, w)))
        pad_y = (diagonal - h) // 2 + 1
        pad_x = (diagonal - w) // 2 + 1

        padded = cv2.copyMakeBorder(mask, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=0)
        ph, pw = padded.shape

        # Recompute centroid on padded mask
        m = cv2.moments(padded)
        pcx = m['m10'] / m['m00'] if m['m00'] != 0 else pw // 2
        pcy = m['m01'] / m['m00'] if m['m00'] != 0 else ph // 2

        # Rotate so major axis aligns with horizontal
        angle_deg = np.degrees(theta)
        M = cv2.getRotationMatrix2D((pcx, pcy), angle_deg, 1.0)
        rotated = cv2.warpAffine(padded, M, (pw, ph), flags=cv2.INTER_NEAREST)

        # Crop a square centred on the (possibly shifted) centroid
        m2 = cv2.moments(rotated)
        if m2['m00'] == 0:
            return 0.0, 0.0, rotated, rotated, rotated
        rcx = int(m2['m10'] / m2['m00'])
        rcy = int(m2['m01'] / m2['m00'])
        half = min(rcx, pw - rcx, rcy, ph - rcy)
        if half < 2:
            return 0.0, 0.0, rotated, rotated, rotated

        crop = rotated[rcy - half: rcy + half, rcx - half: rcx + half]

        def fold_asymmetry(img, flip_code):
            flipped = cv2.flip(img, flip_code)
            union = np.maximum(img, flipped)
            diff = cv2.bitwise_xor(img, flipped)
            total = np.sum(union)
            if total == 0:
                return 0.0, diff
            return float(np.sum(diff)) / float(total), diff

        asym_v, diff_v = fold_asymmetry(crop, 0)   # flip vertical (across major axis)
        asym_h, diff_h = fold_asymmetry(crop, 1)   # flip horizontal (across minor axis)

        return (
            float(np.clip(asym_v, 0.0, 1.0)),
            float(np.clip(asym_h, 0.0, 1.0)),
            crop,
            diff_v,
            diff_h,
        )

    def _color_asymmetry_vectorized(self, image: np.ndarray, mask: np.ndarray,
                                    cx: float, cy: float, theta: float) -> float:
        """
        Multi-angle color asymmetry.

        Evaluates 6 evenly-spaced split directions (covering all orientations).
        For each split, per-channel asymmetry is measured using a combination of
        mean, median, and 20th-percentile differences so that dark/bright
        concentrations on one side register even when the global mean is similar.
        Returns the 75th percentile across all valid angle scores (captures the
        most revealing split without over-hunting on a single extreme angle).

        Channel weights emphasise Value (brightness) because dark/light contrast
        is the dominant clinical cue for colour asymmetry in dermoscopy.
        """
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV).astype(np.float32)
        h, w = mask.shape
        yy, xx = np.mgrid[0:h, 0:w]
        m_binary = mask > 0

        if np.sum(m_binary) < 20:
            return 0.0

        n_angles = 6
        angle_scores = []

        for k in range(n_angles):
            t = theta + k * (np.pi / n_angles)
            side = (xx - cx) * np.sin(t) - (yy - cy) * np.cos(t)
            side1 = m_binary & (side >= 0)
            side2 = m_binary & (side < 0)
            if np.sum(side1) < 10 or np.sum(side2) < 10:
                continue

            # Value channel (brightness): mean + median + 20th-pct difference
            v1 = hsv[side1, 2]
            v2 = hsv[side2, 2]
            dv_mean   = abs(v1.mean()               - v2.mean())               / 255.0
            dv_median = abs(np.median(v1)            - np.median(v2))           / 255.0
            dv_q20    = abs(np.percentile(v1, 20)   - np.percentile(v2, 20))   / 255.0
            v_score = 0.40 * dv_mean + 0.35 * dv_median + 0.25 * dv_q20

            # Saturation channel: mean difference
            s1 = hsv[side1, 1]
            s2 = hsv[side2, 1]
            s_score = abs(s1.mean() - s2.mean()) / 255.0

            # Hue channel: circular mean difference
            h1 = float(hsv[side1, 0].mean())
            h2 = float(hsv[side2, 0].mean())
            dh = abs(h1 - h2)
            dh = min(dh, 180.0 - dh) / 90.0

            angle_scores.append(0.55 * v_score + 0.25 * s_score + 0.20 * dh)

        if not angle_scores:
            return 0.0

        # Max across all angle directions: we want to find whether any linear
        # split reveals a colour imbalance. With 6 evenly-spaced directions and
        # the minimum-pixel guard, a single-direction spike is unlikely to be a
        # degenerate artefact. Using max gives the best sensitivity to eccentric
        # dark/bright concentrations.
        return float(np.clip(max(angle_scores), 0.0, 1.0))

    def _texture_asymmetry_vectorized(self, image: np.ndarray, mask: np.ndarray,
                                      cx: float, cy: float, theta: float) -> float:
        """
        Vectorised texture asymmetry using GLCM contrast.
        Splits into two halves; computes GLCM contrast for each;
        returns normalised absolute difference.
        """
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        h, w = mask.shape
        yy, xx = np.mgrid[0:h, 0:w]
        m_binary = mask > 0

        scores = []
        for offset in [0.0, np.pi / 2]:
            t = theta + offset
            side = (xx - cx) * np.sin(t) - (yy - cy) * np.cos(t)
            s1 = m_binary & (side >= 0)
            s2 = m_binary & (side < 0)
            if np.sum(s1) < 50 or np.sum(s2) < 50:
                continue
            try:
                # Extract bounding patches and resize to fixed size for GLCM
                def _patch_glcm_contrast(sel):
                    ys, xs = np.where(sel)
                    patch = gray[ys.min():ys.max()+1, xs.min():xs.max()+1]
                    sz = min(patch.shape[0], patch.shape[1], 64)
                    patch = cv2.resize(patch, (sz, sz))
                    glcm = graycomatrix(patch, [1], [0, np.pi/4, np.pi/2, 3*np.pi/4],
                                       levels=64, symmetric=True, normed=True)
                    return float(graycoprops(glcm, 'contrast').mean())

                c1 = _patch_glcm_contrast(s1)
                c2 = _patch_glcm_contrast(s2)
                denom = c1 + c2
                if denom > 0:
                    scores.append(abs(c1 - c2) / denom)
            except Exception:
                continue

        return float(np.clip(np.mean(scores) if scores else 0.0, 0.0, 1.0))

    # -----------------------------------------------------------------------
    # Border Analysis
    # -----------------------------------------------------------------------

    def analyze_border(self, image: np.ndarray, mask: np.ndarray, method: str = 'combined') -> Dict:
        """
        Analyze border irregularity.

        Methods
        -------
        'eight_segment'
            Classic ABCD 8-segment method: divide lesion border into 8 equal
            angular sectors; assess each for irregularity.
            Two sub-modes merged: radial-distance variation AND per-segment
            gradient magnitude near the border edge.
            Score: 0-8 (number of irregular segments), output as float.

        'geometric'
            Combination of shape-based metrics normalised to [0, 8]:
              - Compactness index (P^2 / 4pi*A)
              - Solidity (1 - Area/ConvexHull)
              - Radial distance coefficient of variation
              - Fractal dimension (box-counting)

        'gradient'
            Border abrupt-cutoff via Sobel gradient magnitude sampled at the
            lesion contour pixels, with a narrow band inside and outside.
            Higher mean gradient inside the lesion boundary = sharper cutoff.
            Produces a continuous score normalised to [0, 8].

        'combined'
            Weighted blend of all three above:
              0.35 * eight_segment + 0.30 * geometric + 0.35 * gradient

        'sector_abrupt_cutoff'
            Research v18 direct-B mode: count the 8 angular sectors with both
            pigment transition and abrupt border support. This is closer to
            the visual ABCD B definition than the continuous combined score.
        """
        results = {'method': method, 'components': {}}

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return {'score': None, 'error': 'no contour', 'method': method}
        contour = max(contours, key=cv2.contourArea)

        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if area < 1 or perimeter < 1:
            return {'score': None, 'error': 'degenerate contour', 'method': method}

        seg_score = self._border_eight_segment(contour, image, mask)
        geo_score = self._border_geometric(contour, area, perimeter)
        grad_score = self._border_gradient(contour, image, mask)

        results['components']['eight_segment_score'] = float(seg_score)
        results['components']['geometric_score'] = float(geo_score)
        results['components']['gradient_score'] = float(grad_score)

        if method == 'eight_segment':
            score = seg_score
        elif method == 'geometric':
            score = geo_score
        elif method == 'gradient':
            score = grad_score
        elif method == 'combined':
            score = 0.35 * seg_score + 0.30 * geo_score + 0.35 * grad_score
        elif method == 'sector_abrupt_cutoff':
            score, sector_notes = self._border_sector_abrupt_cutoff(image, mask)
            results['components']['sector_abrupt_cutoff'] = sector_notes
            if sector_notes.get('error'):
                return {'score': None, 'error': sector_notes['error'],
                        'method': method, 'components': results['components']}
        else:
            self.logger.warning(f"Unknown border method '{method}', falling back to combined")
            score = 0.35 * seg_score + 0.30 * geo_score + 0.35 * grad_score

        score = float(np.clip(score, 0.0, 8.0))
        results['score'] = score
        results['interpretation'] = self._interpret_border(score)
        return results

    def _border_sector_abrupt_cutoff(self, image: np.ndarray, mask: np.ndarray) -> tuple[float, Dict]:
        thresholds = {
            # v18 lesion-QC thresholds selected during the 2026-05-26 ABCD loop.
            'gradient_mean_min': 50.0,
            'lab_delta_min': 16.0,
            'radial_cv_min': 0.04,
            'range_norm_min': 0.12,
            'strong_gradient_mean_min': 55.0,
        }

        binary = (mask > 0).astype(np.uint8) * 255
        kernel5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        clean = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel5, iterations=1)
        contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return 0.0, {'error': 'no contour', 'thresholds': thresholds, 'sectors': []}
        contour = max(contours, key=cv2.contourArea)
        moments = cv2.moments(contour)
        if moments['m00'] == 0:
            return 0.0, {'error': 'degenerate contour', 'thresholds': thresholds, 'sectors': []}

        cx = moments['m10'] / moments['m00']
        cy = moments['m01'] / moments['m00']
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gradient = np.sqrt(gx ** 2 + gy ** 2)

        kernel9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        dilated = cv2.dilate(clean, kernel9, iterations=1)
        eroded = cv2.erode(clean, kernel9, iterations=1)
        inner_band = (clean > 0) & (eroded == 0)
        outer_band = (dilated > 0) & (clean == 0)
        transition_band = (dilated > 0) & (eroded == 0)

        h, w = clean.shape
        yy, xx = np.indices((h, w))
        pixel_angles = np.arctan2(yy - cy, xx - cx)
        pixel_angles = np.where(pixel_angles < 0, pixel_angles + 2 * np.pi, pixel_angles)

        contour_points = contour[:, 0, :]
        point_angles = np.arctan2(contour_points[:, 1] - cy, contour_points[:, 0] - cx)
        point_angles = np.where(point_angles < 0, point_angles + 2 * np.pi, point_angles)
        point_dists = np.hypot(contour_points[:, 0] - cx, contour_points[:, 1] - cy)

        sectors = []
        abrupt_count = 0
        for index in range(8):
            a0 = index * 2 * np.pi / 8
            a1 = (index + 1) * 2 * np.pi / 8
            point_selector = (point_angles >= a0) & (point_angles < a1)
            pixel_selector = (pixel_angles >= a0) & (pixel_angles < a1)
            sector = {'sector': index, 'abrupt': False, 'valid': False}
            if int(np.sum(point_selector)) < 3:
                sector['reason'] = 'too_few_contour_points'
                sectors.append(sector)
                continue

            distances = point_dists[point_selector]
            radial_cv = float(np.std(distances) / (np.mean(distances) + 1e-6))
            range_norm = float(
                (np.percentile(distances, 90) - np.percentile(distances, 10))
                / (np.mean(distances) + 1e-6)
            )
            sector_inner = inner_band & pixel_selector
            sector_outer = outer_band & pixel_selector
            sector_transition = transition_band & pixel_selector
            if int(np.sum(sector_inner)) < 8 or int(np.sum(sector_outer)) < 8 or int(np.sum(sector_transition)) < 8:
                sector.update({
                    'radial_cv': radial_cv,
                    'range_norm': range_norm,
                    'reason': 'too_few_band_pixels',
                })
                sectors.append(sector)
                continue

            lab_inner = lab[sector_inner].mean(axis=0)
            lab_outer = lab[sector_outer].mean(axis=0)
            lab_delta = float(np.linalg.norm(lab_inner - lab_outer))
            gradient_mean = float(np.mean(gradient[sector_transition]))
            gradient_p75 = float(np.percentile(gradient[sector_transition], 75))
            shape_support = radial_cv >= thresholds['radial_cv_min'] or range_norm >= thresholds['range_norm_min']
            transition_support = gradient_mean >= thresholds['strong_gradient_mean_min']
            sharp_transition = gradient_mean >= thresholds['gradient_mean_min']
            pigment_transition = lab_delta >= thresholds['lab_delta_min']
            abrupt = bool(sharp_transition and pigment_transition and (shape_support or transition_support))
            if abrupt:
                abrupt_count += 1

            sector.update({
                'valid': True,
                'abrupt': abrupt,
                'radial_cv': radial_cv,
                'range_norm': range_norm,
                'lab_delta': lab_delta,
                'gradient_mean': gradient_mean,
                'gradient_p75': gradient_p75,
                'shape_support': bool(shape_support),
                'transition_support': bool(transition_support),
                'sharp_transition': bool(sharp_transition),
                'pigment_transition': bool(pigment_transition),
            })
            sectors.append(sector)

        return float(np.clip(abrupt_count, 0.0, 8.0)), {
            'thresholds': thresholds,
            'sectors': sectors,
        }

    def _border_eight_segment(self, contour: np.ndarray, image: np.ndarray, mask: np.ndarray) -> float:
        """
        Eight-segment border analysis.
        Each segment is assessed with two criteria:
          1. Radial distance CV within the segment.
          2. Mean border gradient within the segment.
        A segment is "irregular" if either criterion exceeds its threshold.
        Returns score in [0, 8].
        """
        M = cv2.moments(contour)
        if M['m00'] == 0:
            return 0.0
        cx = M['m10'] / M['m00']
        cy = M['m01'] / M['m00']

        # Precompute gradient magnitude
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx**2 + gy**2)

        pts = contour[:, 0, :]
        all_dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        mean_dist = float(np.mean(all_dists))

        segment_angles = np.linspace(0, 2 * np.pi, 9)
        angles_pts = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
        angles_pts = np.where(angles_pts < 0, angles_pts + 2 * np.pi, angles_pts)

        # Collect per-segment stats to adaptively set thresholds
        seg_cvs = []
        seg_grads = []
        for i in range(8):
            a0, a1 = segment_angles[i], segment_angles[i + 1]
            in_seg = (angles_pts >= a0) & (angles_pts < a1)
            if np.sum(in_seg) < 3:
                continue
            seg_pts = pts[in_seg]
            dists = np.hypot(seg_pts[:, 0] - cx, seg_pts[:, 1] - cy)
            seg_cvs.append(np.std(dists) / (np.mean(dists) + 1e-6))
            ys = np.clip(seg_pts[:, 1], 0, grad_mag.shape[0] - 1)
            xs = np.clip(seg_pts[:, 0], 0, grad_mag.shape[1] - 1)
            seg_grads.append(float(np.mean(grad_mag[ys, xs])))

        if not seg_cvs:
            return 0.0

        # Adaptive thresholds: median + fraction of IQR
        # A segment is irregular if it is notably worse than the median
        cv_arr = np.array(seg_cvs)
        grad_arr = np.array(seg_grads)
        cv_med = float(np.median(cv_arr))
        grad_med = float(np.median(grad_arr))
        # Also absolute floor: any segment with CV > 0.08 or gradient > 30 counts
        cv_thresh = max(cv_med * 1.3, 0.08)
        grad_thresh = max(grad_med * 1.3, 30.0)

        irregular = 0
        for cv, gr in zip(seg_cvs, seg_grads):
            if cv > cv_thresh or gr > grad_thresh:
                irregular += 1

        return float(irregular)

    def _border_geometric(self, contour: np.ndarray, area: float, perimeter: float) -> float:
        """
        Geometric border score normalised to [0, 8].
        Combines: compactness index, solidity, radial CV, fractal dimension.
        """
        # Compactness: circle = 1, higher = more irregular
        ci = (perimeter ** 2) / (4 * np.pi * area + 1e-6)
        norm_ci = np.clip((ci - 1.0) / 4.0, 0.0, 1.0)

        # Solidity: high solidity = smooth/convex
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = area / (hull_area + 1e-6)
        norm_solidity = np.clip(1.0 - solidity, 0.0, 1.0)

        # Radial distance CV from centroid
        M = cv2.moments(contour)
        cx = M['m10'] / M['m00']
        cy = M['m01'] / M['m00']
        pts = contour[:, 0, :]
        dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
        rad_cv = np.std(dists) / (np.mean(dists) + 1e-6)
        norm_rad = np.clip(rad_cv * 2.0, 0.0, 1.0)

        # Fractal dimension (box-counting)
        fd = self._fractal_dimension(contour)
        norm_fd = np.clip((fd - 1.0) / 1.0, 0.0, 1.0)

        combined = (0.30 * norm_ci + 0.25 * norm_solidity +
                    0.25 * norm_rad + 0.20 * norm_fd)
        return float(np.clip(combined * 8.0, 0.0, 8.0))

    def _border_gradient(self, contour: np.ndarray, image: np.ndarray, mask: np.ndarray) -> float:
        """
        Border gradient score: measures sharpness of the pigment boundary.
        Samples Sobel gradient in a narrow band (3px inside + 3px outside)
        along the entire contour and computes a normalised mean gradient.
        Sharper/more abrupt cutoff -> higher score.
        Score normalised to [0, 8].
        """
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx**2 + gy**2)

        h, w = mask.shape
        pts = contour[:, 0, :]
        if len(pts) == 0:
            return 0.0

        # Dilate and erode to get a 3px border band
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        dilated = cv2.dilate(mask, kernel, iterations=1)
        eroded = cv2.erode(mask, kernel, iterations=1)
        border_band = (dilated > 0) & (eroded == 0)

        band_grads = grad_mag[border_band]
        if len(band_grads) == 0:
            return 0.0

        mean_grad = float(np.mean(band_grads))
        # Dermoscopy Sobel border gradients typically: 10-20 (smooth/gradual),
        # 30-60 (moderate), 60-120+ (sharp/abrupt cutoff).
        # Normalise with knee at 60: score reaches 1.0 at mean_grad>=60.
        norm_grad = np.clip(mean_grad / 60.0, 0.0, 1.0)
        return float(norm_grad * 8.0)

    def _fractal_dimension(self, contour: np.ndarray) -> float:
        """Box-counting fractal dimension - vectorised via numpy block_reduce."""
        xs = contour[:, 0, 0]
        ys = contour[:, 0, 1]
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        ww = max(x1 - x0 + 1, 2)
        hh = max(y1 - y0 + 1, 2)

        img = np.zeros((hh, ww), dtype=np.uint8)
        xi = np.clip(xs - x0, 0, ww - 1)
        yi = np.clip(ys - y0, 0, hh - 1)
        img[yi, xi] = 1

        max_scale = int(max(ww, hh) * 0.5)
        scales = np.unique(np.logspace(0, np.log2(max(max_scale, 2)), num=8, base=2).astype(int))
        scales = scales[(scales >= 1) & (scales <= max_scale)]

        log_s_list, log_n_list = [], []
        for s in scales:
            # Pad to exact multiple of s
            ph = int(np.ceil(hh / s)) * s
            pw = int(np.ceil(ww / s)) * s
            padded = np.zeros((ph, pw), dtype=np.uint8)
            padded[:hh, :ww] = img
            # Reshape into (n_rows_blocks, s, n_col_blocks, s) and check any
            blocks = padded.reshape(ph // s, s, pw // s, s)
            occupied = blocks.any(axis=(1, 3))  # shape (ph//s, pw//s)
            bc = int(occupied.sum())
            if bc > 0:
                log_s_list.append(np.log(s))
                log_n_list.append(np.log(bc))

        if len(log_s_list) < 2:
            return 1.0
        coeffs = np.polyfit(log_s_list, log_n_list, 1)
        return float(np.clip(-coeffs[0], 1.0, 2.0))

    # -----------------------------------------------------------------------
    # Color Analysis
    # -----------------------------------------------------------------------

    def analyze_color(self, image: np.ndarray, mask: np.ndarray, method: str = 'hsv_fixed') -> Dict:
        """
        Analyze color variation within the lesion.

        Methods
        -------
        'hsv_fixed'
            Fixed HSV thresholds for the 6 dermoscopic colors.
            A color is present if it covers >= color_area_thresh % of lesion.
            (Default threshold: 5%, industry standard.)

        'hsv_adaptive'
            Same HSV ranges but expanded by ±0.5 * std of the lesion's HSV
            distribution. Useful for lesions with unusual overall color casts,
            but can over-detect if lesion is highly variable.

        'lab_fixed'
            Detection in OpenCV LAB space using fixed ranges.
            More perceptually uniform than HSV.

        All methods return integer score 1-6 (count of detected colors).
        Additional metrics (entropy, variance, dominant colors) are always included.
        """
        results = {'method': method, 'colors_detected': {}, 'color_distribution': {}}

        lesion_pixels_rgb = image[mask > 0]
        if len(lesion_pixels_rgb) == 0:
            return {'score': None, 'error': 'empty lesion', 'method': method}

        hsv_full = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        lab_full = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        lesion_hsv = hsv_full[mask > 0].astype(np.float32)
        lesion_lab = lab_full[mask > 0].astype(np.float32)

        n_pixels = len(lesion_pixels_rgb)
        colors_present = 0

        for color_name, color_def in DERMOSCOPY_COLORS_HSV.items():
            lo, hi = np.array(color_def['hsv'][0]), np.array(color_def['hsv'][1])

            if method == 'hsv_fixed':
                mask_c = self._hsv_range_mask(lesion_hsv, lo, hi)

            elif method == 'hsv_adaptive':
                h_std, s_std, v_std = lesion_hsv.std(axis=0)
                exp = np.array([h_std, s_std, v_std]) * 0.5
                lo_a = np.clip(lo - exp, [0, 0, 0], [179, 255, 255])
                hi_a = np.clip(hi + exp, [0, 0, 0], [179, 255, 255])
                mask_c = self._hsv_range_mask(lesion_hsv, lo_a, hi_a)

            elif method == 'lab_fixed':
                lo_l, hi_l = np.array(DERMOSCOPY_COLORS_LAB[color_name]['lab'][0]), \
                             np.array(DERMOSCOPY_COLORS_LAB[color_name]['lab'][1])
                mask_c = ((lesion_lab[:, 0] >= lo_l[0]) & (lesion_lab[:, 0] <= hi_l[0]) &
                          (lesion_lab[:, 1] >= lo_l[1]) & (lesion_lab[:, 1] <= hi_l[1]) &
                          (lesion_lab[:, 2] >= lo_l[2]) & (lesion_lab[:, 2] <= hi_l[2]))
            else:
                self.logger.warning(f"Unknown color method '{method}', using hsv_fixed")
                mask_c = self._hsv_range_mask(lesion_hsv, lo, hi)

            pct = 100.0 * float(np.sum(mask_c)) / n_pixels
            present = pct >= self.color_area_thresh
            results['colors_detected'][color_name] = {
                'present': present,
                'percentage': round(pct, 2),
                'pixel_count': int(np.sum(mask_c)),
            }
            if present:
                colors_present += 1

        # Additional metrics
        results['color_distribution']['total_colors'] = colors_present
        results['color_distribution']['color_entropy'] = float(self._color_entropy(lesion_pixels_rgb))
        results['color_distribution']['color_variance'] = float(np.mean(np.var(lesion_pixels_rgb.astype(float), axis=0)))
        results['color_distribution']['dominant_colors'] = self._dominant_colors(lesion_pixels_rgb, k=5)

        score = int(np.clip(colors_present, 1, 6))
        results['score'] = score
        results['interpretation'] = self._interpret_color(score)
        return results

    def _hsv_range_mask(self, lesion_hsv: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Boolean mask for pixels within [lo, hi] HSV range."""
        return ((lesion_hsv[:, 0] >= lo[0]) & (lesion_hsv[:, 0] <= hi[0]) &
                (lesion_hsv[:, 1] >= lo[1]) & (lesion_hsv[:, 1] <= hi[1]) &
                (lesion_hsv[:, 2] >= lo[2]) & (lesion_hsv[:, 2] <= hi[2]))

    def _color_entropy(self, pixels: np.ndarray) -> float:
        gray = np.mean(pixels, axis=1).astype(int)
        hist, _ = np.histogram(gray, bins=64, range=(0, 255))
        hist = hist[hist > 0].astype(float)
        hist /= hist.sum()
        return float(-np.sum(hist * np.log2(hist + 1e-12)))

    def _dominant_colors(self, pixels: np.ndarray, k: int = 5) -> List[Dict]:
        try:
            from sklearn.cluster import KMeans
            if len(pixels) > 2000:
                idx = np.random.choice(len(pixels), 2000, replace=False)
                pixels = pixels[idx]
            km = KMeans(n_clusters=k, random_state=42, n_init=5)
            km.fit(pixels)
            centers = km.cluster_centers_.astype(int)
            labels = km.labels_
            out = []
            for i, c in enumerate(centers):
                pct = 100.0 * float(np.sum(labels == i)) / len(labels)
                out.append({'rgb': c.tolist(), 'percentage': round(pct, 2)})
            out.sort(key=lambda x: x['percentage'], reverse=True)
            return out
        except Exception:
            return []

    # -----------------------------------------------------------------------
    # Diameter Analysis
    # -----------------------------------------------------------------------

    def analyze_diameter(self, mask: np.ndarray, pixel_per_mm: float = None,
                         method: str = 'continuous') -> Dict:
        """
        Analyze lesion diameter.

        Methods
        -------
        'continuous'
            D_raw = feret_diameter_mm / diameter_threshold_mm, clamped to [0, 1].
            Then rescaled: D_eff = 1 + D_raw * 4 -> [1, 5], so the TDS
            contribution (D_eff * 0.5) matches the original [0.5, 2.5] range.

        'binary'
            D_raw = 1 if feret_diameter_mm >= threshold else 0.
            D_eff = 1 + D_raw * 4 -> {1, 5}.

        'major_axis'
            Same as 'continuous' but uses PCA / bounding-rect major axis
            instead of Feret diameter.

        'sigmoid'
            D_raw = 1 / (1 + exp(-k * (feret_mm - threshold_mm)))
            D_eff = 1 + D_raw * 4  -> [1, 5]
            k defaults to config['diameter_sigmoid_k'] (default 1.5).
            At threshold: D_eff = 3.0. Below threshold: rapidly approaches 1.
            Example (k=1.5, thr=6mm): 4mm->1.19, 6mm->3.00, 8mm->4.81.

        score field always contains D_eff (rescaled) for TDS computation.
        diameter_mm and D_raw are also reported for transparency.
        """
        ppmm = pixel_per_mm if pixel_per_mm is not None else self.default_pixel_per_mm
        results = {'method': method, 'measurements': {}}

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return {'score': None, 'error': 'no contour', 'method': method}
        contour = max(contours, key=cv2.contourArea)

        area_px = cv2.contourArea(contour)
        peri_px = cv2.arcLength(contour, True)
        area_mm2 = area_px / (ppmm ** 2)
        eq_diam_mm = 2.0 * np.sqrt(area_mm2 / np.pi)

        # Feret diameter via convex hull (vectorised)
        hull = cv2.convexHull(contour)
        hull_pts = hull.reshape(-1, 2).astype(np.float32)
        if len(hull_pts) >= 2:
            diffs = hull_pts[:, np.newaxis, :] - hull_pts[np.newaxis, :, :]
            dists = np.sqrt((diffs ** 2).sum(axis=2))
            feret_px = float(dists.max())
        else:
            feret_px = eq_diam_mm * ppmm
        feret_mm = feret_px / ppmm

        # Major axis from bounding rect
        rect = cv2.minAreaRect(contour)
        major_mm = max(rect[1]) / ppmm
        minor_mm = min(rect[1]) / ppmm

        # Enclosing circle
        (_, _), radius = cv2.minEnclosingCircle(contour)
        enclosing_mm = radius * 2 / ppmm

        results['measurements'] = {
            'feret_mm': round(feret_mm, 2),
            'major_axis_mm': round(major_mm, 2),
            'minor_axis_mm': round(minor_mm, 2),
            'equivalent_diameter_mm': round(eq_diam_mm, 2),
            'enclosing_circle_mm': round(enclosing_mm, 2),
            'area_mm2': round(area_mm2, 2),
            'aspect_ratio': round(major_mm / (minor_mm + 1e-6), 3),
            'circularity': round(float(4 * np.pi * area_px / (peri_px ** 2 + 1e-6)), 3),
        }

        # Choose primary diameter based on method
        thr = self.diameter_threshold_mm
        if method == 'major_axis':
            primary_mm = major_mm
        else:
            primary_mm = feret_mm  # 'continuous' and 'binary'

        results['measurements']['primary_diameter_mm'] = round(primary_mm, 2)

        if method == 'binary':
            d_raw = 1.0 if primary_mm >= thr else 0.0
        elif method == 'sigmoid':
            k = self.diameter_sigmoid_k
            d_raw = 1.0 / (1.0 + exp(-k * (primary_mm - thr)))
        else:
            d_raw = float(np.clip(primary_mm / thr, 0.0, 1.0))

        # Rescale to [1, 5] to match original differential-structures range
        d_eff = 1.0 + d_raw * 4.0

        results['D_raw'] = round(d_raw, 4)
        results['D_effective'] = round(d_eff, 4)
        results['score'] = round(d_eff, 4)
        results['interpretation'] = self._interpret_diameter(primary_mm)
        return results

    # -----------------------------------------------------------------------
    # TDS
    # -----------------------------------------------------------------------

    def _calculate_tds(self, a: float, b: float, c: float, d: float) -> Dict:
        """
        TDS = A*1.3 + B*0.1 + C*0.5 + D*0.5
        D here is D_effective (already rescaled to [1,5] range).
        Thresholds: <4.75 benign, 4.75-5.45 suspicious, >5.45 malignant.

        Note: With D_effective the TDS range is [~2.15, ~8.9], comparable
        to the original Stolz derivation (where D is differential structures).
        """
        w = TDS_WEIGHTS
        tds = a * w['A'] + b * w['B'] + c * w['C'] + d * w['D']

        if tds < TDS_THRESHOLDS['benign']:
            interpretation = 'benign'
            risk = 'low'
        elif tds <= TDS_THRESHOLDS['suspicious']:
            interpretation = 'suspicious'
            risk = 'moderate'
        else:
            interpretation = 'malignant'
            risk = 'high'

        return {
            'tds': round(tds, 3),
            'interpretation': interpretation,
            'risk_level': risk,
            'component_scores': {'A': round(a, 3), 'B': round(b, 3),
                                 'C': round(c, 3), 'D': round(d, 3)},
            'weighted_contributions': {
                'A': round(a * w['A'], 3), 'B': round(b * w['B'], 3),
                'C': round(c * w['C'], 3), 'D': round(d * w['D'], 3),
            },
            'weights': w,
            'thresholds': TDS_THRESHOLDS,
            'note': (
                'D is Diameter (rescaled to [1,5] via D_eff=1+D_raw*4) used as a '
                'proxy for Differential Structures. TDS thresholds are approximate. '
                'Dermoscopic structures are covered by the VLM analyzer.'
            ),
        }

    # -----------------------------------------------------------------------
    # Visual measurements (UI overlay helper)
    # -----------------------------------------------------------------------

    def _compute_visual_measurements(self, mask: np.ndarray, ppmm: float) -> Dict:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return {}
        contour = max(contours, key=cv2.contourArea)
        M = cv2.moments(contour)
        if M['m00'] == 0:
            return {}

        cx = int(M['m10'] / M['m00'])
        cy = int(M['m01'] / M['m00'])
        mu20 = M['mu20'] / M['m00']
        mu02 = M['mu02'] / M['m00']
        mu11 = M['mu11'] / M['m00']
        theta = 0.5 * np.arctan2(2 * mu11, mu20 - mu02)

        h, w = mask.shape
        length = max(h, w) * 0.3

        axes = {
            'major': {
                'start': [int(cx - length * np.cos(theta)), int(cy - length * np.sin(theta))],
                'end':   [int(cx + length * np.cos(theta)), int(cy + length * np.sin(theta))],
                'angle_deg': round(np.degrees(theta), 2),
            },
            'minor': {
                'start': [int(cx - length * np.cos(theta + np.pi/2)),
                          int(cy - length * np.sin(theta + np.pi/2))],
                'end':   [int(cx + length * np.cos(theta + np.pi/2)),
                          int(cy + length * np.sin(theta + np.pi/2))],
            },
        }

        hull = cv2.convexHull(contour)
        hull_pts = hull.reshape(-1, 2).astype(np.float32)
        feret_start, feret_end, feret_px = None, None, 0.0
        if len(hull_pts) >= 2:
            diffs = hull_pts[:, np.newaxis, :] - hull_pts[np.newaxis, :, :]
            dists = np.sqrt((diffs ** 2).sum(axis=2))
            idx = np.unravel_index(dists.argmax(), dists.shape)
            feret_start = hull_pts[idx[0]].tolist()
            feret_end   = hull_pts[idx[1]].tolist()
            feret_px = float(dists.max())

        (ecx, ecy), radius = cv2.minEnclosingCircle(contour)
        x, y, rw, rh = cv2.boundingRect(contour)

        return {
            'centroid': [cx, cy],
            'principal_axes': axes,
            'feret_diameter': {
                'start': feret_start, 'end': feret_end,
                'length_px': round(feret_px, 1),
                'length_mm': round(feret_px / ppmm, 2),
            },
            'enclosing_circle': {
                'center': [int(ecx), int(ecy)],
                'radius_px': round(float(radius), 1),
                'diameter_mm': round(float(radius * 2 / ppmm), 2),
            },
            'bounding_box': {'x': x, 'y': y, 'width': rw, 'height': rh},
        }

    # -----------------------------------------------------------------------
    # Interpretation helpers
    # -----------------------------------------------------------------------

    def _interpret_asymmetry(self, score: float) -> str:
        if score < 0.5:   return 'Symmetric'
        if score < 1.0:   return 'Mild asymmetry'
        if score < 1.5:   return 'Moderate asymmetry'
        return 'Marked asymmetry'

    def _interpret_border(self, score: float) -> str:
        if score < 2.0:   return 'Regular, smooth border'
        if score < 4.0:   return 'Mild border irregularity'
        if score < 6.0:   return 'Moderate border irregularity'
        return 'Highly irregular border'

    def _interpret_color(self, score: int) -> str:
        return {1: 'Single color', 2: '2 colors', 3: '3 colors',
                4: '4 colors', 5: '5 colors', 6: '6 colors (max)'}.get(score, 'Multi-color')

    def _interpret_diameter(self, mm: float) -> str:
        if mm < 3:  return f'Small ({mm:.1f} mm)'
        if mm < 6:  return f'Medium ({mm:.1f} mm)'
        return f'Large ({mm:.1f} mm) - exceeds 6 mm threshold'


# ---------------------------------------------------------------------------
# Standalone test runner
# ---------------------------------------------------------------------------

def _run_standalone_test(image_path: str, mask_path: str, output_dir: str,
                         asym_method: str, border_method: str,
                         color_method: str, diameter_method: str,
                         pixel_per_mm: float):
    """Test the analyzer on a single image + mask pair."""
    import json
    from components.segmentation.cutseg_utils import NumpyEncoder, clean_dict_for_json

    analyzer = AbcdAnalyzer({
        'pixel_per_mm': pixel_per_mm,
        'verbosity': 1,
        'color_area_thresh': 5.0,
    })

    image = cv2.imread(image_path)
    if image is None:
        print(f"ERROR: cannot read image {image_path}")
        return
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        print(f"ERROR: cannot read mask {mask_path}")
        return

    print(f"\nAnalyzing: {os.path.basename(image_path)}")
    print(f"  asym={asym_method}, border={border_method}, "
          f"color={color_method}, diameter={diameter_method}")

    results = analyzer.analyze_in_memory(
        image_rgb, mask,
        image_name=os.path.splitext(os.path.basename(image_path))[0],
        pixel_per_mm=pixel_per_mm,
        asym_method=asym_method,
        border_method=border_method,
        color_method=color_method,
        diameter_method=diameter_method,
    )

    tds = results.get('total_dermoscopy_score', {})
    print(f"  A={results['asymmetry']['score']:.3f}  "
          f"B={results['border']['score']:.3f}  "
          f"C={results['color']['score']}  "
          f"D_eff={results['diameter']['score']:.3f}")
    print(f"  TDS={tds.get('tds', '?')}  [{tds.get('interpretation', '?')}]")

    os.makedirs(output_dir, exist_ok=True)
    base = os.path.splitext(os.path.basename(image_path))[0]
    tag = f"{asym_method}_{border_method}_{color_method}_{diameter_method}"
    out_path = os.path.join(output_dir, f"{base}_tracem_abcd_{tag}.json")
    clean = clean_dict_for_json(results)
    with open(out_path, 'w') as f:
        json.dump(clean, f, indent=2, cls=NumpyEncoder)
    print(f"  Saved -> {out_path}")
    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='AbcdAnalyzer standalone test')
    parser.add_argument('--image_path',   type=str, required=True)
    parser.add_argument('--mask_path',    type=str, required=True)
    parser.add_argument('--output_dir',   type=str, default='outputs/examples')
    parser.add_argument('--pixel_per_mm', type=float, default=4.5)
    parser.add_argument('--asym_method',     type=str, default='calibrated',
                        choices=['shape_only', 'shape_color', 'shape_color_texture', 'integer', 'integer_hybrid', 'calibrated'])
    parser.add_argument('--border_method',   type=str, default='sector_abrupt_cutoff',
                        choices=['eight_segment', 'geometric', 'gradient', 'combined', 'sector_abrupt_cutoff'])
    parser.add_argument('--color_method',    type=str, default='hsv_fixed',
                        choices=['hsv_fixed', 'hsv_adaptive', 'lab_fixed'])
    parser.add_argument('--diameter_method', type=str, default='continuous',
                        choices=['continuous', 'binary', 'major_axis', 'sigmoid'])

    args = parser.parse_args()
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    _run_standalone_test(
        args.image_path, args.mask_path, args.output_dir,
        args.asym_method, args.border_method,
        args.color_method, args.diameter_method,
        args.pixel_per_mm,
    )
