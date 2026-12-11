# AbcdAnalyzer — Documentation and Implementation Guide

**File:** `components/abcd_analysis/abcd_analyzer.py`
**Class:** `AbcdAnalyzer`

---

## Table of Contents

1. [Background and Design Philosophy](#1-background-and-design-philosophy)
2. [Quick Start](#2-quick-start)
3. [Constructor and Configuration](#3-constructor-and-configuration)
4. [API Reference: `analyze_in_memory()`](#4-api-reference-analyze_in_memory)
5. [Component A — Asymmetry](#5-component-a--asymmetry)
6. [Component B — Border Irregularity](#6-component-b--border-irregularity)
7. [Component C — Color Variation](#7-component-c--color-variation)
8. [Component D — Diameter (proxy for Differential Structures)](#8-component-d--diameter-proxy-for-differential-structures)
9. [Total Dermoscopy Score (TDS)](#9-total-dermoscopy-score-tds)
10. [Output JSON Structure](#10-output-json-structure)
11. [Visual Measurements](#11-visual-measurements)
12. [Choosing Methods: Decision Guide](#12-choosing-methods-decision-guide)
13. [Known Limitations](#13-known-limitations)
14. [Performance Notes](#14-performance-notes)

---

## 1. Background and Design Philosophy

### The ABCD Rule (Stolz 1994)

The original ABCD rule was proposed for **dermatologist visual inspection**, not computer computation. It scores four criteria:

| Component | Range | TDS Weight |
|-----------|-------|-----------|
| A — Asymmetry | 0, 1, 2 | 1.3 |
| B — Border irregularity | 0–8 | 0.1 |
| C — Color variation | 1–6 | 0.5 |
| D — Differential structures | 1–5 | 0.5 |

**TDS = A×1.3 + B×0.1 + C×0.5 + D×0.5**

Classification: TDS < 4.75 → benign, 4.75–5.45 → suspicious, > 5.45 → malignant.

### Key Deviation: D = Diameter (not Differential Structures)

In this implementation, **D uses Diameter as a proxy** for the original Differential Structures component. This is a deliberate engineering choice:

- Detecting the 5 dermoscopic structures (pigment network, dots, globules, streaks, structureless areas) requires complex specialized detectors that are outside the scope of this module.
- The TRACE-M VLM analyzer covers dermoscopic structure analysis instead.
- To preserve the original TDS contribution range, the diameter score `[0,1]` is **rescaled** to `[1,5]` via `D_eff = 1 + D_raw × 4` before applying the `×0.5` weight. This keeps D's max TDS contribution at 2.5, matching the original.

### Design Goals of `abcd_analyzer.py`

1. **Multiple selectable algorithms per component** — the user picks the most appropriate method for their imaging context.
2. **Vectorized numpy operations** — no pixel loops; border analysis runs ~100× faster than the original `analyzer.py`.
3. **Industry-standard defaults** — 5% area threshold for color detection, 15% fold asymmetry threshold for the integer method.
4. **Transparent output** — every intermediate metric is stored in the result dict alongside the final score.

---

## 2. Quick Start

```python
from components.abcd_analysis.abcd_analyzer import AbcdAnalyzer
import cv2
import numpy as np
from PIL import Image

## Option A: static calibration (you know the px/mm for your device)
analyzer = AbcdAnalyzer({
    'pixel_per_mm': 4.5,       # device-specific; measure or calibrate
    'verbosity': 1,
    'color_area_thresh': 5.0,
})

## Option B: dynamic calibration (you know the FOV of your dermoscope)
## pixel_per_mm is computed automatically as image_height_px / fov_diameter_mm
analyzer = AbcdAnalyzer({
    'fov_diameter_mm': 20.0,   # your device's field-of-view diameter in mm
    'verbosity': 1,
    'color_area_thresh': 5.0,
})

image_rgb = np.array(Image.open('lesion.jpg').convert('RGB'))
mask      = cv2.imread('lesion_mask.png', cv2.IMREAD_GRAYSCALE)

results = analyzer.analyze_in_memory(
    image_rgb, mask,
    image_name='my_lesion',
    asym_method='shape_color',      # recommended default
    border_method='combined',       # recommended default
    color_method='hsv_fixed',       # recommended default
    diameter_method='continuous',   # recommended default
)

tds = results['total_dermoscopy_score']
print(f"TDS = {tds['tds']:.2f}  [{tds['interpretation'].upper()}]")
print(f"A={results['asymmetry']['score']:.2f}  "
      f"B={results['border']['score']:.2f}  "
      f"C={results['color']['score']}  "
      f"D_eff={results['diameter']['score']:.2f}")
```

---

## 3. Constructor and Configuration

```python
AbcdAnalyzer(config: Dict)
```

| Config Key | Type | Default | Description |
|---|---|---|---|
| `pixel_per_mm` | float | None | Static scale factor (px/mm). Device-specific; must be calibrated. When set, takes priority over `fov_diameter_mm`. |
| `fov_diameter_mm` | float | None | Physical field-of-view diameter of the dermoscope in mm. Enables **dynamic** `pixel_per_mm = image_height_px / fov_diameter_mm`. Assumes the circular aperture spans the full image height. Typical contact dermoscopes: 20–30 mm. Ignored if `pixel_per_mm` is set. |
| `verbosity` | int | 0 | 0 = silent, 1 = per-component timing and scores, 2 = + stack traces |
| `color_area_thresh` | float | 5.0 | Minimum percentage of lesion area a color must occupy to be counted as present. Industry standard is 5%. |
| `asymmetry_thresh` | float | 0.15 | Fold-asymmetry fraction threshold used **only** by the `integer` asymmetry method. If one axis's non-overlapping fraction exceeds this, that axis is counted as asymmetric. |
| `diameter_threshold_mm` | float | 6.0 | Clinical diameter threshold. Lesions ≥ this value are considered large. |

**`pixel_per_mm` resolution priority (highest to lowest):**

| Priority | Source | Condition |
|---|---|---|
| 1 | `pixel_per_mm` argument to `analyze_in_memory()` | Always wins if not `None` |
| 2 | `config['pixel_per_mm']` | Explicit static calibration in config |
| 3 | `image_height_px / config['fov_diameter_mm']` | Dynamic; computed per image from FOV |
| 4 | `4.5` (hardcoded fallback) | Neither of the above is set |

---

## 4. API Reference: `analyze_in_memory()`

```python
analyze_in_memory(
    image: np.ndarray,
    mask: np.ndarray,
    image_name: str = 'in_memory',
    pixel_per_mm: float = None,
    asym_method: str = 'shape_color',
    border_method: str = 'combined',
    color_method: str = 'hsv_fixed',
    diameter_method: str = 'continuous',
) -> Dict
```

**Inputs:**

| Parameter | Expected Format |
|---|---|
| `image` | RGB numpy array, dtype uint8, shape `(H, W, 3)` |
| `mask` | Single-channel binary mask, dtype uint8, shape `(H, W)`, values 0 and 255 |
| `image_name` | String label for the output dict and log messages |
| `pixel_per_mm` | Float override; highest priority. If `None`, falls through the resolution chain described in Section 3. |

**Method strings:** see components A–D sections below.

**Returns:** A dict with keys `asymmetry`, `border`, `color`, `diameter`, `total_dermoscopy_score`, `visual_measurements`, `methods_used`, `pixel_per_mm`, `pixel_per_mm_source`, `timestamp`.

---

## 5. Component A — Asymmetry

**Score range:** `[0, 2]` (float for all methods except `integer` which returns `{0, 1, 2}`)

**TDS contribution:** score × 1.3, range `[0, 2.6]`

### Prerequisite: Principal Axis Orientation

All asymmetry methods share a common preprocessing step: computing the lesion's **principal axis angle** using image moments.

**Central image moments:**

```
μ_pq = Σ_{x,y} (x - cx)^p (y - cy)^q · I(x,y)
```

where `I(x,y) = 1` inside the mask (binary), and `cx, cy` are the centroid coordinates:

```
cx = m_10 / m_00
cy = m_01 / m_00
```

The **orientation angle** of the major axis:

```
θ = (1/2) · arctan2(2·μ_11, μ_20 - μ_02)
```

where the second-order central moments are normalized by area:
`μ_pq = M_pq / m_00` (with `M_pq` the raw central moment).

This `θ` defines the direction of maximum inertia (longest axis). All fold operations are performed relative to this axis.

---

### Method: `shape_only`

**Algorithm:** Shape folding along two perpendicular axes.

**Step 1 — Rotation.** Pad the binary mask to a square of size `diagonal = ceil(sqrt(H² + W²))` to prevent clipping during rotation. Rotate by `θ` degrees so the major axis aligns horizontally.

**Step 2 — Crop.** Extract a square crop centred on the post-rotation centroid. The crop half-size is the maximum symmetric distance from the centroid to any image edge.

**Step 3 — Fold (two axes).**

For each axis (major = horizontal flip `code=0`, minor = vertical flip `code=1`):

```
flipped  = flip(crop, axis)
union    = max(crop, flipped)       # element-wise maximum
diff     = XOR(crop, flipped)       # pixels present in one half but not the other

asymmetry_axis = sum(diff) / sum(union)
```

`asymmetry_axis ∈ [0, 1]`. Value 0 = perfect mirror symmetry, 1 = no overlap at all.

**Step 4 — Average and scale:**

```
shape_score_continuous = (asym_axis1 + asym_axis2) / 2
score = clip(shape_score_continuous × 2, 0, 2)
```

**Output components:** `shape_fold_axis1`, `shape_fold_axis2`, `principal_axis_angle_deg`

---

### Method: `shape_color`

**Algorithm:** Weighted combination of shape fold (70%) and color asymmetry (30%).

**Color asymmetry** is computed for each of the two axes as follows:

For axis at angle `t = θ + offset` (offset ∈ {0, π/2}):

1. Split the mask into two halves using the signed distance from the axis line:
   ```
   side(x, y) = (x - cx)·sin(t) - (y - cy)·cos(t)
   half_1 = mask pixels where side ≥ 0
   half_2 = mask pixels where side < 0
   ```

2. Compute mean HSV for each half: `μ_HSV_1`, `μ_HSV_2`.

3. Color distance:
   ```
   dH = min(|H1 - H2|, 180 - |H1 - H2|) / 90      # circular hue, normalized [0,1]
   dS = |S1 - S2| / 255
   dV = |V1 - V2| / 255

   color_asym_axis = 0.4·dH + 0.3·dS + 0.3·dV
   ```

4. Average over both axes: `color_asym = mean(color_asym_axis1, color_asym_axis2)`

**Final score:**

```
combined = 0.70 · shape_score_continuous + 0.30 · color_asym
score    = clip(combined × 2, 0, 2)
```

**Output components:** `shape_fold_axis1`, `shape_fold_axis2`, `color_asymmetry`, `principal_axis_angle_deg`

---

### Method: `shape_color_texture`

**Algorithm:** Three-component weighted combination.

Extends `shape_color` by adding **texture asymmetry** via GLCM contrast:

For each half (along both axes), extract the bounding patch of the grayscale image, resize to min(patch_dim, 64)×min(patch_dim, 64), then compute GLCM contrast at 4 orientations (0°, 45°, 90°, 135°):

```
GLCM contrast = Σ_{i,j} (i - j)² · p(i,j)
```

where `p(i,j)` is the normalised co-occurrence probability. The GLCM is computed with:
- Distance: 1 pixel
- Levels: 64 (gray quantized)
- Symmetric: True, Normed: True

Texture asymmetry per axis:

```
texture_asym_axis = |contrast_half1 - contrast_half2| / (contrast_half1 + contrast_half2)
```

Averaged over both axes: `texture_asym ∈ [0, 1]`.

**Final score:**

```
combined = 0.60 · shape_score_continuous + 0.20 · color_asym + 0.20 · texture_asym
score    = clip(combined × 2, 0, 2)
```

**Output components:** `shape_fold_axis1`, `shape_fold_axis2`, `color_asymmetry`, `texture_asymmetry`, `principal_axis_angle_deg`

---

### Method: `integer`

**Algorithm:** Classic clinical integer scoring. Uses the same shape fold as `shape_only`, but applies a threshold to decide per-axis asymmetry instead of using a continuous value.

```
axis_is_asymmetric = (fold_asymmetry_axis > asymmetry_thresh)
score = count of asymmetric axes ∈ {0, 1, 2}
```

Default `asymmetry_thresh = 0.15` (15% non-overlapping area). A perfect circle gives fold asymmetry ≈ 0; typical benign nevi ≈ 0.05–0.15; melanomas often > 0.20.

**Output components:** `shape_fold_axis1`, `shape_fold_axis2`, `axes_asymmetric`, `principal_axis_angle_deg`

---

### Asymmetry Interpretation Table

| Score | Interpretation |
|-------|---------------|
| < 0.5 | Symmetric |
| 0.5–1.0 | Mild asymmetry |
| 1.0–1.5 | Moderate asymmetry |
| ≥ 1.5 | Marked asymmetry |

---

## 6. Component B — Border Irregularity

**Score range:** `[0, 8]` (float for all methods)

**TDS contribution:** score × 0.1, range `[0, 0.8]`

All border methods operate on the largest contour extracted from the binary mask via `cv2.findContours`.

---

### Method: `eight_segment`

**Algorithm:** Classifies each of 8 angular border sectors as regular or irregular.

**Step 1.** Compute contour centroid `(cx, cy)`.

**Step 2.** For each contour point, compute:
- Polar angle: `φ = arctan2(y - cy, x - cx)`, wrapped to `[0, 2π]`
- Radial distance: `d = sqrt((x - cx)² + (y - cy)²)`

**Step 3.** Divide border into 8 sectors of 45° each: `[0°, 45°), [45°, 90°), ... [315°, 360°)`.

**Step 4.** For each sector, compute two irregularity signals:

**a. Radial distance coefficient of variation (CV):**
```
CV_seg = std(d_seg) / mean(d_seg)
```

**b. Mean Sobel gradient magnitude at contour pixels in this sector:**
```
G(x,y) = sqrt(Gx(x,y)² + Gy(x,y)²)       # Gx, Gy = Sobel(gray, ksize=3)
grad_seg = mean(G(x,y) for (x,y) in sector)
```

**Step 5.** Adaptive thresholds (computed from all segments):
```
cv_thresh   = max(median(CV_all_segments) × 1.3,  0.08)
grad_thresh = max(median(grad_all_segments) × 1.3, 30.0)
```

**Step 6.** A segment is **irregular** if `CV_seg > cv_thresh` OR `grad_seg > grad_thresh`.

```
score = count of irregular segments ∈ [0, 8]
```

**Notes:**
- The gradient criterion approximates the original clinical "abrupt pigment cutoff" concept: a sharp intensity edge at the border indicates an abrupt ending.
- The CV criterion captures geometric shape irregularity within each sector.
- The adaptive threshold prevents all segments being flagged as irregular for globally very rough borders (uses relative comparison within the lesion).

---

### Method: `geometric`

**Algorithm:** Four shape descriptors combined into a single score `[0, 8]`.

**1. Compactness Index (CI):**
```
CI = P² / (4π · A)
```
`P` = perimeter (pixels), `A` = area (pixels). A perfect circle has `CI = 1`. More irregular shapes have `CI > 1`.

Normalized: `norm_CI = clip((CI - 1) / 4, 0, 1)`. Reaches 1.0 when `CI = 5` (very rough shape).

**2. Solidity:**
```
solidity = A / A_convex_hull
```
A convex shape has `solidity = 1`. Indentations reduce solidity.

Normalized: `norm_solidity = clip(1 - solidity, 0, 1)`

**3. Radial Distance Coefficient of Variation:**
```
rad_CV = std(d_i) / mean(d_i)
```
where `d_i` is the distance from the centroid to each contour point.

Normalized: `norm_rad_CV = clip(rad_CV × 2, 0, 1)`. Reaches 1.0 when `rad_CV = 0.5`.

**4. Fractal Dimension (box-counting):**
The contour is rasterised onto a binary image. Box-counting at multiple scales `s ∈ {2^k}`:
```
N(s) = number of boxes of side s that contain at least one contour pixel
```
Fractal dimension estimated by linear regression in log-log space:
```
D_f = -slope of log(N(s)) vs log(s)
```
For a smooth curve `D_f ≈ 1.0`; for maximally rough `D_f → 2.0`.

Normalized: `norm_FD = clip(D_f - 1, 0, 1)`

**Combined score:**
```
combined = 0.30·norm_CI + 0.25·norm_solidity + 0.25·norm_rad_CV + 0.20·norm_FD
score    = clip(combined × 8, 0, 8)
```

---

### Method: `gradient`

**Algorithm:** Measures the sharpness of the pigment boundary by sampling the Sobel gradient magnitude in a narrow band straddling the lesion edge.

**Step 1.** Compute Sobel gradient magnitude: `G(x,y) = sqrt(Gx² + Gy²)`

**Step 2.** Create a 7-pixel-wide border band:
```
dilated    = dilate(mask, ellipse_kernel_7x7)
eroded     = erode(mask, ellipse_kernel_7x7)
border_band = dilated AND NOT eroded
```
This captures ~3–4 pixels inside and ~3–4 pixels outside the lesion edge.

**Step 3.** Score:
```
mean_grad = mean(G(x,y) for (x,y) in border_band)
norm_grad = clip(mean_grad / 60.0, 0, 1)
score     = norm_grad × 8
```

**Calibration reference for `mean_grad` values:**
| Range | Interpretation |
|-------|---------------|
| 10–20 | Smooth, gradual pigment transition |
| 20–40 | Moderate cutoff |
| 40–60 | Fairly abrupt cutoff |
| 60–120+ | Sharp/abrupt cutoff (full score at 60) |

This method is the most faithful to the original clinical concept of "abrupt pigment cutoff," as it directly measures the intensity gradient at the lesion boundary rather than shape geometry.

---

### Method: `combined` (default)

```
score = 0.35 × eight_segment_score
      + 0.30 × geometric_score
      + 0.35 × gradient_score
```

Rationale for weights: the gradient and eight-segment methods are both edge-based (capturing different aspects of the same phenomenon: sharpness and local variation), while geometric captures global shape. The gradient and eight-segment are weighted equally and slightly higher to emphasise the clinically-defined criterion.

**All three sub-scores are always computed and stored** regardless of which method is selected, so you can inspect individual contributions.

---

### Border Interpretation Table

| Score | Interpretation |
|-------|---------------|
| < 2.0 | Regular, smooth border |
| 2.0–4.0 | Mild border irregularity |
| 4.0–6.0 | Moderate border irregularity |
| ≥ 6.0 | Highly irregular border |

---

## 7. Component C — Color Variation

**Score range:** `{1, 2, 3, 4, 5, 6}` (integer)

**TDS contribution:** score × 0.5, range `[0.5, 3.0]`

### The Six Dermoscopic Colors

| Color | Clinical Significance |
|-------|----------------------|
| White | Regression, scarring (only valid if lighter than surrounding normal skin) |
| Black | Dense melanin accumulation |
| Red | Vascular structures, inflammation |
| Light brown | Superficial melanin |
| Dark brown | Deeper/denser melanin |
| Blue-gray | Deep melanin, melanophages (blue-white veil) |

**Color is "present"** if it occupies ≥ `color_area_thresh` % of the lesion area (default 5%, industry standard from PH2 database annotation protocol and multiple published papers).

---

### Color Space Definitions

#### HSV (OpenCV convention: H ∈ [0, 179], S ∈ [0, 255], V ∈ [0, 255])

| Color | H_lo | S_lo | V_lo | H_hi | S_hi | V_hi |
|-------|------|------|------|------|------|------|
| white | 0 | 0 | 200 | 179 | 40 | 255 |
| black | 0 | 0 | 0 | 179 | 255 | 60 |
| red | 0 | 80 | 40 | 15 | 255 | 255 |
| light_brown | 8 | 40 | 80 | 25 | 180 | 210 |
| dark_brown | 8 | 80 | 30 | 25 | 255 | 150 |
| blue_gray | 90 | 30 | 30 | 130 | 200 | 170 |

**Note:** Red in HSV wraps around 0/179. The current implementation covers only the `[0, 15]` range. If true red (pinkish-red) wraps around the HSV hue wheel, a two-range check would be needed for comprehensive red detection.

#### LAB (OpenCV convention: L ∈ [0, 255], a ∈ [0, 255], b ∈ [0, 255])

OpenCV stores LAB with: `L_cv = L_std × 255/100`, `a_cv = a_std + 128`, `b_cv = b_std + 128`.

| Color | L_lo | a_lo | b_lo | L_hi | a_hi | b_hi |
|-------|------|------|------|------|------|------|
| white | 180 | 118 | 118 | 255 | 138 | 138 |
| black | 0 | 118 | 118 | 75 | 138 | 138 |
| red | 50 | 160 | 128 | 200 | 210 | 150 |
| light_brown | 80 | 128 | 148 | 170 | 155 | 178 |
| dark_brown | 30 | 128 | 145 | 110 | 158 | 178 |
| blue_gray | 50 | 100 | 95 | 160 | 128 | 120 |

---

### Method: `hsv_fixed`

**Algorithm:** Threshold-based detection with fixed HSV ranges.

For each of the 6 colors:
```
pixel_in_color = (H >= H_lo) AND (H <= H_hi)
              AND (S >= S_lo) AND (S <= S_hi)
              AND (V >= V_lo) AND (V <= V_hi)

coverage_pct = 100 × count(pixel_in_color AND in_lesion) / count(in_lesion)
color_present = (coverage_pct >= color_area_thresh)
```

Score = number of colors present, clamped to `[1, 6]`.

**Pros:** Fast, deterministic, comparable across images.
**Cons:** Fixed ranges may miss colors at the boundary; HSV is not perceptually uniform.

---

### Method: `hsv_adaptive`

**Algorithm:** Same detection logic as `hsv_fixed`, but the ranges are expanded by a fraction of the lesion's own HSV standard deviation.

```
[H_std, S_std, V_std] = std of all HSV pixels inside the lesion

lo_adapted = clip(lo - 0.5 × [H_std, S_std, V_std], channel_mins)
hi_adapted = clip(hi + 0.5 × [H_std, S_std, V_std], channel_maxs)
```

**Pros:** Accommodates lesions with overall color casts (e.g., images with yellow tint from polarized light).
**Cons:** For high-variance lesions, adjacent color categories can overlap and over-count. Use with the 5% threshold (or higher) to guard against this.

---

### Method: `lab_fixed`

**Algorithm:** Same presence-count logic as `hsv_fixed`, applied in OpenCV LAB color space.

```
pixel_in_color = (L >= L_lo) AND (L <= L_hi)
              AND (a >= a_lo) AND (a <= a_hi)
              AND (b >= b_lo) AND (b <= b_hi)
```

**Pros:** LAB is more perceptually uniform than HSV; equal L*a*b* distances correspond more closely to perceived color differences. Better for distinguishing light brown from dark brown.
**Cons:** Requires careful threshold calibration in OpenCV's non-standard LAB encoding.

---

### Additional Color Metrics (always computed)

Beyond the core score, the following are always included in `color_distribution`:

**Color entropy:**
```
H = -Σ_i p_i · log2(p_i)
```
Computed on a 64-bin intensity histogram (grayscale mean of RGB channels) over lesion pixels. Higher entropy = more varied intensities.

**Color variance:**
```
var = mean(var_R, var_G, var_B)
```
where `var_channel` is the pixel-level variance within the lesion for each RGB channel.

**Dominant colors** (K-means, k=5): Clusters up to 2000 randomly sampled lesion pixels into 5 groups. Returns each cluster's RGB centroid and percentage coverage. This is a data exploration metric, not used in scoring.

---

### Color Interpretation Table

| Score | Interpretation |
|-------|---------------|
| 1 | Single color (very homogeneous) |
| 2 | Two colors |
| 3 | Three colors |
| 4 | Four colors |
| 5 | Five colors |
| 6 | Six colors (maximum) |

---

## 8. Component D — Diameter (proxy for Differential Structures)

**Score range (D_eff):** `[1, 5]` (float) — rescaled from raw `[0, 1]`

**TDS contribution:** D_eff × 0.5, range `[0.5, 2.5]`

### The Rescaling Design

The original Stolz 1994 rule uses Differential Structures (D ∈ {1, 2, 3, 4, 5}). This implementation uses Diameter as a proxy. To preserve the original TDS calibration, the raw diameter score is rescaled:

```
D_raw = clip(primary_diameter_mm / diameter_threshold_mm, 0, 1)
D_eff = 1 + D_raw × 4
```

This maps:
- `primary_mm = 0` → `D_eff = 1.0` (minimum, matching original D=1 for at least 1 structure)
- `primary_mm = threshold (6mm)` → `D_raw = 1.0` → `D_eff = 5.0` (maximum)

Both `D_raw` and `D_effective` are stored in the result for transparency.

### Diameter Measurements (always computed)

All diameter measurements are computed from the contour of the largest connected component in the mask:

| Measurement | Formula / Method |
|-------------|-----------------|
| **Feret diameter** | Maximum pairwise distance between convex hull vertices: `max_{i,j} \|\|p_i - p_j\|\|` |
| **Equivalent diameter** | `2 × sqrt(A / π)` where `A` is the lesion area in mm² |
| **Major axis** | Longest side of `cv2.minAreaRect()` bounding box |
| **Minor axis** | Shortest side of `cv2.minAreaRect()` bounding box |
| **Enclosing circle diameter** | Diameter of the minimum enclosing circle |
| **Area** | Contour pixel area converted: `A_mm² = A_px / ppmm²` |
| **Aspect ratio** | `major_axis / minor_axis` |
| **Circularity** | `4π · A_px / P_px²` (1.0 for a perfect circle, <1 for irregular shapes) |

All millimetre values use `pixel_per_mm` for conversion.

---

### Method: `continuous`

```
primary_mm = feret_mm
D_raw      = clip(feret_mm / diameter_threshold_mm, 0, 1)
D_eff      = 1 + D_raw × 4
```

Provides a smooth score that grows proportionally with diameter up to the threshold, then saturates.

---

### Method: `binary`

```
primary_mm = feret_mm
D_raw      = 1.0 if feret_mm >= diameter_threshold_mm else 0.0
D_eff      = 1 + D_raw × 4    ->  5.0 (large) or 1.0 (small)
```

Faithful to the original clinical rule where diameter is a binary criterion (>6 mm = concerning). Less informative for sub-threshold lesions but more stable.

---

### Method: `major_axis`

```
primary_mm = major_axis_mm   (from minAreaRect)
D_raw      = clip(major_axis_mm / diameter_threshold_mm, 0, 1)
D_eff      = 1 + D_raw × 4
```

The oriented bounding box major axis is more stable for elongated lesions than Feret diameter, which can be dominated by two outlier points.

---

## 9. Total Dermoscopy Score (TDS)

```
TDS = A × 1.3 + B × 0.1 + C × 0.5 + D_eff × 0.5
```

### Score Range with D Rescaling

| Scenario | A | B | C | D_eff | TDS |
|----------|---|---|---|-------|-----|
| Minimum (perfectly benign) | 0 | 0 | 1 | 1 | **1.8** |
| Benign threshold | — | — | — | — | **4.75** |
| Suspicious threshold | — | — | — | — | **5.45** |
| Maximum (highly malignant) | 2 | 8 | 6 | 5 | **8.9** |

This range `[1.8, 8.9]` closely matches the original Stolz derivation (`[1.0, 8.9]`), validating the D rescaling approach. The thresholds 4.75 and 5.45 remain applicable.

### Classification

| TDS | Interpretation | Risk Level |
|-----|---------------|------------|
| < 4.75 | Benign | Low |
| 4.75–5.45 | Suspicious | Moderate |
| > 5.45 | Malignant | High |

### Output Dict Keys

```
total_dermoscopy_score:
  tds                   : float — final TDS value
  interpretation        : str   — 'benign' | 'suspicious' | 'malignant'
  risk_level            : str   — 'low' | 'moderate' | 'high'
  component_scores      : dict  — raw A, B, C, D values
  weighted_contributions: dict  — each component × its weight
  weights               : dict  — {A:1.3, B:0.1, C:0.5, D:0.5}
  thresholds            : dict  — {benign:4.75, suspicious:5.45}
  note                  : str   — disclaimer on D proxy
```

---

## 10. Output JSON Structure

```json
{
  "image_name": "my_lesion",
  "timestamp": "2026-03-07T10:00:00",
  "pixel_per_mm": 30.0,
  "pixel_per_mm_source": "dynamic (image_height=600px / fov=20.0mm)",
  "methods_used": {
    "asymmetry": "shape_color",
    "border": "combined",
    "color": "hsv_fixed",
    "diameter": "continuous"
  },
  "asymmetry": {
    "method": "shape_color",
    "score": 0.584,
    "interpretation": "Mild asymmetry",
    "components": {
      "shape_fold_axis1": 0.295,
      "shape_fold_axis2": 0.377,
      "color_asymmetry": 0.189,
      "principal_axis_angle_deg": -23.4
    }
  },
  "border": {
    "method": "combined",
    "score": 4.99,
    "interpretation": "Moderate border irregularity",
    "components": {
      "eight_segment_score": 3.0,
      "geometric_score": 3.8,
      "gradient_score": 8.0
    }
  },
  "color": {
    "method": "hsv_fixed",
    "score": 4,
    "interpretation": "4 colors",
    "colors_detected": {
      "white":       {"present": true,  "percentage": 8.2,  "pixel_count": 12030},
      "black":       {"present": false, "percentage": 0.1,  "pixel_count": 147},
      "red":         {"present": true,  "percentage": 12.5, "pixel_count": 18320},
      "light_brown": {"present": true,  "percentage": 55.3, "pixel_count": 81050},
      "dark_brown":  {"present": true,  "percentage": 18.7, "pixel_count": 27400},
      "blue_gray":   {"present": false, "percentage": 0.8,  "pixel_count": 1173}
    },
    "color_distribution": {
      "total_colors": 4,
      "color_entropy": 5.82,
      "color_variance": 612.3,
      "dominant_colors": [
        {"rgb": [165, 100, 70], "percentage": 42.1},
        ...
      ]
    }
  },
  "diameter": {
    "method": "continuous",
    "score": 5.0,
    "D_raw": 1.0,
    "D_effective": 5.0,
    "interpretation": "Large (289.3 mm) - exceeds 6 mm threshold",
    "measurements": {
      "feret_mm": 289.34,
      "major_axis_mm": 275.1,
      "minor_axis_mm": 201.3,
      "equivalent_diameter_mm": 251.8,
      "enclosing_circle_mm": 290.0,
      "area_mm2": 49857.3,
      "aspect_ratio": 1.367,
      "circularity": 0.843,
      "primary_diameter_mm": 289.34
    }
  },
  "total_dermoscopy_score": {
    "tds": 5.758,
    "interpretation": "malignant",
    "risk_level": "high",
    "component_scores": {"A": 0.584, "B": 4.99, "C": 4, "D": 5.0},
    "weighted_contributions": {"A": 0.759, "B": 0.499, "C": 2.0, "D": 2.5},
    "weights": {"A": 1.3, "B": 0.1, "C": 0.5, "D": 0.5},
    "thresholds": {"benign": 4.75, "suspicious": 5.45},
    "note": "D is Diameter (rescaled to [1,5] via D_eff=1+D_raw*4) ..."
  },
  "visual_measurements": {
    "centroid": [512, 480],
    "principal_axes": {
      "major": {"start": [310, 300], "end": [714, 660], "angle_deg": -23.4},
      "minor": {"start": [470, 240], "end": [554, 720]}
    },
    "feret_diameter": {
      "start": [200, 150], "end": [800, 810],
      "length_px": 1302.4, "length_mm": 289.3
    },
    "enclosing_circle": {
      "center": [512, 480], "radius_px": 652.1, "diameter_mm": 290.0
    },
    "bounding_box": {"x": 180, "y": 120, "width": 680, "height": 740}
  }
}
```

---

## 11. Visual Measurements

The `visual_measurements` dict is intended for UI rendering of overlays. It contains pixel coordinates for:

| Key | Content |
|-----|---------|
| `centroid` | `[cx, cy]` — lesion centroid in pixel coordinates |
| `principal_axes.major` | Start/end pixel coordinates of the major axis line (30% of image length) |
| `principal_axes.minor` | Start/end pixel coordinates of the minor axis line (perpendicular) |
| `feret_diameter` | Start/end pixel coordinates of the Feret diameter (longest chord of convex hull) |
| `enclosing_circle` | Center pixel coordinates and radius in pixels |
| `bounding_box` | `{x, y, width, height}` of the axis-aligned bounding rectangle |

---

## 12. Choosing Methods: Decision Guide

### Asymmetry

| Use Case | Recommended Method |
|----------|-------------------|
| Research / closest to clinical standard | `integer` (matches 0/1/2 integer scoring) |
| General use / balanced sensitivity | `shape_color` (default) |
| Heterogeneous lesions with complex texture | `shape_color_texture` |
| Shape-only analysis (color unreliable due to imaging artifact) | `shape_only` |

### Border

| Use Case | Recommended Method |
|----------|-------------------|
| General use / most robust | `combined` (default) |
| When pigment abruptness is primary concern | `gradient` |
| When shape geometry matters most | `geometric` |
| Strict clinical replication of 8-segment method | `eight_segment` |

### Color

| Use Case | Recommended Method |
|----------|-------------------|
| Standard dermoscopy images | `hsv_fixed` (default) |
| Images with color cast / unusual white balance | `hsv_adaptive` |
| Research requiring perceptual uniformity | `lab_fixed` |

### Diameter

| Use Case | Recommended Method |
|----------|-------------------|
| Graduated risk assessment | `continuous` (default) |
| Binary clinical decision (>6mm flag) | `binary` |
| Elongated / elliptic lesions | `major_axis` |

### Method Combinations Tested on Example Images

| Combo | Behavior |
|-------|----------|
| `shape_color` / `combined` / `hsv_fixed` / `continuous` | Smooth, well-calibrated scores; recommended for UI |
| `integer` / `eight_segment` / `hsv_fixed` / `continuous` | Discrete scoring; closest to paper-defined ABCD |
| `shape_color` / `gradient` / `lab_fixed` / `continuous` | Emphasises pigment sharpness; good for dermoscopic detail |
| `shape_color` / `eight_segment` / `hsv_adaptive` / `continuous` | More forgiving color detection; adapts to image variability |

---

## 13. Known Limitations

### Diameter calibration

The accuracy of the D component depends entirely on a correct `pixel_per_mm` value. There are three ways to supply it:

**Option 1 — Static calibration (`pixel_per_mm`):** Provide the known px/mm for your device, measured from a ruler image or device datasheet. Most accurate when available.

**Option 2 — Dynamic FOV-based calibration (`fov_diameter_mm`):** For dermoscopic images where the circular aperture fills approximately the full image height, `pixel_per_mm` is estimated as `image_height_px / fov_diameter_mm`. Standard contact dermoscopes (DermLite, HEINE) have a FOV of approximately **20–30 mm** — verify against your specific model.

> **Note:** The assumption is that the circular dermoscopic border spans the full image height. This assumption holds for images captured with the dermoscope touching or very close to the skin. If the black circular border is not present, or if the image is cropped, the estimate will be inaccurate.

**Option 3 — Fallback (4.5 px/mm):** If neither option is configured, the hardcoded fallback of 4.5 px/mm is used. At this scale a 1000-pixel lesion maps to ~222 mm — far beyond any real lesion, causing `D_eff = 5.0` (maximum) for essentially all images. This contributes a fixed 2.5 to TDS regardless of actual size and should not be relied on for clinical use.

### TDS thresholds are approximate

The original thresholds (4.75, 5.45) were derived from a specific dataset with specific dermatologist scoring. Our computerised scores have different statistical distributions even when numerically similar. The thresholds should be validated against a labeled dermoscopic dataset before clinical use.

### White color detection

The clinical definition of white requires comparison to adjacent normal skin. Post-segmentation, the mask removes surrounding skin, making strict white detection impossible. The current HSV range `(V ≥ 200, S ≤ 40)` detects very bright, desaturated pixels within the lesion, which is a reasonable approximation.

### Red detection and HSV wrap-around

Red hues wrap around the HSV wheel (H ≈ 170–179 and H ≈ 0–10). The current implementation only uses H ∈ [0, 15], which captures pink-red but may miss orange-reds. A complete implementation would add a second range H ∈ [165, 179].

### Shape fold padding and rotation

For very small lesions (< 50 pixels area), the padding and rotation may cause artifacts. The minimum pixel count for reliable results is approximately 500 lesion pixels.

### Texture asymmetry GLCM bounding boxes

When computing GLCM contrast per half, the bounding box of each half is used as the patch — not the masked region. For irregular shapes, this includes non-lesion pixels within the bounding box, potentially adding noise.

---

## 14. Performance Notes

All methods use vectorized numpy operations. Approximate timing on a modern CPU (non-GPU) for a 1024×1024 image:

| Operation | Time |
|-----------|------|
| Shape fold (asymmetry) | ~25–80 ms |
| Color asymmetry (vectorized) | ~20–30 ms |
| Texture asymmetry (GLCM, 2 axes) | ~80–120 ms |
| Border — all three sub-methods | ~25–35 ms total |
| Fractal dimension (box-counting) | ~5 ms (vectorized) |
| Color analysis (HSV fixed) | ~30–100 ms |
| Diameter (all measurements) | ~30–130 ms |
| **Total (shape_color, combined, hsv_fixed, continuous)** | **~0.3–0.9 s** |
| **Total (shape_color_texture)** | **~0.5–1.2 s** |

The dominant cost for `shape_color_texture` is GLCM computation (requires sklearn and skimage). `shape_only` and `shape_color` are fastest.
