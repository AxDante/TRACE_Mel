"""Tie-aware image-level metrics and reproducible percentile intervals.

Primary intervals use class-stratified image resampling (4,000 replicates,
seed 20260731). Ordinary resampling remains available for stand-alone and
ablation analyses. Thresholds fitted here are descriptive, not deployment rules.
"""
from __future__ import annotations

import numpy as np

BOOT_REPS = 4000
SEED = 20260731


def _inputs(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = np.asarray(scores, dtype=np.float64)
    raw_y = np.asarray(labels)
    if s.ndim != 1 or raw_y.ndim != 1 or s.size != raw_y.size or not s.size:
        raise ValueError("scores and labels must be nonempty, equally sized 1-D arrays")
    if not np.all(np.isin(raw_y, [0, 1])):
        raise ValueError("labels must contain only binary 0/1 values")
    if not np.all(np.isfinite(s)) or np.any((s < 0) | (s > 1)):
        raise ValueError("scores must be finite probabilities in [0, 1]")
    y = raw_y.astype(bool)
    if not y.any() or y.all():
        raise ValueError("scoring requires both melanoma and non-melanoma classes")
    return s, y


def _auroc(s: np.ndarray, y: np.ndarray) -> float:
    n_pos = int(y.sum())
    n_neg = y.size - n_pos
    order = np.argsort(s, kind="stable")
    sorted_scores = s[order]
    starts = np.r_[0, np.flatnonzero(np.diff(sorted_scores)) + 1]
    ends = np.r_[starts[1:], s.size]
    ranks = np.repeat((starts + ends + 1) / 2.0, ends - starts)
    return float((ranks[y[order]].sum() - n_pos * (n_pos + 1) / 2.0)
                 / (n_pos * n_neg))


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Mann-Whitney AUROC: positive/negative score ties contribute one half."""
    s, y = _inputs(scores, labels)
    return _auroc(s, y)


def brier(scores: np.ndarray, labels: np.ndarray) -> float:
    s, y = _inputs(scores, labels)
    return float(np.mean((s - y) ** 2))


def joint_auroc_bootstrap(scores: np.ndarray, labels: np.ndarray,
                          reps: int = BOOT_REPS, seed: int = SEED,
                          stratified: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Return method AUROCs and joint replicates for an images-by-method matrix.

    Each replicate applies exactly the same image indices to every method.
    Stratification preserves each class count. Ordinary replicates containing
    only one class are omitted jointly, never independently across methods.
    """
    matrix = np.asarray(scores, dtype=np.float64)
    if matrix.ndim != 2 or not matrix.shape[1]:
        raise ValueError("scores must be an images-by-method matrix")
    _, y = _inputs(matrix[:, 0], labels)
    if not np.all(np.isfinite(matrix)) or np.any((matrix < 0) | (matrix > 1)):
        raise ValueError("scores must be finite probabilities in [0, 1]")
    if isinstance(reps, bool) or not isinstance(reps, (int, np.integer)) or reps < 1:
        raise ValueError("bootstrap replicates must be a positive integer")
    rng = np.random.default_rng(seed)
    positive, negative = np.flatnonzero(y), np.flatnonzero(~y)
    point = np.array([_auroc(col, y) for col in matrix.T])
    samples = []
    for _ in range(reps):
        if stratified:
            idx = np.concatenate((rng.choice(positive, positive.size),
                                  rng.choice(negative, negative.size)))
        else:
            idx = rng.integers(0, y.size, y.size)
        yy = y[idx]
        if not yy.any() or yy.all():
            continue
        sampled = matrix[idx]
        samples.append([_auroc(col, yy) for col in sampled.T])
    if not samples:
        raise ValueError("no bootstrap replicate contains both classes; increase --reps")
    return point, np.asarray(samples)


def auroc_ci(scores: np.ndarray, labels: np.ndarray, reps: int = BOOT_REPS,
             seed: int = SEED, stratified: bool = True) -> tuple[float, float, float]:
    """Point estimate and percentile interval; primary default is stratified."""
    s, y = _inputs(scores, labels)
    point, samples = joint_auroc_bootstrap(
        s[:, None], y, reps, seed, stratified)
    lo, hi = np.percentile(samples[:, 0], [2.5, 97.5])
    return float(point[0]), float(lo), float(hi)


def auroc_diff_ci(a: np.ndarray, b: np.ndarray, labels: np.ndarray,
                  reps: int = BOOT_REPS, seed: int = SEED,
                  stratified: bool = False) -> tuple[float, float, float, bool]:
    """Paired AUROC(a)-AUROC(b); historical paired default is ordinary."""
    point, samples = joint_auroc_bootstrap(
        np.column_stack((a, b)), labels, reps, seed, stratified)
    lo, hi = np.percentile(samples[:, 0] - samples[:, 1], [2.5, 97.5])
    return float(point[0] - point[1]), float(lo), float(hi), bool(lo > 0 or hi < 0)


def _at_threshold(s: np.ndarray, y: np.ndarray, threshold: float) -> dict[str, float]:
    pred = s >= threshold
    tp, fp = int((pred & y).sum()), int((pred & ~y).sum())
    fn, tn = int((~pred & y).sum()), int((~pred & ~y).sum())
    return {
        "threshold": float(threshold), "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp), "accuracy": (tp + tn) / y.size,
        "ppv": tp / (tp + fp) if tp + fp else float("nan"),
        "nne": (tp + fp) / tp if tp else float("nan"),
        "missed_melanomas": fn,
    }


def operating_point(scores: np.ndarray, labels: np.ndarray,
                    min_sensitivity: float = 0.95,
                    mode: str = "sensitivity") -> dict[str, float]:
    """Fit a sensitivity floor or Youden J, or use the fixed 0.5 cutoff.

    The floor maximizes specificity, then realized sensitivity. Youden ties use
    the first ROC point in descending-threshold order (including all-negative).
    Positivity is always score >= threshold.
    """
    s, y = _inputs(scores, labels)
    if mode == "fixed0.5":
        return _at_threshold(s, y, 0.5)
    if mode not in {"sensitivity", "youden"}:
        raise ValueError(f"unknown operating-point mode: {mode}")
    if mode == "sensitivity" and not 0 <= min_sensitivity <= 1:
        raise ValueError("sensitivity floor must be in [0, 1]")
    thresholds = np.r_[np.nextafter(s.max(), np.inf), np.unique(s)[::-1]]
    candidates = [_at_threshold(s, y, threshold) for threshold in thresholds]
    if mode == "youden":
        return max(candidates, key=lambda p: p["sensitivity"] + p["specificity"] - 1)
    eligible = [p for p in candidates if p["sensitivity"] >= min_sensitivity]
    return max(eligible, key=lambda p: (p["specificity"], p["sensitivity"]))


def mean_marginal_ci(scores: np.ndarray, labels: np.ndarray,
                     pairs: list[tuple[int, int]], reps: int = BOOT_REPS,
                     seed: int = SEED, stratified: bool = False
                     ) -> tuple[float, float, float]:
    """Mean of paired AUROC additions; all terms share images and replicates.

    Each pair is (with_channel_column, without_channel_column). Callers select
    one channel-specific common set before constructing the score matrix.
    """
    if len(pairs) != 7:
        raise ValueError("a four-channel marginal requires exactly seven nonempty-base pairs")
    point, samples = joint_auroc_bootstrap(scores, labels, reps, seed, stratified)
    added, base = np.asarray(pairs, dtype=int).T
    if min(added.min(), base.min()) < 0 or max(added.max(), base.max()) >= point.size:
        raise ValueError("marginal pair index is outside the score matrix")
    marginal = (samples[:, added] - samples[:, base]).mean(axis=1)
    lo, hi = np.percentile(marginal, [2.5, 97.5])
    return float((point[added] - point[base]).mean()), float(lo), float(hi)
