"""Spectral graph equations using the PyMatting and SciPy public APIs.

Graph assembly and solver wrappers are implemented here for TRACE-Mel. The
published method is credited in THIRD_PARTY_NOTICES.md; its implementation is
not vendored. PyMatting supplies nearest-neighbor search, not graph assembly.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import ArpackError, eigsh
import torch


def pixel_affinity(rgb, neighbors=(20, 10), spatial_weights=(2.0, 0.1)):
    """Sum symmetrized unit-weight RGB/position nearest-neighbor graphs."""
    from pymatting.util.kdtree import knn

    rows, columns = rgb.shape[:2]
    count = rows * columns
    horizontal, vertical = np.meshgrid(
        np.linspace(0.0, 1.0, columns), np.linspace(0.0, 1.0, rows))
    features = np.empty((count, 5), dtype=np.float32)
    features[:, :3] = rgb.reshape(count, 3)
    affinity = csr_matrix((count, count), dtype=np.float64)
    for size, weight in zip(neighbors, spatial_weights):
        features[:, 3] = (horizontal * weight).ravel()
        features[:, 4] = (vertical * weight).ravel()
        destinations = knn(features, features, k=size)[1].ravel()
        directed = csr_matrix(
            (np.ones(destinations.size),
             (np.repeat(np.arange(count), size), destinations)),
            shape=(count, count))
        affinity += directed + directed.T
    return affinity


def graph_laplacian(affinity, mode="comb", scale=1.0):
    """Return a float32 dense Laplacian and its stabilized degree matrix."""
    weights = np.asarray(affinity)
    degrees = weights.sum(axis=1)
    degrees = np.where(degrees < 1e-12, 1.0, degrees)
    if mode == "comb":
        laplacian = -weights.copy()
        laplacian.flat[::weights.shape[0] + 1] += degrees
    elif mode == "norm":
        inverse = 1.0 / np.sqrt(degrees)
        laplacian = -(inverse[:, None] * weights * inverse[None, :])
        laplacian.flat[::weights.shape[0] + 1] += scale
    else:
        raise NotImplementedError(f"unsupported Laplacian mode: {mode}")
    return laplacian.astype(np.float32, copy=False), diags(degrees)


def laplacian_modes(laplacian, degree, count=5):
    """Solve the generalized problem and orient mixed-sign modes consistently."""
    try:
        _, vectors = eigsh(laplacian, k=count, M=degree, sigma=0, which="LM")
    except (RuntimeError, ArpackError):
        _, vectors = eigsh(laplacian, k=count, M=degree, which="SM")
    modes = torch.as_tensor(vectors.T, dtype=torch.float32)
    positive_counts = torch.count_nonzero(modes > 0, dim=1)
    reverse = (positive_counts > modes.shape[1] / 2) & (positive_counts < modes.shape[1])
    modes[reverse] *= -1
    return modes
