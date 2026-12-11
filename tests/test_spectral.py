"""Small numerical contracts for the spectral segmentation graph."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import diags
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tracem.pipeline.components.segmentation.spectral import (
    graph_laplacian, laplacian_modes, pixel_affinity,
)


class SpectralGraphTests(unittest.TestCase):
    def test_neighbor_rounds_preserve_symmetric_edge_multiplicity(self):
        image = np.zeros((2, 2, 3), dtype=np.float64)
        image[:, :, 0] = [[0.0, 0.1], [0.4, 1.0]]
        graph = pixel_affinity(image, neighbors=(1, 2), spatial_weights=(0.0, 0.0))
        np.testing.assert_array_equal(graph.toarray(), [
            [4, 2, 0, 0], [2, 4, 1, 0], [0, 1, 4, 1], [0, 0, 1, 4]])

    def test_combinatorial_laplacian_removes_self_loops_and_stabilizes_isolates(self):
        affinity = np.array([[2.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        original = affinity.copy()
        laplacian, degree = graph_laplacian(affinity)
        np.testing.assert_array_equal(laplacian, [[1, -1, 0], [-1, 1, 0], [0, 0, 1]])
        np.testing.assert_array_equal(degree.diagonal(), [3, 1, 1])
        np.testing.assert_array_equal(affinity, original)
        self.assertEqual(laplacian.dtype, np.float32)

    def test_normalized_laplacian_uses_one_degree_per_vertex(self):
        affinity = np.array([[0.0, 2.0], [2.0, 0.0]])
        laplacian, degree = graph_laplacian(affinity, mode="norm", scale=2.0)
        np.testing.assert_allclose(laplacian, [[2, -1], [-1, 2]], atol=1e-7)
        np.testing.assert_array_equal(degree.diagonal(), [2, 2])

    def test_generalized_modes_satisfy_the_requested_problem(self):
        matrix = np.diag([1.0, 4.0, 3.0, 8.0]).astype(np.float32)
        degree = diags([1.0, 2.0, 1.0, 2.0])
        modes = laplacian_modes(matrix, degree, count=2)
        self.assertEqual(modes.dtype, torch.float32)
        values = []
        for vector in modes.numpy():
            value = (vector @ matrix @ vector) / (vector @ degree @ vector)
            np.testing.assert_allclose(matrix @ vector, value * (degree @ vector), atol=1e-5)
            values.append(value)
        np.testing.assert_allclose(sorted(values), [1.0, 2.0], atol=1e-5)

    def test_solver_fallback_preserves_sign_convention_and_float32_output(self):
        basis = np.array([[1, 1, -1], [1, 1, 1], [1, 1, -1], [1, -1, 1]], dtype=float)
        with patch("tracem.pipeline.components.segmentation.spectral.eigsh", side_effect=[
            RuntimeError("singular shift"), (np.arange(3), basis),
        ]):
            modes = laplacian_modes(np.eye(4), diags(np.ones(4)), count=3)
        np.testing.assert_array_equal(modes.numpy(), [[1, 1, 1, 1], [-1, -1, -1, 1], [-1, 1, -1, 1]])
        self.assertEqual(modes.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
