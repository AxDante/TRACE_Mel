"""Numerical input-channel boundaries using synthetic data only."""
import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tracem.pipeline
from abcd_pipeline import convert_abcd_result
from tracem.channels.retrieval import PrecedentIndex, melanoma_share


class DiameterTests(unittest.TestCase):
    def test_provided_diameter_changes_tds_and_preserves_source(self):
        components = {
            "asymmetry": {"score": 1}, "border": {"score": 2},
            "color": {"score": 3},
            "diameter": {"score": 5, "measurements": {"primary_diameter_mm": 6}},
            "total_dermoscopy_score": {"tds": 5.5},
        }
        estimated = convert_abcd_result(image_id="synthetic", abcd_result=components,
                                        raw_response="", timing={})
        provided = convert_abcd_result(image_id="synthetic", abcd_result=components,
                                       measured_diameter_mm=6, raw_response="", timing={})
        self.assertTrue(estimated["parse_ok"])
        self.assertTrue(provided["parse_ok"])
        self.assertEqual(estimated["abcd"]["D_diameter_proxy"], 5)
        self.assertEqual(estimated["abcd"]["TDS_diameter"], 5.5)
        self.assertEqual(provided["abcd"]["D_diameter_proxy"], 2.2)
        self.assertEqual(provided["abcd"]["TDS_diameter"], 4.1)
        self.assertEqual(provided["abcd"]["diameter_source"], "provided")
        broken = copy.deepcopy(components)
        broken["asymmetry"].update(score=0, error="empty contour")
        failed = convert_abcd_result(image_id="synthetic", abcd_result=broken,
                                     raw_response="", timing={})
        self.assertFalse(failed["parse_ok"])
        self.assertIsNone(failed["abcd"])
        self.assertIn("empty contour", failed["parse_error"])


class RetrievalTests(unittest.TestCase):
    def test_real_jsonl_conversion_weighted_ranking_and_exclusion(self):
        image = np.zeros(512)
        image[0] = 1
        orthogonal = np.zeros(512)
        orthogonal[1] = 1
        vectors = (np.r_[image, -image], np.r_[orthogonal, image], np.r_[image, image])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # Convert two corpora through the actual CLI, then search the actual index.
            for corpus, entries in (("HAM10K", (0, 1)), ("PH2", (2,))):
                source = root / (corpus + ".jsonl")
                source.write_text("".join(json.dumps({
                    "id": f"synthetic_{i}", "embedding": vectors[i].tolist(),
                    "metadata": {"standardized_diagnosis": "nevus" if i == 1 else "melanoma",
                                 "diagnosis": "Synthetic histology", "age": "55"},
                }) + "\n" for i in entries))
                result = subprocess.run([
                    sys.executable, str(ROOT / "scripts/embed_corpus.py"),
                    "--dataset", corpus, "--source-jsonl", str(source), "--out", str(root),
                ], cwd=ROOT, text=True, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
            index = PrecedentIndex.from_archive(root)
            query = np.r_[image, image]
            self.assertEqual(index.search(query, top_k=1)[0].dataset, "PH2")
            neighbors = index.search(query, exclude_datasets=("PH2",), top_k=25)
            self.assertEqual([n.id for n in neighbors], ["synthetic_0", "synthetic_1"])
            np.testing.assert_allclose([n.score for n in neighbors], [0.4, 0.3], atol=1e-6)
            self.assertEqual(melanoma_share(neighbors), 0.5)
            reversed_weight = index.search(query, image_weight=0.3, exclude_datasets=("PH2",))
            self.assertEqual(reversed_weight[0].id, "synthetic_1")
            with self.assertRaisesRegex(ValueError, "removed every"):
                index.search(query, exclude_datasets=("PH2", "HAM10K"))
            with self.assertRaises(ValueError):
                melanoma_share([])


if __name__ == "__main__":
    unittest.main()
