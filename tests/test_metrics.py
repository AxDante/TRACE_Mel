"""Synthetic edge-case regressions; no models, assets, downloads or patient data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from analyze_predictions import SUBSETS, ablation, comparison
from score_predictions import load_labels, load_predictions, matched_ids
from tracem.eval.metrics import (auroc, auroc_ci, auroc_diff_ci,
                                 joint_auroc_bootstrap, operating_point)


class MetricTests(unittest.TestCase):
    def test_midrank_ties(self):
        self.assertEqual(auroc([0.1, 0.5, 0.5, 0.9], [0, 1, 0, 1]), 0.875)
        self.assertEqual(auroc([0.5, 0.5], [0, 1]), 0.5)

    def test_sensitivity_floor_prefers_sensitivity_at_equal_specificity(self):
        scores = np.r_[np.arange(1, 11) / 10, 0.0]
        labels = np.r_[np.ones(10), 0]
        op = operating_point(scores, labels, 0.9)
        self.assertEqual(op["threshold"], 0.1)
        self.assertEqual(op["sensitivity"], 1)
        self.assertEqual(op["specificity"], 1)

    def test_fixed_cutoff_is_not_sensitivity_target(self):
        op = operating_point([0.2, 0.3, 0.5, 0.8], [0, 1, 1, 0], mode="fixed0.5")
        self.assertEqual(op["threshold"], 0.5)
        self.assertEqual(op["sensitivity"], 0.5)
        self.assertEqual(op["specificity"], 0.5)

    def test_youden_uses_descending_roc_order_including_all_negative(self):
        op = operating_point([0.9, 0.1], [0, 1], mode="youden")
        self.assertGreater(op["threshold"], 0.9)
        self.assertEqual(op["sensitivity"], 0)
        self.assertEqual(op["specificity"], 1)

    def test_primary_bootstrap_preserves_classes_and_seed(self):
        scores = np.array([[0.9], [0.1]])
        point, samples = joint_auroc_bootstrap(scores, [1, 0], reps=32)
        self.assertEqual(samples.shape, (32, 1))
        np.testing.assert_array_equal(samples, np.ones((32, 1)))
        np.testing.assert_array_equal(point, [1])
        self.assertEqual(auroc_ci(scores[:, 0], [1, 0], reps=32), (1, 1, 1))
        matrix = np.array([[0.1], [0.7], [0.4], [0.6]])
        _, first = joint_auroc_bootstrap(matrix, [0, 0, 1, 1], reps=32)
        _, second = joint_auroc_bootstrap(matrix, [0, 0, 1, 1], reps=32)
        np.testing.assert_array_equal(first, second)
        _, ordinary = joint_auroc_bootstrap(scores, [1, 0], reps=32, stratified=False)
        self.assertLess(len(ordinary), 32)

    def test_identical_columns_have_exactly_zero_paired_interval(self):
        scores = [0.1, 0.5, 0.5, 0.9]
        self.assertEqual(auroc_diff_ci(scores, scores, [0, 0, 1, 1], reps=32), (0, 0, 0, False))

    def test_missing_class_and_invalid_probabilities_fail(self):
        with self.assertRaisesRegex(ValueError, "both.*classes"):
            auroc([0.2, 0.3], [1, 1])
        for scores in ([0.2, float("nan")], [0.2, float("inf")], [0.2, 1.1]):
            with self.assertRaisesRegex(ValueError, "finite probabilities"):
                auroc(scores, [0, 1])


class InputTests(unittest.TestCase):
    def test_nested_paths_and_failed_rows_are_consistently_excluded(self):
        rows = [
            {"image_id": "ok", "status": "completed", "classification": {"final_predictions": {"melanoma": 0.7}}},
            {"image_id": "badstatus", "status": "invalid", "classification": {"final_predictions": {"melanoma": 0.9}}},
            {"image_id": "error", "error": "failed", "classification": {"final_predictions": {"melanoma": 0.9}}},
            {"image_id": "nestederror", "classification": {"status": "error", "final_predictions": {"melanoma": 0.9}}},
            {"image_id": "parseerror", "parse_errors": ["bad probability"], "classification": {"final_predictions": {"melanoma": 0.9}}},
            *[{"image_id": f"invalid{n}", "classification": {"final_predictions": {"melanoma": value}}}
              for n, value in enumerate([float("nan"), float("inf"), -0.1, 1.1, True])],
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.jsonl"
            path.write_text("\n".join(json.dumps(row) for row in rows))
            scores, excluded = load_predictions(path, "classification.final_predictions.melanoma")
        self.assertEqual(scores, {"ok": 0.7})
        self.assertEqual(excluded["failed_status"], 4)
        self.assertEqual(excluded["invalid_score"], 5)

    def test_duplicate_even_failed_prediction_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.jsonl"
            path.write_text('{"image_id":"same","status":"error"}\n'
                            '{"image_id":"same","melanoma_score":0.5}\n')
            with self.assertRaisesRegex(ValueError, "duplicate image_id"):
                load_predictions(path, "melanoma_score")

    def test_missing_invalid_and_duplicate_labels_fail(self):
        with self.assertRaisesRegex(ValueError, "lack labels"):
            matched_ids({"method": {"unknown": 0.5}}, {"positive": True, "negative": False})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.csv"
            for content, error in [
                ("image_id,diagnosis\nx,melanoma\n", "require image_id,melanoma"),
                ("image_id,melanoma\nx,maybe\n", "must be 0/1"),
                ("image_id,melanoma\nx,1\nx,0\n", "duplicate image_id"),
            ]:
                path.write_text(content)
                with self.assertRaisesRegex(ValueError, error):
                    load_labels(path)

    def test_single_method_cli_and_existing_compare_to_share_valid_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            labels, first, second = (directory / name for name in ("labels.csv", "first.jsonl", "second.jsonl"))
            labels.write_text("image_id,melanoma\npositive,1\nnegative,0\nfailed,1\n")
            rows = [
                {"image_id": "positive", "status": "completed", "nested": {"score": 0.8}},
                {"image_id": "negative", "status": "completed", "nested": {"score": 0.2}},
                {"image_id": "failed", "status": "invalid", "nested": {"score": 0.9}},
            ]
            first.write_text("\n".join(json.dumps(row) for row in rows))
            second.write_text('{"image_id":"positive","melanoma_score":0.8}\n'
                              '{"image_id":"negative","melanoma_score":0.2}\n')
            completed = subprocess.run(
                [sys.executable, str(ROOT / "scripts/score_predictions.py"),
                 "--predictions", str(first), "--labels", str(labels),
                 "--score-field", "nested.score", "--compare-to", str(second),
                 "--compare-score-field", "melanoma_score",
                 "--operating-point", "fixed0.5", "--reps", "32"],
                check=True, text=True, capture_output=True,
            )
            result = json.loads(completed.stdout)
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["excluded_rows"]["failed_status"], 1)
        self.assertEqual(result["auroc_ci95"], [1, 1])
        self.assertEqual(result["operating_point_fixed0.5"]["threshold"], 0.5)
        self.assertEqual(result["comparison"]["n_shared"], 2)
        self.assertEqual(result["comparison"]["delta_ci95"], [0, 0])


class MatchedAnalysisTests(unittest.TestCase):
    def test_four_methods_use_one_common_set_for_every_difference(self):
        labels = {"p1": True, "p2": True, "n1": False, "n2": False}
        scores = {name: {image: float(label) for image, label in labels.items()}
                  for name in ("one", "two", "three", "four")}
        del scores["four"]["p2"]
        args = argparse.Namespace(reps=32, seed=123, bootstrap="stratified",
                                  sensitivity=0.95, operating_point="youden")
        result = comparison(args, labels, scores)
        self.assertEqual(result["n_shared"], 3)
        self.assertEqual(result["n_melanoma"], 1)
        self.assertEqual(len(result["paired_differences"]), 6)
        for difference in result["paired_differences"]:
            self.assertEqual(difference["delta_ci95"], [0, 0])

    def test_ablation_uses_fourteen_columns_and_seven_pairs_per_channel(self):
        labels = {"p1": True, "p2": True, "n1": False, "n2": False}
        # V alone reverses a perfectly wrong ordering; the other channels add nothing.
        scores = {subset: {image: float(label if "V" in subset else not label)
                           for image, label in labels.items()} for subset in SUBSETS}
        del scores["V"]["p2"]
        args = argparse.Namespace(reps=32, seed=123, bootstrap="ordinary")
        result = ablation(args, labels, scores)
        self.assertEqual(len(result["available_case_subsets"]), 15)
        self.assertEqual(result["available_case_subsets"]["V"]["n"], 3)
        for channel, marginal in result["matched_channel_marginals"].items():
            # A singleton is excluded only from its own seven-pair marginal.
            self.assertEqual(marginal["n_shared"], 4 if channel == "V" else 3)
            self.assertEqual(marginal["n_pairs"], 7)
            self.assertEqual(len({s for pair in marginal["pairs"] for s in pair.values()}), 14)
            expected = 1 if channel == "V" else 0
            self.assertEqual(marginal["mean_delta_auroc"], expected)
            self.assertEqual(marginal["delta_ci95"], [expected, expected])


if __name__ == "__main__":
    unittest.main()
