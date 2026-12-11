"""Arbiter validity and evidence eligibility; no model service required."""
import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import tracem.pipeline
import arbiter_prompt as arbiter
from assemble_bundle import assemble_record, index_rows
from run_arbiter import assess, parse_response


def assessment():
    return {
        "differential": [
            {"diagnosis": diagnosis, "probability": value, "reasoning": "Synthetic assessment"}
            for diagnosis, value in zip(arbiter.DIAGNOSIS_VOCAB[:5], (0.5, 0.1, 0.14, 0.05, 0.01))
        ],
        "melanoma_family_probability": 0.20,
        "management_recommendation": "excision",
        "evidence_summary": "Synthetic mixed evidence",
        "reasoning": "Synthetic disagreement requires assessment",
        "discordance_notes": "",
    }


class Responses:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.calls = 0

    def generate(self, prompt):
        self.calls += 1
        return next(self.responses)


class ArbiterValidityTests(unittest.TestCase):
    def test_explicit_probability_precedes_sum_and_absent_probability_falls_back(self):
        result = assessment()
        self.assertEqual(arbiter.validate(result), {})
        self.assertAlmostEqual(arbiter.melanoma_score(result), 0.20)
        del result["melanoma_family_probability"]
        self.assertEqual(arbiter.validate(result), {})
        self.assertAlmostEqual(arbiter.melanoma_score(result), 0.24)

    def test_bad_probability_is_repaired_once_or_remains_unscored(self):
        for value in (float("nan"), float("inf"), -0.1, 1.1, True, 10 ** 400):
            bad = assessment()
            bad["melanoma_family_probability"] = value
            provider = Responses([json.dumps(bad), json.dumps(assessment())])
            _, errors, score = assess(provider, "synthetic evidence")
            self.assertEqual(errors, {})
            self.assertEqual(provider.calls, 2)
            self.assertAlmostEqual(score, 0.20)
            provider = Responses([json.dumps(bad), json.dumps(bad)])
            _, errors, score = assess(provider, "synthetic evidence")
            self.assertTrue(errors)
            self.assertIsNone(score)
            self.assertEqual(provider.calls, 2)

    def test_duplicate_diagnoses_and_inconsistent_probabilities_are_invalid(self):
        result = assessment()
        result["differential"][1]["diagnosis"] = result["differential"][0]["diagnosis"]
        _, errors = parse_response(json.dumps(result))
        self.assertIn("differential[1].diagnosis", errors)
        result = assessment()
        result["melanoma_family_probability"] = 0.9
        self.assertIn("melanoma_family_probability", arbiter.validate(result))


class EvidenceEligibilityTests(unittest.TestCase):
    def test_failed_payload_cannot_become_usable_evidence(self):
        channels = {name: {} for name in arbiter.CHANNELS}
        channels["cnn"]["synthetic"] = {
            "image_id": "synthetic", "status": "error",
            "classification": {"final_predictions": {"melanoma": 0.99}},
        }
        record = assemble_record("synthetic", channels)
        self.assertEqual(record["channel_status"]["cnn"], "error")
        self.assertNotIn("classification", record)
        self.assertFalse(record["complete"])
        with self.assertRaises(ValueError):
            arbiter.build_evidence_context(record, "cnn")
        good = copy.deepcopy(channels)
        good["cnn"]["synthetic"]["status"] = "completed"
        usable = assemble_record("synthetic", good)
        self.assertIsNone(arbiter.channel_error(usable, "cnn"))
        with self.assertRaises(ValueError):
            arbiter.build_evidence_context(usable, "vlm_cnn")

    def test_duplicate_ids_and_unknown_subsets_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "duplicate image_id"):
            index_rows([{"image_id": "same"}, {"image_id": "same"}], Path("synthetic.jsonl"))
        for variant in ("", "full", "vlm_junk", "cn", "cnn_vlm"):
            with self.assertRaises(ValueError):
                arbiter.variant_channels(variant)


if __name__ == "__main__":
    unittest.main()
