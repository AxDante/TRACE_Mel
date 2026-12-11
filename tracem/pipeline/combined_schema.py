import re
import math
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent
BENCHMARK_ROOT = ROOT.parent
PIPELINE_ROOT = BENCHMARK_ROOT.parent
VLM_ABCD_ROOT = BENCHMARK_ROOT / "vlm_abcd"

for p in (str(PIPELINE_ROOT), str(BENCHMARK_ROOT / "vlm"), str(VLM_ABCD_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from abcd_schema import compute_derived, parse_abcd_xml
from components.vlm_analysis.response_parser import ResponseParser


CLASSIFIER_LABELS = ("ak", "bcc", "bkl", "df", "scc", "vasc", "melanoma", "nevus", "unknown")
RISK_CATEGORIES = ("low", "intermediate", "high")


def _extract_xml_section(raw_text: str, tag: str) -> Optional[str]:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", raw_text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else None


def _tag_text(section: str, tag: str) -> Optional[str]:
    match = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", section, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()

    # Some VLMs occasionally typo only the closing tag. If the opening tag is
    # exact, recover the value up to the next XML closing tag.
    start = re.search(rf"<{tag}>\s*", section, flags=re.IGNORECASE)
    if not start:
        return None
    remainder = section[start.end():]
    end = re.search(r"</[A-Za-z0-9_]+>", remainder)
    return remainder[:end.start()].strip() if end else remainder.strip()


def _float(value):
    if value is None:
        return None
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def _int(value):
    if value is None:
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return None


def _normalize_classifier_label(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    value = value.strip().lower()
    value = re.sub(r"[^a-z_]+", "", value)
    aliases = {
        "mel": "melanoma",
        "melanocyticnevus": "nevus",
        "benignnevus": "nevus",
        "basalcellcarcinoma": "bcc",
        "seborrheickeratosis": "bkl",
        "actinickeratosis": "ak",
        "dermatofibroma": "df",
        "squamouscellcarcinoma": "scc",
        "vascular": "vasc",
    }
    value = aliases.get(value, value)
    return value if value in CLASSIFIER_LABELS else None


def _parse_final_predictions(section: str) -> dict:
    block = _extract_xml_section(section, "final_predictions") or section
    predictions = {}
    for label in CLASSIFIER_LABELS:
        value = _float(_tag_text(block, label))
        predictions[label] = round(value, 4) if value is not None and 0 <= value <= 1 else None
    return predictions


def _parse_label_explanations(section: str) -> dict:
    block = _extract_xml_section(section, "label_explanations")
    if not block:
        return {}
    return {label: (_tag_text(block, label) or "").strip() for label in CLASSIFIER_LABELS}


def _risk_category_from_probability(prob: Optional[float]) -> Optional[str]:
    if prob is None:
        return None
    if prob < 0.33:
        return "low"
    if prob < 0.66:
        return "intermediate"
    return "high"


def parse_classification_estimation(raw_text: str) -> tuple[Optional[dict], Optional[str]]:
    section = _extract_xml_section(raw_text, "VLM_CLASSIFICATION_ESTIMATION")
    if not section:
        return None, "No <VLM_CLASSIFICATION_ESTIMATION> block found"

    label = _normalize_classifier_label(_tag_text(section, "classifier_label"))
    final_predictions = _parse_final_predictions(section)
    melanoma_prob = _float(_tag_text(section, "melanoma_risk_probability"))
    if melanoma_prob is None:
        melanoma_prob = final_predictions.get("melanoma")
    if melanoma_prob is not None and not 0 <= melanoma_prob <= 1:
        return None, "melanoma_risk_probability must be in [0,1]"

    valid_predictions = {k: v for k, v in final_predictions.items() if v is not None}
    if label is None and valid_predictions:
        label = max(valid_predictions, key=valid_predictions.get)

    risk_category = (_tag_text(section, "risk_category") or "").strip().lower().replace("-", "_")
    if risk_category not in RISK_CATEGORIES:
        risk_category = _risk_category_from_probability(melanoma_prob)

    confidence = _int(_tag_text(section, "confidence"))
    if confidence is not None:
        confidence = max(0, min(100, confidence))

    missing = []
    if label is None:
        missing.append("classifier_label")
    if melanoma_prob is None:
        missing.append("melanoma_risk_probability")
    if risk_category is None:
        missing.append("risk_category")
    if confidence is None:
        missing.append("confidence")
    missing_predictions = [label for label, value in final_predictions.items() if value is None]
    if missing_predictions:
        missing.append(f"final_predictions:{missing_predictions}")
    if missing:
        return None, f"Missing or invalid classification fields: {missing}"

    return {
        "classifier_label": label,
        "final_predictions": final_predictions,
        "label_explanations": _parse_label_explanations(section),
        "melanoma_risk_probability": round(melanoma_prob, 4),
        "risk_category": risk_category,
        "confidence": confidence,
        "melanoma_binary": label == "melanoma" or melanoma_prob >= 0.5,
    }, None


def parse_combined_response(
    raw_text: str,
    prompt_version: str | None = "combined-v1",
    measured_diameter_mm: float | int | None = None,
) -> dict:
    parser = ResponseParser()
    timings = {}

    t0 = time.time()
    feature_parsed = parser.parse_response(raw_text, prompt_version=prompt_version)
    timings["feature_parse_seconds"] = round(time.time() - t0, 4)
    if prompt_version == "combined_iad_groundtruth_prompt_v2" and not feature_parsed.get("format_compliance", {}).get("benchmark_blocks_compliant"):
        feature_parsed["parsing_success"] = False
        feature_parsed["parsing_issues"].append("Missing or non-parseable v2 feature blocks")

    t1 = time.time()
    abcd_parsed, abcd_error = parse_abcd_xml(raw_text)
    timings["abcd_parse_seconds"] = round(time.time() - t1, 4)

    t2 = time.time()
    classification_parsed, classification_error = parse_classification_estimation(raw_text)
    timings["classification_parse_seconds"] = round(time.time() - t2, 4)

    parse_errors = {}
    if abcd_error:
        parse_errors["abcd"] = abcd_error
    if classification_error:
        parse_errors["classification"] = classification_error
    if not feature_parsed.get("parsing_success", False):
        parse_errors["features"] = "; ".join(feature_parsed.get("parsing_issues") or ["feature parsing failed"])

    return {
        "features": feature_parsed,
        "abcd": compute_derived(abcd_parsed, measured_diameter_mm=measured_diameter_mm) if abcd_parsed else None,
        "vlm_classification_estimation": classification_parsed,
        "parse_ok": not parse_errors,
        "parse_errors": parse_errors,
        "parse_timing": timings,
    }
