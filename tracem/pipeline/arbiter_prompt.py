"""Text-only evidence arbiter: prompt construction, validation and scoring.

The arbiter never sees an image. It receives the structured evidence bundle the
four channels produced, renders one prompt, and returns a calibrated
differential from a fixed diagnosis vocabulary.

Two design points are load-bearing and easy to lose in a rewrite:

* **The CNN reference points are external.** The rule below states typical
  benign and melanoma levels measured on an independent dermoscopy set, never on
  the cohort being evaluated. Deriving them from the evaluation cohort makes the
  channel circular.
* **Retrieval is framed as a base rate, not a diagnosis.** The signal is the
  melanoma fraction over the nearest precedents; individual neighbours are weak
  and inviting the model to reason about them one by one hurts.

The response schema, normalization, validation and one-shot repair are shared
across cohorts. The score uses the explicit melanoma-family probability when
present, otherwise the summed melanoma differential.
"""
from __future__ import annotations

import json
import math
from itertools import combinations
from typing import Any

DIAGNOSIS_VOCAB = (
    "Nevus (Benign)",
    "Melanoma In Situ",
    "Melanoma (Invasive)",
    "Solar Lentigo / Seborrheic Keratosis / LPLK Group",
    "Ink Spot Lentigo",
    "Basal Cell Carcinoma (BCC)",
    "Pigmented Intraepithelial Carcinoma (pIEC)",
    "Hemangioma / Hemorrhage Group",
    "Dermatofibroma",
    "Other Lesions",
)
MANAGEMENT_VOCAB = ("excision", "clinical follow up", "no further examination")
MELANOMA_CLASSES = ("Melanoma In Situ", "Melanoma (Invasive)")
DIFFERENTIAL_N = 5

CHANNELS = ("vlm", "cutseg_abcd", "retrieval", "cnn")
VARIANTS = {
    "_".join(subset): subset
    for size in range(1, len(CHANNELS) + 1)
    for subset in combinations(CHANNELS, size)
}
PROFILES = {"iad": "v8_differential", "ph2": "v8b_differential", "derm12345": "v8c_differential"}


def variant_channels(variant: str) -> tuple[str, ...]:
    if variant not in VARIANTS:
        raise ValueError(f"unknown evidence variant {variant!r}; choose from {', '.join(VARIANTS)}")
    return VARIANTS[variant]


def probability(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("probability must be a finite number in [0,1]")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("probability must be a finite number in [0,1]") from exc
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError("probability must be finite and in [0,1]")
    return number


def channel_error(record: dict[str, Any], channel: str) -> str | None:
    """Check actual usable evidence, not merely presence of a channel key."""
    state = (record.get("channel_status") or {}).get(channel)
    if state is not None and state != "completed":
        return f"channel status {state}"
    key = {"vlm": "vlm_record", "cutseg_abcd": "cutseg_abcd", "retrieval": "retrieval", "cnn": "classification"}[channel]
    payload = record.get(key)
    if not isinstance(payload, dict) or not payload:
        return "missing evidence"
    if payload.get("error") or payload.get("parse_ok") is False:
        return "channel reports an error or failed parse"
    try:
        json.dumps(payload, allow_nan=False)
        if channel == "vlm":
            features = payload.get("features") or {}
            if features.get("parsing_success") is False:
                return "feature parsing failed"
            benchmark = features.get("derm7pt_features") or {}
            values = benchmark.get("fields", benchmark) or features.get("visual_features") or payload.get("feature_matches") or payload.get("seven_point_features")
            if not values or not any(value is not None for value in values.values()):
                return "missing parsed VLM features"
            cls = payload.get("vlm_classification_estimation") or {}
            probability(cls.get("melanoma_risk_probability", payload.get("melanoma_risk_probability")))
        elif channel == "cutseg_abcd":
            abcd = payload.get("abcd") or {}
            for field in ("A", "B", "C", "D_diameter_proxy", "TDS_diameter"):
                value = abcd.get(field)
                if isinstance(value, bool) or not math.isfinite(float(value)):
                    return f"missing or invalid {field}"
        elif channel == "retrieval":
            neighbors = payload.get("neighbors")
            if not isinstance(neighbors, list) or not neighbors:
                return "no diagnosed precedents"
            if any(not isinstance(n, dict) or not (n.get("diagnosis_mapped") or n.get("diagnosis_raw")) for n in neighbors):
                return "precedent lacks a diagnosis"
        else:
            preds = payload.get("final_predictions") or {}
            probability(preds.get("melanoma", payload.get("melanoma_risk")))
    except (TypeError, ValueError, AttributeError):
        return "invalid channel values"
    return None


def format_vlm_context(record: dict[str, Any]) -> str:
    """Render the actual nested combined-parser record without losing its evidence."""
    if channel_error(record, "vlm"):
        return ""
    vlm = record["vlm_record"]
    features = vlm.get("features") or {}
    lines = ["=== STRUCTURED VLM EVIDENCE ==="]
    matches = vlm.get("feature_matches") or {}
    if matches:
        lines.append("seven_point_features: " + json.dumps(
            {key: item.get("pred") if isinstance(item, dict) else item for key, item in matches.items()},
            ensure_ascii=False, allow_nan=False))
    for field in ("visual_features", "derm7pt_features", "derm7pt_grouped_features",
                  "differential_structures", "differential_diagnosis", "diagnostic_reasoning",
                  "clinical_assessment", "management_recommendation"):
        if features.get(field):
            lines.append(f"{field}: " + json.dumps(features[field], ensure_ascii=False, allow_nan=False))
    for field in ("seven_point_features", "pred_seven_point_total_score",
                  "pred_classifier_label", "melanoma_risk_probability", "pred_management",
                  "abcd", "vlm_classification_estimation"):
        if vlm.get(field) is not None:
            lines.append(f"{field}: " + json.dumps(vlm[field], ensure_ascii=False, allow_nan=False))
    return "\n".join(lines)


def format_abcd_context(record: dict[str, Any]) -> str:
    if channel_error(record, "cutseg_abcd"):
        return ""
    abcd = record["cutseg_abcd"]["abcd"]
    tds = float(abcd["TDS_diameter"])
    zone = "benign" if tds < 4.75 else "suspicious" if tds <= 5.45 else "malignant"
    lines = [
        "=== CUTSEG ABCD QUANTITATIVE EVIDENCE (automated dermoscopy scoring) ===",
        f"Total Dermoscopy Score (TDS): {tds} -> zone: {zone}",
        "(Stolz zones: benign < 4.75, suspicious 4.75-5.45, malignant > 5.45)",
    ]
    for field in ("A", "B", "C", "D_diameter_proxy", "estimated_diameter_mm",
                  "provided_diameter_mm", "diameter_source"):
        lines.append(f"{field}: {abcd.get(field)}")
    lines.append("D_diameter_proxy represents diameter, not dermoscopic structures.")
    return "\n".join(lines)

ABCD_RULE = (
    "- The CutSeg TDS is an automated quantitative dermoscopy score. Treat it as "
    "independent evidence to be reconciled with the VLM in BOTH directions: a "
    "benign-zone TDS is evidence against melanoma and may downgrade a borderline "
    "VLM suspicion, just as a suspicious/malignant-zone TDS supports melanoma. Do "
    "not default to either source; if they conflict, weigh them and explain the "
    "resolution in discordance_notes."
)

# Amended from the v6 CNN rule: the dead "0.5 cutoff" clause is replaced by the
# softmax-competition point, which is why argmax was misleading in the first place.
CNN_RULE = (
    "- The CNN evidence is the best externally-validated single channel (reference AUROC "
    "~0.95-0.98 on independent dermoscopy sets). Weight it heavily and read it against the "
    "reference points shown, not against 0.5: when it clearly exceeds the typical-benign level "
    "(~0.01) it is strong evidence for melanoma even if the VLM impression is benign, and when it "
    "sits near that level it is meaningful reassurance. Reconcile it with the other evidence and "
    "record conflicts in discordance_notes."
)


RETRIEVAL_RULE = (
    "- The melanoma fraction among the nearest diagnosed precedents is a base-rate prior: a higher "
    "fraction raises melanoma suspicion and a fraction near zero is mildly reassuring. It is weak "
    "comparative evidence over similar images, not a diagnosis; reconcile it with the VLM, ABCD, and "
    "CNN evidence and record conflicts in discordance_notes."
)


RULES = [
    # Ordering is NOT requested. Asking for a sorted list caused 6/30 failures for
    # gpt-5.4-nano and 7/30 for granite4.1 on 2026-07-22: both assign sensible
    # probabilities and then fail to re-sort. v6's categorical field had 0/1132
    # such violations, so this constraint is one we introduced. Order carries no
    # information once explicit probabilities are present -- sort downstream.
    f"- differential must contain exactly {DIFFERENTIAL_N} DISTINCT diagnoses with "
    "probabilities summing to <= 1.0; the remaining mass is all other diagnoses. "
    "They need not be in any particular order.",
    "- Estimate each probability as a frequency: of 100 lesions presenting exactly "
    "this evidence, how many prove to be that diagnosis on histopathology, divided "
    "by 100.",
    # Granularity is NOT enforced by instruction. Three attempts on 2026-07-22 all
    # failed on local qwen3.6 and each was slightly counterproductive: a plain
    # "do not default to round values" (32/50 on the 0.05 grid), an explicit
    # prohibition (34/50), and a non-round worked example (40/50, which also cost
    # gpt-5.4-nano 13 distinct values and compressed claude-haiku magnitudes).
    # All instruction wording is therefore removed and resolution is treated as a
    # sampling/model property to be handled outside the prompt.
    "- Report probabilities to 3 decimals.",
    "- Include a melanoma class whenever melanoma is plausible, even if it is not "
    "the most likely diagnosis. Omitting it asserts a probability of about 0.",
    "- melanoma_family_probability is your total probability of melanoma of any "
    "kind, and should equal the sum of the melanoma entries in differential.",
    "- Do not output a binary verdict or a risk category. A downstream policy makes "
    "that decision from your probabilities.",
    "- management_recommendation must be one of the allowed management strings.",
    "- If evidence is mixed, express it as spread across the differential and note "
    "it in discordance_notes.",
]


def format_cnn_context(record: dict[str, Any], cohort: str = "iad") -> str:
    """Evaluated v8/v8b/v8c anchors recovered from the historical source modules."""
    if cohort not in PROFILES:
        raise ValueError(f"unknown cohort: {cohort}")
    if channel_error(record, "cnn"):
        return ""
    cls = record["classification"]
    preds = cls.get("final_predictions") or {}
    score = preds.get("melanoma", cls.get("melanoma_risk"))
    anchors = {
        "iad": [
            "Reference distribution on independent dermoscopy datasets (PH2 and DERM12345; not this "
            "cohort and not in the model's training data):",
            "  - a typical benign lesion scores about 0.01, and benign lesions rarely exceed about 0.15;",
            "  - a typical melanoma scores about 0.70;",
            "  - a score above about 0.12 flags roughly 90% of melanomas (reference AUROC ~0.95-0.98).",
            "Interpretation: read >= 0.15 as elevated and >= ~0.12-0.20 as a positive melanoma signal; "
            "a value near 0.01 is meaningful reassurance.",
        ],
        "ph2": [
            "Reference distribution on an independent dermoscopy dataset (DERM12345; not this cohort "
            "and not in the model's training data):",
            "  - a typical benign lesion scores about 0.005, and benign lesions rarely exceed about 0.10;",
            "  - a typical melanoma scores about 0.68;",
            "  - a score above about 0.12 flags roughly 90% of melanomas (reference AUROC ~0.98).",
            "Interpretation: read >= 0.10 as elevated and >= ~0.12 as a positive melanoma signal; "
            "a value near 0.005 is meaningful reassurance.",
        ],
        "derm12345": [
            "Reference distribution on an independent dermoscopy dataset (PH2; not this cohort "
            "and not in the model's training data):",
            "  - a typical benign lesion scores about 0.011, and benign lesions rarely exceed about 0.22;",
            "  - a typical melanoma scores about 0.80;",
            "  - a score above about 0.14 flags roughly 90% of melanomas (reference AUROC ~0.97).",
            "Interpretation: read >= 0.14 as a positive melanoma signal; a value near 0.011 is "
            "meaningful reassurance, and the benign range extends higher here than on some other "
            "reference sets, so a mid-range value is weaker evidence than it may appear.",
        ],
    }
    lines = [
        "=== CNN CLASSIFIER EVIDENCE (auxiliary; strongest externally-validated channel) ===",
        "Source model: ADAE SIIM-ISIC-2020 winning ensemble, image-only subset "
        "(14 families x 5 folds = 70 checkpoints, 8x test-time augmentation, arithmetic mean).",
        "Output form: the mean melanoma-class probability in [0,1] from the ensemble's "
        "four- and nine-class softmax heads. Higher means more melanoma-like. "
        "The baseline level is low, so read this value against the reference points below, "
        "not against 0.5.",
        *anchors[cohort],
        f"Melanoma probability score: {float(score):.4f}",
    ]
    return "\n".join(lines)


def format_retrieval_context(record: dict[str, Any]) -> str:
    """Aggregate melanoma prior over the top-k nearest precedents plus the five
    closest for grounding. Handles whatever neighbour count is present (10 or 25)."""
    from collections import Counter
    ret = record.get("retrieval") or {}
    neighbors = [n for n in (ret.get("neighbors") or []) if isinstance(n, dict)]
    if not neighbors:
        return ""
    n = len(neighbors)

    def diag(x):
        return x.get("diagnosis_mapped") or x.get("diagnosis_raw") or "unknown"

    counts = Counter(str(diag(x)).strip().lower() for x in neighbors)
    mel = counts.get("melanoma", 0)
    scores = [float(x["score"]) for x in neighbors if isinstance(x.get("score"), (int, float))]
    lines = [
        f"=== RETRIEVAL EVIDENCE ({n} nearest diagnosed precedents) ===",
        "Treat as a weak base-rate prior over similar images, not ground truth.",
        f"Melanoma among the {n} nearest: {mel}/{n} ({100.0 * mel / n:.0f}%).",
        f"Diagnosis mix ({n}): " + ", ".join(f"{k} {v}" for k, v in counts.most_common()),
    ]
    if scores:
        lines.append(f"Similarity range: {max(scores):.3f} (nearest) ... {min(scores):.3f} ({n}th).")
    lines.append("Closest 5 precedents:")
    for x in sorted(neighbors, key=lambda z: z.get("rank") or 9999)[:5]:
        s = x.get("score")
        s_str = f"{float(s):.3f}" if isinstance(s, (int, float)) else "N/A"
        lines.append(f"- rank {x.get('rank')}: {diag(x)} ({x.get('dataset')}, score {s_str})")
        raw = x.get("diagnosis_raw")
        if raw and str(raw).strip().lower() != str(diag(x)).strip().lower():
            lines.append(f"  raw diagnosis: {raw}")
        if x.get("metadata"):
            lines.append("  metadata: " + json.dumps(x["metadata"], ensure_ascii=False, allow_nan=False))
    return "\n".join(lines)


def build_evidence_context(record, variant, vlm_fmt=format_vlm_context,
                           abcd_fmt=format_abcd_context, retrieval_fmt=format_retrieval_context,
                           cohort="iad") -> str:
    """Refuse missing requested evidence rather than silently changing an ablation."""
    channels = variant_channels(variant)
    formatters = {"vlm": vlm_fmt, "cutseg_abcd": abcd_fmt, "retrieval": retrieval_fmt,
                  "cnn": lambda rec: format_cnn_context(rec, cohort)}
    parts = []
    for channel in channels:
        error = channel_error(record, channel)
        if error:
            raise ValueError(f"{record.get('image_id')}: requested {channel}: {error}")
        block = formatters[channel](record)
        if not block or not block.strip():
            raise ValueError(f"{record.get('image_id')}: requested {channel} has no formatted evidence")
        parts.append(block)
    return "\n\n".join(parts)


def response_schema() -> str:
    entry = ('    {{"diagnosis": "<one allowed diagnosis>", "probability": <0.000-1.000>, '
             '"reasoning": "<short reason>"}}')
    entries = ",\n".join([entry] * DIFFERENTIAL_N)
    return (
        "{\n"
        '  "differential": [\n'
        f"{entries}\n"
        "  ],\n"
        '  "melanoma_family_probability": <0.000-1.000>,\n'
        '  "management_recommendation": "<one allowed management string>",\n'
        '  "evidence_summary": "<1-3 concise sentences>",\n'
        '  "reasoning": "<2-4 concise sentences>",\n'
        '  "discordance_notes": "<empty string if no important discordance>"\n'
        "}"
    ).replace("{{", "{").replace("}}", "}")


def final_prompt(record: dict[str, Any], variant: str, context: str) -> str:
    channels = variant_channels(variant)
    rules = list(RULES)
    if "cutseg_abcd" in channels:
        rules.append(ABCD_RULE)
    if "retrieval" in channels:
        rules.append(RETRIEVAL_RULE)
    if "cnn" in channels:
        rules.append(CNN_RULE)
    rule_block = "\n".join(rules)
    intro = ("VLM evidence is always present. Other modules are present only when shown."
             if "vlm" in channels else
             "Only the evidence modules shown below are provided for this case; there is no VLM impression.")
    return f"""You are a deterministic dermatology evidence arbiter for a benchmark.

You will receive evidence from one or more AI modules for one lesion case.
{intro}
Use only the evidence shown. Treat retrieval neighbors as weak comparative evidence.

Your task is to produce a calibrated differential diagnosis, not a verdict.

Return ONLY valid JSON. No markdown, no explanation outside JSON.

Allowed diagnosis strings:
{json.dumps(list(DIAGNOSIS_VOCAB))}

Allowed management_recommendation strings:
{json.dumps(list(MANAGEMENT_VOCAB))}

Rules:
{rule_block}

Evidence variant: {variant}

--- BEGIN EVIDENCE ---
{context}
--- END EVIDENCE ---

JSON schema:
{response_schema()}"""
DIAGNOSIS_ALIASES = {
    "Melanoma (In Situ)": "Melanoma In Situ",
    "Melanoma (in situ)": "Melanoma In Situ",
    "Melanoma in situ": "Melanoma In Situ",
    "Melanoma In situ": "Melanoma In Situ",
    "Melanoma (Invasive Melanoma)": "Melanoma (Invasive)",
    "Invasive Melanoma": "Melanoma (Invasive)",
    "Melanoma invasive": "Melanoma (Invasive)",
}


def normalize(result: dict[str, Any]) -> tuple[dict[str, Any], bool]:
    """Apply narrow diagnosis aliases; malformed fields remain for validation."""
    if not isinstance(result, dict) or not isinstance(result.get("differential"), list):
        return result, False
    out = dict(result)
    changed = False
    diff = []
    for item in out["differential"]:
        if isinstance(item, dict) and isinstance(item.get("diagnosis"), str) and item["diagnosis"] in DIAGNOSIS_ALIASES:
            item = dict(item)
            item["diagnosis"] = DIAGNOSIS_ALIASES[item["diagnosis"]]
            changed = True
        diff.append(item)
    out["differential"] = diff
    return out, changed


# ---------------------------------------------------------------- validation
def validate(result: dict[str, Any]) -> dict[str, str]:
    """Return {} only for a usable response, permitting a missing explicit score."""
    if not isinstance(result, dict):
        return {"response": "expected an object"}
    errors: dict[str, str] = {}
    diff = result.get("differential")
    if not isinstance(diff, list) or len(diff) != DIFFERENTIAL_N:
        return {"differential": f"expected exactly {DIFFERENTIAL_N} objects"}
    probs, seen, listed = [], set(), 0.0
    for i, item in enumerate(diff):
        if not isinstance(item, dict):
            errors[f"differential[{i}]"] = "expected an object"
            continue
        dx = item.get("diagnosis")
        if not isinstance(dx, str) or dx not in DIAGNOSIS_VOCAB:
            errors[f"differential[{i}].diagnosis"] = "not in vocabulary"
        elif dx in seen:
            errors[f"differential[{i}].diagnosis"] = "duplicate"
        else:
            seen.add(dx)
        try:
            p = probability(item.get("probability"))
        except (TypeError, ValueError):
            errors[f"differential[{i}].probability"] = "expected finite number in [0,1]"
            continue
        probs.append(p)
        if dx in MELANOMA_CLASSES:
            listed += p
        if not isinstance(item.get("reasoning"), str) or not item["reasoning"].strip():
            errors[f"differential[{i}].reasoning"] = "expected nonempty text"
    if len(probs) == DIFFERENTIAL_N and sum(probs) > 1.0 + 1e-6:
        errors["differential_sum"] = f"sums to {sum(probs):.3f}, must be <= 1.0"
    if "melanoma_family_probability" in result:
        try:
            mfp = probability(result["melanoma_family_probability"])
        except (TypeError, ValueError):
            errors["melanoma_family_probability"] = "expected finite number in [0,1]"
        else:
            if len(probs) == DIFFERENTIAL_N and abs(mfp - listed) > 0.05 + 1e-9:
                errors["melanoma_family_probability"] = f"{mfp:.3f} disagrees with differential sum {listed:.3f} by >0.05"
    if result.get("management_recommendation") not in MANAGEMENT_VOCAB:
        errors["management_recommendation"] = "not in vocabulary"
    for field in ("evidence_summary", "reasoning", "discordance_notes"):
        if not isinstance(result.get(field), str) or (field != "discordance_notes" and not result[field].strip()):
            errors[field] = "expected text" if field == "discordance_notes" else "expected nonempty text"
    return errors


def repair_prompt(raw: str, errors: dict[str, str]) -> str:
    """One-shot repair for a response that violated the contract.

    Mirrors the v6 repair pattern: restate the contract, show the errors, and ask
    for the same clinical assessment re-expressed correctly. Deliberately does NOT
    ask the model to reconsider the case, only the formatting.
    """
    return (
        "Rewrite the previous answer as one complete valid JSON object only. "
        "Do not add markdown or explanation. Keep the same clinical assessment; "
        "only fix the format.\n\n"
        f"Required top-level keys: differential ({DIFFERENTIAL_N} objects), "
        "melanoma_family_probability, management_recommendation, evidence_summary, "
        "reasoning, discordance_notes.\n"
        "differential probabilities must sum to <= 1.0 and the 5 diagnoses must be "
        "distinct. Order does not matter.\n"
        "melanoma_family_probability must equal the sum of the melanoma entries in "
        "differential.\n"
        "Allowed diagnosis strings: " + json.dumps(list(DIAGNOSIS_VOCAB)) + "\n"
        "Allowed management strings: " + json.dumps(list(MANAGEMENT_VOCAB)) + "\n"
        "Validation errors: " + json.dumps(errors) + "\n\n"
        "Previous answer:\n" + raw
    )


def melanoma_score(result: dict[str, Any]) -> float:
    """Explicit melanoma probability first; differential sum only when absent."""
    if "melanoma_family_probability" in result:
        return probability(result["melanoma_family_probability"])
    listed = sum(probability(item.get("probability"))
                 for item in result.get("differential") or []
                 if item.get("diagnosis") in MELANOMA_CLASSES)
    return probability(listed)
