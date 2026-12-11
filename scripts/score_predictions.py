#!/usr/bin/env python3
"""Score JSONL predictions against CSV(image_id,melanoma) labels.

Examples:
  python scripts/score_predictions.py --predictions arbiter.jsonl --labels labels.csv
  python scripts/score_predictions.py --predictions cnn.jsonl --labels labels.csv \
      --score-field classification.final_predictions.melanoma --operating-point youden

Nested score fields use dotted paths. Only finite probabilities in [0,1] from
successful rows are scored. Duplicate IDs are errors, even on excluded rows.
Primary intervals are class-stratified image bootstrap; --bootstrap ordinary
selects the historical stand-alone policy. Fitted thresholds are descriptive.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tracem.eval.metrics import (  # noqa: E402
    BOOT_REPS, SEED, auroc, auroc_ci, auroc_diff_ci, brier, operating_point,
)


def load_labels(path: Path) -> dict[str, bool]:
    labels = {}
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        if not {"image_id", "melanoma"} <= set(reader.fieldnames or []):
            raise ValueError(f"{path}: labels require image_id,melanoma columns")
        for line, row in enumerate(reader, 2):
            image_id = (row.get("image_id") or "").strip()
            if not image_id:
                raise ValueError(f"{path}:{line}: missing image_id")
            if image_id in labels:
                raise ValueError(f"{path}:{line}: duplicate image_id {image_id!r}")
            value = (row.get("melanoma") or "").strip().lower()
            if value not in {"0", "1", "false", "true"}:
                raise ValueError(f"{path}:{line}: melanoma label must be 0/1, got {value!r}")
            labels[image_id] = value in {"1", "true"}
    if not labels:
        raise ValueError(f"{path}: no labels")
    return labels


def _failed(record: dict) -> bool:
    return (("status" in record and record["status"] != "completed")
            or bool(record.get("error")) or bool(record.get("parse_errors")))


def load_predictions(path: Path, score_field: str) -> tuple[dict[str, float], dict[str, int]]:
    """Read JSONL or a JSON list/results object, with identical row filtering."""
    if not score_field or any(not key for key in score_field.split(".")):
        raise ValueError("--score-field must be a nonempty dotted field path")
    text = path.read_text()
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        rows = []
        for line, raw in enumerate(text.splitlines(), 1):
            if raw.strip():
                try:
                    rows.append(json.loads(raw))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{line}: invalid JSON: {exc.msg}") from exc
    else:
        rows = document.get("results", [document]) if isinstance(document, dict) else document
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected JSONL records or a JSON list/results list")
    scores, seen = {}, set()
    excluded = {"failed_status": 0, "missing_score": 0, "invalid_score": 0}
    for line, record in enumerate(rows, 1):
        if not isinstance(record, dict):
            raise ValueError(f"{path}: record {line} is not an object")
        image_id = record.get("image_id")
        if not isinstance(image_id, str) or not image_id.strip():
            raise ValueError(f"{path}: record {line} requires a nonempty string image_id")
        image_id = image_id.strip()
        if image_id in seen:
            raise ValueError(f"{path}: duplicate image_id {image_id!r}")
        seen.add(image_id)
        value = record
        failed = False
        for key in score_field.split("."):
            if not isinstance(value, dict):
                value = None
                break
            if _failed(value):
                failed = True
                break
            value = value.get(key)
        if failed:
            excluded["failed_status"] += 1
            continue
        if value is None:
            excluded["missing_score"] += 1
            continue
        try:
            score = float(value) if not isinstance(value, bool) else float("nan")
        except (TypeError, ValueError, OverflowError):
            score = float("nan")
        if not math.isfinite(score) or not 0 <= score <= 1:
            excluded["invalid_score"] += 1
            continue
        scores[image_id] = score
    return scores, excluded


def matched_ids(predictions: dict[str, dict[str, float]], labels: dict[str, bool]) -> list[str]:
    """Select a common image unit, refusing unlabeled valid predictions."""
    for name, scores in predictions.items():
        missing = sorted(set(scores) - set(labels))
        if missing:
            raise ValueError(f"{name}: {len(missing)} scored images lack labels (e.g. {missing[0]!r})")
    ids = sorted(set(labels).intersection(*(set(scores) for scores in predictions.values())))
    if not ids:
        raise ValueError("no valid scored image IDs in common with labels")
    y = [labels[image_id] for image_id in ids]
    if not any(y) or all(y):
        raise ValueError(f"matched set (n={len(ids)}) requires both melanoma and non-melanoma classes")
    return ids


def json_safe(value):
    """Undefined PPV/NNE are JSON null, never non-standard NaN tokens."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, float):
        return round(value, 6) if math.isfinite(value) else None
    return value


def emit(result: dict, path: Path | None) -> None:
    text = json.dumps(json_safe(result), indent=2, allow_nan=False) + "\n"
    print(text, end="")
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def add_analysis_options(parser: argparse.ArgumentParser, bootstrap: str = "stratified") -> None:
    parser.add_argument("--labels", type=Path, required=True, help="CSV with image_id,melanoma (0/1)")
    parser.add_argument("--score-field", default="melanoma_score", help="dotted score path")
    parser.add_argument('--bootstrap', choices=('stratified', 'ordinary'), default=bootstrap, help='Image resampling policy for AUROC intervals')
    parser.add_argument('--reps', type=int, default=BOOT_REPS, help='Bootstrap replicates (default: 4000)')
    parser.add_argument('--seed', type=int, default=SEED, help='Bootstrap random seed')
    parser.add_argument('--json', type=Path, help='Save the metrics report as JSON')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--predictions', type=Path, required=True, help='Predictions JSONL or JSON results file')
    add_analysis_options(parser)
    parser.add_argument('--sensitivity', type=float, default=0.95, help='Minimum sensitivity for the sensitivity-floor policy')
    parser.add_argument('--operating-point', choices=('sensitivity', 'youden', 'fixed0.5'), default='sensitivity', help='Threshold policy: sensitivity floor, Youden J or fixed 0.5')
    parser.add_argument("--compare-to", type=Path, help="paired AUROC difference on shared valid images")
    parser.add_argument("--compare-score-field", help="comparison field, defaults to --score-field")
    args = parser.parse_args()
    try:
        labels = load_labels(args.labels)
        preds, excluded = load_predictions(args.predictions, args.score_field)
        ids = matched_ids({"predictions": preds}, labels)
        s, y = np.array([preds[i] for i in ids]), np.array([labels[i] for i in ids])
        stratified = args.bootstrap == "stratified"
        point, lo, hi = auroc_ci(s, y, args.reps, args.seed, stratified)
        op = operating_point(s, y, args.sensitivity, args.operating_point)
        op_key = (f"operating_point_sens{int(args.sensitivity * 100)}"
                  if args.operating_point == "sensitivity" else f"operating_point_{args.operating_point}")
        result = {
            "n": len(ids), "n_melanoma": int(y.sum()),
            "unscored_labelled_images": len(labels) - len(ids), "excluded_rows": excluded,
            "bootstrap": args.bootstrap, "reps": args.reps, "seed": args.seed,
            "auroc": point, "auroc_ci95": [lo, hi], "brier": brier(s, y), op_key: op,
        }
        if args.compare_to:
            other, other_excluded = load_predictions(args.compare_to, args.compare_score_field or args.score_field)
            shared = matched_ids({"predictions": preds, "comparison": other}, labels)
            a, b = np.array([preds[i] for i in shared]), np.array([other[i] for i in shared])
            yy = np.array([labels[i] for i in shared])
            # Historical paired differences use ordinary joint image resampling.
            delta, low, high, resolved = auroc_diff_ci(a, b, yy, args.reps, args.seed)
            result["comparison"] = {
                "against": str(args.compare_to), "n_shared": len(shared), "n_melanoma": int(yy.sum()),
                "excluded_rows": other_excluded, "bootstrap": "ordinary",
                "auroc_self": auroc(a, yy), "auroc_other": auroc(b, yy),
                "delta": delta, "delta_ci95": [low, high], "resolved": resolved,
            }
        emit(result, args.json)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
