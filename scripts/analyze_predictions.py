#!/usr/bin/env python3
"""Optional matched-image analyses, independent of inference.

Four-system comparison:
  python scripts/analyze_predictions.py compare --labels labels.csv \
    --method local=local.jsonl --method cnn=cnn.jsonl \
    --method system3=third.jsonl --method system4=fourth.jsonl \
    --field cnn=classification.final_predictions.melanoma

All-subset ablation:
  python scripts/analyze_predictions.py ablation --labels labels.csv \
    --subset V=v.jsonl --subset A=a.jsonl --subset R=r.jsonl --subset C=c.jsonl \
    ... (supply all 15 nonempty subsets of VARC, e.g. VA, VRC, VARC)

Subset cells use available cases. Each channel marginal averages seven AUROC
additions on one channel-specific matched image set, with joint resampling of
all terms. V/A/R/C mean VLM/ABCD/retrieval/CNN. No empty-subset input is defined.
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

from score_predictions import (add_analysis_options, emit, load_labels,
                               load_predictions, matched_ids)
from tracem.eval.metrics import (auroc_ci, brier, joint_auroc_bootstrap,
                                 mean_marginal_ci, operating_point)

CHANNELS = "VARC"
SUBSETS = ["".join(subset) for size in range(1, 5) for subset in combinations(CHANNELS, size)]


def assignments(values: list[str], subset: bool = False) -> dict[str, str]:
    result = {}
    for value in values:
        name, sep, path = value.partition("=")
        if subset:
            if not name or set(name) - set(CHANNELS) or len(set(name)) != len(name):
                raise ValueError(f"invalid subset {name!r}; use nonempty combinations of VARC")
            name = "".join(channel for channel in CHANNELS if channel in name)
        if not sep or not name or not path:
            raise ValueError(f"expected NAME=VALUE, got {value!r}")
        if name in result:
            raise ValueError(f"duplicate assignment {name!r}")
        result[name] = path
    return result


def load_methods(paths: dict[str, str], fields: dict[str, str], default: str):
    unknown = set(fields) - set(paths)
    if unknown:
        raise ValueError(f"--field names not supplied as inputs: {', '.join(sorted(unknown))}")
    predictions, exclusions = {}, {}
    for name, path in paths.items():
        predictions[name], exclusions[name] = load_predictions(Path(path), fields.get(name, default))
    return predictions, exclusions


def comparison(args, labels, predictions):
    ids = matched_ids(predictions, labels)
    names = list(predictions)
    y = np.array([labels[i] for i in ids])
    matrix = np.array([[predictions[name][i] for name in names] for i in ids])
    point, samples = joint_auroc_bootstrap(matrix, y, args.reps, args.seed, args.bootstrap == "stratified")
    intervals = np.percentile(samples, [2.5, 97.5], axis=0)
    methods = {}
    for column, name in enumerate(names):
        methods[name] = {
            "auroc": float(point[column]),
            "auroc_ci95": intervals[:, column].tolist(),
            "brier": brier(matrix[:, column], y),
            "operating_point": operating_point(matrix[:, column], y, args.sensitivity, args.operating_point),
        }
    differences = []
    for a, b in combinations(range(len(names)), 2):
        lo, hi = np.percentile(samples[:, a] - samples[:, b], [2.5, 97.5])
        differences.append({
            "method": names[a], "against": names[b], "delta": float(point[a] - point[b]),
            "delta_ci95": [float(lo), float(hi)], "resolved": bool(lo > 0 or hi < 0),
        })
    return {"n_shared": len(ids), "n_melanoma": int(y.sum()),
            "unscored_labelled_images": len(labels) - len(ids),
            "operating_point_mode": args.operating_point,
            "methods": methods, "paired_differences": differences}


def ablation(args, labels, predictions):
    cells = {}
    for name, scores in predictions.items():
        ids = matched_ids({name: scores}, labels)
        s, y = np.array([scores[i] for i in ids]), np.array([labels[i] for i in ids])
        point, lo, hi = auroc_ci(s, y, args.reps, args.seed, args.bootstrap == "stratified")
        cells[name] = {"n": len(ids), "n_melanoma": int(y.sum()), "auroc": point,
                       "auroc_ci95": [lo, hi], "brier": brier(s, y)}
    marginals = {}
    for channel in CHANNELS:
        pairs = []
        for base in SUBSETS:
            if channel not in base:
                added = "".join(c for c in CHANNELS if c in base or c == channel)
                pairs.append((added, base))
        names = [name for name in SUBSETS if any(name in pair for pair in pairs)]
        ids = matched_ids({name: predictions[name] for name in names}, labels)
        y = np.array([labels[i] for i in ids])
        matrix = np.array([[predictions[name][i] for name in names] for i in ids])
        columns = {name: index for index, name in enumerate(names)}
        paired_columns = [(columns[added], columns[base]) for added, base in pairs]
        point, lo, hi = mean_marginal_ci(matrix, y, paired_columns,
                                        args.reps, args.seed, args.bootstrap == "stratified")
        marginals[channel] = {
            "n_shared": len(ids), "n_melanoma": int(y.sum()), "n_pairs": len(pairs),
            "pairs": [{"with": added, "without": base} for added, base in pairs],
            "mean_delta_auroc": point, "delta_ci95": [lo, hi], "resolved": bool(lo > 0 or hi < 0),
        }
    return {"available_case_subsets": cells, "matched_channel_marginals": marginals}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = parser.add_subparsers(dest="mode", required=True)
    compare = modes.add_parser("compare", help="four methods on one common image set")
    add_analysis_options(compare)
    compare.add_argument('--method', action='append', required=True, metavar='NAME=JSONL', help='Named predictions file; repeat for exactly four methods')
    compare.add_argument('--field', action='append', default=[], metavar='NAME=DOTTED_PATH', help='Override a named input score path; repeat as needed')
    compare.add_argument('--operating-point', choices=('sensitivity', 'youden', 'fixed0.5'), default='youden', help='Threshold policy: sensitivity floor, Youden J or fixed 0.5')
    compare.add_argument('--sensitivity', type=float, default=0.95, help='Minimum sensitivity for the sensitivity-floor policy')
    subsets = modes.add_parser("ablation", help="all 15 available-case cells and seven-pair channel marginals")
    add_analysis_options(subsets, bootstrap="ordinary")
    subsets.add_argument('--subset', action='append', required=True, metavar='SUBSET=JSONL', help='Predictions for a nonempty VARC subset; supply all 15 subsets')
    subsets.add_argument('--field', action='append', default=[], metavar='SUBSET=DOTTED_PATH', help='Override a named input score path; repeat as needed')
    args = parser.parse_args()
    try:
        paths = assignments(args.method if args.mode == "compare" else args.subset, args.mode == "ablation")
        if args.mode == "compare" and len(paths) != 4:
            raise ValueError("compare requires exactly four named --method inputs")
        if args.mode == "ablation" and set(paths) != set(SUBSETS):
            raise ValueError(f"ablation requires all 15 subsets; missing: {', '.join(s for s in SUBSETS if s not in paths)}")
        fields = assignments(args.field, args.mode == "ablation")
        labels = load_labels(args.labels)
        predictions, exclusions = load_methods(paths, fields, args.score_field)
        result = (comparison if args.mode == "compare" else ablation)(args, labels, predictions)
        result.update({"analysis": args.mode, "bootstrap": args.bootstrap,
                       "reps": args.reps, "seed": args.seed, "excluded_rows": exclusions})
        emit(result, args.json)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
