#!/usr/bin/env python3
"""Join usable channel outputs by basename-stem image ID.

Channels may be omitted for an ablation. Missing/failed evidence is recorded in
channel_status and channel_errors, never promoted to successful evidence. The
arbiter refuses any requested channel that is unavailable.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tracem.pipeline  # noqa: E402,F401
from arbiter_prompt import CHANNELS, channel_error  # noqa: E402


def index_rows(rows, source: Path) -> dict[str, dict]:
    out = {}
    for number, rec in enumerate(rows, 1):
        if not isinstance(rec, dict) or not isinstance(rec.get("image_id"), str) or not rec["image_id"].strip():
            raise ValueError(f"{source}: record {number} needs a nonempty image_id")
        image_id = rec["image_id"]
        if image_id in out:
            raise ValueError(f"{source}: duplicate image_id {image_id!r}")
        out[image_id] = rec
    return out


def load_jsonl(path: Path | None) -> dict[str, dict]:
    if path is None:
        return {}
    return index_rows((json.loads(line) for line in path.read_text().splitlines() if line.strip()), path)


def load_abcd(path: Path | None) -> dict[str, dict]:
    if path is None:
        return {}
    doc = json.loads(path.read_text())
    rows = doc.get("results", doc) if isinstance(doc, dict) else doc
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a results list")
    return index_rows(rows, path)


def assemble_record(image_id: str, channels: dict[str, dict]) -> dict:
    rec = {"image_id": image_id, "channel_status": {}, "channel_errors": {}}
    keys = {"vlm": "vlm_record", "cutseg_abcd": "cutseg_abcd", "retrieval": "retrieval", "cnn": "classification"}
    for channel in CHANNELS:
        row = channels[channel].get(image_id)
        if row is None:
            rec["channel_status"][channel] = "missing"
            continue
        key = keys[channel]
        payload = ({"abcd": row.get("abcd"), "parse_ok": row.get("parse_ok", True)}
                   if channel == "cutseg_abcd" else row.get(key))
        error = None
        if row.get("error") or row.get("status") not in (None, "completed", "success"):
            error = str(row.get("error") or f"channel status {row.get('status')}")
        if error is None:
            error = channel_error({key: payload}, channel)
        if error:
            rec["channel_status"][channel] = "error"
            rec["channel_errors"][channel] = error
        else:
            rec[key] = payload
            rec["channel_status"][channel] = "completed"
    rec["complete"] = all(state == "completed" for state in rec["channel_status"].values())
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    for channel in ("vlm", "abcd", "retrieval", "cnn"):
        ap.add_argument(f'--{channel}', type=Path, help='Channel output file: ABCD pipeline_results.json or channel JSONL')
    ap.add_argument("--labels", type=Path, help="optional CSV with image_id,melanoma (0/1)")
    ap.add_argument('--out', type=Path, required=True, help='Output JSONL file')
    args = ap.parse_args()
    channels = {"vlm": load_jsonl(args.vlm), "cutseg_abcd": load_abcd(args.abcd),
                "retrieval": load_jsonl(args.retrieval), "cnn": load_jsonl(args.cnn)}
    ids = sorted(set().union(*(rows.keys() for rows in channels.values())))
    if not ids:
        raise SystemExit("no channel records supplied")
    labels = {}
    if args.labels:
        with args.labels.open() as fh:
            for row in csv.DictReader(fh):
                image_id = row["image_id"]
                if image_id in labels:
                    raise ValueError(f"duplicate label image_id {image_id!r}")
                value = row["melanoma"].strip().lower()
                if value not in {"0", "1", "false", "true"}:
                    raise ValueError(f"invalid melanoma label for {image_id!r}")
                labels[image_id] = value in {"1", "true"}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    coverage = dict.fromkeys(CHANNELS, 0)
    complete = 0
    with args.out.open("w") as fh:
        for image_id in ids:
            rec = assemble_record(image_id, channels)
            complete += rec["complete"]
            for channel, state in rec["channel_status"].items():
                coverage[channel] += state == "completed"
            if image_id in labels:
                rec["gt_melanoma_binary"] = labels[image_id]
            fh.write(json.dumps(rec, allow_nan=False) + "\n")
    print(json.dumps({"images": len(ids), "complete": complete, "coverage": coverage, "out": str(args.out)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
