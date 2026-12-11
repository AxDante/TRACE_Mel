#!/usr/bin/env python3
"""Extract structured VLM evidence using an existing local Ollama endpoint.

Defaults to the preserved unfilled IAD v2 prompt and recorded decoding settings.
Each invocation rewrites the output and processes every selected image: existing
error rows are never treated as completed. Image IDs must be unique basename stems.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tracem.pipeline as PIPE  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SKIP_TAGS = ("_lesion", "_roi", "_mask", "segmentation")


def collect(root: Path, pattern: str | None) -> list[Path]:
    paths = sorted(root.glob(pattern)) if pattern else sorted(
        p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    images = [p for p in paths if p.is_file() and p.suffix.lower() in IMAGE_EXTS
              and not any(t in f"{p.parent.name}/{p.stem}".lower() for t in SKIP_TAGS)]
    ids = set()
    for path in images:
        if path.stem in ids:
            raise ValueError(f"duplicate image_id {path.stem!r} under {root}")
        ids.add(path.stem)
    return images


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--images', type=Path, required=True, help='Directory of dermoscopic images with unique filename stems')
    ap.add_argument('--out', type=Path, required=True, help='Output JSONL file')
    ap.add_argument('--pattern', default=None, help='Image glob relative to --images')
    ap.add_argument('--config', type=Path, default=PIPE.CONFIGS / 'vlm_config.yaml', help='VLM backend YAML configuration')
    ap.add_argument("--prompt", type=Path, default=None, help="override the config's unfilled prompt template")
    ap.add_argument('--model', default=os.environ.get('TRACEM_OLLAMA_MODEL'), help='Ollama model tag')
    ap.add_argument("--host", default=None, help="local Ollama URL; defaults to TRACEM_OLLAMA_HOST/OLLAMA_HOST or loopback")
    ap.add_argument("--cohort", choices=("iad", "ph2", "derm12345"), default="iad",
                    help="record cohort provenance; all cohorts use the preserved VLM v2 template")
    ap.add_argument('--n', type=int, default=None, help='Process only the first N images')
    args = ap.parse_args()
    if args.n is not None and args.n <= 0:
        ap.error("--n must be positive")

    import yaml
    from backends.vlm_backends import build_vlm
    from combined_schema import parse_combined_response
    from arbiter_prompt import channel_error

    cfg = yaml.safe_load(args.config.read_text())["vlm"]
    if args.model:
        cfg["model_id"] = args.model
    if args.host:
        cfg["host"] = args.host
    prompt_path = args.prompt or (args.config.parent / cfg["base_prompt_file"]).resolve()
    prompt = prompt_path.read_text()
    images = collect(args.images, args.pattern)[:args.n]
    if not images:
        raise SystemExit(f"no images under {args.images}")
    vlm = build_vlm(cfg)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(images)} images | model {cfg['model_id']} | prompt {prompt_path.name}", flush=True)
    ok = 0
    with args.out.open("w") as fh:
        for n, path in enumerate(images, 1):
            t0 = time.time()
            raw, parsed = "", {}
            try:
                raw = vlm.generate(prompt, [str(path)])
                parsed = parse_combined_response(raw, prompt_version=cfg.get("prompt_version"))
                error = channel_error({"vlm_record": parsed}, "vlm")
                if error:
                    raise ValueError(f"{error}: {parsed.get('parse_errors')}")
                status, err = "completed", None
            except Exception as exc:
                status, err = "error", str(exc)
            try:
                json.dumps(parsed, allow_nan=False)
            except (TypeError, ValueError) as exc:
                parsed, status, err = {}, "error", f"non-JSON parsed evidence: {exc}"
            ok += status == "completed"
            row = {"image_id": path.stem, "status": status, "error": err,
                   "model": cfg["model_id"], "cohort": args.cohort,
                   "elapsed_seconds": round(time.time() - t0, 2),
                   "vlm_record": parsed, "raw_response": raw}
            fh.write(json.dumps(row, allow_nan=False) + "\n")
            fh.flush()
            if n % 10 == 0 or n == len(images):
                print(f"  {n}/{len(images)} usable={ok}", flush=True)
    print(f"wrote {args.out}")
    return 0 if ok == len(images) else 1


if __name__ == "__main__":
    sys.exit(main())
