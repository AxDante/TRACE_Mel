#!/usr/bin/env python3
"""Text-only local Ollama arbiter over an assembled evidence bundle.

--variant names one of the 15 nonempty channel subsets in canonical order
(vlm, cutseg_abcd, retrieval, cnn). The default requires all four channels.
Missing requested evidence is an error, never an implicit smaller variant.
"""
from __future__ import annotations

import argparse
import json
import os
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tracem.pipeline  # noqa: E402,F401
from arbiter_prompt import (PROFILES, VARIANTS, build_evidence_context, final_prompt,
                            melanoma_score, normalize, repair_prompt, validate)  # noqa: E402
from backends.vlm_backends import local_ollama_host  # noqa: E402
from assemble_bundle import load_jsonl  # noqa: E402

FULL_VARIANT = "vlm_cutseg_abcd_retrieval_cnn"


class OllamaText:
    """Text-only client using an existing loopback endpoint; never starts Ollama."""

    def __init__(self, model: str, host: str | None = None, num_predict: int = 8192):
        import ollama
        self.model = model
        self.num_predict = num_predict
        self.client = ollama.Client(host=local_ollama_host(host))

    def generate(self, prompt: str) -> str:
        resp = self.client.chat(
            model=self.model, messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0, "num_predict": self.num_predict}, think=False)
        return resp["message"]["content"]

def finite_json_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite JSON number")
    return number


def reject_json_constant(value: str):
    raise ValueError(f"invalid JSON constant {value}")



def parse_response(raw: str) -> tuple[dict, dict]:
    """Keep parse failures repairable without accepting malformed assessments."""
    try:
        parsed = json.loads(raw[raw.index("{"):raw.rindex("}") + 1],
                            parse_float=finite_json_float, parse_constant=reject_json_constant)
    except (ValueError, TypeError) as exc:
        return {}, {"json": str(exc)}
    parsed, _ = normalize(parsed)
    return parsed, validate(parsed)


def assess(provider, prompt: str) -> tuple[dict, dict, float | None]:
    """One initial response, at most one format repair, score only when valid."""
    raw = provider.generate(prompt)
    parsed, errors = parse_response(raw)
    if errors:
        raw = provider.generate(repair_prompt(raw, errors))
        parsed, errors = parse_response(raw)
    return parsed, errors, None if errors else melanoma_score(parsed)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle', type=Path, required=True, help='Assembled evidence JSONL file')
    ap.add_argument('--out', type=Path, required=True, help='Output JSONL file')
    ap.add_argument('--model', default=os.environ.get('TRACEM_OLLAMA_MODEL', 'qwen3.6:35b'), help='Ollama model tag')
    ap.add_argument("--host", default=None, help="local URL; TRACEM_OLLAMA_HOST/OLLAMA_HOST or loopback by default")
    ap.add_argument('--cohort', choices=PROFILES, default='iad', help='Cohort reference profile and retrieval exclusion')
    ap.add_argument('--variant', choices=VARIANTS, default=FULL_VARIANT, help='Nonempty evidence subset in canonical channel order')
    ap.add_argument('--num-predict', type=int, default=8192, help='Maximum generated tokens (default: 8192)')
    ap.add_argument('--n', type=int, default=None, help='Process only the first N images')
    args = ap.parse_args()
    if args.num_predict <= 0 or (args.n is not None and args.n <= 0):
        ap.error("--num-predict and --n must be positive")
    records = list(load_jsonl(args.bundle).values())[:args.n]
    if not records:
        raise SystemExit(f"empty bundle {args.bundle}")
    # Check all requested evidence before any inference or output truncation.
    prompts = [final_prompt(rec, args.variant,
                           build_evidence_context(rec, args.variant, cohort=args.cohort))
               for rec in records]
    provider = OllamaText(args.model, args.host, args.num_predict)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(records)} records | model {args.model} | profile {PROFILES[args.cohort]} | variant {args.variant}", flush=True)
    ok = 0
    with args.out.open("w") as fh:
        for n, (rec, prompt) in enumerate(zip(records, prompts), 1):
            t0 = time.time()
            try:
                parsed, errors, score = assess(provider, prompt)
                status = "error" if errors else "completed"
            except Exception as exc:
                parsed, errors, score, status = {}, {"exception": str(exc)}, None, "error"
            ok += status == "completed"
            fh.write(json.dumps({
                "image_id": rec["image_id"], "status": status,
                "variant": args.variant, "model": args.model, "cohort": args.cohort,
                "prompt_profile": PROFILES[args.cohort],
                "melanoma_score": score, "parse_errors": errors,
                "elapsed_seconds": round(time.time() - t0, 2),
                "result": parsed}, allow_nan=False) + "\n")
            fh.flush()
            if n % 10 == 0 or n == len(records):
                print(f"  {n}/{len(records)} usable={ok}", flush=True)
    print(f"wrote {args.out}")
    return 0 if ok == len(records) else 1


if __name__ == "__main__":
    sys.exit(main())
