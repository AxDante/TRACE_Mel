#!/usr/bin/env python3
"""Run the four evidence channels and a local text-only Ollama arbiter."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True,
                        help="Directory of dermoscopic images with unique filename stems")
    parser.add_argument("--out", type=Path, default=ROOT / "work" / "run",
                        help="Output directory; use a fresh directory for each run")
    parser.add_argument("--assets", type=Path,
                        default=Path(os.environ.get("TRACEM_ASSETS", ROOT / "assets")),
                        help="Directory containing models/ and embeddings/")
    parser.add_argument("--cohort", choices=("iad", "ph2", "derm12345"), default="iad",
                        help="Arbiter reference profile and retrieval corpus exclusion")
    parser.add_argument("--metadata", type=Path,
                        help="Optional CSV: image_id,age,sex,site,diameter_mm")
    parser.add_argument("--device", default="auto",
                        help="Python model device: auto, cpu or cuda:N")
    parser.add_argument("--host", default=os.environ.get(
                        "TRACEM_OLLAMA_HOST", "http://127.0.0.1:11434"),
                        help="Local Ollama endpoint")
    parser.add_argument("--model", default="qwen3.6:35b",
                        help="Ollama vision model for extraction and text arbitration")
    parser.add_argument("--variant", default="vlm_cutseg_abcd_retrieval_cnn",
                        help="Arbiter evidence subset; see run_arbiter.py --help")
    parser.add_argument("--n", type=int, help="Process only the first N images")
    args = parser.parse_args()
    if not args.images.is_dir():
        parser.error(f"image directory does not exist: {args.images}")
    if args.metadata is not None and not args.metadata.is_file():
        parser.error(f"metadata CSV does not exist: {args.metadata}")
    if args.n is not None and args.n < 1:
        parser.error("--n must be positive")

    images = args.images.resolve()
    out = args.out.resolve()
    assets = args.assets.resolve()
    weights = assets / "models" / "classification_adae_weights"
    dino = assets / "models" / "dino_vitbase16_pretrain.pth"
    if not weights.is_dir():
        parser.error(f"missing CNN weights directory: {weights}; see docs/DATA_ACQUISITION.md")
    explicit_dino = os.environ.get("TRACEM_DINO_BASE_WEIGHTS") or os.environ.get("TRACEM_DINO_WEIGHTS")
    if not explicit_dino and not os.environ.get("TRACEM_DINO_WEIGHTS_DIR") and not dino.is_file():
        parser.error(f"missing segmentation weights: {dino}; see docs/DATA_ACQUISITION.md")
    embeddings = assets / "embeddings"
    if not any(embeddings.glob("*_dermlip_multimodal.npz")):
        parser.error(f"missing retrieval shards in {embeddings}; see docs/DATA_ACQUISITION.md")

    filenames = {name: out / filename for name, filename in (
        ("cnn", "cnn.jsonl"), ("vlm", "vlm.jsonl"), ("abcd", "abcd"),
        ("retrieval", "retrieval.jsonl"), ("bundle", "bundle.jsonl"),
        ("predictions", "predictions.jsonl"),
    )}
    if any(path.exists() for path in filenames.values()):
        parser.error("output files already exist; choose a fresh --out directory")
    out.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TRACEM_ASSETS"] = str(assets)
    env["TRACEM_WORK"] = str(out)
    env["TRACEM_OLLAMA_HOST"] = args.host
    env.setdefault("TRACEM_DINO_WEIGHTS_DIR", str(assets / "models"))
    limit = ["--n", str(args.n)] if args.n else []
    metadata = ["--metadata", str(args.metadata.resolve())] if args.metadata else []
    image_args = ["--images", str(images)]
    device_args = ["--device", args.device]
    commands = [
        ("run_cnn", image_args + ["--out", str(filenames["cnn"]),
                                  "--weights", str(weights)] + device_args + limit),
        ("run_abcd", image_args + ["--out", str(filenames["abcd"])]
         + metadata + device_args + limit),
        ("run_retrieval", image_args + ["--out", str(filenames["retrieval"]),
                                        "--cohort", args.cohort]
         + metadata + device_args + limit),
        ("run_vlm", image_args + ["--out", str(filenames["vlm"]),
                                  "--host", args.host, "--model", args.model,
                                  "--cohort", args.cohort] + limit),
        ("assemble_bundle", ["--vlm", str(filenames["vlm"]),
                             "--abcd", str(filenames["abcd"] / "pipeline_results.json"),
                             "--retrieval", str(filenames["retrieval"]),
                             "--cnn", str(filenames["cnn"]),
                             "--out", str(filenames["bundle"])]),
        ("run_arbiter", ["--bundle", str(filenames["bundle"]),
                         "--out", str(filenames["predictions"]),
                         "--cohort", args.cohort, "--host", args.host,
                         "--model", args.model, "--variant", args.variant]),
    ]
    for name, arguments in commands:
        print(f"\n{name}", flush=True)
        completed = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / (name + ".py")), *arguments],
            cwd=ROOT, env=env,
        )
        if completed.returncode:
            print(f"{name} failed; see {out} for completed channel outputs", file=sys.stderr)
            return completed.returncode
    print(f"\nPredictions: {filenames['predictions']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
