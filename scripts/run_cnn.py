#!/usr/bin/env python3
"""(4) CNN classifier channel: the published ADAE / SIIM-ISIC ensemble, frozen.

The weights are third-party and are NOT redistributed here. Fetch them from the
upstream 1st-place SIIM-ISIC 2020 solution and place them as

    $TRACEM_ASSETS/models/classification_adae_weights/<model>_best_fold<N>.pth

See docs/DATA_ACQUISITION.md for the exact upstream source and the checkpoint
naming. The evaluated configuration averages the metadata-free members across
five folds and reads the melanoma-class softmax marginal.

    python scripts/run_cnn.py --images DIR --out cnn.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tracem.pipeline  # noqa: E402,F401
from tracem import paths  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SKIP_TAGS = ("_lesion", "_roi", "_mask", "segmentation")

def discover_images(root: Path, n: int | None = None) -> list[Path]:
    if not root.is_dir():
        raise ValueError(f"image directory does not exist: {root}")
    if n is not None and n < 1:
        raise ValueError("--n must be positive")
    images = [p for p in sorted(root.rglob("*"))
              if p.is_file() and p.suffix.lower() in IMAGE_EXTS
              and not any(t in f"{p.parent.name}/{p.stem}".lower() for t in SKIP_TAGS)]
    seen = {}
    for path in images:
        if path.stem in seen:
            raise ValueError(
                f"duplicate image_id {path.stem!r}: {seen[path.stem]} and {path}")
        seen[path.stem] = path
    images = images[:n]
    if not images:
        raise ValueError(f"no images under {root}")
    return images


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images', type=Path, required=True, help='Directory of dermoscopic images with unique filename stems')
    ap.add_argument('--out', type=Path, required=True, help='Output JSONL file')
    ap.add_argument('--weights', type=Path, default=paths.MODELS / 'classification_adae_weights', help='Directory containing all 70 ADAE checkpoints')
    ap.add_argument('--device', default='auto', help='Model device: auto, cpu or cuda:N')
    ap.add_argument('--n', type=int, default=None, help='Process only the first N images')
    args = ap.parse_args()

    images = discover_images(args.images, args.n)

    import cv2
    from tracem.pipeline.components.classification.classifier import ModelHandler

    handler = ModelHandler(weights_dir=str(args.weights), device_name=args.device)
    print(f"{len(images)} images | weights {args.weights}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for n, path in enumerate(images, 1):
            image_bgr = cv2.imread(str(path))
            if image_bgr is None:
                raise RuntimeError(f"unreadable image: {path}")
            preds = handler.predict(image_bgr)
            fh.write(json.dumps({"image_id": path.stem, "image_path": str(path),
                                 "status": "completed",
                                 "classification": preds}, allow_nan=False) + "\n")
            if n % 20 == 0 or n == len(images):
                print(f"  {n}/{len(images)}", flush=True)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
