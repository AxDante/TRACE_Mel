#!/usr/bin/env python3
"""Encode query images and retrieve local precedents.

Use --cohort to exclude the query's own atlas, and --metadata for per-image
age/sex/site. Build local corpus shards with scripts/embed_corpus.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tracem import paths                              # noqa: E402
from tracem.channels.retrieval import (               # noqa: E402
    COHORT_EXCLUDED, IMAGE_WEIGHT, TOP_K, PrecedentIndex, load_metadata,
    melanoma_share, metadata_text,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
SKIP_TAGS = ("_lesion", "_roi", "_mask", "segmentation")
IMAGE_ENCODER = "hf-hub:redlessone/DermLIP_ViT-B-16"
TEXT_ENCODER = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"


def unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n == 0:
        raise ValueError("encoder returned a zero or non-finite embedding")
    return v / n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--images', type=Path, required=True, help='Directory of dermoscopic images with unique filename stems')
    ap.add_argument('--out', type=Path, required=True, help='Output JSONL file')
    ap.add_argument('--embeddings', type=Path, default=paths.EMBEDDINGS, help='Directory of local retrieval NPZ shards')
    ap.add_argument('--pattern', default=None, help='Image glob relative to --images')
    ap.add_argument('--cohort', choices=tuple(COHORT_EXCLUDED), default='iad', help='Cohort reference profile and retrieval exclusion')
    ap.add_argument("--metadata", type=Path,
                    help="CSV with image_id and optional age,sex,site columns")
    ap.add_argument('--top-k', type=int, default=TOP_K, help='Maximum number of retrieved precedents')
    ap.add_argument('--image-weight', type=float, default=IMAGE_WEIGHT, help='Image similarity weight; text receives the remaining weight')
    ap.add_argument("--exclude-datasets", default="",
                    help="additional comma-separated corpora to exclude")
    ap.add_argument("--query-text", default=None,
                    help="optional global override of per-image age/sex/site text")
    ap.add_argument("--drop-self-ids", action="store_true",
                    help="also drop neighbours whose stored id equals the query stem")
    ap.add_argument('--device', default='auto', help='Model device: auto, cpu or cuda:N')
    ap.add_argument('--n', type=int, default=None, help='Process only the first N images')
    args = ap.parse_args()

    metadata = load_metadata(args.metadata)

    index = PrecedentIndex.from_archive(args.embeddings)
    corpora = sorted(set(index.datasets.tolist()))
    exclude = tuple(dict.fromkeys((*COHORT_EXCLUDED[args.cohort],
                    *(x.strip() for x in args.exclude_datasets.split(",") if x.strip()))))
    print(f"index: {len(index)} records over {corpora}"
          + (f" | excluding {list(exclude)}" if exclude else ""), flush=True)

    paths_ = sorted(args.images.glob(args.pattern)) if args.pattern else sorted(
        p for p in args.images.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    queries = [p for p in paths_ if p.is_file() and p.suffix.lower() in IMAGE_EXTS
               and not any(t in f"{p.parent.name}/{p.stem}".lower() for t in SKIP_TAGS)]
    seen = set()
    for path in queries:
        if path.stem in seen:
            raise ValueError(f"duplicate image_id: {path.stem}")
        seen.add(path.stem)
    queries = queries[:args.n]
    if not queries:
        raise SystemExit(f"no images under {args.images}")

    import open_clip
    import torch
    from PIL import Image
    from tracem.pipeline.services.device_utils import choose_torch_device

    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        choose_torch_device("auto") if args.device == "auto" else args.device)
    img_model, _, preprocess = open_clip.create_model_and_transforms(IMAGE_ENCODER)
    txt_model, _, _ = open_clip.create_model_and_transforms(TEXT_ENCODER)
    tokenizer = open_clip.get_tokenizer(TEXT_ENCODER)
    img_model, txt_model = img_model.to(device).eval(), txt_model.to(device).eval()

    with torch.no_grad():
        text_vectors = {}

        with args.out.open("w") as fh:
            for n, path in enumerate(queries, 1):
                text = args.query_text if args.query_text is not None else metadata_text(
                    metadata.get(path.stem, {}))
                if text not in text_vectors:
                    text_vectors[text] = unit(txt_model.encode_text(
                        tokenizer([text]).to(device)).cpu().numpy().reshape(-1))
                pixels = preprocess(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
                img = unit(img_model.encode_image(pixels).cpu().numpy().reshape(-1))
                query = np.concatenate([img, text_vectors[text]]).astype(np.float32)
                nbs = index.search(
                    query, top_k=args.top_k, image_weight=args.image_weight,
                    exclude_datasets=exclude,
                    drop_self_ids=(path.stem,) if args.drop_self_ids else ())
                fh.write(json.dumps({
                    "image_id": path.stem, "status": "completed",
                    "retrieval": {
                        "top_k": args.top_k, "image_weight": args.image_weight,
                        "cohort": args.cohort,
                        "excluded_datasets": list(exclude),
                        "melanoma_share": round(melanoma_share(nbs), 4),
                        "neighbors": [{"rank": x.rank, "id": x.id, "dataset": x.dataset,
                                       "diagnosis_mapped": x.diagnosis.strip().lower(),
                                       "diagnosis_raw": x.diagnosis_raw,
                                       "metadata": x.metadata,
                                       "score": round(x.score, 6)} for x in nbs]}}) + "\n")
                if n % 25 == 0 or n == len(queries):
                    print(f"  {n}/{len(queries)}", flush=True)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
