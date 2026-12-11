#!/usr/bin/env python3
"""Build a local retrieval NPZ shard from images or existing embedding JSONL.

Image encoding requires --metadata CSV with image_id,standardized_diagnosis;
optional diagnosis_raw and text columns preserve the source diagnosis and supply
corpus text. Without text, age/sex/site use the engine's unknown-value defaults.
Existing JSONL records use id, embedding, and metadata objects; conversion needs
no encoders, release archive, hashes or manifests.

Each output vector is float32 [512-d image unit vector | 512-d text unit vector].
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tracem.channels.retrieval import EMB_DIM, load_metadata, metadata_text

IMAGE_ENCODER = "hf-hub:redlessone/DermLIP_ViT-B-16"
TEXT_ENCODER = "hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
HALF_DIM = 512
DATASET_PATTERNS = {"PH2": "*/*_Dermoscopic_Image/*.bmp", "SevenPoint": "images/*/*"}


def unit(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("encoder returned a zero or non-finite embedding")
    return vec / norm


def find_images(root: Path, pattern: str | None) -> list[Path]:
    """Collect lesions, excluding obvious mask and ROI companions."""
    found = sorted(root.glob(pattern) if pattern else root.rglob("*"))
    images, seen = [], set()
    for path in found:
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        if any(tag in f"{path.parent.name}/{path.stem}".lower()
               for tag in ("_lesion", "_roi", "_mask", "segmentation")):
            continue
        if path.stem in seen:
            raise ValueError(f"duplicate image_id: {path.stem}")
        seen.add(path.stem)
        images.append(path)
    return images


def save_shard(out: Path, dataset: str, records: list[dict]) -> Path:
    """Write plain arrays readable with numpy.load(..., allow_pickle=False)."""
    if not records:
        raise ValueError("cannot build an empty corpus shard")
    ids = [record["id"] for record in records]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate corpus record IDs")
    if any(not value for value in ids):
        raise ValueError("empty corpus record ID")
    vectors = np.asarray([record["embedding"] for record in records], dtype=np.float32)
    if vectors.shape != (len(records), EMB_DIM) or not np.isfinite(vectors).all():
        raise ValueError(f"expected finite ({len(records)}, {EMB_DIM}) embeddings, got {vectors.shape}")
    for record in records:
        if not str(record["metadata"].get("standardized_diagnosis") or "").strip():
            raise ValueError(f"{record['id']}: standardized_diagnosis is required")
    out.mkdir(parents=True, exist_ok=True)
    destination = out / f"{dataset}_dermlip_multimodal.npz"
    np.savez_compressed(
        destination, ids=np.asarray(ids, dtype=str),
        dataset=np.asarray([dataset] * len(records), dtype=str),
        standardized_diagnosis=np.asarray([
            record["metadata"]["standardized_diagnosis"] for record in records], dtype=str),
        diagnosis_raw=np.asarray([
            record["metadata"].get("diagnosis_raw") or
            record["metadata"].get("diagnosis") or "" for record in records], dtype=str),
        metadata=np.asarray([json.dumps(record["metadata"], allow_nan=False)
                             for record in records], dtype=str),
        embeddings=vectors)
    return destination


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                    formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, help="corpus label, e.g. PH2")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--images', type=Path, help='Directory of dermoscopic images with unique filename stems')
    source.add_argument("--source-jsonl", type=Path,
                        help="convert existing id,embedding,metadata records without encoders")
    parser.add_argument("--out", type=Path, required=True, help="shard directory")
    parser.add_argument("--metadata", type=Path,
                        help="image_id,standardized_diagnosis CSV; required for image encoding")
    parser.add_argument("--device", default="cpu", help="cpu or cuda[:N]")
    parser.add_argument('--limit', type=int, help='Encode or convert only the first N records')
    parser.add_argument("--pattern", help="lesion glob relative to --images")
    args = parser.parse_args()
    if Path(args.dataset).name != args.dataset or args.dataset in {".", ".."}:
        raise ValueError("--dataset must be a simple corpus label")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be positive")

    records = []
    if args.source_jsonl:
        with args.source_jsonl.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                record = json.loads(line)
                metadata = record.get("metadata") or {}
                if not isinstance(metadata, dict):
                    raise ValueError("JSONL metadata must be an object")
                records.append({"id": str(record["id"]),
                                "embedding": record["embedding"], "metadata": metadata})
                if args.limit is not None and len(records) == args.limit:
                    break
    else:
        if args.metadata is None:
            parser.error("--images requires --metadata with image_id,standardized_diagnosis")
        metadata = load_metadata(args.metadata)
        pattern = args.pattern or DATASET_PATTERNS.get(args.dataset)
        images = find_images(args.images, pattern)
        if not images:
            raise ValueError(f"no lesion images under {args.images} matching {pattern!r}")
        images = images[:args.limit]
        for path in images:
            if not (metadata.get(path.stem, {}).get("standardized_diagnosis") or "").strip():
                raise ValueError(f"{path.stem}: metadata requires standardized_diagnosis")

        import open_clip
        import torch
        from PIL import Image

        device = torch.device(args.device)
        img_model, _, preprocess = open_clip.create_model_and_transforms(IMAGE_ENCODER)
        txt_model, _, _ = open_clip.create_model_and_transforms(TEXT_ENCODER)
        tokenizer = open_clip.get_tokenizer(TEXT_ENCODER)
        img_model, txt_model = img_model.to(device).eval(), txt_model.to(device).eval()
        text_vectors = {}
        with torch.no_grad():
            for n, path in enumerate(images, 1):
                info = metadata[path.stem]
                text = info.get("text") or metadata_text(info)
                if text not in text_vectors:
                    text_vectors[text] = unit(txt_model.encode_text(
                        tokenizer([text]).to(device)).cpu().numpy().reshape(-1))
                with Image.open(path) as image:
                    pixels = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
                img_vec = unit(img_model.encode_image(pixels).cpu().numpy().reshape(-1))
                txt_vec = text_vectors[text]
                if img_vec.size != HALF_DIM or txt_vec.size != HALF_DIM:
                    raise ValueError(f"expected {HALF_DIM}-d halves, got {img_vec.size}/{txt_vec.size}")
                records.append({"id": path.stem,
                                "embedding": np.concatenate([img_vec, txt_vec]),
                                "metadata": info})
                if n % 25 == 0 or n == len(images):
                    print(f"  {n}/{len(images)}", flush=True)

    destination = save_shard(args.out, args.dataset, records)
    print(json.dumps({"file": str(destination), "records": len(records),
                      "embedding_dim": EMB_DIM}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
