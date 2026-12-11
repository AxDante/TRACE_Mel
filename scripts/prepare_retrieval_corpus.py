#!/usr/bin/env python3
"""Prepare a local retrieval corpus without encoders, downloads, or image copies.

Repeat --source DATASET=IMAGE_DIR and --metadata DATASET=CSV for each reference
source. Repeat --exclude-images IMAGE_DIR for held-out images. Supported files:
.jpg, .jpeg, .png, .bmp, .tif, .tiff (recursive, excluding obvious mask/ROI
companions as in embed_corpus). Each reference source must have unique filename
stems and matching image_id,standardized_diagnosis metadata.

Deduplication is exact decoded-RGB pixel equality, including image dimensions,
using SHA-256. Only the first frame is decoded; EXIF orientation is not applied.
This is not perceptual/near-duplicate detection or proof of historical study
preprocessing. Held-out matches are removed before retaining the first reference
in explicit --source order, then lexicographic relative-path order.

--out must be a NEW directory beneath an existing local work directory. Outputs
contain private image IDs, paths, hashes, and clinical metadata: keep them in an
ignored local work directory. Each datasets/DATASET/ directory contains unchanged
metadata columns in metadata.csv and an images/ symlink view of retained originals
(no copies). For each source with nonzero retained images, run:
  python scripts/embed_corpus.py --dataset DATASET \\
    --images NEW_DIRECTORY/datasets/DATASET/images \\
    --metadata NEW_DIRECTORY/datasets/DATASET/metadata.csv \\
    --pattern '**/*' --out SHARD_DIRECTORY
Originals must remain available at their current paths.
manifest.json records every decision and input hash; summary.json records counts;
SHA256SUMS hashes the generated JSON/CSV files. Stdout contains counts only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def assignment(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not path or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
        raise argparse.ArgumentTypeError("expected DATASET=PATH with an alphanumeric dataset label")
    return name, Path(path)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(root: Path, *, reference: bool) -> list[dict]:
    if not root.is_dir():
        raise ValueError("an image directory does not exist or is not a directory")
    records = []
    stems = set()
    for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTS:
            continue
        # Match embed_corpus's existing mask/ROI companion exclusion.
        if reference and any(tag in f"{path.parent.name}/{path.stem}".lower()
                             for tag in ("_lesion", "_roi", "_mask", "segmentation")):
            continue
        if reference and path.stem in stems:
            raise ValueError("duplicate image filename stem within a reference source")
        stems.add(path.stem)
        try:
            with Image.open(path) as image:
                with image.convert("RGB") as rgb:
                    width, height = rgb.size
                    digest = hashlib.sha256(b"TRACE-Mel decoded RGB v1\0")
                    digest.update(struct.pack(">QQ", width, height))
                    digest.update(rgb.tobytes())
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            raise ValueError("a supported image could not be decoded as RGB") from exc
        records.append({"image_id": path.stem, "path": str(path.resolve()),
                        "relative_path": path.relative_to(root).as_posix(),
                        "width": width, "height": height,
                        "pixel_sha256": digest.hexdigest(), "file_sha256": file_hash(path)})
    if not records:
        raise ValueError("an image directory contains no supported images")
    return records


def read_metadata(path: Path, images: list[dict]) -> tuple[list[str], dict[str, dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames
        if (not columns or len(columns) != len(set(columns))
                or any(not column for column in columns)
                or not {"image_id", "standardized_diagnosis"}.issubset(columns)):
            raise ValueError("metadata requires unique columns including image_id,standardized_diagnosis")
        rows = {}
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError("metadata rows must match the CSV header")
            image_id = row["image_id"].strip()
            if not image_id or image_id in rows:
                raise ValueError("metadata contains an empty or duplicate image_id")
            rows[image_id] = row
    for image in images:
        row = rows.get(image["image_id"])
        if row is None or not row["standardized_diagnosis"].strip():
            raise ValueError("every reference image requires matching metadata with standardized_diagnosis")
    return columns, rows


def prepare(sources: list[tuple[str, Path]], metadata: list[tuple[str, Path]],
            exclude_images: list[Path], out: Path) -> dict[str, int]:
    """Validate all inputs, then create a new local-only corpus and return counts."""
    if out.exists() or out.is_symlink():
        raise ValueError("output path already exists; refusing to overwrite")
    if not out.parent.is_dir():
        raise ValueError("output parent directory must already exist")
    source_names = [name for name, _ in sources]
    metadata_names = [name for name, _ in metadata]
    if not source_names or len(source_names) != len(set(source_names)):
        raise ValueError("provide at least one source with unique dataset labels")
    if (len(metadata_names) != len(set(metadata_names))
            or set(source_names) != set(metadata_names)):
        raise ValueError("provide exactly one metadata CSV for each source dataset")
    if any(not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name) for name in source_names):
        raise ValueError("dataset labels must be alphanumeric with optional hyphens or underscores")
    metadata_paths = dict(metadata)
    datasets = []
    for name, root in sources:
        images = inventory(root, reference=True)
        columns, rows = read_metadata(metadata_paths[name], images)
        datasets.append({"dataset": name, "image_root": str(root.resolve()),
                         "metadata_path": str(metadata_paths[name].resolve()),
                         "metadata_sha256": file_hash(metadata_paths[name]),
                         "columns": columns, "rows": rows, "images": images})
    excluded = []
    for root in exclude_images:
        excluded.extend(inventory(root, reference=False))
    heldout_pixels = {image["pixel_sha256"] for image in excluded}
    retained = {}
    counts = {"sources": len(datasets), "reference_images": 0,
              "heldout_images": len(excluded), "heldout_pixel_groups": len(heldout_pixels),
              "excluded_overlap": 0, "excluded_duplicates": 0, "retained_images": 0}
    dataset_counts = []
    for dataset in datasets:
        per_dataset = {"dataset": dataset["dataset"], "reference_images": len(dataset["images"]),
                       "excluded_overlap": 0, "excluded_duplicates": 0, "retained_images": 0}
        for image in dataset["images"]:
            pixels = image["pixel_sha256"]
            if pixels in heldout_pixels:
                image["decision"] = "excluded_overlap"
            elif pixels in retained:
                image["decision"] = "excluded_duplicates"
                image["retained_reference"] = retained[pixels]
            else:
                image["decision"] = "retained_images"
                retained[pixels] = {"dataset": dataset["dataset"], "image_id": image["image_id"]}
            per_dataset[image["decision"]] += 1
        for key in ("reference_images", "excluded_overlap", "excluded_duplicates", "retained_images"):
            counts[key] += per_dataset[key]
        dataset_counts.append(per_dataset)

    # All images and metadata are validated before the first filesystem write.
    out.mkdir()
    generated = []
    for dataset in datasets:
        directory = out / "datasets" / dataset["dataset"]
        images_directory = directory / "images"
        images_directory.mkdir(parents=True)
        csv_path = directory / "metadata.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=dataset["columns"])
            writer.writeheader()
            for image in dataset["images"]:
                if image["decision"] == "retained_images":
                    writer.writerow(dataset["rows"][image["image_id"]])
                    (images_directory / Path(image["relative_path"]).name).symlink_to(image["path"])
        generated.append(csv_path)
    manifest = {"schema_version": 1, "pixel_hash": "sha256(domain + width/height uint64 big-endian + RGB bytes)",
                "pixel_hash_domain": "TRACE-Mel decoded RGB v1\0", "frame": 0,
                "exif_orientation_applied": False,
                "source_order": source_names,
                "sources": [{key: value for key, value in dataset.items() if key != "rows"}
                            for dataset in datasets],
                "heldout_images": excluded}
    for filename, content in (("manifest.json", manifest),
                              ("summary.json", {"counts": counts, "datasets": dataset_counts})):
        path = out / filename
        path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        generated.append(path)
    (out / "SHA256SUMS").write_text("".join(
        f"{file_hash(path)}  {path.relative_to(out).as_posix()}\n"
        for path in sorted(generated, key=lambda item: item.relative_to(out).as_posix())), encoding="utf-8")
    return counts

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", action="append", type=assignment, required=True,
                        metavar="DATASET=IMAGE_DIR", help="reference source; repeat in retention-priority order")
    parser.add_argument("--metadata", action="append", type=assignment, required=True,
                        metavar="DATASET=CSV", help="metadata CSV for each source dataset")
    parser.add_argument("--exclude-images", action="append", type=Path, default=[],
                        metavar="IMAGE_DIR", help="held-out images; repeat for each held-out directory")
    parser.add_argument("--out", type=Path, required=True, metavar="NEW_DIRECTORY")
    args = parser.parse_args(argv)
    try:
        counts = prepare(args.source, args.metadata, args.exclude_images, args.out)
    except (ValueError, OSError, csv.Error, UnicodeError) as exc:
        # Filesystem/decoder exceptions may contain private paths; do not echo them.
        message = str(exc) if type(exc) is ValueError else "input/output validation or writing failed"
        parser.exit(2, f"error: {message}\n")
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
