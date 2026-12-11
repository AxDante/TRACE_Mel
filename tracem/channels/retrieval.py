"""Precedent retrieval with separately normalized image/text embedding halves.

The evaluated score is 0.7 * image cosine + 0.3 * text cosine, with an
unweighted melanoma fraction over the nearest 25 available records.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

EMB_DIM = 1024
IMAGE_WEIGHT = 0.7
TOP_K = 25
DEFAULT_EXCLUDED: tuple[str, ...] = ()
COHORT_EXCLUDED = {"iad": ("SevenPoint",), "ph2": ("PH2",),
                   "derm12345": ("DERM12345",)}
MELANOMA_LABEL = "melanoma"
UNKNOWN_QUERY_TEXT = "Age: Unknown, Sex: unknown, Site: unknown location"


def load_metadata(path: str | Path | None) -> dict[str, dict[str, str]]:
    """Read per-image metadata without silently overwriting duplicate IDs."""
    if path is None:
        return {}
    records = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "image_id" not in reader.fieldnames:
            raise ValueError("metadata CSV requires an image_id column")
        for row in reader:
            image_id = (row.get("image_id") or "").strip()
            if not image_id or image_id in records:
                raise ValueError(f"empty or duplicate metadata image_id: {image_id!r}")
            records[image_id] = row
    return records


def metadata_text(metadata: dict) -> str:
    """Format the engine's age/sex/site query string, including unknowns."""
    age = str(metadata.get("age") or "").strip() or "Unknown"
    sex = str(metadata.get("sex") or "").strip() or "unknown"
    site = str(metadata.get("site") or "").strip() or "unknown location"
    return f"Age: {age}, Sex: {sex}, Site: {site}"


@dataclass
class Neighbour:
    rank: int
    id: str
    dataset: str
    diagnosis: str
    score: float
    diagnosis_raw: str | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def is_melanoma(self) -> bool:
        return self.diagnosis.strip().lower() == MELANOMA_LABEL


class PrecedentIndex:
    """In-memory index over local, non-pickled NPZ corpus shards."""

    def __init__(self, ids: np.ndarray, datasets: np.ndarray,
                 diagnoses: np.ndarray, embeddings: np.ndarray,
                 diagnoses_raw: np.ndarray | None = None,
                 metadata: list[dict] | None = None) -> None:
        if embeddings.ndim != 2 or embeddings.shape[1] != EMB_DIM:
            raise ValueError(f"expected (N, {EMB_DIM}) embeddings, got {embeddings.shape}")
        count = embeddings.shape[0]
        for name, values in (("ids", ids), ("dataset", datasets),
                             ("standardized_diagnosis", diagnoses)):
            if values.shape != (count,):
                raise ValueError(f"{name} must have shape ({count},), got {values.shape}")
        if not np.isfinite(embeddings).all():
            raise ValueError("embeddings contain non-finite values")
        if diagnoses_raw is not None and diagnoses_raw.shape != (count,):
            raise ValueError("diagnosis_raw must have one value per record")
        if metadata is not None and len(metadata) != count:
            raise ValueError("metadata must have one object per record")
        self.ids = ids
        self.datasets = datasets
        self.diagnoses = diagnoses
        self.diagnoses_raw = diagnoses_raw
        self.metadata = metadata if metadata is not None else [{} for _ in range(count)]
        self.embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

    def __len__(self) -> int:
        return int(self.embeddings.shape[0])

    @classmethod
    def from_archive(cls, archive_dir: str | Path,
                     corpora: list[str] | None = None) -> "PrecedentIndex":
        """Load *_dermlip_multimodal.npz files; no release manifest is needed."""
        archive = Path(archive_dir)
        shards = sorted(archive.glob("*_dermlip_multimodal.npz"))
        if not shards:
            raise FileNotFoundError(
                f"no embedding shards in {archive}; build or convert local corpora "
                "with scripts/embed_corpus.py")
        ids, datasets, diagnoses, raw, mats, metadata = [], [], [], [], [], []
        for shard in shards:
            corpus = shard.name.removesuffix("_dermlip_multimodal.npz")
            if corpora is not None and corpus not in corpora:
                continue
            with np.load(shard, allow_pickle=False) as z:
                shard_ids = z["ids"]
                ids.append(shard_ids)
                datasets.append(z["dataset"])
                diagnoses.append(z["standardized_diagnosis"])
                raw.append(z["diagnosis_raw"] if "diagnosis_raw" in z else
                           np.full(len(shard_ids), "", dtype=str))
                mats.append(z["embeddings"].astype(np.float32, copy=False))
                for i in range(len(shard_ids)):
                    info = {}
                    if "metadata" in z:
                        info = json.loads(str(z["metadata"][i]))
                        if not isinstance(info, dict):
                            raise ValueError(f"{shard}: metadata must contain JSON objects")
                    for key in z.files:
                        if key not in {"ids", "dataset", "standardized_diagnosis",
                                       "diagnosis_raw", "embeddings", "metadata"}:
                            value = z[key][i]
                            info[key] = value.item() if value.ndim == 0 else value.tolist()
                    metadata.append(info)
        if not mats:
            raise ValueError(f"no shards matched corpora={corpora}")
        return cls(np.concatenate(ids), np.concatenate(datasets),
                   np.concatenate(diagnoses), np.vstack(mats),
                   np.concatenate(raw), metadata)

    def fuse_query(self, embedding: np.ndarray,
                   image_weight: float = IMAGE_WEIGHT) -> np.ndarray:
        """Apply query-side image/text weighting to a raw 1024-d vector."""
        emb = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if emb.shape != (EMB_DIM,) or not np.isfinite(emb).all():
            raise ValueError(f"expected finite {EMB_DIM}-d query, got {emb.shape}")
        if not 0 <= image_weight <= 1:
            raise ValueError("image_weight must lie in [0, 1]")
        half = EMB_DIM // 2
        return np.concatenate([emb[:half] * image_weight,
                               emb[half:] * (1.0 - image_weight)])

    def search(self, embedding: np.ndarray, top_k: int = TOP_K,
               image_weight: float = IMAGE_WEIGHT,
               exclude_datasets: tuple[str, ...] = DEFAULT_EXCLUDED,
               drop_self_ids: tuple[str, ...] = ()) -> list[Neighbour]:
        """Return top-k precedents after dataset and optional identifier exclusion."""
        if top_k < 1:
            raise ValueError("top_k must be positive")
        scores = self.embeddings @ self.fuse_query(embedding, image_weight)
        mask = np.ones(scores.shape[0], dtype=bool)
        for name in exclude_datasets:
            mask &= np.char.lower(self.datasets.astype(str)) != name.lower()
        if drop_self_ids:
            mask &= ~np.isin(self.ids, np.asarray(drop_self_ids))
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            raise ValueError("dataset/identifier exclusions removed every corpus record")
        k = min(top_k, idx.size)
        part = idx[np.argpartition(-scores[idx], k - 1)[:k]]
        order = part[np.argsort(-scores[part], kind="stable")]
        return [Neighbour(rank=r + 1, id=str(self.ids[i]), dataset=str(self.datasets[i]),
                          diagnosis=str(self.diagnoses[i]), score=float(scores[i]),
                          diagnosis_raw=(str(self.diagnoses_raw[i]) or None)
                          if self.diagnoses_raw is not None else None,
                          metadata=self.metadata[i]) for r, i in enumerate(order)]


def melanoma_share(neighbours: list[Neighbour], k: int | None = None) -> float:
    """Unweighted melanoma fraction, using the actual available count."""
    subset = neighbours[:k] if k else neighbours
    if not subset:
        raise ValueError("cannot compute melanoma fraction without neighbours")
    return sum(n.is_melanoma for n in subset) / len(subset)
