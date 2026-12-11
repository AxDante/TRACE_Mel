"""Local asset, input and output roots, configurable through TRACEM_* variables."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _root(env: str, default: Path) -> Path:
    value = os.environ.get(env)
    return Path(value).expanduser().resolve() if value else default


WORK = _root("TRACEM_WORK", REPO_ROOT / "work")
DATA = _root("TRACEM_DATA", REPO_ROOT / "datasets")
ASSETS = _root("TRACEM_ASSETS", REPO_ROOT / "assets")
EVIDENCE = _root("TRACEM_EVIDENCE", WORK / "evidence")

# Local retrieval shards and downloaded model weights.
EMBEDDINGS = ASSETS / "embeddings"
MODELS = ASSETS / "models"


def ensure(path: Path) -> Path:
    """Create `path` (as a directory) on first write, and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


