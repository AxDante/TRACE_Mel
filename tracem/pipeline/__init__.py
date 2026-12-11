"""The evaluated pipeline, vendored for publication.

These modules come from an internal monorepo. They import each other by package
paths such as `components.segmentation.cut`, and also by the bare names
`backends.vlm_backends` and `datasets.factory`, which resolved only because the
internal entrypoint injected seven separate source trees onto `sys.path` at
import time. The practical consequence was that the *text-only* arbiter could
not be imported without the whole image pipeline being present.

Vendoring preserves the package layout those imports expect, and this file puts
exactly two directories on the path -- both inside this package -- so nothing
outside the repository is required. Filesystem roots come from `tracem.paths`,
never from hard-coded absolute paths.
"""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
# `backends.*` and `datasets.*` are imported as top-level packages by the
# vendored modules; these two entries are what make that resolve.
for _p in (_HERE, _HERE / "components" / "vlm_analysis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

PROMPTS = _HERE / "prompts"
CONFIGS = _HERE / "configs"
