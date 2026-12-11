#!/usr/bin/env python3
"""(1) Segmentation + deterministic ABCD scoring over a folder of images.

    python scripts/run_abcd.py --images DIR --out DIR --metadata measurements.csv

Thin wrapper over tracem.pipeline.abcd_pipeline. The default asymmetry route
uses the fixed pilot-calibrated map; see --help for scale and device options.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tracem.pipeline  # noqa: F401  (puts the vendored package on the path)
from abcd_pipeline import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
