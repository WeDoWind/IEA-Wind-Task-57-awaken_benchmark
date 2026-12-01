#!/usr/bin/env python
"""Build the AWAKEN record - archive and derived tables, croissant.json - from the inputs.

    python scripts/build_awaken.py --raw data/raw --out data
    python scripts/build_awaken.py --download          # fetch the archives first

Needs the build extras: ``uv pip install -e ".[build]"``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from awaken_benchmark.build.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
