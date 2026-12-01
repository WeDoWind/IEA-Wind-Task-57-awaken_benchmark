"""Build the AWAKEN tables from the benchmark inputs, and this benchmark's record.

:mod:`inputs` is what reading a table uses: it fetches a table's netCDF files from the
benchmark inputs record, singly, and builds the table. The rest - the full build, the
sidecar, the terrain - is only needed to regenerate the record: run it through
``scripts/build_awaken.py`` or ``awaken-build-dataset``.
"""

from __future__ import annotations

__all__ = ["cli", "croissant", "inputs", "observations", "source_files", "submissions",
           "terrain"]
