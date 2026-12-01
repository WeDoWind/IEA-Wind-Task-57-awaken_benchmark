"""The AWAKEN wind farm wake benchmark - King Plains, Oklahoma, 24 August 2023.

IEA Wind TCP Task 57 (JAM). One diurnal cycle with a nocturnal low-level jet, a stable
night and an unstable afternoon, modelled by 16 groups in three phases of progressively
richer observations.

* Part 1, the benchmark definition and observed conditions:
  https://doi.org/10.5194/wes-11-4093-2026
* Part 2, the modeling results:
  https://doi.org/10.5194/wes-11-3107-2026
* Benchmark documentation: https://awaken-benchmark.readthedocs.io/
* Inputs released to participants: https://doi.org/10.5281/zenodo.15623845
* This benchmark's record - the sidecar and the terrain this package reads:
  https://doi.org/10.5281/zenodo.24574379

Start with :func:`coverage`, which prints what the packaged data does and does not
contain before you plot anything::

    import awaken_benchmark as awaken
    awaken.coverage()

The modules:

* :mod:`registry` - the static metadata: submissions, participants, phases, geometry
* :mod:`data` - readers for the analysis-ready tables, one function per table
* :mod:`metrics` - the papers' own definitions, as functions on tidy frames
* :mod:`figures` (Part 2) and :mod:`figures_part1` - one recipe per published figure,
  data as the first argument
* :mod:`templates` - the benchmark's three submission templates, as a schema
* :mod:`contribute` - read your own model's results into the same frames, and score them
* :mod:`plots` and :mod:`style` - the drawing primitives every figure is made of
* :mod:`paths` - find the data, wherever this happens to be running
* :mod:`build` - rebuild the tables from the raw archives, plus the croissant sidecar
"""

from __future__ import annotations

from . import contribute, metrics, paths, plots, registry, style, templates

__all__ = ["build", "contribute", "coverage", "data", "figures", "figures_part1",
           "metrics", "paths", "plots", "registry", "style", "templates", "verification"]

__version__ = "0.1.0"


def __getattr__(name: str):
    # Imported on demand: `figures` pulls in plotly, and `build` pulls in xarray and
    # rasterio, neither of which a registry-only or build-only session needs.
    if name in ("data", "figures", "figures_part1", "build", "verification"):
        import importlib

        return importlib.import_module(f".{name}", __name__)
    if name == "coverage":
        from .coverage import coverage

        return coverage
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
