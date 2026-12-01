"""Read the AWAKEN tables.

Every function returns a tidy :class:`pandas.DataFrame` and caches the file it read, so
calling them repeatedly in a notebook is free.

Where the tables come from:

* ``croissant.json`` and ``awaken.derived.terrain.parquet`` are this benchmark's record,
  found by :func:`awaken_benchmark.paths.data_dir`. The small reference tables - turbines,
  sites, participants, submissions, and ``source_files``, every file of the benchmark
  inputs - travel inline in ``croissant.json``.
* The observation tables, ``awaken.archive.*``, are built on first use from the netCDF
  files of the benchmark inputs record, 10.5281/zenodo.15623845, each from its own files
  (:func:`awaken_benchmark.build.inputs.materialise`), and kept in
  :func:`awaken_benchmark.paths.cache_dir`. Every value is as released: variables renamed
  to one spelling, rows in time order, nothing averaged or converted.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import pandas as pd

from .paths import cache_dir, data_dir
from .registry import MODEL_CLASS_ORDER

__all__ = [
    "air_density",
    "assist",
    "describe",
    "inline",
    "lidar_profiles",
    "nacelle_lidar",
    "participants",
    "scada",
    "sites",
    "sonic",
    "source_files",
    "submissions",
    "terrain",
    "turbines",
]


def _categories(frame: pd.DataFrame) -> pd.DataFrame:
    if "model_class" in frame:
        frame["model_class"] = pd.Categorical(
            frame.model_class, MODEL_CLASS_ORDER, ordered=True
        )
    return frame


@cache
def _read(record_set: str) -> pd.DataFrame:
    """One table, by record set: ``"archive.scada"`` reads ``awaken.archive.scada.parquet``.

    From the record's directory or the cache; an observation table found in neither is
    built from its netCDF files first.
    """
    from .build import inputs

    name = f"awaken.{record_set}.parquet"
    for directory in dict.fromkeys((Path(data_dir()), cache_dir())):
        if (directory / name).is_file():
            return _categories(pd.read_parquet(directory / name))
    if record_set not in inputs.BUILDERS:
        raise FileNotFoundError(f"{name} is in neither {data_dir()} nor {cache_dir()}.")
    path = inputs.materialise(record_set, source_files(table=record_set), cache_dir())
    return _categories(pd.read_parquet(path))


@cache
def _croissant() -> dict:
    return json.loads((Path(data_dir()) / "croissant.json").read_text())


@cache
def _inline(record_set: str) -> pd.DataFrame:
    for entry in _croissant()["recordSet"]:
        if entry["@id"] == record_set and "data" in entry:
            frame = pd.DataFrame(entry["data"])
            return _categories(frame.rename(columns=lambda c: c.split("/", 1)[-1]))
    raise KeyError(f"croissant.json has no inline record set {record_set!r}")


def inline(record_set: str) -> pd.DataFrame:
    """A reference table embedded in ``croissant.json``, e.g. ``"turbines"``."""
    return _inline(record_set).copy()


def _copy(frame: pd.DataFrame) -> pd.DataFrame:
    """Hand out a copy, so a notebook cell cannot poison the cache."""
    return frame.copy()


# --------------------------------------------------------------------------------------
# Registries
# --------------------------------------------------------------------------------------

def turbines(farm: str | None = "King Plains", operating_only: bool = False
             ) -> pd.DataFrame:
    """Turbine registry: position, local frame, dimensions and terrain elevation.

    Defaults to King Plains, which is what every figure validates against. Pass
    ``farm=None`` for both farms - Armadillo Flats matters for the layout picture but
    its SCADA was never released, so nothing is ever scored against it.
    """
    frame = inline("turbines")
    if farm is not None:
        frame = frame[frame.farm == farm]
    if operating_only:
        frame = frame[frame.operating]
    return frame.reset_index(drop=True)


def sites() -> pd.DataFrame:
    """The nine observation sites, documented and instrument-reported positions."""
    return inline("sites")


def submissions(phase: int | None = None) -> pd.DataFrame:
    """The 41 submission-phase records - the unit of analysis."""
    frame = inline("submissions")
    return frame if phase is None else frame[frame.phase == phase].reset_index(drop=True)


def participants() -> pd.DataFrame:
    """The 16 participating groups."""
    return inline("participants")


# --------------------------------------------------------------------------------------
# Observations
# --------------------------------------------------------------------------------------

def scada(phase: int = 3, turbine: str | list[str] | None = None) -> pd.DataFrame:
    """King Plains SCADA at 1 min resolution.

    ``phase`` selects which release: Phase 2 carries power for turbines 63-71 only,
    Phase 3 carries the whole farm plus nacelle wind speed, direction and yaw. Phase 1
    released no SCADA at all, so ``phase=1`` raises rather than silently returning
    Phase 3 data a blind-phase figure must not see.
    """
    if phase == 1:
        raise ValueError(
            "Phase 1 was blind: no SCADA was released. Score Phase 1 submissions "
            "against the Phase 3 observations (scada(phase=3)) and say so - the "
            "observations are the same measurements, it is the participants' access "
            "to them that differed."
        )
    frame = _copy(_read("archive.scada"))
    frame = frame[frame.phase == phase]
    if turbine is not None:
        wanted = [turbine] if isinstance(turbine, str) else list(turbine)
        frame = frame[frame.turbine.isin(wanted)]
    return frame.reset_index(drop=True)


def lidar_profiles(site: str | None = None, instrument: str | None = None,
                   resolution: str | None = None, phase: int | None = None,
                   high_rate: bool = False) -> pd.DataFrame:
    """Profiling and scanning lidar wind profiles.

    Defaults to the averaged cadences (10 min, 2 min, 20 s), which is what every figure
    in both papers uses. ``high_rate=True`` reads the 1 s and 4 s streams instead - 61.5
    million rows, needed only to match a sub-minute submission. Filter before use.
    """
    frame = _copy(_read("archive.lidar_highrate" if high_rate
                        else "archive.lidar_profiles"))
    for column, value in (("site", site), ("instrument", instrument),
                          ("resolution", resolution), ("phase", phase)):
        if value is not None:
            frame = frame[frame[column] == value]
    return frame.reset_index(drop=True)


def sonic(site: str | None = None, phase: int | None = None) -> pd.DataFrame:
    """Sonic anemometer values at 4 m a.g.l., including the Obukhov length."""
    frame = _copy(_read("archive.sonic"))
    if site is not None:
        frame = frame[frame.site == site]
    if phase is not None:
        frame = frame[frame.phase == phase]
    return frame.reset_index(drop=True)


def assist(site: str | None = None, phase: int | None = None) -> pd.DataFrame:
    """ASSIST-II temperature profiles."""
    frame = _copy(_read("archive.assist"))
    if site is not None:
        frame = frame[frame.site == site]
    if phase is not None:
        frame = frame[frame.phase == phase]
    return frame.reset_index(drop=True)


def air_density() -> pd.DataFrame:
    """Site A1 moist-air density, released in Phase 3."""
    return _copy(_read("archive.air_density"))


def nacelle_lidar(scan: str | None = None) -> pd.DataFrame:
    """E06 nacelle-lidar volumetric wake scans, 20 min averages."""
    frame = _copy(_read("archive.nacelle_lidar"))
    return frame if scan is None else frame[frame.scan == scan].reset_index(drop=True)


def terrain() -> pd.DataFrame:
    """USGS terrain clipped to the benchmark domain and coarsened to 50 m."""
    return _copy(_read("derived.terrain"))


def source_files(table: str | None = None) -> pd.DataFrame:
    """Every file of the three phase archives of the benchmark inputs: checksum, header,
    where its values went, and every correction applied.

    ``table`` selects the files behind one record set, e.g. ``"archive.sonic"``.
    """
    frame = inline("source_files")
    return frame if table is None else frame[frame.table == table].reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Modelled results
# --------------------------------------------------------------------------------------

def modelled_power(phase: int | None = None) -> pd.DataFrame:
    """Modelled turbine power, if a submissions table has been added to the data dir.

    **Nothing ships this table**: the participants' submissions are not available. Build
    one from the
    benchmark's own netCDF format with
    :func:`awaken_benchmark.build.submissions.read_submission_directory` and
    write it to ``awaken.modelled_power.parquet`` in the data directory, and every
    figure in this package will pick it up.
    """
    path = Path(data_dir()) / "awaken.modelled_power.parquet"
    if not path.is_file():
        raise FileNotFoundError(
            "awaken.modelled_power.parquet is not present, and nothing in this "
            "repository ships it: the participants' submissions are not available. "
            "Every figure still draws its observational layer without it. "
            "See README 'What is and is not here', and "
            "build.submissions.read_submission_directory() for the schema."
        )
    frame = pd.read_parquet(path)
    return frame if phase is None else frame[frame.phase == phase].reset_index(drop=True)


def have_modelled_results() -> bool:
    """Whether a modelled-results table is present in the data directory."""
    try:
        return (Path(data_dir()) / "awaken.modelled_power.parquet").is_file()
    except FileNotFoundError:
        return False


def describe() -> pd.DataFrame:
    """Inventory of the record's files and of the tables built so far, for orientation."""
    from .paths import RECORD_FILES

    rows, seen = [], set()
    for directory in dict.fromkeys((Path(data_dir()), cache_dir())):
        for path in sorted(directory.glob("croissant.json")) + sorted(
                directory.glob("awaken.*.parquet")):
            if path.name in seen:
                continue
            seen.add(path.name)
            rows.append({"file": path.name,
                         "from": ("this record" if path.name in RECORD_FILES
                                  else "built from 10.5281/zenodo.15623845"),
                         "size_mb": round(path.stat().st_size / 1e6, 2)})
    return pd.DataFrame(rows)
