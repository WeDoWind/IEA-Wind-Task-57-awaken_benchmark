"""The ``source_files`` table: one row per file of the three phase archives.

What each file of the benchmark inputs record is - SHA-256, size, format, its netCDF
header verbatim - where its values went, and every correction or inference the build
applied to it. It travels inline in ``croissant.json``, and it is what the observation
tables are built from: :mod:`~awaken_benchmark.build.inputs` fetches exactly the files it
assigns to a table and checks each against its SHA-256. It also says which files the
three archives repeat (``duplicate_of``), so a repeated file is fetched once.

Every member of every archive gets a row, including the ones whose values are not stored
here: the WRF preprocessing copy of the terrain and the example reader scripts. A file
the classification below does not recognise stops the build, so a new file in a future
version of the inputs record cannot be skipped without anyone noticing.
"""

from __future__ import annotations

import hashlib
import re
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd

from ..paths import AWAKEN_INPUT_ZIPS, AWAKEN_INPUTS_DOI
from ..registry import SITES
from .observations import (
    CANONICAL,
    HIGH_RATE_RESOLUTIONS,
    TURBINE_COLUMNS,
    _reported_position,
    _resolution,
    _site_of,
)

__all__ = ["archive_checksums", "build_source_files", "classify"]

#: Sites whose instrument-reported position is further than this from the documented
#: one get a note. The scanning lidars agree to within ~60 m; Site B is ~20 km off.
POSITION_NOTE_THRESHOLD_M = 1000.0


def _hidden(name: str) -> bool:
    """macOS metadata the archives were zipped with: not part of the record's content."""
    leaf = PurePosixPath(name).name
    return name.endswith("/") or "__MACOSX" in name or leaf.startswith(".")


def classify(member: str) -> tuple[str, str | None]:
    """``(format, table)`` for one archive member; ``table`` is ``None`` if not stored.

    ``table`` uses the record-set names of ``croissant.json``: ``archive.<name>`` and
    ``derived.<name>`` for files, ``croissant:<name>`` for inline record sets.
    """
    path = PurePosixPath(member)
    name = path.name
    if "topo_srtm_1_3s" in path.parts:
        return "WPS geogrid binary", None
    if name.endswith(".py"):
        return "Python", None
    if name.endswith(".tif"):
        return "GeoTIFF", "derived.terrain"
    if name == "KPAF_info_new.csv":
        return "CSV", "croissant:turbines"
    if name.endswith(".nc"):
        if name.startswith("KP_SCADA_"):
            return "netCDF4", "archive.scada"
        if name.startswith("E06_scanning_lidar_"):
            return "netCDF4", "archive.nacelle_lidar"
        if "_lidar_" in name:
            high = _resolution(name) in HIGH_RATE_RESOLUTIONS
            return "netCDF4", "archive.lidar_highrate" if high else "archive.lidar_profiles"
        if "_sonic" in name:
            return "netCDF4", "archive.sonic"
        if "_ASSIST" in name:
            return "netCDF4", "archive.assist"
        if name == "A1_air_density.nc":
            return "netCDF4", "archive.air_density"
    raise ValueError(
        f"{member}: not a file the AWAKEN build knows. Decide which table its values "
        "belong in (source_files.classify) before rebuilding."
    )


def _sha256(handle) -> tuple[str, int]:
    digest, size = hashlib.sha256(), 0
    for chunk in iter(lambda: handle.read(1 << 20), b""):
        digest.update(chunk)
        size += len(chunk)
    return digest.hexdigest(), size


def _attribute(value) -> str:
    """An attribute value as ``ncdump`` prints it: ``-9999.0``, not ``np.float64(-9999.0)``."""
    if isinstance(value, (np.ndarray, np.generic)):
        value = value.tolist()
    return repr(value) if not isinstance(value, str) else '"' + value.replace("\n", "\\n") + '"'


def _netcdf(path: Path) -> dict:
    """``ncdump -h``-style header, row and value counts, the column mapping, and notes."""
    import netCDF4

    with netCDF4.Dataset(path) as nc:
        lines = ["dimensions:"]
        lines += [f"\t{name} = {len(dim)} ;" for name, dim in nc.dimensions.items()]
        lines.append("variables:")
        n_values = 0
        for name, var in nc.variables.items():
            lines.append(f"\t{var.dtype} {name}({', '.join(var.dimensions)}) ;")
            lines += [f"\t\t{name}:{key} = {_attribute(var.getncattr(key))} ;"
                      for key in var.ncattrs()]
            if name not in nc.dimensions:
                n_values += int(np.prod(var.shape))
        attrs = {key: nc.getncattr(key) for key in nc.ncattrs()}
        lines.append("// global attributes:")
        lines += [f"\t\t:{key} = {_attribute(value)} ;" for key, value in attrs.items()]
        data_vars = [n for n in nc.variables if n not in nc.dimensions]
        n_rows = len(nc.dimensions["time"]) if "time" in nc.dimensions else None
        notes = []
        if "time" in nc.variables and n_rows:
            stamps = np.asarray(nc.variables["time"][:])
            if np.any(np.diff(stamps) < 0):
                notes.append("time axis not monotonic (two days concatenated out of "
                             "order); rows stored in time order")
        if "__resample_dim__" in nc.dimensions:
            notes.append("Yaw and Wind Direction are on a dimension named "
                         "__resample_dim__; merged onto time after asserting the two "
                         "carry identical stamps")
    mapped = [n for n in data_vars if n in CANONICAL]
    layout = ", ".join(f"{n} -> {CANONICAL[n]}" if CANONICAL[n] != n else n for n in mapped)
    return {"header": "\n".join(lines), "n_rows": n_rows, "n_values": n_values,
            "layout": layout, "notes": notes, "attrs": attrs}


def _site_position_note(name: str, attrs: dict) -> str | None:
    site = _site_of(name)
    if site not in SITES:
        return None
    lat, lon = _reported_position(attrs)
    if lat is None:
        return None
    documented = SITES[site]
    dx = np.radians(lon - documented.longitude) * 6378137.0 * np.cos(
        np.radians(documented.latitude))
    dy = np.radians(lat - documented.latitude) * 6356752.0
    distance = float(np.hypot(dx, dy))
    if distance < POSITION_NOTE_THRESHOLD_M:
        return None
    return (f"instrument reports {lat:.6f} N, {abs(lon):.6f} W, {distance / 1000:.0f} km "
            f"from the documented Site {site}; the documented position is used, the "
            "reported one is kept in croissant:sites")


def _notes(member: str, fmt: str, table: str | None) -> list[str]:
    """Notes that follow from what the file is, rather than from its contents."""
    name = PurePosixPath(member).name
    notes = []
    if fmt == "WPS geogrid binary":
        notes.append("WRF preprocessing copy of the same USGS terrain; not stored - "
                     "derived.terrain is built from the GeoTIFF")
    elif fmt == "Python":
        notes.append("example netCDF reader from the benchmark team; code, not data")
    elif fmt == "GeoTIFF":
        notes.append("USGS 3DEP 1/3 arc-second tile, EPSG:4269; clipped to the benchmark "
                     "domain and coarsened to 50 m, and sampled at native resolution for "
                     "croissant:turbines elevation_m")
    elif fmt == "CSV":
        notes.append("the three turbines shut down all day are absent; they are added "
                     "with operating = false so that SCADA joins keep them")
    if name.endswith("_phase1.nc"):
        notes.append("Phase 1 release, deliberately reduced (Part 2 Table 1)")
    if table == "archive.sonic":
        notes.append("height_m = 4 m from the benchmark documentation; the file states "
                     "none")
    if table == "archive.nacelle_lidar":
        notes.append("grid points holding no value are not stored")
    return notes


def _unpacked(raw: Path, phase: int, member: str) -> Path | None:
    path = raw / f"phase{phase}" / member
    if path.is_file():
        return path
    # the terrain raster is extracted once, wherever it landed
    if member.endswith(".tif"):
        return next(iter(sorted(raw.rglob(PurePosixPath(member).name))), None)
    return None


def archive_checksums(raw: Path) -> list[dict]:
    """Size, MD5 and SHA-256 of each of the three phase archives in ``raw``.

    The MD5 is the checksum Zenodo publishes, so a reader can match the two.
    """
    out = []
    for name in AWAKEN_INPUT_ZIPS:
        path = Path(raw) / name
        md5, sha256, size = hashlib.md5(), hashlib.sha256(), 0
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 22), b""):
                md5.update(chunk)
                sha256.update(chunk)
                size += len(chunk)
        out.append({"name": name, "size_bytes": size, "md5": md5.hexdigest(),
                    "sha256": sha256.hexdigest()})
    return out


def build_source_files(raw: Path) -> pd.DataFrame:
    """One row per member of the three ``Phase*_inputs.zip`` archives in ``raw``."""
    raw = Path(raw)
    archives = [raw / name for name in AWAKEN_INPUT_ZIPS]
    missing = [a.name for a in archives if not a.is_file()]
    if missing:
        raise FileNotFoundError(
            f"archive.source_files lists every member of the three phase archives, so it "
            f"needs them: {missing} not in {raw}. Pass --download, or put the zips there."
        )

    rows, first_seen = [], {}
    for phase, archive in enumerate(archives, start=1):
        with zipfile.ZipFile(archive) as zf:
            for info in sorted(zf.infolist(), key=lambda i: i.filename):
                member = info.filename
                if _hidden(member):
                    continue
                fmt, table = classify(member)
                with zf.open(info) as handle:
                    sha256, size = _sha256(handle)
                row = {
                    "file_name": PurePosixPath(member).name,
                    "source_record": AWAKEN_INPUTS_DOI,
                    "source_path": f"{archive.name}/{member}",
                    "phase": phase,
                    "sha256": sha256,
                    "size_bytes": size,
                    "format": fmt,
                    "table": table,
                    "duplicate_of": first_seen.setdefault(sha256, f"{archive.name}/{member}"),
                    "site": None, "header": None, "n_rows": None, "n_values": None,
                    "layout": None,
                }
                if row["duplicate_of"] == row["source_path"]:
                    row["duplicate_of"] = None
                notes = _notes(member, fmt, table)

                local = _unpacked(raw, phase, member)
                if fmt == "netCDF4":
                    if local is None:
                        raise FileNotFoundError(f"{member} of {archive.name} is not unpacked")
                    described = _netcdf(local)
                    position = _site_position_note(row["file_name"], described.pop("attrs"))
                    notes = described.pop("notes") + notes + ([position] if position else [])
                    row.update(described, site=_site_of(row["file_name"]))
                elif fmt == "CSV":
                    text = zf.read(info).decode("utf-8-sig")
                    lines = text.splitlines()
                    header = lines[0]
                    row.update(header=header, n_rows=len(lines) - 1,
                               n_values=(len(lines) - 1) * len(header.split(",")),
                               layout=", ".join(f"{k} -> {v}" for k, v in
                                                TURBINE_COLUMNS.items() if k in header))
                elif fmt == "GeoTIFF" and local is not None:
                    import rasterio

                    with rasterio.open(local) as src:
                        row.update(header=(f"driver={src.driver} dtype={src.dtypes[0]} "
                                           f"width={src.width} height={src.height} "
                                           f"crs={src.crs} transform={tuple(src.transform)}"
                                           f" nodata={src.nodata}"),
                                   n_values=src.width * src.height)
                elif fmt == "WPS geogrid binary" and PurePosixPath(member).name == "index":
                    row["header"] = re.sub(r"\s+\n", "\n", zf.read(info).decode()).strip()
                row["notes"] = "; ".join(notes) or None
                rows.append(row)

    frame = pd.DataFrame(rows)
    for column in ("n_rows", "n_values"):
        frame[column] = frame[column].astype("Int64")
    return frame
