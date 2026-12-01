"""Build this benchmark's record, and every table, from the benchmark inputs.

    python scripts/build_awaken.py --download          # fetch the archives first
    python scripts/build_awaken.py --raw data/raw --out data

Unpacks whatever is missing (optionally downloading the ~2.3 GB of phase archives from
Zenodo first) and writes, into ``--out``:

* **the record** - ``croissant.json``, which describes the archives and every file in
  them, the columns of every table, and carries the reference tables and
  ``source_files`` inline; and ``awaken.derived.terrain.parquet``. These two files are
  what is published (10.5281/zenodo.24574380);
* **the observation tables**, ``awaken.archive.*.parquet`` - the same tables
  :mod:`~awaken_benchmark.build.inputs` builds on first use. They are not published:
  the inputs record already holds their values.

Only this step needs the whole archives, because the sidecar lists every file in them.
The notebooks never parse raw data; reading a table builds it once, from its own files.
"""

from __future__ import annotations

import argparse
import warnings
import zipfile
from pathlib import Path

import pandas as pd

from ..paths import AWAKEN_INPUT_ZIPS, RECORD_FILES, repo_root
from ..registry import participants, submissions
from . import observations, source_files, terrain
from .croissant import FILE_DESCRIPTIONS, file_name, write_croissant
from .inputs import PARQUET_OPTIONS


def unpack(raw: Path, quiet: bool = False) -> Path:
    """Extract the observation, SCADA, turbine and terrain files from the phase zips.

    The WPS binary terrain directory (25 files of 23 MB each, in every archive) is
    skipped: it is a WRF preprocessing convenience, not data any figure uses.
    """
    raw = Path(raw)
    wanted = ("INPUTS/INFLOW_observations/", "INPUTS/WAKE_observations/",
              "INPUTS/SCADA/", "INPUTS/Turbine_locations/")
    for phase, name in enumerate(AWAKEN_INPUT_ZIPS, start=1):
        archive = raw / name
        if not archive.is_file():
            continue
        target = raw / f"phase{phase}"
        with zipfile.ZipFile(archive) as zf:
            members = [
                m for m in zf.namelist()
                if m.startswith(wanted) and not m.startswith("__MACOSX")
                and not m.endswith((".DS_Store", "/"))
            ]
            if phase == 1:  # the raster is identical in all three archives
                members += [m for m in zf.namelist()
                            if m.endswith(".tif") and not m.startswith("__MACOSX")]
            for member in members:
                destination = target / member
                if destination.is_file():
                    continue
                if not quiet:
                    print(f"  extracting {member}")
                destination.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member) as source, open(destination, "wb") as handle:
                    handle.write(source.read())
    # The raster is used from wherever it landed.
    return raw


def build(raw: Path, out: Path, quiet: bool = False,
          skip_terrain: bool = False) -> dict[str, pd.DataFrame]:
    """Build every table and write it to ``out``; return them by record set."""
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)

    def say(message: str) -> None:
        if not quiet:
            print(message)

    tables: dict[str, pd.DataFrame] = {}

    say("source files (checksums of the three archives and of every file in them)")
    sources = source_files.build_source_files(raw)
    archives = source_files.archive_checksums(raw)

    say("reference tables")
    turbines = observations.build_turbines(raw)
    sites = observations.build_sites(raw)

    if not skip_terrain:
        say("terrain (clipping and coarsening the 435 MB USGS raster)")
        tables["derived.terrain"] = terrain.build_terrain(raw, turbines, sites)
        turbines["elevation_m"] = terrain.sample_turbine_elevations(raw, turbines)
    else:
        turbines["elevation_m"] = float("nan")

    inline = {
        "turbines": turbines,
        "sites": sites,
        "participants": participants(),
        "submissions": submissions(),
        "source_files": sources,
    }

    say("SCADA")
    tables["archive.scada"] = observations.build_scada(raw)
    say("lidar profiles")
    tables["archive.lidar_profiles"] = observations.build_lidar_profiles(raw)
    say("lidar profiles (1 s / 4 s streams)")
    tables["archive.lidar_highrate"] = observations.build_lidar_profiles(
        raw, high_rate=True
    )
    say("sonic anemometers")
    tables["archive.sonic"] = observations.build_sonic(raw)
    say("thermodynamic profilers")
    tables["archive.assist"] = observations.build_assist(raw)
    say("air density")
    tables["archive.air_density"] = observations.build_air_density(raw)
    say("nacelle lidar")
    tables["archive.nacelle_lidar"] = observations.build_nacelle_lidar(raw)

    unknown = set(tables) - set(FILE_DESCRIPTIONS)
    if unknown:
        raise KeyError(f"no croissant.FILE_DESCRIPTIONS entry for {sorted(unknown)}")
    written = []
    for record_set, frame in tables.items():
        if frame is None or frame.empty:
            continue
        path = out / file_name(record_set)
        frame.to_parquet(path, index=False, **PARQUET_OPTIONS)
        written.append(path.name)
        say(f"  wrote {path.name}  ({len(frame):,} rows, "
            f"{path.stat().st_size / 1e6:.1f} MB)")
    _warn_stale(out, written)

    say("croissant.json")
    write_croissant(out, tables, inline, archives)
    say(f"\nThe record is {' and '.join(RECORD_FILES)} in {out}; the observation "
        "tables beside them are built from the inputs record and are not published.")
    return {**tables, **inline}


def _warn_stale(out: Path, written: list[str]) -> None:
    """Name any table in ``out`` this build did not write - it would be published too."""
    stale = sorted(p.name for p in out.glob("awaken.*")
                   if p.name not in written and p.name != "awaken.modelled_power.parquet"
                   and not p.name.endswith(".part"))
    if stale:
        warnings.warn(f"{out} holds tables this build did not write: {stale}. "
                      "They are not part of this version; remove them.", stacklevel=2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, default=repo_root() / "data" / "raw",
                        help="directory holding the three Phase*_inputs.zip archives; "
                             "they are unpacked beside themselves")
    parser.add_argument("--out", type=Path, default=repo_root() / "data",
                        help="where to write the tables and croissant.json")
    parser.add_argument("--download", action="store_true",
                        help="fetch the phase archives from Zenodo first (~2.3 GB)")
    parser.add_argument("--skip-terrain", action="store_true",
                        help="skip the terrain step (it needs rasterio and the 435 MB "
                             "raster)")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.download:
        from ..paths import download_raw_inputs

        download_raw_inputs(args.raw, quiet=args.quiet)
    unpack(args.raw, quiet=args.quiet)
    build(args.raw, args.out, quiet=args.quiet, skip_terrain=args.skip_terrain)
    if not args.quiet:
        print("Modelled results are not included: the participants' submissions are "
              "not available.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
