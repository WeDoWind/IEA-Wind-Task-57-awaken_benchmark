"""Locate the AWAKEN data, wherever this code happens to be running.

Two Zenodo records are involved, and the code reads both:

* **This benchmark's record**, :data:`ZENODO_DOI` - ``croissant.json``, which describes
  every file of the benchmark inputs and carries the small reference tables inline, and
  the derived terrain table. :func:`data_dir` finds it.
* **The benchmark inputs**, :data:`AWAKEN_INPUTS_DOI` - the 52 netCDF observation files,
  in three phase archives. The observation tables are built from them on first use, file
  by file, into :func:`cache_dir` (see :mod:`awaken_benchmark.build.inputs`).

:func:`data_dir` tries, in this order:

1. **Explicit** - ``$AWAKEN_DATA_DIR`` points at the directory.
2. **Renku** - a Zenodo data connector mounted as a sibling folder of the repository.
   RenkuLab names the mount after the record title plus its DOI, so we do not match on
   the name: any directory under ``$HOME`` or beside the repository that holds
   :data:`MARKER` is accepted.
3. **Local** - ``<repo>/data/``, filled by :func:`download_derived_dataset` or built by
   ``scripts/build_awaken.py`` from the benchmark inputs.

Each record is identified by one of its version records: the Zenodo API lists a record's
versions by version id, not by concept id.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

__all__ = [
    "MARKER",
    "RECORD_FILES",
    "cache_dir",
    "data_dir",
    "download_derived_dataset",
    "download_raw_inputs",
    "find_data_dir",
    "find_input_archive",
    "raw_dir",
    "repo_root",
]

#: The file that must exist for a directory to count as the data directory: the one
#: table this benchmark's record holds.
MARKER = "awaken.derived.terrain.parquet"
#: Everything this benchmark's record holds.
RECORD_FILES: tuple[str, ...] = ("croissant.json", MARKER)

#: This benchmark's record, version 1.0.0, published 1 December 2026.
ZENODO_RECORD_ID = "24574380"
ZENODO_DOI = f"10.5281/zenodo.{ZENODO_RECORD_ID}"
#: The concept DOI resolves to the newest version and is the one to give a RenkuLab data
#: connector ("Cite all versions" on the record).
ZENODO_CONCEPT_DOI: str | None = "10.5281/zenodo.24574379"

#: The benchmark inputs: the observation files the tables are built from. Pinned to the
#: version the build was verified against: 10.5281/zenodo.15623845, concept
#: 10.5281/zenodo.15623844, CC-BY-4.0.
AWAKEN_INPUTS_RECORD_ID = "15623845"
AWAKEN_INPUTS_DOI = f"10.5281/zenodo.{AWAKEN_INPUTS_RECORD_ID}"
AWAKEN_INPUT_ZIPS: tuple[str, ...] = (
    "Phase1_inputs.zip",
    "Phase2_inputs.zip",
    "Phase3_inputs.zip",
)


def repo_root() -> Path:
    """Repository root, derived from this file's location."""
    return Path(__file__).resolve().parents[2]


def _candidate_roots() -> Iterator[Path]:
    root = repo_root()
    yield root / "data"
    for base in (Path.home(), root.parent, Path("/home/jovyan/work"), Path.cwd()):
        if not base.is_dir():
            continue
        yield base
        try:
            yield from (p for p in base.iterdir() if p.is_dir())
        except PermissionError:  # pragma: no cover - unreadable mount
            continue


def _find(name: str) -> Path | None:
    """The first candidate directory holding ``name``, or one level below it."""
    for candidate in _candidate_roots():
        if (candidate / name).is_file():
            return candidate.resolve()
        # RenkuLab data connectors mount the record contents one level down.
        nested = candidate / "data"
        if (nested / name).is_file():
            return nested.resolve()
    return None


def find_data_dir() -> Path | None:
    """Return the first directory that holds this benchmark's record, or ``None``."""
    env = os.environ.get("AWAKEN_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    return _find(MARKER)


def data_dir(download: bool = False) -> Path:
    """Directory holding this benchmark's record: ``croissant.json`` and the terrain.

    Parameters
    ----------
    download:
        When the record cannot be found locally, fetch the newest published version from
        Zenodo into ``<repo>/data/`` (2.6 MB) instead of raising.
    """
    found = find_data_dir()
    if found is not None:
        return found
    if download:
        return download_derived_dataset()
    raise FileNotFoundError(
        f"Could not locate the AWAKEN record ({MARKER}).\n"
        "  * On RenkuLab: add the Zenodo data connector for "
        f"{ZENODO_CONCEPT_DOI or ZENODO_DOI} to the session.\n"
        "  * Locally: awaken_benchmark.paths.data_dir(download=True), from Zenodo; or\n"
        "    python scripts/build_awaken.py --download, from the benchmark inputs\n"
        "  * Or set $AWAKEN_DATA_DIR to the directory holding it."
    )


def cache_dir() -> Path:
    """Where the observation tables are built and kept: ``$AWAKEN_CACHE_DIR`` or
    ``<repo>/data``. It must be writable; a data connector's mount need not be."""
    env = os.environ.get("AWAKEN_CACHE_DIR")
    path = Path(env).expanduser() if env else repo_root() / "data"
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()


def raw_dir() -> Path:
    """Where the benchmark inputs' files are unpacked, ``<cache>/raw``."""
    return cache_dir() / "raw"


def find_input_archive(name: str) -> Path | None:
    """A local copy of one of the three phase archives, if there is one.

    In :func:`raw_dir`, or wherever a data connector for the benchmark inputs mounted it.
    Without one, :mod:`awaken_benchmark.build.inputs` fetches single files from Zenodo.
    """
    local = raw_dir() / name
    if local.is_file():
        return local
    found = _find(name)
    return found / name if found is not None else None


def _newest_record_with(filename: str, record_id: str) -> dict:
    """Newest published version of a Zenodo record that contains ``filename``."""
    import json
    import urllib.request

    api = f"https://zenodo.org/api/records/{record_id}/versions?size=25"
    with urllib.request.urlopen(api, timeout=60) as response:
        versions = json.load(response)["hits"]["hits"]
    for record in sorted(versions, key=lambda record: record["created"], reverse=True):
        if any(entry["key"] == filename for entry in record["files"]):
            return record
    raise FileNotFoundError(f"no version of Zenodo record {record_id} contains {filename}")


def download_derived_dataset(dest: Path | None = None, quiet: bool = False) -> Path:
    """Download this benchmark's record from Zenodo into ``dest`` (2.6 MB)."""
    import urllib.request

    dest = Path(dest) if dest is not None else repo_root() / "data"
    dest.mkdir(parents=True, exist_ok=True)

    for entry in _newest_record_with(MARKER, ZENODO_RECORD_ID)["files"]:
        target = dest / entry["key"]
        if target.is_file() and target.stat().st_size == entry["size"]:
            continue
        if not quiet:
            print(f"downloading {entry['key']} ({entry['size'] / 1e6:.1f} MB)")
        urllib.request.urlretrieve(entry["links"]["self"], target)
    return dest.resolve()


def download_raw_inputs(dest: Path | None = None, quiet: bool = False) -> Path:
    """Download the three benchmark input archives from Zenodo whole (~2.3 GB).

    Only the build of this benchmark's record needs them: it lists every file of every
    archive. Reading the observations does not - it fetches the files it needs singly.
    """
    import urllib.request

    dest = Path(dest) if dest is not None else raw_dir()
    dest.mkdir(parents=True, exist_ok=True)
    base = f"https://zenodo.org/api/records/{AWAKEN_INPUTS_RECORD_ID}/files"
    for name in AWAKEN_INPUT_ZIPS:
        target = dest / name
        if target.is_file() and target.stat().st_size > 0:
            continue
        if not quiet:
            print(f"downloading {name} from {AWAKEN_INPUTS_DOI}")
        urllib.request.urlretrieve(f"{base}/{name}/content", target)
    return dest.resolve()
