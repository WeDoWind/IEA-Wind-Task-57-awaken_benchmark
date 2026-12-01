"""The benchmark inputs record, file by file: where the observation tables come from.

The observations are not in this benchmark's record. They are the 52 netCDF files of the
benchmark inputs, 10.5281/zenodo.15623845, and each table is built from its own files on
first use (:func:`materialise`) into the cache directory - the same tables, by the same
code, as ``scripts/build_awaken.py`` builds.

Each file is taken from the first of these that has it:

1. **already unpacked** under ``<cache>/raw/phase<N>/``, by an earlier build or fetch;
2. **the same file of another phase**, when the archives repeat it (``duplicate_of``);
3. **a local copy of its phase archive** (:func:`awaken_benchmark.paths.find_input_archive`):
   a download, or a RenkuLab data connector for the inputs record;
4. **Zenodo**: the file alone, read out of its archive with HTTP range requests, which
   Zenodo serves. A table then costs its own files - 9 MB for everything but the 1 s and
   4 s lidar streams - not the 2.3 GB of the three archives.

Every file is checked against the SHA-256 that ``croissant.json`` lists for it
(``source_files``) before it is used, so a table is never built from a file that is not
the published one.
"""

from __future__ import annotations

import hashlib
import io
import os
import shutil
import struct
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections.abc import Callable
from functools import cache
from pathlib import Path

import pandas as pd

from ..paths import AWAKEN_INPUT_ZIPS, AWAKEN_INPUTS_RECORD_ID, find_input_archive

__all__ = [
    "BUILDERS",
    "PARQUET_OPTIONS",
    "archive_url",
    "ensure_files",
    "fetch_member",
    "materialise",
]

#: As in the OC6 Phase III record.
PARQUET_OPTIONS = {"compression": "zstd", "compression_level": 9}

#: A generic client name; Zenodo asks automated clients to identify themselves.
USER_AGENT = "awaken-benchmark (https://github.com/WeDoWind/IEA-Wind-Task-57-awaken_benchmark)"

RETRIES = 3
CHUNK = 1 << 20
#: Positions of the name and extra-field lengths in a zip local file header
#: (zipfile.structFileHeader).
_NAME_LENGTH, _EXTRA_LENGTH = 10, 11


def _builders() -> dict[str, Callable[[Path], pd.DataFrame]]:
    from . import observations as obs

    return {
        "archive.scada": obs.build_scada,
        "archive.lidar_profiles": obs.build_lidar_profiles,
        "archive.lidar_highrate": lambda raw: obs.build_lidar_profiles(raw, high_rate=True),
        "archive.sonic": obs.build_sonic,
        "archive.assist": obs.build_assist,
        "archive.air_density": obs.build_air_density,
        "archive.nacelle_lidar": obs.build_nacelle_lidar,
    }


#: The observation tables, by record set: each is built from the files that
#: ``source_files`` assigns to it.
BUILDERS: tuple[str, ...] = (
    "archive.scada", "archive.lidar_profiles", "archive.lidar_highrate", "archive.sonic",
    "archive.assist", "archive.air_density", "archive.nacelle_lidar",
)


def archive_url(name: str) -> str:
    """The content URL of one phase archive of the inputs record."""
    return f"https://zenodo.org/api/records/{AWAKEN_INPUTS_RECORD_ID}/files/{name}/content"


# --------------------------------------------------------------------------------------
# Reading one file out of a remote archive
# --------------------------------------------------------------------------------------

def _open_range(url: str, start: int, end: int) -> tuple[io.IOBase, int]:
    """Bytes ``start``..``end`` (inclusive) of ``url``, and the size of the whole file."""
    request = urllib.request.Request(
        url, headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT})
    response = urllib.request.urlopen(request, timeout=120)
    if response.status != 206:
        response.close()
        raise OSError(f"{url} does not serve byte ranges (HTTP {response.status})")
    total = response.headers.get("Content-Range", "").rsplit("/", 1)[-1]
    return response, int(total)


def _retry(action: Callable[[], object]) -> object:
    for attempt in range(1, RETRIES + 1):
        try:
            return action()
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as error:
            if attempt == RETRIES or isinstance(error, urllib.error.HTTPError) and \
                    error.code < 500:
                raise
            time.sleep(2 * attempt)
    raise AssertionError("unreachable")


def _read_range(url: str, start: int, end: int) -> bytes:
    def action() -> bytes:
        stream, _ = _open_range(url, start, end)
        with stream:
            data = stream.read()
        if len(data) != end - start + 1:
            raise OSError(f"{url}: asked for {end - start + 1} bytes, got {len(data)}")
        return data
    return _retry(action)


class _RemoteFile(io.RawIOBase):
    """A read-only, seekable view of a remote file, for :class:`zipfile.ZipFile`.

    Only the archive's directory is read through it - a few small requests at the end of
    the file. The files themselves are fetched in one request each (:func:`fetch_member`).
    """

    def __init__(self, url: str):
        self.url, self.position = url, 0
        stream, self.size = _retry(lambda: _open_range(url, 0, 0))
        stream.close()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = max(0, base + offset)
        return self.position

    def readinto(self, buffer) -> int:
        if self.position >= self.size or len(buffer) == 0:
            return 0
        end = min(self.position + len(buffer), self.size) - 1
        data = _read_range(self.url, self.position, end)
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


@cache
def _remote_index(name: str) -> dict[str, zipfile.ZipInfo]:
    """The directory of one remote phase archive: member path -> its zip entry."""
    with zipfile.ZipFile(_RemoteFile(archive_url(name))) as archive:
        return {info.filename: info for info in archive.infolist()}


def fetch_member(name: str, member: str, target: Path, sha256: str | None = None) -> Path:
    """Fetch one file of the phase archive ``name`` from Zenodo into ``target``.

    Two requests: the file's local header, then its compressed bytes, which are inflated
    on the way to disk. The CRC and size the archive records, and ``sha256`` when given,
    are checked before the file is moved into place.
    """
    info = _remote_index(name)[member]
    url = archive_url(name)
    header = _read_range(url, info.header_offset,
                         info.header_offset + zipfile.sizeFileHeader - 1)
    fields = struct.unpack(zipfile.structFileHeader, header)
    if fields[0] != zipfile.stringFileHeader:
        raise ValueError(f"{name}/{member}: no local file header at {info.header_offset}")
    start = (info.header_offset + zipfile.sizeFileHeader
             + fields[_NAME_LENGTH] + fields[_EXTRA_LENGTH])
    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
        raise ValueError(f"{name}/{member}: compression {info.compress_type} not supported")

    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")

    def action() -> None:
        inflate = (zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED
                   else None)
        crc, size, digest = 0, 0, hashlib.sha256()
        stream, _ = _open_range(url, start, start + info.compress_size - 1)
        with stream, open(partial, "wb") as out:
            for chunk in iter(lambda: stream.read(CHUNK), b""):
                data = inflate.decompress(chunk) if inflate else chunk
                out.write(data)
                crc, size = zlib.crc32(data, crc), size + len(data)
                digest.update(data)
            if inflate:
                tail = inflate.flush()
                out.write(tail)
                crc, size = zlib.crc32(tail, crc), size + len(tail)
                digest.update(tail)
        if crc != info.CRC or size != info.file_size:
            raise OSError(f"{name}/{member}: CRC or size does not match the archive")
        if sha256 is not None and digest.hexdigest() != sha256:
            raise ValueError(f"{name}/{member}: SHA-256 {digest.hexdigest()} is not the "
                             f"published {sha256}")

    try:
        _retry(action)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    partial.replace(target)
    return target


# --------------------------------------------------------------------------------------
# Making sure a table's files are here
# --------------------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split(source_path: str) -> tuple[str, str, int]:
    """``"Phase2_inputs.zip/INPUTS/SCADA/KP_SCADA_phase2.nc"`` -> archive, member, phase."""
    name, member = source_path.split("/", 1)
    return name, member, AWAKEN_INPUT_ZIPS.index(name) + 1


def _unpacked(raw: Path, source_path: str) -> Path:
    _, member, phase = _split(source_path)
    return Path(raw) / f"phase{phase}" / member


def _extract(archive: Path, member: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    with zipfile.ZipFile(archive) as zf, zf.open(member) as source, \
            open(partial, "wb") as out:
        shutil.copyfileobj(source, out, CHUNK)
    partial.replace(target)


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def ensure_files(sources: pd.DataFrame, raw: Path, quiet: bool = False) -> list[Path]:
    """Make every file listed in ``sources`` present under ``raw``, verified.

    ``sources`` holds rows of ``source_files``: ``source_path``, ``sha256``,
    ``size_bytes`` and ``duplicate_of``.
    """
    raw = Path(raw)
    done: list[Path] = []
    rows = sorted(sources.to_dict(orient="records"),
                  key=lambda row: (row.get("duplicate_of") is not None
                                   and not pd.isna(row.get("duplicate_of")),
                                   row["source_path"]))
    for row in rows:
        target = _unpacked(raw, row["source_path"])
        if target.is_file() and _sha256(target) == row["sha256"]:
            done.append(target)
            continue
        target.unlink(missing_ok=True)
        name, member, _ = _split(row["source_path"])
        duplicate = row.get("duplicate_of")
        original = (None if duplicate is None or pd.isna(duplicate)
                    else _unpacked(raw, duplicate))
        archive = find_input_archive(name)
        if original is not None and original.is_file():
            _copy(original, target)
        elif archive is not None:
            _extract(archive, member, target)
        else:
            if not quiet:
                print(f"  fetching {member.rsplit('/', 1)[-1]} from {name} "
                      f"({row['size_bytes'] / 1e6:.1f} MB unpacked)")
            fetch_member(name, member, target, row["sha256"])
        if _sha256(target) != row["sha256"]:
            target.unlink(missing_ok=True)
            raise ValueError(f"{row['source_path']}: not the published file (SHA-256)")
        done.append(target)
    return done


def materialise(record_set: str, sources: pd.DataFrame, out_dir: Path,
                raw: Path | None = None, quiet: bool = False) -> Path:
    """Build one observation table from its files and write it to ``out_dir``.

    ``sources`` are the ``source_files`` rows of ``record_set``. Returns the Parquet
    file, ``awaken.<record set>.parquet``, which later reads use directly.
    """
    if record_set not in BUILDERS:
        raise KeyError(f"{record_set!r} is not an observation table; one of {BUILDERS}")
    if sources.empty:
        raise ValueError(f"source_files lists no files for {record_set}")
    out_dir = Path(out_dir)
    raw = Path(raw) if raw is not None else out_dir / "raw"
    if not quiet:
        print(f"building {record_set} from {len(sources)} files of "
              f"10.5281/zenodo.{AWAKEN_INPUTS_RECORD_ID} (once; kept in {out_dir})")
    ensure_files(sources, raw, quiet=quiet)
    frame = _builders()[record_set](raw)
    target = out_dir / f"awaken.{record_set}.parquet"
    partial = target.with_name(target.name + ".part")
    frame.to_parquet(partial, index=False, **PARQUET_OPTIONS)
    partial.replace(target)
    return target
