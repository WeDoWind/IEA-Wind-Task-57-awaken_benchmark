"""The observation tables are built from the benchmark inputs record, file by file.

``build.inputs`` reads single files out of the remote phase archives with HTTP range
requests, and checks each against the SHA-256 the sidecar lists. These tests serve a local
zip through the same range interface, so they need no network: what they guard against is a
file read from the wrong offset, a corrupted or substituted file used anyway, and a table
built twice or from the wrong files.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from awaken_benchmark.build import inputs

xr = pytest.importorskip("xarray")
pytest.importorskip("netCDF4")

MEMBER = "INPUTS/INFLOW_observations/Sonic_anemometers/A1_sonic.nc"


def _sonic_bytes(tmp_path: Path) -> bytes:
    time = pd.date_range("2023-08-24", periods=4, freq="30min")
    dataset = xr.Dataset({"L": ("time", np.array([50.0, -20.0, 1e4, 80.0]))},
                         coords={"time": time})
    path = tmp_path / "A1_sonic.nc"
    dataset.to_netcdf(path)
    return path.read_bytes()


def _zip(tmp_path: Path, name: str, members: dict[str, bytes]) -> Path:
    path = tmp_path / name
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("INPUTS/README.txt", b"stored", compress_type=zipfile.ZIP_STORED)
        for member, data in members.items():
            archive.writestr(member, data, compress_type=zipfile.ZIP_DEFLATED)
    return path


def _serve(monkeypatch, archives: dict[str, Path]) -> list[tuple[int, int]]:
    """Answer range requests for ``archive_url(name)`` from local files; log the ranges."""
    by_url = {inputs.archive_url(name): path.read_bytes() for name, path in archives.items()}
    requests = []

    def open_range(url, start, end):
        data = by_url[url]
        requests.append((start, end))
        return io.BytesIO(data[start:end + 1]), len(data)

    monkeypatch.setattr(inputs, "_open_range", open_range)
    inputs._remote_index.cache_clear()
    return requests


def _no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("went to the network")
    monkeypatch.setattr(inputs, "_open_range", refuse)


def _row(phase: int, data: bytes, duplicate_of: str | None = None) -> dict:
    return {"source_path": f"Phase{phase}_inputs.zip/{MEMBER}",
            "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data),
            "duplicate_of": duplicate_of, "table": "archive.sonic"}


# --------------------------------------------------------------------------------------
# One file out of a remote archive
# --------------------------------------------------------------------------------------

def test_one_file_is_read_out_of_a_remote_archive(tmp_path, monkeypatch):
    data = _sonic_bytes(tmp_path)
    archive = _zip(tmp_path, "Phase3_inputs.zip", {MEMBER: data, "INPUTS/big.bin": b"x" * 10**6})
    requests = _serve(monkeypatch, {"Phase3_inputs.zip": archive})

    target = inputs.fetch_member("Phase3_inputs.zip", MEMBER, tmp_path / "out" / "A1_sonic.nc",
                                 hashlib.sha256(data).hexdigest())
    assert target.read_bytes() == data
    # the directory, the header, the file - never the 1 MB neighbour
    assert sum(end - start + 1 for start, end in requests) < len(data) + 70_000


def test_a_file_that_is_not_the_published_one_is_refused(tmp_path, monkeypatch):
    data = _sonic_bytes(tmp_path)
    archive = _zip(tmp_path, "Phase3_inputs.zip", {MEMBER: data})
    _serve(monkeypatch, {"Phase3_inputs.zip": archive})
    target = tmp_path / "out" / "A1_sonic.nc"
    with pytest.raises(ValueError, match="SHA-256"):
        inputs.fetch_member("Phase3_inputs.zip", MEMBER, target, "0" * 64)
    assert not target.exists() and not list(target.parent.glob("*.part"))


# --------------------------------------------------------------------------------------
# Where a file comes from
# --------------------------------------------------------------------------------------

def test_a_local_archive_is_used_before_zenodo(tmp_path, monkeypatch):
    data = _sonic_bytes(tmp_path)
    archive = _zip(tmp_path, "Phase3_inputs.zip", {MEMBER: data})
    monkeypatch.setattr(inputs, "find_input_archive",
                        lambda name: archive if name == "Phase3_inputs.zip" else None)
    _no_network(monkeypatch)
    [path] = inputs.ensure_files(pd.DataFrame([_row(3, data)]), tmp_path / "raw")
    assert path == tmp_path / "raw" / "phase3" / MEMBER and path.read_bytes() == data


def test_a_repeated_file_is_fetched_once(tmp_path, monkeypatch):
    data = _sonic_bytes(tmp_path)
    archive = _zip(tmp_path, "Phase2_inputs.zip", {MEMBER: data})
    requests = _serve(monkeypatch, {"Phase2_inputs.zip": archive})
    monkeypatch.setattr(inputs, "find_input_archive", lambda name: None)
    rows = pd.DataFrame([_row(3, data, duplicate_of=f"Phase2_inputs.zip/{MEMBER}"),
                         _row(2, data)])
    paths = inputs.ensure_files(rows, tmp_path / "raw", quiet=True)
    assert [p.read_bytes() for p in paths] == [data, data]
    compressed = zipfile.ZipFile(archive).getinfo(MEMBER).compress_size
    file_requests = [r for r in requests if r[1] - r[0] + 1 == compressed]
    assert len(file_requests) == 1                       # Phase 3 copied Phase 2's file


def test_a_file_already_here_is_checked_not_trusted(tmp_path, monkeypatch):
    data = _sonic_bytes(tmp_path)
    archive = _zip(tmp_path, "Phase3_inputs.zip", {MEMBER: data})
    monkeypatch.setattr(inputs, "find_input_archive", lambda name: archive)
    stale = tmp_path / "raw" / "phase3" / MEMBER
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b"an older or truncated copy")
    [path] = inputs.ensure_files(pd.DataFrame([_row(3, data)]), tmp_path / "raw")
    assert path.read_bytes() == data


# --------------------------------------------------------------------------------------
# A table, built on first use
# --------------------------------------------------------------------------------------

def test_a_table_is_built_from_its_files(tmp_path, monkeypatch):
    data = _sonic_bytes(tmp_path)
    archive = _zip(tmp_path, "Phase3_inputs.zip", {MEMBER: data})
    monkeypatch.setattr(inputs, "find_input_archive", lambda name: archive)
    path = inputs.materialise("archive.sonic", pd.DataFrame([_row(3, data)]),
                              tmp_path / "cache", quiet=True)
    table = pd.read_parquet(path)
    assert path.name == "awaken.archive.sonic.parquet"
    assert table.obukhov_length_m.tolist() == [50.0, -20.0, 1e4, 80.0]
    assert set(table.phase) == {3} and set(table.height_m) == {4.0}


def test_reading_a_table_builds_it_once(tmp_path, monkeypatch):
    """The record holds the sidecar and the terrain; the sonic table is built on first read
    into the cache, and read from there afterwards."""
    from awaken_benchmark import data as data_module

    data = _sonic_bytes(tmp_path)
    archive = _zip(tmp_path, "Phase3_inputs.zip", {MEMBER: data})
    record, cache = tmp_path / "record", tmp_path / "cache"
    record.mkdir()
    pd.DataFrame({"elevation_m": [300.0]}).to_parquet(record / "awaken.derived.terrain.parquet")
    row = {f"source_files/{k}": v for k, v in _row(3, data).items()}
    (record / "croissant.json").write_text(json.dumps({"recordSet": [
        {"@id": "source_files", "data": [row]}]}))
    monkeypatch.setenv("AWAKEN_DATA_DIR", str(record))
    monkeypatch.setenv("AWAKEN_CACHE_DIR", str(cache))
    monkeypatch.setattr(inputs, "find_input_archive", lambda name: archive)
    for cached in (data_module._read, data_module._croissant, data_module._inline):
        cached.cache_clear()
    try:
        first = data_module.sonic()
        assert (cache / "awaken.archive.sonic.parquet").is_file()
        assert not (record / "awaken.archive.sonic.parquet").exists()
        data_module._read.cache_clear()
        _no_network(monkeypatch)
        monkeypatch.setattr(inputs, "find_input_archive", lambda name: None)
        assert data_module.sonic().equals(first)        # read back, not rebuilt
    finally:
        for cached in (data_module._read, data_module._croissant, data_module._inline):
            cached.cache_clear()
