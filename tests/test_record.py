"""The shape of the published record: which file goes where, and what survives the trip.

The record is two files: ``croissant.json``, which describes the benchmark inputs record's
archives and files where they are and carries the reference tables inline, and the derived
terrain. The observation tables are built from the inputs. The mistakes these tests guard
against are all silent: a source file routed to the wrong table, a variable dropped on the
way into a table, a null that comes back from the inline data as something else, a sidecar
that points at files the record does not hold.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from awaken_benchmark.build import croissant, observations, source_files

xr = pytest.importorskip("xarray")


# --------------------------------------------------------------------------------------
# Which table a source file goes to
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("member, table", [
    ("INPUTS/SCADA/KP_SCADA_phase2.nc", "archive.scada"),
    ("INPUTS/INFLOW_observations/Lidars/A1_profiling_lidar_10min.nc",
     "archive.lidar_profiles"),
    ("INPUTS/INFLOW_observations/Lidars/A1_scanning_lidar_10min_phase1.nc",
     "archive.lidar_profiles"),
    ("INPUTS/INFLOW_observations/Lidars/A2_profiling_lidar_2min.nc",
     "archive.lidar_profiles"),
    ("INPUTS/WAKE_observations/Lidars/H_profiling_lidar_20s.nc", "archive.lidar_profiles"),
    ("INPUTS/INFLOW_observations/Lidars/B_profiling_lidar_1s.nc", "archive.lidar_highrate"),
    ("INPUTS/WAKE_observations/Lidars/H_scanning_lidar_4s.nc", "archive.lidar_highrate"),
    ("INPUTS/WAKE_observations/Nacelle_lidars/E06_scanning_lidar_wakestats_20min.nc",
     "archive.nacelle_lidar"),
    ("INPUTS/INFLOW_observations/Sonic_anemometers/A1_sonic_phase1.nc", "archive.sonic"),
    ("INPUTS/WAKE_observations/Thermodynamic_profilers/GC_ASSIST.nc", "archive.assist"),
    ("INPUTS/INFLOW_observations/A1_air_density.nc", "archive.air_density"),
    ("INPUTS/Turbine_locations/KPAF_info_new.csv", "croissant:turbines"),
    ("INPUTS/USGS_terrain/USGS_13_n37w098_20181130.tif", "derived.terrain"),
    ("INPUTS/USGS_terrain/topo_srtm_1_3s/00001-02400.02401-04800", None),
    ("INPUTS/USGS_terrain/topo_srtm_1_3s/index", None),
    ("INPUTS/INFLOW_observations/Lidars/Read_netcdf_lidar.py", None),
])
def test_every_kind_of_source_file_has_one_destination(member, table):
    assert source_files.classify(member)[1] == table


def test_an_unknown_source_file_stops_the_build():
    """A file a future inputs version adds must not be skipped without anyone noticing."""
    with pytest.raises(ValueError, match="not a file the AWAKEN build knows"):
        source_files.classify("INPUTS/INFLOW_observations/Lidars/A1_microwave_radiometer.nc")


def test_classification_and_build_agree_on_the_high_rate_split():
    """Both read the cadence through one parser, so a file cannot be listed in one table
    and written to the other."""
    for name, high in [("A1_profiling_lidar_1s.nc", True), ("A1_scanning_lidar_4s.nc", True),
                       ("A1_scanning_lidar_10min_phase1.nc", False),
                       ("H_profiling_lidar_20s.nc", False)]:
        assert (observations._resolution(name) in observations.HIGH_RATE_RESOLUTIONS) is high


def test_macos_metadata_is_not_a_source_file():
    for member in ("__MACOSX/INPUTS/._KPAF_info_new.csv", "INPUTS/.DS_Store",
                   "INPUTS/Lidars/"):
        assert source_files._hidden(member)
    assert not source_files._hidden("INPUTS/Turbine_locations/KPAF_info_new.csv")


def test_classified_tables_are_record_sets_the_sidecar_describes():
    known = set(croissant.FILE_DESCRIPTIONS) | {
        f"croissant:{name}" for name in croissant.INLINE_DESCRIPTIONS}
    members = ["KP_SCADA_phase3.nc", "A1_profiling_lidar_1s.nc", "A1_sonic.nc",
               "B_ASSIST.nc", "A1_air_density.nc", "E06_scanning_lidar_farmwake_20min.nc",
               "A1_profiling_lidar_10min.nc", "KPAF_info_new.csv",
               "USGS_13_n37w098_20181130.tif"]
    for member in members:
        assert source_files.classify(member)[1] in known


# --------------------------------------------------------------------------------------
# The archive layer keeps every value
# --------------------------------------------------------------------------------------

def _lidar(**extra) -> xr.Dataset:
    time = pd.date_range("2023-08-24", periods=3, freq="10min")
    data = {"U": (("time", "height"), np.ones((3, 2)))}
    data.update({k: (("time", "height"), np.ones((3, 2))) for k in extra})
    return xr.Dataset(data, coords={"time": time, "height": [40, 80]})


def test_a_variable_the_build_does_not_know_stops_it():
    with pytest.raises(ValueError, match="CANONICAL"):
        observations._melt(_lidar(SNR=1), "A1_profiling_lidar_10min.nc", "A1")


def test_time_bounds_are_kept():
    """They are the evidence that the observations are centre-labelled."""
    time = pd.date_range("2023-08-24 00:05", periods=3, freq="10min")
    dataset = xr.Dataset(
        {"WS": (("time", "height"), np.ones((3, 2))),
         "time_start": ("time", time - pd.Timedelta("5min")),
         "time_end": ("time", time + pd.Timedelta("5min"))},
        coords={"time": time, "height": [40, 80]})
    frame = observations._melt(dataset, "A1_scanning_lidar_10min.nc", "A1")
    assert {"time_start", "time_end"} <= set(frame.columns)
    assert ((frame.time - frame.time_start) == pd.Timedelta("5min")).all()


def test_every_mapped_column_is_documented():
    """The sidecar refuses an undocumented column, so the build would stop - better here."""
    for column in set(observations.CANONICAL.values()):
        assert column in croissant.COLUMN_DESCRIPTIONS, column


# --------------------------------------------------------------------------------------
# Inline reference tables
# --------------------------------------------------------------------------------------

def test_inline_records_carry_nulls_as_null():
    frame = pd.DataFrame({
        "turbine": ["WT001", "WT087"],
        "latitude": [36.4, np.nan],               # a shut-down turbine has no position
        "turbine_number": pd.array([1, None], dtype="Int64"),
        "operating": [True, False],
    })
    records = croissant.frame_records("turbines", frame)
    assert records[1]["turbines/latitude"] is None
    assert records[1]["turbines/turbine_number"] is None
    assert records[0]["turbines/turbine_number"] == 1
    assert isinstance(records[0]["turbines/operating"], bool)
    back = pd.DataFrame(records).rename(columns=lambda c: c.split("/", 1)[-1])
    assert math.isnan(back.latitude[1]) and back.latitude[0] == 36.4


def test_references_point_at_inline_record_sets():
    for target in croissant.REFERENCES.values():
        assert target.split("/", 1)[0] in croissant.INLINE_DESCRIPTIONS


def test_a_reference_table_does_not_reference_itself():
    frame = pd.DataFrame({"turbine": ["WT001"], "farm": ["King Plains"]})
    own = croissant._fields(frame, "turbines")
    other = croissant._fields(frame, "archive.scada", "awaken.archive.scada.parquet")
    assert "references" not in own[0]
    assert other[0]["references"] == {"field": {"@id": "turbines/turbine"}}


def test_a_column_can_mean_something_narrower_in_one_record_set():
    """``notes`` are setup notes in submissions and corrections in source_files."""
    assert (croissant._describe("source_files", "notes")
            != croissant._describe("submissions", "notes"))


# --------------------------------------------------------------------------------------
# The sidecar describes the inputs record's files where they are
# --------------------------------------------------------------------------------------

def _sources() -> pd.DataFrame:
    base = dict(source_record="10.5281/zenodo.15623845", site=None, header=None,
                n_rows=None, n_values=None)
    rows = [
        dict(file_name="A1_sonic.nc", phase=2, sha256="a" * 64, size_bytes=10,
             format="netCDF4", table="archive.sonic", duplicate_of=None,
             layout="L -> obukhov_length_m, U -> wind_speed_ms", notes=None,
             source_path="Phase2_inputs.zip/INPUTS/INFLOW_observations/Sonic_anemometers/"
                         "A1_sonic.nc"),
        dict(file_name="A1_sonic.nc", phase=3, sha256="a" * 64, size_bytes=10,
             format="netCDF4", table="archive.sonic",
             duplicate_of="Phase2_inputs.zip/INPUTS/INFLOW_observations/"
                          "Sonic_anemometers/A1_sonic.nc",
             layout="L -> obukhov_length_m, U -> wind_speed_ms", notes=None,
             source_path="Phase3_inputs.zip/INPUTS/INFLOW_observations/Sonic_anemometers/"
                         "A1_sonic.nc"),
        dict(file_name="G_sonic.nc", phase=3, sha256="b" * 64, size_bytes=20,
             format="netCDF4", table="archive.sonic", duplicate_of=None,
             layout="L -> obukhov_length_m, WS -> wind_speed_ms",
             notes="time axis not monotonic",
             source_path="Phase3_inputs.zip/INPUTS/WAKE_observations/Sonic_anemometers/"
                         "G_sonic.nc"),
        dict(file_name="index", phase=3, sha256="c" * 64, size_bytes=5,
             format="WPS geogrid binary", table=None, duplicate_of=None, layout=None,
             notes="not used", source_path="Phase3_inputs.zip/INPUTS/USGS_terrain/"
                                           "topo_srtm_1_3s/index"),
    ]
    return pd.DataFrame([{**base, **row} for row in rows])


def _archives() -> list[dict]:
    return [{"name": name, "size_bytes": 1, "md5": "d" * 32, "sha256": "e" * 64}
            for name in ("Phase1_inputs.zip", "Phase2_inputs.zip", "Phase3_inputs.zip")]


@pytest.fixture
def sidecar(tmp_path) -> dict:
    import json

    sonic = pd.DataFrame({"time": pd.to_datetime(["2023-08-24"]), "site": ["A1"],
                          "obukhov_length_m": [50.0], "wind_speed_ms": [3.0],
                          "phase": [3], "height_m": [4.0], "source_file": ["A1_sonic.nc"]})
    terrain = pd.DataFrame({"latitude": [36.4], "longitude": [-97.4], "x_m": [0.0],
                            "y_m": [0.0], "elevation_m": [300.0]})
    terrain.to_parquet(tmp_path / "awaken.derived.terrain.parquet")
    sonic.to_parquet(tmp_path / "awaken.archive.sonic.parquet")   # a cache, not the record
    path = croissant.write_croissant(
        tmp_path, {"archive.sonic": sonic, "derived.terrain": terrain},
        {"sites": pd.DataFrame({"site": ["A1", "G"]}), "source_files": _sources()},
        _archives())
    return json.loads(path.read_text()) | {"_path": str(path)}


def test_the_record_is_the_sidecar_and_the_terrain():
    from awaken_benchmark import paths

    assert paths.RECORD_FILES == ("croissant.json", "awaken.derived.terrain.parquet")
    assert paths.MARKER == "awaken.derived.terrain.parquet"


def test_the_archives_are_described_on_the_inputs_record(sidecar):
    archives = [d for d in sidecar["distribution"] if d["encodingFormat"] == "application/zip"]
    assert [a["@id"] for a in archives] == ["Phase1_inputs.zip", "Phase2_inputs.zip",
                                            "Phase3_inputs.zip"]
    for archive in archives:
        assert archive["contentUrl"] == ("https://zenodo.org/records/15623845/files/"
                                         + archive["@id"])
        assert archive["md5"] and archive["sha256"]


def test_every_used_file_is_listed_inside_its_archive(sidecar):
    files = {d["@id"]: d for d in sidecar["distribution"]
             if d["@type"] == "cr:FileObject" and "containedIn" in d}
    assert len(files) == 3                                 # the WPS index is not used
    one = files["Phase3_inputs.zip/INPUTS/WAKE_observations/Sonic_anemometers/G_sonic.nc"]
    assert one["containedIn"] == {"@id": "Phase3_inputs.zip"}
    assert one["contentUrl"] == "INPUTS/WAKE_observations/Sonic_anemometers/G_sonic.nc"
    assert one["sha256"] == "b" * 64 and one["encodingFormat"] == "application/x-netcdf"


def test_an_observation_table_is_described_not_shipped(sidecar):
    shipped = [d["@id"] for d in sidecar["distribution"]
               if d.get("encodingFormat") == "application/x-parquet"]
    assert shipped == ["awaken.derived.terrain.parquet"]   # the sonic cache is not in it
    file_set = next(d for d in sidecar["distribution"] if d["@id"] == "archive.sonic.files")
    assert file_set["containedIn"] == [{"@id": "Phase2_inputs.zip"},
                                       {"@id": "Phase3_inputs.zip"}]
    assert len(file_set["includes"]) == 2
    fields = {f["name"].split("/", 1)[1]: f for f in
              next(r for r in sidecar["recordSet"] if r["@id"] == "archive.sonic")["field"]}
    assert all(f["source"]["fileSet"] == {"@id": "archive.sonic.files"}
               for f in fields.values())
    # L feeds the Obukhov length in every file; wind speed is U in one and WS in another
    assert fields["obukhov_length_m"]["source"]["extract"] == {"column": "L"}
    assert "extract" not in fields["wind_speed_ms"]["source"]
    assert fields["time"]["source"]["extract"] == {"column": "time"}


def test_source_files_travel_inline(sidecar):
    entry = next(r for r in sidecar["recordSet"] if r["@id"] == "source_files")
    assert len(entry["data"]) == 4


def test_one_creator(sidecar):
    assert [c["familyName"] for c in sidecar["creator"]] == ["Marykovskiy"]
    assert sidecar["citeAs"].startswith("Marykovskiy, Y. (2026).")
    assert sidecar["url"] == "https://doi.org/10.5281/zenodo.24574380"


def test_the_sidecar_is_valid_croissant(sidecar):
    mlcroissant = pytest.importorskip("mlcroissant")
    mlcroissant.Dataset(jsonld=sidecar["_path"])          # raises on a validation error
