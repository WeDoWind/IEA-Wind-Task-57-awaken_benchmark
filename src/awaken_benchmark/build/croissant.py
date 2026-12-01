"""Emit the mlcroissant (Croissant 1.0) JSON-LD sidecar: the whole benchmark, described.

This benchmark's record holds two files, this sidecar and the derived terrain table. The
observations stay where they were published - the three phase archives of the benchmark
inputs record, 10.5281/zenodo.15623845 - and the sidecar describes them there:

* the three archives, with the size, MD5 and SHA-256 of each, and every file used from
  them with its own SHA-256, ``containedIn`` its archive;
* one file set per observation table, and a record set for that table: the name, type,
  unit and meaning of every column and, where one variable name feeds a column in every
  file, which;
* the small reference tables inline, as in the OC6 Phase III record
  (10.5281/zenodo.23593301), and ``source_files``: every file of every archive, where its
  values go and every correction applied.

mlcroissant loads the inline record sets and the terrain table. It does not read netCDF, so
the observation record sets describe the tables rather than load them; the companion code
builds them (:mod:`awaken_benchmark.build.inputs`).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import semantics

__all__ = [
    "COLUMN_DESCRIPTIONS",
    "FILE_DESCRIPTIONS",
    "INLINE_DESCRIPTIONS",
    "file_name",
    "write_croissant",
]

#: Vocabulary prefixes are merged in from :mod:`semantics`, so the ontology mappings and
#: the context they depend on cannot drift apart.

CONTEXT = {
    "@language": "en",
    "@vocab": "https://schema.org/",
    "citeAs": "cr:citeAs",
    "column": "cr:column",
    "conformsTo": "dct:conformsTo",
    "cr": "http://mlcommons.org/croissant/",
    "data": {"@id": "cr:data", "@type": "@json"},
    "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
    "dct": "http://purl.org/dc/terms/",
    "equivalentProperty": "cr:equivalentProperty",
    "examples": {"@id": "cr:examples", "@type": "@json"},
    "extract": "cr:extract",
    "field": "cr:field",
    "fileObject": "cr:fileObject",
    "fileProperty": "cr:fileProperty",
    "fileSet": "cr:fileSet",
    "format": "cr:format",
    "includes": "cr:includes",
    "isLiveDataset": "cr:isLiveDataset",
    "jsonPath": "cr:jsonPath",
    "key": "cr:key",
    "md5": "cr:md5",
    "parentField": "cr:parentField",
    "path": "cr:path",
    "rai": "http://mlcommons.org/croissant/RAI/",
    "recordSet": "cr:recordSet",
    "references": "cr:references",
    "regex": "cr:regex",
    "repeated": "cr:repeated",
    "replace": "cr:replace",
    "samplingRate": "cr:samplingRate",
    "sc": "https://schema.org/",
    "separator": "cr:separator",
    "source": "cr:source",
    "subField": "cr:subField",
    "transform": "cr:transform",
    **semantics.CONTEXT_PREFIXES,
}

#: The record's DOI, reserved on Zenodo; ``url`` and ``citeAs`` follow it. ``None`` would
#: point the sidecar at the repository instead.
DATASET_DOI: str | None = "10.5281/zenodo.24574380"
#: The version this sidecar describes, and the day it is published. Fixed rather than the
#: build date, so a rebuild of the same version writes the same file.
DATASET_VERSION = "1.0.0"
DATE_PUBLISHED = "2026-12-01"
REPOSITORY = "https://github.com/WeDoWind/IEA-Wind-Task-57-awaken_benchmark"
INPUTS_RECORD_ID = "15623845"
INPUTS_DOI = f"10.5281/zenodo.{INPUTS_RECORD_ID}"
#: Where a phase archive of the benchmark inputs is downloaded from.
ARCHIVE_URL = "https://zenodo.org/records/" + INPUTS_RECORD_ID + "/files/{name}"
#: The media type of each kind of source file the sidecar lists.
MEDIA_TYPES = {"netCDF4": "application/x-netcdf", "CSV": "text/csv",
               "GeoTIFF": "image/tiff"}
DATASET_NAME = "awaken-wind-farm-wake-benchmark"
DATASET_TITLE = "Wind Farm Wake Benchmark Metadata (IEA Wind Task 57 AWAKEN)"
DATASET_DESCRIPTION = (
    "A ready-to-use benchmark for wind farm wake models: the observations of one diurnal "
    "cycle at the King Plains wind farm, Oklahoma, on 24 August 2023 - a nocturnal "
    "low-level jet, a stable night and an unstable afternoon - as released to the 16 "
    "participating groups of the AWAKEN benchmark of IEA Wind TCP Task 57 (JAM) over three "
    "phases of progressively richer observations. Turbine SCADA at 1 min, profiling and "
    "scanning lidar wind profiles, nacelle-lidar wake scans, sonic anemometers, "
    "thermodynamic profiles and air density. The observations stay where they were "
    "published, in the 52 netCDF files of the three phase archives of the benchmark inputs "
    "record, " + INPUTS_DOI + ", and this sidecar describes them there: each archive and "
    "each file with its checksum, and the columns of the observation tables built from "
    "them (archive.*) - name, type, unit and meaning, annotated with QUDT units and the IEA "
    "Wind Task 32 Wind Lidar Ontology. Every value is as released: variables renamed to one "
    "spelling, rows in time order, nothing averaged or converted. The source_files record "
    "set lists all 148 files of the archives (69 distinct) with their netCDF headers, "
    "where their values go and every correction applied. The record also holds one derived "
    "table, awaken.derived.terrain, the USGS terrain of the inputs clipped to the benchmark "
    "domain and coarsened to 50 m. The small reference tables - the turbines of King "
    "Plains and Armadillo Flats, the observation sites, the participants and the 41 "
    "submission-phase records - are inline. The participants' submissions are not "
    "available. Companion code, which builds the observation tables from the inputs record "
    "file by file: " + REPOSITORY + "."
)
LICENSE = "https://creativecommons.org/licenses/by/4.0/"


def _cite_as(doi: str | None) -> str:
    record = f"Zenodo. https://doi.org/{doi}" if doi else "Zenodo (DOI to be assigned)"
    return (
        f"Marykovskiy, Y. (2026). {DATASET_TITLE}. {record}. Please also cite "
        "Bodini, N., et al. (2026), The AWAKEN wind farm benchmark - Part 2: Modeling "
        "results, Wind Energy Science 11, 3107-3135, "
        "https://doi.org/10.5194/wes-11-3107-2026, Part 1: Observed conditions, Wind "
        "Energy Science 11, 4093-4110, https://doi.org/10.5194/wes-11-4093-2026, and the "
        "benchmark inputs, Bodini, N. (2025), "
        f"https://doi.org/{INPUTS_DOI}."
    )


CITE_AS = _cite_as(DATASET_DOI)
CREATORS = [
    {"@type": "sc:Person", "givenName": "Yuriy", "familyName": "Marykovskiy",
     "identifier": "https://orcid.org/0000-0002-6570-6966",
     "sameAs": "https://orcid.org/0000-0002-6570-6966"},
]
#: What someone looking for a benchmark would search for, then the project names.
KEYWORDS = [
    "wind energy", "wind farm", "benchmark", "model validation", "code comparison",
    "wind farm wakes", "wake modelling", "low-level jet", "atmospheric stability",
    "diurnal cycle", "SCADA", "lidar", "scanning lidar", "nacelle lidar",
    "sonic anemometer", "complex terrain", "King Plains", "AWAKEN", "IEA Wind Task 57",
    "IEA Wind TCP", "JAM",
]
IS_BASED_ON = [f"https://doi.org/{INPUTS_DOI}"]

#: What each table holds, by record set: the observation tables (``archive.*``), built from
#: the inputs record, and the derived table this record holds as a file.
FILE_DESCRIPTIONS: dict[str, str] = {
    "archive.scada":
        "King Plains SCADA at 1 min resolution for 24 August 2023: power, nacelle wind "
        "speed and direction, yaw, yaw misalignment and the curtailment flag, one row per "
        "turbine and minute. Phases 2 and 3 are kept separately: Phase 2 released power, "
        "yaw misalignment and curtailment for turbines 63-71 only.",
    "archive.lidar_profiles":
        "Profiling and scanning lidar wind profiles at every site and phase, at the "
        "averaged cadences (10 min, 2 min, 20 s), one row per time and height.",
    "archive.lidar_highrate":
        "The 1 s and 4 s lidar streams, one row per time and height. Split from "
        "archive.lidar_profiles because they are 99 % of its rows and are only needed to "
        "match a sub-minute submission.",
    "archive.nacelle_lidar":
        "E06 nacelle-lidar volumetric scans (inflowstats, wakestats, farmwake), 20 min "
        "averages on a frame centred on turbine E06, Phase 3.",
    "archive.sonic":
        "Sonic anemometers at 4 m a.g.l.: wind, sonic temperature, heat flux, friction "
        "velocity and the Obukhov length every stability split uses.",
    "archive.assist":
        "ASSIST-II infrared spectrometer temperature profiles.",
    "archive.air_density":
        "Site A1 moist-air density, released in Phase 3.",
    "derived.terrain":
        "USGS 1/3 arc-second terrain clipped to the benchmark domain and coarsened to "
        "50 m, in both geographic and local-frame coordinates.",
}

#: The small reference tables embedded in the sidecar as inline data.
INLINE_DESCRIPTIONS: dict[str, str] = {
    "turbines":
        "The turbines of King Plains (88) and Armadillo Flats (121) from the benchmark's "
        "KPAF_info_new.csv, plus the three King Plains turbines shut down all day, which "
        "the spreadsheet omits but the SCADA carries. x_m, y_m and elevation_m are "
        "calculated: the local frame, and the terrain at the raster's native resolution.",
    "sites":
        "The nine observation sites: documented position, instruments, the phase in which "
        "their data was first released, and the position the instruments themselves "
        "report.",
    "participants":
        "The 16 participating groups (Part 2 Table 2).",
    "submissions":
        "The 41 submission-phase records, the unit of analysis: each model configuration "
        "in each phase it ran, with its native temporal resolution and averaging "
        "convention (Part 2 Table 2 and Sect. 3).",
    "source_files":
        "Every file of the three phase archives of the benchmark inputs record, 148 of "
        "them, 69 distinct: SHA-256, size, format, the netCDF header verbatim, which record "
        "set its values go to, the first byte-identical copy, and every correction or "
        "inference applied to it.",
}

#: Observation table -> its column fed by a netCDF coordinate, and that coordinate.
TABLE_COORDINATES: dict[str, dict[str, str]] = {
    "archive.scada": {"time": "time", "turbine": "num_turbines"},
    "archive.lidar_profiles": {"time": "time", "height_m": "height"},
    "archive.lidar_highrate": {"time": "time", "height_m": "height"},
    "archive.assist": {"time": "time", "height_m": "height"},
    "archive.sonic": {"time": "time"},
    "archive.air_density": {"time": "time"},
    "archive.nacelle_lidar": {"time": "time", "x_m": "x", "y_m": "y", "z_m": "z"},
}

#: Columns that point at an inline reference table.
REFERENCES: dict[str, str] = {
    "turbine": "turbines/turbine",
    "site": "sites/site",
    "participant_id": "participants/participant_id",
}

#: Every column the build can emit, with the description that goes in the sidecar.
#: A column absent from here makes the build fail loudly rather than publish an
#: undocumented field.
COLUMN_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    # identity
    "turbine": ("sc:Text", "Turbine identifier as used in the SCADA and the submission "
                           "template, e.g. WIT_USKPL_SS001_WT064."),
    "turbine_number": ("sc:Integer", "Short King Plains turbine number used in the "
                                     "papers (64 for WT064); null for Armadillo Flats."),
    "alias": ("sc:Text", "Row/position alias from the turbine spreadsheet, e.g. H02."),
    "farm": ("sc:Text", "King Plains or Armadillo Flats."),
    "operating": ("sc:Boolean", "False for the three King Plains turbines shut down for "
                                "the whole of 24 August 2023."),
    "site": ("sc:Text", "AWAKEN observation site: A1, A2, A5, B, E36, C1a, G, H or "
                        "Golf Course."),
    "region": ("sc:Text", "Whether the row came from the inflow or the wake observation "
                          "set of the archive."),
    "instrument": ("sc:Text", "profiling lidar or scanning lidar."),
    "resolution": ("sc:Text", "Native cadence of the published file, e.g. 10min, 4s."),
    "scan": ("sc:Text", "Nacelle-lidar scan type: inflowstats, wakestats or farmwake."),
    "phase": ("sc:Integer", "Benchmark phase (1, 2 or 3) whose archive this row came "
                            "from. Phase 1 files are deliberately reduced."),
    "source_file": ("sc:Text", "Name of the netCDF file in the phase archive; see "
                               "source_files."),
    # time and space
    "time": ("sc:DateTime", "UTC timestamp. Averaged observations are labelled at the "
                            "CENTRE of their window, verified from the scanning lidar's "
                            "own time_start/time_end bounds."),
    "time_start": ("sc:DateTime", "Start of the averaging window, UTC, as the file gives "
                                  "it (A1, A2 and H scanning lidars only)."),
    "time_end": ("sc:DateTime", "End of the averaging window, UTC, as the file gives it "
                                "(A1, A2 and H scanning lidars only)."),
    "height_m": ("sc:Float", "Height above ground level, metres."),
    "latitude": ("sc:Float", "WGS84 latitude, degrees north."),
    "longitude": ("sc:Float", "WGS84 longitude, degrees east."),
    "reported_latitude": ("sc:Float", "Position the instrument's own netCDF attributes "
                                      "report, where present."),
    "reported_longitude": ("sc:Float", "Position the instrument's own netCDF attributes "
                                       "report, where present."),
    "position_disagreement_m": ("sc:Float", "Distance between the documented site "
                                            "position and the instrument-reported one."),
    "x_m": ("sc:Float", "Metres east of the local frame origin (36.394987 N, "
                        "97.450566 W, the mean of the 85 operating King Plains "
                        "turbines)."),
    "y_m": ("sc:Float", "Metres north of the same origin."),
    "z_m": ("sc:Float", "Height relative to hub height, metres (nacelle lidar only)."),
    # turbine properties
    "nameplate_mw": ("sc:Float", "Rated capacity, MW."),
    "rotor_diameter_m": ("sc:Float", "Rotor diameter, metres."),
    "hub_height_m": ("sc:Float", "Hub height above ground level, metres."),
    "elevation_m": ("sc:Float", "Terrain elevation, metres, from the USGS 1/3 arc-second "
                                "DEM (EPSG:4269). Turbine values are sampled at the "
                                "raster's native ~10 m resolution."),
    # measurements
    "power_kw": ("sc:Float", "Generated electrical power, kW."),
    "wind_speed_ms": ("sc:Float", "Horizontal wind speed magnitude, m/s. Published as "
                                  "U, WS or ws depending on the file."),
    "wind_speed_std_ms": ("sc:Float", "Standard deviation of streamwise wind speed over "
                                      "the 20 min nacelle-lidar average, m/s."),
    "wind_direction_deg": ("sc:Float", "Horizontal wind direction, degrees, "
                                       "meteorological convention (direction from)."),
    "u_ms": ("sc:Float", "Wind component positive west to east, m/s."),
    "v_ms": ("sc:Float", "Wind component positive south to north, m/s."),
    "w_ms": ("sc:Float", "Vertical wind component, positive up, m/s."),
    "ti_pct": ("sc:Float", "Turbulence intensity from horizontal wind speed, per cent."),
    "tke_m2s2": ("sc:Float", "Turbulence kinetic energy from the 3D wind, m2/s2."),
    "cnr_db": ("sc:Float", "Lidar carrier-to-noise ratio, dB. Quality indicator."),
    "obukhov_length_m": ("sc:Float", "Obukhov length, metres. The stability split of "
                                     "both papers is computed from the Site A1 value."),
    "sonic_temperature_k": ("sc:Float", "Sonic temperature, K."),
    "temperature_k": ("sc:Float", "Absolute temperature from the ASSIST-II retrieval, K."),
    "sensible_heat_flux_wm2": ("sc:Float", "Sensible heat flux, W/m2."),
    "friction_velocity_ms": ("sc:Float", "Friction velocity, m/s."),
    "air_density_kgm3": ("sc:Float", "Moist-air density at Site A1, kg/m3."),
    "yaw_deg": ("sc:Float", "Nacelle yaw position, degrees."),
    "yaw_misalignment_deg": ("sc:Float", "Yaw misalignment, degrees."),
    "curtailment": ("sc:Float", "1 when the turbine was derated or curtailed, else 0."),
    # registries
    "submission_id": ("sc:Text", "Stable identifier of one model configuration, e.g. "
                                 "p04-foxes-b16d2d5tl. The unit of analysis."),
    "label": ("sc:Text", "How the submission is named in figures."),
    "participant_id": ("sc:Integer", "Participant number from Table 2 of Part 2."),
    "participant": ("sc:Text", "Participant short name."),
    "organization": ("sc:Text", "Participating organisation."),
    "country": ("sc:Text", "Country of the participating organisation."),
    "people": ("sc:Text", "Named contributors for this participant."),
    "model": ("sc:Text", "Simulation tool and configuration."),
    "model_class": ("sc:Text", "Engineering, RANS, Mesoscale or LES."),
    "resolution_s": ("sc:Float", "Native temporal resolution of the submission, seconds. "
                                 "Applied to the observations when computing metrics."),
    "averaging": ("sc:Text", "average, instantaneous or steady-state."),
    "forcing": ("sc:Text", "What drove the simulation's boundary conditions."),
    "window": ("sc:Text", "The sub-period actually simulated, where not the whole day."),
    "notes": ("sc:Text", "Setup notes transcribed from Sect. 3 of Part 2."),
    "instruments": ("sc:Text", "Instruments deployed at this site."),
    "phase_released": ("sc:Integer", "First phase in which this site's data was "
                                     "released to participants."),
    # source files
    "file_name": ("sc:Text", "Name of the source file."),
    "source_record": ("sc:Text", "DOI of the record the file was taken from."),
    "source_path": ("sc:Text", "Archive and path of the file in the source record."),
    "sha256": ("sc:Text", "SHA-256 of the source file."),
    "size_bytes": ("sc:Integer", "Size of the source file, bytes."),
    "format": ("sc:Text", "netCDF4, CSV, GeoTIFF, WPS geogrid binary or Python."),
    "table": ("sc:Text", "The record set the file's values go to: an observation table "
                         "(archive.*), the derived terrain, croissant:<inline record set>, "
                         "or null if not used."),
    "duplicate_of": ("sc:Text", "source_path of the first byte-identical file, if the "
                                "archives repeat this one."),
    "header": ("sc:Text", "The file's header: ncdump -h for netCDF, the header line for "
                          "CSV, the raster profile for GeoTIFF."),
    "n_rows": ("sc:Integer", "Time stamps (netCDF) or data rows (CSV) in the file."),
    "n_values": ("sc:Integer", "Values in the file's data variables; all of them go into "
                               "its table, unless table is null."),
    "layout": ("sc:Text", "How the file's variables were mapped to columns."),
}

#: Where a column means something different in one record set.
SCOPED_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "source_files/notes": ("sc:Text", "Every correction or inference applied to this "
                                      "file's values."),
    "source_files/phase": ("sc:Integer", "Benchmark phase of the archive the file is in."),
    "source_files/site": ("sc:Text", "Observation site the file belongs to, if any."),
}

_DTYPE_TO_CROISSANT = {
    "b": "sc:Boolean", "i": "sc:Integer", "u": "sc:Integer", "f": "sc:Float",
    "M": "sc:DateTime", "O": "sc:Text",
}


def file_name(record_set: str) -> str:
    """``"archive.scada"`` -> ``"awaken.archive.scada.parquet"``."""
    return f"awaken.{record_set}.parquet"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _describe(record_set: str, column: str) -> tuple[str, str]:
    declared = SCOPED_DESCRIPTIONS.get(f"{record_set}/{column}",
                                       COLUMN_DESCRIPTIONS.get(column))
    if declared is None:
        raise KeyError(
            f"Column {column!r} of {record_set} has no entry in "
            "croissant.COLUMN_DESCRIPTIONS. Add one - an undocumented column is "
            "worse than a missing one."
        )
    return declared


def _fields(frame: pd.DataFrame, record_set: str, file_id: str | None = None, *,
            file_set: str | None = None, extracts: dict[str, str] | None = None
            ) -> list[dict]:
    """One Croissant field per column.

    The source is ``file_id`` (a Parquet file, column by column), or ``file_set`` (the
    netCDF files an observation table is built from, with the variable a column comes
    from where ``extracts`` names one), or neither, for inline data.
    """
    fields = []
    for column in frame.columns:
        data_type, description = _describe(record_set, column)
        field = {
            "@type": "cr:Field",
            "@id": f"{record_set}/{column}",
            "name": f"{record_set}/{column}",
            "description": description,
            "dataType": data_type or _DTYPE_TO_CROISSANT.get(frame[column].dtype.kind,
                                                             "sc:Text"),
        }
        if file_id is not None:
            field["source"] = {"fileObject": {"@id": file_id},
                               "extract": {"column": column}}
        elif file_set is not None:
            field["source"] = {"fileSet": {"@id": file_set}}
            if column in (extracts or {}):
                field["source"]["extract"] = {"column": extracts[column]}
        target = REFERENCES.get(column)
        if target and not target.startswith(f"{record_set}/"):
            field["references"] = {"field": {"@id": target}}
        semantics.annotate(field, column, record_set)
        fields.append(field)
    return fields


def _json_value(value):
    if value is None or value is pd.NA:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return None if math.isnan(value) else float(value)
    return str(value)


def frame_records(record_set: str, frame: pd.DataFrame) -> list[dict]:
    return [{f"{record_set}/{k}": _json_value(v) for k, v in row.items()}
            for row in frame.to_dict(orient="records")]


def _record_set(record_set: str, description: str, fields: list[dict]) -> dict:
    entry = {"@type": "cr:RecordSet", "@id": record_set, "name": record_set,
             "description": description, "field": fields}
    about = semantics.FILE_CONCEPTS.get(record_set)
    if about:
        # What this table is *about*, in the Task 32 lidar vocabulary: the quantities it
        # reports and the device families that produced them.
        entry["about"] = about
    return entry


def _layout(text) -> dict[str, str]:
    """``"U -> wind_speed_ms, time_start"`` -> ``{"U": "wind_speed_ms", "time_start": ...}``."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return {}
    pairs = {}
    for item in str(text).split(", "):
        source, _, column = item.partition(" -> ")
        pairs[source] = column or source
    return pairs


def extracts(record_set: str, sources: pd.DataFrame) -> dict[str, str]:
    """Column -> the netCDF variable it comes from, where every file of the table agrees.

    Wind speed comes from ``U``, ``WS`` or ``ws`` depending on the file, so it gets no
    single name; ``source_files.layout`` gives the mapping file by file.
    """
    names: dict[str, set[str]] = {}
    for text in sources.loc[sources.table == record_set, "layout"]:
        for source, column in _layout(text).items():
            names.setdefault(column, set()).add(source)
    for column, source in TABLE_COORDINATES.get(record_set, {}).items():
        names.setdefault(column, set()).add(source)
    return {column: next(iter(found)) for column, found in names.items() if len(found) == 1}


def _source_files(sources: pd.DataFrame, archives: list[dict],
                  observation_tables: list[str]) -> list[dict]:
    """The archives, the files used from them, and one file set per observation table."""
    entries = []
    for archive in archives:
        phase = archive["name"].split("_", 1)[0].removeprefix("Phase")
        entries.append({
            "@type": "cr:FileObject",
            "@id": archive["name"],
            "name": archive["name"],
            "description": f"The Phase {phase} archive of the benchmark inputs record, "
                           f"{INPUTS_DOI}, as published there.",
            "contentUrl": ARCHIVE_URL.format(name=archive["name"]),
            "encodingFormat": "application/zip",
            "contentSize": f"{archive['size_bytes']} B",
            "md5": archive["md5"],
            "sha256": archive["sha256"],
        })
    used = sources[sources.table.notna() & sources.format.isin(list(MEDIA_TYPES))]
    for row in used.sort_values(["phase", "source_path"]).itertuples():
        archive, member = row.source_path.split("/", 1)
        notes = "" if row.notes is None or pd.isna(row.notes) else f" {row.notes}."
        entries.append({
            "@type": "cr:FileObject",
            "@id": row.source_path,
            "name": row.source_path,
            "description": f"{row.file_name}, in the Phase {row.phase} archive; values go "
                           f"to {row.table}.{notes}",
            "containedIn": {"@id": archive},
            "contentUrl": member,
            "encodingFormat": MEDIA_TYPES[row.format],
            "contentSize": f"{row.size_bytes} B",
            "sha256": row.sha256,
        })
    for record_set in observation_tables:
        rows = used[used.table == record_set]
        entries.append({
            "@type": "cr:FileSet",
            "@id": f"{record_set}.files",
            "name": f"{record_set}.files",
            "description": f"The {len(rows)} netCDF files {record_set} is built from, "
                           "every phase's copy: each is listed above with its SHA-256.",
            "containedIn": [{"@id": name} for name in
                            sorted({path.split("/", 1)[0] for path in rows.source_path})],
            "encodingFormat": "application/x-netcdf",
            "includes": sorted({path.split("/", 1)[1] for path in rows.source_path}),
        })
    return entries


def _today() -> str:
    from datetime import date

    return date.today().isoformat()


def write_croissant(out_dir: Path, tables: dict[str, pd.DataFrame],
                    inline: dict[str, pd.DataFrame], archives: list[dict],
                    version: str = DATASET_VERSION,
                    date_published: str | None = DATE_PUBLISHED) -> Path:
    """Write ``croissant.json`` into ``out_dir``.

    ``tables`` maps a record set to its frame: the observation tables (``"archive.*"``),
    described where their files are, and the derived ones, whose Parquet file in
    ``out_dir`` is part of the record. ``inline`` maps a reference table (``"turbines"``)
    to the frame embedded as data, and must include ``source_files``; ``archives`` holds
    the name, size, MD5 and SHA-256 of each phase archive
    (:func:`~awaken_benchmark.build.source_files.archive_checksums`). ``date_published``
    (ISO date) defaults to :data:`DATE_PUBLISHED`, the publication date of
    :data:`DATASET_VERSION`; ``None`` stamps today.
    """
    out_dir = Path(out_dir)
    sources = inline["source_files"]
    observation_tables = sorted(name for name in tables if name.startswith("archive."))
    file_objects = _source_files(sources, archives, observation_tables)
    record_sets = []

    for record_set in observation_tables:
        record_sets.append(_record_set(
            record_set,
            f"{FILE_DESCRIPTIONS[record_set]} {len(tables[record_set]):,} rows, built by the "
            f"companion code from the file set {record_set}.files; mlcroissant does not read "
            "netCDF, so this record set describes the table rather than loads it.",
            _fields(tables[record_set], record_set, file_set=f"{record_set}.files",
                    extracts=extracts(record_set, sources))))

    for record_set in sorted(name for name in tables if not name.startswith("archive.")):
        name = file_name(record_set)
        path = out_dir / name
        if not path.is_file():
            continue
        description = FILE_DESCRIPTIONS[record_set]
        file_objects.append({
            "@type": "cr:FileObject",
            "@id": name,
            "name": name,
            "description": description,
            "contentUrl": name,
            "encodingFormat": "application/x-parquet",
            "contentSize": f"{path.stat().st_size} B",
            "sha256": _sha256(path),
        })
        record_sets.append(_record_set(
            record_set, f"{description} {len(tables[record_set]):,} rows.",
            _fields(tables[record_set], record_set, name)))

    for record_set, frame in inline.items():
        entry = _record_set(record_set, INLINE_DESCRIPTIONS[record_set],
                            _fields(frame, record_set))
        entry["data"] = frame_records(record_set, frame)
        record_sets.append(entry)

    document = {
        "@context": CONTEXT,
        "@type": "sc:Dataset",
        "conformsTo": "http://mlcommons.org/croissant/1.0",
        "name": DATASET_NAME,
        "title": DATASET_TITLE,
        "description": DATASET_DESCRIPTION,
        "version": version,
        "datePublished": date_published or _today(),
        "license": LICENSE,
        "url": f"https://doi.org/{DATASET_DOI}" if DATASET_DOI else REPOSITORY,
        "citeAs": CITE_AS,
        "creator": CREATORS,
        "keywords": KEYWORDS,
        "isBasedOn": IS_BASED_ON,
        "usesVocabulary": semantics.VOCABULARIES,
        "distribution": file_objects,
        "recordSet": record_sets,
    }

    target = out_dir / "croissant.json"
    target.write_text(json.dumps(document, indent=1) + "\n")
    return target
