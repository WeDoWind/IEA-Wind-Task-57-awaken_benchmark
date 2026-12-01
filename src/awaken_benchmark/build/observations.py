"""Turn the raw AWAKEN archives into the ``awaken.archive.*`` tables.

The three ``Phase*_inputs.zip`` archives hold 64 netCDF files whose conventions do not
agree, and normalising them is this module's whole job - so that the notebooks read as an
argument about wind farm wakes rather than as a parsing exercise.

Every value is kept. Variables are renamed to one spelling (:data:`CANONICAL`) and rows
are put in time order, but nothing is averaged, resampled or converted: a file holding a
variable the mapping does not know stops the build (:func:`_check_complete`) rather than
losing it quietly.

What actually has to be reconciled
----------------------------------

**Three spellings of wind speed.** ``U`` in the profiling lidars and the A1 4 s scanning
lidar, ``WS`` in the 10 min scanning lidars and the Site B profiling lidar, ``ws`` in the
Site H 4 s scanning lidar. Wind direction is ``WD`` or ``wd``. All of it becomes
``wind_speed_ms`` and ``wind_direction_deg`` here, once.

**A non-monotonic time axis.** ``G_sonic.nc`` runs 24 August 00:15 -> 23:45 and then
jumps *backwards* to 23 August 00:15 -> 23:45: two days concatenated in the wrong order.
Every other sonic file runs 23 August then 24 August. Left alone it silently corrupts any
time join, so :func:`_tidy_time` sorts and the build prints a warning naming the file.

**Height dtypes** are ``int64``, ``float64`` or ``float32`` depending on the file, and
the E36 and Golf Course CLAMPS lidars are on a stretched grid to 11 km rather than a
regular one.

**A stale instrument position.** The Site B profiling lidar's ``GPS Location`` attribute
reads 36.401412 N, 97.477791 W - inside the King Plains farm, roughly 20 km from where
the benchmark documentation puts Site B. The scanning lidars at A1, A2, C1a and H all
agree with the documentation to within ~60 m. The documented site coordinates in
:mod:`~awaken_benchmark.registry` are therefore authoritative; the
instrument-reported position is carried alongside as ``reported_latitude`` /
``reported_longitude`` and the disagreement is reported, never silently averaged.

**Phase 1 files are deliberately reduced.** ``A1_scanning_lidar_10min_phase1.nc`` carries
only TI and TKE at 110 m; ``A1_sonic_phase1.nc`` only the Obukhov length; and
``B_ASSIST_phase1.nc`` only the surface temperature. That is Table 1 of Part 2, not a
defect: it is exactly what the blind phase released. The ``phase`` column records which
archive a row came from.

**An xarray artefact in the SCADA.** ``KP_SCADA_phase3.nc`` carries ``Yaw`` and
``Wind Direction`` on a dimension literally named ``__resample_dim__`` rather than on
``time``; it holds the same 1440 stamps.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ..metrics import add_local_frame
from ..registry import SITE_FILE_CODES, SITES

__all__ = [
    "HIGH_RATE_RESOLUTIONS",
    "build_assist",
    "build_lidar_profiles",
    "build_nacelle_lidar",
    "build_scada",
    "build_sites",
    "build_sonic",
    "build_turbines",
]

#: Native cadences that go into the separate high-rate table.
#:
#: The 1 s and 4 s lidar streams are 61.5 of the 62.3 million profile rows - 99 % of the
#: volume for the handful of figures that need sub-minute observations (matching an LES
#: submission at 0.1 s, say). Splitting them out keeps the table every other figure reads
#: at a few megabytes instead of a quarter of a gigabyte.
HIGH_RATE_RESOLUTIONS: tuple[str, ...] = ("1s", "4s")

# Every spelling the archive uses -> the one this project uses.
CANONICAL: dict[str, str] = {
    "U": "wind_speed_ms",
    "WS": "wind_speed_ms",
    "ws": "wind_speed_ms",
    "WD": "wind_direction_deg",
    "wd": "wind_direction_deg",
    "u": "u_ms",
    "v": "v_ms",
    "w": "w_ms",
    "TI": "ti_pct",
    "TKE": "tke_m2s2",
    "CNR": "cnr_db",
    "L": "obukhov_length_m",
    "T_s": "sonic_temperature_k",
    "F_s": "sensible_heat_flux_wm2",
    "u_*": "friction_velocity_ms",
    "temperature": "temperature_k",
    "density_moist_air": "air_density_kgm3",
    "Power": "power_kw",
    "Wind Speed": "wind_speed_ms",
    "Wind Direction": "wind_direction_deg",
    "Yaw": "yaw_deg",
    "Yaw Misalignment": "yaw_misalignment_deg",
    "Curtailment": "curtailment",
    "WS_streamwise_avg": "wind_speed_ms",
    "WS_streamwise_std": "wind_speed_std_ms",
    # The A1, A2 and H scanning lidars carry their averaging windows explicitly. They are
    # the evidence that the observations are centre-labelled, so they are kept.
    "time_start": "time_start",
    "time_end": "time_end",
}


def _check_complete(dataset, source: str) -> None:
    """Fail if ``dataset`` holds a variable that :data:`CANONICAL` would drop."""
    unknown = sorted(n for n in dataset.data_vars if n not in CANONICAL)
    if unknown:
        raise ValueError(
            f"{source}: variables {unknown} have no entry in observations.CANONICAL. "
            "Map them rather than drop them - the archive tables keep every value."
        )


def _open(path: Path):
    import xarray as xr

    return xr.open_dataset(path)


def _tidy_time(frame: pd.DataFrame, source: str, time: str = "time") -> pd.DataFrame:
    """Sort by time and report any file whose stamps were not already monotonic."""
    frame[time] = pd.to_datetime(frame[time])
    if not frame[time].is_monotonic_increasing:
        warnings.warn(
            f"{source}: time axis is not monotonic (two days concatenated out of "
            f"order); sorting. This is a defect in the published archive.",
            stacklevel=2,
        )
        frame = frame.sort_values(time, kind="stable")
    return frame.reset_index(drop=True)


def _resolution(filename: str) -> str:
    """``"A1_scanning_lidar_10min_phase1.nc"`` -> ``"10min"``: the native cadence."""
    parts = filename.removesuffix(".nc").split("_")
    return parts[-2] if parts[-1] == "phase1" else parts[-1]


def _site_of(filename: str) -> str:
    """``"GC_ASSIST.nc"`` -> ``"Golf Course"``; ``"A1_sonic.nc"`` -> ``"A1"``."""
    code = re.split(r"[_.]", filename)[0]
    return SITE_FILE_CODES.get(code, code)


def _reported_position(attrs: dict) -> tuple[float | None, float | None]:
    """Pull an instrument's own position out of its free-text global attributes."""
    attrs = {k: str(v) for k, v in attrs.items()}
    for key in ("latitude", "longitude"):
        if key in attrs:
            lat = _leading_float(attrs.get("latitude", ""))
            lon = _leading_float(attrs.get("longitude", ""))
            return lat, lon
    # Windcube files spell it "GPS Location: Lat:36.401412degN, Long:97.477791degW".
    for value in attrs.values():
        m = re.search(r"Lat:\s*([\d.]+)\s*degN.*?Long:\s*([\d.]+)\s*degW", value)
        if m:
            return float(m.group(1)), -float(m.group(2))
    return None, None


def _leading_float(text: str) -> float | None:
    m = re.match(r"\s*(-?[\d.]+)", text)
    return float(m.group(1)) if m else None


def _melt(dataset, source: str, site: str, extra: dict | None = None) -> pd.DataFrame:
    """A (time, height) netCDF -> long rows, with canonical column names."""
    _check_complete(dataset, source)
    keep = {n: CANONICAL[n] for n in dataset.data_vars if n in CANONICAL}
    if not keep:
        return pd.DataFrame()
    frame = dataset[list(keep)].to_dataframe().reset_index().rename(columns=keep)
    frame = frame.rename(columns={"height": "height_m"})
    frame["site"] = site
    frame["source_file"] = source
    for key, value in (extra or {}).items():
        frame[key] = value
    return _tidy_time(frame, source)


# --------------------------------------------------------------------------------------
# Registries
# --------------------------------------------------------------------------------------

#: ``KPAF_info_new.csv`` column -> the name used here. The farm column has no header; the
#: farm name appears once, on that farm's first row only.
TURBINE_COLUMNS: dict[str, str] = {
    "turbine_qc_id": "turbine",
    "turbine_alias": "alias",
    "turbine_latitude": "latitude",
    "turbine_longitude": "longitude",
    "turbine_nameplate": "nameplate_mw",
    "turbine_rotor_diameter": "rotor_diameter_m",
    "turbine_hub_height": "hub_height_m",
}


def build_turbines(raw: Path) -> pd.DataFrame:
    """The turbine registry, from ``KPAF_info_new.csv``.

    209 rows: the spreadsheet's 85 operating King Plains turbines and 121 Armadillo
    Flats, plus three more. The three King Plains turbines that were shut down all day
    were removed upstream from this spreadsheet but are still present in the SCADA and
    in the submission template, so they are re-added here with ``operating = False`` and
    no position - otherwise a join on turbine id silently drops SCADA rows.
    """
    from ..registry import SHUT_DOWN_TURBINES, turbine_number

    path = next(raw.rglob("KPAF_info_new.csv"))
    frame = pd.read_csv(path)
    farm_column = frame.columns[0]
    frame = frame.rename(columns={farm_column: "farm", **TURBINE_COLUMNS})
    frame["farm"] = frame["farm"].replace("", np.nan).ffill()
    frame["operating"] = True

    missing = pd.DataFrame({
        "farm": "King Plains",
        "turbine": list(SHUT_DOWN_TURBINES),
        "alias": np.nan, "latitude": np.nan, "longitude": np.nan,
        "nameplate_mw": np.nan, "rotor_diameter_m": np.nan, "hub_height_m": np.nan,
        "operating": False,
    })
    frame = pd.concat([frame, missing], ignore_index=True)
    frame["turbine_number"] = [turbine_number(t) for t in frame.turbine]
    frame = add_local_frame(frame)
    return frame.sort_values(["farm", "turbine"], ignore_index=True)


def build_sites(raw: Path) -> pd.DataFrame:
    """Observation sites, with the documented position and the instrument-reported one."""
    reported: dict[str, tuple[float | None, float | None]] = {}
    for path in sorted(raw.rglob("*.nc")):
        site = _site_of(path.name)
        if site not in SITES or site in reported:
            continue
        lat, lon = _reported_position(_open(path).attrs)
        if lat is not None:
            reported[site] = (lat, lon)

    from ..registry import sites as site_registry

    frame = site_registry()
    frame["reported_latitude"] = [reported.get(s, (np.nan, np.nan))[0] for s in frame.site]
    frame["reported_longitude"] = [reported.get(s, (np.nan, np.nan))[1] for s in frame.site]
    # Great-circle-ish separation between the two, in metres, as a data-quality column.
    dx, dy = (
        np.radians(frame.reported_longitude - frame.longitude)
        * 6378137.0 * np.cos(np.radians(frame.latitude)),
        np.radians(frame.reported_latitude - frame.latitude) * 6356752.0,
    )
    frame["position_disagreement_m"] = np.hypot(dx, dy).round(0)
    return add_local_frame(frame)


# --------------------------------------------------------------------------------------
# Observations
# --------------------------------------------------------------------------------------

def build_scada(raw: Path) -> pd.DataFrame:
    """King Plains SCADA, long form: one row per turbine per minute per phase.

    Phase 2 released curtailment, yaw misalignment and power for turbines 63-71 only;
    Phase 3 released everything. Both are kept, tagged by ``phase``, because a Phase 2
    figure must not be drawn against observations that Phase 2 participants never saw.
    """
    frames = []
    for phase in (2, 3):
        matches = list(raw.rglob(f"KP_SCADA_phase{phase}.nc"))
        if not matches:
            continue
        dataset = _open(matches[0])
        # Phase 3 parks Yaw and Wind Direction on a second dimension literally named
        # "__resample_dim__", alongside the real "time" - an xarray artefact from
        # whoever wrote the file. The two carry identical stamps, which is asserted
        # rather than assumed, and then the stray dimension is renamed away.
        if "__resample_dim__" in dataset.dims:
            if not np.array_equal(dataset["time"].values,
                                  dataset["__resample_dim__"].values):
                raise ValueError(
                    f"{matches[0].name}: '__resample_dim__' does not carry the same "
                    "stamps as 'time'; the two cannot be merged safely."
                )
            stray = dataset.drop_dims("time").rename({"__resample_dim__": "time"})
            dataset = dataset.drop_dims("__resample_dim__").merge(stray)
        _check_complete(dataset, matches[0].name)
        keep = {n: CANONICAL[n] for n in dataset.data_vars if n in CANONICAL}
        frame = (dataset[list(keep)].to_dataframe().reset_index()
                 .rename(columns={**keep, "num_turbines": "turbine"}))
        frame["phase"] = phase
        frame["source_file"] = matches[0].name
        frames.append(_tidy_time(frame, matches[0].name))
    return pd.concat(frames, ignore_index=True)


def build_lidar_profiles(raw: Path, high_rate: bool = False) -> pd.DataFrame:
    """Every profiling and scanning lidar, long form.

    ``instrument`` is ``"profiling lidar"`` or ``"scanning lidar"``, which is what
    Part 2 Figs. 3 and 4 splice at 100 m and Part 1 Fig. 10 splices at 200 m.
    ``resolution`` preserves the native cadence as published (``10min``, ``4s``, ...).

    ``high_rate`` selects which half: ``False`` (the default) returns the averaged
    cadences every figure uses, ``True`` returns the 1 s and 4 s streams. See
    :data:`HIGH_RATE_RESOLUTIONS`.
    """
    frames = []
    for phase in (1, 2, 3):
        for path in sorted((raw / f"phase{phase}").rglob("*lidar*.nc")):
            if "nacelle" in str(path).lower() or "Nacelle" in str(path):
                continue
            name = path.stem
            instrument = ("profiling lidar" if "profiling" in name
                          else "scanning lidar" if "scanning" in name else "lidar")
            resolution = _resolution(path.name)
            if (resolution in HIGH_RATE_RESOLUTIONS) != high_rate:
                continue
            block = _melt(_open(path), path.name, _site_of(path.name), extra=dict(
                phase=phase, instrument=instrument, resolution=resolution,
                region="wake" if "WAKE_observations" in str(path) else "inflow",
            ))
            if not block.empty:
                frames.append(block)
    out = pd.concat(frames, ignore_index=True)
    out["height_m"] = out["height_m"].astype(float)
    return out


def build_sonic(raw: Path) -> pd.DataFrame:
    """Sonic anemometers at 4 m a.g.l. - the Obukhov length every stability split uses."""
    frames = []
    for phase in (1, 2, 3):
        for path in sorted((raw / f"phase{phase}").rglob("*_sonic*.nc")):
            block = _melt(_open(path), path.name, _site_of(path.name),
                          extra=dict(phase=phase, height_m=4.0))
            if not block.empty:
                frames.append(block)
    return pd.concat(frames, ignore_index=True)


def build_assist(raw: Path) -> pd.DataFrame:
    """ASSIST-II infrared spectrometer temperature profiles."""
    frames = []
    for phase in (1, 2, 3):
        for path in sorted((raw / f"phase{phase}").rglob("*ASSIST*.nc")):
            block = _melt(_open(path), path.name, _site_of(path.name),
                          extra=dict(phase=phase,
                                     region="wake" if "WAKE_" in str(path) else "inflow"))
            if not block.empty:
                frames.append(block)
    out = pd.concat(frames, ignore_index=True)
    # Heights are metres above ground level (0 to 17 087 m), as int64 in some files.
    out["height_m"] = out["height_m"].astype(float)
    return out


def build_air_density(raw: Path) -> pd.DataFrame:
    """Site A1 moist-air density, released in Phase 3 for power-curve corrections."""
    matches = list(raw.rglob("A1_air_density.nc"))
    if not matches:
        return pd.DataFrame(columns=["time", "site", "air_density_kgm3", "phase"])
    return _melt(_open(matches[0]), matches[0].name, "A1", extra=dict(phase=3))


def build_nacelle_lidar(raw: Path) -> pd.DataFrame:
    """The E06 nacelle-lidar volumetric scans released in Phase 3.

    Three scan types - ``inflowstats``, ``wakestats`` and ``farmwake`` - on a coordinate
    frame centred on turbine E06 (``WIT_USKPL_SS001_WT041``), with ``x`` downwind,
    ``y`` crosswind and ``z`` relative to hub height. 20 min averages.

    Note that these files extend into 25 August, beyond the benchmark day; the build
    keeps everything and figures restrict with
    :func:`~awaken_benchmark.metrics.restrict_to_case_day`.
    """
    frames = []
    for path in sorted(raw.rglob("E06_scanning_lidar_*.nc")):
        scan = path.stem.split("_")[-2]
        dataset = _open(path)
        _check_complete(dataset, path.name)
        keep = {n: CANONICAL[n] for n in dataset.data_vars if n in CANONICAL}
        frame = dataset[list(keep)].to_dataframe().reset_index().rename(columns=keep)
        frame = frame.rename(columns={"x": "x_m", "y": "y_m", "z": "z_m"})
        frame["scan"] = scan
        frame["phase"] = 3
        frame["source_file"] = path.name
        # Most of the scan volume is empty. Grid points without a mean carry no standard
        # deviation either (checked in all three files), so no value is lost.
        if (frame.wind_speed_ms.isna() & frame.wind_speed_std_ms.notna()).any():
            raise ValueError(f"{path.name}: a grid point has a std but no mean")
        frames.append(_tidy_time(frame.dropna(subset=["wind_speed_ms"]), path.name))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
