"""Read model submissions in the benchmark's own netCDF format.

**The participants' submissions are not available**, and nothing in this repository
ships modelled results.

What *is* public is the submission format. The benchmark documentation links three
netCDF templates and the scripts that generate them, and this module is written against
those templates - so a model of your own, written into the same template, is read
exactly as a participant's would have been.

The three files a participant submitted per phase
-------------------------------------------------

``<...>_turbine_response.nc``, ``<...>_inflow.nc`` and ``<...>_wake.nc``. Their full
schema - every variable, its dimensions, units and meaning - is
:data:`awaken_benchmark.templates.TEMPLATES`, held to the published files by the tests; the
``templates/awaken/`` folder has it as CDL and tables, for any language. In short: turbine
power and hub-height wind for 214 named turbines; profiles, temperature and near-surface
values at the inflow sites (A1, A2, A5, B, E36); the same at the wake sites (C1a, G, H, Golf
Course) plus wind speed and direction on eight horizontal planes over a grid north of
turbine E06.

Plus one ``.txt`` file of model setup notes, which is where the resolution and the
average-versus-instantaneous choice were recorded - the fields that
:mod:`~awaken_benchmark.registry` now carries per submission.

Units and sign conventions, from the benchmark glossary: ``u`` is positive west to east,
``v`` positive south to north, ``w`` positive up; ``WS`` m/s, ``WD`` degrees, ``TI`` per
cent, ``TKE`` m2/s2, ``L`` m, ``T`` K, power W. Time is
``seconds since 2023-08-24 00:00:00``, UTC.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

__all__ = [
    "TURBINE_RESPONSE_VARIABLES",
    "read_inflow",
    "read_submission_directory",
    "read_turbine_response",
    "validate_turbine_response",
]

#: Variables of the turbine-response template, and what they become here.
TURBINE_RESPONSE_VARIABLES: dict[str, str] = {
    "power": "power_kw",
    "hub_height_WS": "hub_height_wind_speed_ms",
}

#: Site-keyed variables of the inflow and wake templates.
PROFILE_VARIABLES: dict[str, str] = {
    "u": "u_ms", "v": "v_ms", "w": "w_ms", "WS": "wind_speed_ms",
    "WD": "wind_direction_deg", "TI": "ti_pct", "TKE": "tke_m2s2", "T": "temperature_k",
}

#: The template's own turbine count, for the validator.
TEMPLATE_N_TURBINES = 214

#: Power in the template is in watts (benchmark glossary: "P - Generator power - W").
#: The SCADA is in kW, so submissions are converted on read and the factor lives here.
POWER_W_TO_KW = 1.0e-3


def _turbine_names(dataset) -> list[str]:
    """Turbine names live in a global attribute, sometimes as a repr of a Python list."""
    names = dataset.attrs.get("turbine_names")
    if names is None:
        raise ValueError(
            "turbine-response file has no 'turbine_names' global attribute; it does not "
            "follow the benchmark template."
        )
    if isinstance(names, str):
        try:
            names = ast.literal_eval(names)
        except (SyntaxError, ValueError):
            names = [n.strip().strip("'\"") for n in names.strip("[]").split(",")]
    return [str(n) for n in names]


def read_turbine_response(path: Path, submission_id: str, phase: int, *,
                          power_in_watts: bool = True,
                          king_plains_only: bool = True) -> pd.DataFrame:
    """One turbine-response netCDF -> tidy rows.

    Returns ``submission_id, phase, time, turbine, power_kw,
    hub_height_wind_speed_ms``. Rows that are entirely NaN are dropped, which is how a
    partial-farm submission declares which turbines it modelled - see
    :func:`awaken_benchmark.metrics.farm_total`.
    """
    import xarray as xr

    dataset = xr.open_dataset(path)
    names = _turbine_names(dataset)
    keep = {v: n for v, n in TURBINE_RESPONSE_VARIABLES.items() if v in dataset.data_vars}
    if not keep:
        raise ValueError(f"{path.name}: none of {list(TURBINE_RESPONSE_VARIABLES)} present")

    frame = dataset[list(keep)].to_dataframe().reset_index().rename(columns=keep)
    index_column = "num_turbines" if "num_turbines" in frame.columns else frame.columns[1]
    if frame[index_column].dtype.kind in "iu":
        frame["turbine"] = [names[i] for i in frame[index_column]]
    else:
        frame["turbine"] = frame[index_column].astype(str)
    frame = frame.drop(columns=[index_column])

    if power_in_watts and "power_kw" in frame.columns:
        frame["power_kw"] = frame["power_kw"] * POWER_W_TO_KW
    if king_plains_only:
        frame = frame[frame.turbine.str.startswith("WIT_USKPL")]

    value_columns = [c for c in keep.values() if c in frame.columns]
    frame = frame.dropna(subset=value_columns, how="all")
    frame["submission_id"] = submission_id
    frame["phase"] = phase
    frame["time"] = pd.to_datetime(frame["time"])
    return frame.reset_index(drop=True)[
        ["submission_id", "phase", "time", "turbine", *value_columns]
    ]


def read_inflow(path: Path, submission_id: str, phase: int, *,
                sites: tuple[str, ...] = ("A1", "A2", "B", "E36", "C1a", "G", "H", "GC")
                ) -> pd.DataFrame:
    """An inflow or wake netCDF -> tidy profile rows, one per (time, site, height).

    The template names variables ``<VAR>_site<SITE>`` (profiles) and
    ``<VAR>_sfc_site<SITE>`` (near-surface), which this unpacks into ``site`` and
    ``height_m`` columns.
    """
    import xarray as xr

    dataset = xr.open_dataset(path)
    blocks = []
    for variable in dataset.data_vars:
        name = str(variable)
        surface = "_sfc_site" in name
        marker = "_sfc_site" if surface else "_site"
        if marker not in name:
            continue
        stem, site = name.split(marker, 1)
        if site not in sites and site not in ("A5",):
            continue
        canonical = PROFILE_VARIABLES.get(stem) or (
            "obukhov_length_m" if stem == "L" else None
        )
        if canonical is None:
            continue
        series = dataset[variable].to_dataframe().reset_index().rename(
            columns={name: canonical}
        )
        series = series.rename(columns={"height_lidar": "height_m",
                                        "height_assist": "height_m"})
        if surface:
            series["height_m"] = 4.0
        series["site"] = "Golf Course" if site == "GC" else site
        blocks.append(series[["time", "site", "height_m", canonical]])

    if not blocks:
        return pd.DataFrame()
    # Stack each variable over its sites first, then join the variables: every site's
    # u_site<SITE> becomes the same u_ms column, so joining block by block would collide.
    keys = ["time", "site", "height_m"]
    by_variable: dict[str, list[pd.DataFrame]] = {}
    for block in blocks:
        by_variable.setdefault(block.columns[-1], []).append(block)
    frame = None
    for parts in by_variable.values():
        stacked = pd.concat(parts, ignore_index=True)
        frame = stacked if frame is None else frame.merge(stacked, on=keys, how="outer")
    frame["submission_id"] = submission_id
    frame["phase"] = phase
    frame["time"] = pd.to_datetime(frame["time"])
    value_columns = [c for c in frame.columns
                     if c not in ("time", "site", "height_m", "submission_id", "phase")]
    return frame.dropna(subset=value_columns, how="all").reset_index(drop=True)


def validate_turbine_response(path: Path) -> list[str]:
    """Check one file against the turbine-response template; see
    :func:`awaken_benchmark.templates.validate`, which this calls."""
    from .. import templates

    return templates.validate(path, "turbine_response")


def read_submission_directory(directory: Path, registry: pd.DataFrame | None = None,
                              *, pattern: str = "*turbine_response*.nc",
                              quiet: bool = False) -> pd.DataFrame:
    """Read every turbine-response file under ``directory`` into one tidy frame.

    File names are expected to carry the submission id and the phase, e.g.
    ``p05-floris_phase2_turbine_response.nc``. Anything that cannot be parsed is
    reported and skipped rather than guessed at.

    With ``registry`` (the output of
    :func:`awaken_benchmark.registry.submissions`) the ids are checked against
    the 41 known submission-phase records, so a typo surfaces here rather than as a
    missing panel twenty cells later.
    """
    rows = []
    known = set(zip(registry.submission_id, registry.phase, strict=True)) if (
        registry is not None
    ) else None

    for path in sorted(Path(directory).rglob(pattern)):
        stem = path.stem
        phase = next((int(p[-1]) for p in stem.split("_") if p.startswith("phase")), None)
        submission_id = stem.split("_")[0]
        if phase is None:
            if not quiet:
                print(f"  skipping {path.name}: no 'phaseN' token in the file name")
            continue
        if known is not None and (submission_id, phase) not in known:
            if not quiet:
                print(f"  skipping {path.name}: ({submission_id}, phase {phase}) is not "
                      "a known submission-phase record")
            continue
        problems = validate_turbine_response(path)
        if problems and not quiet:
            print(f"  {path.name}: " + "; ".join(problems))
        rows.append(read_turbine_response(path, submission_id, phase))

    if not rows:
        return pd.DataFrame(
            columns=["submission_id", "phase", "time", "turbine", "power_kw",
                     "hub_height_wind_speed_ms"]
        )
    return pd.concat(rows, ignore_index=True)
