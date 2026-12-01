"""The benchmark's own definitions: error metrics, time matching, geometry.

Four things in this module are the ones worth getting right, because an error in any of
them is silent - the figures still draw, they are just wrong.

**1. Time.** Everything is UTC on 24 August 2023, but submissions arrive at resolutions
from 0.1 s (AMR-Wind) to 2 h (PyWakeEllipSys), some averaged and some instantaneous.
Part 2 Sect. 4 states the rule: *"the native model resolution (and whether average or
instantaneous data were used) for each submission is applied to the observations when
calculating error metrics"*. So the observations are re-derived per submission, by
:func:`match`, and never the other way round.

**2. Timestamp labelling.** The observation files are **centre-labelled**: the A1
scanning lidar carries explicit ``time_start``/``time_end`` bounds, and a stamp of
00:05 covers [00:00, 00:10). The benchmark documentation says the same for every
averaged file. The submission template, however, is a plain
``start + resolution * i`` vector beginning at 00:00, which for a 10 min submission
cannot be a window centre.

*Whether participants filled that vector with start-labelled or centre-labelled values is
not documented anywhere we could find*, and the difference is half a window - up to
15 min for the 30 min submissions. :func:`match` therefore takes an explicit
``submission_label`` and does not guess. The default, ``"start"``, is what the template
literally is. See the README's "Open questions" section.

**3. Partial farms.** Several submissions modelled only some turbines - LLNL/UCB ran 50
King Plains turbines, DTU WRF-LES ran 32. Part 2's caption for Figs. 2, 13 and 14 is
explicit: *"for submissions modeling only a subset of the turbines, the observed and
modeled totals are calculated using only the corresponding turbines"*. Every aggregate
here goes through :func:`farm_total`, which takes the turbine set from the modelled frame
rather than assuming all 88.

**4. Coordinates.** Turbine and site positions are WGS84 latitude/longitude;
:func:`to_local_frame` puts them on a local tangent plane in metres about a frozen
origin, using the proper meridional and prime-vertical radii of curvature. Over the
~20 km of the AWAKEN domain that is accurate to well under a metre, and it needs no
projection library.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .registry import (
    CASE_DATE,
    KING_PLAINS_NAMEPLATE_MW,
    SHUT_DOWN_TURBINES,
    classify_stability,
)

__all__ = [
    "LOCAL_ORIGIN",
    "bias_pct",
    "farm_total",
    "filter_scada",
    "mae",
    "match",
    "power_ratio_correlation",
    "relative_elevation",
    "resample",
    "to_local_frame",
    "turbine_metrics",
]

# --------------------------------------------------------------------------------------
# Coordinates
# --------------------------------------------------------------------------------------

#: Origin of the local east/north frame: the mean position of the 85 operating King
#: Plains turbines in ``KPAF_info_new.csv``. Frozen so that ``x_m``/``y_m`` mean the same
#: thing in every table and every figure, including ones built months apart.
LOCAL_ORIGIN: tuple[float, float] = (36.394987, -97.450566)

#: WGS84.
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)


def to_local_frame(latitude, longitude, origin: tuple[float, float] = LOCAL_ORIGIN):
    """WGS84 degrees -> ``(x_m, y_m)`` metres east and north of ``origin``.

    A local tangent plane using the meridional (M) and prime-vertical (N) radii of
    curvature at the origin latitude, so it is a proper ellipsoidal approximation rather
    than a spherical one. Accurate to well under a metre across the AWAKEN domain.

    >>> x, y = to_local_frame(36.394987, -97.450566)   # the origin itself
    >>> round(x, 6), round(y, 6)
    (0.0, 0.0)
    """
    lat0, lon0 = origin
    lat0_rad = math.radians(lat0)
    sin2 = math.sin(lat0_rad) ** 2
    prime_vertical = _WGS84_A / math.sqrt(1.0 - _WGS84_E2 * sin2)
    meridional = _WGS84_A * (1.0 - _WGS84_E2) / (1.0 - _WGS84_E2 * sin2) ** 1.5

    lat = np.asarray(latitude, dtype=float)
    lon = np.asarray(longitude, dtype=float)
    x = prime_vertical * math.cos(lat0_rad) * np.radians(lon - lon0)
    y = meridional * np.radians(lat - lat0)
    return x, y


def add_local_frame(frame: pd.DataFrame, latitude: str = "latitude",
                    longitude: str = "longitude") -> pd.DataFrame:
    """Add ``x_m`` and ``y_m`` columns - what every map figure plots against."""
    frame = frame.copy()
    frame["x_m"], frame["y_m"] = to_local_frame(frame[latitude], frame[longitude])
    return frame


def bearing_deg(x_from, y_from, x_to, y_to):
    """Compass bearing in degrees from one local-frame point to another (0 = north)."""
    return np.degrees(np.arctan2(np.asarray(x_to) - np.asarray(x_from),
                                 np.asarray(y_to) - np.asarray(y_from))) % 360.0


def angular_difference_deg(a, b):
    """Smallest signed difference ``a - b`` in degrees, wrapped to [-180, 180)."""
    return (np.asarray(a, dtype=float) - np.asarray(b, dtype=float) + 180.0) % 360.0 - 180.0


# --------------------------------------------------------------------------------------
# Time
# --------------------------------------------------------------------------------------

#: How a timestamp relates to the window it summarises.
LABEL_CONVENTIONS = ("start", "center", "end")

#: What the observation files use, verified from the scanning lidar's own
#: ``time_start``/``time_end`` bounds and stated in the benchmark documentation.
OBSERVATION_LABEL = "center"

#: What the submission template literally contains: ``00:00 + resolution * i``.
SUBMISSION_LABEL_DEFAULT = "start"


def _to_centre(times: pd.Series, resolution_s: float, label: str) -> pd.Series:
    """Move stamps onto the window-centre convention used by the observations."""
    if label not in LABEL_CONVENTIONS:
        raise ValueError(f"label must be one of {LABEL_CONVENTIONS}, got {label!r}")
    half = pd.Timedelta(seconds=resolution_s / 2.0)
    if label == "start":
        return times + half
    if label == "end":
        return times - half
    return times


def resample(frame: pd.DataFrame, resolution_s: float, averaging: str, *,
             time: str = "time", value: str | list[str] | None = None,
             by: str | list[str] | None = None,
             label: str = OBSERVATION_LABEL) -> pd.DataFrame:
    """Put a time series onto ``resolution_s``, the way ``averaging`` says to.

    ``averaging`` is one of:

    ``"average"``
        Mean over each window. The resulting stamps are window centres.
    ``"instantaneous"``
        Nearest sample to each window centre - **not** a mean. A model that reports a
        snapshot must be compared against a snapshot, or the observations are smoothed
        and the model is penalised for variability the comparison has removed.
    ``"steady-state"``
        A single mean over the whole frame, returned as one row.

    ``by`` names the columns to group on (e.g. ``"turbine"``) before resampling.
    """
    if averaging not in ("average", "instantaneous", "steady-state"):
        raise ValueError(f"unknown averaging {averaging!r}")
    frame = frame.copy()
    frame[time] = pd.to_datetime(frame[time])
    values = ([value] if isinstance(value, str) else
              list(value) if value is not None else
              [c for c in frame.columns
               if c != time and pd.api.types.is_numeric_dtype(frame[c])])
    keys = [by] if isinstance(by, str) else list(by) if by else []

    if averaging == "steady-state":
        if keys:
            out = frame.groupby(keys, observed=True)[values].mean().reset_index()
        else:
            out = frame[values].mean().to_frame().T
        out[time] = frame[time].mean()
        return out

    rule = pd.Timedelta(seconds=resolution_s)
    half = rule / 2

    def _one(block: pd.DataFrame) -> pd.DataFrame:
        block = block.set_index(time).sort_index()
        if averaging == "average":
            # Resample left-labelled, then shift by half a window, so that every stamp
            # this function returns is the CENTRE of its window - the convention the
            # observation files use.
            out = block[values].resample(rule, label="left", closed="left").mean()
            out.index = out.index + half
        else:
            # A snapshot is compared against a snapshot: take the nearest sample to each
            # window centre, never a mean over the window.
            centres = pd.date_range(
                block.index.min().floor(rule) + half,
                block.index.max().ceil(rule) - half,
                freq=rule,
            )
            out = (block[values].astype(float)
                                .reindex(centres, method="nearest", tolerance=half))
        return out.rename_axis(time).reset_index()

    if keys:
        pieces = []
        for key, block in frame.groupby(keys, observed=True, sort=False):
            piece = _one(block)
            for name, value_ in zip(keys, key if isinstance(key, tuple) else (key,),
                                    strict=True):
                piece[name] = value_
            pieces.append(piece)
        out = (pd.concat(pieces, ignore_index=True)[keys + [time] + values]
               if pieces else pd.DataFrame(columns=keys + [time] + values))
    else:
        out = _one(frame)

    if label != "center":
        # Everything above is centre-labelled; move it if the caller wants otherwise.
        out[time] = out[time] - half if label == "start" else out[time] + half
    return out


def match(observed: pd.DataFrame, modelled: pd.DataFrame, *, resolution_s: float,
          averaging: str, value_observed: str = "power_kw",
          value_modelled: str = "power_kw", time: str = "time",
          by: str | list[str] | None = "turbine",
          submission_label: str = SUBMISSION_LABEL_DEFAULT) -> pd.DataFrame:
    """Align one submission against the observations on its own time base.

    This is the function Part 2 Sect. 4's rule lives in. The observations are resampled
    to the submission's native resolution and averaging; the submission's stamps are
    moved onto the window-centre convention; the two are joined exactly.

    Returns a frame with ``time``, the grouping columns, ``observed`` and ``modelled``.
    """
    obs = resample(observed, resolution_s, averaging, time=time,
                   value=value_observed, by=by)
    obs = obs.rename(columns={value_observed: "observed"})

    mod = modelled.copy()
    mod[time] = _to_centre(pd.to_datetime(mod[time]), resolution_s, submission_label)
    mod = mod.rename(columns={value_modelled: "modelled"})

    keys = ([time] + ([by] if isinstance(by, str) else list(by))) if by else [time]
    cols = keys + ["modelled"]
    return obs.merge(mod[cols], on=keys, how="inner")


# --------------------------------------------------------------------------------------
# SCADA conditioning
# --------------------------------------------------------------------------------------

def filter_scada(scada: pd.DataFrame, *, drop_curtailed: bool = True,
                 drop_shut_down: bool = True, power: str = "power_kw") -> pd.DataFrame:
    """Apply the benchmark's availability and curtailment filtering.

    Part 1 Sect. 2: the SCADA was QC'd with OpenOA - normal operation is a nacelle wind
    speed in [3, 25] m/s and power in [1, 102] % of rated - and a binary ``curtailment``
    flag marks derated operation, identified from the power/blade-pitch relationship.
    Three turbines were shut down for the whole day.

    Curtailed samples are set to NaN rather than dropped, so that the time axis of every
    turbine stays the same length and a mean over turbines is not quietly taken over a
    different population at each step.
    """
    frame = scada.copy()
    if drop_shut_down:
        frame = frame[~frame.turbine.isin(SHUT_DOWN_TURBINES)]
    if drop_curtailed and "curtailment" in frame.columns:
        frame.loc[frame.curtailment > 0, power] = np.nan
    return frame.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Error metrics
# --------------------------------------------------------------------------------------

def bias_pct(observed, modelled) -> float:
    """Percentage bias, ``100 * mean(modelled - observed) / mean(observed)``.

    Normalised by the **mean observed** value rather than computed per sample, so that
    time steps where the turbine produced almost nothing cannot blow the metric up.
    """
    obs = np.asarray(observed, dtype=float)
    mod = np.asarray(modelled, dtype=float)
    keep = np.isfinite(obs) & np.isfinite(mod)
    if keep.sum() == 0:
        return np.nan
    denominator = obs[keep].mean()
    if denominator == 0:
        return np.nan
    return 100.0 * (mod[keep] - obs[keep]).mean() / denominator


def mae(observed, modelled) -> float:
    """Mean absolute error, in the units of the inputs (kW for power)."""
    obs = np.asarray(observed, dtype=float)
    mod = np.asarray(modelled, dtype=float)
    keep = np.isfinite(obs) & np.isfinite(mod)
    if keep.sum() == 0:
        return np.nan
    return float(np.abs(mod[keep] - obs[keep]).mean())


def mae_pct_of_nameplate(observed, modelled,
                         nameplate_mw: float = KING_PLAINS_NAMEPLATE_MW) -> float:
    """MAE as a percentage of nameplate - the paper's "~11 % / ~14 %" phrasing."""
    value = mae(observed, modelled)
    return np.nan if not np.isfinite(value) else 100.0 * value / (nameplate_mw * 1000.0)


def correlation(observed, modelled) -> float:
    """Pearson correlation coefficient, NaN-safe."""
    obs = np.asarray(observed, dtype=float)
    mod = np.asarray(modelled, dtype=float)
    keep = np.isfinite(obs) & np.isfinite(mod)
    if keep.sum() < 3:
        return np.nan
    if obs[keep].std() == 0 or mod[keep].std() == 0:
        return np.nan
    return float(np.corrcoef(obs[keep], mod[keep])[0, 1])


def farm_total(frame: pd.DataFrame, *, value: str = "power_kw", time: str = "time",
               turbines: set[str] | None = None) -> pd.DataFrame:
    """Sum over turbines at each time step, over **only** the turbines present.

    Part 2, captions of Figs. 2, 13 and 14: for a submission that modelled a subset of
    the farm, the observed total is taken over the same subset. Pass the modelled frame's
    turbine set as ``turbines`` when totalling the observations, and the two totals are
    comparable; forget to, and a 32-turbine LES is compared against an 88-turbine farm.

    ``min_count=1`` keeps an all-NaN step as NaN rather than silently becoming 0.
    """
    block = frame if turbines is None else frame[frame.turbine.isin(turbines)]
    total = (block.groupby(time, observed=True)[value]
                  .sum(min_count=1)
                  .rename(value)
                  .reset_index())
    total["n_turbines"] = (block.groupby(time, observed=True)[value]
                                .count().to_numpy())
    return total


def turbine_metrics(matched: pd.DataFrame, *, by: str = "turbine") -> pd.DataFrame:
    """Per-turbine bias and MAE from a :func:`match` result.

    The per-turbine table behind Part 2 Figs. 6, 7, 15, 16, 17 and 18.
    """
    rows = []
    for turbine, block in matched.groupby(by, observed=True, sort=False):
        rows.append({
            by: turbine,
            "bias_pct": bias_pct(block.observed, block.modelled),
            "mae_kw": mae(block.observed, block.modelled),
            "mae_pct_nameplate": mae_pct_of_nameplate(block.observed, block.modelled),
            "correlation": correlation(block.observed, block.modelled),
            "n": int((np.isfinite(block.observed) & np.isfinite(block.modelled)).sum()),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Power ratios - Part 2 Figs. 11, 12 and S10-S15
# --------------------------------------------------------------------------------------

def power_ratio(frame: pd.DataFrame, waked: str, reference: str, *,
                value: str = "power_kw", time: str = "time") -> pd.DataFrame:
    """``power(waked) / power(reference)`` as a time series.

    Part 2 Sect. 4.1: "each ratio is defined with a waked turbine in the numerator and an
    upwind turbine (located in the southernmost row) in the denominator". Dividing by an
    upwind turbine removes the inflow error the whole paper is about, leaving the wake
    dynamics - which is why these correlations are informative where the raw power
    correlations are not.
    """
    wide = frame.pivot_table(index=time, columns="turbine", values=value, aggfunc="mean")
    if waked not in wide.columns or reference not in wide.columns:
        return pd.DataFrame(columns=[time, "ratio"])
    denominator = wide[reference].replace(0.0, np.nan)
    out = (wide[waked] / denominator).rename("ratio").reset_index()
    return out.replace([np.inf, -np.inf], np.nan)


def power_ratio_correlation(observed: pd.DataFrame, modelled: pd.DataFrame,
                            pairs: list[tuple[int, int]], *, resolution_s: float,
                            averaging: str, value: str = "power_kw",
                            time: str = "time",
                            submission_label: str = SUBMISSION_LABEL_DEFAULT
                            ) -> pd.DataFrame:
    """Pearson r between observed and modelled power ratios, one row per turbine pair.

    ``pairs`` is ``[(waked, reference), ...]`` using the paper's short turbine numbers.
    """
    from .registry import turbine_id

    rows = []
    for waked, reference in pairs:
        w, r = turbine_id(waked), turbine_id(reference)
        obs_ratio = power_ratio(observed, w, r, value=value, time=time)
        mod_ratio = power_ratio(modelled, w, r, value=value, time=time)
        if obs_ratio.empty or mod_ratio.empty:
            rows.append(dict(waked=waked, reference=reference,
                             pair=f"{waked}/{reference}", correlation=np.nan, n=0))
            continue
        joined = match(
            obs_ratio, mod_ratio, resolution_s=resolution_s, averaging=averaging,
            value_observed="ratio", value_modelled="ratio", time=time, by=None,
            submission_label=submission_label,
        )
        rows.append(dict(
            waked=waked, reference=reference, pair=f"{waked}/{reference}",
            correlation=correlation(joined.observed, joined.modelled),
            n=len(joined),
        ))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Terrain
# --------------------------------------------------------------------------------------

#: The upstream sector of the relative-elevation metric (Part 1 Eq. 1, Part 2 Eq. 3).
UPSTREAM_RADIUS_M = 1000.0
UPSTREAM_ARC_DEG = 45.0


def relative_elevation(turbines: pd.DataFrame, terrain: pd.DataFrame,
                       wind_direction_deg: float, *, radius_m: float = UPSTREAM_RADIUS_M,
                       arc_deg: float = UPSTREAM_ARC_DEG) -> pd.DataFrame:
    """``dz_rel = z_turbine - mean(z_upstream)`` for every turbine.

    Part 2 Eq. (3): ``z_upstream`` is the mean terrain elevation within a sector of
    ``radius_m`` and ``arc_deg``, centred on the direction the wind is coming *from*.
    A negative value means the turbine sits lower than the terrain it sees upwind.

    ``terrain`` must carry ``x_m``, ``y_m`` and ``elevation_m``; ``turbines`` must carry
    ``x_m``, ``y_m`` and ``elevation_m``.
    """
    tx = terrain.x_m.to_numpy()
    ty = terrain.y_m.to_numpy()
    tz = terrain.elevation_m.to_numpy()
    half_arc = arc_deg / 2.0

    out = []
    for row in turbines.itertuples():
        dx, dy = tx - row.x_m, ty - row.y_m
        distance = np.hypot(dx, dy)
        near = (distance <= radius_m) & (distance > 0)
        if not near.any():
            out.append(np.nan)
            continue
        # Bearing from the turbine to each cell, compared against the direction the
        # wind blows FROM: the upstream sector is the one the flow arrives through.
        cell_bearing = np.degrees(np.arctan2(dx[near], dy[near])) % 360.0
        inside = np.abs(angular_difference_deg(cell_bearing, wind_direction_deg)) <= half_arc
        out.append(row.elevation_m - tz[near][inside].mean() if inside.any() else np.nan)

    result = turbines.copy()
    result["dz_rel_m"] = out
    result["wind_direction_deg"] = wind_direction_deg
    return result


def sample_terrain(terrain: pd.DataFrame, x_m, y_m) -> np.ndarray:
    """Nearest-cell terrain elevation at the given local-frame positions."""
    tx = terrain.x_m.to_numpy()
    ty = terrain.y_m.to_numpy()
    tz = terrain.elevation_m.to_numpy()
    x = np.atleast_1d(np.asarray(x_m, dtype=float))
    y = np.atleast_1d(np.asarray(y_m, dtype=float))
    out = np.empty(x.shape, dtype=float)
    for i, (xi, yi) in enumerate(zip(x, y, strict=True)):
        out[i] = tz[np.argmin(np.hypot(tx - xi, ty - yi))]
    return out


# --------------------------------------------------------------------------------------
# Stability
# --------------------------------------------------------------------------------------

def stability_series(sonic: pd.DataFrame, *, site: str = "A1", time: str = "time",
                     column: str = "obukhov_length_m") -> pd.DataFrame:
    """Stability class through the day, from the Site A1 sonic Obukhov length.

    Both papers classify stability this way. The thresholds are ours, not theirs - see
    :data:`awaken_benchmark.registry.STABILITY_L_BOUND_M`.
    """
    block = sonic[sonic.site == site].copy() if "site" in sonic.columns else sonic.copy()
    block = block[[time, column]].dropna().sort_values(time)
    block["stability"] = classify_stability(block[column])
    return block.reset_index(drop=True)


def restrict_to_case_day(frame: pd.DataFrame, time: str = "time") -> pd.DataFrame:
    """Keep only the benchmark day. Several observation files also carry 23 August."""
    stamps = pd.to_datetime(frame[time])
    day = pd.Timestamp(CASE_DATE)
    return frame[(stamps >= day) & (stamps < day + pd.Timedelta(days=1))].reset_index(
        drop=True
    )
