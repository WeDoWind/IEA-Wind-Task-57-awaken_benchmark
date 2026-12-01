"""The figures of Bodini et al. (2026) Part 2, each one a short recipe.

Every function here is a handful of calls to :mod:`awaken_benchmark.plots`, so that the interesting
part - which data, which encoding - is visible at a glance and you can write your own
variant in a notebook cell without opening this file.

**They all take their data as the first argument**, defaulting to the packaged tables::

    figures.turbine_bias_map()                  # the packaged data
    figures.turbine_bias_map(my_metrics)        # a frame you filtered, or extended

That is the seam for comparing your own results: build a frame with the same columns
(see :mod:`awaken_benchmark.contribute`), concatenate, pass it in.

Missing modelled layers
-----------------------
The participants' submissions are not published (see :func:`awaken.coverage`). Every
figure here still draws, because every one of them has an observational layer that the
packaged data supports in full; the modelled layer is simply absent, and each figure says
so in its subtitle rather than looking complete. Pass a modelled frame - your own, or the
archive's once it exists - and the same recipe fills in.

Figure map
----------
=====================================  ================================================
``layout_map``                          Fig. 1
``farm_power_timeseries(phase=...)``    Figs. 2 (Phase 1), 13 (Phase 2), 14 (Phase 3)
``inflow_profiles``                     Fig. 3
``deficit_profiles``                    Fig. 4
``inflow_turbine_power``                Fig. 5
``turbine_bias_map(phase=...)``         Figs. 6, 15, 16
``turbine_mae_map(phase=...)``          Figs. 7, 17, 18
``mae_vs_terrain``                      Fig. 8 (and S1-S4 by stability)
``inflow_vs_waked_mae``                 Fig. 9 (and S6, S7)
``bias_mae_histograms``                 Fig. 10 (and S8, S9)
``power_ratio_correlations``            Figs. 11, 12 (and S5, S10-S15)
``mae_change_across_phases``            Fig. 19
=====================================  ================================================
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import data, metrics, plots, style
from .registry import (
    CASE_DATE,
    DEFICIT_PAIR,
    INFLOW_ROW,
    INFLOW_TURBINES_HIGHLIGHTED,
    NACELLE_LIDAR_TURBINE,
    SUBMISSIONS,
    excluded_ids,
    turbine_pairs,
)

__all__ = [
    "bias_mae_histograms",
    "deficit_profiles",
    "farm_power_timeseries",
    "inflow_profiles",
    "inflow_turbine_power",
    "inflow_vs_waked_mae",
    "layout_map",
    "mae_change_across_phases",
    "mae_vs_terrain",
    "power_ratio_correlations",
    "turbine_bias_map",
    "turbine_mae_map",
    "turbine_metrics",
]

#: The moment Part 2 Figs. 3 and 4 examine: the low-level jet interacting with the rotor
#: layer, at the deepest point of the stable night.
PROFILE_TIME = f"{CASE_DATE} 06:00"

NO_MODELS = "No modelled layer: the participants' submissions are not available."


# --------------------------------------------------------------------------------------
# resolving arguments
# --------------------------------------------------------------------------------------

def _modelled(frame: pd.DataFrame | None, phase: int | None = None) -> pd.DataFrame | None:
    """The caller's modelled frame, the packaged one if it exists, or ``None``."""
    if frame is not None:
        return frame if phase is None else frame[frame.phase == phase]
    if not data.have_modelled_results():
        return None
    return data.modelled_power(phase=phase)


def _note(modelled: pd.DataFrame | None, text: str = "") -> str:
    """Subtitle that says whether a modelled layer is present, and whose it is.

    A model brought in by the reader - the Participant 2 re-run included - is named by its
    label.
    """
    if modelled is None or modelled.empty:
        return f"{text} {NO_MODELS}".strip()
    ids = list(modelled.submission_id.unique())
    brought = [i for i in ids if i not in SUBMISSIONS]
    if brought:
        labels = (modelled.drop_duplicates("submission_id").set_index("submission_id")
                  .label.reindex(brought).fillna(pd.Series(brought, index=brought)))
        return f"{text} Modelled: {', '.join(labels)}.".strip()
    n = len(ids)
    return f"{text} {n} submission{'s' if n != 1 else ''}.".strip()


def _meta(frame: pd.DataFrame, submission_id: str, phase: int) -> pd.Series:
    """Metadata for one submission: from the frame if it carries it, else the registry.

    A contributed submission is not in the packaged registry, so looking it up there
    would raise. Frames built by :func:`awaken_benchmark.contribute.submission` carry their own
    ``resolution_s``, ``averaging``, ``label`` and ``model_class``, and those win.
    """
    block = frame[frame.submission_id == submission_id]
    needed = ("label", "model_class", "resolution_s", "averaging")
    if all(column in block.columns for column in needed):
        carried = [*needed] + [c for c in ("participant", "submission_label")
                               if c in block.columns]
        return block.iloc[0][carried]
    registry = data.submissions(phase=phase).set_index("submission_id")
    if submission_id in registry.index:
        return registry.loc[submission_id]
    raise KeyError(
        f"{submission_id!r} is not in the Phase {phase} registry and the frame does "
        f"not carry {needed}. Build contributed frames with "
        "awaken_benchmark.contribute.submission(), which stamps them on."
    )


def _match(observed: pd.DataFrame, block: pd.DataFrame, meta: pd.Series,
           submission_id: str, by: str | None = "turbine") -> pd.DataFrame:
    """metrics.match for one submission, honouring any label convention it carries.

    An empty result is reported rather than returned quietly: the usual cause is a
    timestamp-labelling mismatch, which would otherwise show up as a blank panel much
    later and be read as "this model has no data".
    """
    matched = metrics.match(
        observed, block, resolution_s=meta.resolution_s, averaging=meta.averaging,
        by=by,
        submission_label=(meta.submission_label if "submission_label" in meta
                          else metrics.SUBMISSION_LABEL_DEFAULT),
    )
    if matched.empty:
        warnings.warn(
            f"{submission_id}: no overlap between the observations and the submission "
            f"after matching at {meta.resolution_s} s ({meta.averaging}). The usual "
            "cause is a timestamp-labelling mismatch - see metrics.match's "
            "'submission_label'.",
            stacklevel=3,
        )
    return matched


def _observed_power(phase: int, drop_curtailed: bool = True) -> pd.DataFrame:
    """SCADA for a phase, filtered and restricted to the case day.

    Phase 1 was blind, so there is no Phase 1 SCADA; its figures are scored against the
    same measurements the other phases use, which is what the paper does too.
    """
    scada = data.scada(phase=3 if phase == 1 else phase)
    return metrics.restrict_to_case_day(
        metrics.filter_scada(scada, drop_curtailed=drop_curtailed)
    )


# --------------------------------------------------------------------------------------
# Fig. 1 - the layout
# --------------------------------------------------------------------------------------

def layout_map(turbines: pd.DataFrame | None = None, sites: pd.DataFrame | None = None,
               terrain: pd.DataFrame | None = None, *, show_terrain: bool = True
               ) -> go.Figure:
    """Fig. 1 - King Plains, Armadillo Flats, the observation sites and the terrain.

    The turbines the paper singles out are ringed: the two inflow turbines of Fig. 5, and
    the nacelle-lidar turbine E06 whose rotor centre defines the wake template's frame.
    """
    turbines = data.turbines(farm=None) if turbines is None else turbines
    sites = data.sites() if sites is None else sites

    fig = plots.figure(
        "King Plains and Armadillo Flats",
        "24 August 2023. Local frame centred on the King Plains turbine centroid.",
        height=680, xaxis_title="east of farm centre (m)",
        yaxis_title="north of farm centre (m)",
    )

    if show_terrain:
        grid = data.terrain() if terrain is None else terrain
        coarse = grid.iloc[::4]
        fig.add_trace(go.Scattergl(
            x=coarse.x_m, y=coarse.y_m, mode="markers", name="terrain",
            marker=dict(color=coarse.elevation_m, colorscale=style.TERRAIN_COLORSCALE,
                        size=2, opacity=0.5, showscale=True,
                        colorbar=dict(title=dict(text="elevation<br>m", font=dict(size=11)),
                                      thickness=11, len=0.4, x=1.015, y=0.22,
                                      outlinewidth=0, tickfont=dict(size=10))),
            hoverinfo="skip", showlegend=False,
        ))

    for farm, colour, size in (("Armadillo Flats", style.INK["muted"], 5),
                               ("King Plains", style.INK["primary"], 7)):
        block = turbines[turbines.farm == farm].dropna(subset=["x_m"])
        fig.add_trace(go.Scatter(
            x=block.x_m, y=block.y_m, mode="markers", name=f"{farm} ({len(block)})",
            marker=dict(color=colour, size=size,
                        line=dict(width=1, color=style.INK["surface"])),
            customdata=np.stack([block.turbine.astype(str),
                                 block.alias.astype(str)], axis=-1),
            hovertemplate="%{customdata[0]}<br>%{customdata[1]}<extra></extra>",
        ))

    fig.add_trace(go.Scatter(
        x=sites.x_m, y=sites.y_m, mode="markers+text", name="observation site",
        text=sites.site, textposition="top center",
        textfont=dict(size=10, color=style.INK["secondary"]),
        marker=dict(color=style.OBSERVED, size=11, symbol="star",
                    line=dict(width=1, color=style.INK["surface"])),
        customdata=sites.region,
        hovertemplate="Site %{text}<br>%{customdata}<extra></extra>",
    ))

    king_plains = turbines[turbines.farm == "King Plains"]
    plots.highlight_turbines(fig, king_plains, INFLOW_TURBINES_HIGHLIGHTED,
                             colour=style.colour("Engineering"),
                             name="inflow turbines (Fig. 5)")
    e06 = king_plains[king_plains.turbine == NACELLE_LIDAR_TURBINE]
    plots.highlight_turbines(fig, e06, e06.turbine_number.tolist(),
                             colour=style.colour("LES"), name="E06 (nacelle lidar)")

    fig.update_yaxes(scaleanchor="x", scaleratio=1)
    return fig


# --------------------------------------------------------------------------------------
# Figs. 2, 13, 14 - farm power time series
# --------------------------------------------------------------------------------------

def farm_power_timeseries(modelled: pd.DataFrame | None = None, *, phase: int = 1,
                          observed: pd.DataFrame | None = None) -> go.Figure:
    """Figs. 2 / 13 / 14 - total King Plains power through the day, per submission.

    Each panel totals over **only the turbines that submission modelled**, and the
    observed trace in that panel is totalled over the same turbines - the caption's
    "for submissions modeling only a subset of the turbines" rule, implemented in
    :func:`~awaken_benchmark.metrics.farm_total`.
    """
    observed = _observed_power(phase) if observed is None else observed
    modelled = _modelled(modelled, phase)

    if modelled is None or modelled.empty:
        total = metrics.farm_total(observed)
        fig = plots.figure(
            f"King Plains total power - Phase {phase}",
            _note(None, f"{CASE_DATE} UTC, observations at 10 min."),
            height=420, xaxis_title="time (UTC)", yaxis_title="farm power (MW)",
        )
        coarse = metrics.resample(total, 600, "average", value="power_kw")
        plots.observed(fig, coarse.time, coarse.power_kw / 1000.0, unit="MW")
        return fig

    fig = plots.grid(modelled, f"King Plains total power - Phase {phase}",
                     _note(modelled, f"{CASE_DATE} UTC."),
                     n_cols=4, panel_height=200, shared_x=True)
    for submission_id, block in modelled.groupby("submission_id", sort=False):
        row = _meta(modelled, submission_id, phase)
        turbines = set(block.turbine)
        matched = _match(metrics.farm_total(observed, turbines=turbines),
                         metrics.farm_total(block, turbines=turbines),
                         row, submission_id, by=None)
        at = fig._awaken_panels[submission_id]
        plots.observed(fig, matched.time, matched.observed / 1000.0, unit="MW",
                       legend=(at == (1, 1)), row=at[0], col=at[1])
        fig.add_trace(go.Scatter(
            x=matched.time, y=matched.modelled / 1000.0, mode="lines",
            name=str(row.label), showlegend=False,
            line=dict(color=style.colour(row.model_class), width=1.6),
            hovertemplate=f"{row.label}<br>%{{x|%H:%M}}<br>%{{y:.1f}} MW<extra></extra>",
        ), row=at[0], col=at[1])
    style.class_legend(fig, list(modelled.model_class.unique()), mode="lines")
    fig.update_yaxes(title_text="MW", col=1)
    return fig


# --------------------------------------------------------------------------------------
# Figs. 3, 4 - vertical profiles at 06:00 UTC
# --------------------------------------------------------------------------------------

#: The observed profiles are 10 min window averages, stamped at the window centre.
PROFILE_WINDOW_S = 600.0


def _window(start: str | pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """``"06:00"`` -> the 10 min window [06:00, 06:10): its start and its centre stamp.

    The paper says only "06:00 UTC". Taken as a window *start*, it is the template's own
    convention and the observations have a stamp for it (06:05); taken as a centre, there
    is no observed stamp at all, and the two windows either side of it are equally near.
    """
    start = pd.Timestamp(start)
    return start, start + pd.Timedelta(seconds=PROFILE_WINDOW_S / 2)


def _observed_profile(site: str, start: pd.Timestamp) -> pd.DataFrame:
    """The spliced observed profile at one site for one 10 min window.

    Profiling lidar at and below 100 m, scanning lidar above (Part 2, Figs. 3 and 4) - both
    from the **same** window, the one centred at ``start`` + 5 min.
    """
    _, centre = _window(start)
    frame = data.lidar_profiles(site=site, resolution="10min")
    if frame.empty:
        return frame
    at = frame[(frame.time == centre) & frame.wind_speed_ms.notna()]
    # Profiling lidar owns <= 100 m, scanning lidar above it (Part 2, Figs. 3 and 4).
    keep = (((at.instrument == "profiling lidar") & (at.height_m <= 100))
            | ((at.instrument == "scanning lidar") & (at.height_m > 100)))
    # Each phase's archive repeats the same measurements; keep one row per height.
    return (at[keep].sort_values(["height_m", "phase"])
                    .drop_duplicates("height_m")
                    .reset_index(drop=True))


def _modelled_profile(modelled: pd.DataFrame, site: str, start: pd.Timestamp,
                      phase: int) -> pd.DataFrame:
    """Each submission's profile at ``site`` for the same window as the observed one.

    A model's stamps are put on the observations' window-centre convention first, using
    the submission's own resolution and ``submission_label`` - the same rule the power
    figures use. A model at 10 min or finer is averaged over the observed window; a
    coarser one contributes the window that contains it.
    """
    first, centre = _window(start)
    rows = []
    at_site = modelled[modelled.site == site]
    for submission_id, block in at_site.groupby("submission_id", sort=False):
        meta = _meta(modelled, submission_id, phase)
        label = (meta.submission_label if "submission_label" in meta
                 else metrics.SUBMISSION_LABEL_DEFAULT)
        centres = metrics._to_centre(block.time, meta.resolution_s, label)
        if meta.resolution_s <= PROFILE_WINDOW_S:
            inside = (centres >= first) & (centres < first + pd.Timedelta(
                seconds=PROFILE_WINDOW_S))
        else:
            inside = (centres - centre).abs() <= pd.Timedelta(seconds=meta.resolution_s / 2)
        chosen = block[inside.to_numpy()]
        if chosen.empty:
            warnings.warn(f"{submission_id}: no profile at Site {site} for the window "
                          f"starting {first:%H:%M}", stacklevel=3)
            continue
        values = [c for c in chosen.columns if c.endswith(("_ms", "_deg", "_pct", "_m2s2"))]
        profile = chosen.groupby("height_m", as_index=False)[values].mean()
        for column in ("submission_id", "label", "model_class", "participant"):
            profile[column] = meta[column] if column in meta else submission_id
        rows.append(profile)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def inflow_profiles(modelled: pd.DataFrame | None = None, *, phase: int = 1,
                    site: str = "A1", at: str = PROFILE_TIME,
                    observed: pd.DataFrame | None = None) -> go.Figure:
    """Fig. 3 - modelled and observed wind speed profiles at Site A1, 06:00 UTC.

    ``modelled`` is a profile frame - :func:`awaken_benchmark.contribute.inflow_from_template`
    reads one from the benchmark's inflow template - and each submission is drawn for the
    same 10 min window as the observations. The observed profile splices two instruments
    - profiling lidar at and below 100 m, scanning lidar above - and the discontinuity at
    the hand-off is left visible because the paper is explicit that it is measurement
    uncertainty, not a feature of the flow.

    Meteodyn WT is excluded, for the reason recorded in
    :func:`~awaken_benchmark.registry.exclusions`, not hard-coded here.
    """
    start, _ = _window(at)
    observed = _observed_profile(site, start) if observed is None else observed
    modelled = _modelled(modelled, phase)
    if modelled is not None:
        modelled = modelled[~modelled.submission_id.isin(excluded_ids("profiles"))]
        modelled = _modelled_profile(modelled, site, start, phase)

    end = start + pd.Timedelta(seconds=PROFILE_WINDOW_S)
    fig = plots.figure(
        f"Wind speed profile at Site {site} - {start:%H:%M}-{end:%H:%M} UTC, Phase {phase}",
        _note(modelled, "Profiling lidar to 100 m, scanning lidar above."),
        height=520, xaxis_title="wind speed (m/s)", yaxis_title="height a.g.l. (m)",
    )
    for instrument in ("profiling lidar", "scanning lidar"):
        plots.observed_profile(fig, observed, "wind_speed_ms", instrument=instrument,
                               name=f"Observed ({instrument})")
    if modelled is not None and not modelled.empty:
        plots.profile(fig, modelled, "wind_speed_ms", legend=True)
        style.class_legend(fig, list(modelled.model_class.unique()), mode="lines")
    return fig


def deficit_profiles(modelled: pd.DataFrame | None = None, *, phase: int = 1,
                     at: str = PROFILE_TIME) -> go.Figure:
    """Fig. 4 - wind speed deficit, Site H minus Site A1, at 06:00 UTC.

    Site H sits about 22 rotor diameters downwind. The observed profile shows a deficit
    aloft and an acceleration near the surface - the terrain- and farm-induced lifting of
    the low-level jet that Part 1 identified, which most submissions could not reproduce.

    A submission is drawn only if it reports both sites: Site H is in the benchmark's wake
    template, Site A1 in its inflow template.
    """
    start, _ = _window(at)
    downwind, upwind = DEFICIT_PAIR
    far = _observed_profile(downwind, start)
    near = _observed_profile(upwind, start)
    deficit = far.merge(near, on=["height_m", "instrument"], suffixes=("_h", "_a1"))
    deficit["wind_speed_ms"] = deficit.wind_speed_ms_h - deficit.wind_speed_ms_a1

    modelled = _modelled(modelled, phase)
    if modelled is not None:
        modelled = modelled[~modelled.submission_id.isin(excluded_ids("deficit"))]
        far_m = _modelled_profile(modelled, downwind, start, phase)
        near_m = _modelled_profile(modelled, upwind, start, phase)
        if far_m.empty or near_m.empty:
            modelled = None
        else:
            modelled = far_m.merge(
                near_m, on=["submission_id", "label", "model_class", "participant",
                            "height_m"], suffixes=("_h", "_a1"))
            modelled["wind_speed_ms"] = modelled.wind_speed_ms_h - modelled.wind_speed_ms_a1

    end = start + pd.Timedelta(seconds=PROFILE_WINDOW_S)
    fig = plots.figure(
        f"Wind speed deficit, Site {downwind} minus Site {upwind} - "
        f"{start:%H:%M}-{end:%H:%M} UTC, Phase {phase}",
        _note(modelled, "Negative is a deficit; positive is an acceleration."),
        height=520, xaxis_title="wind speed difference (m/s)",
        yaxis_title="height a.g.l. (m)",
    )
    for instrument in ("profiling lidar", "scanning lidar"):
        plots.observed_profile(fig, deficit, "wind_speed_ms", instrument=instrument,
                               name=f"Observed ({instrument})")
    plots.reference_line(fig, 0.0, axis="x", name="no difference")
    if modelled is not None and not modelled.empty:
        plots.profile(fig, modelled, "wind_speed_ms", legend=True)
        style.class_legend(fig, list(modelled.model_class.unique()), mode="lines")
    return fig


# --------------------------------------------------------------------------------------
# Fig. 5 - the two inflow turbines
# --------------------------------------------------------------------------------------

def inflow_turbine_power(modelled: pd.DataFrame | None = None, *, phase: int = 1,
                         turbines: tuple[int, ...] = INFLOW_TURBINES_HIGHLIGHTED,
                         observed: pd.DataFrame | None = None) -> go.Figure:
    """Fig. 5 - power at turbines 64 and 71, the "inflow error floor".

    Both sit in the southernmost row and neither is waked by King Plains under the
    southerly flow, so the spread between them is inflow heterogeneity alone. The paper's
    point is that they differ - turbine 71 out-produces 64 by about 1 MW between 08:00
    and 09:00 - while most submissions predict them as nearly identical.
    """
    from .registry import turbine_id

    observed = _observed_power(phase) if observed is None else observed
    modelled = _modelled(modelled, phase)
    wanted = [turbine_id(t) for t in turbines]

    fig = plots.figure(
        "Power at the two inflow turbines",
        _note(modelled, f"Turbines {' and '.join(str(t) for t in turbines)}, "
                        f"{CASE_DATE} UTC, observations at 10 min."),
        height=430, xaxis_title="time (UTC)", yaxis_title="turbine power (kW)",
    )
    for number, name in zip(turbines, wanted, strict=True):
        block = observed[observed.turbine == name]
        coarse = metrics.resample(block, 600, "average", value="power_kw")
        plots.observed(fig, coarse.time, coarse.power_kw, unit="kW",
                       name=f"Turbine {number} (observed)",
                       alt=(number != turbines[0]),
                       dash=None if number == turbines[0] else "dash")
    if modelled is not None and not modelled.empty:
        block = modelled[modelled.turbine.isin(wanted)]
        plots.lines(fig, block, "time", "power_kw", unit="kW",
                    value_label="power", per_submission=True)
        style.class_legend(fig, list(block.model_class.unique()), mode="lines")
    return fig


# --------------------------------------------------------------------------------------
# Figs. 6, 7, 15-18 - the turbine maps
# --------------------------------------------------------------------------------------

def turbine_metrics(modelled: pd.DataFrame | None = None, *, phase: int = 1,
                    observed: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-turbine bias and MAE for every submission of a phase.

    The table behind Figs. 6, 7, 8, 9, 15, 16, 17 and 18. Each submission is matched
    against the observations on its own resolution and averaging convention.
    """
    observed = _observed_power(phase) if observed is None else observed
    modelled = _modelled(modelled, phase)
    if modelled is None or modelled.empty:
        return pd.DataFrame()

    layout = data.turbines()[["turbine", "turbine_number", "alias", "x_m", "y_m",
                              "elevation_m"]]
    rows = []
    for submission_id, block in modelled.groupby("submission_id", sort=False):
        meta = _meta(modelled, submission_id, phase)
        matched = _match(observed, block, meta, submission_id)
        if matched.empty:
            continue
        per_turbine = metrics.turbine_metrics(matched)
        per_turbine["submission_id"] = submission_id
        for column in ("label", "participant", "model_class"):
            per_turbine[column] = meta[column] if column in meta else submission_id
        per_turbine["phase"] = phase
        rows.append(per_turbine)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True).merge(layout, on="turbine", how="left")


def turbine_bias_map(frame: pd.DataFrame | None = None, *, phase: int = 1) -> go.Figure:
    """Figs. 6 / 15 / 16 - percentage bias per turbine, one panel per submission.

    The paper's southwest-to-northeast gradient lives here: positive bias in the
    southwest, negative in the northeast, in most submissions.
    """
    frame = turbine_metrics(phase=phase) if frame is None else frame
    return _metric_map(frame, "bias_pct", phase,
                       title=f"Percentage bias in turbine power - Phase {phase}",
                       unit="%", diverging=True)


def turbine_mae_map(frame: pd.DataFrame | None = None, *, phase: int = 1) -> go.Figure:
    """Figs. 7 / 17 / 18 - mean absolute error per turbine, one panel per submission."""
    frame = turbine_metrics(phase=phase) if frame is None else frame
    return _metric_map(frame, "mae_kw", phase,
                       title=f"Mean absolute error in turbine power - Phase {phase}",
                       unit="kW", diverging=False)


def _metric_map(frame: pd.DataFrame, column: str, phase: int, *, title: str, unit: str,
                diverging: bool) -> go.Figure:
    """Six of Part 2's figures are this: a turbine map per submission."""
    if frame is None or frame.empty:
        fig = plots.figure(title, NO_MODELS, height=520,
                           xaxis_title="east of farm centre (m)",
                           yaxis_title="north of farm centre (m)")
        layout = data.turbines().dropna(subset=["x_m"])
        fig.add_trace(go.Scatter(
            x=layout.x_m, y=layout.y_m, mode="markers", showlegend=False,
            marker=dict(color=style.INK["muted"], size=8),
            customdata=layout.turbine_number,
            hovertemplate="Turbine %{customdata}<extra>layout only</extra>",
        ))
        fig.update_yaxes(scaleanchor="x", scaleratio=1)
        return fig

    fig = plots.grid(frame, title, _note(frame, f"{CASE_DATE} UTC."),
                     n_cols=4, panel_height=215)
    plots.turbine_map(fig, frame, colour_by=column, unit=unit, diverging=diverging,
                      value_label=column.replace("_", " "))
    return fig


# --------------------------------------------------------------------------------------
# Fig. 8 - error against terrain
# --------------------------------------------------------------------------------------

def mae_vs_terrain(frame: pd.DataFrame | None = None, *, phase: int = 1,
                   wind_direction_deg: float | None = None) -> go.Figure:
    """Fig. 8 - turbine-level MAE against relative terrain elevation.

    ``dz_rel`` is the turbine's base elevation minus the mean elevation of a 1 km, 45
    degree sector upwind of it. The paper's finding is a prevalent *negative* correlation:
    turbines sitting lower than the terrain they see upwind are modelled worst, because
    that is where terrain-induced speed-up and wake recovery interact.

    ``wind_direction_deg`` defaults to the day's mean hub-height direction at Site A1.
    """
    frame = turbine_metrics(phase=phase) if frame is None else frame
    direction = (_mean_wind_direction() if wind_direction_deg is None
                 else wind_direction_deg)
    elevations = relative_elevation(wind_direction_deg=direction)

    if frame is None or frame.empty:
        fig = plots.figure(
            "Relative terrain elevation per turbine",
            f"{NO_MODELS} Upwind sector 1 km / 45 deg, centred on "
            f"{direction:.0f} deg.",
            height=460, xaxis_title="relative terrain elevation dz_rel (m)",
            yaxis_title="turbine count",
        )
        fig.add_trace(go.Histogram(
            x=elevations.dz_rel_m, nbinsx=24,
            marker=dict(color=style.INK["secondary"],
                        line=dict(width=1, color=style.INK["surface"])),
            hovertemplate="dz_rel %{x:.1f} m<br>%{y} turbines<extra></extra>",
            showlegend=False,
        ))
        plots.reference_line(fig, 0.0, axis="x", name="level with upwind terrain")
        return fig

    merged = frame.merge(elevations[["turbine", "dz_rel_m"]], on="turbine", how="left")
    fig = plots.grid(merged, f"Turbine MAE against relative terrain elevation - "
                             f"Phase {phase}",
                     _note(merged, f"Upwind sector 1 km / 45 deg at {direction:.0f} deg."),
                     n_cols=4, panel_height=215)
    plots.scatter(fig, merged, "dz_rel_m", "mae_kw", unit="kW", value_label="MAE",
                  x_label="dz_rel (m)", trend=True)
    fig.update_xaxes(title_text="dz_rel (m)")
    fig.update_yaxes(title_text="MAE (kW)", col=1)
    return fig


def relative_elevation(turbines: pd.DataFrame | None = None,
                       terrain: pd.DataFrame | None = None, *,
                       wind_direction_deg: float | None = None) -> pd.DataFrame:
    """``dz_rel`` per King Plains turbine - Part 2 Eq. (3), Part 1 Eq. (1)."""
    turbines = (data.turbines(operating_only=True) if turbines is None else turbines)
    turbines = turbines.dropna(subset=["x_m", "y_m", "elevation_m"])
    terrain = data.terrain() if terrain is None else terrain
    direction = (_mean_wind_direction() if wind_direction_deg is None
                 else wind_direction_deg)
    return metrics.relative_elevation(turbines, terrain, direction)


def _mean_wind_direction(site: str = "A1", height_m: float = 100.0) -> float:
    """Mean hub-height wind direction at a site over the benchmark day, as a vector mean.

    A scalar mean of directions is wrong whenever they straddle north; this averages the
    unit vectors, which is right everywhere.
    """
    frame = data.lidar_profiles(site=site, instrument="profiling lidar",
                                resolution="10min")
    frame = metrics.restrict_to_case_day(frame)
    frame = frame[(frame.height_m == height_m) & frame.wind_direction_deg.notna()]
    if frame.empty:
        return np.nan
    radians = np.radians(frame.wind_direction_deg.to_numpy())
    return float(np.degrees(np.arctan2(np.sin(radians).mean(),
                                       np.cos(radians).mean())) % 360.0)


# --------------------------------------------------------------------------------------
# Fig. 9 - inflow row against waked rows
# --------------------------------------------------------------------------------------

def inflow_vs_waked_mae(frame: pd.DataFrame | None = None, *, phase: int = 1
                        ) -> go.Figure:
    """Fig. 9 - MAE for the inflow row against the waked turbines.

    Across Phase 1 the paper reports a mean MAE above 300 kW (~11 % of nameplate) for
    inflow turbines and above 400 kW (~14 %) for waked ones. The gap is the share of the
    error that wake modelling can be blamed for; what is left is inflow and terrain.
    """
    frame = turbine_metrics(phase=phase) if frame is None else frame
    if frame is None or frame.empty:
        return plots.figure(
            f"Inflow against waked turbine MAE - Phase {phase}", NO_MODELS, height=380,
            xaxis_title="turbine group", yaxis_title="MAE (kW)",
        )

    frame = frame.copy()
    frame["group"] = np.where(frame.turbine_number.isin(INFLOW_ROW), "inflow", "waked")
    summary = (frame.groupby(["submission_id", "label", "model_class", "group"],
                             observed=True)["mae_kw"].mean().reset_index())

    fig = plots.figure(
        f"Inflow against waked turbine MAE - Phase {phase}",
        _note(frame, "One marker per submission; the bar is the mean over submissions."),
        height=460, xaxis_title="turbine group", yaxis_title="MAE (kW)",
    )
    for group in ("inflow", "waked"):
        block = summary[summary.group == group]
        fig.add_trace(go.Bar(
            x=[group], y=[block.mae_kw.mean()], name=f"{group} mean",
            marker=dict(color=style.INK["grid"],
                        line=dict(width=1, color=style.INK["muted"])),
            width=0.55, showlegend=False,
            hovertemplate=f"{group}: mean MAE %{{y:.0f}} kW<extra></extra>",
        ))
    for model_class, block in summary.groupby("model_class", observed=True):
        fig.add_trace(go.Scatter(
            x=block.group, y=block.mae_kw, mode="markers", name=str(model_class),
            marker=dict(color=style.colour(model_class), size=10,
                        symbol=style.symbol(model_class), opacity=0.85,
                        line=dict(width=1, color=style.INK["surface"])),
            customdata=block.label,
            hovertemplate="%{customdata}<br>MAE %{y:.0f} kW<extra></extra>",
        ))
    return fig


# --------------------------------------------------------------------------------------
# Fig. 10 - the histograms
# --------------------------------------------------------------------------------------

def bias_mae_histograms(frame: pd.DataFrame | None = None, *, phase: int = 1
                        ) -> go.Figure:
    """Fig. 10 - farm-averaged bias and MAE, one count per submission."""
    from plotly.subplots import make_subplots

    frame = turbine_metrics(phase=phase) if frame is None else frame
    if frame is None or frame.empty:
        return plots.figure(f"Farm-averaged bias and MAE - Phase {phase}", NO_MODELS,
                            height=380)

    per_submission = (frame.groupby(["submission_id", "label", "model_class"],
                                    observed=True)[["bias_pct", "mae_kw"]]
                           .mean().reset_index())

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=("(a) farm-averaged bias",
                                        "(b) farm-averaged MAE"))
    fig.update_layout(height=420,
                      title=f"Farm-averaged bias and MAE - Phase {phase}")
    plots.subtitle(fig, _note(frame, "One count per submission."))
    plots.histogram(fig, per_submission, "bias_pct", unit="%", value_label="bias",
                    row=1, col=1)
    plots.histogram(fig, per_submission, "mae_kw", unit="kW", value_label="MAE",
                    legend=False, row=1, col=2)
    fig.update_xaxes(title_text="bias (%)", row=1, col=1)
    fig.update_xaxes(title_text="MAE (kW)", row=1, col=2)
    fig.update_yaxes(title_text="submissions", row=1, col=1)
    return fig


# --------------------------------------------------------------------------------------
# Figs. 11, 12 - power-ratio correlations
# --------------------------------------------------------------------------------------

def power_ratio_correlations(modelled: pd.DataFrame | None = None, *, phase: int = 1,
                             sector: str = "east", stability: str | None = None
                             ) -> go.Figure:
    """Figs. 11 / 12 - correlation of observed and modelled power ratios.

    Dividing a waked turbine's power by an upwind turbine's removes the inflow error the
    rest of the paper is about, leaving wake dynamics. ``stability="stable"`` reproduces
    Fig. 12, where the correlations rise across the board.

    The turbine pairs are a documented reconstruction, not the paper's published list -
    see :func:`~awaken_benchmark.registry.turbine_pairs`.
    """
    observed = _observed_power(phase)
    if stability is not None:
        observed = _restrict_to_stability(observed, stability)
    modelled = _modelled(modelled, phase)
    pairs = turbine_pairs(data.turbines(), sector=sector)

    which = f"{sector}ern sector" + (f", {stability} only" if stability else "")
    if modelled is None or modelled.empty:
        return plots.figure(
            f"Power-ratio correlations - Phase {phase}, {which}",
            f"{NO_MODELS} {len(pairs)} turbine pairs (reconstructed).",
            height=380, xaxis_title="turbine pair",
        )

    rows = []
    for submission_id, block in modelled.groupby("submission_id", sort=False):
        meta = _meta(modelled, submission_id, phase)
        result = metrics.power_ratio_correlation(
            observed, block, pairs, resolution_s=meta.resolution_s,
            averaging=meta.averaging,
            submission_label=(meta.submission_label if "submission_label" in meta
                              else metrics.SUBMISSION_LABEL_DEFAULT),
        )
        result["submission_id"] = submission_id
        result["label"] = meta.label
        result["model_class"] = meta.model_class
        rows.append(result)
    table = pd.concat(rows, ignore_index=True)

    fig = plots.figure(
        f"Power-ratio correlations - Phase {phase}, {which}",
        _note(modelled, f"{len(pairs)} turbine pairs (reconstructed, not the paper's "
                        "published selection)."),
        height=160 + 22 * table.label.nunique(), xaxis_title="waked / reference turbine",
    )
    plots.correlation_matrix(fig, table)
    return fig


def _restrict_to_stability(frame: pd.DataFrame, stability: str) -> pd.DataFrame:
    """Keep only the time steps in one stability class, from the Site A1 sonic."""
    classes = metrics.stability_series(data.sonic(site="A1", phase=2))
    classes = metrics.restrict_to_case_day(classes)
    wanted = classes[classes.stability == stability]
    if wanted.empty:
        return frame.iloc[0:0]
    # The sonic is a 30 min series; expand each stamp to its window.
    half = pd.Timedelta(minutes=15)
    keep = pd.Series(False, index=frame.index)
    stamps = pd.to_datetime(frame.time)
    for centre in wanted.time:
        keep |= (stamps >= centre - half) & (stamps < centre + half)
    return frame[keep].reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Fig. 19 - improvement across phases
# --------------------------------------------------------------------------------------

def mae_change_across_phases(frames: dict[int, pd.DataFrame] | None = None
                             ) -> go.Figure:
    """Fig. 19 - change in MAE for the submissions present in both Phases 1 and 3.

    The paper's headline: most models improved, one by over 40 %. Sandia is excluded
    because each of its phases simulated a different period - a documented exclusion,
    see :func:`~awaken_benchmark.registry.exclusions`.
    """
    frames = ({phase: turbine_metrics(phase=phase) for phase in (1, 2, 3)}
              if frames is None else frames)
    present = {p: f for p, f in frames.items() if f is not None and not f.empty}

    if not present:
        return plots.figure(
            "Change in MAE across the benchmark phases", NO_MODELS, height=380,
            xaxis_title="submission", yaxis_title="change in MAE (%)",
        )

    per_phase = pd.concat(
        [f.groupby(["submission_id", "label", "model_class"], observed=True)["mae_kw"]
          .mean().reset_index().assign(phase=p) for p, f in present.items()],
        ignore_index=True,
    )
    excluded = excluded_ids("mae_change")
    wide = per_phase.pivot_table(index=["submission_id", "label", "model_class"],
                                 columns="phase", values="mae_kw").reset_index()
    both = wide.dropna(subset=[1, 3]) if {1, 3} <= set(wide.columns) else wide.iloc[0:0]
    both = both[~both.submission_id.isin(excluded)]
    both["change_pct"] = 100.0 * (both[3] - both[1]) / both[1]

    fig = plots.figure(
        "Change in MAE from Phase 1 to Phase 3",
        f"{len(both)} submissions present in both phases. "
        "Negative is an improvement. Sandia excluded: each phase simulated a different "
        "period.",
        height=420, xaxis_title="submission", yaxis_title="change in MAE (%)",
    )
    plots.bars(fig, both.sort_values("change_pct"), "label", "change_pct", unit="%",
               value_label="change in MAE")
    plots.reference_line(fig, 0.0, name="no change")
    return fig
