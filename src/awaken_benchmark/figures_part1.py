"""The figures of Bodini et al. (2026) Part 1 - the observed conditions.

Part 1 describes the site, the instrumentation and what was actually measured on
24 August 2023. Its figures are **observation-only**, so unlike Part 2's they are
reproducible in full from the published benchmark inputs: nothing here waits on the
participants' submissions.

That makes this module the honest half of the repository. If you want to see the
low-level jet lift at 05:30 UTC, the 80 % spread in turbine power at 09:00, or the
terrain-driven energy gradient across King Plains, it is all here and all real.

Figure map
----------
==============================  ====================================================
``site_map``                     Fig. 1
``power_curves``                 Fig. 2 - **not reproducible**, see the docstring
``time_height_wind_speed``       Fig. 3
``rotor_layer_timeseries``       Fig. 4
``turbine_power_timeseries``     Fig. 5
``energy_map``                   Fig. 6
``energy_eofs``                  Fig. 7
``energy_vs_terrain``            Fig. 8
``curtailment_map``              Fig. 9
``mean_profiles_by_stability``   Fig. 10
==============================  ====================================================
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from . import data, metrics, plots, style
from .figures import layout_map
from .registry import CASE_DATE, classify_stability

__all__ = [
    "curtailment_map",
    "energy_eofs",
    "energy_map",
    "energy_vs_terrain",
    "mean_profiles_by_stability",
    "power_curves",
    "rotor_layer_timeseries",
    "site_map",
    "time_height_wind_speed",
    "turbine_power_timeseries",
]

#: Rotor layer of the King Plains turbines: hub 88.5 m, rotor diameter 127 m.
ROTOR_BOTTOM_M = 25.0
ROTOR_TOP_M = 152.0

#: Where Part 1 Fig. 10 splices the profiling and scanning lidars (it uses 200 m, unlike
#: Part 2 Figs. 3 and 4, which splice at 100 m).
PART1_SPLICE_M = 200.0


def site_map(**kwargs) -> go.Figure:
    """Fig. 1 - the field site. Same picture as Part 2's Fig. 1."""
    figure = layout_map(**kwargs)
    figure.update_layout(title="AWAKEN field site - King Plains and Armadillo Flats")
    return figure


def power_curves() -> go.Figure:
    """Fig. 2 - power curves of the four turbine models. **Not reproducible here.**

    The open-source turbine models are the one benchmark input that is *not* in the
    Zenodo archive: the documentation links them separately, at
    https://github.com/NREL/openfast-turbine-models and a Box folder of WRF-specific
    files. Rather than digitise the published curves into constants - which would put
    invented numbers in a repository whose point is provenance - this raises.

    The turbine registry does carry the nameplate, rotor diameter and hub height of all
    four models, which is what every other figure needs.
    """
    raise NotImplementedError(
        "Part 1 Fig. 2 needs the open-source turbine models (Cp/Ct curves, RPM and "
        "pitch tables), which are not part of the Zenodo benchmark-inputs record. They "
        "are at https://github.com/NREL/openfast-turbine-models . "
        "data.turbines() carries nameplate, rotor diameter and hub height for all four "
        "turbine types."
    )


def time_height_wind_speed(frame: pd.DataFrame | None = None, *, site: str = "A1",
                           max_height_m: float = 500.0) -> go.Figure:
    """Fig. 3 - time-height cross section of observed wind speed.

    The nocturnal low-level jet is the bright band that forms overnight and lifts out of
    the rotor layer around 05:30 UTC - which is the power drop in Fig. 5 and the whole
    reason Part 2's Figs. 3 and 4 look at 06:00.
    """
    frame = (_spliced_profiles(site) if frame is None else frame)
    frame = frame[frame.height_m <= max_height_m]

    wide = frame.pivot_table(index="height_m", columns="time",
                             values="wind_speed_ms", aggfunc="mean")
    fig = plots.figure(
        f"Wind speed at Site {site}",
        f"{CASE_DATE} UTC. Profiling lidar to {PART1_SPLICE_M:.0f} m, scanning lidar "
        "above. The rotor layer is marked.",
        height=470, xaxis_title="time (UTC)", yaxis_title="height a.g.l. (m)",
    )
    fig.add_trace(go.Heatmap(
        z=wide.values, x=wide.columns, y=wide.index,
        colorscale=style.MAE_COLORSCALE,
        colorbar=dict(title=dict(text="wind speed<br>m/s", font=dict(size=11)),
                      thickness=11, len=0.7, outlinewidth=0,
                      tickfont=dict(size=10)),
        hovertemplate="%{x|%H:%M}<br>%{y:.0f} m<br>%{z:.1f} m/s<extra></extra>",
    ))
    for height in (ROTOR_BOTTOM_M, ROTOR_TOP_M):
        fig.add_hline(y=height, line=dict(color=style.INK["primary"], width=1.2,
                                          dash="dot"))
    fig.add_annotation(x=wide.columns[2], y=ROTOR_TOP_M, text="rotor layer",
                       showarrow=False, yshift=10,
                       font=dict(size=10, color=style.INK["primary"]))
    return fig


def _spliced_profiles(site: str, splice_m: float = PART1_SPLICE_M) -> pd.DataFrame:
    """Profiling lidar below ``splice_m``, scanning lidar above - Part 1's convention."""
    frame = metrics.restrict_to_case_day(
        data.lidar_profiles(site=site, resolution="10min")
    )
    if frame.empty:
        frame = metrics.restrict_to_case_day(data.lidar_profiles(site=site))
    keep = (((frame.instrument == "profiling lidar") & (frame.height_m <= splice_m))
            | ((frame.instrument == "scanning lidar") & (frame.height_m > splice_m)))
    return frame[keep].reset_index(drop=True)


def rotor_layer_timeseries(sites: tuple[str, ...] = ("A1", "A2", "H")) -> go.Figure:
    """Fig. 4 - low-level jet nose height, hub-height wind, shear and veer.

    The paper's point is that these are *not* the same across sites: the jet nose lifts
    by about 100 m between sites between 05:00 and 07:00 UTC, which is the local,
    farm-induced effect that no participant's inflow specification could have known.
    """
    from plotly.subplots import make_subplots

    panels = ("LLJ nose height (m)", "hub-height wind speed (m/s)",
              "hub-height wind direction (deg)", "rotor-layer shear exponent (-)")
    fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True,
                        vertical_spacing=0.045, subplot_titles=panels)
    fig.update_layout(height=820, title="Rotor-layer conditions through the day")
    plots.subtitle(fig, f"{CASE_DATE} UTC, sites {', '.join(sites)}.")
    for annotation in fig.layout.annotations:
        annotation.font.size = 11
        annotation.font.color = style.INK["secondary"]

    for index, site in enumerate(sites):
        frame = _spliced_profiles(site)
        if frame.empty:
            continue
        derived = rotor_layer_metrics(frame)
        colour = [style.OBSERVED, style.INK["secondary"], style.INK["muted"]][index % 3]
        for row, column in enumerate(
            ["llj_nose_m", "hub_wind_speed_ms", "hub_wind_direction_deg",
             "shear_exponent"], start=1
        ):
            fig.add_trace(go.Scatter(
                x=derived.time, y=derived[column], mode="lines", name=site,
                legendgroup=site, showlegend=(row == 1),
                line=dict(color=colour, width=1.8),
                hovertemplate=f"{site}<br>%{{x|%H:%M}}<br>%{{y:.3g}}<extra></extra>",
            ), row=row, col=1)
    fig.update_xaxes(title_text="time (UTC)", row=len(panels), col=1)
    return fig


def rotor_layer_metrics(frame: pd.DataFrame, *, hub_height_m: float = 88.5,
                        max_nose_m: float = 500.0) -> pd.DataFrame:
    """Per-time-step jet nose height, hub-height wind, and rotor-layer shear.

    The **LLJ nose** is the height of the wind speed maximum below ``max_nose_m``,
    reported only when that maximum is a genuine interior peak - the profile must fall
    away above it - so that a monotonically increasing profile does not report a "nose"
    at the top of its own range.

    The **shear exponent** is the power-law alpha fitted across the rotor layer by least
    squares in log-log space.
    """
    rows = []
    for stamp, block in frame.groupby("time", sort=True):
        block = block.dropna(subset=["wind_speed_ms"]).sort_values("height_m")
        if len(block) < 3:
            continue
        heights = block.height_m.to_numpy()
        speeds = block.wind_speed_ms.to_numpy()

        below = heights <= max_nose_m
        nose = np.nan
        if below.sum() >= 3:
            peak = int(np.argmax(speeds[below]))
            # A nose only counts if the profile actually turns over above it.
            if 0 < peak < below.sum() - 1:
                nose = float(heights[below][peak])

        rotor = (heights >= ROTOR_BOTTOM_M) & (heights <= ROTOR_TOP_M)
        alpha = np.nan
        if rotor.sum() >= 3 and np.all(speeds[rotor] > 0):
            alpha = float(np.polyfit(np.log(heights[rotor]),
                                     np.log(speeds[rotor]), 1)[0])

        rows.append(dict(
            time=stamp,
            llj_nose_m=nose,
            hub_wind_speed_ms=float(np.interp(hub_height_m, heights, speeds)),
            hub_wind_direction_deg=_interp_direction(block, hub_height_m),
            shear_exponent=alpha,
        ))
    return pd.DataFrame(rows)


def _interp_direction(block: pd.DataFrame, height_m: float) -> float:
    """Interpolate wind direction through the unit vector, so 350 and 10 average to 0."""
    valid = block.dropna(subset=["wind_direction_deg"])
    if len(valid) < 2:
        return np.nan
    radians = np.radians(valid.wind_direction_deg.to_numpy())
    heights = valid.height_m.to_numpy()
    sin = np.interp(height_m, heights, np.sin(radians))
    cos = np.interp(height_m, heights, np.cos(radians))
    return float(np.degrees(np.arctan2(sin, cos)) % 360.0)


def turbine_power_timeseries(scada: pd.DataFrame | None = None) -> go.Figure:
    """Fig. 5 - every King Plains turbine's power through the day.

    Eighty-five lines. The pronounced drop around 05:30 UTC is the jet lifting; the
    spread at 09:00 - up to 80 % between turbines at the same instant - is the spatial
    heterogeneity that Part 2 then shows the models could not reproduce.
    """
    scada = (metrics.restrict_to_case_day(metrics.filter_scada(data.scada(phase=3)))
             if scada is None else scada)
    fig = plots.figure(
        "Power production by each King Plains turbine",
        f"{CASE_DATE} UTC, {scada.turbine.nunique()} turbines at 1 min. "
        "Curtailed samples removed.",
        height=460, xaxis_title="time (UTC)", yaxis_title="turbine power (kW)",
    )
    for turbine, block in scada.groupby("turbine", sort=False):
        block = block.sort_values("time")
        fig.add_trace(go.Scattergl(
            x=block.time, y=block.power_kw, mode="lines", name=str(turbine),
            showlegend=False,
            line=dict(color=style.INK["secondary"], width=0.6),
            opacity=0.35,
            hovertemplate=f"{turbine}<br>%{{x|%H:%M}}<br>%{{y:.0f}} kW<extra></extra>",
        ))
    mean = scada.groupby("time", observed=True).power_kw.mean().reset_index()
    plots.observed(fig, mean.time, mean.power_kw, name="farm mean", unit="kW", width=2.2)
    return fig


def turbine_energy(scada: pd.DataFrame | None = None) -> pd.DataFrame:
    """Total energy produced by each King Plains turbine on the benchmark day, MWh.

    Curtailed samples are excluded from the integral, and ``hours_valid`` records how
    much of the day each turbine actually contributed, so a turbine that was curtailed
    half the day cannot masquerade as a poor producer.
    """
    scada = (metrics.restrict_to_case_day(metrics.filter_scada(data.scada(phase=3)))
             if scada is None else scada)
    step_h = 1.0 / 60.0
    grouped = scada.groupby("turbine", observed=True).power_kw
    energy = (grouped.sum(min_count=1) * step_h / 1000.0).rename("energy_mwh")
    hours = (grouped.count() * step_h).rename("hours_valid")
    frame = pd.concat([energy, hours], axis=1).reset_index()
    return frame.merge(
        data.turbines()[["turbine", "turbine_number", "alias", "x_m", "y_m",
                         "elevation_m"]],
        on="turbine", how="left",
    )


def energy_map(frame: pd.DataFrame | None = None) -> go.Figure:
    """Fig. 6 - map of total energy production per turbine.

    Northern and eastern turbines produce more, which is counter-intuitive for a farm in
    southerly flow: the northern turbines are the waked ones. Part 1 attributes it to
    terrain-induced speed-up, and Part 2 Fig. 8 is the follow-up.
    """
    frame = turbine_energy() if frame is None else frame
    fig = plots.figure(
        "Total energy produced by each King Plains turbine",
        f"{CASE_DATE} UTC. Curtailed samples excluded from the integral.",
        height=560, xaxis_title="east of farm centre (m)",
        yaxis_title="north of farm centre (m)",
    )
    plots.turbine_map(fig, frame, colour_by="energy_mwh", unit="MWh",
                      value_label="energy", diverging=False, size=14,
                      per_submission=False, colourbar_title="energy<br>MWh")
    return fig


def energy_eofs(frame: pd.DataFrame | None = None, *, n_modes: int = 3,
                max_curtailed_pct: float = 20.0,
                min_valid_fraction: float = 0.9) -> go.Figure:
    """Fig. 7 - empirical orthogonal functions of turbine-level production.

    EOFs of the turbine x time power matrix. Mode 1 is the farm-wide response to the
    large-scale wind; modes 2 and 3 separate the external wake and terrain signals. The
    paper notes the first three explain under 65 % of the variance, which is the point:
    turbine-level production on a single day is not a low-rank object.

    EOF signs are arbitrary; each mode is signed here so that its largest-magnitude
    loading is positive, which keeps the maps comparable between runs.

    Part 1 excludes "turbines that were offline or significantly curtailed". That is
    done here rather than by dropping every turbine with a curtailed minute: on this day
    all but two turbines have *some* curtailment, but the median is 0.9 % of the day, so
    an any-curtailment rule would empty the matrix. Turbines above
    ``max_curtailed_pct`` are dropped (one, at 33 %), the three shut-down turbines go
    with them, and the remaining short gaps are interpolated in time.
    """
    from plotly.subplots import make_subplots

    # Deliberately NOT filter_scada(): the gaps it opens are exactly what would empty
    # the matrix, and curtailment is handled below by excluding whole turbines.
    scada = (metrics.restrict_to_case_day(data.scada(phase=3))
             if frame is None else frame)
    curtailed = scada.groupby("turbine", observed=True).curtailment.mean() * 100.0
    keep = curtailed[curtailed <= max_curtailed_pct].index
    wide = (scada[scada.turbine.isin(keep)]
            .pivot_table(index="time", columns="turbine", values="power_kw"))
    # Drop turbines that are mostly absent (the three shut down all day), then fill the
    # remaining sub-percent gaps so that the matrix is complete without losing columns.
    wide = wide.loc[:, wide.notna().mean() >= min_valid_fraction]
    wide = wide.interpolate(limit_direction="both").dropna(axis=1, how="any")
    if wide.shape[1] < n_modes:
        raise ValueError(
            f"only {wide.shape[1]} turbines survive the curtailment and availability "
            f"filters; cannot compute {n_modes} EOFs"
        )
    anomaly = wide - wide.mean()
    _, singular, right = np.linalg.svd(anomaly.to_numpy(), full_matrices=False)
    variance = singular**2 / (singular**2).sum()

    layout = data.turbines().set_index("turbine")
    fig = make_subplots(
        rows=1, cols=n_modes,
        subplot_titles=[f"EOF {i + 1} ({variance[i] * 100:.0f} % of variance)"
                        for i in range(n_modes)],
        horizontal_spacing=0.06,
    )
    fig.update_layout(height=340, title="Spatial modes of turbine energy production")
    plots.subtitle(
        fig,
        f"{CASE_DATE} UTC, {wide.shape[1]} turbines after excluding those offline or "
        f"more than {max_curtailed_pct:.0f} % curtailed. "
        f"First {n_modes} modes explain {variance[:n_modes].sum() * 100:.0f} %."
    )
    for annotation in fig.layout.annotations:
        annotation.font.size = 11
        annotation.font.color = style.INK["secondary"]

    for mode in range(n_modes):
        loading = pd.Series(right[mode], index=wide.columns)
        loading *= np.sign(loading[loading.abs().idxmax()])  # fix the arbitrary sign
        block = layout.loc[loading.index].assign(loading=loading.to_numpy()).reset_index()
        plots.turbine_map(fig, block, colour_by="loading", unit="",
                          value_label=f"EOF {mode + 1}", diverging=True,
                          per_submission=False, size=11,
                          showscale=(mode == n_modes - 1),
                          colourbar_title="loading", row=1, col=mode + 1)
    return fig


def energy_vs_terrain(frame: pd.DataFrame | None = None, *,
                      stability: tuple[str, ...] = ("stable", "unstable")) -> go.Figure:
    """Fig. 8 - turbine energy against relative terrain elevation, by stability class.

    The upwind sector is recomputed per stability class, because the mean wind direction
    - and therefore the terrain each turbine "sees" - shifts through the diurnal cycle.
    Curtailed turbines are excluded, as in the paper.
    """
    from plotly.subplots import make_subplots

    from .figures import relative_elevation

    energy_all = turbine_energy() if frame is None else frame
    sonic = metrics.restrict_to_case_day(data.sonic(site="A1", phase=2))
    sonic = sonic.assign(stability=classify_stability(sonic.obukhov_length_m))

    fig = make_subplots(rows=1, cols=len(stability), horizontal_spacing=0.1,
                        subplot_titles=[f"{s} conditions" for s in stability])
    fig.update_layout(height=400, title="Turbine energy against upwind terrain")
    for annotation in fig.layout.annotations:
        annotation.font.size = 11
        annotation.font.color = style.INK["secondary"]

    notes = []
    for index, klass in enumerate(stability, start=1):
        stamps = sonic[sonic.stability == klass]
        direction = _mean_direction_over(stamps.time)
        notes.append(f"{klass} {direction:.0f} deg")
        elevations = relative_elevation(wind_direction_deg=direction)
        merged = energy_all.merge(elevations[["turbine", "dz_rel_m"]], on="turbine")
        fig.add_trace(go.Scatter(
            x=merged.dz_rel_m, y=merged.energy_mwh, mode="markers", showlegend=False,
            marker=dict(color=style.OBSERVED, size=8, opacity=0.8,
                        line=dict(width=0.5, color=style.INK["surface"])),
            customdata=merged.turbine_number,
            hovertemplate=("Turbine %{customdata}<br>dz_rel %{x:.1f} m<br>"
                           "%{y:.1f} MWh<extra></extra>"),
        ), row=1, col=index)
        clean = merged[["dz_rel_m", "energy_mwh"]].dropna()
        if len(clean) >= 3:
            slope, intercept = np.polyfit(clean.dz_rel_m, clean.energy_mwh, 1)
            span = np.array([clean.dz_rel_m.min(), clean.dz_rel_m.max()])
            r = float(np.corrcoef(clean.dz_rel_m, clean.energy_mwh)[0, 1])
            fig.add_trace(go.Scatter(
                x=span, y=slope * span + intercept, mode="lines", showlegend=False,
                line=dict(color=style.INK["muted"], width=1.4, dash="dot"),
                hovertemplate=f"r = {r:.2f}<extra></extra>",
            ), row=1, col=index)
        fig.update_xaxes(title_text="dz_rel (m)", row=1, col=index)
    fig.update_yaxes(title_text="energy (MWh)", row=1, col=1)
    plots.subtitle(fig, f"{CASE_DATE} UTC. Mean hub-height wind direction: "
                        f"{', '.join(notes)}.")
    return fig


def _mean_direction_over(stamps: pd.Series, site: str = "A1",
                         height_m: float = 100.0) -> float:
    """Vector-mean wind direction over a set of 30 min sonic stamps."""
    frame = metrics.restrict_to_case_day(
        data.lidar_profiles(site=site, instrument="profiling lidar", resolution="10min")
    )
    frame = frame[(frame.height_m == height_m) & frame.wind_direction_deg.notna()]
    if frame.empty or stamps.empty:
        return np.nan
    half = pd.Timedelta(minutes=15)
    keep = pd.Series(False, index=frame.index)
    for centre in stamps:
        keep |= (frame.time >= centre - half) & (frame.time < centre + half)
    chosen = frame[keep]
    if chosen.empty:
        return np.nan
    radians = np.radians(chosen.wind_direction_deg.to_numpy())
    return float(np.degrees(np.arctan2(np.sin(radians).mean(),
                                       np.cos(radians).mean())) % 360.0)


def curtailment_map(scada: pd.DataFrame | None = None) -> go.Figure:
    """Fig. 9 - percentage of the day each turbine spent curtailed.

    Note that this uses the *unfiltered* SCADA: the curtailment flag is the subject here,
    so removing curtailed samples first would erase the figure.
    """
    scada = (metrics.restrict_to_case_day(data.scada(phase=3))
             if scada is None else scada)
    share = (scada.groupby("turbine", observed=True).curtailment
                  .mean().mul(100.0).rename("curtailed_pct").reset_index())
    share = share.merge(
        data.turbines()[["turbine", "turbine_number", "alias", "x_m", "y_m"]],
        on="turbine", how="left",
    ).dropna(subset=["x_m"])

    fig = plots.figure(
        "Share of the day each King Plains turbine was curtailed",
        f"{CASE_DATE} UTC. Curtailment flagged from the power/blade-pitch relationship "
        "(Part 1 Sect. 2).",
        height=560, xaxis_title="east of farm centre (m)",
        yaxis_title="north of farm centre (m)",
    )
    plots.turbine_map(fig, share, colour_by="curtailed_pct", unit="%",
                      value_label="curtailed", diverging=False, size=14,
                      per_submission=False, colourbar_title="curtailed<br>% of day")
    return fig


def mean_profiles_by_stability(sites: tuple[str, ...] = ("A1", "H")) -> go.Figure:
    """Fig. 10 - mean wind speed profiles at A1 and H, by stability class.

    Site A1 is upwind, Site H about 22 rotor diameters downwind. The gap between them is
    the farm's integrated effect; note that it is a deficit aloft and an *acceleration*
    near the surface, which is the terrain interaction Part 2 then shows the models
    mostly missed.
    """
    from plotly.subplots import make_subplots

    sonic = metrics.restrict_to_case_day(data.sonic(site="A1", phase=2))
    sonic = sonic.assign(stability=classify_stability(sonic.obukhov_length_m))
    classes = ("unstable", "stable")

    fig = make_subplots(rows=1, cols=len(classes), shared_yaxes=True,
                        horizontal_spacing=0.07,
                        subplot_titles=[f"{c} conditions" for c in classes])
    fig.update_layout(height=520, title="Mean wind speed profiles, upwind and downwind")
    plots.subtitle(
        fig,
        f"{CASE_DATE} UTC. Profiling lidar to {PART1_SPLICE_M:.0f} m (solid), scanning "
        "lidar above (dashed); the discontinuity is the instrument hand-off.",
    )
    for annotation in fig.layout.annotations:
        annotation.font.size = 11
        annotation.font.color = style.INK["secondary"]

    half = pd.Timedelta(minutes=15)
    for column, klass in enumerate(classes, start=1):
        stamps = sonic[sonic.stability == klass].time
        for index, site in enumerate(sites):
            frame = _spliced_profiles(site)
            if frame.empty or stamps.empty:
                continue
            keep = pd.Series(False, index=frame.index)
            for centre in stamps:
                keep |= (frame.time >= centre - half) & (frame.time < centre + half)
            block = frame[keep]
            mean = (block.groupby(["height_m", "instrument"], observed=True)
                         .wind_speed_ms.mean().reset_index())
            colour = style.OBSERVED if index == 0 else style.colour("Mesoscale")
            for instrument, dash in (("profiling lidar", None),
                                     ("scanning lidar", "dash")):
                piece = mean[mean.instrument == instrument].sort_values("height_m")
                if piece.empty:
                    continue
                fig.add_trace(go.Scatter(
                    x=piece.wind_speed_ms, y=piece.height_m, mode="lines",
                    name=f"Site {site}", legendgroup=site,
                    showlegend=(column == 1 and instrument == "profiling lidar"),
                    line=dict(color=colour, width=2.2, dash=dash),
                    hovertemplate=(f"Site {site} ({instrument})<br>%{{x:.2f}} m/s<br>"
                                   "%{y:.0f} m<extra></extra>"),
                ), row=1, col=column)
        fig.update_xaxes(title_text="mean wind speed (m/s)", row=1, col=column)
    fig.update_yaxes(title_text="height a.g.l. (m)", row=1, col=1)
    return fig
