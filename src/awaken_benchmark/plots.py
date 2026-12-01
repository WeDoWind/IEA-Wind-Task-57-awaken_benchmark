"""The handful of drawing moves every figure in this project is made of.

:mod:`awaken_benchmark.figures` is a set of short recipes written against these
primitives, and they are meant to be used directly too - building a figure in a notebook
cell should be a few lines, not a wall of ``go.Scatter`` calls.

The workhorse here is :func:`turbine_map`. Six of Part 2's figures (6, 7, 15, 16, 17, 18)
are the same picture - the King Plains layout, one marker per turbine, coloured by a
per-turbine metric, small-multipled over submissions - so that is one primitive plus
:func:`grid`, not six blocks of plotting code.

Most primitives take a **submission frame**: a tidy :class:`~pandas.DataFrame` carrying at
least

    submission_id | label | participant | model_class | <the columns you are plotting>

which is the schema of :func:`awaken_benchmark.data.turbine_metrics` and friends.
Anything with those columns works, including your own results - see
:mod:`awaken_benchmark.contribute`.

    from awaken_benchmark import plots
    import awaken_benchmark as awaken

    frame = awaken.metrics.turbine_metrics(phase=1)
    fig = plots.grid(frame, "Percentage bias, Phase 1")
    plots.turbine_map(fig, frame, colour_by="bias_pct", diverging=True)
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import style

__all__ = [
    "SUBMISSION_COLUMNS",
    "bars",
    "correlation_matrix",
    "figure",
    "grid",
    "histogram",
    "lines",
    "observed",
    "panel_of",
    "profile",
    "reference_line",
    "scatter",
    "sort_submissions",
    "subtitle",
    "turbine_map",
]

#: The columns a submission frame must carry for these primitives to work.
SUBMISSION_COLUMNS = ["submission_id", "label", "participant", "model_class"]


# --------------------------------------------------------------------------------------
# frames
# --------------------------------------------------------------------------------------

def sort_submissions(frame: pd.DataFrame) -> pd.DataFrame:
    """Order rows by modelling class, then by label - the order panels appear in."""
    from .registry import MODEL_CLASS_ORDER

    frame = frame.copy()
    frame["model_class"] = pd.Categorical(
        frame.model_class, MODEL_CLASS_ORDER, ordered=True
    )
    return frame.sort_values(["model_class", "label"], kind="stable", ignore_index=True)


def panel_of(frame: pd.DataFrame) -> list[tuple[str, str, str]]:
    """``[(submission_id, label, model_class), ...]`` in panel order, deduplicated."""
    ordered = sort_submissions(
        frame[["submission_id", "label", "model_class"]].drop_duplicates()
    )
    return list(ordered.itertuples(index=False, name=None))


def _hover(frame: pd.DataFrame, value_label: str, unit: str,
           x_label: str | None = None) -> dict:
    """Name the submission, the value and the modelling class in every tooltip."""
    columns = ["label", "participant", "model_class"]
    present = [c for c in columns if c in frame.columns]
    customdata = np.stack([frame[c].astype(str) for c in present], axis=-1)
    x_part = f"{x_label} %{{x}}<br>" if x_label else ""
    unit_part = f" {unit}" if unit else ""
    tail = "%{customdata[1]}" if "participant" in present else ""
    extra = "%{customdata[2]}" if "model_class" in present else ""
    return dict(
        customdata=customdata,
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            f"{x_part}{value_label} %{{y:.4g}}{unit_part}<br>"
            f"{tail}<extra>{extra}</extra>"
        ),
    )


# --------------------------------------------------------------------------------------
# canvas
# --------------------------------------------------------------------------------------

def figure(title: str = "", subtitle_text: str = "", **layout) -> go.Figure:
    """An empty figure carrying the project style, a title and an optional caption."""
    fig = go.Figure()
    fig.update_layout(title=title, **layout)
    return subtitle(fig, subtitle_text) if subtitle_text else fig


def subtitle(fig: go.Figure, text: str) -> go.Figure:
    """Caption under the title, in the native slot so it cannot hit subplot titles."""
    fig.update_layout(
        title=dict(text=fig.layout.title.text,
                   subtitle=dict(text=text, font=dict(size=11, color=style.INK["muted"])))
    )
    return fig


def grid(frame: pd.DataFrame, title: str = "", subtitle_text: str = "", *,
         n_cols: int = 4, panel_height: int = 230, shared_x: bool = False,
         shared_y: bool = False, titles: list[str] | None = None,
         horizontal_spacing: float | None = None,
         vertical_spacing: float | None = None, **layout) -> go.Figure:
    """A small-multiple grid with one panel per submission, in class order.

    The panel title names the submission, which is what keeps identity off colour alone
    when twenty-one of them share four class colours. The panel order and the
    ``submission_id`` of each panel are recorded on ``fig._awaken_panels`` so that the
    drawing primitives can find their own subplot.
    """
    panels = panel_of(frame)
    n = max(len(panels), 1)
    n_cols = min(n_cols, n)
    n_rows = math.ceil(n / n_cols)
    labels = titles if titles is not None else [label for _, label, _ in panels]

    fig = make_subplots(
        rows=n_rows, cols=n_cols,
        subplot_titles=labels,
        shared_xaxes=shared_x, shared_yaxes=shared_y,
        horizontal_spacing=(horizontal_spacing
                            if horizontal_spacing is not None
                            else min(0.09, 0.5 / max(n_cols, 1))),
        vertical_spacing=(vertical_spacing
                          if vertical_spacing is not None
                          else min(0.14, 0.9 / max(n_rows, 1))),
    )
    fig.update_layout(height=panel_height * n_rows + 150, title=title, **layout)
    for annotation in fig.layout.annotations:
        annotation.font.size = 11
        annotation.font.color = style.INK["secondary"]
    # Panel lookup: submission_id -> (row, col), and the ordered list.
    fig._awaken_panels = {
        sid: (i // n_cols + 1, i % n_cols + 1) for i, (sid, _, _) in enumerate(panels)
    }
    fig._awaken_panel_order = panels
    return subtitle(fig, subtitle_text) if subtitle_text else fig


def _at(fig: go.Figure, submission_id: str | None, row=None, col=None) -> dict:
    """Resolve where a trace goes: an explicit row/col, or the panel for a submission."""
    if row is not None:
        return dict(row=row, col=col)
    panels = getattr(fig, "_awaken_panels", None)
    if panels and submission_id in panels:
        r, c = panels[submission_id]
        return dict(row=r, col=c)
    return {}


# --------------------------------------------------------------------------------------
# the turbine map - Part 2 Figs. 6, 7, 15, 16, 17, 18 and Part 1 Figs. 6, 9
# --------------------------------------------------------------------------------------

def turbine_map(fig: go.Figure, frame: pd.DataFrame, colour_by: str, *,
                unit: str = "", value_label: str | None = None,
                diverging: bool | None = None, colourscale=None,
                crange: tuple[float, float] | None = None, size: int = 7,
                x: str = "x_m", y: str = "y_m", per_submission: bool = True,
                showscale: bool = True, colourbar_title: str | None = None,
                row=None, col=None) -> go.Figure:
    """One marker per turbine at its position, coloured by a per-turbine metric.

    This is the shape of six of Part 2's eighteen figures. ``frame`` needs the turbine
    position columns (``x_m``/``y_m``, the local east/north frame from
    :func:`awaken_benchmark.metrics.to_local_frame`) and the metric column.

    ``diverging`` picks the ramp: ``True`` centres a signed quantity such as percentage
    bias on zero with a neutral midpoint, ``False`` uses the sequential ramp for an
    unsigned magnitude such as MAE. Left as ``None`` it guesses from whether the values
    straddle zero, which is convenient in a notebook and explicit everywhere else.

    With ``per_submission`` the frame is split by ``submission_id`` and each block is
    drawn into its own panel of a :func:`grid`.
    """
    values = pd.to_numeric(frame[colour_by], errors="coerce")
    if diverging is None:
        diverging = bool((values.min() < 0) and (values.max() > 0))
    if colourscale is None:
        colourscale = style.BIAS_COLORSCALE if diverging else style.MAE_COLORSCALE
    if crange is None:
        if diverging:
            limit = float(np.nanpercentile(np.abs(values), 98)) or 1.0
            crange = (-limit, limit)
        else:
            crange = (0.0, float(np.nanpercentile(values, 98)) or 1.0)
    label = value_label or colour_by

    blocks = (
        list(frame.groupby("submission_id", sort=False))
        if per_submission and "submission_id" in frame.columns
        else [(None, frame)]
    )
    first = True
    for submission_id, block in blocks:
        at = _at(fig, submission_id, row, col)
        hover_cols = [c for c in ("turbine_number", "label") if c in block.columns]
        customdata = (np.stack([block[c].astype(str) for c in hover_cols], axis=-1)
                      if hover_cols else None)
        name_part = "Turbine %{customdata[0]}<br>" if "turbine_number" in hover_cols else ""
        fig.add_trace(
            go.Scatter(
                x=block[x], y=block[y], mode="markers",
                name=str(submission_id or label), showlegend=False,
                marker=dict(
                    color=block[colour_by], colorscale=colourscale,
                    cmin=crange[0], cmax=crange[1], size=size,
                    line=dict(width=0.5, color=style.INK["surface"]),
                    showscale=showscale and first,
                    colorbar=dict(
                        title=dict(
                            text=colourbar_title or (f"{label}<br>{unit}" if unit else label),
                            font=dict(size=11, color=style.INK["secondary"]),
                        ),
                        thickness=11, len=0.55, y=0.5, x=1.015,
                        tickfont=dict(size=10, color=style.INK["secondary"]),
                        outlinewidth=0,
                    ) if showscale and first else None,
                ),
                customdata=customdata,
                hovertemplate=(f"{name_part}{label} %{{marker.color:.4g}} {unit}"
                               "<extra></extra>"),
            ),
            **at,
        )
        first = False
    fig.update_xaxes(scaleanchor="y", scaleratio=1, constrain="domain",
                     showgrid=False, zeroline=False, **_axis_kwargs(row, col))
    fig.update_yaxes(showgrid=False, zeroline=False, **_axis_kwargs(row, col))
    return fig


def _axis_kwargs(row, col) -> dict:
    return {} if row is None else dict(row=row, col=col)


def highlight_turbines(fig: go.Figure, frame: pd.DataFrame, turbines, *,
                       colour: str | None = None, size: int = 12,
                       name: str = "highlighted", x: str = "x_m", y: str = "y_m",
                       row=None, col=None) -> go.Figure:
    """Ring a few named turbines on a map - the paper's cyan/orange/green markers."""
    wanted = frame[frame.turbine_number.isin(list(turbines))].drop_duplicates("turbine")
    at = _axis_kwargs(row, col)
    fig.add_trace(
        go.Scatter(
            x=wanted[x], y=wanted[y], mode="markers", name=name, showlegend=True,
            marker=dict(color="rgba(0,0,0,0)", size=size,
                        line=dict(width=2, color=colour or style.INK["primary"])),
            customdata=wanted.turbine_number.astype(str),
            hovertemplate="Turbine %{customdata}<extra></extra>",
        ),
        **at,
    )
    return fig


# --------------------------------------------------------------------------------------
# time series and profiles
# --------------------------------------------------------------------------------------

def lines(fig: go.Figure, frame: pd.DataFrame, x: str, y: str, *, unit: str = "",
          value_label: str = "value", x_label: str | None = None, width: float = 1.6,
          per_submission: bool = True, legend: bool = False, row=None,
          col=None) -> go.Figure:
    """One line per submission, coloured by modelling class.

    Individual submissions are kept out of the legend - there can be twenty-one of them.
    Call :func:`awaken_benchmark.style.class_legend` once to name the four classes instead.
    """
    groups = (["submission_id", "label", "model_class"]
              if per_submission and "submission_id" in frame.columns
              else ["model_class"])
    for keys, block in frame.groupby(groups, observed=True, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        submission_id = keys[0] if len(keys) == 3 else None
        label = keys[1] if len(keys) == 3 else str(keys[0])
        model_class = keys[-1]
        block = block.sort_values(x)
        fig.add_trace(
            go.Scatter(
                x=block[x], y=block[y], mode="lines", name=str(label),
                legendgroup=str(model_class), showlegend=legend,
                line=dict(color=style.colour(model_class), width=width),
                **_hover(block, value_label, unit, x_label),
            ),
            **_at(fig, submission_id, row, col),
        )
    return fig


def observed(fig: go.Figure, x, y, *, name: str = "Observed", unit: str = "",
             mode: str = "lines", legend: bool = True, alt: bool = False,
             dash: str | None = None, width: float = 2.0, row=None,
             col=None) -> go.Figure:
    """An observed series, in neutral ink - it is the reference, not another model."""
    colour = style.OBSERVED_ALT if alt else style.OBSERVED
    fig.add_trace(
        go.Scatter(
            x=x, y=y, mode=mode, name=name, legendgroup=name, showlegend=legend,
            line=dict(color=colour, width=width, dash=dash),
            marker=dict(color=colour, size=6),
            hovertemplate=f"{name}<br>%{{x}}<br>%{{y:.4g}} {unit}<extra></extra>",
        ),
        **_axis_kwargs(row, col),
    )
    return fig


def profile(fig: go.Figure, frame: pd.DataFrame, value: str, height: str = "height_m", *,
            unit: str = "m/s", value_label: str = "wind speed",
            per_submission: bool = True, width: float = 1.8, legend: bool = False,
            row=None, col=None) -> go.Figure:
    """A vertical profile: value on x, height on y. Part 2 Figs. 3 and 4.

    The transposition of :func:`lines` - separate because getting the axes the wrong way
    round in a profile figure is the classic way to make it unreadable.
    """
    groups = (["submission_id", "label", "model_class"]
              if per_submission and "submission_id" in frame.columns
              else ["model_class"])
    for keys, block in frame.groupby(groups, observed=True, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        submission_id = keys[0] if len(keys) == 3 else None
        label = keys[1] if len(keys) == 3 else str(keys[0])
        model_class = keys[-1]
        block = block.sort_values(height)
        fig.add_trace(
            go.Scatter(
                x=block[value], y=block[height], mode="lines", name=str(label),
                legendgroup=str(model_class), showlegend=legend,
                line=dict(color=style.colour(model_class), width=width),
                hovertemplate=(f"<b>{label}</b><br>{value_label} %{{x:.4g}} {unit}"
                               "<br>%{y:.0f} m a.g.l.<extra></extra>"),
            ),
            **_at(fig, submission_id, row, col),
        )
    return fig


def observed_profile(fig: go.Figure, frame: pd.DataFrame, value: str,
                     height: str = "height_m", *, name: str = "Observed",
                     unit: str = "m/s", instrument: str | None = None,
                     legend: bool = True, row=None, col=None) -> go.Figure:
    """The observed vertical profile, in neutral ink.

    Part 2 Figs. 3 and 4 splice two instruments: profiling lidar at and below 100 m,
    scanning lidar above. Passing ``instrument`` draws only one of them, so the caller
    can dash the upper segment and leave the discontinuity at the hand-off visible -
    the papers are explicit that the jump is measurement uncertainty, not a feature.
    """
    block = frame if instrument is None else frame[frame.instrument == instrument]
    block = block.sort_values(height)
    fig.add_trace(
        go.Scatter(
            x=block[value], y=block[height], mode="lines", name=name,
            legendgroup=name, showlegend=legend,
            line=dict(color=style.OBSERVED, width=2.4,
                      dash="dash" if instrument == "scanning lidar" else None),
            hovertemplate=(f"{name}<br>%{{x:.4g}} {unit}<br>%{{y:.0f}} m a.g.l."
                           "<extra></extra>"),
        ),
        **_axis_kwargs(row, col),
    )
    return fig


# --------------------------------------------------------------------------------------
# scatter, histogram, bars, correlation
# --------------------------------------------------------------------------------------

def scatter(fig: go.Figure, frame: pd.DataFrame, x: str, y: str, *, unit: str = "",
            value_label: str = "value", x_label: str | None = None, size: int = 7,
            per_submission: bool = True, legend: bool = False, trend: bool = False,
            row=None, col=None) -> go.Figure:
    """One marker per turbine, per submission. Part 2 Fig. 8 and Part 1 Fig. 8.

    ``trend`` adds a least-squares line per submission, which is what makes the
    "prevalent negative correlation" of Fig. 8 legible rather than implied.
    """
    groups = (["submission_id", "label", "model_class"]
              if per_submission and "submission_id" in frame.columns
              else ["model_class"])
    for keys, block in frame.groupby(groups, observed=True, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        submission_id = keys[0] if len(keys) == 3 else None
        label = keys[1] if len(keys) == 3 else str(keys[0])
        model_class = keys[-1]
        at = _at(fig, submission_id, row, col)
        colour = style.colour(model_class)
        fig.add_trace(
            go.Scatter(
                x=block[x], y=block[y], mode="markers", name=str(label),
                legendgroup=str(model_class), showlegend=legend,
                marker=dict(color=colour, size=size, symbol=style.symbol(model_class),
                            line=dict(width=0.5, color=style.INK["surface"]),
                            opacity=0.85),
                **_hover(block, value_label, unit, x_label),
            ),
            **at,
        )
        if trend:
            clean = block[[x, y]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(clean) >= 3:
                slope, intercept = np.polyfit(clean[x], clean[y], 1)
                span = np.array([clean[x].min(), clean[x].max()])
                r = float(np.corrcoef(clean[x], clean[y])[0, 1])
                fig.add_trace(
                    go.Scatter(
                        x=span, y=slope * span + intercept, mode="lines",
                        name=f"{label} fit", showlegend=False,
                        line=dict(color=style.INK["secondary"], width=1.4, dash="dot"),
                        hovertemplate=f"r = {r:.2f}<extra>{label}</extra>",
                    ),
                    **at,
                )
    return fig


def histogram(fig: go.Figure, frame: pd.DataFrame, value: str, *, unit: str = "",
              nbins: int = 14, value_label: str | None = None, legend: bool = True,
              row=None, col=None) -> go.Figure:
    """Distribution of a per-submission value, stacked by modelling class.

    Part 2 Fig. 10: one count per submission, so the bars say how many submissions fell
    in each bias or MAE bin, and the stacking says which classes they were.
    """
    label = value_label or value
    clean = frame.dropna(subset=[value])
    values = pd.to_numeric(clean[value], errors="coerce")
    lo, hi = float(values.min()), float(values.max())
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        lo, hi = lo - 1, hi + 1
    edges = np.linspace(lo, hi, nbins + 1)
    at = _axis_kwargs(row, col)
    from .registry import MODEL_CLASS_ORDER

    for model_class in MODEL_CLASS_ORDER:
        block = clean[clean.model_class == model_class]
        if block.empty:
            continue
        counts, _ = np.histogram(pd.to_numeric(block[value], errors="coerce"), bins=edges)
        centres = (edges[:-1] + edges[1:]) / 2
        fig.add_trace(
            go.Bar(
                x=centres, y=counts, name=str(model_class),
                legendgroup=str(model_class), showlegend=legend,
                width=(edges[1] - edges[0]) * 0.92,
                marker=dict(color=style.colour(model_class),
                            line=dict(width=1, color=style.INK["surface"])),
                hovertemplate=(f"{model_class}<br>{label} %{{x:.3g}} {unit}<br>"
                               "%{y} submissions<extra></extra>"),
            ),
            **at,
        )
    fig.update_layout(barmode="stack", bargap=0.06)
    return fig


def bars(fig: go.Figure, frame: pd.DataFrame, category: str, value: str, *,
         unit: str = "", value_label: str | None = None, legend: bool = False,
         orientation: str = "v", row=None, col=None) -> go.Figure:
    """One bar per row, coloured by modelling class. Part 2 Figs. 9 and 19."""
    label = value_label or value
    at = _axis_kwargs(row, col)
    frame = sort_submissions(frame) if "model_class" in frame.columns else frame
    colours = [style.colour(c) for c in frame.model_class] if "model_class" in frame else None
    common = dict(
        name=label, showlegend=legend,
        marker=dict(color=colours, line=dict(width=1, color=style.INK["surface"])),
    )
    if orientation == "h":
        fig.add_trace(
            go.Bar(y=frame[category], x=frame[value], orientation="h", **common,
                   hovertemplate=f"%{{y}}<br>{label} %{{x:.4g}} {unit}<extra></extra>"),
            **at,
        )
    else:
        fig.add_trace(
            go.Bar(x=frame[category], y=frame[value], **common,
                   hovertemplate=f"%{{x}}<br>{label} %{{y:.4g}} {unit}<extra></extra>"),
            **at,
        )
    return fig


def correlation_matrix(fig: go.Figure, frame: pd.DataFrame, *, x: str = "pair",
                       y: str = "label", value: str = "correlation",
                       crange: tuple[float, float] = (-1.0, 1.0),
                       showscale: bool = True, row=None, col=None) -> go.Figure:
    """A submission x turbine-pair heatmap of correlations. Part 2 Figs. 11 and 12.

    Correlations are signed and centred on zero, so this uses the diverging ramp.
    """
    wide = frame.pivot_table(index=y, columns=x, values=value, aggfunc="mean")
    at = _axis_kwargs(row, col)
    fig.add_trace(
        go.Heatmap(
            z=wide.values, x=[str(c) for c in wide.columns],
            y=[str(i) for i in wide.index],
            colorscale=style.BIAS_COLORSCALE, zmin=crange[0], zmax=crange[1],
            xgap=2, ygap=2, showscale=showscale,
            colorbar=dict(
                title=dict(text="Pearson r",
                           font=dict(size=11, color=style.INK["secondary"])),
                thickness=11, len=0.6, tickfont=dict(size=10),
                outlinewidth=0,
            ) if showscale else None,
            hovertemplate="%{y}<br>pair %{x}<br>r = %{z:.2f}<extra></extra>",
        ),
        **at,
    )
    return fig


def reference_line(fig: go.Figure, value: float, *, name: str = "", axis: str = "y",
                   dash: str = "dot", row=None, col=None) -> go.Figure:
    """A horizontal (or vertical) reference at ``value``, e.g. zero bias."""
    if value is None or not np.isfinite(value):
        return fig
    at = _axis_kwargs(row, col)
    kwargs = dict(line=dict(color=style.INK["muted"], width=1.2, dash=dash), **at)
    if name:
        kwargs["annotation_text"] = name
        kwargs["annotation_position"] = "top left"
        kwargs["annotation_font"] = dict(size=10, color=style.INK["muted"])
    if axis == "y":
        fig.add_hline(y=value, **kwargs)
    else:
        fig.add_vline(x=value, **kwargs)
    return fig
