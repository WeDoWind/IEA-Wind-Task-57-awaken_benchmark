"""One visual language for every figure, across every benchmark.

The papers give each of the 41 submission-phase records its own colour, which makes
Figs. 2, 6, 7 and 13-18 read as "a lot of models disagree". The story those figures
actually tell is about the four **modelling classes** - engineering, RANS, mesoscale and
LES - so that is what carries colour here. Individual submissions are separated by the
panel title, by hover text and by the tables underneath.

Marker symbol repeats the class as a second, colour-independent channel, so identity is
never colour alone.

Observations are the reference, not another series, so they are drawn in neutral ink.

Colour choices
--------------
Four categorical slots, taken from the validated reference ramps. This particular
four-set - blue, yellow, magenta, green - is one of only two four-slot orderings from
that palette that clears the **all-pairs** CVD and normal-vision floors in *both* light
and dark mode, which matters because several figures here are scatter and
small-multiple forms where every pair of classes can end up side by side.
(``scripts/validate_palette.js`` in the data-visualisation reference is what settled it;
the numbers are quoted in the module tests.)

On the light surface, ``RANS`` and ``Mesoscale`` fall below 3:1 contrast against the
background. The relief is structural rather than cosmetic: every small-multiple panel is
titled with its submission, and the legend is always present, so nothing depends on
telling two fills apart.

Bias maps use a **diverging** blue-red ramp with a neutral grey midpoint, because zero
bias is a meaningful centre. MAE maps use a **sequential** single-hue blue ramp, because
zero is a floor rather than a centre. Never a rainbow for either.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
from plotly.io.base_renderers import HtmlRenderer

__all__ = [
    "BIAS_COLORSCALE",
    "HTML_RENDERER",
    "INK",
    "MAE_COLORSCALE",
    "MODEL_CLASS_COLOURS",
    "TEMPLATE_NAME",
    "class_legend",
    "colour",
    "dash",
    "symbol",
    "template",
    "use",
]

#: Categorical slots 1-4, validated all-pairs for colour-vision deficiency in both modes.
MODEL_CLASS_COLOURS: dict[str, str] = {
    "Engineering": "#2a78d6",   # blue
    "RANS": "#eda100",          # yellow
    "Mesoscale": "#e87ba4",     # magenta
    "LES": "#008300",           # green
}

#: The same four hues stepped for a dark surface, should a dark template be added.
MODEL_CLASS_COLOURS_DARK: dict[str, str] = {
    "Engineering": "#3987e5",
    "RANS": "#c98500",
    "Mesoscale": "#d55181",
    "LES": "#008300",
}

#: Second, colour-independent channel for the same distinction.
MODEL_CLASS_SYMBOLS: dict[str, str] = {
    "Engineering": "circle",
    "RANS": "square",
    "Mesoscale": "diamond",
    "LES": "star",
}

MODEL_CLASS_DASH: dict[str, str] = {
    "Engineering": "solid",
    "RANS": "dash",
    "Mesoscale": "dashdot",
    "LES": "dot",
}

INK = {
    "primary": "#0b0b0b",
    "secondary": "#52514e",
    "muted": "#8a8880",
    "grid": "#e6e5e0",
    "surface": "#fcfcfb",
    #: Neutral midpoint of the diverging ramp.
    "neutral": "#f0efec",
}

#: Observations, in neutral ink. A second, lighter ink for a secondary observed series
#: (e.g. the two turbines of Fig. 5, or site A1 against site H).
OBSERVED = INK["primary"]
OBSERVED_ALT = INK["secondary"]

#: Diverging blue <-> red for signed quantities (percentage bias). Grey midpoint: a hue
#: at the centre would read as a third category rather than as "no difference".
BIAS_COLORSCALE: list[tuple[float, str]] = [
    (0.0, "#0d366b"),
    (0.15, "#256abf"),
    (0.3, "#5598e7"),
    (0.42, "#9ec5f4"),
    (0.5, INK["neutral"]),
    (0.58, "#f3b1b0"),
    (0.7, "#e37d7c"),
    (0.85, "#d03b3b"),
    (1.0, "#8f2020"),
]

#: Sequential single hue, light -> dark, for unsigned magnitude (MAE).
MAE_COLORSCALE: list[tuple[float, str]] = [
    (0.0, "#cde2fb"),
    (0.2, "#9ec5f4"),
    (0.4, "#5598e7"),
    (0.6, "#2a78d6"),
    (0.8, "#1c5cab"),
    (1.0, "#0d366b"),
]

#: Sequential ramp for terrain elevation, in the second sequential hue (orange), so a
#: terrain layer never reads as a magnitude layer.
TERRAIN_COLORSCALE: list[tuple[float, str]] = [
    (0.0, "#fdf0e8"),
    (0.35, "#f7c4a6"),
    (0.7, "#eb6834"),
    (1.0, "#8c3512"),
]

TEMPLATE_NAME = "awaken"


def template() -> go.layout.Template:
    """The project's Plotly template: recessive axes, thin marks, generous margins."""
    axis = dict(
        showgrid=True,
        gridcolor=INK["grid"],
        gridwidth=1,
        zeroline=False,
        linecolor=INK["grid"],
        ticks="outside",
        tickcolor=INK["grid"],
        ticklen=4,
        title_font=dict(size=13, color=INK["secondary"]),
        tickfont=dict(size=11, color=INK["secondary"]),
    )
    return go.layout.Template(
        layout=go.Layout(
            font=dict(
                family="Inter, Helvetica Neue, Helvetica, Arial, sans-serif",
                size=12,
                color=INK["primary"],
            ),
            paper_bgcolor=INK["surface"],
            plot_bgcolor=INK["surface"],
            colorway=list(MODEL_CLASS_COLOURS.values()),
            title=dict(font=dict(size=15, color=INK["primary"]), x=0, xanchor="left"),
            margin=dict(l=70, r=30, t=105, b=70),
            hovermode="closest",
            hoverlabel=dict(font_size=11, namelength=-1),
            legend=dict(
                bgcolor="rgba(0,0,0,0)",
                borderwidth=0,
                font=dict(size=11, color=INK["secondary"]),
                itemsizing="constant",
            ),
            xaxis=axis,
            yaxis=axis,
        )
    )


#: Figures as HTML that loads plotly.js from its CDN - what any JupyterLab can draw.
HTML_RENDERER = "html_cdn"


def use() -> None:
    """Register the template and make it the default for this session.

    Also gives figures in a Jupyter kernel an HTML fallback. There Plotly sends only its
    own mime type, which JupyterLab draws only when plotly's extension is installed in the
    environment of the *server*, not the kernel; on RenkuLab the server has an environment
    of its own, so figures come back blank, without an error. With the fallback, a
    JupyterLab with the extension draws the figure as before and one without it draws the
    HTML. Other front ends (VS Code, Colab) keep the renderer Plotly chose for them.
    """
    pio.templates[TEMPLATE_NAME] = template()
    pio.templates.default = TEMPLATE_NAME
    pio.renderers[HTML_RENDERER] = HtmlRenderer(connected=True)
    if pio.renderers.default == "plotly_mimetype":
        pio.renderers.default = f"plotly_mimetype+{HTML_RENDERER}"


def colour(model_class: str) -> str:
    return MODEL_CLASS_COLOURS.get(str(model_class), INK["secondary"])


def symbol(model_class: str) -> str:
    return MODEL_CLASS_SYMBOLS.get(str(model_class), "circle")


def dash(model_class: str) -> str:
    return MODEL_CLASS_DASH.get(str(model_class), "solid")


def class_legend(figure: go.Figure, present: list[str] | None = None,
                 mode: str = "markers") -> go.Figure:
    """Add one legend entry per modelling class.

    Individual submissions are drawn with ``showlegend=False`` - there can be
    twenty-one in one figure - so this adds the proxy traces that name the four classes.
    """
    from .registry import MODEL_CLASS_ORDER

    names = MODEL_CLASS_ORDER if present is None else [
        n for n in MODEL_CLASS_ORDER if n in {str(p) for p in present}
    ]
    for name in names:
        figure.add_trace(
            go.Scatter(
                x=[None], y=[None], mode=mode, name=name,
                line=dict(color=colour(name), width=2, dash=dash(name)),
                marker=dict(color=colour(name), size=9, symbol=symbol(name)),
                hoverinfo="skip", showlegend=True,
            )
        )
    return figure
