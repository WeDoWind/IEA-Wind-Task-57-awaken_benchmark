"""The visual language has load-bearing properties; these pin them.

The palette was not chosen by eye. It is one of only two four-slot orderings from the
reference categorical ramps that clears the **all-pairs** colour-vision and
normal-vision separation floors in both light and dark mode - which matters because the
scatter and small-multiple figures here can put any two classes side by side.

Measured with the reference validator at the time of writing (OKLab dE x100):

===========  ==========================  =========================
mode         worst all-pairs CVD dE      worst all-pairs normal dE
===========  ==========================  =========================
light        13.0  (magenta vs blue)     19.6  (magenta vs yellow)
dark          6.9  (green vs yellow)     19.3  (magenta vs yellow)
===========  ==========================  =========================

The dark CVD figure sits in the 6-8 band, which is legal only with a second,
colour-independent channel - hence :data:`MODEL_CLASS_SYMBOLS` and the requirement that
every small-multiple panel is titled with its submission.
"""

from __future__ import annotations

import pandas as pd
import pytest

from awaken_benchmark import plots, style
from awaken_benchmark.registry import MODEL_CLASS_ORDER


def test_every_model_class_has_a_colour_symbol_and_dash():
    for model_class in MODEL_CLASS_ORDER:
        assert model_class in style.MODEL_CLASS_COLOURS
        assert model_class in style.MODEL_CLASS_SYMBOLS
        assert model_class in style.MODEL_CLASS_DASH


def test_colours_are_distinct():
    assert len(set(style.MODEL_CLASS_COLOURS.values())) == len(MODEL_CLASS_ORDER)


def test_symbols_are_distinct():
    """The second channel is worthless if two classes share a marker."""
    assert len(set(style.MODEL_CLASS_SYMBOLS.values())) == len(MODEL_CLASS_ORDER)


def test_dark_palette_covers_the_same_classes():
    assert set(style.MODEL_CLASS_COLOURS_DARK) == set(style.MODEL_CLASS_COLOURS)


def test_unknown_class_falls_back_without_raising():
    assert style.colour("Quantum") == style.INK["secondary"]
    assert style.symbol("Quantum") == "circle"
    assert style.dash("Quantum") == "solid"


def test_bias_colourscale_is_diverging_with_a_neutral_midpoint():
    """A hue at the centre would read as a third category rather than 'no difference'."""
    positions = [p for p, _ in style.BIAS_COLORSCALE]
    assert positions[0] == 0.0 and positions[-1] == 1.0
    assert positions == sorted(positions)
    midpoint = dict(style.BIAS_COLORSCALE)[0.5]
    red, green, blue = (int(midpoint[i:i + 2], 16) for i in (1, 3, 5))
    assert max(red, green, blue) - min(red, green, blue) < 12   # effectively grey


def test_mae_colourscale_is_sequential_and_darkens():
    """Sequential means one hue, light to dark - never a rainbow."""
    def luminance(hex_colour: str) -> float:
        r, g, b = (int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    values = [luminance(c) for _, c in style.MAE_COLORSCALE]
    assert values == sorted(values, reverse=True)


def test_template_registers_and_is_light():
    style.use()
    import plotly.io as pio

    assert pio.templates.default == style.TEMPLATE_NAME
    assert pio.templates[style.TEMPLATE_NAME].layout.paper_bgcolor == style.INK["surface"]


def test_class_legend_adds_one_entry_per_class_present():
    figure = plots.figure("t")
    style.class_legend(figure, ["Engineering", "LES"])
    names = [trace.name for trace in figure.data]
    assert names == ["Engineering", "LES"]


def test_class_legend_keeps_the_fidelity_order():
    figure = plots.figure("t")
    style.class_legend(figure, ["LES", "Engineering", "RANS"])
    assert [t.name for t in figure.data] == ["Engineering", "RANS", "LES"]


# --------------------------------------------------------------------------------------
# plots primitives, on frames small enough to reason about
# --------------------------------------------------------------------------------------

def _frame() -> pd.DataFrame:
    return pd.DataFrame({
        "submission_id": ["a", "a", "b", "b"],
        "label": ["A", "A", "B", "B"],
        "participant": ["P", "P", "Q", "Q"],
        "model_class": ["LES", "LES", "Engineering", "Engineering"],
        "x_m": [0.0, 100.0, 0.0, 100.0],
        "y_m": [0.0, 100.0, 0.0, 100.0],
        "turbine_number": [1.0, 2.0, 1.0, 2.0],
        "bias_pct": [-5.0, 5.0, -1.0, 1.0],
        "mae_kw": [100.0, 200.0, 50.0, 75.0],
    })


def test_sort_submissions_orders_by_class_then_label():
    ordered = plots.sort_submissions(_frame())
    assert ordered.model_class.iloc[0] == "Engineering"   # before LES


def test_grid_makes_one_panel_per_submission():
    figure = plots.grid(_frame(), "t")
    assert set(figure._awaken_panels) == {"a", "b"}
    assert [label for _, label, _ in figure._awaken_panel_order] == ["B", "A"]


def test_grid_panel_titles_name_the_submissions():
    """Identity must never rest on colour alone when classes share four hues."""
    figure = plots.grid(_frame(), "t")
    titles = [a.text for a in figure.layout.annotations]
    assert "A" in titles and "B" in titles


def test_turbine_map_draws_one_trace_per_submission_into_its_panel():
    figure = plots.grid(_frame(), "t")
    plots.turbine_map(figure, _frame(), colour_by="bias_pct")
    assert len(figure.data) == 2


def test_turbine_map_picks_diverging_for_signed_values():
    figure = plots.figure("t")
    plots.turbine_map(figure, _frame(), colour_by="bias_pct", per_submission=False)
    assert figure.data[0].marker.cmin == pytest.approx(-figure.data[0].marker.cmax)


def test_turbine_map_picks_sequential_for_unsigned_values():
    figure = plots.figure("t")
    plots.turbine_map(figure, _frame(), colour_by="mae_kw", per_submission=False)
    assert figure.data[0].marker.cmin == 0.0


def test_histogram_counts_submissions_not_rows():
    figure = plots.figure("t")
    per_submission = _frame().groupby(
        ["submission_id", "label", "model_class"], observed=True
    )[["bias_pct"]].mean().reset_index()
    plots.histogram(figure, per_submission, "bias_pct")
    assert sum(sum(trace.y) for trace in figure.data) == 2
