"""Tests for the things that would silently give wrong numbers.

None of these read a data file. They are all small hand-built frames with a known
answer, because the failures worth catching here are not crashes - they are a figure
that draws beautifully and is half a window out.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from awaken_benchmark import metrics
from awaken_benchmark.registry import (
    INFLOW_ROW,
    classify_stability,
    turbine_id,
    turbine_number,
    turbine_pairs,
)

DAY = pd.Timestamp("2023-08-24")


# --------------------------------------------------------------------------------------
# Coordinates
# --------------------------------------------------------------------------------------

def test_local_frame_origin_is_zero():
    x, y = metrics.to_local_frame(*metrics.LOCAL_ORIGIN)
    assert abs(float(x)) < 1e-6
    assert abs(float(y)) < 1e-6


def test_local_frame_axes_point_east_and_north():
    lat0, lon0 = metrics.LOCAL_ORIGIN
    east_x, east_y = metrics.to_local_frame(lat0, lon0 + 0.01)
    north_x, north_y = metrics.to_local_frame(lat0 + 0.01, lon0)
    assert east_x > 0 and abs(float(east_y)) < 1e-6
    assert north_y > 0 and abs(float(north_x)) < 1e-6


def test_local_frame_scale_is_metres():
    """0.01 deg of latitude is ~1.11 km; of longitude at 36.4 N, ~0.90 km."""
    lat0, lon0 = metrics.LOCAL_ORIGIN
    _, north = metrics.to_local_frame(lat0 + 0.01, lon0)
    east, _ = metrics.to_local_frame(lat0, lon0 + 0.01)
    assert 1105 < float(north) < 1115
    assert 890 < float(east) < 900


def test_local_frame_matches_haversine_over_the_domain():
    """The tangent-plane approximation must hold across the ~30 km AWAKEN domain."""
    lat0, lon0 = metrics.LOCAL_ORIGIN
    lat, lon = lat0 - 0.28, lon0 - 0.12          # roughly Site E36
    x, y = metrics.to_local_frame(lat, lon)
    planar = float(np.hypot(x, y))

    radius = 6371008.8
    phi1, phi2 = np.radians([lat0, lat])
    dphi, dlam = np.radians(lat - lat0), np.radians(lon - lon0)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    great_circle = 2 * radius * np.arcsin(np.sqrt(a))

    assert abs(planar - great_circle) / great_circle < 2e-3


def test_angular_difference_wraps():
    assert metrics.angular_difference_deg(10, 350) == pytest.approx(20)
    assert metrics.angular_difference_deg(350, 10) == pytest.approx(-20)
    assert metrics.angular_difference_deg(180, 0) == pytest.approx(-180)


# --------------------------------------------------------------------------------------
# Time - the convention this benchmark turns on
# --------------------------------------------------------------------------------------

def _minutely(values, start=DAY) -> pd.DataFrame:
    return pd.DataFrame({
        "time": pd.date_range(start, periods=len(values), freq="1min"),
        "power_kw": np.asarray(values, dtype=float),
    })


def test_resample_average_labels_window_centres():
    """A 10 min mean of 00:00-00:10 is stamped 00:05, matching the observation files."""
    out = metrics.resample(_minutely(range(20)), 600, "average", value="power_kw")
    assert list(out.time) == [DAY + pd.Timedelta(minutes=5),
                              DAY + pd.Timedelta(minutes=15)]
    assert out.power_kw.tolist() == [4.5, 14.5]


def test_resample_instantaneous_samples_not_averages():
    """A snapshot model is compared against a snapshot, never a window mean."""
    values = list(range(20))
    out = metrics.resample(_minutely(values), 600, "instantaneous", value="power_kw")
    # The value at the window centre (minute 5 and minute 15), not the mean (4.5, 14.5).
    assert out.power_kw.tolist() == [5.0, 15.0]


def test_resample_steady_state_collapses_to_one_row():
    out = metrics.resample(_minutely(range(60)), 7200, "steady-state", value="power_kw")
    assert len(out) == 1
    assert out.power_kw.iloc[0] == pytest.approx(29.5)


def test_resample_groups_by_turbine_independently():
    frame = pd.concat([
        _minutely(range(20)).assign(turbine="A"),
        _minutely(np.arange(20) * 10).assign(turbine="B"),
    ], ignore_index=True)
    out = metrics.resample(frame, 600, "average", value="power_kw", by="turbine")
    assert out[out.turbine == "A"].power_kw.tolist() == [4.5, 14.5]
    assert out[out.turbine == "B"].power_kw.tolist() == [45.0, 145.0]


def test_resample_label_start_shifts_back_by_half_a_window():
    centres = metrics.resample(_minutely(range(20)), 600, "average", value="power_kw")
    starts = metrics.resample(_minutely(range(20)), 600, "average", value="power_kw",
                              label="start")
    assert (centres.time - starts.time).unique().tolist() == [pd.Timedelta(minutes=5)]


def test_match_aligns_a_start_labelled_submission():
    """The template's 00:00, 00:10, ... is start-labelled; it must land on the centres."""
    observed = _minutely(np.arange(30) * 1.0).assign(turbine="A")
    modelled = pd.DataFrame({
        "time": [DAY, DAY + pd.Timedelta(minutes=10), DAY + pd.Timedelta(minutes=20)],
        "turbine": "A",
        "power_kw": [100.0, 200.0, 300.0],
    })
    out = metrics.match(observed, modelled, resolution_s=600, averaging="average",
                        submission_label="start")
    assert len(out) == 3
    assert out.observed.tolist() == [4.5, 14.5, 24.5]
    assert out.modelled.tolist() == [100.0, 200.0, 300.0]


def test_match_with_the_wrong_label_convention_finds_nothing():
    """The half-window error must fail loudly (empty), not quietly (shifted numbers)."""
    observed = _minutely(np.arange(30) * 1.0).assign(turbine="A")
    modelled = pd.DataFrame({
        "time": [DAY, DAY + pd.Timedelta(minutes=10)],
        "turbine": "A", "power_kw": [100.0, 200.0],
    })
    right = metrics.match(observed, modelled, resolution_s=600, averaging="average",
                          submission_label="start")
    wrong = metrics.match(observed, modelled, resolution_s=600, averaging="average",
                          submission_label="center")
    assert len(right) == 2
    assert len(wrong) == 0


def test_match_respects_each_submission_resolution():
    """Two submissions at different resolutions get differently resampled observations."""
    observed = _minutely(np.arange(60) * 1.0).assign(turbine="A")
    for resolution, expected_first in ((600, 4.5), (1800, 14.5)):
        modelled = pd.DataFrame({
            "time": [DAY], "turbine": "A", "power_kw": [0.0],
        })
        out = metrics.match(observed, modelled, resolution_s=resolution,
                            averaging="average", submission_label="start")
        assert out.observed.iloc[0] == pytest.approx(expected_first)


def test_restrict_to_case_day_drops_the_previous_day():
    frame = pd.DataFrame({"time": pd.to_datetime(
        ["2023-08-23 12:00", "2023-08-24 00:00", "2023-08-24 23:59", "2023-08-25 00:00"]
    )})
    assert len(metrics.restrict_to_case_day(frame)) == 2


# --------------------------------------------------------------------------------------
# Error metrics
# --------------------------------------------------------------------------------------

def test_bias_pct_normalises_by_the_mean_observed():
    assert metrics.bias_pct([100, 100], [110, 110]) == pytest.approx(10.0)
    assert metrics.bias_pct([100, 300], [110, 330]) == pytest.approx(10.0)


def test_bias_pct_is_not_a_mean_of_ratios():
    """A near-zero observation must not be able to dominate the metric."""
    observed = [1.0, 1000.0]
    modelled = [2.0, 1000.0]
    assert metrics.bias_pct(observed, modelled) == pytest.approx(0.0999, abs=1e-3)


def test_mae_and_correlation_ignore_nans():
    assert metrics.mae([1, 2, np.nan], [2, 4, 100]) == pytest.approx(1.5)
    assert metrics.correlation([1, 2, 3, np.nan], [2, 4, 6, 0]) == pytest.approx(1.0)


def test_metrics_return_nan_when_nothing_overlaps():
    assert np.isnan(metrics.mae([np.nan], [1.0]))
    assert np.isnan(metrics.bias_pct([np.nan], [1.0]))
    assert np.isnan(metrics.correlation([1.0, 2.0], [np.nan, np.nan]))


def test_correlation_of_a_constant_is_nan_not_one():
    assert np.isnan(metrics.correlation([1, 1, 1, 1], [1, 2, 3, 4]))


def test_mae_pct_of_nameplate():
    # 300 kW against a 2.82 MW turbine is ~10.6 %, the paper's "~11 %" for inflow rows.
    assert metrics.mae_pct_of_nameplate([0, 0], [300, 300]) == pytest.approx(10.6, abs=0.1)


# --------------------------------------------------------------------------------------
# Partial farms
# --------------------------------------------------------------------------------------

def _farm(n_turbines: int, n_steps: int = 3) -> pd.DataFrame:
    return pd.DataFrame([
        {"time": DAY + pd.Timedelta(minutes=i), "turbine": f"T{t}", "power_kw": 100.0}
        for i in range(n_steps) for t in range(n_turbines)
    ])


def test_farm_total_sums_only_the_turbines_given():
    observed = _farm(10)
    modelled_turbines = {"T0", "T1", "T2"}
    total = metrics.farm_total(observed, turbines=modelled_turbines)
    assert total.power_kw.tolist() == [300.0, 300.0, 300.0]
    assert total.n_turbines.tolist() == [3, 3, 3]


def test_farm_total_over_everything_by_default():
    assert metrics.farm_total(_farm(10)).power_kw.tolist() == [1000.0] * 3


def test_farm_total_keeps_an_all_nan_step_as_nan():
    """min_count=1: a step where nothing was measured is missing, not zero."""
    frame = _farm(2)
    frame.loc[frame.time == DAY, "power_kw"] = np.nan
    total = metrics.farm_total(frame)
    assert np.isnan(total.power_kw.iloc[0])
    assert total.power_kw.iloc[1] == 200.0


def test_partial_farm_total_is_not_the_full_farm_total():
    """The mistake this guards against: scoring a 32-turbine LES against 88 turbines."""
    observed = _farm(88)
    partial = {f"T{i}" for i in range(32)}
    assert (metrics.farm_total(observed, turbines=partial).power_kw.iloc[0]
            < metrics.farm_total(observed).power_kw.iloc[0])


# --------------------------------------------------------------------------------------
# SCADA conditioning
# --------------------------------------------------------------------------------------

def test_filter_scada_nans_curtailed_samples_without_dropping_rows():
    frame = pd.DataFrame({
        "time": pd.date_range(DAY, periods=4, freq="1min"),
        "turbine": "WIT_USKPL_SS001_WT001",
        "power_kw": [100.0, 200.0, 300.0, 400.0],
        "curtailment": [0, 1, 0, 1],
    })
    out = metrics.filter_scada(frame)
    assert len(out) == 4                       # the time axis keeps its length
    assert out.power_kw.isna().tolist() == [False, True, False, True]


def test_filter_scada_removes_the_shut_down_turbines():
    frame = pd.DataFrame({
        "time": DAY,
        "turbine": ["WIT_USKPL_SS001_WT011", "WIT_USKPL_SS001_WT001"],
        "power_kw": [0.0, 100.0],
        "curtailment": [0, 0],
    })
    out = metrics.filter_scada(frame)
    assert out.turbine.tolist() == ["WIT_USKPL_SS001_WT001"]


# --------------------------------------------------------------------------------------
# Power ratios
# --------------------------------------------------------------------------------------

def test_power_ratio_divides_the_right_way_round():
    frame = pd.DataFrame({
        "time": list(pd.date_range(DAY, periods=2, freq="1min")) * 2,
        "turbine": ["W", "W", "R", "R"],
        "power_kw": [50.0, 100.0, 100.0, 100.0],
    })
    out = metrics.power_ratio(frame, "W", "R")
    assert out.ratio.tolist() == [0.5, 1.0]


def test_power_ratio_guards_against_division_by_zero():
    frame = pd.DataFrame({
        "time": list(pd.date_range(DAY, periods=2, freq="1min")) * 2,
        "turbine": ["W", "W", "R", "R"],
        "power_kw": [50.0, 100.0, 0.0, 100.0],
    })
    out = metrics.power_ratio(frame, "W", "R")
    assert np.isnan(out.ratio.iloc[0])
    assert out.ratio.iloc[1] == 1.0


# --------------------------------------------------------------------------------------
# Terrain
# --------------------------------------------------------------------------------------

def _flat_grid(step=100.0, half=1500.0, slope=0.0) -> pd.DataFrame:
    coords = np.arange(-half, half + step, step)
    xx, yy = np.meshgrid(coords, coords)
    return pd.DataFrame({
        "x_m": xx.ravel(), "y_m": yy.ravel(),
        "elevation_m": 300.0 + slope * yy.ravel(),
    })


def test_relative_elevation_is_zero_on_flat_terrain():
    turbines = pd.DataFrame({"turbine": ["T"], "x_m": [0.0], "y_m": [0.0],
                             "elevation_m": [300.0]})
    out = metrics.relative_elevation(turbines, _flat_grid(), wind_direction_deg=180.0)
    assert out.dz_rel_m.iloc[0] == pytest.approx(0.0, abs=1e-9)


def test_relative_elevation_is_negative_when_the_upwind_terrain_is_higher():
    """Southerly flow (180 deg) looks south; terrain rising to the south gives dz < 0."""
    grid = _flat_grid(slope=-0.05)   # elevation increases towards negative y (south)
    turbines = pd.DataFrame({"turbine": ["T"], "x_m": [0.0], "y_m": [0.0],
                             "elevation_m": [300.0]})
    out = metrics.relative_elevation(turbines, grid, wind_direction_deg=180.0)
    assert out.dz_rel_m.iloc[0] < 0


def test_relative_elevation_follows_the_wind_direction():
    """The same turbine on the same slope flips sign when the wind reverses."""
    grid = _flat_grid(slope=-0.05)
    turbines = pd.DataFrame({"turbine": ["T"], "x_m": [0.0], "y_m": [0.0],
                             "elevation_m": [300.0]})
    southerly = metrics.relative_elevation(turbines, grid, wind_direction_deg=180.0)
    northerly = metrics.relative_elevation(turbines, grid, wind_direction_deg=0.0)
    assert southerly.dz_rel_m.iloc[0] < 0 < northerly.dz_rel_m.iloc[0]


# --------------------------------------------------------------------------------------
# Registry logic
# --------------------------------------------------------------------------------------

def test_turbine_id_round_trip():
    assert turbine_id(64) == "WIT_USKPL_SS001_WT064"
    assert turbine_number(turbine_id(64)) == 64
    assert turbine_number("WAF1_WTG0001") is None


def test_classify_stability():
    assert classify_stability(50.0) == "stable"
    assert classify_stability(-50.0) == "unstable"
    assert classify_stability(1e6) == "neutral"
    assert classify_stability(np.nan) is None


def test_classify_stability_vectorised():
    out = classify_stability([50.0, -50.0, 1e6])
    assert list(out) == ["stable", "unstable", "neutral"]


def _layout() -> pd.DataFrame:
    """A toy King Plains: an inflow row in the south, two rows north of it."""
    rows = []
    for number, x, y in [(63, -2000.0, -3000.0), (71, 2000.0, -3000.0),
                         (20, -2000.0, 0.0), (47, 2000.0, 0.0),
                         (21, -1900.0, 1000.0), (48, 2100.0, 1000.0)]:
        rows.append({"turbine": turbine_id(number), "turbine_number": float(number),
                     "x_m": x, "y_m": y})
    return pd.DataFrame(rows)


def test_turbine_pairs_never_pair_a_turbine_with_itself():
    for sector in ("east", "west"):
        for waked, reference in turbine_pairs(_layout(), sector=sector):
            assert waked != reference


def test_turbine_pairs_reference_the_inflow_row():
    for sector in ("east", "west"):
        for _, reference in turbine_pairs(_layout(), sector=sector):
            assert reference in INFLOW_ROW


def test_turbine_pairs_split_east_and_west():
    east = {w for w, _ in turbine_pairs(_layout(), sector="east")}
    west = {w for w, _ in turbine_pairs(_layout(), sector="west")}
    assert east & west == set()
    assert 47 in east and 20 in west          # the two the paper names by number


def test_turbine_pairs_reject_a_bad_sector():
    with pytest.raises(ValueError, match="sector"):
        turbine_pairs(_layout(), sector="north")
