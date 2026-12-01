"""Profiles: the inflow template, and Fig. 3's window matching.

Two silent failures guarded here. A file that drifts from the benchmark's inflow template
reads back as plausible profiles at the wrong heights or sites. And a profile compared
against the observations from a *neighbouring* 10 min window looks like a model error of
whatever the wind did in ten minutes - at the 06:00 low-level jet, a lot.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from awaken_benchmark import contribute, figures, templates

pytest.importorskip("netCDF4")
xr = pytest.importorskip("xarray")


# --------------------------------------------------------------------------------------
# The inflow template, as Create_template_inflow.py writes it
# --------------------------------------------------------------------------------------

def test_inflow_template_matches_the_generator(tmp_path):
    path = templates.write_inflow(tmp_path / "blank_inflow.nc")
    with xr.open_dataset(path) as dataset:
        assert dict(dataset.sizes) == {"time": 144, "height_lidar": 37, "height_assist": 40}
        assert dataset.height_lidar.values.tolist() == list(range(40, 410, 10))
        assert dataset.height_assist.values[-1] == 4014
        assert set(dataset.data_vars) == set(templates.INFLOW_VARIABLES)
        assert len(dataset.data_vars) == 54   # 7 x 4 profiles, 2 T, 8 x 3 near-surface
        assert dataset.attrs["height_lidar_units"] == "m a.g.l."
        assert bool(dataset.WS_siteA1.isnull().all())


def test_a_filled_inflow_file_reads_back_as_written(tmp_path):
    speed = np.full((144, 37), np.nan)
    speed[:, :21] = np.linspace(4.0, 12.0, 21)          # 40-240 m, nothing above
    path = templates.write_inflow(tmp_path / "mine_inflow.nc",
                                  values={"WS_siteA1": speed})
    frame = contribute.inflow_from_template(path, label="Mine", phase=1,
                                            submission_label="start")
    a1 = frame[frame.site == "A1"]
    assert sorted(a1.height_m.unique()) == list(range(40, 250, 10))   # NaN heights dropped
    at = a1[a1.time == a1.time.min()].sort_values("height_m")
    assert np.allclose(at.wind_speed_ms, np.linspace(4.0, 12.0, 21), atol=1e-5)
    assert frame.resolution_s.iloc[0] == 600.0                        # from the time axis
    assert set(frame.site) == {"A1"}


def test_the_inflow_template_refuses_what_it_does_not_hold(tmp_path):
    with pytest.raises(KeyError, match="not variables of the inflow template"):
        templates.write_inflow(tmp_path / "x.nc", values={"WS_siteH": np.zeros((144, 37))})
    with pytest.raises(ValueError, match="expected"):
        templates.write_inflow(tmp_path / "y.nc", values={"WS_siteA1": np.zeros((144, 21))})


# --------------------------------------------------------------------------------------
# Fig. 3: the model's window is the observations' window
# --------------------------------------------------------------------------------------

def _profiles(stamps, label, resolution_s=600.0):
    rows = [{"time": pd.Timestamp(t), "site": "A1", "height_m": 100.0,
             "wind_speed_ms": float(i)} for i, t in enumerate(stamps)]
    return pd.DataFrame(rows).assign(
        submission_id="mine", label="Mine", participant="Mine",
        model_class="Engineering", resolution_s=resolution_s, averaging="average",
        submission_label=label, phase=1)


def test_06_00_is_the_window_that_starts_at_06_00():
    start, centre = figures._window("2023-08-24 06:00")
    assert centre == pd.Timestamp("2023-08-24 06:05")


@pytest.mark.parametrize("label, stamps, expected", [
    # start-labelled: the 06:00 row is [06:00, 06:10)
    ("start", ["2023-08-24 05:50", "2023-08-24 06:00", "2023-08-24 06:10"], 1.0),
    # centre-labelled: the same window is stamped 06:05
    ("center", ["2023-08-24 05:55", "2023-08-24 06:05", "2023-08-24 06:15"], 1.0),
])
def test_the_model_window_matches_the_observed_one(label, stamps, expected):
    profile = figures._modelled_profile(_profiles(stamps, label), "A1",
                                        pd.Timestamp("2023-08-24 06:00"), phase=1)
    assert profile.wind_speed_ms.tolist() == [expected]


def test_a_finer_model_is_averaged_over_the_observed_window():
    stamps = pd.date_range("2023-08-24 05:58", "2023-08-24 06:12", freq="1min")
    profile = figures._modelled_profile(_profiles(stamps, "start", 60.0), "A1",
                                        pd.Timestamp("2023-08-24 06:00"), phase=1)
    # 1 min windows starting 06:00..06:09 are rows 2..11 of the series
    assert profile.wind_speed_ms.tolist() == [np.mean(range(2, 12))]
