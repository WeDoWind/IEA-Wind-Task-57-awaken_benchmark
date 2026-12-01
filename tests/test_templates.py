"""The submission template is the interface for bringing your own model.

The participants' filled templates are not available, so the template itself is what a
third party fills. A file written here must be indistinguishable
from one the benchmark's own generator script would have produced, or a model scored
through it is being scored against a different convention from the published ones.

These tests need netCDF4 but no benchmark data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from awaken_benchmark import templates
from awaken_benchmark.build import submissions as reader

netCDF4 = pytest.importorskip("netCDF4")


# --------------------------------------------------------------------------------------
# The turbine axis - load-bearing, because names live in an attribute and data in an index
# --------------------------------------------------------------------------------------

def test_template_has_214_turbines():
    names = templates.turbine_names()
    assert len(names) == 214


def test_armadillo_flats_comes_first_then_king_plains():
    """The order is the template's; a file written in another order is mis-attributed."""
    names = templates.turbine_names()
    assert names[0] == "WAF1_WTG0001"
    assert names[125] == "WAF1_WTG0126"
    assert names[126] == "WIT_USKPL_SS001_WT001"
    assert names[-1] == "WIT_USKPL_SS001_WT088"


def test_turbine_counts_match_the_two_farms():
    names = templates.turbine_names()
    assert sum(n.startswith("WAF1_") for n in names) == 126
    assert sum(n.startswith("WIT_USKPL") for n in names) == 88


def test_king_plains_names_match_the_registry_convention():
    from awaken_benchmark.registry import turbine_id

    names = templates.turbine_names()
    assert turbine_id(64) in names
    assert turbine_id(71) in names


# --------------------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------------------

def test_blank_template_passes_the_validator(tmp_path):
    path = templates.write_turbine_response(tmp_path / "blank.nc", resolution_s=600)
    assert reader.validate_turbine_response(path) == []


def test_blank_template_is_all_nan(tmp_path):
    import xarray as xr

    path = templates.write_turbine_response(tmp_path / "blank.nc", resolution_s=600)
    dataset = xr.open_dataset(path)
    assert np.isnan(dataset.power.values).all()
    assert np.isnan(dataset.hub_height_WS.values).all()


def test_time_axis_covers_the_benchmark_day(tmp_path):
    import xarray as xr

    path = templates.write_turbine_response(tmp_path / "t.nc", resolution_s=600)
    times = pd.to_datetime(xr.open_dataset(path).time.values)
    assert len(times) == 144                       # 24 h at 10 min
    assert times[0] == pd.Timestamp("2023-08-24 00:00")
    assert times[-1] == pd.Timestamp("2023-08-24 23:50")


@pytest.mark.parametrize("resolution_s,expected", [(60, 1440), (600, 144), (1800, 48)])
def test_resolution_sets_the_number_of_steps(tmp_path, resolution_s, expected):
    import xarray as xr

    path = templates.write_turbine_response(tmp_path / f"t{resolution_s}.nc",
                                            resolution_s=resolution_s)
    assert len(xr.open_dataset(path).time) == expected


def test_power_is_written_in_watts(tmp_path):
    """The glossary defines P in W; the SCADA is in kW. The conversion lives in one place."""
    import xarray as xr

    power_kw = np.full((144, 214), 2000.0)
    path = templates.write_turbine_response(tmp_path / "p.nc", resolution_s=600,
                                            power_kw=power_kw)
    stored = xr.open_dataset(path).power.values
    assert np.nanmax(stored) == pytest.approx(2_000_000.0, rel=1e-5)


def test_power_round_trips_back_to_kilowatts(tmp_path):
    power_kw = np.full((144, 214), 2000.0)
    path = templates.write_turbine_response(tmp_path / "p.nc", resolution_s=600,
                                            power_kw=power_kw)
    frame = reader.read_turbine_response(path, "x", 3)
    assert frame.power_kw.max() == pytest.approx(2000.0, rel=1e-4)


def test_wrong_shape_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="expected"):
        templates.write_turbine_response(tmp_path / "bad.nc", resolution_s=600,
                                         power_kw=np.zeros((10, 3)))


def test_existing_file_is_not_clobbered(tmp_path):
    path = templates.write_turbine_response(tmp_path / "once.nc", resolution_s=1800)
    with pytest.raises(FileExistsError):
        templates.write_turbine_response(path, resolution_s=1800)
    templates.write_turbine_response(path, resolution_s=1800, overwrite=True)


# --------------------------------------------------------------------------------------
# The randomised file - the benchmark team's own suggestion for testing a pipeline
# --------------------------------------------------------------------------------------

def test_random_template_passes_the_validator(tmp_path):
    path = templates.random_turbine_response(tmp_path / "r.nc", resolution_s=600, seed=0)
    assert reader.validate_turbine_response(path) == []


def test_random_template_is_reproducible(tmp_path):
    import xarray as xr

    a = templates.random_turbine_response(tmp_path / "a.nc", seed=7)
    b = templates.random_turbine_response(tmp_path / "b.nc", seed=7)
    assert np.allclose(xr.open_dataset(a).power.values,
                       xr.open_dataset(b).power.values, equal_nan=True)


def test_random_template_differs_between_seeds(tmp_path):
    import xarray as xr

    a = templates.random_turbine_response(tmp_path / "a.nc", seed=1)
    b = templates.random_turbine_response(tmp_path / "b.nc", seed=2)
    assert not np.allclose(xr.open_dataset(a).power.values,
                           xr.open_dataset(b).power.values, equal_nan=True)


def test_random_power_is_physically_plausible(tmp_path):
    """Non-negative and under rated - it must be fake, not impossible."""
    frame = reader.read_turbine_response(
        templates.random_turbine_response(tmp_path / "r.nc", seed=3), "x", 3
    )
    assert frame.power_kw.min() >= 0.0
    assert frame.power_kw.max() <= 2820.0 * 1.001


# --------------------------------------------------------------------------------------
# Reading a partial farm
# --------------------------------------------------------------------------------------

def test_unmodelled_turbines_are_dropped_not_zeroed(tmp_path):
    """NaN means 'not modelled'. Reading it as zero would score a huge negative bias."""
    power_kw = np.full((144, 214), np.nan)
    power_kw[:, 126:158] = 1500.0          # 32 King Plains turbines, as DTU's WRF-LES ran
    path = templates.write_turbine_response(tmp_path / "partial.nc", resolution_s=600,
                                            power_kw=power_kw)
    frame = reader.read_turbine_response(path, "x", 3)
    assert frame.turbine.nunique() == 32
    # float32, as the benchmark's own template is - so compare with a tolerance.
    assert frame.power_kw.to_numpy() == pytest.approx(1500.0, rel=1e-6)


def test_king_plains_filter_drops_armadillo_flats(tmp_path):
    power_kw = np.full((144, 214), 1000.0)
    path = templates.write_turbine_response(tmp_path / "both.nc", resolution_s=600,
                                            power_kw=power_kw)
    frame = reader.read_turbine_response(path, "x", 3, king_plains_only=True)
    assert frame.turbine.nunique() == 88
    assert frame.turbine.str.startswith("WIT_USKPL").all()


def test_validator_catches_a_non_template_file(tmp_path):
    """A file that quietly deviates would otherwise give plausible, wrong numbers."""
    path = tmp_path / "wrong.nc"
    with netCDF4.Dataset(path, "w") as handle:
        handle.createDimension("time", 3)
        handle.createDimension("num_turbines", 5)
        handle.createVariable("power", "f4", ("time", "num_turbines"))[:] = 1.0
    problems = reader.validate_turbine_response(path)
    assert problems
    assert any("turbine_names" in p or "hub_height_WS" in p for p in problems)


def test_attributes_say_what_made_the_file(tmp_path):
    import xarray as xr

    path = templates.write_turbine_response(
        tmp_path / "mine.nc", attributes={"title": "MyModel", "source": "MyCode 1.2"})
    with xr.open_dataset(path) as dataset:
        assert dataset.attrs["title"] == "MyModel"
        assert dataset.attrs["source"] == "MyCode 1.2"
    assert reader.validate_turbine_response(path) == []


def test_attributes_cannot_overwrite_the_template_definition(tmp_path):
    with pytest.raises(ValueError, match="template's own"):
        templates.write_turbine_response(tmp_path / "bad.nc",
                                         attributes={"turbine_names": "[]"})
