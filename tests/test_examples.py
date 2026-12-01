"""The shipped example submission is what it says it is.

``examples/awaken/`` holds a filled submission template - Participant 2's setup, re-run -
as the worked example of bringing a model in. A file that drifted from the template
would still score and still plot, just wrongly: power in kW read as watts is a factor of
1000, a reordered turbine axis attributes every turbine's power to its neighbour. These
check the file itself, so they need no data directory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from awaken_benchmark import templates
from awaken_benchmark.registry import KING_PLAINS_NAMEPLATE_MW

xr = pytest.importorskip("xarray")
pytest.importorskip("netCDF4")

EXAMPLE = (Path(__file__).resolve().parents[1] / "examples" / "awaken"
           / "p02-pywake-supergaussian_phase1_turbine_response.nc")


@pytest.fixture(scope="module")
def example():
    with xr.open_dataset(EXAMPLE) as dataset:
        yield dataset.load()


def test_it_passes_the_template_validator():
    from awaken_benchmark.build.submissions import validate_turbine_response

    assert validate_turbine_response(EXAMPLE) == []


def test_turbines_are_in_the_template_order(example):
    """Names live in a global attribute and data in a bare index: order is load-bearing."""
    from awaken_benchmark.build.submissions import _turbine_names

    assert _turbine_names(example) == templates.turbine_names()


def test_a_full_day_at_ten_minutes(example):
    times = example.time.values
    assert len(times) == 144
    assert (np.diff(times) == np.timedelta64(600, "s")).all()
    assert str(times[0]).startswith("2023-08-24T00:00")


def test_power_is_in_watts(example):
    """The template wants watts. A kW file would peak near 2820, not 2.82 million."""
    peak = float(example.power.max())
    assert 0.5 * KING_PLAINS_NAMEPLATE_MW * 1e6 < peak <= 1.01 * KING_PLAINS_NAMEPLATE_MW * 1e6


def test_only_turbines_without_a_position_are_left_empty(example):
    """8 turbines have no registry position (3 shut down at King Plains, 5 removed at
    Armadillo Flats) and stay NaN - the template's way of saying "not modelled"."""
    empty = example.power.isnull().all("time")
    assert int(empty.sum()) == 8
    assert not bool(example.power.isel(num_turbines=~empty.values).isnull().any())


def test_it_says_what_made_it(example):
    """Found on its own, the file must not pass for Participant 2's submission."""
    for attribute in ("title", "source", "comment", "references"):
        assert example.attrs.get(attribute), f"no {attribute!r} attribute"
    assert "re-run" in example.attrs["title"].lower()
    assert "not" in example.attrs["comment"].lower()


# --------------------------------------------------------------------------------------
# How the example appears in the figures
# --------------------------------------------------------------------------------------

def test_a_brought_in_model_gets_a_clean_identifier():
    from awaken_benchmark.contribute import _identifier

    assert _identifier("DTU PyWake + Super Gaussian (re-run)") == (
        "user-dtu-pywake-super-gaussian-re-run")


def test_figures_name_a_brought_in_model():
    """The subtitle names the model by its label - "(re-run)" says what it is."""
    import pandas as pd

    from awaken_benchmark import figures

    rerun = pd.DataFrame({"submission_id": ["p02-pywake-supergaussian-rerun"],
                          "label": ["DTU PyWake + Super Gaussian (re-run)"]})
    assert figures._note(rerun) == "Modelled: DTU PyWake + Super Gaussian (re-run)."

    registered = pd.DataFrame({"submission_id": ["p02-pywake-supergaussian"],
                               "label": ["PyWake + Super Gaussian"]})
    assert figures._note(registered) == "1 submission."


# --------------------------------------------------------------------------------------
# The inflow file from the same run
# --------------------------------------------------------------------------------------

INFLOW = EXAMPLE.with_name("p02-pywake-supergaussian_phase1_inflow.nc")


@pytest.fixture(scope="module")
def inflow():
    with xr.open_dataset(INFLOW) as dataset:
        yield dataset.load()


def test_inflow_is_the_benchmark_template(inflow):
    assert set(inflow.data_vars) == set(templates.INFLOW_VARIABLES)
    assert inflow.height_lidar.values.tolist() == templates.HEIGHT_LIDAR_M.tolist()
    assert len(inflow.time) == 144


def test_inflow_covers_the_heights_pywake_has_and_no_others(inflow):
    """WIFA's site spans 27-344 m; the template's 350-400 m must stay NaN, not be invented."""
    for site in ("A1", "A2", "B", "E36"):
        finite = np.isfinite(inflow[f"WS_site{site}"].values).all(axis=0)
        assert inflow.height_lidar.values[finite].tolist() == list(range(40, 350, 10)), site
    assert bool(inflow.u_siteA1.isnull().all()) and bool(inflow.TKE_siteA1.isnull().all())


def test_inflow_ti_is_in_per_cent(inflow):
    """The template wants per cent; a fraction would read as a near-laminar inflow."""
    ti = inflow.TI_siteA1.values
    assert 2.0 < np.nanmedian(ti) < 60.0


def test_inflow_says_what_made_it(inflow):
    assert "re-run" in inflow.attrs["title"].lower()
    assert "extrapolat" in inflow.attrs["comment"]


# --------------------------------------------------------------------------------------
# The wake file from the same run
# --------------------------------------------------------------------------------------

WAKE = EXAMPLE.with_name("p02-pywake-supergaussian_phase1_wake.nc")
PLANES = [f"{stem}_plane{h}m" for h in templates.PLANE_HEIGHTS_M for stem in ("WS", "WD")]


@pytest.fixture(scope="module")
def wake():
    with xr.open_dataset(WAKE) as dataset:
        yield dataset.load()


def test_the_check_reports_one_problem_and_it_is_the_model():
    """PyWake's linear superposition drives the wind speed below zero at a few points of the
    27 m plane, just above the rotor's bottom tip and close to a turbine. The check is right
    to say so, and the file keeps what the model produced."""
    problems = templates.validate(WAKE)
    assert len(problems) == 1
    assert problems[0].startswith("WS_plane27m:") and "outside 0-60 m/s" in problems[0]


def test_negative_speeds_are_rare_and_only_at_27_m(wake):
    for height in templates.PLANE_HEIGHTS_M:
        negative = int((wake[f"WS_plane{height}m"] < 0).sum())
        assert negative == 0 or (height == 27 and negative / wake.WS_plane27m.size < 1e-3)


def test_wake_profiles_cover_the_heights_pywake_has_and_no_others(wake):
    for site in ("C1a", "H", "GC"):
        finite = np.isfinite(wake[f"WS_site{site}"].values).all(axis=0)
        assert wake.height_lidar.values[finite].tolist() == list(range(40, 350, 10)), site
    for name in ("T_siteH", "T_siteG", "WS_sfc_siteH", "L_sfc_siteG", "u_siteH"):
        assert bool(wake[name].isnull().all()), f"{name} is not modelled"


def test_every_plane_is_filled(wake):
    for name in PLANES:
        assert bool(np.isfinite(wake[name].values).all()), name


def test_the_planes_are_laid_out_as_documented(wake):
    """x north of E06, y east. Site H is 2.9 km north of E06, so it is inside the grid, and
    the 90 m plane there agrees with the Site H profile. Lay x east instead and H falls
    outside the grid altogether."""
    north, east = 2866.0, -164.0          # Site H from E06, true north and east
    plane = wake.WS_plane90m.interp(x_nacelle_lidar=north, y_nacelle_lidar=east)
    profile = wake.WS_siteH.sel(height_lidar=90)
    assert float(abs(plane - profile).median()) < 0.05


def test_wake_says_what_made_it(wake):
    assert "re-run" in wake.attrs["title"].lower()
    assert "true north" in wake.attrs["comment"]


def test_fig_4_has_both_sites_from_the_two_files():
    """Fig. 4 is Site H minus Site A1: H from the wake file, A1 from the inflow file."""
    import pandas as pd

    from awaken_benchmark import contribute

    identity = dict(label="DTU PyWake + Super Gaussian (re-run)",
                    submission_id="p02-pywake-supergaussian-rerun", phase=1,
                    submission_label="start")
    with pytest.warns(UserWarning, match="WS_plane27m"):
        far = contribute.inflow_from_template(WAKE, **identity)
    near = contribute.inflow_from_template(INFLOW, **identity)
    profiles = pd.concat([near, far], ignore_index=True)
    assert {"A1", "H"} <= set(profiles.site)
    at = profiles[profiles.time == pd.Timestamp("2023-08-24 06:00")].pivot_table(
        index="height_m", columns="site", values="wind_speed_ms")
    deficit = at.H - at.A1
    assert deficit.loc[40:130].lt(-0.5).all()           # a wake deficit at rotor heights
    assert abs(deficit.loc[300:340]).lt(0.1).all()      # and none well above the rotors
