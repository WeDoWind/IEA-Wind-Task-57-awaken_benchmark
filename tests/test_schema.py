"""The template schema is the published templates, and its checks catch the silent mistakes.

``tests/data/awaken_templates.json`` pins the headers of the three templates the benchmark
published. Everything a modeller is handed - the schema, the writers, the CDL files in
``templates/awaken/`` - is held to it here, so none of them can drift from what the
participants filled. The validator is then tried against the mistakes that would otherwise
read, score and plot without complaint.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from awaken_benchmark import templates

netCDF4 = pytest.importorskip("netCDF4")

ROOT = Path(__file__).resolve().parents[1]
PINNED = json.loads((ROOT / "tests" / "data" / "awaken_templates.json").read_text())["templates"]
NAMES = ("turbine_response", "inflow", "wake")


def _header(path: Path) -> dict:
    with netCDF4.Dataset(path) as nc:
        return {
            "variables": {n: {"dtype": v.dtype.str, "dimensions": list(v.dimensions)}
                          for n, v in nc.variables.items()},
            "dimensions": {k: {"length": len(d), "unlimited": d.isunlimited()}
                           for k, d in nc.dimensions.items()},
            "attributes": {a: (list(map(str, np.atleast_1d(nc.getncattr(a))))
                               if a == "turbine_names" else nc.getncattr(a))
                           for a in nc.ncattrs()},
            "coordinates": {c: nc.variables[c][:].tolist() for c in nc.variables
                            if c in nc.dimensions and c != "time"},
        }


def _same_structure(found: dict, pinned: dict) -> None:
    """Everything but the time axis, whose length is the resolution."""
    assert list(found["variables"]) == list(pinned["variables"])
    for name, spec in pinned["variables"].items():
        assert found["variables"][name]["dtype"] == spec["dtype"], name
        assert found["variables"][name]["dimensions"] == spec["dimensions"], name
    assert found["attributes"] == pinned["attributes"]
    assert found["coordinates"] == pinned["coordinates"]
    for dimension, spec in pinned["dimensions"].items():
        assert found["dimensions"][dimension]["unlimited"] == spec["unlimited"], dimension
        if dimension != "time":
            assert found["dimensions"][dimension]["length"] == spec["length"], dimension


# --------------------------------------------------------------------------------------
# The schema is the published templates
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
def test_schema_has_the_published_variables_in_order(name):
    spec, pinned = templates.TEMPLATES[name], PINNED[name]
    assert list(spec.variables) + ["time"] + list(spec.coordinates) == list(pinned["variables"])
    assert list(spec.dimensions) == list(pinned["dimensions"])
    for variable in spec.variables.values():
        assert list(variable.dimensions) == pinned["variables"][variable.name]["dimensions"]


@pytest.mark.parametrize("name", NAMES)
def test_writer_reproduces_the_published_template(name, tmp_path):
    path = templates.write(name, tmp_path / f"blank_{name}.nc", resolution_s=3600)
    _same_structure(_header(path), PINNED[name])


def test_the_published_templates_were_generated_at_60_s():
    for name in NAMES:
        assert PINNED[name]["time"] == {"first": 0, "step": 60, "n": 1440}


# --------------------------------------------------------------------------------------
# The files in templates/awaken/ are generated from the schema
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
def test_shipped_cdl_is_current(name):
    shipped = (ROOT / "templates" / "awaken" / f"template_{name}.cdl").read_text()
    assert shipped == templates.cdl(name), "run python scripts/write_templates.py"


def test_readme_tables_are_current():
    spec = importlib.util.spec_from_file_location("write_templates",
                                                  ROOT / "scripts" / "write_templates.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    readme = (ROOT / "templates" / "awaken" / "README.md").read_text()
    assert module.variables_section() in readme, "run python scripts/write_templates.py"


@pytest.mark.skipif(shutil.which("ncgen") is None, reason="ncgen (netCDF-C tools) not on PATH")
@pytest.mark.parametrize("name", NAMES)
def test_ncgen_builds_the_template_from_the_cdl(name, tmp_path):
    path = tmp_path / f"{name}.nc"
    subprocess.run(["ncgen", "-4", "-o", str(path),
                    str(ROOT / "templates" / "awaken" / f"template_{name}.cdl")], check=True)
    _same_structure(_header(path), PINNED[name])
    assert templates.validate(path) == []


# --------------------------------------------------------------------------------------
# The validator catches what would otherwise score quietly and wrongly
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", NAMES)
def test_a_blank_template_validates(name, tmp_path):
    assert templates.validate(templates.write(name, tmp_path / "blank.nc", 3600)) == []


def _turbines(tmp_path, power_kw, **kwargs):
    return templates.write_turbine_response(tmp_path / "t.nc", 3600, power_kw=power_kw,
                                            overwrite=True, **kwargs)


def test_power_in_kilowatts_is_caught(tmp_path):
    path = _turbines(tmp_path, np.full((24, 214), 1.5))          # 1.5 kW -> written as W
    assert any("is it kW" in p for p in templates.validate(path))
    assert not templates.validate(_turbines(tmp_path, np.full((24, 214), 1500.0)))


def test_a_reordered_turbine_axis_is_caught(tmp_path):
    path = _turbines(tmp_path, np.full((24, 214), 1500.0))
    with netCDF4.Dataset(path, "a") as handle:
        handle.turbine_names = templates.turbine_names()[::-1]
    assert any("wrong turbine" in p for p in templates.validate(path))


def test_a_misspelt_variable_is_caught(tmp_path):
    path = templates.write_inflow(tmp_path / "i.nc", 3600)
    with netCDF4.Dataset(path, "a") as handle:
        handle.renameVariable("WS_siteA1", "WS_siteA01")
    problems = templates.validate(path)
    assert any("missing variables" in p and "WS_siteA1" in p for p in problems)
    assert any("misspelt" in p and "WS_siteA01" in p for p in problems)


@pytest.mark.parametrize("variable, value, message", [
    ("TI_siteA1", 0.12, "fraction"),
    ("T_siteB", 25.0, "Celsius"),
    ("WD_siteA1", 400.0, "outside"),
    ("WS_siteA1", -3.0, "outside"),
])
def test_values_in_the_wrong_units_are_caught(tmp_path, variable, value, message):
    shape = tuple(templates.TEMPLATES["inflow"].lengths(3600)[d]
                  for d in templates.TEMPLATES["inflow"].variables[variable].dimensions)
    path = templates.write_inflow(tmp_path / "i.nc", 3600,
                                  values={variable: np.full(shape, value)})
    assert any(message in p and variable in p for p in templates.validate(path))


def test_shifted_heights_are_caught(tmp_path):
    path = templates.write_inflow(tmp_path / "i.nc", 3600)
    with netCDF4.Dataset(path, "a") as handle:
        handle.variables["height_lidar"][:] = templates.HEIGHT_LIDAR_M + 5
    assert any("height_lidar differs" in p for p in templates.validate(path))


def test_the_template_is_recognised_from_its_variables():
    for name in NAMES:
        assert templates.identify(templates.TEMPLATES[name].variables) == name
    assert templates.identify(["something_else"]) is None


# --------------------------------------------------------------------------------------
# The command line
# --------------------------------------------------------------------------------------

def test_check_exits_zero_on_a_good_file_and_one_on_a_bad_one(tmp_path, capsys):
    good = templates.write("wake", tmp_path / "w.nc", 3600)
    assert templates.main(["check", str(good)]) == 0
    assert "matches the wake template" in capsys.readouterr().out

    bad = _turbines(tmp_path, np.full((24, 214), 1.5))
    assert templates.main(["check", str(bad)]) == 1
    assert "is it kW" in capsys.readouterr().out


def test_blank_writes_a_template_at_the_given_resolution(tmp_path):
    path = tmp_path / "mine_inflow.nc"
    assert templates.main(["blank", "inflow", str(path), "--resolution", "60"]) == 0
    with netCDF4.Dataset(path) as handle:
        assert len(handle.dimensions["time"]) == 1440


# --------------------------------------------------------------------------------------
# Reading profiles from the wake template
# --------------------------------------------------------------------------------------

def test_wake_profiles_read_back_by_site(tmp_path):
    from awaken_benchmark import contribute

    lengths = templates.TEMPLATES["wake"].lengths(3600)
    speed = np.full((lengths["time"], lengths["height_lidar"]), 9.0)
    temperature = np.full((lengths["time"], lengths["height_assist"]), 290.0)
    path = templates.write_wake(tmp_path / "w.nc", 3600,
                                values={"WS_siteH": speed, "T_siteG": temperature})
    frame = contribute.inflow_from_template(path, label="Mine", phase=3)
    assert set(frame.site) == {"H", "G"}
    assert np.allclose(frame[frame.site == "H"].wind_speed_ms, 9.0)
