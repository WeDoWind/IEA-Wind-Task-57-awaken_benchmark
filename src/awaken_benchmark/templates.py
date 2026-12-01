"""The benchmark's submission templates: their schema, and files written to it.

The AWAKEN benchmark distributed three netCDF templates and asked participants to fill
them without changing the variable names or dimensions. The templates are public; the
**filled** ones - the participants' submissions - are not available. So the template is
the interface for anyone who wants to test their own model against the AWAKEN
observations, in whatever language the model is written in.

Each template is defined once, here, as data (:data:`TEMPLATES`), and everything else is
derived from that one definition:

- **writing** a file, blank or filled - :func:`write`, :func:`write_turbine_response`,
  :func:`write_inflow`, :func:`write_wake`;
- **checking** a filled file before scoring it - :func:`validate`, which catches the
  mistakes that would otherwise score quietly and wrongly (a misspelt variable, a
  reordered turbine axis, power in kW, TI as a fraction);
- **describing** it to someone who is not using Python - :func:`describe` (every variable,
  its dimensions, units and meaning) and :func:`cdl`, the template as netCDF's own text
  format, which ``ncgen`` turns into a blank file in any toolchain. The files in
  ``templates/awaken/`` are generated from these, and a test keeps them in step.

From a shell::

    awaken-template describe inflow
    awaken-template blank inflow my_run_inflow.nc --resolution 600
    awaken-template check my_run_inflow.nc

and :func:`awaken_benchmark.contribute.from_template` (turbine response) or
:func:`awaken_benchmark.contribute.inflow_from_template` (profiles, inflow or wake) read a
filled one into the same metrics and figures the papers used. Everything is local: nothing here
uploads a file anywhere.

Fidelity to the original
------------------------
The definitions reproduce ``Create_template_turbine.py``, ``Create_template_inflow.py``
and ``Create_template_wake.py``, which the benchmark documentation links publicly: the
same variables in the same order, the same dimensions and coordinates, the same global
attributes, the 214 turbine names in the same order. ``tests/data/awaken_templates.json``
pins the headers of the published files, and the tests hold these definitions to it.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "HEIGHT_ASSIST_M",
    "HEIGHT_LIDAR_M",
    "INFLOW_VARIABLES",
    "PLANE_HEIGHTS_M",
    "TEMPLATES",
    "TEMPLATE_TURBINE_NAMES",
    "Template",
    "Variable",
    "cdl",
    "describe",
    "filled",
    "identify",
    "markdown",
    "random_turbine_response",
    "turbine_names",
    "validate",
    "write",
    "write_inflow",
    "write_turbine_response",
    "write_wake",
]

#: Start of the benchmark day; the template's time origin.
CASE_START = pd.Timestamp("2023-08-24 00:00:00")
TIME_UNITS = "seconds since 2023-08-24 00:00:00"

#: Counts from the published generator script.
N_ARMADILLO_FLATS = 126
N_KING_PLAINS = 88


def turbine_names() -> list[str]:
    """The template's 214 turbine names, in the template's order.

    Armadillo Flats ``WAF1_WTG0001``..``WAF1_WTG0126`` first, then King Plains
    ``WIT_USKPL_SS001_WT001``..``WIT_USKPL_SS001_WT088``. The order is load-bearing: the
    template stores names as a global attribute and the data as a bare index, so a file
    written in a different order is silently mis-attributed.
    """
    return (
        [f"WAF1_WTG{i:04d}" for i in range(1, N_ARMADILLO_FLATS + 1)]
        + [f"WIT_USKPL_SS001_WT{i:03d}" for i in range(1, N_KING_PLAINS + 1)]
    )


#: Materialised once, for callers that want to index into it.
TEMPLATE_TURBINE_NAMES: list[str] = turbine_names()

#: Lidar profile heights, m a.g.l.: 40 to 400 m every 10 m. The templates stop at 400 m,
#: which is why Part 2 Figs. 3 and 4 do too.
HEIGHT_LIDAR_M: np.ndarray = np.arange(40, 410, 10)
#: ASSIST temperature retrieval levels, m a.g.l.
HEIGHT_ASSIST_M: np.ndarray = np.array([
    0, 10, 21, 33, 46, 61, 77, 95, 114, 136, 159, 185, 214, 245, 280, 318, 359, 405, 456,
    512, 573, 640, 714, 795, 885, 983, 1092, 1211, 1342, 1486, 1645, 1819, 2011, 2223,
    2455, 2710, 2991, 3300, 3640, 4014,
])
#: Heights of the wake template's horizontal planes, m, as the variable names give them.
#: The submission instructions list 90.5, 217.5 and 344.5 m for three of them.
PLANE_HEIGHTS_M: tuple[int, ...] = (27, 59, 90, 122, 154, 217, 281, 344)
#: The planes' grid, every 127 m (one rotor diameter), centred on turbine E06
#: (``WIT_USKPL_SS001_WT041``). The submission instructions: *"x being north-south, y
#: east-west"*, x from 0 at the turbine to about 4 km north of it, y from 2.54 km west
#: (negative) to 2.54 km east. The file itself does not say so - it labels both "m a.g.l."
#: Note the generator's ``arange`` stops short of +2540 m.
X_NACELLE_LIDAR_M: np.ndarray = np.arange(0, 4001, 127)
Y_NACELLE_LIDAR_M: np.ndarray = np.arange(-2540, 2540, 127)
#: What each coordinate is, for the CDL - the files carry no such attribute.
COORDINATE_NOTES: dict[str, str] = {
    "height_lidar": "m above ground: the lidar profile heights",
    "height_assist": "m above ground: the ASSIST temperature retrieval levels",
    "x_nacelle_lidar": "m north of turbine E06 (WIT_USKPL_SS001_WT041), true north",
    "y_nacelle_lidar": "m east of turbine E06; negative is west",
}


# --------------------------------------------------------------------------------------
# The schema
# --------------------------------------------------------------------------------------

#: Quantity -> (units, meaning), from the benchmark glossary.
QUANTITIES: dict[str, tuple[str, str]] = {
    "u": ("m s-1", "wind velocity, west-to-east component"),
    "v": ("m s-1", "wind velocity, south-to-north component"),
    "w": ("m s-1", "vertical wind velocity, positive up"),
    "WS": ("m s-1", "horizontal wind speed"),
    "WD": ("degree", "wind direction, the direction it blows from, clockwise from north"),
    "TI": ("percent", "turbulence intensity"),
    "TKE": ("m2 s-2", "turbulence kinetic energy"),
    "T": ("K", "air temperature"),
    "L": ("m", "Obukhov length"),
    "power": ("W", "generator power"),
    "hub_height_WS": ("m s-1", "wind speed at hub height"),
}

#: How the templates spell the observation sites.
SITE_NAMES: dict[str, str] = {
    "A1": "Site A1", "A2": "Site A2", "A5": "Site A5", "B": "Site B", "E36": "Site E36",
    "C1a": "Site C1a", "G": "Site G", "H": "Site H", "GC": "Golf Course",
}


@dataclass(frozen=True)
class Variable:
    """One variable of a template: its dimensions, units and meaning."""

    name: str
    dimensions: tuple[str, ...]
    units: str
    description: str


@dataclass(frozen=True)
class Template:
    """One submission template, as the benchmark's generator script creates it.

    ``coordinates`` holds the values of every dimension that has a coordinate variable;
    ``time`` is the exception, since its length is the submission's resolution, and
    ``num_turbines`` has no coordinate - the names are the ``turbine_names`` attribute.
    """

    name: str
    title: str
    used_by: str
    dimensions: tuple[str, ...]
    variables: dict[str, Variable]
    coordinates: dict[str, np.ndarray]
    attributes: dict[str, object]
    time_unlimited: bool = False

    @property
    def file_suffix(self) -> str:
        return f"_{self.name}.nc"

    def lengths(self, resolution_s: float) -> dict[str, int]:
        lengths = {"time": _n_steps(resolution_s), "num_turbines": len(TEMPLATE_TURBINE_NAMES)}
        lengths.update({d: len(v) for d, v in self.coordinates.items()})
        return {d: lengths[d] for d in self.dimensions}


def _n_steps(resolution_s: float) -> int:
    steps = 24 * 60 * 60 / resolution_s
    if abs(steps - round(steps)) > 1e-9:
        raise ValueError(f"{resolution_s} s does not divide the 24 h day")
    return int(round(steps))


def _variable(stem: str, name: str, dimensions: tuple[str, ...], where: str) -> Variable:
    units, meaning = QUANTITIES[stem]
    return Variable(name, dimensions, units, f"{meaning}, {where}")


def _site_variables(stems, sites, kind: str) -> dict[str, Variable]:
    """``<stem>_site<SITE>`` profiles or ``<stem>_sfc_site<SITE>`` near-surface values."""
    out = {}
    for stem in stems:
        for site in sites:
            if kind == "profile":
                name, dims = f"{stem}_site{site}", ("time", "height_lidar")
                where = f"{SITE_NAMES[site]}, profile 40-400 m"
            elif kind == "assist":
                name, dims = f"{stem}_site{site}", ("time", "height_assist")
                where = f"{SITE_NAMES[site]}, profile on the ASSIST levels 0-4014 m"
            else:
                name, dims = f"{stem}_sfc_site{site}", ("time",)
                where = f"{SITE_NAMES[site]}, near the surface"
            out[name] = _variable(stem, name, dims, where)
    return out


def _turbine_response() -> Template:
    dims = ("time", "num_turbines")
    variables = {
        "hub_height_WS": _variable("hub_height_WS", "hub_height_WS", dims,
                                   "per turbine, in the order of turbine_names"),
        "power": _variable("power", "power", dims,
                           "per turbine, in the order of turbine_names"),
    }
    return Template(
        "turbine_response", "turbine response", "Part 2 Figs. 2, 5-19",
        dims, variables, {}, {"turbine_names": TEMPLATE_TURBINE_NAMES, "time": "UTC dates"},
        time_unlimited=True,
    )


def _inflow() -> Template:
    variables = {}
    variables |= _site_variables(("u", "v", "WS", "w", "WD", "TI", "TKE"),
                                 ("A1", "A2", "B", "E36"), "profile")
    variables |= _site_variables(("T",), ("B", "E36"), "assist")
    variables |= _site_variables(("u", "v", "w", "WS", "WD", "TI", "TKE", "L"),
                                 ("A1", "A2", "A5"), "surface")
    return Template(
        "inflow", "inflow", "Part 2 Figs. 3, 4 (Site A1)",
        ("time", "height_lidar", "height_assist"), variables,
        {"height_lidar": HEIGHT_LIDAR_M, "height_assist": HEIGHT_ASSIST_M},
        {"time": "UTC dates", "height_lidar_units": "m a.g.l.",
         "height_assist_units": "m a.g.l."},
    )


def _wake() -> Template:
    variables = {}
    variables |= _site_variables(("u", "v", "WS", "w", "WD", "TI", "TKE"),
                                 ("C1a", "H", "GC"), "profile")
    variables |= _site_variables(("T",), ("H", "C1a", "G", "GC"), "assist")
    variables |= _site_variables(("u", "v", "w", "WS", "WD", "TI", "TKE", "L"),
                                 ("C1a", "G", "H"), "surface")
    plane = ("time", "x_nacelle_lidar", "y_nacelle_lidar")
    for height in PLANE_HEIGHTS_M:
        for stem in ("WS", "WD"):
            name = f"{stem}_plane{height}m"
            variables[name] = _variable(stem, name, plane,
                                        f"{height} m plane over E06 (x north, y east)")
    return Template(
        "wake", "wake", "Part 2 Fig. 4 (Site H)",
        ("time", "height_lidar", "height_assist", "x_nacelle_lidar", "y_nacelle_lidar"),
        variables,
        {"height_lidar": HEIGHT_LIDAR_M, "height_assist": HEIGHT_ASSIST_M,
         "x_nacelle_lidar": X_NACELLE_LIDAR_M, "y_nacelle_lidar": Y_NACELLE_LIDAR_M},
        # The template labels the horizontal grid "m a.g.l." too; kept as published.
        {"time": "UTC dates", "height_lidar_units": "m a.g.l.",
         "height_assist_units": "m a.g.l.", "x_nacelle_lidar_units": "m a.g.l.",
         "y_nacelle_lidar_units": "m a.g.l."},
    )


#: The three templates, by name.
TEMPLATES: dict[str, Template] = {t.name: t for t in (_turbine_response(), _inflow(), _wake())}

#: Variable name -> dimensions of the inflow template, for callers of the old interface.
INFLOW_VARIABLES: dict[str, tuple[str, ...]] = {
    name: v.dimensions for name, v in TEMPLATES["inflow"].variables.items()}


def _template(template: str | Template) -> Template:
    if isinstance(template, Template):
        return template
    if template not in TEMPLATES:
        raise KeyError(f"unknown template {template!r}; one of {sorted(TEMPLATES)}")
    return TEMPLATES[template]


def describe(template: str | Template) -> pd.DataFrame:
    """Every variable of a template: name, dimensions, units and meaning."""
    spec = _template(template)
    return pd.DataFrame([{"variable": v.name, "dimensions": ", ".join(v.dimensions),
                          "units": v.units, "description": v.description}
                         for v in spec.variables.values()])


def markdown(template: str | Template) -> str:
    """:func:`describe` as a Markdown table - what ``templates/awaken/README.md`` shows."""
    rows = ["| variable | dimensions | units | meaning |", "|---|---|---|---|"]
    rows += [f"| `{r.variable}` | {r.dimensions} | {r.units} | {r.description} |"
             for r in describe(template).itertuples()]
    return "\n".join(rows)


# --------------------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------------------

def _time_axis(resolution_s: float) -> pd.DatetimeIndex:
    return pd.date_range(CASE_START, periods=_n_steps(resolution_s),
                         freq=pd.Timedelta(seconds=resolution_s))


def write(template: str | Template, path: str | Path, resolution_s: float = 600.0, *,
          values: dict[str, np.ndarray] | None = None,
          attributes: dict[str, str] | None = None, overwrite: bool = False) -> Path:
    """Write a file in one of the templates - blank, or with ``values`` filled.

    Parameters
    ----------
    template:
        ``"turbine_response"``, ``"inflow"`` or ``"wake"``.
    resolution_s:
        Your native time step in seconds. The benchmark's generators default to 60; this
        defaults to 600 because most submissions were 10 min.
    values:
        Template variable name -> array shaped as its dimensions (:func:`describe`), in the
        units the template gives. Anything not given stays NaN, which is how the template
        says "not modelled".
    attributes:
        Global attributes saying what made the file - CF's ``title``, ``source``,
        ``history``, ``comment``, ``references``. The template does not require them, but a
        file that travels on its own should carry them. They cannot replace the template's
        own attributes.
    """
    import netCDF4 as nc

    spec = _template(template)
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; pass overwrite=True to replace it")
    values = dict(values or {})
    unknown = sorted(set(values) - set(spec.variables))
    if unknown:
        raise KeyError(f"not variables of the {spec.name} template: {unknown}")
    reserved = set(spec.attributes) & set(attributes or {})
    if reserved:
        raise ValueError(f"attributes {sorted(reserved)} are the template's own")

    lengths = spec.lengths(resolution_s)
    for name, array in values.items():
        expected = tuple(lengths[d] for d in spec.variables[name].dimensions)
        if np.shape(array) != expected:
            raise ValueError(
                f"{name} has shape {np.shape(array)}, expected {expected} "
                f"({' x '.join(spec.variables[name].dimensions)} at {resolution_s} s)")

    times = _time_axis(resolution_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    with nc.Dataset(path, "w") as handle:
        for dimension in spec.dimensions:
            unlimited = dimension == "time" and spec.time_unlimited
            handle.createDimension(dimension, None if unlimited else lengths[dimension])
        for name, variable in spec.variables.items():
            # Compressed, which readers undo without being asked: a blank wake template at
            # 60 s is otherwise 120 MB of NaN.
            target = handle.createVariable(name, "f4", variable.dimensions,
                                           compression="zlib", complevel=4)
            shape = tuple(lengths[d] for d in variable.dimensions)
            # Assign through an explicit full slice: netCDF4 otherwise reshapes the value
            # in place, which NumPy >= 2.5 deprecates.
            target[(slice(None),) * len(shape)] = (
                np.asarray(values[name], dtype="f4") if name in values
                else np.full(shape, np.nan, dtype="f4"))

        time_var = handle.createVariable("time", "i8", ("time",))
        time_var.units = TIME_UNITS
        time_var.calendar = "gregorian"
        time_var[:] = nc.date2num(times.to_pydatetime(), units=time_var.units,
                                  calendar=time_var.calendar)
        for dimension, coordinate in spec.coordinates.items():
            handle.createVariable(dimension, "i8", (dimension,))[:] = coordinate

        for key, value in {**spec.attributes, **(attributes or {})}.items():
            handle.setncattr(key, value)
    return path


def write_turbine_response(path: str | Path, resolution_s: float = 600.0, *,
                           power_kw: np.ndarray | None = None,
                           hub_height_wind_speed_ms: np.ndarray | None = None,
                           attributes: dict[str, str] | None = None,
                           overwrite: bool = False) -> Path:
    """Write a turbine-response file - see :func:`write`.

    ``power_kw`` and ``hub_height_wind_speed_ms`` are ``(n_time, 214)`` arrays in the
    turbine order of :func:`turbine_names`. **Power is written in watts**, as the benchmark
    glossary specifies, so a kW array is converted here.

    Unmodelled turbines stay NaN. That is how a partial-farm submission declares its
    turbine set - do not pad with zeros, which would be read as "this turbine produced
    nothing" and score as a large negative bias.
    """
    values = {}
    if power_kw is not None:
        values["power"] = np.asarray(power_kw, dtype="f8") * 1000.0
    if hub_height_wind_speed_ms is not None:
        values["hub_height_WS"] = hub_height_wind_speed_ms
    return write("turbine_response", path, resolution_s, values=values,
                 attributes=attributes, overwrite=overwrite)


def write_inflow(path: str | Path, resolution_s: float = 600.0, *,
                 values: dict[str, np.ndarray] | None = None,
                 attributes: dict[str, str] | None = None,
                 overwrite: bool = False) -> Path:
    """Write an inflow file - profiles at A1, A2, B, E36 - see :func:`write`.

    ``(n_time, 37)`` for a lidar profile such as ``WS_siteA1`` (:data:`HEIGHT_LIDAR_M`),
    ``(n_time, 40)`` for ``T_siteB`` and ``T_siteE36`` (:data:`HEIGHT_ASSIST_M`),
    ``(n_time,)`` for a near-surface value such as ``L_sfc_siteA1``. A height your model
    does not reach stays NaN.
    """
    return write("inflow", path, resolution_s, values=values, attributes=attributes,
                 overwrite=overwrite)


def write_wake(path: str | Path, resolution_s: float = 600.0, *,
               values: dict[str, np.ndarray] | None = None,
               attributes: dict[str, str] | None = None,
               overwrite: bool = False) -> Path:
    """Write a wake file - profiles at C1a, H, Golf Course, and the E06 planes.

    Planes such as ``WS_plane122m`` are ``(n_time, 32, 40)`` on :data:`X_NACELLE_LIDAR_M`
    and :data:`Y_NACELLE_LIDAR_M`. See :func:`write`.
    """
    return write("wake", path, resolution_s, values=values, attributes=attributes,
                 overwrite=overwrite)


def random_turbine_response(path: str | Path, resolution_s: float = 600.0, *,
                            seed: int = 0, overwrite: bool = False) -> Path:
    """Write a template filled with **randomised, clearly fake** power values.

    For testing a pipeline without the participants' submissions, which are not
    available.

    The values are a smooth diurnal shape with noise, scaled to a plausible fraction of
    rated power. They are **not a model result and not anyone's submission** - they exist
    so that the read/score/plot path can be exercised end to end.

    A random field will of course score badly against the observations. That is the
    point: if it scored well, the scoring would be broken.
    """
    rng = np.random.default_rng(seed)
    times = _time_axis(resolution_s)
    names = turbine_names()

    hours = times.hour + times.minute / 60.0 + times.second / 3600.0
    # One farm-wide diurnal shape, plus per-turbine offsets and noise.
    shape = 0.55 + 0.35 * np.sin(2 * np.pi * (hours - 9.0) / 24.0)
    per_turbine = rng.normal(1.0, 0.12, size=len(names))
    field = np.outer(shape, per_turbine)
    field += rng.normal(0.0, 0.05, size=field.shape)

    # King Plains turbines are 2.82 MW; Armadillo Flats are a mix, but this is synthetic.
    power_kw = np.clip(field, 0.0, 1.0) * 2820.0
    return write_turbine_response(path, resolution_s, power_kw=power_kw,
                                  overwrite=overwrite)


# --------------------------------------------------------------------------------------
# Checking
# --------------------------------------------------------------------------------------

def _names_attribute(value) -> list[str]:
    """``turbine_names`` as stored: a string array, or the repr of a Python list."""
    if isinstance(value, str):
        import ast

        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            value = [n.strip().strip("'\"") for n in value.strip("[]").split(",")]
    return [str(n) for n in np.atleast_1d(value)]


def identify(variables) -> str | None:
    """Which template a set of variable names belongs to, or ``None``."""
    names = set(variables)
    if {"power", "hub_height_WS"} & names:
        return "turbine_response"
    if any(n.startswith(("WS_plane", "WD_plane")) for n in names) or any(
            n.endswith(("_siteH", "_siteC1a", "_siteGC")) for n in names):
        return "wake"
    if any("_site" in n for n in names):
        return "inflow"
    return None


#: Plausible ranges of filled values, and what a value outside them usually means.
_PLAUSIBLE: dict[str, tuple[float, float, str]] = {
    "WS": (0.0, 60.0, "m/s"), "hub_height_WS": (0.0, 60.0, "m/s"),
    "WD": (0.0, 360.0, "degrees from north"),
}


def _check_values(name: str, data: np.ndarray, stem: str) -> list[str]:
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return []
    problems = []
    if stem in _PLAUSIBLE:
        low, high, unit = _PLAUSIBLE[stem]
        if finite.min() < low or finite.max() > high:
            problems.append(f"{name}: values {finite.min():.4g} to {finite.max():.4g} fall "
                            f"outside {low:g}-{high:g} {unit}")
    if stem == "power" and finite.max() < 1.0e4:
        problems.append(f"{name}: peaks at {finite.max():.4g} - the template wants W; is it "
                        "kW?")
    if stem == "TI" and 0.0 < np.median(finite) < 1.0:
        problems.append(f"{name}: median {np.median(finite):.3g} - the template wants per "
                        "cent; is it a fraction?")
    if stem == "T" and np.median(finite) < 150.0:
        problems.append(f"{name}: median {np.median(finite):.4g} - the template wants K; is "
                        "it degrees Celsius?")
    return problems


def validate(path: str | Path, template: str | None = None) -> list[str]:
    """Check a file against its template. Returns a list of problems, empty if fine.

    Worth running before trusting any file: the template says "do NOT change the variable
    names and heights", and a file that quietly did would otherwise give plausible, wrong
    numbers. Checks the dimensions and coordinates, that every variable is present and
    nothing unknown is (a misspelt variable is read as missing), the turbine order, the time
    axis, and that filled values are in the template's units. A blank template passes.
    """
    import netCDF4 as nc

    problems: list[str] = []
    with nc.Dataset(path) as handle:
        names = [n for n in handle.variables if n not in handle.dimensions]
        kind = template or identify(names)
        if kind is None:
            return ["matches none of the templates (no power, *_site* or *_plane* variable)"]
        spec = _template(kind)

        for dimension in spec.dimensions:
            if dimension not in handle.dimensions:
                problems.append(f"missing dimension {dimension!r}")
        for dimension, expected in spec.coordinates.items():
            if dimension in handle.dimensions and dimension in handle.variables:
                found = np.asarray(handle.variables[dimension][:])
                if found.shape != expected.shape or not np.allclose(found, expected):
                    problems.append(f"{dimension} differs from the template's "
                                    f"{expected[0]}..{expected[-1]} ({len(expected)} values)")
            elif dimension in handle.dimensions:
                problems.append(f"no coordinate variable {dimension!r}")
        if "num_turbines" in spec.dimensions and "num_turbines" in handle.dimensions:
            if len(handle.dimensions["num_turbines"]) != len(TEMPLATE_TURBINE_NAMES):
                problems.append(f"num_turbines is {len(handle.dimensions['num_turbines'])}, "
                                f"the template has {len(TEMPLATE_TURBINE_NAMES)}")

        missing = [n for n in spec.variables if n not in handle.variables]
        if missing:
            problems.append(f"missing variables: {missing[:6]}"
                            + (f" and {len(missing) - 6} more" if len(missing) > 6 else ""))
        extra = [n for n in names if n not in spec.variables]
        if extra:
            problems.append(f"not variables of the {spec.name} template (misspelt?): {extra}")
        for name, variable in spec.variables.items():
            if name not in handle.variables:
                continue
            found = handle.variables[name]
            if tuple(found.dimensions) != variable.dimensions:
                problems.append(f"{name} has dimensions {tuple(found.dimensions)}, the "
                                f"template {variable.dimensions}")
                continue
            if found.dtype.kind != "f":
                problems.append(f"{name} is {found.dtype}, not floating point")
                continue
            stem = name if name in QUANTITIES else name.split("_", 1)[0]
            problems += _check_values(name, np.ma.filled(found[:].astype("f8"), np.nan), stem)

        if "turbine_names" in spec.attributes:
            if "turbine_names" not in handle.ncattrs():
                problems.append("no 'turbine_names' global attribute")
            elif _names_attribute(handle.getncattr("turbine_names")) != TEMPLATE_TURBINE_NAMES:
                problems.append("turbine_names differ from the template's 214 names in "
                                "order - every turbine's data would go to the wrong turbine")

        if "time" not in handle.variables:
            problems.append("no 'time' coordinate")
        else:
            variable = handle.variables["time"]
            try:
                stamps = pd.to_datetime([str(t) for t in nc.num2date(
                    variable[:], variable.units, getattr(variable, "calendar", "standard"))])
            except (AttributeError, ValueError) as error:
                problems.append(f"time cannot be decoded: {error}")
            else:
                if len(stamps) > 1:
                    steps = np.diff(stamps.asi8) / 1e9
                    if np.ptp(steps) > 1e-6:
                        problems.append(f"time steps are not uniform ({steps.min():g} to "
                                        f"{steps.max():g} s)")
                outside = ((stamps < CASE_START)
                           | (stamps >= CASE_START + pd.Timedelta(days=1))).sum()
                if outside:
                    problems.append(f"{outside} time stamps fall outside 24 August 2023 UTC")
    return problems


def filled(path: str | Path) -> list[str]:
    """The template variables of a file that hold at least one value."""
    import netCDF4 as nc

    with nc.Dataset(path) as handle:
        return [n for n, v in handle.variables.items() if n not in handle.dimensions
                and v.dtype.kind == "f" and np.isfinite(np.ma.filled(v[:], np.nan)).any()]


# --------------------------------------------------------------------------------------
# The template as CDL, for any toolchain
# --------------------------------------------------------------------------------------

def _cdl_values(values) -> str:
    items = [str(int(v)) for v in values]
    lines, line = [], []
    for item in items:
        if sum(len(i) + 2 for i in line) + len(item) > 76:
            lines.append(", ".join(line))
            line = []
        line.append(item)
    lines.append(", ".join(line))
    return ",\n    ".join(lines)


def cdl(template: str | Template, resolution_s: float = 600.0) -> str:
    """The template as CDL, netCDF's own text format - its schema, in any language.

    ``ncgen -4 -o mine.nc <file>.cdl`` builds a blank file from it, every value NaN. Units
    and meanings are comments, so the file it builds has exactly the template's variables
    and attributes; the one addition is ``_FillValue = NaN``, so that what you leave
    unwritten reads as "not modelled", as in the published templates.
    """
    spec = _template(template)
    lengths = spec.lengths(resolution_s)
    steps = _n_steps(resolution_s)
    lines = [
        f"netcdf template_{spec.name} {{",
        f"// The {spec.title} template of the AWAKEN wind farm benchmark (IEA Wind Task 57).",
        f"// Used by {spec.used_by}. Generated by awaken_benchmark.templates.cdl - do not edit.",
        "//",
        f"//     ncgen -4 -o mine{spec.file_suffix} template_{spec.name}.cdl",
        "//",
        "// builds a blank file, every value NaN. Fill what your model computes and leave the",
        "// rest NaN - that is how the template says \"not modelled\". Written for one value",
        f"// every {resolution_s:g} s ({steps} steps); for another resolution change the time",
        "// dimension and the time values below. Time stamps are seconds since 2023-08-24",
        "// 00:00 UTC; say whether yours label window starts or centres when you score it.",
        "dimensions:",
    ]
    for dimension in spec.dimensions:
        if dimension == "time" and spec.time_unlimited:
            lines.append(f"\ttime = UNLIMITED ; // ({steps} currently)")
        else:
            lines.append(f"\t{dimension} = {lengths[dimension]} ;")
    lines.append("variables:")
    for variable in spec.variables.values():
        lines.append(f"\tfloat {variable.name}({', '.join(variable.dimensions)}) ;")
        lines.append(f"\t\t{variable.name}:_FillValue = NaNf ;")
        lines.append(f"\t\t// {variable.units}: {variable.description}")
    lines += ["\tint64 time(time) ;",
              f'\t\ttime:units = "{TIME_UNITS}" ;',
              '\t\ttime:calendar = "gregorian" ;']
    for dimension in spec.coordinates:
        lines.append(f"\tint64 {dimension}({dimension}) ;")
        if dimension in COORDINATE_NOTES:
            lines.append(f"\t\t// {COORDINATE_NOTES[dimension]}")
    lines.append("")
    lines.append("// global attributes:")
    for key, value in spec.attributes.items():
        if key == "turbine_names":
            names = ", ".join(f'"{n}"' for n in value)
            lines.append(f"\t\tstring :turbine_names = {names} ;")
        else:
            lines.append(f'\t\t:{key} = "{value}" ;')
    lines.append("data:")
    lines.append("")
    seconds = (np.arange(steps) * resolution_s).astype(int)
    lines.append(f" time = {_cdl_values(seconds)} ;")
    for dimension, coordinate in spec.coordinates.items():
        lines.append("")
        lines.append(f" {dimension} = {_cdl_values(coordinate)} ;")
    lines.append("}")
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    """``awaken-template``: describe, write and check files in the benchmark templates."""
    parser = argparse.ArgumentParser(prog="awaken-template", description=main.__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the three templates")
    show = sub.add_parser("describe", help="every variable of a template")
    show.add_argument("template", choices=sorted(TEMPLATES))
    blank = sub.add_parser("blank", help="write a blank template to fill")
    blank.add_argument("template", choices=sorted(TEMPLATES))
    blank.add_argument("path", type=Path)
    blank.add_argument("--resolution", type=float, default=600.0, help="seconds (600)")
    text = sub.add_parser("cdl", help="print a template as CDL, for ncgen")
    text.add_argument("template", choices=sorted(TEMPLATES))
    text.add_argument("--resolution", type=float, default=600.0, help="seconds (600)")
    check = sub.add_parser("check", help="check a filled file against its template")
    check.add_argument("path", type=Path)
    args = parser.parse_args(argv)

    if args.command == "list":
        for spec in TEMPLATES.values():
            print(f"{spec.name:18s} {len(spec.variables):3d} variables  {spec.used_by}")
    elif args.command == "describe":
        with pd.option_context("display.max_rows", None, "display.width", 200,
                               "display.max_colwidth", 90):
            print(describe(args.template).to_string(index=False))
    elif args.command == "blank":
        write(args.template, args.path, args.resolution)
        print(f"wrote {args.path}: blank {args.template} template at {args.resolution:g} s")
    elif args.command == "cdl":
        print(cdl(args.template, args.resolution), end="")
    else:
        problems = validate(args.path)
        import netCDF4 as nc

        with nc.Dataset(args.path) as handle:
            kind = identify(n for n in handle.variables if n not in handle.dimensions)
        values = filled(args.path)
        for problem in problems:
            print(f"  problem: {problem}")
        # A problem may be the structure or only the values, so the verdict counts them
        # rather than calling the file a mismatch.
        count = f"{len(problems)} problem{'s' if len(problems) != 1 else ''}"
        status = f"has {count} against" if problems else "matches"
        total = len(TEMPLATES[kind].variables) if kind else 0
        print(f"{args.path.name} {status} the {kind or 'no'} template; "
              f"{len(values)} of {total} variables hold values"
              + (f": {', '.join(values[:8])}{' ...' if len(values) > 8 else ''}"
                 if values else ""))
        return 1 if problems else 0
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
