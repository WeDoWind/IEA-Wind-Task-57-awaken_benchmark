"""Static metadata for the AWAKEN wind farm wake benchmark.

Everything here is transcribed from the authoritative sources and kept out of the
notebooks, so that the figures read as figures:

* Bodini, N. *et al.* (2026). *The AWAKEN wind farm benchmark - Part 2: Modeling results*,
  Wind Energ. Sci. 11, 3107-3135. https://doi.org/10.5194/wes-11-3107-2026
  (Table 1 = data released per phase, Table 2 = participants, Sect. 3 = model setups)
* Bodini, N. *et al.* (2026). *The AWAKEN wind farm benchmark - Part 1: Observed
  conditions*, Wind Energ. Sci. 11, 4093-4110. https://doi.org/10.5194/wes-11-4093-2026
* The benchmark documentation, https://awaken-benchmark.readthedocs.io/ - site
  coordinates, the submission templates, and the per-phase instructions.

**The unit of analysis is a submission, not a participant.** Table 2 of Part 2 records
"Yes x2", "Yes x3" and "Yes x4": Equinor submitted two PyWake variants, USP three added-TKE
variants, Fraunhofer IWES four FOXES configurations, and Meteodyn two Phase 3 setups.
Sixteen participants produced **41 submission-phase records**. Keying anything on
``participant`` silently averages those variants together, so every table here is keyed on
``(submission_id, phase)`` and carries ``participant`` as an attribute.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

__all__ = [
    "CASE_DATE",
    "MODEL_CLASS_ORDER",
    "PARTICIPANTS",
    "PHASES",
    "SITES",
    "SUBMISSIONS",
    "exclusions",
    "participants",
    "sites",
    "submissions",
]

# --------------------------------------------------------------------------------------
# The case study
# --------------------------------------------------------------------------------------

#: The benchmark day. Everything is UTC; see :mod:`awaken_benchmark.metrics`
#: for how submissions at different resolutions are compared against it.
CASE_DATE = "2023-08-24"

#: Both wind farms, Part 1 Table 1.
FARMS: dict[str, str] = {
    "King Plains": "The validation farm: 88 turbines, the target of every figure.",
    "Armadillo Flats": (
        "Upwind neighbour, 126 turbines. Participants modelled it so that farm-to-farm "
        "wakes were represented, but its SCADA was never released, so it is never "
        "validated against."
    ),
}

#: Nameplate capacity of a King Plains turbine, MW. Every King Plains turbine is the same
#: GE 2.82-127 model (turbine registry ``turbine_nameplate``), which is what makes the
#: paper's "~11 % of the nameplate capacity" phrasing well defined.
KING_PLAINS_NAMEPLATE_MW = 2.82
KING_PLAINS_ROTOR_DIAMETER_M = 127.0
KING_PLAINS_HUB_HEIGHT_M = 88.5

#: Turbines shut down for the whole of 24 August 2023 and removed from the updated
#: turbine spreadsheet (benchmark documentation, Phase 2 "UPDATES from phase 1").
#: They are still present in the SCADA file and in the submission template.
SHUT_DOWN_TURBINES: tuple[str, ...] = (
    "WIT_USKPL_SS001_WT011",
    "WIT_USKPL_SS001_WT029",
    "WIT_USKPL_SS001_WT079",
)

#: Turbines the paper singles out, by the short number it calls them (Part 2 Fig. 1).
#: Figure 5 follows 64 and 71; they sit in the southernmost row and are never waked by
#: King Plains itself under the southerly flow of the benchmark day.
INFLOW_TURBINES_HIGHLIGHTED: tuple[int, ...] = (64, 71)

#: The turbine carrying the nacelle lidar whose planes define the wake template's
#: coordinate frame (benchmark documentation, Phase 1 submission instructions).
NACELLE_LIDAR_TURBINE = "WIT_USKPL_SS001_WT041"  # alias E06

#: The southernmost row of King Plains: turbines 63-71, alias row H.
#:
#: These are the inflow turbines. Under the southerly flow of the benchmark day nothing
#: in King Plains wakes them, which is why Part 2 uses them as the denominators of every
#: power ratio and why Phase 2 released SCADA power for exactly this set.
INFLOW_ROW: tuple[int, ...] = (63, 64, 65, 66, 67, 68, 69, 70, 71)

#: East/west split of the farm, in the local frame - so x < 0 is the western portion.
#:
#: The local frame's origin is the mean position of the operating King Plains turbines,
#: so this is the farm's own east-west centre of mass rather than an arbitrary line. It
#: puts turbine 20 in the west and turbine 47 in the east, which is how Part 2 Sect. 4.1
#: describes them.
WEST_EAST_SPLIT_X_M = 0.0


def turbine_pairs(turbines: pd.DataFrame, sector: str = "east", *,
                  reference_row: tuple[int, ...] = INFLOW_ROW,
                  split_x_m: float = WEST_EAST_SPLIT_X_M) -> list[tuple[int, int]]:
    """``[(waked, reference), ...]`` for the power-ratio figures.

    .. warning::

       **This is a reconstruction, not the paper's list.** Part 2 Figs. 11 and 12 plot
       "selected turbine pairs", highlighted in orange and green on the map in Fig. 1,
       and neither the paper nor its supplement writes the pairs out. What the text does
       give is the rule - *"each ratio is defined with a waked turbine in the numerator
       and an upwind turbine (located in the southernmost row) in the denominator"*,
       split into a western and an eastern transect - and that rule is what this
       implements: every waked turbine in the sector, paired with the turbine of the
       southernmost row nearest to it in the east-west direction.

       The two pairs the text happens to name, turbine 20 in the west and turbine 47 in
       the east, both come out in the right sector here. The rest are ours. Getting the
       published selection is on the list of things to ask the authors for; until then,
       correlations computed with these pairs are reproducible and well defined but are
       not the paper's numbers.

    ``sector`` is ``"east"`` or ``"west"``.
    """
    if sector not in ("east", "west"):
        raise ValueError(f"sector must be 'east' or 'west', got {sector!r}")

    located = turbines.dropna(subset=["x_m", "y_m", "turbine_number"])
    references = located[located.turbine_number.isin(reference_row)]
    if references.empty:
        return []

    in_sector = (located.x_m < split_x_m if sector == "west"
                 else located.x_m >= split_x_m)
    waked = located[in_sector & ~located.turbine_number.isin(reference_row)]

    pairs = []
    for row in waked.sort_values(["y_m", "x_m"]).itertuples():
        nearest = references.iloc[(references.x_m - row.x_m).abs().argmin()]
        pairs.append((int(row.turbine_number), int(nearest.turbine_number)))
    return pairs


def turbine_id(number: int) -> str:
    """``64`` -> ``"WIT_USKPL_SS001_WT064"`` - the paper's short name to the SCADA name."""
    return f"WIT_USKPL_SS001_WT{number:03d}"


def turbine_number(turbine: str) -> int | None:
    """The inverse of :func:`turbine_id`; ``None`` for an Armadillo Flats turbine."""
    if not turbine.startswith("WIT_USKPL_SS001_WT"):
        return None
    return int(turbine.removeprefix("WIT_USKPL_SS001_WT"))


# --------------------------------------------------------------------------------------
# Phases (Part 2 Sect. 2 and Table 1)
# --------------------------------------------------------------------------------------

PHASES: dict[int, dict] = {
    1: dict(
        name="Phase 1: the baseline",
        opened="2024-05-28",
        deadline="2024-09-01",
        released=(
            "Limited inflow observations at Site A1 only (profiling lidar wind speed, "
            "scanning-lidar TI/TKE at 110 m, surface temperature at B, Obukhov length "
            "at A1), the open-source turbine models, turbine locations, topography and "
            "land use. No SCADA."
        ),
        blind=True,
    ),
    2: dict(
        name="Phase 2: model improvement with inflow observations",
        opened="2024-11-12",
        deadline="2025-01-15",
        released=(
            "All inflow observations (A1, A2, B, E36, A5) plus limited SCADA: "
            "curtailment and yaw misalignment for every King Plains turbine, and power "
            "for turbines 63-71 only."
        ),
        blind=False,
    ),
    3: dict(
        name="Phase 3: model improvement with inflow and wake observations",
        opened="2025-03-13",
        deadline="2025-04-30",
        released=(
            "All inflow and wake observations (C1a, G, H, Golf Course, E06 nacelle "
            "lidar) and the complete King Plains SCADA."
        ),
        blind=False,
    ),
}

PHASE_ORDER: list[int] = [1, 2, 3]


# --------------------------------------------------------------------------------------
# Observation sites
# --------------------------------------------------------------------------------------
# Coordinates are the documentation's DMS values, converted to decimal degrees. Where a
# raw netCDF also carries an instrument position we keep it in ``reported_lat/lon`` -
# they agree to within ~60 m for A1, A2, C1a and H, but the Site B profiling lidar
# reports a position ~20 km away that is plainly a stale instrument config, not the site.
# ``build/observations.py`` checks this and ``tests/test_registry.py`` pins it.


@dataclass(frozen=True)
class Site:
    name: str
    latitude: float
    longitude: float
    region: str            # Inflow | Inter-farm | Intra-farm | Downwind
    instruments: tuple[str, ...]
    phase_released: int    # first phase in which anything from this site was released


SITES: dict[str, Site] = {
    "A1": Site("A1", 36.362111, -97.404556, "Inflow",
               ("Scanning lidar", "Profiling lidar", "Sonic anemometer"), 1),
    "A2": Site("A2", 36.318194, -97.409083, "Inflow",
               ("Scanning lidar", "Profiling lidar", "Sonic anemometer"), 2),
    "A5": Site("A5", 36.361806, -97.381611, "Inflow", ("Sonic anemometer",), 2),
    "B": Site("B", 36.231778, -97.558667, "Inflow",
              ("Profiling lidar", "Infrared spectrometer"), 1),
    "E36": Site("E36", 36.116944, -97.510889, "Inflow",
                ("Profiling lidar", "Infrared spectrometer"), 2),
    "C1a": Site("C1a", 36.361611, -97.510028, "Inter-farm",
                ("Profiling lidar", "Infrared spectrometer"), 3),
    "G": Site("G", 36.399472, -97.408028, "Intra-farm",
              ("Infrared spectrometer", "Sonic anemometer"), 3),
    "Golf Course": Site("Golf Course", 36.379747, -97.523475, "Inter-farm",
                        ("Scanning lidar", "Infrared spectrometer"), 3),
    "H": Site("H", 36.436861, -97.407750, "Downwind",
              ("Scanning lidar", "Profiling lidar", "Sonic anemometer"), 3),
}

#: Short codes used in file names, e.g. ``GC_ASSIST.nc`` for the Golf Course.
SITE_FILE_CODES: dict[str, str] = {"GC": "Golf Course"}

#: The upwind/downwind pair whose difference is the wind speed deficit of Part 2 Fig. 4.
#: Site H is roughly 22 rotor diameters downwind of King Plains (Part 2 Sect. 4.1).
DEFICIT_PAIR = ("H", "A1")


def sites() -> pd.DataFrame:
    """One row per observation site."""
    return pd.DataFrame(
        [
            dict(site=s.name, latitude=s.latitude, longitude=s.longitude,
                 region=s.region, instruments=", ".join(s.instruments),
                 phase_released=s.phase_released)
            for s in SITES.values()
        ]
    )


# --------------------------------------------------------------------------------------
# Model classes
# --------------------------------------------------------------------------------------
# The paper gives each submission its own colour, which makes the small-multiple figures
# read as "a lot of models disagree". The story they actually tell is about the four
# modelling classes, so that is what carries colour here (see awaken_benchmark.style).

MODEL_CLASS_ORDER: list[str] = ["Engineering", "RANS", "Mesoscale", "LES"]

MODEL_CLASS_LONG: dict[str, str] = {
    "Engineering": "Engineering / steady-state wake model",
    "RANS": "Reynolds-averaged Navier-Stokes",
    "Mesoscale": "Mesoscale NWP with a wind farm parameterisation",
    "LES": "Large-eddy simulation",
}


# --------------------------------------------------------------------------------------
# Participants (Part 2 Table 2)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Participant:
    id: int
    label: str
    organization: str
    country: str
    people: str


PARTICIPANTS: dict[int, Participant] = {
    1: Participant(1, "DTU PyWAsP", "Technical University of Denmark", "Denmark",
                   "Rogier Floors"),
    2: Participant(2, "DTU PyWake", "Technical University of Denmark", "Denmark",
                   "Julian Quick"),
    3: Participant(3, "Equinor PyWake", "Equinor", "Norway",
                   "Camille Dubreuil, Knut S. Seim"),
    4: Participant(4, "Fraunhofer IWES", "Fraunhofer IWES", "Germany", "Jonas Schulte"),
    5: Participant(5, "TUM", "Technical University of Munich", "Germany",
                   "Desirae Major, Carlo Bottasso"),
    6: Participant(6, "DTU EllipSys", "Technical University of Denmark", "Denmark",
                   "M. Paul van der Laan"),
    7: Participant(7, "Meteodyn", "Meteodyn", "France", "Ru Li"),
    8: Participant(8, "Equinor WRF", "Equinor", "Norway", "Anh Kiet Nguyen"),
    9: Participant(9, "PNNL", "Pacific Northwest National Laboratory", "USA",
                   "Raj K. Rai, Colleen M. Kaul"),
    10: Participant(10, "TNO", "TNO", "Netherlands", "Kisorthman Vimalakanthan"),
    11: Participant(11, "UDEL", "University of Delaware", "USA",
                    "Ali Khanjari, Cristina Archer"),
    12: Participant(12, "USP", "University of Sao Paulo", "Brazil",
                    "William C. Radunz, Bruno Carmo, Luan R. C. Parada, David Ricarte"),
    13: Participant(13, "Veer", "Veer Renewables", "Canada", "Mike Optis"),
    14: Participant(14, "DTU WRF-LES", "Technical University of Denmark", "Denmark",
                    "Oscar Garcia-Santiago, Alfredo Pena"),
    15: Participant(15, "LLNL/UCB", "Lawrence Livermore National Laboratory and "
                    "University of California, Berkeley", "USA", "Adam Wise"),
    16: Participant(16, "SNL", "Sandia National Laboratories", "USA",
                    "Lawrence Cheung, Thomas Herges, Christopher Kelley"),
}


def participants() -> pd.DataFrame:
    """One row per participant, Part 2 Table 2."""
    return pd.DataFrame(
        [
            dict(participant_id=p.id, participant=p.label, organization=p.organization,
                 country=p.country, people=p.people)
            for p in PARTICIPANTS.values()
        ]
    )


# --------------------------------------------------------------------------------------
# Submissions
# --------------------------------------------------------------------------------------
# One entry per distinct model configuration. ``phases`` lists the phases in which that
# configuration was submitted; the product of the two is the 41 submission-phase records.
#
# ``resolution_s`` and ``averaging`` are the single most consequential fields in this
# file. Part 2 Sect. 4 opening: "the native model resolution (and whether average or
# instantaneous data were used) for each submission is applied to the observations when
# calculating error metrics". metrics.matched() reads them; get them wrong and every
# aggregate is quietly wrong. ``None`` means the paper does not state it.


@dataclass(frozen=True)
class Submission:
    id: str
    participant_id: int
    label: str
    model: str
    model_class: str
    phases: tuple[int, ...]
    resolution_s: dict[int, float | None]
    averaging: dict[int, str | None]     # "average" | "instantaneous" | "steady-state"
    forcing: str | None = None
    notes: str = ""
    #: Phase -> the window actually simulated, when it is not the whole day.
    window: dict[int, str] = field(default_factory=dict)


def _same(value, phases):
    """``resolution_s``/``averaging`` when every phase shares one value."""
    return dict.fromkeys(phases, value)


_P123 = (1, 2, 3)

SUBMISSIONS: dict[str, Submission] = {
    # -- Participant 1 ------------------------------------------------------------------
    "p01-pywasp": Submission(
        "p01-pywasp", 1, "PyWAsP", "PyWAsP", "Engineering", _P123,
        _same(600.0, _P123), _same("average", _P123),
        forcing="A1 (and A2 from Phase 2) profiling lidar wind climate",
        notes="Steady-state geostrophic drag law with PyWake Park2 wakes. Phase 3 fixed "
              "an indexing error and used site-specific air density.",
    ),
    # -- Participant 2 ------------------------------------------------------------------
    "p02-pywake-supergaussian": Submission(
        "p02-pywake-supergaussian", 2, "PyWake + Super Gaussian",
        "PyWake (Super Gaussian)", "Engineering", (1,),
        {1: 600.0}, {1: "average"},
        forcing="Provided inflow observations",
        notes="Setup archived in the WIFA 0.1.0 release, examples/cases/AWAKEN.",
    ),
    # -- Participant 3: two submissions, both Phase 1 -----------------------------------
    "p03-pywake-park2": Submission(
        "p03-pywake-park2", 3, "PyWake Park2", "PyWake (Park2)", "Engineering", (1,),
        {1: 1800.0}, {1: "average"},
        forcing="A1 profiling lidar at 80 m, spatially corrected with Equinor WRF",
        notes="k = 0.1 unstable, k = 0.061 stable.",
    ),
    "p03-pywake-fuga": Submission(
        "p03-pywake-fuga", 3, "PyWake Fuga", "PyWake (PyFuga)", "Engineering", (1,),
        {1: 1800.0}, {1: "average"},
        forcing="A1 profiling lidar at 80 m, spatially corrected with Equinor WRF",
        notes="zi = 1000 m / z0 = 0.001 m unstable; zi = 200 m / z0 = 0.001 m stable.",
    ),
    # -- Participant 4: four FOXES submissions, all Phase 1 -----------------------------
    "p04-foxes-b14base": Submission(
        "p04-foxes-b14base", 4, "FOXES-B14Base", "FOXES", "Engineering", (1,),
        {1: 600.0}, {1: "average"},
        forcing="Provided inflow observations",
        notes="Bastankhah & Porte-Agel (2014) deficit, linear superposition, k = 0.1, "
              "six-point two-circle overlap integration.",
    ),
    "p04-foxes-b16base": Submission(
        "p04-foxes-b16base", 4, "FOXES-B16Base", "FOXES", "Engineering", (1,),
        {1: 600.0}, {1: "average"},
        forcing="Provided inflow observations",
        notes="Bastankhah & Porte-Agel (2016) deficit, k = 0.4 x background TI, "
              "weighted 9x9 wake averaging grid, Frandsen TI wake model.",
    ),
    "p04-foxes-b16d2d5tl": Submission(
        "p04-foxes-b16d2d5tl", 4, "FOXES-B16D2d5TL", "FOXES", "Engineering", (1,),
        {1: 150.0}, {1: "instantaneous"},
        forcing="10 min observations linearly interpolated to 2.5 min",
        notes="Wakes propagate along streamlines with a 2.5 min time step. The one "
              "submission on a resolution finer than a minute that is not an LES.",
    ),
    "p04-foxes-b16d10": Submission(
        "p04-foxes-b16d10", 4, "FOXES-B16D10", "FOXES", "Engineering", (1,),
        {1: 600.0}, {1: "instantaneous"},
        forcing="Provided inflow observations",
        notes="As FOXES-B16D2d5TL but with a 10 min wake propagation time step.",
    ),
    # -- Participant 5 ------------------------------------------------------------------
    "p05-floris": Submission(
        "p05-floris", 5, "FLORIS", "FLORIS", "Engineering", _P123,
        {1: 600.0, 2: 600.0, 3: 60.0}, _same("average", _P123),
        forcing="A1 profiling and scanning lidar",
        notes="Phase 2 calibrated wake parameters with the partial SCADA ('wind farm as "
              "a sensor'); Phase 3 fitted a 9x4 grid of heterogeneous speed nodes for "
              "120-250 deg in 5 deg steps, split at 14:00 UTC.",
    ),
    # -- Participant 6 ------------------------------------------------------------------
    "p06-pywakeellipsys": Submission(
        "p06-pywakeellipsys", 6, "PyWakeEllipSys", "PyWakeEllipSys (EllipSys3D RANS)",
        "RANS", _P123,
        _same(7200.0, _P123), _same("steady-state", _P123),
        forcing="A1 profiling lidar aggregated to 2 h means; sonic Obukhov lengths",
        notes="Two steady-state solutions standing in for two 2 h windows. MOST was "
              "rejected for the stable case (~200 m boundary layer puts the rotor above "
              "the surface layer). No SCADA tuning in any phase.",
        window={1: "05:00-07:00 and 17:00-19:00 UTC",
                2: "05:00-07:00 and 17:00-19:00 UTC",
                3: "05:00-07:00 and 17:00-19:00 UTC"},
    ),
    # -- Participant 7: one submission in Phases 1-2, two in Phase 3 --------------------
    "p07-meteodyn": Submission(
        "p07-meteodyn", 7, "Meteodyn WT", "Meteodyn WT (RANS + Park1)", "RANS", _P123,
        _same(600.0, _P123), _same("instantaneous", _P123),
        forcing="A1 lidar observations; Obukhov length for thermal stability",
        notes="Proprietary steady-state RANS with a mixing-length closure and Jensen "
              "Park wakes. 30 km domain at 50 m resolution.",
    ),
    "p07-meteodyn-b": Submission(
        "p07-meteodyn-b", 7, "Meteodyn WT (2)", "Meteodyn WT (RANS + Park1)", "RANS",
        (3,), {3: 600.0}, {3: "instantaneous"},
        forcing="A1 lidar observations; Obukhov length for thermal stability",
        notes="The second of Meteodyn's two Phase 3 submissions ('Yes x2' in Table 2). "
              "Part 2 does not describe how the two differ.",
    ),
    # -- Participant 8 ------------------------------------------------------------------
    "p08-wrf-ewp": Submission(
        "p08-wrf-ewp", 8, "WRF + EWP", "WRF v4.2 + explicit wake parameterisation",
        "Mesoscale", _P123,
        _same(600.0, _P123), _same("average", _P123),
        forcing="ERA5",
        notes="Ensemble over PBL/surface-layer schemes (MYNN, MYJ, YSU); the member "
              "closest to observations is selected per 10 min stamp. 10 min averages "
              "derived from 2 min snapshots. Phase 2 minimised a SCADA + wind-direction "
              "misfit; Phase 3 used seven southern front-row turbines.",
    ),
    # -- Participant 9 ------------------------------------------------------------------
    "p09-wrf-fitch": Submission(
        "p09-wrf-fitch", 9, "PNNL WRF + Fitch", "WRF v4.3 + Fitch WFP", "Mesoscale",
        _P123, _same(60.0, _P123), _same("instantaneous", _P123),
        forcing="HRRR",
        notes="Two nested domains at 2904 and 968 m, TKE advection on, TKE coefficient "
              "25 %. Phase 3 refined the near-surface vertical grid to 5 m and moved to "
              "Noah-MP.",
    ),
    # -- Participant 10 -----------------------------------------------------------------
    "p10-wrf-fitch": Submission(
        "p10-wrf-fitch", 10, "TNO WRF + Fitch", "WRF v4.3.3 + Fitch WFP", "Mesoscale",
        (1, 2), _same(60.0, (1, 2)), _same("instantaneous", (1, 2)),
        forcing="ERA5",
        notes="Three nested domains, innermost 500 m. TKE advection off in Phase 1 and "
              "on in Phase 2, which also added the Archer et al. (2020) Fitch fix.",
    ),
    # -- Participant 11 -----------------------------------------------------------------
    "p11-wrf-mav": Submission(
        "p11-wrf-mav", 11, "UDEL WRF + MAV", "WRF v4.3 + MAV WFP", "Mesoscale", (2,),
        {2: 1800.0}, {2: "average"},
        forcing="ERA5",
        notes="Only submission from this participant. Analytical added-TKE formulation "
              "replicating LES; XA wake model with Superposition Method 3.",
    ),
    # -- Participant 12: three Phase 1 submissions, one each in Phases 2 and 3 ----------
    "p12-wrf-fitch-tke0": Submission(
        "p12-wrf-fitch-tke0", 12, "USP WRF + Fitch 0 % TKE", "WRF v4.4 + Fitch WFP",
        "Mesoscale", (1,), {1: 300.0}, {1: "instantaneous"},
        forcing="HRRR",
        notes="0 % added TKE in the wind farm parameterisation.",
    ),
    "p12-wrf-fitch-tke25": Submission(
        "p12-wrf-fitch-tke25", 12, "USP WRF + Fitch 25 % TKE", "WRF v4.4 + Fitch WFP",
        "Mesoscale", _P123, _same(300.0, _P123), _same("instantaneous", _P123),
        forcing="HRRR",
        notes="25 % added TKE (Archer et al., 2020). The variant retained in Phases 2 "
              "and 3. Phase 2 shortened the upstream fetch; Phase 3 switched to "
              "Thompson microphysics.",
    ),
    "p12-wrf-fitch-tke100": Submission(
        "p12-wrf-fitch-tke100", 12, "USP WRF + Fitch 100 % TKE", "WRF v4.4 + Fitch WFP",
        "Mesoscale", (1,), {1: 300.0}, {1: "instantaneous"},
        forcing="HRRR",
        notes="100 % added TKE in the wind farm parameterisation.",
    ),
    # -- Participant 13 -----------------------------------------------------------------
    "p13-wrf-fitch": Submission(
        "p13-wrf-fitch", 13, "Veer WRF + Fitch", "WRF v4.4.1 + Fitch WFP (Vollmer)",
        "Mesoscale", (1,), {1: 600.0}, {1: "instantaneous"},
        forcing="ERA5",
        notes="Fitch with the Vollmer et al. (2024) modification, TKE coefficient 100 %.",
    ),
    # -- Participant 14 -----------------------------------------------------------------
    "p14-wrf-les-fitch": Submission(
        "p14-wrf-les-fitch", 14, "DTU WRF-LES", "WRF-LES + Fitch WFP", "LES", (1,),
        {1: 120.0}, {1: "average"},
        forcing="ERA5 via a mesoscale WRF + Fitch parent",
        notes="Five nested domains down to 20 m, actuator disks for 32 King Plains "
              "turbines. Output sampled between 1 s instantaneous and 2 min averages "
              "depending on the variable; 2 min is used here, as in the paper's figures. "
              "Achieves near-zero total bias by cancellation between a large negative "
              "stable bias and a large positive unstable one, while carrying the highest "
              "MAE of all participants - the 'double penalty' of Part 2 Sect. 4.1.",
    ),
    # -- Participant 15 -----------------------------------------------------------------
    "p15-wrf-les": Submission(
        "p15-wrf-les", 15, "LLNL/UCB WRF-LES", "WRF-LES v4.4", "LES", (1, 3),
        _same(1.0, (1, 3)), _same("instantaneous", (1, 3)),
        forcing="HRRR v4",
        notes="Generalized actuator disks for 50 King Plains turbines; innermost domain "
              "20 m / 0.05 s. Phase 3 added a third 100 m nest.",
        window={1: "05:00-07:00 and 17:00-19:00 UTC",
                3: "05:00-07:00 and 17:00-19:00 UTC"},
    ),
    # -- Participant 16 -----------------------------------------------------------------
    "p16-amr-wind": Submission(
        "p16-amr-wind", 16, "SNL AMR-Wind", "AMR-Wind (LES)", "LES", _P123,
        _same(0.1, _P123), _same("instantaneous", _P123),
        forcing="Precursor from observed profiles",
        notes="Adaptive mesh, 10 m base and 2.5 m in the rotor region; terrain and "
              "moisture excluded. Phase 3 used full observed temperature profiles, "
              "restricted the domain to King Plains and enabled active yaw control.",
        window={1: "04:55-06:00 UTC (stable)",
                2: "16:45-18:49 UTC (unstable)",
                3: "05:00-07:00 UTC (stable)"},
    ),
}


def submissions(phase: int | None = None) -> pd.DataFrame:
    """One row per **submission-phase**: the unit of analysis for every figure.

    Filtering by ``phase`` gives exactly the submissions that figure should draw.

    >>> len(submissions())          # 41 submission-phase records
    >>> len(submissions(phase=1))   # 21 Phase 1 submissions
    """
    rows = []
    for s in SUBMISSIONS.values():
        p = PARTICIPANTS[s.participant_id]
        for ph in s.phases:
            rows.append(dict(
                submission_id=s.id,
                phase=ph,
                label=s.label,
                participant_id=s.participant_id,
                participant=p.label,
                organization=p.organization,
                country=p.country,
                model=s.model,
                model_class=s.model_class,
                resolution_s=s.resolution_s.get(ph),
                averaging=s.averaging.get(ph),
                forcing=s.forcing,
                window=s.window.get(ph),
                notes=s.notes,
            ))
    frame = pd.DataFrame(rows)
    frame["model_class"] = pd.Categorical(
        frame.model_class, MODEL_CLASS_ORDER, ordered=True
    )
    frame = frame.sort_values(
        ["phase", "model_class", "participant_id", "submission_id"], ignore_index=True
    )
    return frame if phase is None else frame[frame.phase == phase].reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Exclusions
# --------------------------------------------------------------------------------------
# A figure should never hard-code "skip Meteodyn". The reason belongs here, next to the
# submission it applies to, so that it can be printed, tested and revisited.

EXCLUSIONS: list[dict] = [
    dict(
        submission_id="p07-meteodyn", phase=None, figures=("profiles", "deficit"),
        reason="Meteodyn WT is designed to produce long-term mean wind profiles, not "
               "instantaneous snapshots, so it is not comparable at a single time "
               "stamp (Part 2, captions of Figs. 3 and 4).",
    ),
    dict(
        submission_id="p07-meteodyn-b", phase=None, figures=("profiles", "deficit"),
        reason="Same as p07-meteodyn: long-term means, not instantaneous snapshots.",
    ),
    dict(
        submission_id="p16-amr-wind", phase=None, figures=("mae_change",),
        reason="Each phase simulated a different period (Phase 1 and 3 stable, Phase 2 "
               "unstable), so a phase-to-phase MAE change is not meaningful "
               "(Part 2, caption of Fig. 19).",
    ),
]


def exclusions(figure: str | None = None, phase: int | None = None) -> pd.DataFrame:
    """Documented exclusions, optionally for one figure group.

    ``figure`` is one of ``"profiles"``, ``"deficit"``, ``"mae_change"``.
    """
    frame = pd.DataFrame(EXCLUSIONS)
    if figure is not None:
        frame = frame[frame.figures.apply(lambda f: figure in f)]
    if phase is not None:
        frame = frame[frame.phase.isna() | (frame.phase == phase)]
    return frame.reset_index(drop=True)


def excluded_ids(figure: str, phase: int | None = None) -> set[str]:
    """The submission ids to leave out of ``figure``."""
    return set(exclusions(figure, phase).submission_id)


# --------------------------------------------------------------------------------------
# Stability classification
# --------------------------------------------------------------------------------------
# Part 1 Sect. 3 and Part 2 Sect. 4.1 both classify stability "using the Obukhov length
# calculated from sonic anemometer measurements at Site A1", but neither states the
# thresholds. These are the conventional ones; they are OURS, not the paper's, which is
# why they live here as a named constant a reader can change in one place.

STABILITY_L_BOUND_M = 500.0

STABILITY_CLASSES: tuple[str, ...] = ("stable", "neutral", "unstable")


def classify_stability(obukhov_length_m, bound: float = STABILITY_L_BOUND_M):
    """Obukhov length -> ``"stable"`` / ``"neutral"`` / ``"unstable"``.

    ``0 < L < bound`` is stable, ``-bound < L < 0`` is unstable, everything else
    (including very large |L|) is neutral. Accepts a scalar or anything array-like.
    """
    import numpy as np

    length = np.asarray(obukhov_length_m, dtype=float)
    out = np.full(length.shape, "neutral", dtype=object)
    out[(length > 0) & (length < bound)] = "stable"
    out[(length < 0) & (length > -bound)] = "unstable"
    out[~np.isfinite(length)] = None
    return out if out.ndim else out.item()
