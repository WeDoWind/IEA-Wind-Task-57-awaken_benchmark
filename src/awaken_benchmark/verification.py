"""Check the computed numbers against what the papers actually say.

Both notebooks end with :func:`verification_table`. The point is not decoration: on the
sister Task 30 repository the equivalent check caught two real bugs, and here it is the
only defence against a pipeline that runs cleanly and is quietly half a window out.

Every row is a claim quoted from Part 1 or Part 2, a number computed from the packaged
data, and a verdict. Claims that depend on the participants' submissions cannot be
checked - those are not available - and are reported as ``no data`` rather than
silently skipped.

A word on what "matches" means here. These are observational claims stated loosely in
prose - "about 1 MW", "up to 80 %", "approximately 22 rotor diameters". The tolerances
below are deliberately generous, and a ``close`` verdict is informative: it says the
pipeline lands in the right place by the right route, not that it reproduces a number
the paper never published to three figures.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import data, metrics
from .registry import KING_PLAINS_ROTOR_DIAMETER_M, turbine_id

__all__ = ["CHECKS", "verification_table"]


@dataclass
class Check:
    figure: str
    claim: str
    quoted: str
    compute: callable
    verdict: callable

    def run(self) -> dict:
        try:
            value = self.compute()
        except Exception as error:  # pragma: no cover - reported, not raised
            return dict(source=self.figure, claim=self.claim, published=self.quoted,
                        computed="error", verdict=f"error: {type(error).__name__}")
        if value is None:
            return dict(source=self.figure, claim=self.claim, published=self.quoted,
                        computed="-", verdict="no data (submissions not available)")
        computed, verdict = value if isinstance(value, tuple) else (value, None)
        return dict(source=self.figure, claim=self.claim, published=self.quoted,
                    computed=computed,
                    verdict=verdict if verdict is not None else self.verdict(computed))


# --------------------------------------------------------------------------------------
# the computations
# --------------------------------------------------------------------------------------

def _scada() -> pd.DataFrame:
    return metrics.restrict_to_case_day(
        metrics.filter_scada(data.scada(phase=3))
    )


def _farm_10min() -> pd.DataFrame:
    total = metrics.farm_total(_scada())
    coarse = metrics.resample(total, 600, "average", value="power_kw")
    return coarse.assign(mw=coarse.power_kw / 1000.0)


def _power_trough() -> tuple[str, str]:
    """Part 1: 'A pronounced drop in power occurs around 5:30 UTC'.

    Scoped to the overnight window. The day's *global* minimum is at 22:25 UTC, in the
    evening decay - a different feature entirely - so an unscoped minimum would answer
    the wrong question and report a false mismatch.
    """
    coarse = _farm_10min().query("'2023-08-24 03:00' <= time <= '2023-08-24 08:00'")
    trough = coarse.loc[coarse.mw.idxmin()]
    before = coarse.mw.iloc[0]
    return (f"minimum {trough.mw:.0f} MW at {trough.time:%H:%M} UTC "
            f"(from {before:.0f} MW at {coarse.time.iloc[0]:%H:%M})",
            "matches" if 5 <= trough.time.hour < 6 else "differs")


def _night_spread() -> tuple[str, str]:
    """Part 1: 'power output differences of up to 80 % at a given time ... around 9 UTC'."""
    window = _scada().query("'2023-08-24 08:30' <= time < '2023-08-24 09:30'")
    wide = window.pivot_table(index="time", columns="turbine", values="power_kw")
    spread = (1.0 - wide.min(axis=1) / wide.max(axis=1)) * 100.0
    value = spread.max()
    return (f"{value:.0f} %",
            "close" if 60 <= value <= 100 else "differs")


def _highest_energy_turbine() -> tuple[str, str]:
    """Part 1: 'Turbine 53 ... shows the highest energy output'."""
    from .figures_part1 import turbine_energy

    energy = turbine_energy().nlargest(3, "energy_mwh")
    ranked = ", ".join(f"{int(r.turbine_number)} ({r.energy_mwh:.1f} MWh)"
                       for r in energy.itertuples())
    top = int(energy.turbine_number.iloc[0])
    in_top_three = 53 in energy.turbine_number.astype(int).tolist()
    return (f"top three: {ranked}",
            "matches" if top == 53 else
            "close (53 in top three)" if in_top_three else "differs")


def _eof_variance() -> tuple[str, str]:
    """Part 1: 'the first three modes explain less than 65 % of the total variance'."""
    raw = metrics.restrict_to_case_day(data.scada(phase=3))
    curtailed = raw.groupby("turbine", observed=True).curtailment.mean() * 100.0
    keep = curtailed[curtailed <= 20.0].index
    wide = (raw[raw.turbine.isin(keep)]
            .pivot_table(index="time", columns="turbine", values="power_kw"))
    wide = wide.loc[:, wide.notna().mean() >= 0.9]
    wide = wide.interpolate(limit_direction="both").dropna(axis=1, how="any")
    singular = np.linalg.svd(wide - wide.mean(), full_matrices=False)[1]
    variance = (singular**2 / (singular**2).sum())[:3].sum() * 100.0
    return (f"{variance:.0f} % over {wide.shape[1]} turbines",
            "close" if variance <= 75 else "differs")


def _inflow_turbine_gap() -> tuple[str, str]:
    """Part 2: 'between 08:00 and 09:00 turbine 71 output about 1 MW more than 64'."""
    window = _scada().query("'2023-08-24 08:00' <= time < '2023-08-24 09:00'")
    wide = window.pivot_table(index="time", columns="turbine", values="power_kw")
    gap = (wide[turbine_id(71)] - wide[turbine_id(64)]) / 1000.0
    return (f"mean {gap.mean():.2f} MW, peak {gap.max():.2f} MW",
            "matches" if 0.5 <= gap.mean() <= 1.5 else "differs")


def _site_h_distance() -> tuple[str, str]:
    """Part 2: Site H is 'approximately 22 rotor diameters downwind'."""
    sites = data.sites().set_index("site")
    turbines = data.turbines().dropna(subset=["x_m"])
    distance = np.hypot(sites.loc["H", "x_m"] - turbines.x_m,
                        sites.loc["H", "y_m"] - turbines.y_m).min()
    diameters = distance / KING_PLAINS_ROTOR_DIAMETER_M
    return (f"{distance:.0f} m = {diameters:.0f} D",
            "matches" if 20 <= diameters <= 25 else "differs")


def _llj_lift() -> tuple[str, str]:
    """Part 1: 'localized lifting of the LLJ nose by approximately 100 m between sites'."""
    from .figures_part1 import _spliced_profiles, rotor_layer_metrics

    noses = {}
    for site in ("A1", "H"):
        frame = _spliced_profiles(site)
        if frame.empty:
            continue
        derived = rotor_layer_metrics(frame)
        window = derived.query("'2023-08-24 05:00' <= time <= '2023-08-24 07:00'")
        if window.llj_nose_m.notna().any():
            noses[site] = window.llj_nose_m.mean()
    if len(noses) < 2:
        return ("insufficient profile coverage", "no data")
    lift = noses["H"] - noses["A1"]
    described = ", ".join(f"{s} {v:.0f} m" for s, v in noses.items())
    return (f"{described}; lift {lift:+.0f} m",
            "close" if 30 <= lift <= 170 else "differs")


def _phase2_scada_coverage() -> tuple[str, str]:
    """Part 2 Table 1: Phase 2 released power for 'turbines 63-71 only'."""
    frame = data.scada(phase=2).dropna(subset=["power_kw"])
    numbers = sorted({int(t.removeprefix("WIT_USKPL_SS001_WT")) for t in frame.turbine})
    return (f"turbines {min(numbers)}-{max(numbers)} ({len(numbers)} turbines)",
            "matches" if numbers == list(range(63, 72)) else "differs")


def _submission_count() -> tuple[str, str]:
    """Part 2 Table 2: 16 participants, 41 submission-phase records."""
    frame = data.submissions()
    per_phase = frame.groupby("phase").size().to_dict()
    ok = per_phase == {1: 21, 2: 10, 3: 10}
    return (f"{len(frame)} records: {per_phase}", "matches" if ok else "differs")


def _mae_reduction() -> None:
    """Part 2: 'prediction errors were reduced by up to 40 %'. Needs the submissions."""
    return None


def _inflow_vs_waked_mae() -> None:
    """Part 2 Fig. 9: inflow MAE > 300 kW, waked > 400 kW. Needs the submissions."""
    return None


def _bias_histogram_range() -> None:
    """Part 2 Fig. 10: the farm-averaged bias distribution. Needs the submissions."""
    return None


CHECKS: list[Check] = [
    Check("Part 1 Sect. 3", "Time of the nocturnal power drop",
          "'a pronounced drop ... around 5:30 UTC'", _power_trough, lambda v: v),
    Check("Part 1 Sect. 3", "Turbine-to-turbine spread at night",
          "'differences of up to 80 % ... around 9 UTC'", _night_spread, lambda v: v),
    Check("Part 1 Fig. 6", "Highest-energy turbine",
          "'Turbine 53 ... shows the highest energy output'",
          _highest_energy_turbine, lambda v: v),
    Check("Part 1 Fig. 7", "Variance in the first three EOF modes",
          "'less than 65 % of the total variance'", _eof_variance, lambda v: v),
    Check("Part 1 Sect. 4", "Low-level-jet nose lift between sites",
          "'lifting ... by approximately 100 m between sites'", _llj_lift, lambda v: v),
    Check("Part 2 Sect. 4.1", "Power gap between inflow turbines 71 and 64",
          "'turbine 71 output about 1 MW more ... 08:00-09:00'",
          _inflow_turbine_gap, lambda v: v),
    Check("Part 2 Sect. 4.1", "Distance from King Plains to Site H",
          "'approximately 22 rotor diameters downwind'", _site_h_distance, lambda v: v),
    Check("Part 2 Table 1", "SCADA power released in Phase 2",
          "'turbines 63-71 only'", _phase2_scada_coverage, lambda v: v),
    Check("Part 2 Table 2", "Submission-phase records",
          "16 participants; 21 / 10 / 10 per phase", _submission_count, lambda v: v),
    Check("Part 2 Sect. 4.2", "MAE reduction from Phase 1 to Phase 3",
          "'reduced by up to 40 %'", _mae_reduction, lambda v: v),
    Check("Part 2 Fig. 9", "Mean MAE, inflow against waked turbines",
          "'> 300 kW inflow (~11 %), > 400 kW waked (~14 %)'",
          _inflow_vs_waked_mae, lambda v: v),
    Check("Part 2 Fig. 10", "Farm-averaged bias distribution",
          "histogram range across submissions", _bias_histogram_range, lambda v: v),
]


def verification_table() -> pd.DataFrame:
    """Run every check and return the comparison table."""
    return pd.DataFrame([check.run() for check in CHECKS])
