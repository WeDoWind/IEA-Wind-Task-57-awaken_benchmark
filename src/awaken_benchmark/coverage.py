"""Say what is and is not in the packaged data, before anything is plotted.

A reader who opens the notebook should not have to notice for themselves that the
modelled layers are missing. :func:`coverage` prints it, and the first cell of both
notebooks calls it.
"""

from __future__ import annotations

import pandas as pd

from . import data
from .registry import PHASES, submissions

__all__ = ["coverage", "coverage_table"]


def coverage_table() -> pd.DataFrame:
    """One row per phase: submissions expected, submissions present, observations."""
    have_modelled = data.have_modelled_results()
    modelled = data.modelled_power() if have_modelled else None

    rows = []
    for phase in sorted(PHASES):
        expected = submissions(phase=phase)
        present = (modelled[modelled.phase == phase].submission_id.nunique()
                   if modelled is not None else 0)
        rows.append({
            "phase": phase,
            "submissions_in_paper": len(expected),
            "submissions_present": present,
            "scada_released": (
                "none (blind)" if phase == 1 else
                "turbines 63-71 only" if phase == 2 else "all 88 turbines"
            ),
            "observation_sites": ", ".join(
                sorted(data.sites().query("phase_released <= @phase").site)
            ),
        })
    return pd.DataFrame(rows)


def coverage(verbose: bool = True) -> pd.DataFrame:
    """Print the coverage summary and return it."""
    table = coverage_table()
    if not verbose:
        return table

    total_expected = int(table.submissions_in_paper.sum())
    total_present = int(table.submissions_present.sum())

    print("AWAKEN benchmark - what is in this data directory")
    print("=" * 66)
    print("Observations   24 August 2023 UTC, King Plains and Armadillo Flats")
    print(f"               SCADA {len(data.scada(phase=3)):,} rows, "
          f"{data.scada(phase=3).turbine.nunique()} turbines at 1 min")
    print(f"               {len(data.turbines(farm=None)):,} turbines, "
          f"{len(data.sites())} observation sites")
    print(f"Submissions    {total_present} of {total_expected} submission-phase "
          f"records present")
    print()

    if total_present == 0:
        print("  The participants' submissions are not available. Every figure draws")
        print("  its observational layer in full; the Part 2 notebook draws one model")
        print("  as the modelled layer, Participant 2's setup re-run (examples/awaken/).")
        print()
        print("  Part 1 Fig. 2 (power curves) is the exception: it needs the")
        print("  open-source turbine models, which the benchmark documentation links")
        print("  separately rather than including in the Zenodo record.")
        print()
        print("  WHAT YOU CAN DO INSTEAD, and what this repository is really for:")
        print("  score YOUR OWN model against these observations, privately. Fill the")
        print("  benchmark's own public netCDF template and read it back -")
        print()
        print("      from awaken_benchmark import templates")
        print("      templates.write_turbine_response('my_run.nc', resolution_s=600)")
        print("      mine = awaken.contribute.from_template('my_run.nc',")
        print("                 label='MyModel', averaging='average')")
        print()
        print("  Your numbers then come from the same functions that produced the")
        print("  published ones. Nothing is uploaded; data/ is gitignored.")
        print()

    print(table.to_string(index=False))
    return table
