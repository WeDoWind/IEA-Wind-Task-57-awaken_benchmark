"""The registry must agree with Table 2 of Part 2, submission by submission.

These are the numbers that decide how many panels every small-multiple figure has. If
the registry drifts from the paper, every aggregate in the repository drifts with it and
nothing else would notice.
"""

from __future__ import annotations

import pytest

from awaken_benchmark import registry

#: Part 2, Table 2, read straight off the page: participant id -> (P1, P2, P3) counts.
#: "Yes" is 1, "Yes x2" is 2, a blank cell is 0.
TABLE_2 = {
    1: (1, 1, 1),    # DTU PyWAsP
    2: (1, 0, 0),    # DTU PyWake + Super Gaussian
    3: (2, 0, 0),    # Equinor PyWake, "Yes x2"
    4: (4, 0, 0),    # Fraunhofer IWES FOXES, "Yes x4"
    5: (1, 1, 1),    # TUM FLORIS
    6: (1, 1, 1),    # DTU PyWakeEllipSys
    7: (1, 1, 2),    # Meteodyn, "Yes x2" in Phase 3
    8: (1, 1, 1),    # Equinor WRF + EWP
    9: (1, 1, 1),    # PNNL WRF + Fitch
    10: (1, 1, 0),   # TNO WRF + Fitch
    11: (0, 1, 0),   # UDEL WRF + MAV
    12: (3, 1, 1),   # USP WRF + Fitch, "Yes x3" in Phase 1
    13: (1, 0, 0),   # Veer WRF + Fitch
    14: (1, 0, 0),   # DTU WRF-LES + Fitch
    15: (1, 0, 1),   # LLNL/UCB WRF-LES
    16: (1, 1, 1),   # SNL AMR-Wind
}


def test_sixteen_participants():
    assert len(registry.PARTICIPANTS) == 16
    assert sorted(registry.PARTICIPANTS) == list(range(1, 17))


@pytest.mark.parametrize("participant_id", sorted(TABLE_2))
def test_submission_counts_match_table_2(participant_id):
    frame = registry.submissions()
    block = frame[frame.participant_id == participant_id]
    counts = tuple(len(block[block.phase == phase]) for phase in (1, 2, 3))
    assert counts == TABLE_2[participant_id]


def test_total_submission_phase_records():
    assert len(registry.submissions()) == sum(sum(v) for v in TABLE_2.values()) == 41


def test_submissions_per_phase():
    frame = registry.submissions()
    assert len(frame[frame.phase == 1]) == 21
    assert len(frame[frame.phase == 2]) == 10
    assert len(frame[frame.phase == 3]) == 10


def test_filtering_by_phase_matches_the_full_table():
    for phase in (1, 2, 3):
        frame = registry.submissions()
        assert len(registry.submissions(phase=phase)) == len(frame[frame.phase == phase])


def test_submission_ids_are_unique_per_phase():
    frame = registry.submissions()
    assert not frame.duplicated(subset=["submission_id", "phase"]).any()


def test_every_submission_has_a_participant():
    frame = registry.submissions()
    assert set(frame.participant_id) <= set(registry.PARTICIPANTS)


def test_multi_submission_participants_have_distinct_ids():
    """Equinor x2, IWES x4, USP x3, Meteodyn x2 must not collapse onto one id."""
    frame = registry.submissions()
    for participant_id in (3, 4, 12):
        block = frame[(frame.participant_id == participant_id) & (frame.phase == 1)]
        assert block.submission_id.nunique() == len(block)
    phase3 = frame[(frame.participant_id == 7) & (frame.phase == 3)]
    assert phase3.submission_id.nunique() == 2


def test_model_classes_are_known_and_ordered():
    frame = registry.submissions()
    assert set(frame.model_class.dropna()) <= set(registry.MODEL_CLASS_ORDER)
    assert list(frame.model_class.cat.categories) == registry.MODEL_CLASS_ORDER


# --------------------------------------------------------------------------------------
# The fields metrics.match depends on
# --------------------------------------------------------------------------------------

def test_every_submission_declares_a_resolution_and_averaging():
    frame = registry.submissions()
    assert frame.resolution_s.notna().all(), "a missing resolution silently breaks match()"
    assert frame.averaging.notna().all()


def test_averaging_values_are_the_three_allowed():
    frame = registry.submissions()
    assert set(frame.averaging) <= {"average", "instantaneous", "steady-state"}


def test_resolutions_span_the_range_the_paper_describes():
    """0.1 s (AMR-Wind) to 7200 s (PyWakeEllipSys's two-hour steady states)."""
    frame = registry.submissions()
    assert frame.resolution_s.min() == pytest.approx(0.1)
    assert frame.resolution_s.max() == pytest.approx(7200.0)


def test_foxes_dynamic_submission_is_two_and_a_half_minutes():
    frame = registry.submissions()
    row = frame[frame.submission_id == "p04-foxes-b16d2d5tl"].iloc[0]
    assert row.resolution_s == pytest.approx(150.0)
    assert row.averaging == "instantaneous"


# --------------------------------------------------------------------------------------
# Exclusions - these must live in the registry, not in a figure
# --------------------------------------------------------------------------------------

def test_meteodyn_is_excluded_from_the_profile_figures():
    excluded = registry.excluded_ids("profiles")
    assert "p07-meteodyn" in excluded
    assert "p07-meteodyn-b" in excluded


def test_meteodyn_is_not_excluded_from_the_power_figures():
    assert "p07-meteodyn" not in registry.excluded_ids("mae_change")


def test_sandia_is_excluded_from_the_phase_change_figure():
    assert "p16-amr-wind" in registry.excluded_ids("mae_change")


def test_every_exclusion_carries_a_reason():
    frame = registry.exclusions()
    assert (frame.reason.str.len() > 40).all()


def test_every_exclusion_names_a_real_submission():
    frame = registry.exclusions()
    assert set(frame.submission_id) <= set(registry.SUBMISSIONS)


def test_sandia_windows_differ_by_phase():
    """A documented anomaly, not a bug: Phase 2 modelled an unstable window."""
    sandia = registry.SUBMISSIONS["p16-amr-wind"]
    assert "stable" in sandia.window[1]
    assert "unstable" in sandia.window[2]
    assert sandia.window[1] != sandia.window[2]


# --------------------------------------------------------------------------------------
# Sites and turbines
# --------------------------------------------------------------------------------------

def test_nine_observation_sites():
    assert len(registry.sites()) == 9
    assert set(registry.SITES) == {"A1", "A2", "A5", "B", "E36", "C1a", "G",
                                   "Golf Course", "H"}


def test_site_coordinates_are_in_oklahoma():
    frame = registry.sites()
    assert frame.latitude.between(35.9, 36.6).all()
    assert frame.longitude.between(-97.7, -97.2).all()


def test_downwind_sites_are_north_of_the_inflow_sites():
    """The benchmark day is southerly flow, so this ordering is load-bearing."""
    frame = registry.sites().set_index("site")
    assert frame.loc["H", "latitude"] > frame.loc["A1", "latitude"]
    assert frame.loc["A1", "latitude"] > frame.loc["A2", "latitude"]


def test_three_shut_down_turbines():
    assert len(registry.SHUT_DOWN_TURBINES) == 3
    assert all(t.startswith("WIT_USKPL") for t in registry.SHUT_DOWN_TURBINES)


def test_inflow_row_is_turbines_63_to_71():
    """The same nine turbines Phase 2 released power for."""
    assert registry.INFLOW_ROW == tuple(range(63, 72))


def test_highlighted_inflow_turbines_are_in_the_inflow_row():
    assert set(registry.INFLOW_TURBINES_HIGHLIGHTED) <= set(registry.INFLOW_ROW)


def test_phases_have_the_documented_deadlines():
    assert registry.PHASES[1]["deadline"] == "2024-09-01"
    assert registry.PHASES[2]["deadline"] == "2025-01-15"
    assert registry.PHASES[3]["deadline"] == "2025-04-30"
    assert registry.PHASES[1]["blind"] is True
    assert registry.PHASES[2]["blind"] is False
