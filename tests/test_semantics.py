"""Every ontology term the sidecar asserts must actually exist.

An annotation pointing at an IRI that is not in the published vocabulary is worse than no
annotation: it looks machine-readable and resolves to nothing. These tests check the
mappings against a **pinned local copy** of the IEA Wind Task 32 ontology, so they do not
need the network and cannot break when someone else's server is down.

Refresh the copy with::

    curl -sL https://raw.githubusercontent.com/IEA-Wind-Task-32/\\
wind-lidar-ontology/main/ontology.ttl -o tests/data/wind-lidar-ontology.ttl

and re-run. A concept that has disappeared upstream should fail here loudly.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from awaken_benchmark.build import croissant, semantics

rdflib = pytest.importorskip("rdflib")

ONTOLOGY = Path(__file__).parent / "data" / "wind-lidar-ontology.ttl"
SKOS = rdflib.Namespace("http://www.w3.org/2004/02/skos/core#")


@pytest.fixture(scope="module")
def concepts() -> set[str]:
    if not ONTOLOGY.is_file():
        pytest.skip(f"pinned ontology copy missing: {ONTOLOGY}")
    graph = rdflib.Graph()
    graph.parse(ONTOLOGY, format="turtle")
    return {str(s) for s in graph.subjects(rdflib.RDF.type, SKOS.Concept)}


def _iri(curie: str) -> str:
    prefix, _, local = curie.partition(":")
    assert prefix == "ontolidar", f"expected an ontolidar CURIE, got {curie!r}"
    return semantics.ONTOLIDAR_BASE + local


def _all_lidar_curies() -> set[str]:
    out = {c for c, _ in semantics.LIDAR_CONCEPTS.values()}
    out |= {c for cols in semantics.PER_FILE_CONCEPTS.values() for c, _ in cols.values()}
    out |= {c for concepts in semantics.FILE_CONCEPTS.values() for c in concepts}
    return out


# --------------------------------------------------------------------------------------
# The concepts exist
# --------------------------------------------------------------------------------------

def test_the_pinned_ontology_is_the_task_32_one(concepts):
    assert len(concepts) > 200
    assert semantics.ONTOLIDAR_BASE + "TurbulenceIntensity" in concepts


@pytest.mark.parametrize("curie", sorted(_all_lidar_curies()))
def test_every_referenced_concept_exists(curie, concepts):
    assert _iri(curie) in concepts, f"{curie} is not a concept in the Task 32 ontology"


def test_no_invented_wind_direction_concept():
    """The ontology has no wind-direction concept; direction is part of WindVelocity."""
    assert not any("WindDirection" in c for c in _all_lidar_curies())
    concept, relation = semantics.LIDAR_CONCEPTS["wind_direction_deg"]
    assert concept == "ontolidar:WindVelocity"
    assert relation == "broad"


# --------------------------------------------------------------------------------------
# The relations are honest
# --------------------------------------------------------------------------------------

def test_relations_are_from_the_allowed_set():
    relations = {r for _, r in semantics.LIDAR_CONCEPTS.values()}
    relations |= {r for cols in semantics.PER_FILE_CONCEPTS.values()
                  for _, r in cols.values()}
    assert relations <= {"exact", "close", "broad"}


def test_exact_matches_are_rare_and_deliberate():
    """Only quantities whose ontology definition is our column verbatim."""
    exact = {col for col, (_, rel) in semantics.LIDAR_CONCEPTS.items() if rel == "exact"}
    assert exact == {"cnr_db", "ti_pct"}


def test_wind_components_are_broad_not_exact():
    for column in ("wind_speed_ms", "wind_direction_deg", "u_ms", "v_ms", "w_ms"):
        _, relation = semantics.LIDAR_CONCEPTS[column]
        assert relation == "broad", f"{column} must not claim equivalence to a vector"


def test_micrometeorology_columns_carry_no_lidar_concept():
    """Obukhov length and friction velocity are not lidar concepts. Units only."""
    for column in ("obukhov_length_m", "friction_velocity_ms",
                   "sensible_heat_flux_wm2", "tke_m2s2"):
        assert column not in semantics.LIDAR_CONCEPTS
        assert column in semantics.UNITS


def test_scada_columns_carry_no_lidar_concept():
    for column in ("power_kw", "curtailment", "yaw_deg", "yaw_misalignment_deg"):
        assert column not in semantics.LIDAR_CONCEPTS


# --------------------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------------------

def test_every_unit_is_a_qudt_curie():
    for column, unit in semantics.UNITS.items():
        assert unit.startswith("qudt:"), f"{column} has a non-QUDT unit {unit!r}"


def test_units_match_the_column_name_suffix():
    """power_kw must be kilowatts, height_m metres - the name and the IRI cannot disagree."""
    expected = {
        "_kw": "qudt:KiloW", "_mw": "qudt:MegaW", "_ms": "qudt:M-PER-SEC",
        "_deg": "qudt:DEG", "_pct": "qudt:PERCENT", "_k": "qudt:K",
        "_kgm3": "qudt:KiloGM-PER-M3", "_wm2": "qudt:W-PER-M2",
        "_m2s2": "qudt:M2-PER-SEC2", "_db": "qudt:DeciB", "_s": "qudt:SEC",
    }
    for column, unit in semantics.UNITS.items():
        for suffix, want in expected.items():
            if column.endswith(suffix):
                assert unit == want, f"{column} declares {unit}, name implies {want}"
                break


def test_every_numeric_documented_column_has_a_unit():
    """A numeric column without a unit is the gap this module exists to close."""
    unitless_by_design = {
        # dimensionless, counts, identifiers and flags
        "turbine_number", "participant_id", "phase", "phase_released", "n",
        "curtailment", "operating", "n_rows", "n_values",
    }
    numeric = {
        column for column, (data_type, *_) in croissant.COLUMN_DESCRIPTIONS.items()
        if data_type in ("sc:Float", "sc:Integer")
    }
    missing = numeric - set(semantics.UNITS) - unitless_by_design
    assert not missing, f"numeric columns with no unit: {sorted(missing)}"


# --------------------------------------------------------------------------------------
# annotate()
# --------------------------------------------------------------------------------------

def test_annotate_adds_unit_and_relation():
    field = semantics.annotate({}, "cnr_db", "archive.lidar_profiles")
    assert field["unit"] == "qudt:DeciB"
    assert field["exactMatch"] == "ontolidar:CarrierToNoiseRatio"
    # Croissant's own slot, emitted only for a true equivalence.
    assert field["equivalentProperty"] == "ontolidar:CarrierToNoiseRatio"


def test_annotate_does_not_claim_equivalence_for_a_broad_match():
    field = semantics.annotate({}, "wind_speed_ms", "archive.lidar_profiles")
    assert field["broadMatch"] == "ontolidar:WindVelocity"
    assert "equivalentProperty" not in field
    assert "exactMatch" not in field


def test_per_file_mapping_beats_the_global_one():
    """height_m is a lidar MeasurementHeight only in the lidar tables."""
    lidar = semantics.annotate({}, "height_m", "archive.lidar_profiles")
    sonic = semantics.annotate({}, "height_m", "archive.sonic")
    assert lidar["exactMatch"] == "ontolidar:MeasurementHeight"
    assert "exactMatch" not in sonic
    assert sonic["unit"] == "qudt:M"        # the unit is still true everywhere


def test_annotate_leaves_unmapped_columns_alone():
    field = semantics.annotate({}, "organization", "participants")
    assert field == {}


def test_annotate_rejects_an_unknown_relation(monkeypatch):
    monkeypatch.setitem(semantics.LIDAR_CONCEPTS, "cnr_db",
                        ("ontolidar:CarrierToNoiseRatio", "sortof"))
    with pytest.raises(ValueError, match="unknown SKOS relation"):
        semantics.annotate({}, "cnr_db", "archive.lidar_profiles")


# --------------------------------------------------------------------------------------
# The context carries what the annotations use
# --------------------------------------------------------------------------------------

def test_context_declares_every_prefix_the_mappings_use():
    context = croissant.CONTEXT
    for prefix in ("ontolidar", "qudt", "skos"):
        assert prefix in context, f"@context is missing the {prefix!r} prefix"


def test_context_declares_the_annotation_terms():
    for term in ("unit", "exactMatch", "closeMatch", "broadMatch", "about",
                 "usesVocabulary"):
        assert term in croissant.CONTEXT, f"@context is missing {term!r}"


def test_file_concepts_only_name_real_record_sets():
    known = set(croissant.FILE_DESCRIPTIONS) | set(croissant.INLINE_DESCRIPTIONS)
    for name in semantics.FILE_CONCEPTS:
        assert name in known, f"{name} is not a record set the build emits"
    for name in semantics.PER_FILE_CONCEPTS:
        assert name in known, f"{name} is not a record set the build emits"
