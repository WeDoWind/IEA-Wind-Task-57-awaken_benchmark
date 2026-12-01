"""Ontology terms for the Croissant sidecar: lidar concepts and physical units.

A Croissant field carries a name, a type and a human description. That makes the dataset
*findable* and *accessible*, but "interoperable" means a machine should be able to tell
that our ``cnr_db`` and someone else's ``CNR`` are the same physical quantity without
reading either description. That needs shared vocabularies, which is what this module
attaches.

Two vocabularies
----------------

**IEA Wind Task 32 Wind Lidar Ontology** —
``http://vocab.ieawindtask32.org/wind-lidar-ontology/``, a SKOS concept scheme of 237
concepts covering lidar devices, measurement principles, scan geometries, processing
steps and outputs. Source: https://github.com/IEA-Wind-Task-32/wind-lidar-ontology.
Using Task 32's vocabulary in a Task 57 dataset is the point: it is the same TCP, and
lidar is how most of these observations were made.

**QUDT units** — ``http://qudt.org/vocab/unit/``, for the physical unit of every numeric
field. This follows the pattern already used in the WeDoWind NADARA challenge metadata.

Why SKOS matching relations rather than ``cr:equivalentProperty``
-----------------------------------------------------------------
Croissant's own alignment slot, ``cr:equivalentProperty``, asserts that a field *is* an
external property. The lidar ontology publishes **SKOS concepts**, not OWL properties, and
more importantly most of our columns are not equivalent to a concept — they are narrower
than one. ``wind_speed_ms`` is not the wind velocity vector; it is its magnitude.

So each mapping declares which SKOS relation is true of it:

``exact``
    ``skos:exactMatch`` — the column and the concept are the same thing. Used sparingly.
``broad``
    ``skos:broadMatch`` — the concept is broader; our column is a component or an instance
    of it.
``close``
    ``skos:closeMatch`` — close enough to be interchangeable in many applications, but not
    identical.

``cr:equivalentProperty`` is emitted **only** for ``exact`` mappings, so that Croissant
tooling gets a machine-actionable alignment without the file ever overstating one.

What is deliberately *not* mapped
---------------------------------
Honest gaps are more useful than forced ones:

- **Wind direction** has no concept of its own. The ontology defines ``WindVelocity`` as
  "the wind velocity vector consist[ing] of wind speed and wind direction", so direction is
  a component, and ``wind_direction_deg`` gets ``broadMatch`` to that — not a fabricated
  "WindDirection" IRI.
- **Turbulence kinetic energy**, the **Obukhov length**, **sensible heat flux** and
  **friction velocity** are micrometeorology, not lidar; the ontology has no concepts for
  them and nothing here pretends otherwise. They carry units only.
- **SCADA and turbine-registry columns** are outside a lidar vocabulary entirely.
"""

from __future__ import annotations

__all__ = [
    "CONTEXT_PREFIXES",
    "FILE_CONCEPTS",
    "LIDAR_CONCEPTS",
    "ONTOLIDAR_BASE",
    "PER_FILE_CONCEPTS",
    "QUDT_BASE",
    "UNITS",
    "annotate",
]

ONTOLIDAR_BASE = "http://vocab.ieawindtask32.org/wind-lidar-ontology/"
QUDT_BASE = "http://qudt.org/vocab/unit/"

#: Added to the Croissant ``@context``.
CONTEXT_PREFIXES: dict[str, str] = {
    "ontolidar": ONTOLIDAR_BASE,
    "qudt": QUDT_BASE,
    "skos": "http://www.w3.org/2004/02/skos/core#",
    "unit": {"@id": "sc:unit", "@type": "@id"},
    "exactMatch": {"@id": "skos:exactMatch", "@type": "@id"},
    "closeMatch": {"@id": "skos:closeMatch", "@type": "@id"},
    "broadMatch": {"@id": "skos:broadMatch", "@type": "@id"},
    "about": {"@id": "sc:about", "@type": "@id"},
    "usesVocabulary": {"@id": "dct:references", "@type": "@id"},
}

_RELATION_KEY = {"exact": "exactMatch", "close": "closeMatch", "broad": "broadMatch"}


# --------------------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------------------
# Every numeric column. A column whose unit is in its own name still gets one here, because
# a machine should not have to parse "power_kw" to learn that it is kilowatts.

UNITS: dict[str, str] = {
    # power
    "power_kw": "qudt:KiloW",
    "nameplate_mw": "qudt:MegaW",
    # wind
    "wind_speed_ms": "qudt:M-PER-SEC",
    "wind_speed_std_ms": "qudt:M-PER-SEC",
    "u_ms": "qudt:M-PER-SEC",
    "v_ms": "qudt:M-PER-SEC",
    "w_ms": "qudt:M-PER-SEC",
    "friction_velocity_ms": "qudt:M-PER-SEC",
    "wind_direction_deg": "qudt:DEG",
    "yaw_deg": "qudt:DEG",
    "yaw_misalignment_deg": "qudt:DEG",
    # turbulence
    "ti_pct": "qudt:PERCENT",
    "tke_m2s2": "qudt:M2-PER-SEC2",
    # lengths and positions
    "height_m": "qudt:M",
    "x_m": "qudt:M",
    "y_m": "qudt:M",
    "z_m": "qudt:M",
    "elevation_m": "qudt:M",
    "hub_height_m": "qudt:M",
    "rotor_diameter_m": "qudt:M",
    "position_disagreement_m": "qudt:M",
    "obukhov_length_m": "qudt:M",
    "latitude": "qudt:DEG",
    "longitude": "qudt:DEG",
    "reported_latitude": "qudt:DEG",
    "reported_longitude": "qudt:DEG",
    # thermodynamics
    "temperature_k": "qudt:K",
    "sonic_temperature_k": "qudt:K",
    "sensible_heat_flux_wm2": "qudt:W-PER-M2",
    "air_density_kgm3": "qudt:KiloGM-PER-M3",
    # signal quality
    "cnr_db": "qudt:DeciB",
    # time
    "resolution_s": "qudt:SEC",
    # files
    "size_bytes": "qudt:BYTE",
}


# --------------------------------------------------------------------------------------
# Lidar concepts, everywhere the column appears
# --------------------------------------------------------------------------------------
# (concept, relation). See the module docstring for what each relation asserts.

LIDAR_CONCEPTS: dict[str, tuple[str, str]] = {
    # "In a modulated signal (i.e. the pulse), the carrier to noise ratio is the ratio of
    # the signal power to the signal noise power." That is exactly this column.
    "cnr_db": ("ontolidar:CarrierToNoiseRatio", "exact"),
    # "Ratio of the wind speed standard deviation to the mean wind speed ... taken over a
    # specified period of time, typically 10min." Exactly this column.
    "ti_pct": ("ontolidar:TurbulenceIntensity", "exact"),
    # "The wind velocity vector consist of wind speed and wind direction in a given time."
    # Each of these columns is one component of that vector, hence broadMatch.
    "wind_speed_ms": ("ontolidar:WindVelocity", "broad"),
    "wind_direction_deg": ("ontolidar:WindVelocity", "broad"),
    "u_ms": ("ontolidar:WindVelocity", "broad"),
    "v_ms": ("ontolidar:WindVelocity", "broad"),
    "w_ms": ("ontolidar:WindVelocity", "broad"),
}


# --------------------------------------------------------------------------------------
# Concepts that are only true in some tables
# --------------------------------------------------------------------------------------
# height_m is a lidar MeasurementHeight in the lidar tables - "the nominal height above
# the datum plane at which a windfield reconstruction process returns a wind speed" - but
# in the sonic table it is a 4 m mast and in the ASSIST table a radiometric retrieval
# level. Asserting the lidar concept globally would be wrong, so it is scoped per record
# set.

PER_FILE_CONCEPTS: dict[str, dict[str, tuple[str, str]]] = {
    "archive.lidar_profiles": {
        "height_m": ("ontolidar:MeasurementHeight", "exact"),
        "resolution": ("ontolidar:DataAveragingPeriod", "close"),
        "instrument": ("ontolidar:Devices", "broad"),
    },
    "archive.lidar_highrate": {
        "height_m": ("ontolidar:MeasurementHeight", "exact"),
        "resolution": ("ontolidar:LidarSampleRate", "close"),
        "instrument": ("ontolidar:Devices", "broad"),
    },
    "archive.nacelle_lidar": {
        # The nacelle lidar reports a streamwise wind speed over a scanned volume.
        "wind_speed_ms": ("ontolidar:WindVelocity", "broad"),
        "z_m": ("ontolidar:MeasurementHeight", "close"),
        "scan": ("ontolidar:ScanGeometry", "broad"),
    },
}


# --------------------------------------------------------------------------------------
# What each table is about
# --------------------------------------------------------------------------------------
# Device concepts are asserted only where the benchmark documentation names the hardware:
#
#   Site A1 profiling   Windcube v2, DBS 5-beam      -> Windcubev2
#   Site A2 profiling   Windcube v1, DBS 4-beam      -> Windcube (family)
#   Site B profiling    Windcube v2.1                -> Windcubev2
#   A1 / A2 / H scanning  Halo Photonics Streamline XR -> Streamline
#
# The E36 and Golf Course instruments are described only as "CLAMPS Doppler Lidar", which
# does not identify a device concept, so none is claimed for them.

FILE_CONCEPTS: dict[str, list[str]] = {
    "archive.lidar_profiles": [
        "ontolidar:WindfieldReconstruction",
        "ontolidar:MeasurementHeight",
        "ontolidar:Windcubev2",
        "ontolidar:Windcube",
        "ontolidar:Streamline",
        "ontolidar:DopplerBeamSwinging",
    ],
    "archive.lidar_highrate": [
        "ontolidar:WindfieldReconstruction",
        "ontolidar:LidarSampleRate",
        "ontolidar:Windcubev2",
        "ontolidar:Streamline",
    ],
    "archive.nacelle_lidar": [
        "ontolidar:ScanGeometry",
        "ontolidar:MeasurementVolume",
        "ontolidar:WindfieldReconstruction",
    ],
}

#: Dataset-level: the vocabularies this metadata uses, for a ``dct:conformsTo``-style list.
VOCABULARIES: list[dict[str, str]] = [
    {
        "@type": "sc:DefinedTermSet",
        "@id": ONTOLIDAR_BASE,
        "name": "IEA Wind Task 32 Wind Lidar Ontology",
        "url": "https://github.com/IEA-Wind-Task-32/wind-lidar-ontology",
        "description": (
            "SKOS concept scheme for wind lidar, maintained by IEA Wind Task 32. Used "
            "here to give the lidar observations machine-readable semantics: signal "
            "quality, turbulence intensity, measurement height, wind velocity, scan "
            "geometry and the specific device families deployed at AWAKEN."
        ),
    },
    {
        "@type": "sc:DefinedTermSet",
        "@id": QUDT_BASE,
        "name": "QUDT Units Vocabulary",
        "url": "http://qudt.org/vocab/unit/",
        "description": "Physical unit of every numeric field.",
    },
]


def annotate(field: dict, column: str, record_set: str) -> dict:
    """Attach the unit and any lidar concept to one Croissant field, in place.

    Per-record-set mappings win over the global ones, because a column can mean
    something narrower in one table than in another.
    """
    unit = UNITS.get(column)
    if unit:
        field["unit"] = unit

    per_file = PER_FILE_CONCEPTS.get(record_set, {})
    mapping = per_file.get(column, LIDAR_CONCEPTS.get(column))
    if mapping is None:
        return field

    concept, relation = mapping
    if relation not in _RELATION_KEY:
        raise ValueError(
            f"{record_set}/{column}: unknown SKOS relation {relation!r}; "
            f"expected one of {sorted(_RELATION_KEY)}"
        )
    field[_RELATION_KEY[relation]] = concept
    # Croissant's own alignment slot, but only where the match really is an equivalence.
    if relation == "exact":
        field["equivalentProperty"] = concept
    return field


def coverage() -> dict[str, int]:
    """How much of the vocabulary work is done - printed by the build for visibility."""
    scoped = {c for columns in PER_FILE_CONCEPTS.values() for c in columns}
    return {
        "columns_with_units": len(UNITS),
        "columns_with_a_lidar_concept": len(LIDAR_CONCEPTS) + len(scoped),
        "distinct_lidar_concepts": len(
            {c for c, _ in LIDAR_CONCEPTS.values()}
            | {c for columns in PER_FILE_CONCEPTS.values() for c, _ in columns.values()}
            | {c for concepts in FILE_CONCEPTS.values() for c in concepts}
        ),
    }
