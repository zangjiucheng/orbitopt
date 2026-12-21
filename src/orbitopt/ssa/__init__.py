"""Typed civil conjunction screening (E25-01, epic #543).

Composes E24 state/covariance with civil catalogs: declare catalog
quality and covariance applicability, then publish typed encounter
evidence (miss distance, miss vector, and -- only when both covariances
are applicable at the time of closest approach -- a collision
probability). Linear closest approach only; no dynamics or covariance
propagation is modelled.

* :mod:`.contracts` -- catalog sources/objects, primary states, screening
  config/request, covariance applicability, encounter evidence, reports,
  ``conjunction-screening-1.0.json``.
* :mod:`.screening` -- linear closest approach, encounter-plane Pc,
  :func:`screen_conjunctions` and the labelled reference case.
* :mod:`.planner` -- planner capability report and request support check.
"""
from .contracts import (CATALOG_QUALITIES, CATALOG_SOURCE_KINDS, COVARIANCE_APPLICABILITY,
                        COVARIANCE_KINDS, INERTIAL_FRAMES, MISSION_FRAMES, NOT_MODELLED,
                        OBJECT_CLASSES, SCHEMA_FILE, SCHEMA_VERSION, STATE_COMPONENTS,
                        CatalogObject, CatalogSource, EncounterEvidence, ExcludedEntry,
                        PrimaryState, SSAContractError, ScreeningConfig, ScreeningReport,
                        ScreeningRequest, assess_covariance_applicability, validate_covariance,
                        validate_document)
from .planner import (PLANNER_CAPABILITY_VERSION, SsaCapability, SsaPlanner, capability_report,
                      check_request_supported)
from .screening import (closest_approach, collision_probability, encounter_plane_covariance,
                        miss_vector_ric, propagate_position, reference_case,
                        screen_conjunctions, unclamped_tca)

__all__ = [
    "CATALOG_QUALITIES", "CATALOG_SOURCE_KINDS", "COVARIANCE_APPLICABILITY", "COVARIANCE_KINDS",
    "INERTIAL_FRAMES", "MISSION_FRAMES", "NOT_MODELLED", "OBJECT_CLASSES", "PLANNER_CAPABILITY_VERSION",
    "SCHEMA_FILE", "SCHEMA_VERSION", "STATE_COMPONENTS", "CatalogObject", "CatalogSource",
    "EncounterEvidence", "ExcludedEntry", "PrimaryState", "SSAContractError", "ScreeningConfig",
    "ScreeningReport", "ScreeningRequest", "SsaCapability", "SsaPlanner",
    "assess_covariance_applicability", "capability_report", "check_request_supported",
    "closest_approach", "collision_probability", "encounter_plane_covariance", "miss_vector_ric",
    "propagate_position", "reference_case", "screen_conjunctions", "unclamped_tca",
    "validate_covariance", "validate_document",
]
