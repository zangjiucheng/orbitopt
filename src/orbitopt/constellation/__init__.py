"""Constellation access and coverage stages (E26-01).

Typed Walker-delta geometry, scale and resource-envelope declarations,
Keplerian access/coverage propagation, planner capability metadata and
schema-validated artifacts. Stdlib only (plus jsonschema); the
Workbench panel model lives in :mod:`orbitopt.viz.workbench.constellation`.
"""
from __future__ import annotations

from .contracts import (NOT_MODELLED, SCHEMA_VERSION, AccessArtifact, AccessInterval,
                        AccessStage, ConstellationContractError, ConstellationGeometry,
                        CoverageArtifact, CoverageCellResult, CoverageGrid, CoverageMetrics,
                        CoverageStage, GroundPoint, ResourceEnvelope, Scale,
                        validate_document)
from .planner import (ConstellationCapability, ConstellationPlanner,
                      PLANNER_CAPABILITY_VERSION, capability_report,
                      check_stage_supported)
from .propagation import (EARTH_RADIUS_KM, MU_EARTH_KM3_S2, access_intervals,
                          elevation_deg, ground_position_rotating_km, run_access,
                          run_coverage, satellite_position_km)

__all__ = [
    "NOT_MODELLED", "SCHEMA_VERSION", "EARTH_RADIUS_KM", "MU_EARTH_KM3_S2",
    "PLANNER_CAPABILITY_VERSION", "AccessArtifact", "AccessInterval", "AccessStage",
    "ConstellationCapability", "ConstellationContractError", "ConstellationGeometry",
    "ConstellationPlanner", "CoverageArtifact", "CoverageCellResult", "CoverageGrid",
    "CoverageMetrics", "CoverageStage", "GroundPoint", "ResourceEnvelope", "Scale",
    "access_intervals", "capability_report", "check_stage_supported",
    "elevation_deg", "ground_position_rotating_km", "run_access", "run_coverage",
    "satellite_position_km", "validate_document",
]
