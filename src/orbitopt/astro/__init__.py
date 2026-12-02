"""Multi-body astrodynamics (Epic E17).

:mod:`orbitopt.astro.multibody` is the canonical Multi-body Dynamics
Contract: system definitions with cited constants and derived DU/TU/VU
units, the CR3BP conventions (pseudo-potential, Jacobi constant,
equations of motion, monodromy classification), the dynamical-model and
integrator interfaces, and the strict-JSON evidence artifacts every E17+
task produces. Everything below is re-exported from there.
"""
from orbitopt.astro.multibody import (
    ARTIFACT_KINDS,
    CONTRACT_SCHEMA_FILE,
    CONTRACT_SCHEMA_VERSION,
    DEFAULT_STABILITY_TOL,
    EQUILIBRIUM_METHODS,
    FRAME_SYNODIC,
    LIBRATION_POINTS,
    PRESET_SYSTEMS,
    STABILITY_CLASSES,
    STABILITY_METHODS,
    STATE_DIM,
    STATE_REPRESENTATIONS,
    STM_FLAT_DIM,
    EquilibriumArtifact,
    IntegratedTrajectory,
    IntegratorSpec,
    MultiBodyContractError,
    MultiBodyIntegrator,
    MultiBodyModel,
    MultiBodySystem,
    PeriodicOrbitArtifact,
    Primary,
    Provenance,
    StabilityCertificate,
    TrajectoryArtifact,
    classify_monodromy,
    cr3bp_equations_of_motion,
    cr3bp_equilibrium_residual,
    cr3bp_jacobi_constant,
    cr3bp_pseudo_potential,
    cr3bp_pseudo_potential_gradient,
    document_to_json_text,
    equilibrium_from_document,
    periodic_orbit_from_document,
    preset_system_ids,
    stability_certificate_from_document,
    system_from_document,
    system_from_preset,
    trajectory_from_document,
)

__all__ = [
    "ARTIFACT_KINDS", "CONTRACT_SCHEMA_FILE", "CONTRACT_SCHEMA_VERSION",
    "DEFAULT_STABILITY_TOL", "EQUILIBRIUM_METHODS", "FRAME_SYNODIC",
    "LIBRATION_POINTS", "PRESET_SYSTEMS", "STABILITY_CLASSES",
    "STABILITY_METHODS", "STATE_DIM", "STATE_REPRESENTATIONS", "STM_FLAT_DIM",
    "EquilibriumArtifact", "IntegratedTrajectory", "IntegratorSpec",
    "MultiBodyContractError", "MultiBodyIntegrator", "MultiBodyModel",
    "MultiBodySystem", "PeriodicOrbitArtifact", "Primary", "Provenance",
    "StabilityCertificate", "TrajectoryArtifact", "classify_monodromy",
    "cr3bp_equations_of_motion", "cr3bp_equilibrium_residual",
    "cr3bp_jacobi_constant", "cr3bp_pseudo_potential",
    "cr3bp_pseudo_potential_gradient", "document_to_json_text",
    "equilibrium_from_document", "periodic_orbit_from_document",
    "preset_system_ids", "stability_certificate_from_document",
    "system_from_document", "system_from_preset", "trajectory_from_document",
]
