"""Typed orbit-determination observations and estimation stages (E24-01, epic #542).

Register supported measurements, bias models, frames and units, and expose
state, covariance and residuals from a batch least-squares fit in the
Workbench. Reuses the package's one frame vocabulary and epoch timescales
(E20's frame discipline); propagation and filter solvers land in later
E24 tasks behind these contracts.

* :mod:`.contracts` -- measurement / bias / stage registries, observations,
  covariance validation, residuals, artifacts, ``od-estimation-1.0.json``.
* :mod:`.estimation` -- analytic prediction and Jacobians, residuals, the
  weighted Gauss-Newton batch fit and the labelled reference case.
* :mod:`.planner` -- planner capability report and stage support check.
"""
from .contracts import (BIAS_KINDS, ESTIMATION_KINDS, INERTIAL_FRAMES, MEASUREMENT_KINDS,
                        MEASUREMENT_TYPES, MISSION_FRAMES, NOT_MODELLED, SCHEMA_FILE,
                        SCHEMA_VERSION, STATE_COMPONENTS, BiasModel, EstimationArtifact,
                        EstimationKindSpec, EstimationStage, MeasurementType, ODContractError,
                        Observation, Residual, covariance_sigmas, validate_covariance,
                        validate_document)
from .estimation import (compute_residuals, estimate_batch, jacobian, predict, reference_case)
from .planner import (PLANNER_CAPABILITY_VERSION, OdCapability, OdPlanner, capability_report,
                      check_stage_supported)
from .qualification import (CHI2_6_99, COVERAGE_K, DEFAULT_GATES, QUALIFICATION_VERSION,
                            CaseQualification, QualificationCase, QualificationCheck,
                            QualificationGates, TrialQualification, evaluate_estimate,
                            generate_split, mahalanobis_sq, preregistered_cases, qualify_all,
                            qualify_case, qualification_report)

__all__ = [
    "BIAS_KINDS", "CHI2_6_99", "COVERAGE_K", "DEFAULT_GATES", "ESTIMATION_KINDS",
    "INERTIAL_FRAMES", "MEASUREMENT_KINDS", "MEASUREMENT_TYPES", "MISSION_FRAMES",
    "NOT_MODELLED", "PLANNER_CAPABILITY_VERSION", "QUALIFICATION_VERSION",
    "SCHEMA_FILE", "SCHEMA_VERSION", "STATE_COMPONENTS", "BiasModel",
    "CaseQualification", "EstimationArtifact", "EstimationKindSpec", "EstimationStage",
    "MeasurementType", "ODContractError", "OdCapability", "OdPlanner", "Observation",
    "QualificationCase", "QualificationCheck", "QualificationGates", "Residual",
    "TrialQualification", "capability_report", "check_stage_supported",
    "compute_residuals", "covariance_sigmas", "estimate_batch", "evaluate_estimate",
    "generate_split", "jacobian", "mahalanobis_sq", "predict", "preregistered_cases",
    "qualify_all", "qualify_case", "qualification_report", "reference_case",
    "validate_covariance", "validate_document",
]
