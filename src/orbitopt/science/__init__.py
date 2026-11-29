"""The scientific experiment contract (E15-01): versioned models, measured cost, provenance records.

A *simulation model* declares its inputs and outputs with units and domains,
its fidelity ladder, its expected single-evaluation cost, and an independent
reference solution with a tolerance. :func:`run_experiment` evaluates a
registered model once, measures the actual cost, checks the result against the
reference when the fidelity allows it, and stores a provenance record as a
content-addressed artifact in the E14 experiment store. Importing this package
registers the starter cases.
"""

from __future__ import annotations

from . import cases  # noqa: F401 -- importing registers the starter cases
from .contract import (IOField, MODEL_SCHEMA_VERSION, ReferenceSolution, SimulationModel, Tolerance,
                       canonical_digest, check_domain, coerce_input, parse_model, parse_unit, to_si,
                       validate_contract)
from .cost import COMPUTE_KINDS, ComputeMeasure, Cost, CostEstimate, timed
from .errors import (ContractError, FidelityMismatchError, MalformedRecordError, PhysicsFeatureError,
                     ReferenceDisagreementError, ScienceError, SurrogateError, SurrogateFitError, UnitMismatchError,
                     UnknownCaseError, UnknownFeatureSetError, UnknownSurrogateError)
from .record import (RUN_SCHEMA_VERSION, Agreement, GivenInput, OutputValue, ReferenceCheck, SimulationRun,
                     check_reference, load_run, run_experiment)
from .registry import REGISTRY, Evaluation, ExperimentCase, case, cases as list_cases, register

_SURROGATES = ("CALIBRATION_LEVELS", "Calibration", "CrossValidation", "DatasetSource", "DesignWindow",
               "FoldResult", "GaussianProcess", "GaussianProcessFit", "Metrics", "ModelStudy", "PolynomialFit",
               "PolynomialLasso", "PolynomialOLS", "PolynomialRidge", "Prediction", "ReferenceComparison",
               "SURROGATES", "SurrogateDataset", "SurrogateStudy", "calibrate", "cross_validate", "default_models",
               "design_window", "list_surrogates", "regression_metrics", "register_surrogate", "sample_design",
               "split_dataset", "surrogate", "surrogate_study")
"""Re-exported lazily: the surrogate registry needs numpy/scipy, the contract does not."""

_PHYSICS_FEATURES = ("AsymptoticConvergenceConstraint", "ArmResult", "BoundConstraint", "COMPARISON_FORMAT",
                     "COMPARISON_SCHEMA_VERSION", "CONSTRAINT_KINDS", "ConservationBalanceConstraint",
                     "ConstraintCheck", "ConstraintProbe", "FEATURE_KINDS", "FEATURE_SETS", "FeatureRun",
                     "FeatureStudy", "IDENTITY_RESPONSE", "INTERVAL_LEVEL", "MonotonicityConstraint", "PHYSICS_ARM",
                     "PairedModel", "PairedSample", "PhysicalConstraint", "PhysicsFeature", "PhysicsFeatureSet",
                     "RAW_ARM", "ResponseTransform", "ScaleInvarianceConstraint", "TRANSFORM_MODES",
                     "check_constraint", "check_constraints", "feature_set", "feature_study", "feature_window",
                     "featurize", "list_feature_sets", "register_feature_set")
"""Re-exported lazily, like the surrogates: physics features import the surrogate layer they are scored with."""


_UQ = ("CoverageMeasurement", "DEFAULT_COVERAGE_REPLICATES", "DEFAULT_COVERAGE_ROWS", "DISTRIBUTION_KINDS",
       "IID_SAMPLER", "InputDistribution", "InputUncertainty", "MonteCarloEstimate", "QUANTILE_LEVELS",
       "RankingAgreement", "SALTELLI_SAMPLER", "SobolIndices", "SurrogateEstimate", "SurrogateVarianceSplit",
       "UQStudy", "UQ_STUDY_FORMAT", "UQ_STUDY_SCHEMA_VERSION", "case_model", "conform_rows", "measure_coverage",
       "propagate_direct", "propagate_surrogate", "saltelli_matrices", "sample_rows", "sobol_sensitivity",
       "surrogate_model", "truncated_normal_window", "uncertainty_for_case", "uniform_window", "uq_study")
"""Re-exported lazily, like the surrogates: uncertainty quantification imports the surrogate layer it scores against."""


def __getattr__(name: str):
    import importlib

    if name == "surrogates" or name in _SURROGATES:
        module = importlib.import_module(".surrogates", __name__)
        return module if name == "surrogates" else getattr(module, name)
    if name == "physics_features" or name in _PHYSICS_FEATURES:
        module = importlib.import_module(".physics_features", __name__)
        return module if name == "physics_features" else getattr(module, name)
    if name == "uq" or name in _UQ:
        module = importlib.import_module(".uq", __name__)
        return module if name == "uq" else getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__) + ["physics_features", "surrogates", "uq"]

__all__ = ["Agreement", "COMPUTE_KINDS", "ContractError", "ComputeMeasure",
           "Cost", "CostEstimate", "Evaluation", "ExperimentCase", "FidelityMismatchError", "GivenInput",
           "IOField", "MalformedRecordError", "MODEL_SCHEMA_VERSION", "OutputValue", "REGISTRY", "ReferenceCheck",
           "ReferenceDisagreementError", "ReferenceSolution", "RUN_SCHEMA_VERSION", "ScienceError",
           "SimulationModel", "SimulationRun", "Tolerance", "UnitMismatchError", "UnknownCaseError",
           "canonical_digest", "case", "list_cases", "check_domain", "check_reference", "coerce_input", "load_run",
           "parse_model", "parse_unit", "register", "run_experiment", "timed", "to_si", "validate_contract",
           "SurrogateFitError", "SurrogateError", "UnknownSurrogateError", "PhysicsFeatureError",
           "UnknownFeatureSetError"] + list(_SURROGATES) + list(_PHYSICS_FEATURES) + list(_UQ)
