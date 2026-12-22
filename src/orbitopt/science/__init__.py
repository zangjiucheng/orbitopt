"""The scientific experiment contract (E15-01) and its initial designs (E15-02).

A *simulation model* declares its inputs and outputs with units and domains,
its fidelity ladder, its expected single-evaluation cost, and an independent
reference solution with a tolerance. :func:`run_experiment` evaluates a
registered model once, measures the actual cost, checks the result against the
reference when the fidelity allows it, and stores a provenance record as a
content-addressed artifact in the E14 experiment store.

:func:`plan_initial_design` draws the space-filling starting set a campaign
evaluates: a sampler from :mod:`orbitopt.science.sampling` over the contract's
input box, paid for out of a :class:`SamplingBudget` that refuses an
unaffordable design before it is drawn, and recorded the same way a run is.
Importing this package registers the starter cases.
"""

from __future__ import annotations

from . import cases  # noqa: F401 -- importing registers the starter cases
from .baselines import (BASELINE_FORMAT, BASELINE_SCHEMA_VERSION, BASELINE_STATUSES, BaselineComparison,
                        BaselineEntry, BaselineResult, DEFAULT_BASELINES, POLICY_CHEAPEST_FIRST,
                        POLICY_EXPENSIVE_FIRST, POLICY_NAMES, POLICY_POOL_ORDER, POLICY_ROUND_ROBIN,
                        baseline_stages, compare_with_baselines)
from .artifact import (ARTIFACT_SCHEMA, ARTIFACT_SCHEMA_VERSION, ARTIFACT_STATUSES, ArtifactFormatError,
                       CAMPAIGN_FORMAT, CAMPAIGN_SCHEMAS, dumps_strict, ensure_strict, loads_strict, read_artifact,
                       to_strict, validate_artifact, write_artifact)
from .contract import (IOField, MODEL_SCHEMA_VERSION, ReferenceSolution, SimulationModel, Tolerance,
                       canonical_digest, check_domain, coerce_input, parse_model, parse_unit, to_si,
                       validate_contract)
from .cost import COMPUTE_KINDS, ComputeMeasure, Cost, CostEstimate, timed
from .design import (DesignPoint, DesignSweep, InitialDesign, SamplingBudget, default_points, evaluate_design,
                     load_design, plan_initial_design, store_design)
from .errors import (ContractError, DesignError, FidelityMismatchError, InvestigationError,
                     MalformedDesignError, MalformedRecordError,
                     PhysicsFeatureError, PromotionError, QualificationError, ReferenceDisagreementError,
                     SamplingBudgetExceededError, ScienceError,
                     StatsError, SurrogateError, SurrogateFitError, UnitMismatchError, UnknownCaseError,
                     UnknownFeatureSetError, UnknownSurrogateError)
from .investigation import (ApprovedInvestigation, CandidateExperiment, CallableStage, EvaluationBudget,
                            ExperimentOutcome, InvestigationApproval, InvestigationPlan, InvestigationRecord,
                            InvestigationStage, InvestigationState, PreregisteredStoppingRules, SelectedExperiment,
                            StopRecord, StoppingRule, STOP_BUDGET_EXHAUSTED, STOP_CONVERGED,
                            STOP_EVALUATION_BUDGET, STOP_MAX_FAILURES, STOP_MAX_STEPS, STOP_NO_CANDIDATES,
                            STOP_REASONS, STOP_TARGET, STOP_UNCERTAINTY, STOP_WALL_BUDGET, approve_investigation,
                            preregister_stopping_rules, run_investigation, verify_approval)
from .record import (RUN_SCHEMA_VERSION, Agreement, GivenInput, OutputValue, ReferenceCheck, SimulationRun,
                     check_reference, load_run, provenance, run_experiment)
from .registry import REGISTRY, Evaluation, ExperimentCase, case, cases as list_cases, register
from .sampling import (MAX_POINTS, SAMPLERS, SPACE_FILLING_SAMPLERS, Design, SpaceFillingMetrics, adaptive,
                       adaptive_pool_size, latin_hypercube, stratified, space_filling_metrics, l2_discrepancy,
                       min_distance, sobol, uniform, validate_sampler)

_SURROGATES = ("CALIBRATION_LEVELS", "AutonomousCampaign", "BoCampaign", "BoStep", "Calibration", "CoKriging",
               "CoKrigingFit", "CrossValidation", "DatasetSource", "DecisionRecord", "DesignWindow", "FidelityReport",
               "FoldResult",
               "GaussianProcess", "GaussianProcessFit", "Metrics", "ModelStudy", "MultiFidelityDataset",
               "MultiFidelityStudy", "MultiPrediction", "PolynomialFit",
               "PolynomialLasso", "PolynomialOLS", "PolynomialRidge", "Prediction", "RECOVERY_FALLBACK",
               "RECOVERY_POLICIES", "RECOVERY_RAISE", "ReferenceComparison",
               "SelectionStudy", "SelectionStudyRow",
               "SURROGATES", "StopDecision", "StopPolicy", "SurrogateDataset", "SurrogateFitEvent", "SurrogateStudy",
               "acquisition_score", "calibrate",
               "cross_validate", "default_models", "describe_conditioning", "design_window", "expected_improvement",
               "expected_information_gain", "fit_with_recovery", "list_surrogates",
               "measure_ladder", "multifidelity_study", "regression_metrics", "regularized_gp",
               "register_surrogate", "run_autonomous",
               "run_bo",
               "sample_design", "sample_ladder", "selection_study",
               "split_dataset", "surrogate", "surrogate_study")
"""Re-exported lazily: the surrogate registry needs numpy/scipy, the contract does not."""

_PHYSICS_FEATURES = ("AsymptoticConvergenceConstraint", "ArmResult", "BoundConstraint", "COMPARISON_FORMAT",
                     "COMPARISON_SCHEMA_VERSION", "CONSTRAINT_KINDS", "ConservationBalanceConstraint",
                     "ConstraintCheck", "ConstraintProbe", "EXTRAPOLATION", "FEATURE_KINDS", "FEATURE_SETS",
                     "FeatureRun", "FeatureStudy", "GENERALIZATION_FORMAT", "GENERALIZATION_SCHEMA_VERSION",
                     "GeneralizationStudy", "IDENTITY_RESPONSE", "INTERPOLATION", "INTERVAL_LEVEL",
                     "LEAKAGE_RESIDUAL_RELATIVE", "LeakageAudit", "MonotonicityConstraint", "PHYSICS_ARM",
                     "PairedModel", "PairedSample", "PhysicalConstraint", "PhysicsFeature", "PhysicsFeatureSet",
                     "RAW_ARM", "RegimeResult", "ResponseTransform", "ScaleInvarianceConstraint", "TARGET_KNOWLEDGE",
                     "TRANSFORM_MODES", "UNIT_OF_INDEPENDENCE", "affine_residual_relative", "audit_feature_set",
                     "check_constraint", "check_constraints", "extrapolation_study", "feature_set", "feature_study",
                     "feature_window", "featurize", "generalization_feature_set", "list_feature_sets",
                     "register_feature_set")
"""Re-exported lazily, like the surrogates: physics features import the surrogate layer they are scored with."""


_STATS = ("BOOTSTRAP_RESAMPLES", "DEFAULT_TEST_SEED", "GROUPED_METHOD", "GroupedPaired",
          "SIGN_FLIP_REPLICATES", "grouped_paired_test", "holm_adjust")
"""Re-exported lazily: the grouped statistics import numpy, the contract does not."""

_PROMOTION = ("PromotionExperiment", "PromotionPlan", "PromotionStage", "StageCandidate", "StageSpec",
              "output_value", "position_miss", "run_promotion")
"""Re-exported lazily, like the surrogates: promotion draws its screening design with numpy/scipy."""

_QUALIFICATION = ("DEFAULT_HOLDOUT_N", "DEFAULT_HOLDOUT_SEED", "DEFAULT_LIMITS", "DEFAULT_QUALIFICATION_SEEDS",
                  "DomainDecision", "PromotionQualification", "QualificationReport", "QualificationThresholds",
                  "RungAccuracyRow", "SeedComparison", "build_report", "classify_inputs", "measure_rung_accuracy",
                  "preregistered_thresholds", "probe_out_of_domain", "qualify_promotion", "require_in_domain")
"""Re-exported lazily, like promotion: qualification draws holdout designs with numpy/scipy."""


_ACQUISITION = ("ACQUISITIONS", "acquisition", "constraint_feasibility", "equality_feasibility",
                "expected_constrained_improvement", "expected_improvement", "inequality_feasibility",
                "knowledge_gradient", "probability_of_improvement", "upper_confidence_bound")
"""Re-exported lazily, like the surrogates: acquisition functions import the same numpy/scipy stack."""

_UQ = ("CoverageMeasurement", "DEFAULT_COVERAGE_REPLICATES", "DEFAULT_COVERAGE_ROWS", "DISTRIBUTION_KINDS",
       "IID_SAMPLER", "InputDistribution", "InputUncertainty", "MonteCarloEstimate", "PosteriorMeanVariance",
       "QUANTILE_LEVELS", "RankingAgreement", "SALTELLI_SAMPLER", "SobolIndices", "SurrogateEstimate",
       "SurrogateVarianceSplit", "UQStudy", "UQ_STUDY_FORMAT", "UQ_STUDY_SCHEMA_VERSION", "case_model",
       "conform_rows", "measure_coverage", "posterior_mean_variance",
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
    if name == "acquisition" or name in _ACQUISITION:
        module = importlib.import_module(".acquisition", __name__)
        return module if name == "acquisition" else getattr(module, name)
    if name == "uq" or name in _UQ:
        module = importlib.import_module(".uq", __name__)
        return module if name == "uq" else getattr(module, name)
    if name == "stats" or name in _STATS:
        module = importlib.import_module(".stats", __name__)
        return module if name == "stats" else getattr(module, name)
    if name == "promotion" or name in _PROMOTION:
        module = importlib.import_module(".promotion", __name__)
        return module if name == "promotion" else getattr(module, name)
    if name == "qualification" or name in _QUALIFICATION:
        module = importlib.import_module(".qualification", __name__)
        return module if name == "qualification" else getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__) + ["acquisition", "physics_features", "promotion", "qualification", "stats",
                              "surrogates", "uq"]


__all__ = ["Agreement", "ApprovedInvestigation", "ARTIFACT_SCHEMA", "ARTIFACT_SCHEMA_VERSION",
           "ARTIFACT_STATUSES", "ArtifactFormatError", "BASELINE_FORMAT", "BASELINE_SCHEMA_VERSION",
           "BASELINE_STATUSES", "BaselineComparison", "BaselineEntry", "BaselineResult", "DEFAULT_BASELINES",
           "CAMPAIGN_FORMAT", "CAMPAIGN_SCHEMAS", "COMPUTE_KINDS", "ComputeMeasure", "ContractError", "Cost",
           "CostEstimate", "Design", "DesignError", "DesignPoint", "DesignSweep", "Evaluation",
           "EvaluationBudget", "ExperimentCase", "ExperimentOutcome",
           "FidelityMismatchError", "GivenInput", "IOField", "InitialDesign", "InvestigationApproval",
           "InvestigationError", "InvestigationPlan", "InvestigationRecord", "InvestigationStage",
           "InvestigationState", "MalformedDesignError", "MalformedRecordError", "MAX_POINTS",
           "MODEL_SCHEMA_VERSION", "OutputValue",            "PhysicsFeatureError", "PreregisteredStoppingRules", "PromotionError", "QualificationError", "REGISTRY", "ReferenceCheck",
           "ReferenceDisagreementError", "ReferenceSolution", "RUN_SCHEMA_VERSION", "SAMPLERS",
           "SelectedExperiment", "SPACE_FILLING_SAMPLERS", "SamplingBudget", "SamplingBudgetExceededError", "ScienceError",
           "SimulationModel", "SimulationRun", "SpaceFillingMetrics", "StopRecord", "StoppingRule",
           "SurrogateError", "SurrogateFitError",
           "Tolerance", "UnitMismatchError", "UnknownCaseError", "UnknownFeatureSetError", "UnknownSurrogateError",
           "STOP_BUDGET_EXHAUSTED", "STOP_CONVERGED", "STOP_EVALUATION_BUDGET", "STOP_MAX_FAILURES",
           "STOP_MAX_STEPS", "STOP_NO_CANDIDATES", "STOP_REASONS", "STOP_TARGET", "STOP_UNCERTAINTY",
           "STOP_WALL_BUDGET", "CallableStage", "POLICY_CHEAPEST_FIRST", "POLICY_EXPENSIVE_FIRST",
           "POLICY_NAMES", "POLICY_POOL_ORDER", "POLICY_ROUND_ROBIN",
           "adaptive", "adaptive_pool_size", "approve_investigation", "baseline_stages", "canonical_digest", "case",
           "check_domain", "check_reference", "compare_with_baselines",
           "coerce_input", "default_points", "dumps_strict", "ensure_strict", "evaluate_design", "l2_discrepancy",
           "latin_hypercube", "list_cases", "load_design", "load_run", "loads_strict", "min_distance", "parse_model",
           "parse_unit",
           "plan_initial_design", "preregister_stopping_rules", "provenance", "read_artifact", "register", "run_experiment", "run_investigation", "sobol",
           "space_filling_metrics", "store_design", "stratified", "timed", "to_si", "to_strict", "uniform",
           "validate_artifact", "validate_contract", "validate_sampler", "verify_approval", "write_artifact"] + list(_SURROGATES) \
            + list(_PHYSICS_FEATURES) + list(_ACQUISITION) + list(_UQ) + list(_STATS) + list(_PROMOTION) \
            + list(_QUALIFICATION)
