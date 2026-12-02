"""Optimization IR (E14-01): one typed, serializable, digestable problem description.

The contract between natural-language intake (E14-02), solvers (E14-03),
scientific tools (E14-04), the agent runtime (E14-05) and the verification
guard (E14-06). See ``docs/optimization/ir.md`` and ADR optimization-0001.

The uncertainty-aware layer (E16-01) wraps one deterministic problem with
uncertain parameters, their models and the operators that score under them. See
``docs/optimization/uncertainty.md`` and ADR optimization-0002. A problem that
carries no uncertainty is the deterministic problem, unchanged.

The IR is imported with the package. The classifier, the solver registry and
the verification guard are re-exported lazily (PEP 562): ``from
orbitopt.optimization import default_registry, verify_result`` works, and
loads those modules only when a name is first touched. No re-export imports
numpy or a solver backend; a solver imports its backend when it runs.
"""

from .errors import ErrorCode, InvalidProblemError, ProblemError
from .expressions import (
    FUNCTIONS,
    MAX_EXPANDED_NODES,
    MAX_NODES,
    RESERVED_NAMES,
    SCALAR_FUNCTIONS,
    EvaluationError,
    Expression,
    ExpressionError,
    ToolCall,
    ToolCallError,
)
from .problem import (
    DOMAIN_VIOLATIONS,
    INDEPENDENT_METHODS,
    MAX_ENUMERATION_POINTS,
    PROBLEM_SCHEMA,
    PROBLEM_SCHEMAS,
    SCHEMA_VERSION,
    STATUSES,
    Budget,
    Constraint,
    Evaluation,
    Objective,
    OptimizationProblem,
    Parameter,
    Variable,
    VerificationPolicy,
    canonical_digest,
    load_schema,
    parse_problem,
    schema_errors,
    schema_for,
    to_plain,
    tolerance_scale,
    validate_problem,
)
from .result import (
    EVIDENCE_KINDS,
    RESULT_SCHEMA,
    RESULT_SCHEMAS,
    VOLATILE_KEYS,
    Evidence,
    OptimizationResult,
    ParetoPoint,
    Provenance,
    Termination,
)
from .units import SYMBOLS, Unit, UnitError, parse_unit
from .uncertainty import (
    AMBIGUITY_KINDS, BOUNDED_MARGINAL_KINDS, CONSTRAINT_OPERATORS, MARGINAL_KINDS, NORMS,
    OBJECTIVE_OPERATORS, OPERATORS, SAMPLING_OPERATORS, SET_KINDS, UNCERTAINTY_SCHEMA,
    UNCERTAINTY_SCHEMA_VERSION, AmbiguitySet, Distribution, Operator, UncertainParameter,
    UncertainProblem, UncertaintyCapability, UncertaintyClass, UncertaintyModel, UncertaintySet,
    UncertaintyStructure, classify_uncertainty, compatible_capabilities,
    parse_uncertain_problem, validate_uncertain_problem,
)

__all__ = [
    "AMBIGUITY_KINDS", "AmbiguitySet", "BOUNDED_MARGINAL_KINDS", "Budget", "CONSTRAINT_OPERATORS", "Constraint",
    "DOMAIN_VIOLATIONS", "Distribution", "EVIDENCE_KINDS", "ErrorCode", "Evaluation", "EvaluationError", "Evidence",
    "Expression", "ExpressionError", "FUNCTIONS", "INDEPENDENT_METHODS", "InvalidProblemError", "MARGINAL_KINDS",
    "MAX_ENUMERATION_POINTS", "MAX_EXPANDED_NODES", "MAX_NODES", "NORMS", "OBJECTIVE_OPERATORS", "OPERATORS",
    "Objective", "Operator", "OptimizationProblem", "OptimizationResult", "PROBLEM_SCHEMA", "PROBLEM_SCHEMAS",
    "Parameter", "ParetoPoint", "ProblemError", "Provenance", "RESERVED_NAMES", "RESULT_SCHEMA", "RESULT_SCHEMAS",
    "SAMPLING_OPERATORS", "SCALAR_FUNCTIONS", "SCHEMA_VERSION", "SET_KINDS", "STATUSES", "SYMBOLS", "Termination",
    "ToolCall", "ToolCallError", "UNCERTAINTY_SCHEMA", "UNCERTAINTY_SCHEMA_VERSION", "UncertainParameter",
    "UncertainProblem", "UncertaintyCapability", "UncertaintyClass", "UncertaintyModel", "UncertaintySet",
    "UncertaintyStructure", "Unit", "UnitError", "VOLATILE_KEYS", "Variable", "VerificationPolicy",
    "canonical_digest", "classify_uncertainty", "compatible_capabilities", "load_schema", "parse_problem",
    "parse_uncertain_problem", "parse_unit", "schema_errors", "schema_for", "to_plain", "tolerance_scale",
    "validate_problem", "validate_uncertain_problem"
]

_CLASSIFY = ("Form", "ProblemClass", "ProblemStructure", "classify", "linear_coefficients")
_SOLVERS = ("CONVERGENCE_MEANINGS", "OptionSpec", "Solver", "SolverCapability", "SolverRegistry", "default_registry")
_ROBUST = ("CounterpartPlan", "RobustCounterpartSolver", "RobustSolution", "RobustUnsupportedError",
           "SOLVER_ID", "build_robust_counterpart", "solve_robust")
_DRO = ("DroItem", "DroScope", "DroSolver", "DROSolution", "DroUnsupportedError", "DroValidity", "FDivBall",
        "RadiusCurve", "concentration_radius", "cross_validate_radius", "solve_dro")
_VERIFICATION = ("AlternateSolverCheck", "AnalyticalOptimum", "Finding", "FindingCode", "LowerBoundCertificate",
                 "ReferenceSolution", "StatusOutcome", "VerificationReport", "compare_formulations", "result_digest",
                 "seal_run", "verify_result", "verify_run")
_STATISTICAL = ("CandidateSolution", "CERTIFICATE_TIERS", "FalsificationTrace", "SolutionClaims",
                "StatisticalOptions", "StatisticalVerificationReport", "VERIFICATION_FORMAT",
                "VERIFICATION_SCHEMA", "VERIFICATION_VERDICTS", "candidate_from_result",
                "read_verification_artifact", "verification_contract_errors", "verify_solution")
__all__ += (list(_CLASSIFY) + list(_SOLVERS) + list(_VERIFICATION) + list(_ROBUST) + list(_DRO)
            + list(_STATISTICAL))


def __getattr__(name):
    import importlib

    for module, names in ((".classify", _CLASSIFY), (".solvers", _SOLVERS), (".verification", _VERIFICATION),
                          (".robust", _ROBUST), (".dro", _DRO), (".statistical_verification", _STATISTICAL)):
        if name in names:
            return getattr(importlib.import_module(module, __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
