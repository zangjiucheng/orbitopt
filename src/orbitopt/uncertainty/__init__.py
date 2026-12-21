"""The uncertainty kernel: random variables, distributions, uncertainty sets, one registry (E16-02).

Everything E16's robust and stochastic solvers consume, and everything
E15-07's propagation can borrow, declared in one seeded, serializable place:
typed :class:`~orbitopt.uncertainty.variables.RandomVariable` specs (scalar or
multivariate correlated) over the distributions of
:mod:`orbitopt.uncertainty.distributions`, deterministic
uncertainty sets (box, ellipsoid, polyhedron, budgeted) of
:mod:`orbitopt.uncertainty.sets`, and the :class:`UncertaintyRegistry` that
names, validates, serializes and samples them. The package is the neutral
kernel both layers import — science must not depend on the optimization IR and
the IR must not depend on science, but both may depend on this; the E15-07
bridge lives on the science side
(:func:`orbitopt.science.uq.registry_from_input_uncertainty`).

Analytic moments, supports and quantiles come from closed forms, never from
sampling, so a solver can ask what a variable means without drawing one
sample; sampling is inverse-CDF on seeded uniforms (Monte Carlo, Latin
hypercube, scrambled Sobol), so a run reproduces from ``(registry, names, n,
seed, method)`` alone.

The package needs numpy and scipy, like :mod:`orbitopt.science`; a base
install (jsonschema + pyyaml only) can still import the unit grammar it
borrows from the optimization IR.
"""

from .distributions import (Beta, CorrelatedGaussian, DISTRIBUTION_KINDS, Distribution, Empirical, GaussianCopula,
                            LogNormal, Normal, TruncatedNormal, Uniform, distribution_from_dict)
from .errors import UncertaintyError
from .orbital_composition import (COMPOSITION_SCHEMA_VERSION, BaselineComparison, CandidateVerification,
                                  CompositionReport, Evaluator, FalsificationTrace, OrbitalCandidate,
                                  OrbitalEvaluation, SearchResult, SearchScore, VERDICTS, compose_and_verify,
                                  search_candidates, verify_candidates)
from .orbital import (ConvergenceAssessment, DRO_KINDS, DRO_SCOPES, DroApplicability, EvaluationBudget,
                      OrbitalUncertaintyProtocol, ORBITAL_PROTOCOL_SCHEMA_VERSION, Regime, RegimeShift,
                      SamplingPlan, Stage, assess_dro_applicability, convergence_assessment,
                      frozen_orbital_protocol, nominal_variables, require_confidence_interval,
                      require_replicate_spread, search_plan, shifted_variable, shifted_variables,
                      verification_plan)
from .provenance import (SAMPLING_PROVENANCES, SamplingContractError, iid_compatible, provenance_of, require_iid,
                         require_rqmc, rqmc_compatible)
from .registry import REGISTRY_SCHEMA_VERSION, UncertaintyRegistry
from .sampling import SAMPLING_METHODS, UNIFORM_CLIP, unit_cube
from .sets import (UNCERTAINTY_SET_KINDS, BoxSet, BudgetedSet, EllipsoidalSet, PolyhedralSet, UncertaintySet,
                   uncertainty_set_from_dict)
from .variables import RandomVariable, random_variable_from_dict

__all__ = ["Beta", "BoxSet", "BudgetedSet", "COMPOSITION_SCHEMA_VERSION", "BaselineComparison",
           "CandidateVerification", "CompositionReport", "ConvergenceAssessment", "CorrelatedGaussian",
           "DISTRIBUTION_KINDS", "DRO_KINDS", "DRO_SCOPES", "Distribution", "DroApplicability",
           "EllipsoidalSet", "Empirical", "EvaluationBudget", "Evaluator", "FalsificationTrace",
           "GaussianCopula", "LogNormal", "Normal", "OrbitalCandidate", "OrbitalEvaluation",
           "OrbitalUncertaintyProtocol", "ORBITAL_PROTOCOL_SCHEMA_VERSION", "PolyhedralSet",
           "RandomVariable", "REGISTRY_SCHEMA_VERSION", "Regime", "RegimeShift", "SAMPLING_METHODS",
           "SAMPLING_PROVENANCES", "SamplingContractError", "SamplingPlan", "SearchResult", "SearchScore",
           "Stage", "TruncatedNormal", "UncertaintyError", "UncertaintyRegistry", "UncertaintySet",
           "UNCERTAINTY_SET_KINDS", "UNIFORM_CLIP", "Uniform", "VERDICTS", "assess_dro_applicability",
           "compose_and_verify", "convergence_assessment", "distribution_from_dict",
           "frozen_orbital_protocol", "iid_compatible", "nominal_variables", "provenance_of",
           "random_variable_from_dict", "require_confidence_interval", "require_iid",
           "require_replicate_spread", "require_rqmc", "rqmc_compatible", "search_candidates",
           "search_plan", "shifted_variable", "shifted_variables", "uncertainty_set_from_dict",
           "unit_cube", "verification_plan", "verify_candidates"]
