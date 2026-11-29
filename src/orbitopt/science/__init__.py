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
from .contract import (IOField, MODEL_SCHEMA_VERSION, ReferenceSolution, SimulationModel, Tolerance,
                       canonical_digest, check_domain, coerce_input, parse_model, parse_unit, to_si,
                       validate_contract)
from .cost import COMPUTE_KINDS, ComputeMeasure, Cost, CostEstimate, timed
from .design import (DesignPoint, DesignSweep, InitialDesign, SamplingBudget, default_points, evaluate_design,
                     load_design, plan_initial_design, store_design)
from .errors import (ContractError, DesignError, FidelityMismatchError, MalformedDesignError, MalformedRecordError,
                     ReferenceDisagreementError, SamplingBudgetExceededError, ScienceError, UnitMismatchError,
                     UnknownCaseError)
from .record import (RUN_SCHEMA_VERSION, Agreement, GivenInput, OutputValue, ReferenceCheck, SimulationRun,
                     check_reference, load_run, provenance, run_experiment)
from .registry import REGISTRY, Evaluation, ExperimentCase, case, cases as list_cases, register
from .sampling import (MAX_POINTS, SAMPLERS, SPACE_FILLING_SAMPLERS, Design, SpaceFillingMetrics, adaptive,
                       adaptive_pool_size, latin_hypercube, stratified, space_filling_metrics, l2_discrepancy,
                       min_distance, sobol, uniform, validate_sampler)

__all__ = ["Agreement", "COMPUTE_KINDS", "ComputeMeasure", "ContractError", "Cost", "CostEstimate", "Design",
           "MAX_POINTS",
           "DesignError", "DesignPoint", "DesignSweep", "Evaluation", "ExperimentCase", "FidelityMismatchError",
           "GivenInput", "IOField", "InitialDesign", "MalformedDesignError", "MalformedRecordError",
           "MODEL_SCHEMA_VERSION", "OutputValue", "REGISTRY", "ReferenceCheck", "ReferenceDisagreementError",
           "ReferenceSolution", "RUN_SCHEMA_VERSION", "SamplingBudget", "SamplingBudgetExceededError", "ScienceError",
           "SAMPLERS", "SPACE_FILLING_SAMPLERS", "SimulationModel", "SimulationRun", "SpaceFillingMetrics",
           "Tolerance", "UnitMismatchError", "UnknownCaseError", "adaptive", "adaptive_pool_size", "canonical_digest",
           "case", "check_domain", "check_reference",
           "coerce_input", "default_points", "evaluate_design", "l2_discrepancy", "latin_hypercube", "list_cases",
           "load_design", "load_run", "min_distance", "parse_model", "parse_unit", "plan_initial_design", "provenance",
           "register", "run_experiment", "sobol", "space_filling_metrics", "store_design", "stratified", "timed",
           "to_si", "uniform", "validate_contract", "validate_sampler"]
