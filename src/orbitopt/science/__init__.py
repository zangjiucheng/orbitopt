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
from .errors import (ContractError, FidelityMismatchError, MalformedRecordError, ReferenceDisagreementError,
                     ScienceError, UnitMismatchError, UnknownCaseError)
from .record import (RUN_SCHEMA_VERSION, Agreement, GivenInput, OutputValue, ReferenceCheck, SimulationRun,
                     check_reference, load_run, run_experiment)
from .registry import REGISTRY, Evaluation, ExperimentCase, case, cases as list_cases, register

__all__ = ["Agreement", "COMPUTE_KINDS", "ContractError", "ComputeMeasure",
           "Cost", "CostEstimate", "Evaluation", "ExperimentCase", "FidelityMismatchError", "GivenInput",
           "IOField", "MalformedRecordError", "MODEL_SCHEMA_VERSION", "OutputValue", "REGISTRY", "ReferenceCheck",
           "ReferenceDisagreementError", "ReferenceSolution", "RUN_SCHEMA_VERSION", "ScienceError",
           "SimulationModel", "SimulationRun", "Tolerance", "UnitMismatchError", "UnknownCaseError",
           "canonical_digest", "case", "list_cases", "check_domain", "check_reference", "coerce_input", "load_run",
           "parse_model", "parse_unit", "register", "run_experiment", "timed", "to_si", "validate_contract"]
