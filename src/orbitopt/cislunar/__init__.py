"""E18 integrated cislunar scientific analysis: the frozen reference case."""

from __future__ import annotations

import importlib
from typing import Any

# The reference-case module is cheap (stdlib + jsonschema + astro), so it is
# imported eagerly. Execution and verification are lazy (PEP 562):
# orbitopt.cislunar.execution pulls orbitopt.science.design, a ~50 s import,
# so importing this package -- e.g. for the E18-05 verifier, which only needs
# reference_case + its own module -- must not pay for it until an execution
# or verification name is actually requested.
from orbitopt.cislunar.reference_case import (
    REFERENCE_CASE_FILE,
    REFERENCE_CASE_ID,
    CislunarReferenceCase,
    CislunarReferenceError,
    InvalidFrameError,
    OutOfCoverageError,
    load_reference_case,
    reference_case,
)

_LAZY = {
    "EXECUTOR_TOOLS": "orbitopt.cislunar.execution",
    "ExecutionConfig": "orbitopt.cislunar.execution",
    "ExecutionError": "orbitopt.cislunar.execution",
    "ExecutionReport": "orbitopt.cislunar.execution",
    "build_candidate_problem": "orbitopt.cislunar.execution",
    "build_default_plan": "orbitopt.cislunar.execution",
    "run_execution": "orbitopt.cislunar.execution",
    "validate_plan_for_execution": "orbitopt.cislunar.execution",
    "write_execution_report": "orbitopt.cislunar.execution",
    "VerificationConfig": "orbitopt.cislunar.verification",
    "VerificationError": "orbitopt.cislunar.verification",
    "VerificationReport": "orbitopt.cislunar.verification",
    "replay_verification": "orbitopt.cislunar.verification",
    "verify_execution": "orbitopt.cislunar.verification",
    "verify_observables": "orbitopt.cislunar.verification",
    "write_verification_report": "orbitopt.cislunar.verification",
    "ComparisonConfig": "orbitopt.cislunar.comparison",
    "ComparisonError": "orbitopt.cislunar.comparison",
    "ComparisonReport": "orbitopt.cislunar.comparison",
    "compare_candidates": "orbitopt.cislunar.comparison",
    "qualify_arm": "orbitopt.cislunar.comparison",
    "write_comparison_report": "orbitopt.cislunar.comparison",
}

__all__ = [
    "REFERENCE_CASE_FILE", "REFERENCE_CASE_ID", "CislunarReferenceCase",
    "CislunarReferenceError", "InvalidFrameError", "OutOfCoverageError",
    "load_reference_case", "reference_case",
    *_LAZY,
]


def __getattr__(name: str) -> Any:
    try:
        module = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value  # cache: second access is a plain dict hit
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY))
