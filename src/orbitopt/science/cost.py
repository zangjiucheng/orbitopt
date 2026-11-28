"""Single-evaluation cost as a first-class field of the scientific experiment contract (E15-01).

The hypothesis E15 tests — whether LLM-guided optimization earns its keep
when evaluations are expensive — needs cost per evaluation, not just totals.
Every run record therefore carries a measured ``Cost`` (wall clock from
``time.perf_counter`` plus the compute the model says it spent), and every
contract a ``CostEstimate`` (what one evaluation typically costs, declared up
front so a campaign can budget before it spends).

The compute magnitude is what the model's evaluator reports about its own
work — an arithmetic count (``flop_estimate``), a function evaluation count,
an iteration count or a grid size — never a benchmark: it labels the shape of
the cost, and the wall clock carries the truth of it.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable, Mapping, TypeVar

from .errors import ContractError

COMPUTE_KINDS = ("flop_estimate", "function_evaluations", "iterations", "grid_points")
"""The compute-budget kinds a model may report; the run schema's enum mirrors this tuple."""

T = TypeVar("T")


@dataclass(frozen=True)
class ComputeMeasure:
    """How much compute one evaluation spent: ``kind``, how many, and always dimensionless unit ``"1"``."""

    kind: str
    magnitude: float
    unit: str = "1"

    def __post_init__(self):
        if self.kind not in COMPUTE_KINDS:
            raise ContractError(f"compute kind {self.kind!r} is not one of {COMPUTE_KINDS}")
        if not self.magnitude > 0:
            raise ContractError(f"compute magnitude must be positive, got {self.magnitude!r}")
        if self.unit != "1":
            raise ContractError("a compute measure is a count: its unit must be '1'")

    def to_dict(self) -> dict:
        return {"kind": self.kind, "magnitude": float(self.magnitude), "unit": self.unit}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ComputeMeasure":
        """One schema-valid compute dict."""
        return cls(kind=data["kind"], magnitude=data["magnitude"], unit=data.get("unit", "1"))


@dataclass(frozen=True)
class Cost:
    """The measured cost of one evaluation: wall-clock seconds and what the model says it spent."""

    wall_time_s: float
    compute: ComputeMeasure

    def __post_init__(self):
        if not self.wall_time_s >= 0:
            raise ContractError(f"wall_time_s must be non-negative, got {self.wall_time_s!r}")

    def to_dict(self) -> dict:
        return {"wall_time_s": self.wall_time_s, "compute": self.compute.to_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Cost":
        """One schema-valid cost dict."""
        return cls(wall_time_s=data["wall_time_s"], compute=ComputeMeasure.from_dict(data["compute"]))


@dataclass(frozen=True)
class CostEstimate:
    """What one evaluation of a model typically costs, declared in the contract."""

    typical_wall_s: float
    typical_compute: ComputeMeasure

    def to_dict(self) -> dict:
        return {"typical_wall_s": self.typical_wall_s, "typical_compute": self.typical_compute.to_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CostEstimate":
        """One schema-valid cost-estimate dict."""
        return cls(typical_wall_s=data["typical_wall_s"], typical_compute=ComputeMeasure.from_dict(
            data["typical_compute"]))


def timed(action: Callable[[], T]) -> tuple[T, float]:
    """``(action(), elapsed_wall_s)``: ``action`` timed with ``perf_counter``; exceptions propagate unmeasured."""
    start = perf_counter()
    result = action()
    return result, perf_counter() - start
