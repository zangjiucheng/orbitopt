"""What a candidate program is asked to solve, and the gate its numbers pass before the trusted scorer sees them."""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Mapping


class Reason(str, Enum):
    """How a run ended. Everything except ``SCORED`` is a rejection."""

    SCORED = "scored"
    NOT_A_VECTOR = "not_a_vector"
    WRONG_LENGTH = "wrong_length"
    NOT_A_NUMBER = "not_a_number"
    NON_FINITE = "non_finite"
    OUT_OF_BOUNDS = "out_of_bounds"
    MESSAGE_TOO_LARGE = "message_too_large"
    MALFORMED_MESSAGE = "malformed_message"
    BUDGET_EXCEEDED = "budget_exceeded"
    CPU_LIMIT = "cpu_limit"
    WALL_LIMIT = "wall_limit"
    MEMORY_LIMIT = "memory_limit"
    DISK_LIMIT = "disk_limit"
    OUTPUT_LIMIT = "output_limit"
    CANDIDATE_ERROR = "candidate_error"
    NO_ANSWER = "no_answer"


class Rejection(Exception):
    def __init__(self, reason: Reason, detail: str):
        super().__init__(f"{reason.value}: {detail}")
        self.reason = reason
        self.detail = detail


@dataclass(frozen=True)
class Score:
    """``objective`` is in SI units and lower is better. ``violations`` maps a constraint name to how far it is
    broken, in SI units. An invalid score says why in ``reason`` and may have no objective."""

    objective: float | None
    valid: bool = True
    reason: str = ""
    violations: Mapping[str, float] | None = None

    def __post_init__(self):
        violations = {str(name): float(amount) for name, amount in (self.violations or {}).items()}
        object.__setattr__(self, "violations", violations)
        if self.objective is not None:
            object.__setattr__(self, "objective", float(self.objective))
        numbers = [*violations.values(), *([] if self.objective is None else [self.objective])]
        if not all(math.isfinite(value) for value in numbers):
            raise ValueError("a score holds finite numbers only; use objective=None when there is no objective")
        if any(amount < 0 for amount in violations.values()):
            raise ValueError("a constraint violation is zero or positive")
        if self.valid and (self.objective is None or self.reason or any(violations.values())):
            raise ValueError("a valid score has an objective, no reason and no broken constraint")
        if not self.valid and not self.reason:
            raise ValueError("an invalid score needs a reason")


@dataclass(frozen=True)
class Problem:
    """``score`` must be pure and trusted. It runs in the parent process and only ever receives a gated vector."""

    id: str
    lower: tuple[float, ...]
    upper: tuple[float, ...]
    budget: int
    score: Callable[[tuple[float, ...]], Score]

    def __post_init__(self):
        object.__setattr__(self, "lower", tuple(float(v) for v in self.lower))
        object.__setattr__(self, "upper", tuple(float(v) for v in self.upper))
        if not self.id:
            raise ValueError("a problem needs an id")
        if not self.lower or len(self.lower) != len(self.upper):
            raise ValueError("lower and upper must have the same, non-zero length")
        if not all(math.isfinite(lo) and math.isfinite(hi) and lo <= hi for lo, hi in zip(self.lower, self.upper)):
            raise ValueError("bounds must be finite with lower <= upper")
        if type(self.budget) is not int or self.budget < 0:
            raise ValueError("budget must be a non-negative int")

    @property
    def dimension(self) -> int:
        return len(self.lower)


def gate(problem: Problem, value: Any) -> tuple[float, ...]:
    """Turn untrusted JSON into a decision vector inside the bounds, or raise :class:`Rejection`."""
    if type(value) is not list:
        raise Rejection(Reason.NOT_A_VECTOR, f"expected a list of numbers, got {type(value).__name__}")
    if len(value) != problem.dimension:
        raise Rejection(Reason.WRONG_LENGTH, f"expected {problem.dimension} numbers, got {len(value)}")
    vector = []
    for i, (item, lo, hi) in enumerate(zip(value, problem.lower, problem.upper)):
        if type(item) not in (int, float):
            raise Rejection(Reason.NOT_A_NUMBER, f"x[{i}] is {type(item).__name__}")
        try:
            number = float(item)
        except OverflowError:
            number = math.inf
        if not math.isfinite(number):
            raise Rejection(Reason.NON_FINITE, f"x[{i}] is not finite")
        if not lo <= number <= hi:
            raise Rejection(Reason.OUT_OF_BOUNDS, f"x[{i}] = {number!r} is outside [{lo!r}, {hi!r}]")
        vector.append(number)
    return tuple(vector)
