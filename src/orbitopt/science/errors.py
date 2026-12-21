"""The exceptions the science package raises, one concept each (E15-01, E15-02).

Kept apart from the modules that use them so the contract and the cost
measures can both validate against the same types without importing each
other. ``orbitopt.science`` re-exports every name from here.
"""

from __future__ import annotations

from typing import Sequence


def _problem_tail(problems: Sequence[str]) -> str:
    """``: p1; p2 (+N more)``: the first five problems and a count of the rest."""
    if not problems:
        return ""
    return ": " + "; ".join(problems[:5]) + (f" (+{len(problems) - 5} more)" if len(problems) > 5 else "")


class ScienceError(Exception):
    """Base of every error the science package raises. Callers branch on the subclass, never on the message."""


class ContractError(ScienceError, ValueError):
    """A contract does not hold together: a malformed model, an evaluator that broke its promise.

    ``problems`` lists what validation found, one line each.
    """

    def __init__(self, message: str, problems: Sequence[str] = ()):
        super().__init__(message + _problem_tail(problems))
        self.problems = tuple(problems)


class UnitMismatchError(ScienceError, ValueError):
    """A value carries a unit whose dimensions the contract's field does not accept."""


class FidelityMismatchError(ScienceError, ValueError):
    """A fidelity the contract does not declare, or one it does not allow against the reference."""


class UnknownCaseError(ScienceError, LookupError):
    """No registered case has this model id."""


class MalformedRecordError(ScienceError, ValueError):
    """A run record does not match ``scientific-run-1.0.json``."""


class ReferenceDisagreementError(ScienceError):
    """A reference recomputed from its method disagrees with the contract, or a record is not at its inputs."""


class SurrogateError(ScienceError, ValueError):
    """A surrogate-model object is inconsistent: a degenerate window, a prediction of the wrong shape.

    The surrogate subpackage's own value error; the registry's lookup failure is
    ``UnknownSurrogateError`` and a fit that cannot converge is
    ``SurrogateFitError``.
    """


class UnknownSurrogateError(SurrogateError, LookupError):
    """No registered surrogate model has this name."""


class SurrogateFitError(SurrogateError):
    """A surrogate could not be fitted to the data given: degenerate design, no converged hyperparameters."""


class PhysicsFeatureError(ScienceError, ValueError):
    """A physics feature, a response transform or a constraint is inconsistent: a missing rationale, a feature
    that is not finite over the window it was registered over, a comparison that is not paired.

    The feature subpackage's own value error; the lookup failure is
    ``UnknownFeatureSetError``.
    """


class UnknownFeatureSetError(PhysicsFeatureError, LookupError):
    """No registered physics feature set covers this contract output."""


class StatsError(ScienceError, ValueError):
    """A grouped statistic is being asked for on data that cannot carry it: labels and differences of
    different lengths, no groups, a replicate count below one."""


class DesignError(ScienceError, ValueError):
    """An initial design cannot be built: an unknown sampler, an unbounded input, a bad point count.

    ``problems`` lists what the check found, one line each, so a caller sees
    every reason at once rather than one per attempt.
    """

    def __init__(self, message: str, problems: Sequence[str] = ()):
        super().__init__(message + _problem_tail(problems))
        self.problems = tuple(problems)


class SamplingBudgetExceededError(ScienceError, ValueError):
    """A design asks for more evaluations than the budget has left.

    The E14C-05 rule in the design's currency: the plan is refused *before*
    any point is generated, and a design is refused *before* a point is
    evaluated, so a budget is never overshot by one.
    """


class MalformedDesignError(ScienceError, ValueError):
    """An initial-design record does not match ``scientific-design-1.0.json``."""


class PromotionError(ScienceError, ValueError):
    """A promotion plan or run is inconsistent: stages not ascending, a budget that cannot buy
    one evaluation at its pinned ceiling, or an evaluator that broke its pinned cost kind/ceiling."""


class QualificationError(ScienceError, ValueError):
    """A qualification threshold, holdout design or out-of-domain probe is inconsistent, or an
    input was rejected as outside the qualified domain before any evaluation ran."""


class InvestigationError(ScienceError, ValueError):
    """A bounded investigation is inconsistent or unapproved: a budget, a preregistered
    stopping rule, an approval binding, a stage set, or an evaluator's reported cost
    does not hold together, so the run is refused before (or as) it breaks a bound."""
