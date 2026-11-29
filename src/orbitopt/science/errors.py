"""The exceptions the science package raises, one concept each (E15-01).

Kept apart from the modules that use them so the contract and the cost
measures can both validate against the same types without importing each
other. ``orbitopt.science`` re-exports every name from here.
"""

from __future__ import annotations

from typing import Sequence


class ScienceError(Exception):
    """Base of every error the science package raises. Callers branch on the subclass, never on the message."""


class ContractError(ScienceError, ValueError):
    """A contract does not hold together: a malformed model, an evaluator that broke its promise.

    ``problems`` lists what validation found, one line each.
    """

    def __init__(self, message: str, problems: Sequence[str] = ()):
        tail = "" if not problems else ": " + "; ".join(problems[:5]) + (f" (+{len(problems) - 5} more)"
                                                                         if len(problems) > 5 else "")
        super().__init__(message + tail)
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
