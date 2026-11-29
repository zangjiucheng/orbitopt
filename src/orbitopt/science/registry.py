"""The case registry: a contract, an evaluator and an independent reference kept together (E15-01).

An ``ExperimentCase`` is what gets registered: the ``SimulationModel``
contract, an ``evaluate(inputs_si, fidelity) -> Evaluation`` callable that runs
the model, and a ``compute_reference() -> ReferenceSolution`` callable that
recomputes the contract's reference from its declared method. Registration
validates the contract and re-verifies the reference against the recomputed
one, so a registered case can never carry a reference its own method
disagrees with. ``verify_reference`` is the independent-reproduction entry
point: it recomputes, compares digests, and raises ``ReferenceDisagreementError``
on a drift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

from .contract import ReferenceSolution, SimulationModel
from .cost import ComputeMeasure
from .errors import ContractError, ReferenceDisagreementError

REGISTRY: dict[str, "ExperimentCase"] = {}
"""model_id -> case, populated by ``register`` (case modules do this at import)."""


@dataclass(frozen=True)
class Evaluation:
    """One model evaluation's result: output values in their declared units, and what it spent."""

    outputs: Mapping[str, float]
    compute: ComputeMeasure


Evaluator = Callable[[Mapping[str, float], str], Evaluation]
"""The evaluator protocol: ``(inputs in SI, fidelity) -> Evaluation``; raises ``ContractError`` on misuse."""
ReferenceFactory = Callable[[], ReferenceSolution]
"""Recomputes the contract's reference solution from its declared independent method."""


@dataclass(frozen=True)
class ExperimentCase:
    """One registered scientific experiment: the contract, the model's evaluator, the reference's recompute."""

    contract: SimulationModel
    evaluate: Evaluator
    compute_reference: ReferenceFactory

    def verify_reference(self) -> ReferenceSolution:
        """Recompute the reference and require it to match the contract's; the independent-reproduction check.

        Digests compare at the IR's 12 significant digits, so last-bit noise
        in the recompute does not fail the check; a changed value does.
        """
        recomputed = self.compute_reference()
        if recomputed.digest() != self.contract.reference.digest():
            raise ReferenceDisagreementError(f"{self.contract.model_id}: recomputed reference does not match the "
                                            f"contract's")
        return recomputed


def register(case: ExperimentCase) -> ExperimentCase:
    """Validate ``case`` and add it to the registry; ``ContractError`` on a broken contract or a duplicate id.

    The reference is recomputed here (cheap by contract of a case) so a case
    that registers at all starts from a reference that reproduces.
    """
    problems = case.contract.validate()
    if problems:
        raise ContractError(f"contract {case.contract.model_id} does not hold together", problems)
    case.verify_reference()
    if case.contract.model_id in REGISTRY:
        raise ContractError(f"case {case.contract.model_id} is already registered")
    REGISTRY[case.contract.model_id] = case
    return case


def case(model_id: str) -> ExperimentCase:
    """The registered case with this model id; ``UnknownCaseError`` when there is none."""
    from .errors import UnknownCaseError
    if model_id not in REGISTRY:
        raise UnknownCaseError(f"no scientific case registered with model id {model_id!r}; registered: "
                               f"{', '.join(sorted(REGISTRY)) or '(none)'}")
    return REGISTRY[model_id]


def cases() -> tuple[ExperimentCase, ...]:
    """Every registered case, ordered by model id."""
    return tuple(REGISTRY[k] for k in sorted(REGISTRY))
