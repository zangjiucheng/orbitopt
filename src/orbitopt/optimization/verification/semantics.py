"""What a graded result may be called: the five verification claims (E14C-04).

The guard grades four independent statuses (``solver_converged``,
``constraints_satisfied``, ``independently_verified``, ``optimality_certified``)
but a single ``VERIFIED`` word on top of them read as "globally optimal",
which is never what the evidence said: a run can pass the E14 policy
(agree with an independent check on a feasible point) while
``optimality_certified`` is not assessed, and on a non-convex problem that is
exactly the common case. This module names the claim the statuses actually
support, one of five, strongest first in the ladder below. Agreement — even
between several independent non-convex optimizers — supports
``INDEPENDENT_AGREEMENT`` only; ``GLOBAL_OPTIMALITY_CERTIFIED`` requires
``optimality_certified`` itself passed, which only a validity condition or a
lower-bound proof (or brute-force enumeration) can give.
"""

from __future__ import annotations

from enum import Enum
from typing import Mapping

from .report import Outcome, VerificationReport

_PASSED = Outcome.PASSED.value


class VerificationClaim(str, Enum):
    """The strongest claim the guard's statuses support, weakest first."""

    UNCERTIFIED_BEST = "uncertified_best"
    FEASIBILITY_VERIFIED = "feasibility_verified"
    LOCAL_OPTIMALITY_CHECKED = "local_optimality_checked"
    INDEPENDENT_AGREEMENT = "independent_agreement"
    GLOBAL_OPTIMALITY_CERTIFIED = "global_optimality_certified"

    @property
    def label(self) -> str:
        """The word to show a user, so no surface invents its own."""
        return _LABELS[self]

    @property
    def meaning(self) -> str:
        """One line on what the claim says and what it does not say."""
        return _MEANINGS[self]


_LABELS = {
    VerificationClaim.UNCERTIFIED_BEST: "Uncertified Best Known",
    VerificationClaim.FEASIBILITY_VERIFIED: "Feasibility Verified",
    VerificationClaim.LOCAL_OPTIMALITY_CHECKED: "Local Optimality Checked",
    VerificationClaim.INDEPENDENT_AGREEMENT: "Independent Agreement",
    VerificationClaim.GLOBAL_OPTIMALITY_CERTIFIED: "Global Optimality Certified",
}

_MEANINGS = {
    VerificationClaim.UNCERTIFIED_BEST: "Best point found; the guard did not confirm it is even feasible.",
    VerificationClaim.FEASIBILITY_VERIFIED: "Feasibility re-evaluated from the problem; nothing was checked about "
                                           "optimality.",
    VerificationClaim.LOCAL_OPTIMALITY_CHECKED: "Feasible, and the solver's own convergence test passed; no "
                                                "independent check of the optimum.",
    VerificationClaim.INDEPENDENT_AGREEMENT: "Feasible, and an independent check (reference solution, alternate "
                                             "solver, analytical optimum) agrees; global optimality is NOT claimed.",
    VerificationClaim.GLOBAL_OPTIMALITY_CERTIFIED: "Feasible, with a certificate of global optimality (KKT under "
                                                   "convexity, a lower-bound proof, or enumeration).",
}


def _holds(name: str, statuses: Mapping[str, str], requires: tuple[str, ...]) -> bool:
    return all(statuses.get(status) == _PASSED for status in (name, *requires))


def claims_held(statuses: Mapping[str, str]) -> tuple[VerificationClaim, ...]:
    """Every claim the statuses support, weakest first; the stronger claims subsume the weaker."""
    feasible = statuses.get("constraints_satisfied") == _PASSED
    held = []
    if statuses.get("solver_converged") == _PASSED and feasible:
        held.append(VerificationClaim.LOCAL_OPTIMALITY_CHECKED)
    if statuses.get("independently_verified") == _PASSED and feasible:
        held.append(VerificationClaim.INDEPENDENT_AGREEMENT)
    if statuses.get("optimality_certified") == _PASSED and feasible:
        held.append(VerificationClaim.GLOBAL_OPTIMALITY_CERTIFIED)
    if feasible:
        held.insert(0, VerificationClaim.FEASIBILITY_VERIFIED)
    return tuple(held)


def claim_from_statuses(statuses: Mapping[str, str], *, has_point: bool = True) -> VerificationClaim | None:
    """The one word for a result: strongest claim held, else uncertified best if there is a point, else None.

    ``statuses`` is the guard's per-status outcome values (any mapping keyed by the four status names
    with ``passed``/``failed``/``not_assessed`` values). ``has_point`` says whether a candidate point
    was recorded at all; with none there is no claim to make about a result.
    """
    held = claims_held(statuses)
    if held:
        return held[-1]
    return VerificationClaim.UNCERTIFIED_BEST if has_point else None


def claim_from_report(report: VerificationReport | None) -> VerificationClaim | None:
    """The claim a :class:`~orbitopt.optimization.verification.report.VerificationReport` supports.

    A fatal finding caps the claim at ``UNCERTIFIED_BEST`` whatever the statuses say: a result the
    guard condemns (forged evidence, re-evaluation disagreement, tampering) is not "independently
    agreed" even when one status reads passed.
    """
    if report is None or not report.statuses:
        return None
    if all(status.outcome is Outcome.NOT_ASSESSED for status in report.statuses.values()):
        return None  # a report that graded nothing claims nothing
    if any(finding.code.fatal for finding in report.findings):
        return VerificationClaim.UNCERTIFIED_BEST
    return claim_from_statuses({name: status.outcome.value for name, status in report.statuses.items()})
