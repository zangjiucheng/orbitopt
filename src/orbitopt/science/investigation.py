"""Compose a bounded scientific investigation (E30-01).

E15 selects experiments one campaign at a time and E28 qualifies fidelity
stages on holdouts; neither composes qualified stages into one investigation
whose spending a user approved in advance and whose stopping rules were
written before the first evaluation. This module is that composition, and
nothing else: no surrogate, no acquisition function, no model of the world.
A stage proposes candidates and evaluates them; this module decides, under
a frozen plan, which candidate is bought, books what it actually cost, and
stops for a preregistered reason.

The bounds are structural, not advisory:

* :class:`EvaluationBudget` is the user-approved spend: a compute limit in
  one declared kind, a maximum evaluation count, and an optional wall-clock
  cap. A candidate whose *estimated* cost does not fit the remaining budget
  is not bought; an evaluator that reports an actual cost in another kind or
  over the remaining budget breaks its promise and the run is refused.
* :class:`PreregisteredStoppingRules` are frozen at preregistration. The
  runner accepts only an :class:`ApprovedInvestigation` whose approval is
  bound to the plan's digest, so editing the budget, the rules, or the stage
  set after approval makes the approval stale and the run is refused.
* Every selection is recorded, including evaluations that raised: a failed
  experiment is a selection with ``status="failed"``, never a dropped row.
* The stop is a :class:`StopRecord` naming the reason that fired and the
  measurements that tripped it, against the digests of the plan, budget and
  rules it ran under.

Stop precedence is fixed so two rules firing on the same step have one
answer: hard budget caps first (checked before a purchase), then
``target_reached``, ``uncertainty_below_threshold``, ``convergence``,
``max_steps_reached``, and ``max_consecutive_failures``. Convergence is
checked only after a successful evaluation, on the improvement of the
incumbent (the lowest value seen) against ``tolerance * scale``; the scale
is the rule's own when given, else the population standard deviation of the
successful values so far (``1.0`` until two values exist).
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Protocol, Sequence, runtime_checkable

from orbitopt.optimization import canonical_digest

from .cost import COMPUTE_KINDS, ComputeMeasure
from .errors import InvestigationError

__all__ = ["ApprovedInvestigation", "CandidateExperiment", "CallableStage", "EvaluationBudget",
           "ExperimentOutcome", "InvestigationApproval", "InvestigationPlan", "InvestigationRecord",
           "InvestigationStage", "InvestigationState", "PreregisteredStoppingRules", "SelectedExperiment",
           "StopRecord", "StoppingRule", "STOP_BUDGET_EXHAUSTED", "STOP_CONVERGED", "STOP_EVALUATION_BUDGET",
           "STOP_MAX_FAILURES", "STOP_MAX_STEPS", "STOP_NO_CANDIDATES", "STOP_REASONS", "STOP_TARGET",
           "STOP_UNCERTAINTY", "STOP_WALL_BUDGET", "approve_investigation", "preregister_stopping_rules",
           "run_investigation", "verify_approval"]

INVESTIGATION_FORMAT = "scientific-investigation-1.0"
INVESTIGATION_SCHEMA_VERSION = 1

STOP_BUDGET_EXHAUSTED = "budget_exhausted"
STOP_EVALUATION_BUDGET = "evaluation_budget_exhausted"
STOP_WALL_BUDGET = "wall_budget_exhausted"
STOP_TARGET = "target_reached"
STOP_UNCERTAINTY = "uncertainty_below_threshold"
STOP_CONVERGED = "converged"
STOP_MAX_STEPS = "max_steps_reached"
STOP_MAX_FAILURES = "max_consecutive_failures"
STOP_NO_CANDIDATES = "no_candidates"
STOP_REASONS = (STOP_BUDGET_EXHAUSTED, STOP_EVALUATION_BUDGET, STOP_WALL_BUDGET, STOP_TARGET,
                STOP_UNCERTAINTY, STOP_CONVERGED, STOP_MAX_STEPS, STOP_MAX_FAILURES, STOP_NO_CANDIDATES)

_RULE_KINDS = ("convergence", "uncertainty_below_threshold", "target_reached", "max_steps",
               "max_consecutive_failures")


def _finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise InvestigationError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise InvestigationError(f"{name} must be an integer >= 1, got {value!r}")
    return int(value)


def _name(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvestigationError(f"{name} must be a non-empty string, got {value!r}")
    return value


# ------------------------------------------------------------------ the approved budget

@dataclass(frozen=True)
class EvaluationBudget:
    """User-approved spend: one compute kind, an evaluation count, an optional wall cap.

    ``limit`` is in ``compute_kind`` units (flops, function evaluations,
    iterations or grid points, as :class:`ComputeMeasure` reports them).
    """

    compute_kind: str
    limit: float
    max_evaluations: int
    max_wall_s: float | None = None

    def __post_init__(self):
        if self.compute_kind not in COMPUTE_KINDS:
            raise InvestigationError(f"compute kind {self.compute_kind!r} is not one of {COMPUTE_KINDS}")
        if not _finite("limit", self.limit) > 0:
            raise InvestigationError(f"budget limit must be positive, got {self.limit!r}")
        _positive_int("max_evaluations", self.max_evaluations)
        if self.max_wall_s is not None and not _finite("max_wall_s", self.max_wall_s) > 0:
            raise InvestigationError(f"max_wall_s must be positive when given, got {self.max_wall_s!r}")

    def remaining_compute(self, spent: float) -> float:
        """Compute left after ``spent`` has been booked."""
        return float(self.limit) - float(spent)

    def can_afford(self, estimate: ComputeMeasure, *, evaluations_used: int, spent_compute: float,
                   spent_wall_s: float, estimated_wall_s: float | None = None) -> bool:
        """Whether buying at ``estimate`` fits every cap, before it is bought."""
        if estimate.kind != self.compute_kind:
            return False
        if estimate.magnitude > self.remaining_compute(spent_compute) + 1e-12:
            return False
        if evaluations_used >= self.max_evaluations:
            return False
        if self.max_wall_s is not None and estimated_wall_s is not None:
            if spent_wall_s + estimated_wall_s > self.max_wall_s + 1e-12:
                return False
        return True

    def to_dict(self) -> dict:
        return {"compute_kind": self.compute_kind, "limit": float(self.limit),
                "max_evaluations": int(self.max_evaluations),
                "max_wall_s": None if self.max_wall_s is None else float(self.max_wall_s)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvaluationBudget":
        return cls(compute_kind=data["compute_kind"], limit=data["limit"],
                   max_evaluations=data["max_evaluations"], max_wall_s=data.get("max_wall_s"))

    def digest(self) -> str:
        """SHA-256 of the canonical budget dict: the identity an approval binds to."""
        return canonical_digest(self.to_dict())


# ------------------------------------------------------------------ preregistered stopping rules

@dataclass(frozen=True)
class StoppingRule:
    """One preregistered stop criterion, written before the first evaluation.

    ``convergence`` needs ``tolerance`` (fraction of ``scale``) and
    ``patience`` (consecutive successful evaluations without a larger
    incumbent improvement). ``uncertainty_below_threshold`` needs an absolute
    ``threshold`` on the outcome's uncertainty. ``target_reached`` needs a
    ``target`` incumbent value. ``max_steps`` and ``max_consecutive_failures``
    need ``threshold`` as a count. Fields a kind does not use must be absent.
    """

    kind: str
    threshold: float | None = None
    tolerance: float | None = None
    patience: int | None = None
    target: float | None = None
    scale: float | None = None

    def __post_init__(self):
        if self.kind not in _RULE_KINDS:
            raise InvestigationError(f"stopping rule kind {self.kind!r} is not one of {_RULE_KINDS}")
        if self.kind == "convergence":
            if self.threshold is not None or self.target is not None:
                raise InvestigationError("a convergence rule takes tolerance/patience/scale, not threshold/target")
            if self.tolerance is None or not 0.0 < _finite("tolerance", self.tolerance) <= 1.0:
                raise InvestigationError(f"convergence tolerance must be in (0, 1], got {self.tolerance!r}")
            if self.patience is None:
                raise InvestigationError("a convergence rule needs patience")
            _positive_int("patience", self.patience)
        elif self.kind == "uncertainty_below_threshold":
            if self.threshold is None or not _finite("threshold", self.threshold) > 0:
                raise InvestigationError("an uncertainty rule needs a positive threshold")
            if any(v is not None for v in (self.tolerance, self.patience, self.target, self.scale)):
                raise InvestigationError("an uncertainty rule takes only threshold")
        elif self.kind == "target_reached":
            if self.target is None:
                raise InvestigationError("a target rule needs a target value")
            _finite("target", self.target)
            if any(v is not None for v in (self.threshold, self.tolerance, self.patience, self.scale)):
                raise InvestigationError("a target rule takes only target")
        else:  # max_steps / max_consecutive_failures: threshold is a count
            if self.threshold is None or isinstance(self.threshold, bool) \
                    or _finite("threshold", self.threshold) != int(self.threshold) or self.threshold < 1:
                raise InvestigationError(f"a {self.kind} rule needs a positive integer threshold, "
                                         f"got {self.threshold!r}")
            if any(v is not None for v in (self.tolerance, self.patience, self.target, self.scale)):
                raise InvestigationError(f"a {self.kind} rule takes only threshold")
        if self.scale is not None and not _finite("scale", self.scale) > 0:
            raise InvestigationError(f"scale must be positive when given, got {self.scale!r}")

    def to_dict(self) -> dict:
        return {"kind": self.kind,
                "threshold": None if self.threshold is None else float(self.threshold),
                "tolerance": None if self.tolerance is None else float(self.tolerance),
                "patience": None if self.patience is None else int(self.patience),
                "target": None if self.target is None else float(self.target),
                "scale": None if self.scale is None else float(self.scale)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StoppingRule":
        return cls(kind=data["kind"], threshold=data.get("threshold"), tolerance=data.get("tolerance"),
                   patience=data.get("patience"), target=data.get("target"), scale=data.get("scale"))


@dataclass(frozen=True)
class PreregisteredStoppingRules:
    """A frozen set of stopping rules: at least one, at most one per kind."""

    rules: tuple[StoppingRule, ...]

    def __post_init__(self):
        if not self.rules:
            raise InvestigationError("preregistered stopping rules must contain at least one rule")
        kinds = [rule.kind for rule in self.rules]
        if len(set(kinds)) != len(kinds):
            raise InvestigationError(f"duplicate stopping rule kinds: {kinds!r}")

    def by_kind(self, kind: str) -> StoppingRule | None:
        """The rule of ``kind``, or ``None`` when it was not preregistered."""
        for rule in self.rules:
            if rule.kind == kind:
                return rule
        return None

    def to_dict(self) -> dict:
        return {"rules": [rule.to_dict() for rule in self.rules]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PreregisteredStoppingRules":
        return cls(rules=tuple(StoppingRule.from_dict(item) for item in data["rules"]))

    def digest(self) -> str:
        """SHA-256 of the canonical rules dict: preregistration identity, frozen at construction."""
        return canonical_digest(self.to_dict())


def preregister_stopping_rules(*rules: StoppingRule) -> PreregisteredStoppingRules:
    """Freeze ``rules`` as the preregistered set a run answers to."""
    return PreregisteredStoppingRules(rules=tuple(rules))


# ------------------------------------------------------------------ plan and approval

@dataclass(frozen=True)
class InvestigationPlan:
    """What an investigation is: objective, approved budget, preregistered rules, stage order."""

    name: str
    objective: str
    budget: EvaluationBudget
    rules: PreregisteredStoppingRules
    stage_names: tuple[str, ...]

    def __post_init__(self):
        _name("name", self.name)
        _name("objective", self.objective)
        if not self.stage_names or len(set(self.stage_names)) != len(self.stage_names):
            raise InvestigationError(f"stage_names must be non-empty and unique, got {self.stage_names!r}")
        for stage in self.stage_names:
            _name("stage name", stage)

    def to_dict(self) -> dict:
        return {"name": self.name, "objective": self.objective, "budget": self.budget.to_dict(),
                "rules": self.rules.to_dict(), "stage_names": list(self.stage_names)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InvestigationPlan":
        return cls(name=data["name"], objective=data["objective"],
                   budget=EvaluationBudget.from_dict(data["budget"]),
                   rules=PreregisteredStoppingRules.from_dict(data["rules"]),
                   stage_names=tuple(data["stage_names"]))

    def digest(self) -> str:
        """SHA-256 of the canonical plan dict: what an approval binds to."""
        return canonical_digest(self.to_dict())


@dataclass(frozen=True)
class InvestigationApproval:
    """Approval bound to one plan digest, like the mission-plan approval (E18-04)."""

    approver: str
    approved_at: str
    plan_digest: str
    expires_at: str | None = None
    note: str = ""

    def __post_init__(self):
        _name("approver", self.approver)
        _name("approved_at", self.approved_at)
        _name("plan_digest", self.plan_digest)
        if self.expires_at is not None and not isinstance(self.expires_at, str):
            raise InvestigationError("expires_at must be a string timestamp when given")


@dataclass(frozen=True)
class ApprovedInvestigation:
    """A plan carrying its digest-bound approval. The only thing the runner accepts."""

    plan: InvestigationPlan
    approval: InvestigationApproval


def approve_investigation(plan: InvestigationPlan, approver: str, approved_at: str, *,
                          expires_at: str | None = None, note: str = "") -> ApprovedInvestigation:
    """Approve ``plan`` for its current digest; any later edit to the plan stales this approval."""
    return ApprovedInvestigation(plan=plan, approval=InvestigationApproval(
        approver=approver, approved_at=approved_at, plan_digest=plan.digest(),
        expires_at=expires_at, note=note))


def verify_approval(approved: ApprovedInvestigation, *, now: str | None = None) -> None:
    """Refuse a run whose approval does not bind the plan it carries (or has expired).

    ISO-8601 timestamps compare lexicographically, which is the only ordering
    this check needs; pass ``now`` to enforce expiry, omit it for the digest
    check alone.
    """
    if approved.approval.plan_digest != approved.plan.digest():
        raise InvestigationError("approval does not bind this plan: the plan changed after approval "
                                 f"(approval for {approved.approval.plan_digest!r}, plan is "
                                 f"{approved.plan.digest()!r})")
    if now is not None and approved.approval.expires_at is not None and now >= approved.approval.expires_at:
        raise InvestigationError(f"approval expired at {approved.approval.expires_at!r} (now {now!r})")


# ------------------------------------------------------------------ stages, candidates, outcomes

@dataclass(frozen=True)
class InvestigationState:
    """What a proposer may see before a step: spend and incumbent so far, never the future."""

    step: int
    evaluations: int
    failures: int
    spent_compute: float
    spent_wall_s: float
    incumbent: float | None
    values: tuple[float, ...] = ()


@dataclass(frozen=True)
class CandidateExperiment:
    """A proposed experiment: where, at which fidelity, how attractive, what it is reserved for."""

    candidate_id: str
    stage: str
    inputs: tuple[float, ...]
    fidelity: str
    score: float
    estimated_cost: ComputeMeasure
    estimated_wall_s: float | None = None

    def __post_init__(self):
        _name("candidate_id", self.candidate_id)
        _name("stage", self.stage)
        _name("fidelity", self.fidelity)
        _finite("score", self.score)
        for value in self.inputs:
            _finite("input", value)
        if self.estimated_wall_s is not None and not _finite("estimated_wall_s", self.estimated_wall_s) >= 0:
            raise InvestigationError(f"estimated_wall_s must be non-negative when given, "
                                     f"got {self.estimated_wall_s!r}")


@dataclass(frozen=True)
class ExperimentOutcome:
    """One evaluated experiment: value (minimised), actual cost, wall time, optional uncertainty."""

    value: float
    cost: ComputeMeasure
    wall_s: float
    uncertainty: float | None = None
    detail: str = ""

    def __post_init__(self):
        _finite("value", self.value)
        if not _finite("wall_s", self.wall_s) >= 0:
            raise InvestigationError(f"wall_s must be non-negative, got {self.wall_s!r}")
        if self.uncertainty is not None and not _finite("uncertainty", self.uncertainty) >= 0:
            raise InvestigationError(f"uncertainty must be non-negative when given, got {self.uncertainty!r}")


@runtime_checkable
class InvestigationStage(Protocol):
    """A qualified stage: proposes candidates for a state and evaluates one.

    ``qualified`` is the E27/E28 gate: an unqualified stage is refused before
    any evaluation runs, never silently skipped.
    """

    name: str
    qualified: bool

    def propose(self, state: InvestigationState) -> Sequence[CandidateExperiment]: ...

    def evaluate(self, candidate: CandidateExperiment) -> ExperimentOutcome: ...


@dataclass
class CallableStage:
    """An :class:`InvestigationStage` from two callables, for adapters and tests."""

    name: str
    qualified: bool
    proposer: Callable[[InvestigationState], Sequence[CandidateExperiment]]
    evaluator: Callable[[CandidateExperiment], ExperimentOutcome]

    def propose(self, state: InvestigationState) -> Sequence[CandidateExperiment]:
        return self.proposer(state)

    def evaluate(self, candidate: CandidateExperiment) -> ExperimentOutcome:
        return self.evaluator(candidate)


# ------------------------------------------------------------------ records

@dataclass(frozen=True)
class SelectedExperiment:
    """One selected experiment and its outcome; failures stay in the record as ``failed``."""

    step: int
    stage: str
    candidate_id: str
    inputs: tuple[float, ...]
    fidelity: str
    score: float
    estimated_cost: ComputeMeasure
    status: str  # "evaluated" | "failed"
    value: float | None = None
    actual_cost: ComputeMeasure | None = None
    wall_s: float | None = None
    uncertainty: float | None = None
    error: str | None = None
    spent_after: float = 0.0
    incumbent_after: float | None = None
    rationale: str = ""

    def __post_init__(self):
        if self.status not in ("evaluated", "failed"):
            raise InvestigationError(f"selection status must be 'evaluated' or 'failed', got {self.status!r}")
        if self.status == "failed" and not self.error:
            raise InvestigationError("a failed selection needs the error that failed it")

    def to_dict(self) -> dict:
        return {"step": int(self.step), "stage": self.stage, "candidate_id": self.candidate_id,
                "inputs": [float(v) for v in self.inputs], "fidelity": self.fidelity,
                "score": float(self.score), "estimated_cost": self.estimated_cost.to_dict(),
                "status": self.status, "value": None if self.value is None else float(self.value),
                "actual_cost": None if self.actual_cost is None else self.actual_cost.to_dict(),
                "wall_s": None if self.wall_s is None else float(self.wall_s),
                "uncertainty": None if self.uncertainty is None else float(self.uncertainty),
                "error": self.error, "spent_after": float(self.spent_after),
                "incumbent_after": None if self.incumbent_after is None else float(self.incumbent_after),
                "rationale": self.rationale}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SelectedExperiment":
        return cls(step=data["step"], stage=data["stage"], candidate_id=data["candidate_id"],
                   inputs=tuple(float(v) for v in data["inputs"]), fidelity=data["fidelity"],
                   score=data["score"], estimated_cost=ComputeMeasure.from_dict(data["estimated_cost"]),
                   status=data["status"], value=data.get("value"),
                   actual_cost=None if data.get("actual_cost") is None
                   else ComputeMeasure.from_dict(data["actual_cost"]),
                   wall_s=data.get("wall_s"), uncertainty=data.get("uncertainty"),
                   error=data.get("error"), spent_after=data.get("spent_after", 0.0),
                   incumbent_after=data.get("incumbent_after"), rationale=data.get("rationale", ""))


@dataclass(frozen=True)
class StopRecord:
    """Why the run stopped, at which step, and the measurements that tripped it."""

    reason: str
    step: int
    measurements: Mapping[str, float] = field(default_factory=dict)
    rules_digest: str = ""
    plan_digest: str = ""
    budget_digest: str = ""

    def __post_init__(self):
        if self.reason not in STOP_REASONS:
            raise InvestigationError(f"stop reason {self.reason!r} is not one of {STOP_REASONS}")

    def to_dict(self) -> dict:
        return {"reason": self.reason, "step": int(self.step),
                "measurements": {k: float(v) for k, v in self.measurements.items()},
                "rules_digest": self.rules_digest, "plan_digest": self.plan_digest,
                "budget_digest": self.budget_digest}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StopRecord":
        return cls(reason=data["reason"], step=data["step"],
                   measurements=dict(data.get("measurements", {})),
                   rules_digest=data.get("rules_digest", ""), plan_digest=data.get("plan_digest", ""),
                   budget_digest=data.get("budget_digest", ""))


@dataclass(frozen=True)
class InvestigationRecord:
    """A finished investigation: approval, frozen plan, every selection, and the stop."""

    plan_digest: str
    approval: InvestigationApproval
    budget: EvaluationBudget
    rules: PreregisteredStoppingRules
    stage_names: tuple[str, ...]
    selections: tuple[SelectedExperiment, ...]
    stop: StopRecord
    incumbent: float | None
    spent_compute: float
    spent_wall_s: float
    objective: str = ""

    @property
    def evaluations(self) -> int:
        """Successful evaluations booked."""
        return sum(1 for selection in self.selections if selection.status == "evaluated")

    @property
    def failures(self) -> int:
        """Failed evaluations, preserved in ``selections``."""
        return sum(1 for selection in self.selections if selection.status == "failed")

    def to_dict(self) -> dict:
        return {"format": INVESTIGATION_FORMAT, "schema_version": INVESTIGATION_SCHEMA_VERSION,
                "plan_digest": self.plan_digest,
                "approval": {"approver": self.approval.approver, "approved_at": self.approval.approved_at,
                             "plan_digest": self.approval.plan_digest,
                             "expires_at": self.approval.expires_at, "note": self.approval.note},
                "objective": self.objective, "budget": self.budget.to_dict(),
                "rules": self.rules.to_dict(), "stage_names": list(self.stage_names),
                "selections": [selection.to_dict() for selection in self.selections],
                "stop": self.stop.to_dict(), "incumbent": self.incumbent,
                "spent_compute": float(self.spent_compute), "spent_wall_s": float(self.spent_wall_s)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InvestigationRecord":
        if data.get("format") != INVESTIGATION_FORMAT:
            raise InvestigationError(f"not an {INVESTIGATION_FORMAT} record, got format {data.get('format')!r}")
        if data.get("schema_version") != INVESTIGATION_SCHEMA_VERSION:
            raise InvestigationError(f"unsupported investigation schema version {data.get('schema_version')!r}")
        approval = data["approval"]
        return cls(plan_digest=data["plan_digest"],
                   approval=InvestigationApproval(approver=approval["approver"],
                                                  approved_at=approval["approved_at"],
                                                  plan_digest=approval["plan_digest"],
                                                  expires_at=approval.get("expires_at"),
                                                  note=approval.get("note", "")),
                   budget=EvaluationBudget.from_dict(data["budget"]),
                   rules=PreregisteredStoppingRules.from_dict(data["rules"]),
                   stage_names=tuple(data["stage_names"]),
                   selections=tuple(SelectedExperiment.from_dict(item) for item in data["selections"]),
                   stop=StopRecord.from_dict(data["stop"]), incumbent=data.get("incumbent"),
                   spent_compute=float(data["spent_compute"]), spent_wall_s=float(data["spent_wall_s"]),
                   objective=data.get("objective", ""))

    def digest(self) -> str:
        """SHA-256 of the canonical record dict: the identity of this run."""
        return canonical_digest(self.to_dict())

    def markdown(self) -> str:
        """The selection log and stop verdict as markdown."""
        lines = [f"### Investigation — `{self.plan_digest[:12]}…`, objective `{self.objective}`", "",
                 f"Approved by {self.approval.approver} at {self.approval.approved_at}; "
                 f"budget {self.budget.limit:.6g} {self.budget.compute_kind}, "
                 f"max {self.budget.max_evaluations} evaluations; spent {self.spent_compute:.6g} "
                 f"compute, {self.spent_wall_s:.6g} s wall.", "",
                 "| step | stage | candidate | fidelity | score | status | value | spent after |",
                 "|---|---|---|---|---|---|---|---|"]
        for selection in self.selections:
            value = "" if selection.value is None else f"{selection.value:.6g}"
            lines.append(f"| {selection.step} | {selection.stage} | {selection.candidate_id} | "
                         f"{selection.fidelity} | {selection.score:.6g} | {selection.status} | {value} | "
                         f"{selection.spent_after:.6g} |")
        lines += ["", f"Stopped: **{self.stop.reason}** at step {self.stop.step} "
                      f"({', '.join(f'{k} {v:.6g}' for k, v in sorted(self.stop.measurements.items()))}); "
                      f"incumbent {'' if self.incumbent is None else f'{self.incumbent:.6g}'}; "
                      f"{self.evaluations} evaluations, {self.failures} failures."]
        return "\n".join(lines)


# ------------------------------------------------------------------ the composer

def _scale_for(rules: PreregisteredStoppingRules, values: Sequence[float]) -> float:
    """Convergence scale: the rule's own, else the spread of successful values so far."""
    rule = rules.by_kind("convergence")
    if rule is not None and rule.scale is not None:
        return float(rule.scale)
    if len(values) >= 2:
        spread = statistics.pstdev(values)
        if spread > 0:
            return spread
    return 1.0


def run_investigation(approved: ApprovedInvestigation, stages: Sequence[InvestigationStage], *,
                      now: str | None = None) -> InvestigationRecord:
    """Run the approved plan over qualified ``stages``, recording every selection and the stop.

    Refuses before any evaluation: an approval that does not bind the plan,
    a stage set that is not exactly the plan's (in any order), or an
    unqualified stage. Then buys, in plan order, the highest-scoring
    affordable candidate each step, books its actual cost against the
    approved budget, and stops for the first preregistered reason that fires
    in the precedence documented at module level.
    """
    verify_approval(approved, now=now)
    plan = approved.plan
    by_name: dict[str, InvestigationStage] = {}
    for stage in stages:
        if stage.name in by_name:
            raise InvestigationError(f"duplicate stage {stage.name!r}")
        by_name[stage.name] = stage
    if set(by_name) != set(plan.stage_names):
        raise InvestigationError(f"stages {sorted(by_name)!r} do not match the plan's "
                                 f"{sorted(plan.stage_names)!r}")
    for name in plan.stage_names:
        if not by_name[name].qualified:
            raise InvestigationError(f"stage {name!r} is not qualified; refusing before any evaluation")
    ordered = [by_name[name] for name in plan.stage_names]

    def stop(reason: str, step: int, measurements: Mapping[str, float]) -> StopRecord:
        return StopRecord(reason=reason, step=int(step),
                          measurements={k: float(v) for k, v in measurements.items()},
                          rules_digest=plan.rules.digest(), plan_digest=plan.digest(),
                          budget_digest=plan.budget.digest())

    selections: list[SelectedExperiment] = []
    values: list[float] = []
    spent_compute = 0.0
    spent_wall_s = 0.0
    incumbent: float | None = None
    stalled = 0
    consecutive_failures = 0
    step = 0

    while True:
        if len(values) + sum(1 for s in selections if s.status == "failed") >= plan.budget.max_evaluations:
            return _finish(plan, approved, selections, stop(STOP_EVALUATION_BUDGET, step, {
                "evaluations": float(len(selections)), "max_evaluations": float(plan.budget.max_evaluations)}),
                           incumbent, spent_compute, spent_wall_s)
        if plan.budget.max_wall_s is not None and spent_wall_s >= plan.budget.max_wall_s:
            return _finish(plan, approved, selections, stop(STOP_WALL_BUDGET, step, {
                "spent_wall_s": spent_wall_s, "max_wall_s": float(plan.budget.max_wall_s)}),
                           incumbent, spent_compute, spent_wall_s)
        if spent_compute >= plan.budget.limit:
            return _finish(plan, approved, selections, stop(STOP_BUDGET_EXHAUSTED, step, {
                "spent": spent_compute, "budget": float(plan.budget.limit)}),
                           incumbent, spent_compute, spent_wall_s)

        state = InvestigationState(step=step, evaluations=len(values),
                                   failures=sum(1 for s in selections if s.status == "failed"),
                                   spent_compute=spent_compute, spent_wall_s=spent_wall_s,
                                   incumbent=incumbent, values=tuple(values))
        proposed: list[tuple[int, CandidateExperiment]] = []
        for order, stage in enumerate(ordered):
            try:
                candidates = stage.propose(state)
            except Exception as exc:  # a proposer failure is a plan error, not an experiment failure
                raise InvestigationError(f"stage {stage.name!r} failed to propose: {exc}") from exc
            for candidate in candidates:
                if candidate.stage != stage.name:
                    raise InvestigationError(f"stage {stage.name!r} proposed a candidate for {candidate.stage!r}")
                proposed.append((order, candidate))
        if not proposed:
            return _finish(plan, approved, selections, stop(STOP_NO_CANDIDATES, step,
                                                            {"step": float(step)}),
                           incumbent, spent_compute, spent_wall_s)

        affordable = [(order, candidate) for order, candidate in proposed
                      if plan.budget.can_afford(candidate.estimated_cost, evaluations_used=len(selections),
                                                spent_compute=spent_compute, spent_wall_s=spent_wall_s,
                                                estimated_wall_s=candidate.estimated_wall_s)]
        if not affordable:
            cheapest = min(candidate.estimated_cost.magnitude for _, candidate in proposed)
            return _finish(plan, approved, selections, stop(STOP_BUDGET_EXHAUSTED, step, {
                "spent": spent_compute, "budget": float(plan.budget.limit),
                "cheapest_estimate": cheapest}), incumbent, spent_compute, spent_wall_s)

        _, candidate = min(affordable, key=lambda item: (-item[1].score, item[0], item[1].candidate_id))
        rationale = (f"highest score {candidate.score:.6g} among {len(affordable)} affordable of "
                     f"{len(proposed)} proposed candidates; estimated cost "
                     f"{candidate.estimated_cost.magnitude:.6g} {candidate.estimated_cost.kind}")
        try:
            outcome = by_name[candidate.stage].evaluate(candidate)
        except Exception as exc:
            consecutive_failures += 1
            selections.append(SelectedExperiment(step=step, stage=candidate.stage,
                                                 candidate_id=candidate.candidate_id,
                                                 inputs=candidate.inputs, fidelity=candidate.fidelity,
                                                 score=candidate.score,
                                                 estimated_cost=candidate.estimated_cost,
                                                 status="failed", error=str(exc),
                                                 spent_after=spent_compute, incumbent_after=incumbent,
                                                 rationale=rationale))
            step += 1
            # Same precedence as after a success: the step cap outranks the failure cap.
            max_steps = plan.rules.by_kind("max_steps")
            if max_steps is not None and step >= int(max_steps.threshold):
                return _finish(plan, approved, selections, stop(STOP_MAX_STEPS, step, {
                    "steps": float(step), "threshold": float(max_steps.threshold)}),
                               incumbent, spent_compute, spent_wall_s)
            rule = plan.rules.by_kind("max_consecutive_failures")
            if rule is not None and consecutive_failures >= int(rule.threshold):
                return _finish(plan, approved, selections, stop(STOP_MAX_FAILURES, step, {
                    "consecutive_failures": float(consecutive_failures),
                    "threshold": float(rule.threshold)}), incumbent, spent_compute, spent_wall_s)
            continue

        if outcome.cost.kind != plan.budget.compute_kind:
            raise InvestigationError(f"evaluator reported cost kind {outcome.cost.kind!r}, "
                                     f"the budget is in {plan.budget.compute_kind!r}")
        if spent_compute + outcome.cost.magnitude > plan.budget.limit + 1e-12:
            raise InvestigationError(f"actual cost {outcome.cost.magnitude:.6g} overshoots the approved "
                                     f"budget ({spent_compute:.6g} spent of {plan.budget.limit:.6g})")
        if plan.budget.max_wall_s is not None and spent_wall_s + outcome.wall_s > plan.budget.max_wall_s + 1e-12:
            raise InvestigationError("actual wall time overshoots the approved wall budget")
        spent_compute += outcome.cost.magnitude
        spent_wall_s += outcome.wall_s
        consecutive_failures = 0
        previous = incumbent
        incumbent = outcome.value if incumbent is None else min(incumbent, outcome.value)
        values.append(outcome.value)
        if previous is None:
            stalled = 0
        elif plan.rules.by_kind("convergence") is not None:
            rule = plan.rules.by_kind("convergence")
            if previous - outcome.value > rule.tolerance * _scale_for(plan.rules, values):
                stalled = 0
            else:
                stalled += 1
        selections.append(SelectedExperiment(step=step, stage=candidate.stage,
                                             candidate_id=candidate.candidate_id, inputs=candidate.inputs,
                                             fidelity=candidate.fidelity, score=candidate.score,
                                             estimated_cost=candidate.estimated_cost, status="evaluated",
                                             value=outcome.value, actual_cost=outcome.cost,
                                             wall_s=outcome.wall_s, uncertainty=outcome.uncertainty,
                                             spent_after=spent_compute, incumbent_after=incumbent,
                                             rationale=rationale))
        step += 1

        target = plan.rules.by_kind("target_reached")
        if target is not None and incumbent is not None and incumbent <= target.target:
            return _finish(plan, approved, selections, stop(STOP_TARGET, step, {
                "incumbent": float(incumbent), "target": float(target.target)}),
                           incumbent, spent_compute, spent_wall_s)
        uncertainty = plan.rules.by_kind("uncertainty_below_threshold")
        if uncertainty is not None and outcome.uncertainty is not None \
                and outcome.uncertainty <= uncertainty.threshold:
            return _finish(plan, approved, selections, stop(STOP_UNCERTAINTY, step, {
                "uncertainty": float(outcome.uncertainty), "threshold": float(uncertainty.threshold)}),
                           incumbent, spent_compute, spent_wall_s)
        convergence = plan.rules.by_kind("convergence")
        if convergence is not None and stalled >= convergence.patience:
            return _finish(plan, approved, selections, stop(STOP_CONVERGED, step, {
                "stalled": float(stalled), "patience": float(convergence.patience),
                "tolerance_x_scale": float(convergence.tolerance * _scale_for(plan.rules, values))}),
                           incumbent, spent_compute, spent_wall_s)
        max_steps = plan.rules.by_kind("max_steps")
        if max_steps is not None and step >= int(max_steps.threshold):
            return _finish(plan, approved, selections, stop(STOP_MAX_STEPS, step, {
                "steps": float(step), "threshold": float(max_steps.threshold)}),
                           incumbent, spent_compute, spent_wall_s)


def _finish(plan: InvestigationPlan, approved: ApprovedInvestigation,
            selections: Sequence[SelectedExperiment], stop_record: StopRecord,
            incumbent: float | None, spent_compute: float, spent_wall_s: float) -> InvestigationRecord:
    return InvestigationRecord(plan_digest=plan.digest(), approval=approved.approval, budget=plan.budget,
                               rules=plan.rules, stage_names=plan.stage_names,
                               selections=tuple(selections), stop=stop_record, incumbent=incumbent,
                               spent_compute=float(spent_compute), spent_wall_s=float(spent_wall_s),
                               objective=plan.objective)
