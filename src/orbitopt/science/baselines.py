"""Deterministic investigation baselines, compared on the E30-01 runner (E30-02).

E30-01 composes qualified stages under an approved budget; it does not say
whether a guided investigation earns its keep against doing something dull
and predictable. This module is that dull comparator. A baseline is a ranking
rule over a fixed, finite pool of candidate experiments per stage: no model
fitting, no acquisition function, no randomness, no lookahead at outcome
values. The same pool, the same evaluator, the same approved plan, budget
and preregistered stopping rules run under every policy, so a difference in
the report is a difference in the policy, not in the question asked.

Four policies ship:

* ``pool_order`` — try candidates in the order the pool lists them, stage by
  stage in plan order.
* ``cheapest_first`` — try the cheapest remaining candidate first, across
  stages (ties fall back to the runner's stage-order / candidate-id break).
* ``expensive_first`` — try the most expensive remaining candidate first,
  across stages (the front-loaded, high-fidelity-first choice).
* ``round_robin`` — take one candidate from each stage in plan order, cycling.

Every policy skips entries the remaining budget cannot buy and proposes its
most-preferred entry that still fits, so an unaffordable head of the order
does not end a run while cheaper entries would still fit; the run stops on
``budget_exhausted`` only when no remaining entry fits.

Yield is measured without an external reference, from the run itself: the
incumbent (lowest value seen), the improvement over the first successful
evaluation, and that improvement per unit of compute spent. Cost is what the
runner booked: compute spent against the approved limit, wall time,
evaluations and failures.

No policy is dropped from the report. A run that raises (an evaluator that
overshoots its estimate, a stale approval) is a ``failed`` result carrying
the error; a run that finishes without a single successful evaluation is
``inconclusive``. Both stay in :class:`BaselineComparison`, in policy order,
with their counts reported beside the completed runs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from orbitopt.optimization import canonical_digest

from .cost import ComputeMeasure
from .errors import InvestigationError
from .investigation import (ApprovedInvestigation, CandidateExperiment, EvaluationBudget, ExperimentOutcome,
                            InvestigationRecord, InvestigationState, InvestigationStage, run_investigation)

__all__ = ["BASELINE_FORMAT", "BASELINE_SCHEMA_VERSION", "BASELINE_STATUSES", "BaselineComparison", "BaselineEntry",
           "BaselineResult", "DEFAULT_BASELINES", "POLICY_CHEAPEST_FIRST", "POLICY_EXPENSIVE_FIRST",
           "POLICY_POOL_ORDER", "POLICY_ROUND_ROBIN", "POLICY_NAMES", "baseline_stages", "compare_with_baselines"]

BASELINE_FORMAT = "scientific-investigation-baselines-1.0"
BASELINE_SCHEMA_VERSION = 1

POLICY_POOL_ORDER = "pool_order"
POLICY_CHEAPEST_FIRST = "cheapest_first"
POLICY_EXPENSIVE_FIRST = "expensive_first"
POLICY_ROUND_ROBIN = "round_robin"
POLICY_NAMES = (POLICY_POOL_ORDER, POLICY_CHEAPEST_FIRST, POLICY_EXPENSIVE_FIRST, POLICY_ROUND_ROBIN)
DEFAULT_BASELINES = POLICY_NAMES

STATUS_COMPLETED = "completed"
STATUS_INCONCLUSIVE = "inconclusive"
STATUS_FAILED = "failed"
BASELINE_STATUSES = (STATUS_COMPLETED, STATUS_INCONCLUSIVE, STATUS_FAILED)

_Evaluator = Callable[[CandidateExperiment], ExperimentOutcome]


def _finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise InvestigationError(f"{name} must be a finite number, got {value!r}")
    return float(value)


def _name(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvestigationError(f"{name} must be a non-empty string, got {value!r}")
    return value


# ------------------------------------------------------------------ the candidate pool

@dataclass(frozen=True)
class BaselineEntry:
    """One fixed candidate in a stage's pool: where, at which fidelity, and its estimate.

    The stage name is the pool's key, not a field here, so an entry cannot
    propose itself for a stage it does not belong to.
    """

    candidate_id: str
    inputs: tuple[float, ...]
    fidelity: str
    estimated_cost: ComputeMeasure
    estimated_wall_s: float | None = None

    def __post_init__(self):
        _name("candidate_id", self.candidate_id)
        _name("fidelity", self.fidelity)
        for value in self.inputs:
            _finite("input", value)
        if self.estimated_wall_s is not None and not _finite("estimated_wall_s", self.estimated_wall_s) >= 0:
            raise InvestigationError(f"estimated_wall_s must be non-negative when given, "
                                     f"got {self.estimated_wall_s!r}")

    def to_candidate(self, stage: str, score: float) -> CandidateExperiment:
        return CandidateExperiment(candidate_id=self.candidate_id, stage=stage, inputs=self.inputs,
                                   fidelity=self.fidelity, score=float(score),
                                   estimated_cost=self.estimated_cost, estimated_wall_s=self.estimated_wall_s)


# ------------------------------------------------------------------ baseline stages

class _SharedPools:
    """Consumed state shared by the stages of one round-robin run.

    Each stage proposes only on its turn; the turn advances when an entry is
    evaluated (whether or not the evaluation succeeds, so a failure does not
    retry the same candidate forever) and skips stages whose pool is spent.
    """

    def __init__(self, order: tuple[str, ...], pools: Mapping[str, Sequence[BaselineEntry]]):
        self.order = order
        self.pools = {name: tuple(pools.get(name, ())) for name in order}
        self.consumed: dict[str, set[str]] = {name: set() for name in order}
        self.turn = 0

    def remaining(self, name: str) -> list[BaselineEntry]:
        return [entry for entry in self.pools[name] if entry.candidate_id not in self.consumed[name]]

    def next_stage(self, fits: Callable[[BaselineEntry], bool] = lambda entry: True) -> str | None:
        """The stage whose turn it is, skipping stages with no remaining entry that ``fits``."""
        for offset in range(len(self.order)):
            name = self.order[(self.turn + offset) % len(self.order)]
            if any(fits(entry) for entry in self.remaining(name)):
                return name
        return None

    def mark_evaluated(self, name: str, candidate_id: str) -> None:
        self.consumed[name].add(candidate_id)
        self.turn = (self.order.index(name) + 1) % len(self.order)


@dataclass
class _BaselineStage:
    """An :class:`InvestigationStage` that proposes its policy's next pool entry, once per entry."""

    name: str
    entries: tuple[BaselineEntry, ...]
    evaluator: _Evaluator
    policy: str
    stage_order: tuple[str, ...]
    global_index: Mapping[tuple[str, str], int] = field(default_factory=dict)
    shared: _SharedPools | None = None
    budget: EvaluationBudget | None = None
    _consumed: set[str] = field(default_factory=set, repr=False)

    def _fits(self, state: InvestigationState) -> Callable[[BaselineEntry], bool]:
        """Whether the runner could buy ``entry`` now; every entry fits when no budget is known."""
        if self.budget is None or state is None:
            return lambda entry: True
        budget = self.budget
        return lambda entry: budget.can_afford(entry.estimated_cost, evaluations_used=state.evaluations + state.failures,
                                               spent_compute=state.spent_compute, spent_wall_s=state.spent_wall_s,
                                               estimated_wall_s=entry.estimated_wall_s)

    def propose(self, state: InvestigationState) -> Sequence[CandidateExperiment]:
        fits = self._fits(state)
        if self.policy == POLICY_ROUND_ROBIN:
            if self.shared is None:
                return ()
            turn = self.shared.next_stage(fits)
            if turn is None:  # nothing fits: propose the plain next entry so the runner books the budget stop
                if self.shared.next_stage() != self.name:
                    return ()
                return (self.shared.remaining(self.name)[0].to_candidate(self.name, 1.0),)
            if turn != self.name:
                return ()
            entry = next(entry for entry in self.shared.remaining(self.name) if fits(entry))
            return (entry.to_candidate(self.name, 1.0),)
        remaining = [entry for entry in self.entries if entry.candidate_id not in self._consumed]
        # Skip what the budget cannot buy; if nothing fits, still propose so the
        # runner records the budget stop with the cheapest estimate.
        remaining = [entry for entry in remaining if fits(entry)] or remaining
        if not remaining:
            return ()
        if self.policy == POLICY_POOL_ORDER:
            return (remaining[0].to_candidate(
                self.name, -float(self.global_index[(self.name, remaining[0].candidate_id)])),)
        if self.policy == POLICY_CHEAPEST_FIRST:
            entry = min(remaining, key=lambda e: (e.estimated_cost.magnitude, self.entries.index(e)))
            return (entry.to_candidate(self.name, -float(entry.estimated_cost.magnitude)),)
        # expensive_first: most expensive remaining in this stage; the runner
        # then takes the most expensive of the stage maxima (ties by pool order).
        entry = max(remaining, key=lambda e: (e.estimated_cost.magnitude, -self.entries.index(e)))
        return (entry.to_candidate(self.name, float(entry.estimated_cost.magnitude)),)

    def evaluate(self, candidate: CandidateExperiment) -> ExperimentOutcome:
        self._consumed.add(candidate.candidate_id)
        if self.shared is not None:
            self.shared.mark_evaluated(self.name, candidate.candidate_id)
        return self.evaluator(candidate)

    @property
    def qualified(self) -> bool:
        """Baselines are deterministic fixtures of the comparison, qualified by construction."""
        return True


def _validate_pools(approved: ApprovedInvestigation, pools: Mapping[str, Sequence[BaselineEntry]],
                    policies: Sequence[str]) -> tuple[tuple[str, ...], dict[str, tuple[BaselineEntry, ...]]]:
    for policy in policies:
        if policy not in POLICY_NAMES:
            raise InvestigationError(f"unknown baseline policy {policy!r}; known policies are {POLICY_NAMES!r}")
    if len(set(policies)) != len(policies):
        raise InvestigationError(f"duplicate baseline policies: {tuple(policies)!r}")
    if set(pools) != set(approved.plan.stage_names):
        raise InvestigationError(f"pool stages {sorted(pools)!r} do not match the plan's "
                                 f"{sorted(approved.plan.stage_names)!r}")
    cleaned: dict[str, tuple[BaselineEntry, ...]] = {}
    for name in approved.plan.stage_names:
        entries = tuple(pools[name])
        ids = [entry.candidate_id for entry in entries]
        if len(set(ids)) != len(ids):
            raise InvestigationError(f"duplicate candidate ids in pool for stage {name!r}: {ids!r}")
        cleaned[name] = entries
    return tuple(policies), cleaned


def baseline_stages(approved: ApprovedInvestigation, pools: Mapping[str, Sequence[BaselineEntry]],
                    evaluator: _Evaluator, policy: str) -> list[InvestigationStage]:
    """Build the stages for one ``policy`` over ``pools``, in plan order.

    Every call builds fresh stages with no consumed entries, so the same
    pools can be run under every policy (and re-run) without cross-talk.
    Stages skip entries the approved budget can no longer buy.
    """
    if policy not in POLICY_NAMES:
        raise InvestigationError(f"unknown baseline policy {policy!r}; known policies are {POLICY_NAMES!r}")
    order = tuple(approved.plan.stage_names)
    cleaned = {name: tuple(pools.get(name, ())) for name in order}
    for name, entries in cleaned.items():
        ids = [entry.candidate_id for entry in entries]
        if len(set(ids)) != len(ids):
            raise InvestigationError(f"duplicate candidate ids in pool for stage {name!r}: {ids!r}")
    global_index: dict[tuple[str, str], int] = {}
    position = 0
    for name in order:
        for entry in cleaned[name]:
            global_index[(name, entry.candidate_id)] = position
            position += 1
    shared = _SharedPools(order, cleaned) if policy == POLICY_ROUND_ROBIN else None
    return [_BaselineStage(name=name, entries=cleaned[name], evaluator=evaluator, policy=policy,
                           stage_order=order, global_index=global_index, shared=shared,
                           budget=approved.plan.budget) for name in order]


# ------------------------------------------------------------------ results

@dataclass(frozen=True)
class BaselineResult:
    """One policy's run: its record when it finished, its error when it did not.

    ``completed`` means at least one successful evaluation; ``inconclusive``
    means the run finished but none succeeded (no candidates, or every
    attempt failed); ``failed`` means ``run_investigation`` raised. Metrics
    are ``None`` for a failed run, since no record exists to measure.
    """

    policy: str
    status: str
    record: InvestigationRecord | None = None
    error: str | None = None
    incumbent: float | None = None
    first_value: float | None = None
    improvement_over_first: float | None = None
    yield_per_compute: float | None = None
    evaluations: int = 0
    failures: int = 0
    spent_compute: float = 0.0
    spent_wall_s: float = 0.0
    budget_fraction: float = 0.0
    stop_reason: str | None = None
    within_budget: bool | None = None

    def __post_init__(self):
        if self.policy not in POLICY_NAMES:
            raise InvestigationError(f"unknown baseline policy {self.policy!r}")
        if self.status not in BASELINE_STATUSES:
            raise InvestigationError(f"baseline status {self.status!r} is not one of {BASELINE_STATUSES}")
        if self.status == STATUS_FAILED and not self.error:
            raise InvestigationError("a failed baseline result needs the error that failed it")
        if self.status != STATUS_FAILED and self.record is None:
            raise InvestigationError(f"a {self.status} baseline result needs its investigation record")

    def to_dict(self) -> dict:
        return {"policy": self.policy, "status": self.status,
                "record": None if self.record is None else self.record.to_dict(), "error": self.error,
                "incumbent": self.incumbent, "first_value": self.first_value,
                "improvement_over_first": self.improvement_over_first,
                "yield_per_compute": self.yield_per_compute, "evaluations": int(self.evaluations),
                "failures": int(self.failures), "spent_compute": float(self.spent_compute),
                "spent_wall_s": float(self.spent_wall_s), "budget_fraction": float(self.budget_fraction),
                "stop_reason": self.stop_reason, "within_budget": self.within_budget}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BaselineResult":
        return cls(policy=data["policy"], status=data["status"],
                   record=None if data.get("record") is None else InvestigationRecord.from_dict(data["record"]),
                   error=data.get("error"), incumbent=data.get("incumbent"),
                   first_value=data.get("first_value"), improvement_over_first=data.get("improvement_over_first"),
                   yield_per_compute=data.get("yield_per_compute"), evaluations=int(data.get("evaluations", 0)),
                   failures=int(data.get("failures", 0)), spent_compute=float(data.get("spent_compute", 0.0)),
                   spent_wall_s=float(data.get("spent_wall_s", 0.0)),
                   budget_fraction=float(data.get("budget_fraction", 0.0)),
                   stop_reason=data.get("stop_reason"), within_budget=data.get("within_budget"))


def _result_from_record(policy: str, record: InvestigationRecord) -> BaselineResult:
    successful = [selection for selection in record.selections if selection.status == "evaluated"]
    first_value = successful[0].value if successful else None
    incumbent = record.incumbent
    improvement = None if first_value is None or incumbent is None else float(first_value - incumbent)
    return BaselineResult(
        policy=policy,
        status=STATUS_COMPLETED if successful else STATUS_INCONCLUSIVE,
        record=record,
        incumbent=incumbent, first_value=first_value, improvement_over_first=improvement,
        yield_per_compute=None if improvement is None or not record.spent_compute
        else improvement / float(record.spent_compute),
        evaluations=record.evaluations, failures=record.failures,
        spent_compute=float(record.spent_compute), spent_wall_s=float(record.spent_wall_s),
        budget_fraction=float(record.spent_compute / record.budget.limit) if record.budget.limit else 0.0,
        stop_reason=record.stop.reason,
        within_budget=(record.spent_compute <= record.budget.limit + 1e-12
                       and record.spent_wall_s <= (record.budget.max_wall_s or math.inf) + 1e-12
                       and len(record.selections) <= record.budget.max_evaluations))


def _failed_result(policy: str, exc: Exception) -> BaselineResult:
    return BaselineResult(policy=policy, status=STATUS_FAILED,
                          error=f"{type(exc).__name__}: {exc}")


# ------------------------------------------------------------------ the comparison

@dataclass(frozen=True)
class BaselineComparison:
    """Every policy's result under one approved plan, in policy order — failures included.

    ``ranked`` orders completed runs by incumbent, then spend, then policy;
    inconclusive runs follow in policy order, failed runs last. It never
    invents a winner: :attr:`best_policy` is ``None`` when no policy completed.
    """

    plan_digest: str
    budget: EvaluationBudget
    policies: tuple[str, ...]
    results: tuple[BaselineResult, ...]

    @property
    def completed(self) -> tuple[BaselineResult, ...]:
        return tuple(result for result in self.results if result.status == STATUS_COMPLETED)

    @property
    def inconclusive(self) -> tuple[BaselineResult, ...]:
        return tuple(result for result in self.results if result.status == STATUS_INCONCLUSIVE)

    @property
    def failed(self) -> tuple[BaselineResult, ...]:
        return tuple(result for result in self.results if result.status == STATUS_FAILED)

    @property
    def ranked(self) -> tuple[BaselineResult, ...]:
        completed = tuple(sorted(self.completed,
                                 key=lambda r: (r.incumbent if r.incumbent is not None else math.inf,
                                                r.spent_compute, r.policy)))
        return completed + self.inconclusive + self.failed

    @property
    def best_policy(self) -> str | None:
        return self.ranked[0].policy if self.completed else None

    @property
    def within_budget(self) -> bool:
        """True when every finished run stayed inside the approved budget."""
        return all(result.within_budget is True for result in self.results if result.status != STATUS_FAILED)

    def to_dict(self) -> dict:
        return {"format": BASELINE_FORMAT, "schema_version": BASELINE_SCHEMA_VERSION,
                "plan_digest": self.plan_digest, "budget": self.budget.to_dict(),
                "policies": list(self.policies),
                "results": [result.to_dict() for result in self.results],
                "counts": {status: len([r for r in self.results if r.status == status])
                           for status in BASELINE_STATUSES},
                "best_policy": self.best_policy, "within_budget": self.within_budget}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BaselineComparison":
        if data.get("format") != BASELINE_FORMAT:
            raise InvestigationError(f"not a {BASELINE_FORMAT} comparison, got format {data.get('format')!r}")
        if data.get("schema_version") != BASELINE_SCHEMA_VERSION:
            raise InvestigationError(f"unsupported baseline comparison schema version "
                                     f"{data.get('schema_version')!r}")
        return cls(plan_digest=data["plan_digest"], budget=EvaluationBudget.from_dict(data["budget"]),
                   policies=tuple(data["policies"]),
                   results=tuple(BaselineResult.from_dict(item) for item in data["results"]))

    def digest(self) -> str:
        return canonical_digest(self.to_dict())

    def markdown(self) -> str:
        lines = [f"### Baseline comparison — plan `{self.plan_digest[:12]}…`, budget "
                 f"{self.budget.limit:.6g} {self.budget.compute_kind}, "
                 f"max {self.budget.max_evaluations} evaluations", "",
                 "| policy | status | incumbent | improvement over first | yield / compute | evals | "
                 "failures | spent | budget | stop |", "|---|---|---|---|---|---|---|---|---|---|"]
        for result in self.results:
            def _fmt(value: float | None) -> str:
                return "" if value is None else f"{value:.6g}"
            lines.append(f"| {result.policy} | {result.status} | {_fmt(result.incumbent)} | "
                         f"{_fmt(result.improvement_over_first)} | {_fmt(result.yield_per_compute)} | "
                         f"{result.evaluations} | {result.failures} | {result.spent_compute:.6g} | "
                         f"{result.budget_fraction:.0%} | {result.stop_reason or ''} |")
        failed = self.failed
        if failed:
            lines += ["", "Failed runs (preserved, not dropped):"]
            lines += [f"- `{result.policy}`: {result.error}" for result in failed]
        lines += ["", f"{len(self.completed)} completed, {len(self.inconclusive)} inconclusive, "
                      f"{len(self.failed)} failed; best policy: {self.best_policy or 'none'}; "
                      f"all finished runs within budget: {'yes' if self.within_budget else 'no'}. "
                      "Yield is improvement over the first successful evaluation; a lower incumbent is better."]
        return "\n".join(lines)


def compare_with_baselines(approved: ApprovedInvestigation, pools: Mapping[str, Sequence[BaselineEntry]],
                           evaluator: _Evaluator, *, policies: Sequence[str] = DEFAULT_BASELINES,
                           now: str | None = None) -> BaselineComparison:
    """Run every ``policy`` over the same approved plan, pools and evaluator.

    Structural problems (unknown or duplicate policy, pool stages that do not
    match the plan, duplicate candidate ids) are refused before any run.
    A policy whose run raises is recorded as ``failed`` and the remaining
    policies still run; a policy that finishes with no successful evaluation
    is recorded as ``inconclusive``. Results are returned in policy order.
    The evaluator is called by the runner only, and each pool entry at most
    once per policy, so a deterministic evaluator gives a deterministic
    comparison: two calls produce the same digest.
    """
    checked_policies, cleaned = _validate_pools(approved, pools, tuple(policies))
    results: list[BaselineResult] = []
    for policy in checked_policies:
        try:
            record = run_investigation(approved, baseline_stages(approved, cleaned, evaluator, policy), now=now)
        except Exception as exc:  # one policy's failure must not hide the others
            results.append(_failed_result(policy, exc))
        else:
            results.append(_result_from_record(policy, record))
    return BaselineComparison(plan_digest=approved.plan.digest(), budget=approved.plan.budget,
                              policies=checked_policies, results=tuple(results))
