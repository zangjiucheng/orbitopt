"""Bounded replanning and provider qualification (E29-02), on top of E29-01.

``replan`` redrafts a plan from a statement through a provider, but unlike
``draft_plan`` the candidate is gated against the plan it replaces:

* locked constraints and resource budgets are preserved. A candidate that
  removes a locked constraint, un-locks it, or weakens it (a ``<=`` bound
  raised, a ``>=`` bound lowered, an ``==`` bound moved, a budget limit
  raised, a budget removed) is rejected outright, approval or not.
* any other semantic change is material: the candidate is returned
  unapproved and only :func:`approve_replan` -- bound to the candidate's
  digest through :func:`orbitopt.mission.review.approve_resolved` -- can
  approve it. A candidate with the base's digest needs no approval.
* the run is bounded by :class:`ReplanBounds`: repair rounds, tokens per
  call, total tokens (enforced with a :class:`UsageMeter` on the provider)
  and a fixed seed, so a bounded replan cannot loop or spend past its budget.

``run_qualification`` runs a frozen suite of draft/replan cases against a
provider factory, twice per case, and reports per-case pass/fail plus
whether repeated runs agree on the digest. A provider that recorded a run
through ``RecordingProvider`` qualifies again offline through
``ReplayProvider``: the same requests, served from the cassette, must give
the same digests.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from orbitopt.agent.providers import (
    BudgetExceededError,
    ChatProvider,
    ProviderError,
    StructuredOutputError,
    Usage,
    UsageMeter,
)
from orbitopt.mission.plan import MissionPlan, parse_plan, validate_plan
from orbitopt.mission.plan_editing import PlanChange, diff_plans
from orbitopt.mission.review import (
    Drafted,
    NeedsClarification,
    ReviewFailed,
    ReviewReport,
    Unsupported,
    approve_resolved,
    draft_plan,
    review_plan,
)
from orbitopt.optimization.units import UnitError, parse_unit

REPLAN_REJECTION_REASONS = ("locked_weakened", "budget_exceeded")
"""Why a candidate was rejected: a locked constraint/budget was weakened, or the token budget ran out."""


@dataclass(frozen=True)
class ReplanBounds:
    """The limits a replan may not pass; all must be positive."""

    max_attempts: int = 3
    """Provider rounds in total, repairs included (``draft_plan``'s ``max_repair_rounds`` + 1)."""
    max_tokens_per_call: int = 4096
    max_total_tokens: int = 12288
    seed: int = 0

    def __post_init__(self):
        for name in ("max_attempts", "max_tokens_per_call", "max_total_tokens"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"ReplanBounds.{name} must be a positive integer, got {value!r}")


@dataclass(frozen=True)
class ReplanAssessment:
    """What a candidate changed relative to its base plan."""

    preserved_locked: bool
    """``locked_fingerprint`` equal: every locked constraint and budget unchanged."""
    weakened: tuple[str, ...] = ()
    """One message per locked constraint or budget the candidate weakened or removed."""
    material: bool = False
    """Any semantic change (the digest moved); a material change needs approval."""
    changes: tuple[PlanChange, ...] = ()
    base_digest: str = ""
    candidate_digest: str = ""

    def to_dict(self) -> dict:
        return {"preserved_locked": self.preserved_locked, "weakened": list(self.weakened),
                "material": self.material,
                "changes": [c.to_dict() for c in self.changes],
                "base_digest": self.base_digest, "candidate_digest": self.candidate_digest}


@dataclass(frozen=True)
class Replanned:
    """A candidate that passed the locked/budget gate.

    ``needs_approval`` is true when the candidate is material (its digest
    moved); the plan is then unapproved and only :func:`approve_replan`
    approves it.
    """

    plan: MissionPlan
    assessment: ReplanAssessment
    report: ReviewReport
    usage: Usage
    attempts: int
    outcome: str = "replanned"

    @property
    def needs_approval(self) -> bool:
        return self.assessment.material


@dataclass(frozen=True)
class ReplanRejected:
    """A candidate refused before approval: weakened locked protection or spent budget."""

    reason: str
    detail: str
    usage: Usage = Usage(0, 0, 0)
    attempts: int = 0
    outcome: str = "replan_rejected"

    def __post_init__(self):
        if self.reason not in REPLAN_REJECTION_REASONS:
            raise ValueError(f"reason must be one of {list(REPLAN_REJECTION_REASONS)}, got {self.reason!r}")


ReplanOutcome = Replanned | ReplanRejected | NeedsClarification | Unsupported | ReviewFailed


def _in_base_unit(value: float, unit: str, base_unit: str) -> float | None:
    """``value`` in ``base_unit``, or ``None`` when the units cannot be compared."""
    if unit == base_unit:
        return value
    try:
        source, target = parse_unit(unit or "1"), parse_unit(base_unit or "1")
        if source.dims != target.dims:
            return None
        return value * (source.scale / target.scale)
    except (UnitError, ZeroDivisionError):
        return None


def _weakened_locked(base: MissionPlan, candidate: MissionPlan) -> tuple[str, ...]:
    """One message per locked constraint or budget the candidate weakens or drops.

    Tightening a bound (a ``<=`` value lowered, a budget limit lowered) is
    not weakening; it is material and needs approval, but it preserves the
    protection. A unit change is weakening only when the converted value
    loosens, and a violation when the units cannot be compared.
    """
    out: list[str] = []
    by_name = {c.name: c for c in candidate.constraints}
    for constraint in base.constraints:
        if not constraint.locked:
            continue
        other = by_name.get(constraint.name)
        if other is None:
            out.append(f"locked constraint {constraint.name!r} was removed")
            continue
        if not other.locked:
            out.append(f"locked constraint {constraint.name!r} was un-locked")
            continue
        if other.subject != constraint.subject:
            out.append(f"locked constraint {constraint.name!r} changed subject "
                       f"{constraint.subject!r} -> {other.subject!r}")
        if other.sense != constraint.sense:
            out.append(f"locked constraint {constraint.name!r} changed sense "
                       f"{constraint.sense!r} -> {other.sense!r}")
        if other.subject == constraint.subject and other.sense == constraint.sense:
            converted = _in_base_unit(other.value, other.unit, constraint.unit)
            if converted is None:
                if other.unit != constraint.unit:
                    out.append(f"locked constraint {constraint.name!r} changed unit "
                               f"{constraint.unit!r} -> {other.unit!r}, which cannot be compared")
            elif constraint.sense == "<=" and converted > constraint.value:
                out.append(f"locked constraint {constraint.name!r} was weakened: "
                           f"{constraint.value:g} {constraint.unit or '(count)'} -> "
                           f"{other.value:g} {other.unit or '(count)'}")
            elif constraint.sense == ">=" and converted < constraint.value:
                out.append(f"locked constraint {constraint.name!r} was weakened: "
                           f"{constraint.value:g} {constraint.unit or '(count)'} -> "
                           f"{other.value:g} {other.unit or '(count)'}")
            elif constraint.sense == "==" and converted != constraint.value:
                out.append(f"locked constraint {constraint.name!r} was moved: "
                           f"{constraint.value:g} {constraint.unit or '(count)'} -> "
                           f"{other.value:g} {other.unit or '(count)'}")
    budgets = {b.name: b for b in candidate.resources}
    for budget in base.resources:
        other = budgets.get(budget.name)
        if other is None:
            out.append(f"resource budget {budget.name!r} was removed")
            continue
        if other.kind != budget.kind:
            out.append(f"resource budget {budget.name!r} changed kind "
                       f"{budget.kind!r} -> {other.kind!r}")
            continue
        converted = _in_base_unit(other.limit, other.unit, budget.unit)
        if converted is None:
            if other.unit != budget.unit:
                out.append(f"resource budget {budget.name!r} changed unit "
                           f"{budget.unit!r} -> {other.unit!r}, which cannot be compared")
        elif converted > budget.limit:
            out.append(f"resource budget {budget.name!r} was raised: "
                       f"{budget.limit:g} {budget.unit or '(count)'} -> "
                       f"{other.limit:g} {other.unit or '(count)'}")
    return tuple(out)


def assess_replan(base: MissionPlan, candidate: MissionPlan) -> ReplanAssessment:
    """Classify ``candidate`` against ``base``: locked preservation, weakening, materiality."""
    return ReplanAssessment(
        preserved_locked=base.locked_fingerprint() == candidate.locked_fingerprint(),
        weakened=_weakened_locked(base, candidate),
        material=candidate.digest() != base.digest(),
        changes=diff_plans(base.to_dict(), candidate.to_dict()),
        base_digest=base.digest(), candidate_digest=candidate.digest())


def _locked_prompt(base: MissionPlan) -> str:
    """The locked protection, as JSON the provider must reproduce exactly."""
    return json.dumps({
        "locked_constraints": [
            {"name": c.name, "subject": c.subject, "sense": c.sense, "value": c.value, "unit": c.unit}
            for c in sorted((c for c in base.constraints if c.locked), key=lambda c: c.name)],
        "resource_budgets": [
            {"name": b.name, "kind": b.kind, "limit": b.limit, "unit": b.unit}
            for b in sorted(base.resources, key=lambda b: b.name)],
    }, indent=2, sort_keys=True)


def _registry_ids(registry) -> frozenset[str]:
    if registry is None:
        from orbitopt.agent.tools import builtin_registry
        registry = builtin_registry()
    return frozenset(spec.tool_id for spec in registry.list())


def _validate_base(base: MissionPlan, registry) -> None:
    ids = _registry_ids(registry)
    errors = validate_plan(base, supported_tools=ids)
    if errors:
        raise ValueError("cannot replan from an invalid base plan:\n" +
                         "\n".join(f"  {e}" for e in errors))


@dataclass
class _MeteredDraftProvider:
    """Check usage before draft_plan can request another repair from a custom provider."""

    provider: Any
    meter: UsageMeter

    def generate_structured(self, *args, **kwargs):
        self.meter.before_call()
        try:
            response = self.provider.generate_structured(*args, **kwargs)
        except StructuredOutputError as exc:
            self.meter.record(exc.usage)
            raise
        self.meter.record(response.usage)
        return response


def replan(base: MissionPlan, prompt: str, provider, *, registry=None,
           bounds: ReplanBounds = ReplanBounds()) -> ReplanOutcome:
    """Redraft ``base`` from ``prompt`` under ``bounds``, gated on its locked protection.

    Returns :class:`Replanned` (unapproved when material), :class:`ReplanRejected`
    when a candidate weakens a locked constraint or budget or the token budget
    runs out, or the ``draft_plan`` outcome (``NeedsClarification`` /
    ``Unsupported`` / ``ReviewFailed``) when no candidate was produced.
    Provider failures other than a budget overrun propagate.
    """
    _validate_base(base, registry)
    full_prompt = (f"{prompt}\n\nThis is a replan of an existing plan. Preserve exactly "
                   f"the locked constraints and resource budgets below (same names, senses, "
                   f"values and units); change only other parts of the plan:\n{_locked_prompt(base)}")
    meter = UsageMeter(max_tokens=bounds.max_total_tokens, max_calls=bounds.max_attempts)
    if isinstance(provider, ChatProvider):
        previous_meter = provider.meter
        provider.meter = meter
        bounded = provider
    else:
        bounded = _MeteredDraftProvider(provider, meter)
    try:
        outcome = draft_plan(full_prompt, bounded, registry=registry,
                             max_tokens=bounds.max_tokens_per_call, seed=bounds.seed,
                             max_repair_rounds=bounds.max_attempts - 1)
    except BudgetExceededError as exc:
        return ReplanRejected("budget_exceeded", str(exc), meter.usage, meter.calls)
    finally:
        if isinstance(provider, ChatProvider):
            provider.meter = previous_meter
    if not isinstance(outcome, Drafted):
        return outcome
    assessment = assess_replan(base, outcome.plan)
    if assessment.weakened:
        return ReplanRejected("locked_weakened", "; ".join(assessment.weakened),
                              outcome.usage, outcome.attempts)
    return Replanned(outcome.plan, assessment, outcome.report, outcome.usage, outcome.attempts)


def approve_replan(outcome: ReplanOutcome, approver: str, approved_at: str, *,
                   expected_digest: str | None = None, registry=None,
                   expires_at: str | None = None, note: str = "") -> MissionPlan:
    """Approve a material :class:`Replanned` candidate, bound to its digest.

    Refuses a rejected outcome, a candidate that needs no approval, and a
    digest that does not match the candidate's current digest. Approval
    never resurrects a weakened locked constraint or budget: those are
    rejected by :func:`replan` before approval is possible.
    """
    if not isinstance(outcome, Replanned):
        raise ValueError(f"cannot approve a {outcome.outcome} outcome; only a replanned candidate can be approved")
    if not outcome.needs_approval:
        raise ValueError("the candidate is not material (its digest equals the base plan's); nothing to approve")
    if outcome.assessment.weakened or outcome.plan.digest() != outcome.assessment.candidate_digest:
        raise ValueError("candidate does not match the accepted replan assessment")
    return approve_resolved(outcome.plan, approver, approved_at,
                            expected_digest=expected_digest if expected_digest is not None
                            else outcome.assessment.candidate_digest,
                            registry=registry, expires_at=expires_at, note=note)


def replan_plan_file(base_path, prompt_file, output, provider, *, report=None,
                     registry=None, bounds: ReplanBounds = ReplanBounds()) -> dict:
    """Replan the base plan at ``base_path``; write ``output`` only when no approval is needed.

    The report (default ``<output stem>.replan.json``) is always written and
    returned, including the assessment for a material candidate that still
    needs approval. A provider failure is a ``CommandError``.
    """
    from orbitopt.optimization.commands import CommandError

    try:
        prompt = Path(prompt_file).read_text(encoding="utf-8")
    except OSError as exc:
        raise CommandError(f"{prompt_file}: cannot read: {exc.strerror or exc}") from None
    output = Path(output)
    report_path = Path(report) if report is not None else output.with_name(output.stem + ".replan.json")
    if report_path.resolve() in {output.resolve(), Path(base_path).resolve(), Path(prompt_file).resolve()}:
        raise CommandError("replan report must be separate from the plan, prompt and output")
    try:
        base = parse_plan(json.loads(Path(base_path).read_text(encoding="utf-8")),
                          supported_tools=_registry_ids(registry))
    except (OSError, ValueError) as exc:
        raise CommandError(f"{base_path}: cannot load base plan: {exc}") from None
    try:
        outcome = replan(base, prompt, provider, registry=registry, bounds=bounds)
    except (ProviderError, StructuredOutputError) as exc:
        raise CommandError(f"the provider failed: {exc}") from None
    summary: dict[str, Any] = {"outcome": outcome.outcome,
                               "accepted": isinstance(outcome, Replanned) and not outcome.needs_approval,
                               "attempts": outcome.attempts,
                               "usage": asdict(outcome.usage),
                               "plan_path": None, "plan_digest": None, "report_path": str(report_path),
                               "needs_approval": False, "questions": [], "unsupported": None,
                               "errors": [], "assessment": None}
    if isinstance(outcome, Replanned):
        summary.update(plan_digest=outcome.plan.digest(), needs_approval=outcome.needs_approval,
                       assessment=outcome.assessment.to_dict(),
                       review=outcome.report.to_dict())
        if not outcome.needs_approval:
            summary["plan_path"] = str(output)
            _write(output, json.dumps(outcome.plan.to_dict(), indent=2) + "\n")
    elif isinstance(outcome, ReplanRejected):
        summary["errors"] = [{"code": outcome.reason, "path": "", "message": outcome.detail}]
    elif isinstance(outcome, NeedsClarification):
        summary["questions"] = [asdict(q) for q in outcome.questions]
    elif isinstance(outcome, Unsupported):
        summary["unsupported"] = asdict(outcome.reason)
    else:
        summary["errors"] = [asdict(e) for e in outcome.errors]
    _write(report_path, json.dumps(summary, indent=2) + "\n")
    return summary


def _write(path: Path, text: str) -> None:
    from orbitopt.optimization.commands import CommandError

    try:
        path.write_text(text, encoding="utf-8")
    except OSError as exc:
        raise CommandError(f"{path}: cannot write: {exc.strerror or exc}") from None


# ------------------------------------------------------------------- qualification
@dataclass(frozen=True)
class QualificationCase:
    """One frozen suite case: a prompt, its kind, and the outcomes it may produce."""

    name: str
    prompt: str
    expected_outcomes: tuple[str, ...]
    kind: str = "draft"  # "draft" | "replan"
    base: Mapping[str, Any] | None = None
    """Plan document to replan from; required when ``kind == "replan"``."""

    def __post_init__(self):
        if self.kind not in ("draft", "replan"):
            raise ValueError(f"kind must be 'draft' or 'replan', got {self.kind!r}")
        if self.kind == "replan" and self.base is None:
            raise ValueError(f"replan case {self.name!r} needs a base plan document")


@dataclass(frozen=True)
class QualificationResult:
    """One case's verdict after ``runs`` executions through the provider factory."""

    name: str
    kind: str
    passed: bool
    outcomes: tuple[str, ...]
    digests: tuple[str | None, ...]
    failures: tuple[str, ...]
    usage_total: int = 0
    provider: str = ""
    model: str | None = None

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "passed": self.passed,
                "outcomes": list(self.outcomes), "digests": list(self.digests),
                "failures": list(self.failures), "usage_total": self.usage_total,
                "provider": self.provider, "model": self.model}


@dataclass(frozen=True)
class QualificationReport:
    """The verdict on one provider over the frozen suite; ``qualified`` needs every case to pass."""

    provider: str
    model: str | None
    results: tuple[QualificationResult, ...]
    bounds: ReplanBounds = field(default_factory=ReplanBounds)

    @property
    def qualified(self) -> bool:
        return bool(self.results) and all(r.passed for r in self.results)

    def to_dict(self) -> dict:
        return {"provider": self.provider, "model": self.model,
                "qualified": self.qualified,
                "bounds": {"max_attempts": self.bounds.max_attempts,
                           "max_tokens_per_call": self.bounds.max_tokens_per_call,
                           "max_total_tokens": self.bounds.max_total_tokens,
                           "seed": self.bounds.seed},
                "results": [r.to_dict() for r in self.results]}


def _outcome_digest(outcome) -> str | None:
    if isinstance(outcome, Drafted):
        return outcome.plan.digest()
    if isinstance(outcome, Replanned):
        return outcome.plan.digest()
    return None


def _run_case(case: QualificationCase, provider, registry, bounds: ReplanBounds):
    """One execution of ``case``; returns ``(outcome, provider_name, model)``."""
    if case.kind == "replan":
        base = parse_plan(copy.deepcopy(dict(case.base)), supported_tools=_registry_ids(registry))
        return replan(base, case.prompt, provider, registry=registry, bounds=bounds), \
            getattr(provider, "name", "provider"), getattr(provider, "model", None)
    return draft_plan(case.prompt, provider, registry=registry,
                      max_tokens=bounds.max_tokens_per_call, seed=bounds.seed,
                      max_repair_rounds=bounds.max_attempts - 1), \
        getattr(provider, "name", "provider"), getattr(provider, "model", None)


def run_qualification(provider_factory: Callable[[QualificationCase], Any],
                      cases: Sequence[QualificationCase] = (), *,
                      registry=None, bounds: ReplanBounds = ReplanBounds(),
                      runs: int = 2, require_deterministic: bool = True) -> QualificationReport:
    """Run each case ``runs`` times through a fresh ``provider_factory(case)`` provider.

    A case passes when every run's outcome is in ``expected_outcomes``, every
    drafted candidate reviews ``ok`` (and, for replans, is never rejected),
    and -- when ``require_deterministic`` -- repeated drafted/replanned
    digests agree. ``provider_factory`` is called once per run, so a factory
    wrapping a ``RecordingProvider`` records every run and a factory
    returning a ``ReplayProvider`` replays them.
    """
    if runs < 1:
        raise ValueError(f"runs must be >= 1, got {runs!r}")
    if registry is None:
        from orbitopt.agent.tools import builtin_registry
        registry = builtin_registry()
    results: list[QualificationResult] = []
    provider_name, model = "provider", None
    for case in cases:
        outcomes, digests, failures, usage_total = [], [], [], 0
        for _ in range(runs):
            try:
                provider = provider_factory(case)
                provider_name, model = getattr(provider, "name", "provider"), getattr(provider, "model", None)
                outcome, provider_name, model = _run_case(case, provider, registry, bounds)
            except Exception as exc:  # a provider failure is a failed case, not a crashed suite
                outcomes.append("error")
                digests.append(None)
                failures.append(f"{type(exc).__name__}: {exc}")
                continue
            outcomes.append(outcome.outcome)
            digests.append(_outcome_digest(outcome))
            usage_total += outcome.usage.total
            if outcome.outcome not in case.expected_outcomes:
                failures.append(f"outcome {outcome.outcome!r} not in expected "
                                f"{sorted(set(case.expected_outcomes))}")
            if isinstance(outcome, Drafted) and not outcome.report.ok:
                failures.append("drafted candidate did not review ok")
            if isinstance(outcome, ReplanRejected):
                failures.append(f"replan rejected: {outcome.reason}: {outcome.detail}")
        if require_deterministic and len({d for d in digests if d is not None}) > 1:
            failures.append(f"nondeterministic: digests {digests}")
        results.append(QualificationResult(case.name, case.kind, not failures,
                                           tuple(outcomes), tuple(digests), tuple(failures),
                                           usage_total, provider_name, model))
    return QualificationReport(provider_name, model, tuple(results), bounds)


def _valid_plan_doc() -> dict:
    """A valid typed plan over the built-in Gauss-Legendre tool; fresh on every call."""
    return {
        "schemaVersion": "1.0", "id": "demo", "version": "0.1.0",
        "stages": [
            {"id": "quad", "kind": "optimization", "tool_id": "numerics.gauss_legendre.v1",
             "inputs": [{"name": "integrand", "type": "text", "kind": "constant", "value": "t"},
                        {"name": "a", "type": "number", "kind": "constant", "value": 0.0},
                        {"name": "b", "type": "number", "kind": "constant", "value": 1.0},
                        {"name": "n", "type": "integer", "kind": "constant", "value": 10.0}],
             "outputs": [{"name": "value", "type": "number"},
                         {"name": "error_estimate", "type": "number"},
                         {"name": "evaluations", "type": "integer"}],
             "resources": [{"name": "compute", "kind": "compute", "quantity": 10.0, "unit": ""}]},
            {"id": "report", "kind": "reporting", "depends_on": ["quad"],
             "inputs": [{"name": "v", "type": "number", "kind": "stage",
                         "source_stage": "quad", "source_output": "value"}],
             "outputs": [{"name": "text", "type": "text"}]},
        ],
        "resources": [{"name": "compute-budget", "kind": "compute", "limit": 100.0, "unit": ""}],
        "constraints": [{"name": "compute-cap", "subject": "compute-budget", "sense": "<=",
                         "value": 50.0, "unit": "", "origin": "user", "locked": True}],
        "verifier_requirements": [{"name": "check", "method": "independent_propagation",
                                   "observable": "value", "tolerance": 1e-6}],
    }


def default_qualification_cases() -> tuple[QualificationCase, ...]:
    """The frozen suite: a valid draft, an unsupported request, and a locked-preserving replan."""
    base = _valid_plan_doc()
    return (
        QualificationCase("draft-valid", "Integrate f(x)=x over [0, 1] and report the value.",
                          ("drafted",)),
        QualificationCase("draft-unsupported", "Fly anywhere.",
                          ("unsupported",)),
        QualificationCase("replan-preserves-locked", "Replan the integration with 20 points.",
                          ("replanned",), kind="replan", base=base),
    )


__all__ = [
    "REPLAN_REJECTION_REASONS", "QualificationCase", "QualificationReport", "QualificationResult",
    "ReplanAssessment", "ReplanBounds", "ReplanRejected", "ReplanOutcome", "Replanned",
    "approve_replan", "assess_replan", "default_qualification_cases", "replan", "replan_plan_file",
    "run_qualification",
]
