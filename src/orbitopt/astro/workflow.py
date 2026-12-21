"""No-code Earth-Mars workflow (E19-04), on top of the E19 contracts and
the E18 mission-plan contract.

A user describes a transfer in a plain form (no code, no provider, no
ephemeris): destination, departure/arrival windows, bounds and a
promotion policy. :func:`build_workflow` turns the form into the two
artifacts every later stage consumes:

* a :class:`~orbitopt.astro.transfer.TransferRequest` (E19-01) -- the
  only qualified pair in v1.0 is Earth -> Mars, so any other
  destination, origin or pair is rejected as
  ``unsupported_destination`` and never guessed at; and
* a :class:`~orbitopt.mission.plan.MissionPlan` (E18-02) naming the
  five workflow stages, for review, graphical edits, digest-bound
  approval and comparison through the E18 contract
  (:func:`review_workflow_plan`, :func:`edit_workflow_plan`,
  :func:`approve_workflow_plan` -- all delegating to
  :mod:`orbitopt.mission.review` / :mod:`orbitopt.mission.plan_editing`).

:func:`run_workflow` executes an *approved* plan against injected data
only: a candidate list, an evaluator (E19-03) and/or a high-fidelity
propagator (E19-02). Nothing here fetches ephemerides or calls a model;
missing candidate/evaluator data, or a high-fidelity policy with no
propagator, is refused as ``unavailable_data``. Screening, promotion and
qualification are the E19-02/E19-03 functions unchanged, and every
promoted candidate is re-checked against the E19-03 independent
reference.

A run is sealed as a bundle (plan, request, input candidates, policy
and report). :func:`replay_workflow_bundle` re-derives the screening
tier and the independent-reference comparison from those stored
candidates offline -- no evaluator, propagator or network -- and
refuses a bundle whose plan digest, report digest or re-derived
results disagree with what was sealed. Qualification, which needs the
evaluator, is re-parsed and bound to the request, not re-run, and the
replay result says so.

    from orbitopt.astro.workflow import build_workflow, run_workflow

    draft = build_workflow({"destination": "mars", "max_promoted": 2})
    approved = approve_workflow_plan(draft.plan, "reviewer", "2026-12-21T00:00:00Z")
    report = run_workflow(draft.request, approved, candidates=candidates,
                          policy=PromotionPolicy(require_high_fidelity=False))
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from orbitopt.astro.qualification import (
    QualificationError,
    compare_assessments,
    compare_frozen_observables,
    qualification_report_from_document,
    qualify_launch_window,
    search_launch_window,
)
from orbitopt.astro.screening import (
    RANK_KEYS,
    PromotionPolicy,
    ScreeningError,
    screen_and_promote,
    screen_candidates,
    screening_report_from_document,
)
from orbitopt.astro.transfer import (
    BODIES,
    QUALIFIED_PAIRS,
    ArrivalConstraints,
    Constraints,
    DepartureConstraints,
    Epoch,
    EpochWindow,
    Provenance,
    TransferCandidate,
    TransferConstraints,
    TransferContractError,
    TransferFrame,
    TransferRequest,
    assess_candidate,
    preset_request,
)
from orbitopt.mission.plan import (
    Binding,
    InvalidPlanError,
    MissionPlan,
    OutputDecl,
    Stage,
    VerifierRequirement,
    is_approved,
    parse_plan,
    validate_plan,
)
from orbitopt.mission.plan_editing import PlanDraft, PlanEdit
from orbitopt.mission.review import (
    Applicability,
    ReviewIssue,
    ReviewReport,
    approve_resolved,
    render_review_report,
)
from orbitopt.optimization.problem import canonical_digest

#: ``schema_version`` every workflow artifact carries.
WORKFLOW_SCHEMA_VERSION = "1.0"
#: ``artifact_kind`` of a sealed workflow bundle.
WORKFLOW_BUNDLE_KIND = "earth_mars_workflow_bundle"
#: ``artifact_kind`` of a workflow run report.
WORKFLOW_REPORT_KIND = "earth_mars_workflow_report"

#: Tool ids the workflow executor supports, in stage order (the E18-03
#: ``EXECUTOR_TOOLS`` pattern: an allowlist, not a registry entry).
WORKFLOW_TOOLS = frozenset({
    "transfer.screen.v1", "transfer.promote.v1", "transfer.qualify.v1",
    "transfer.compare.v1", "transfer.report.v1",
})
#: Stage kinds, in the order a workflow plan must declare them.
STAGE_KINDS = ("candidate_generation", "propagation", "verification",
               "model_comparison", "reporting")

#: Default launch-window qualification grid: the fine steps divide the
#: coarse steps, as ``qualify_grid_resolution`` requires.
DEFAULT_QUALIFICATION_STEPS = {
    "coarse_departure_step_days": 51.0, "coarse_tof_step_days": 95.0,
    "fine_departure_step_days": 17.0, "fine_tof_step_days": 47.5,
}

_FORM_KEYS = frozenset({
    "plan_id", "version", "origin", "destination",
    "departure_start", "departure_end", "arrival_start", "arrival_end",
    "max_c3_km2_s2", "max_departure_vinf_km_s", "max_dla_deg",
    "max_arrival_vinf_km_s", "min_periapsis_altitude_km",
    "target_periapsis_radius_km", "min_tof_days", "max_tof_days",
    "max_delta_v_km_s", "max_inclination_deg",
    "max_promoted", "rank_by", "require_high_fidelity", "require_converged",
})
_WINDOW_KEYS = ("departure_start", "departure_end", "arrival_start", "arrival_end")
_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class WorkflowError(ValueError):
    """A form, plan, data or bundle the no-code workflow refuses.

    ``category`` is the machine-readable reason: ``unsupported_destination``
    (no qualified pair / no cited constants for the bodies), ``unavailable_data``
    (no candidates, no evaluator, or a high-fidelity policy with no
    propagator), ``invalid_form``, ``invalid_request``, ``invalid_plan``,
    ``unapproved_plan``, ``digest_mismatch`` or ``invalid_bundle``.
    """

    def __init__(self, message: str, category: str = "invalid_form"):
        super().__init__(message)
        self.category = category


# --------------------------------------------------------------------- form
def _finite_number(form: Mapping, key: str) -> float | None:
    value = form[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise WorkflowError(f"form {key!r}: expected a finite number, got {value!r}",
                            category="invalid_form")
    return float(value)


def _optional_number(form: Mapping, key: str) -> float | None:
    """The form value for ``key``: missing -> None (keep the preset);
    explicit None -> None (clear the bound); otherwise a finite number."""
    if key not in form or form[key] is None:
        return None
    return _finite_number(form, key)


def _epoch(form: Mapping, key: str) -> Epoch:
    try:
        return Epoch.from_iso_utc(form[key])
    except TransferContractError as exc:
        raise WorkflowError(f"form {key!r}: {exc}", category="invalid_form") from None


def _build_request(form: Mapping) -> TransferRequest:
    origin = form.get("origin", "earth")
    destination = form.get("destination")
    if destination is None:
        raise WorkflowError("form: 'destination' is required", category="invalid_form")
    if not isinstance(origin, str) or not isinstance(destination, str) \
            or (origin, destination) not in QUALIFIED_PAIRS:
        raise WorkflowError(
            f"form: {origin!r} -> {destination!r} is not a qualified destination "
            f"in v1.0 (qualified: {list(QUALIFIED_PAIRS)}); destinations expand "
            "only by a qualification task", category="unsupported_destination")
    present_windows = [k for k in _WINDOW_KEYS if k in form]
    if present_windows and len(present_windows) != len(_WINDOW_KEYS):
        raise WorkflowError(
            f"form: departure/arrival windows come as a set of four; got "
            f"{present_windows}", category="invalid_form")
    try:
        if present_windows:
            departure_window = EpochWindow(_epoch(form, "departure_start"),
                                           _epoch(form, "departure_end"), kind="departure")
            arrival_window = EpochWindow(_epoch(form, "arrival_start"),
                                         _epoch(form, "arrival_end"), kind="arrival")
        else:
            preset = preset_request()
            departure_window, arrival_window = preset.departure_window, preset.arrival_window
        preset = preset_request()
        dep, arr, tr = preset.constraints.departure, preset.constraints.arrival, preset.constraints.transfer
        if any(k in form for k in ("max_c3_km2_s2", "max_departure_vinf_km_s", "max_dla_deg")):
            dep = DepartureConstraints(
                max_c3_km2_s2=_optional_number(form, "max_c3_km2_s2") if "max_c3_km2_s2" in form else dep.max_c3_km2_s2,
                max_vinf_km_s=_optional_number(form, "max_departure_vinf_km_s") if "max_departure_vinf_km_s" in form else dep.max_vinf_km_s,
                max_dla_deg=_optional_number(form, "max_dla_deg") if "max_dla_deg" in form else dep.max_dla_deg)
        if any(k in form for k in ("max_arrival_vinf_km_s", "min_periapsis_altitude_km",
                                   "target_periapsis_radius_km")):
            arr = ArrivalConstraints(
                max_vinf_km_s=_optional_number(form, "max_arrival_vinf_km_s") if "max_arrival_vinf_km_s" in form else arr.max_vinf_km_s,
                min_periapsis_altitude_km=_optional_number(form, "min_periapsis_altitude_km") if "min_periapsis_altitude_km" in form else arr.min_periapsis_altitude_km,
                target_periapsis_radius_km=_optional_number(form, "target_periapsis_radius_km") if "target_periapsis_radius_km" in form else arr.target_periapsis_radius_km)
        if any(k in form for k in ("min_tof_days", "max_tof_days", "max_delta_v_km_s", "max_inclination_deg")):
            tr = TransferConstraints(
                min_tof_days=_optional_number(form, "min_tof_days") if "min_tof_days" in form else tr.min_tof_days,
                max_tof_days=_optional_number(form, "max_tof_days") if "max_tof_days" in form else tr.max_tof_days,
                max_delta_v_km_s=_optional_number(form, "max_delta_v_km_s") if "max_delta_v_km_s" in form else tr.max_delta_v_km_s,
                max_inclination_deg=_optional_number(form, "max_inclination_deg") if "max_inclination_deg" in form else tr.max_inclination_deg)
    except TransferContractError as exc:
        raise WorkflowError(str(exc), category="invalid_form") from None
    dest_radius = BODIES[destination].radius_km
    if arr.target_periapsis_radius_km is not None \
            and arr.target_periapsis_radius_km <= dest_radius:
        raise WorkflowError(
            f"form: target_periapsis_radius_km {arr.target_periapsis_radius_km} must exceed "
            f"{destination} radius {dest_radius} km", category="invalid_form")
    try:
        return TransferRequest(
            request_id=form.get("plan_id", "earth-mars"), origin=origin, destination=destination,
            departure_window=departure_window, arrival_window=arrival_window,
            heliocentric_frame=TransferFrame.heliocentric_eclipj2000(),
            departure_frame=TransferFrame.body_centred(origin),
            arrival_frame=TransferFrame.body_centred(destination),
            constraints=Constraints(departure=dep, arrival=arr, transfer=tr),
            value_citations=preset.value_citations,
            provenance=Provenance("orbitopt.astro.workflow.build_workflow"))
    except TransferContractError as exc:
        raise WorkflowError(str(exc), category="invalid_request") from None


def _build_plan(request: TransferRequest, form: Mapping) -> MissionPlan:
    plan_id = form.get("plan_id", "earth-mars")
    version = form.get("version", "1.0.0")
    if not isinstance(plan_id, str) or not _ID_RE.match(plan_id):
        raise WorkflowError(f"form 'plan_id' {plan_id!r}: expected a lowercase identifier",
                            category="invalid_form")
    if not isinstance(version, str) or not re.match(r"^\d+\.\d+\.\d+$", version):
        raise WorkflowError(f"form 'version' {version!r}: expected semver (e.g. '1.0.0')",
                            category="invalid_form")
    plan = MissionPlan(
        id=plan_id, version=version,
        title=f"Earth-Mars transfer workflow ({request.request_id})",
        description="No-code E19-04 workflow: screen, promote, qualify, compare, report.",
        stages=(
            Stage("screen", "candidate_generation", tool_id="transfer.screen.v1",
                  inputs=(Binding("request_id", "text", "constant", value=request.request_id),),
                  outputs=(OutputDecl("screened_candidates", "screened_candidates"),)),
            Stage("promote", "propagation", tool_id="transfer.promote.v1", depends_on=("screen",),
                  inputs=(Binding("screened_candidates", "screened_candidates", "stage",
                                  "screen", "screened_candidates"),),
                  outputs=(OutputDecl("promoted_candidates", "promoted_candidates"),)),
            Stage("qualify", "verification", tool_id="transfer.qualify.v1", depends_on=("promote",),
                  inputs=(Binding("promoted_candidates", "promoted_candidates", "stage",
                                  "promote", "promoted_candidates"),),
                  outputs=(OutputDecl("qualification_report", "qualification_report"),)),
            Stage("compare", "model_comparison", tool_id="transfer.compare.v1",
                  depends_on=("promote", "qualify"),
                  inputs=(Binding("promoted_candidates", "promoted_candidates", "stage",
                                  "promote", "promoted_candidates"),
                          Binding("qualification_report", "qualification_report", "stage",
                                  "qualify", "qualification_report")),
                  outputs=(OutputDecl("comparison", "comparison"),)),
            Stage("report", "reporting", tool_id="transfer.report.v1", depends_on=("compare",),
                  inputs=(Binding("comparison", "comparison", "stage", "compare", "comparison"),),
                  outputs=(OutputDecl("workflow_report", "workflow_report"),)),
        ),
        verifier_requirements=(
            VerifierRequirement("independent-c3", "independent_propagation",
                                "departure_c3_km2_s2", tolerance=1e-9),
            VerifierRequirement("independent-arrival", "independent_propagation",
                                "arrival_epoch_mjd2000_utc", tolerance=1e-9),
            VerifierRequirement("independent-periapsis", "reference_solution",
                                "arrival_periapsis_km", tolerance=1e-9),
        ),
        metadata={"request_id": request.request_id, "origin": request.origin,
                  "destination": request.destination},
    )
    errors = validate_plan(plan, supported_tools=WORKFLOW_TOOLS)
    if errors:  # a generated plan must validate; this is a bug, not user input
        raise WorkflowError("generated workflow plan did not validate: "
                            + "; ".join(str(e) for e in errors), category="invalid_plan")
    return plan


def _policy_from_form(form: Mapping) -> PromotionPolicy:
    max_promoted = form.get("max_promoted", 3)
    if isinstance(max_promoted, bool) or not isinstance(max_promoted, int) or max_promoted < 1:
        raise WorkflowError(f"form 'max_promoted' {max_promoted!r}: expected an int >= 1",
                            category="invalid_form")
    rank_by = form.get("rank_by", "c3")
    if rank_by not in RANK_KEYS:
        raise WorkflowError(f"form 'rank_by' {rank_by!r}: expected one of {list(RANK_KEYS)}",
                            category="invalid_form")
    for key in ("require_high_fidelity", "require_converged"):
        if key in form and not isinstance(form[key], bool):
            raise WorkflowError(f"form {key!r}: expected a bool, got {form[key]!r}",
                                category="invalid_form")
    return PromotionPolicy(
        max_promoted=max_promoted, rank_by=rank_by,
        require_high_fidelity=form.get("require_high_fidelity", True),
        require_converged=form.get("require_converged", True))


@dataclass(frozen=True)
class WorkflowDraft:
    """A built but unapproved workflow: the request and its plan."""

    request: TransferRequest
    plan: MissionPlan
    policy: PromotionPolicy = field(default_factory=PromotionPolicy)


def build_workflow(form: Mapping) -> WorkflowDraft:
    """Build a :class:`TransferRequest` and workflow :class:`MissionPlan` from a no-code form.

    Unknown form keys are rejected (a typo is not a default). Omitted
    windows and bounds fall back to the E19-01 ``preset_request``;
    explicit ``None`` clears a bound. Unsupported destinations and
    pairs raise :class:`WorkflowError` with
    ``category="unsupported_destination"``.
    """
    if not isinstance(form, Mapping):
        raise WorkflowError(f"form must be a mapping, got {type(form).__name__}",
                            category="invalid_form")
    unknown = sorted(set(form) - _FORM_KEYS)
    if unknown:
        raise WorkflowError(f"form has unknown keys {unknown}; allowed: {sorted(_FORM_KEYS)}",
                            category="invalid_form")
    policy = _policy_from_form(form)
    request = _build_request(form)
    plan = _build_plan(request, form)
    return WorkflowDraft(request=request, plan=plan, policy=policy)


# -------------------------------------------------------------------- review
@dataclass(frozen=True)
class _ToolDeclaration:
    description: str
    cost_class: str
    deterministic: bool
    replay_tolerance: float
    domain: tuple  # ((name, lower, upper), ...)
    assumptions: tuple
    inputs: tuple
    outputs: tuple


#: Applicability declarations for the workflow tools. The workflow
#: executor is ``run_workflow`` (injected data, not an E14 tool call),
#: so these declarations serve the E18 review surface only.
TOOL_DECLARATIONS: Mapping[str, _ToolDeclaration] = {
    "transfer.screen.v1": _ToolDeclaration(
        "Screen candidates against the transfer request with assess_candidate.",
        "cheap", True, 0.0, (),
        ("low-cost tier: window membership and binding constraint bounds only",
         "no propagation, no ephemeris"), ("request_id",), ("screened_candidates",)),
    "transfer.promote.v1": _ToolDeclaration(
        "Promote screened candidates through the injected high-fidelity propagator.",
        "expensive", True, 0.0, (),
        ("propagation is injected; this stage invents no dynamics",
         "promoted arcs are re-assessed against the same request"), ("screened_candidates",),
        ("promoted_candidates",)),
    "transfer.qualify.v1": _ToolDeclaration(
        "Qualify the launch-window search against the independent reference.",
        "expensive", True, 1e-9, (),
        ("frozen observables and assessments are re-implemented independently",
         "grid resolution is qualified coarse versus fine"), ("promoted_candidates",),
        ("qualification_report",)),
    "transfer.compare.v1": _ToolDeclaration(
        "Compare promoted candidates with the independent reference.",
        "cheap", True, 1e-9, (),
        ("comparison uses orbitopt.astro.qualification reference functions"), ("promoted_candidates",),
        ("comparison",)),
    "transfer.report.v1": _ToolDeclaration(
        "Seal the workflow run as a replayable bundle.", "trivial", True, 0.0, (),
        ("the report digest binds the plan, request and screening evidence"), ("comparison",),
        ("workflow_report",)),
}


def review_workflow_plan(plan: MissionPlan) -> ReviewReport:
    """The E18 deterministic review of a workflow plan.

    Validity comes from :func:`~orbitopt.mission.plan.validate_plan`
    against :data:`WORKFLOW_TOOLS`; applicability from
    :data:`TOOL_DECLARATIONS`; budgets and missing requirements from
    the E18 review helpers. Render with
    :func:`~orbitopt.mission.review.render_review_report`.
    """
    from orbitopt.mission.review import _budgets, _missing_requirements

    errors = tuple(ReviewIssue(e.code.value, e.path, e.message)
                   for e in validate_plan(plan, supported_tools=WORKFLOW_TOOLS))
    applicability = []
    for stage in plan.stages:
        if stage.tool_id is None:
            applicability.append(Applicability(stage.id, None, "tool_less"))
            continue
        decl = TOOL_DECLARATIONS.get(stage.tool_id)
        if decl is None:
            applicability.append(Applicability(stage.id, stage.tool_id, "unregistered"))
        else:
            applicability.append(Applicability(
                stage.id, stage.tool_id, "applicable", decl.cost_class, decl.deterministic,
                decl.replay_tolerance,
                {name: {"lower": lo, "upper": hi} for name, lo, hi in decl.domain},
                decl.assumptions, decl.inputs, decl.outputs))
    budgets, unused = _budgets(plan)
    return ReviewReport(plan.id, not errors, errors, tuple(applicability), budgets, unused,
                        _missing_requirements(plan))


def edit_workflow_plan(doc: Mapping, edits: Iterable[PlanEdit]) -> PlanDraft:
    """Edit a workflow plan document through the E18 :class:`PlanDraft`.

    Every edit re-validates against :data:`WORKFLOW_TOOLS` and drops a
    stale approval; ``draft.digest`` is the IR digest approval binds to.
    """
    draft = PlanDraft.start(doc, supported_tools=WORKFLOW_TOOLS)
    for edit in edits:
        draft = draft.apply(edit)
    return draft


def approve_workflow_plan(plan: MissionPlan, approver: str, approved_at: str, *,
                          expected_digest: str | None = None, expires_at: str | None = None,
                          note: str = "") -> MissionPlan:
    """Approve a workflow plan bound to its resolved digest (E18-04).

    Delegates to :func:`~orbitopt.mission.review.approve_resolved`
    against :data:`WORKFLOW_TOOLS`; an ``expected_digest`` that does
    not match the plan's current digest is refused, and an edited plan
    can be re-approved.
    """
    return approve_resolved(plan, approver, approved_at, expected_digest=expected_digest,
                            supported_tools=WORKFLOW_TOOLS, expires_at=expires_at, note=note)


# --------------------------------------------------------------------- run
@dataclass(frozen=True)
class CandidateComparison:
    """Independent-reference comparison for one promoted candidate."""

    candidate_id: str
    assessments_agree: bool
    observable_mismatches: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "observable_mismatches", tuple(self.observable_mismatches))

    @property
    def passed(self) -> bool:
        return self.assessments_agree and not self.observable_mismatches

    def to_document(self) -> dict:
        return {"candidate_id": self.candidate_id,
                "assessments_agree": self.assessments_agree,
                "observable_mismatches": [dict(m) for m in self.observable_mismatches],
                "passed": self.passed}


@dataclass(frozen=True)
class WorkflowReport:
    """One approved workflow run: screening evidence, qualification
    (when an evaluator was supplied) and the independent-reference
    comparison of every promoted candidate."""

    request_id: str
    plan_id: str
    plan_digest: str
    mode: str  # "candidates" | "evaluator"
    screening: Any  # orbitopt.astro.screening.ScreeningReport
    qualification: Any = None  # orbitopt.astro.qualification.QualificationReport | None
    comparison: tuple = ()
    digest: str = ""

    def __post_init__(self):
        object.__setattr__(self, "comparison", tuple(self.comparison))
        if not self.digest:
            object.__setattr__(self, "digest", self.compute_digest())

    @property
    def promoted(self) -> tuple:
        return self.screening.promoted

    @property
    def passed(self) -> bool:
        return bool(self.screening.promoted) and all(c.passed for c in self.comparison) \
            and (self.qualification is None or self.qualification.passed)

    def compute_digest(self) -> str:
        body = self.to_document()
        body.pop("digest", None)
        return canonical_digest(body)

    def to_document(self) -> dict:
        return {
            "schema_version": WORKFLOW_SCHEMA_VERSION,
            "artifact_kind": WORKFLOW_REPORT_KIND,
            "request_id": self.request_id, "plan_id": self.plan_id,
            "plan_digest": self.plan_digest, "mode": self.mode,
            "screening": self.screening.to_document(),
            "qualification": None if self.qualification is None else self.qualification.to_document(),
            "comparison": [c.to_document() for c in self.comparison],
            "digest": self.digest,
        }

    @classmethod
    def from_document(cls, doc: Any) -> "WorkflowReport":
        if not isinstance(doc, Mapping) or doc.get("schema_version") != WORKFLOW_SCHEMA_VERSION \
                or doc.get("artifact_kind") != WORKFLOW_REPORT_KIND:
            raise WorkflowError(
                f"workflow report: schema_version={doc.get('schema_version') if isinstance(doc, Mapping) else None!r} "
                f"artifact_kind={doc.get('artifact_kind') if isinstance(doc, Mapping) else None!r}; expected "
                f"{WORKFLOW_SCHEMA_VERSION!r} / {WORKFLOW_REPORT_KIND!r}", category="invalid_bundle")
        stored_digest = doc.get("digest")
        if not isinstance(stored_digest, str) or not stored_digest:
            raise WorkflowError("workflow report is missing a non-empty digest",
                                category="digest_mismatch")
        try:
            mode = doc["mode"]
            if mode not in ("candidates", "evaluator"):
                raise ValueError(f"invalid mode {mode!r}")
            screening = screening_report_from_document(doc["screening"])
            qualification = None if doc.get("qualification") is None \
                else qualification_report_from_document(doc["qualification"])
            comparisons = []
            for c in doc.get("comparison", ()):
                if not isinstance(c, Mapping) or not isinstance(c.get("assessments_agree"), bool):
                    raise ValueError("comparison entry must be a mapping with bool assessments_agree")
                comp = CandidateComparison(
                    candidate_id=c["candidate_id"],
                    assessments_agree=c["assessments_agree"],
                    observable_mismatches=tuple(c["observable_mismatches"]))
                if "passed" in c and (not isinstance(c["passed"], bool) or c["passed"] != comp.passed):
                    raise ValueError(f"comparison {comp.candidate_id!r} passed flag disagrees with content")
                comparisons.append(comp)
            report = cls(request_id=doc["request_id"], plan_id=doc["plan_id"],
                         plan_digest=doc["plan_digest"], mode=mode,
                         screening=screening, qualification=qualification,
                         comparison=tuple(comparisons),
                         digest=stored_digest)
        except (KeyError, TypeError, ValueError) as exc:
            raise WorkflowError(f"workflow report is malformed: {exc}", category="invalid_bundle") from None
        if report.screening.request_id != report.request_id:
            raise WorkflowError("workflow report screening request_id disagrees with report",
                                category="invalid_bundle")
        if report.qualification is not None and report.qualification.request_id != report.request_id:
            raise WorkflowError("workflow report qualification request_id disagrees with report",
                                category="invalid_bundle")
        if [c.candidate_id for c in report.comparison] != [p.candidate.candidate_id for p in report.screening.promoted]:
            raise WorkflowError("workflow report comparison ids disagree with promoted candidates",
                                category="invalid_bundle")
        if report.digest != report.compute_digest():
            raise WorkflowError("workflow report digest does not match its content",
                                category="digest_mismatch")
        if report.plan_digest != doc["plan_digest"]:
            raise WorkflowError("workflow report plan_digest mismatch", category="digest_mismatch")
        return report


def _validate_plan_for_run(request: TransferRequest, plan: MissionPlan) -> None:
    errors = validate_plan(plan, supported_tools=WORKFLOW_TOOLS)
    if errors:
        raise WorkflowError("invalid workflow plan:\n"
                            + "\n".join(f"  {e}" for e in errors), category="invalid_plan")
    kinds = tuple(stage.kind for stage in plan.stages)
    if kinds != STAGE_KINDS:
        raise WorkflowError(f"workflow plan stages must be {STAGE_KINDS} in order, got {kinds}",
                            category="invalid_plan")
    if plan.metadata.get("request_id") != request.request_id:
        raise WorkflowError(
            f"plan is for request {plan.metadata.get('request_id')!r}, not {request.request_id!r}",
            category="invalid_plan")


def _materialize_candidates(candidates: Any) -> tuple:
    if candidates is None or isinstance(candidates, (str, bytes)):
        raise WorkflowError("no candidate data supplied", category="unavailable_data")
    try:
        materialized = tuple(candidates)
    except TypeError:
        raise WorkflowError(f"candidates must be an iterable, got {type(candidates).__name__}",
                            category="unavailable_data") from None
    if not materialized:
        raise WorkflowError("candidate data is empty: no candidates to screen",
                            category="unavailable_data")
    for candidate in materialized:
        if not isinstance(candidate, TransferCandidate):
            raise WorkflowError(f"expected TransferCandidate, got {type(candidate).__name__}",
                                category="unavailable_data")
    return materialized


def run_workflow(request: TransferRequest, plan: MissionPlan, *,
                 candidates: Iterable[TransferCandidate] | None = None,
                 evaluator=None, propagator=None, policy: PromotionPolicy | None = None,
                 qualification_steps: Mapping | None = None,
                 require_approval: bool = True) -> WorkflowReport:
    """Execute an approved workflow plan against injected data only.

    ``candidates`` (a list of :class:`TransferCandidate`) is the data
    source; when omitted, ``evaluator`` (E19-03) generates candidates
    on the coarse qualification grid first. With an evaluator,
    qualification runs at coarse and fine resolution; without one the
    report records ``qualification=None``. A policy requiring high
    fidelity with no ``propagator`` is refused as
    ``unavailable_data`` -- this function never fetches ephemerides
    or calls a provider.
    """
    if not isinstance(request, TransferRequest):
        raise WorkflowError(f"expected a TransferRequest, got {type(request).__name__}",
                            category="invalid_request")
    if not isinstance(plan, MissionPlan):
        raise WorkflowError(f"expected a MissionPlan, got {type(plan).__name__}",
                            category="invalid_plan")
    _validate_plan_for_run(request, plan)
    if require_approval and not is_approved(plan, supported_tools=WORKFLOW_TOOLS):
        raise WorkflowError("workflow plan is not approved; approve it with "
                            "approve_workflow_plan before running", category="unapproved_plan")
    policy = PromotionPolicy() if policy is None else policy
    if not isinstance(policy, PromotionPolicy):
        raise WorkflowError(f"expected a PromotionPolicy, got {type(policy).__name__}",
                            category="invalid_form")
    if policy.require_high_fidelity and propagator is None:
        raise WorkflowError("promotion policy requires high-fidelity propagation but no "
                            "propagator was supplied -- inject one, or use a policy with "
                            "require_high_fidelity=False", category="unavailable_data")
    steps = dict(DEFAULT_QUALIFICATION_STEPS)
    if qualification_steps is not None:
        steps.update(qualification_steps)

    try:
        if candidates is not None:
            input_candidates, mode = _materialize_candidates(candidates), "candidates"
        elif evaluator is not None:
            search = search_launch_window(
                request, evaluator,
                departure_step_days=steps["coarse_departure_step_days"],
                tof_step_days=steps["coarse_tof_step_days"])
            input_candidates = search.feasible_candidates
            if not input_candidates:
                raise WorkflowError(
                    "evaluator produced no feasible candidates on the coarse grid "
                    f"({search.n_arrival_failures} arrival failure(s), "
                    f"{search.n_infeasible} infeasible)", category="unavailable_data")
            mode = "evaluator"
        else:
            raise WorkflowError("no data to screen: pass candidates=... or evaluator=...",
                                category="unavailable_data")
        screening = screen_and_promote(request, input_candidates, policy=policy,
                                       propagator=propagator)
        qualification = None
        if evaluator is not None:
            qualification = qualify_launch_window(request, evaluator, **steps)
    except WorkflowError:
        raise
    except (ScreeningError, TransferContractError, ValueError) as exc:
        raise WorkflowError(str(exc), category="invalid_request") from None

    comparison = tuple(
        CandidateComparison(
            candidate_id=p.candidate.candidate_id,
            assessments_agree=compare_assessments(p.candidate, request),
            observable_mismatches=tuple(m.to_document()
                                        for m in compare_frozen_observables(p.candidate, request)))
        for p in screening.promoted)
    return WorkflowReport(request_id=request.request_id, plan_id=plan.id,
                          plan_digest=plan.digest(), mode=mode, screening=screening,
                          qualification=qualification, comparison=comparison)


# --------------------------------------------------------------- comparison
@dataclass(frozen=True)
class WorkflowComparison:
    """Two workflow runs side by side: promoted sets, best C3 and qualification."""

    request_id_a: str
    request_id_b: str
    plan_digest_a: str
    plan_digest_b: str
    promoted_a: tuple
    promoted_b: tuple
    same_promoted: bool
    best_c3_a: float | None
    best_c3_b: float | None
    best_c3_delta: float | None  # b minus a
    qualification_a: bool | None
    qualification_b: bool | None
    qualification_agreed: bool

    @property
    def identical(self) -> bool:
        return (self.request_id_a == self.request_id_b and self.plan_digest_a == self.plan_digest_b
                and self.same_promoted and self.best_c3_delta in (None, 0.0)
                and self.qualification_agreed)

    def to_document(self) -> dict:
        return {"request_id_a": self.request_id_a, "request_id_b": self.request_id_b,
                "plan_digest_a": self.plan_digest_a, "plan_digest_b": self.plan_digest_b,
                "promoted_a": list(self.promoted_a), "promoted_b": list(self.promoted_b),
                "same_promoted": self.same_promoted, "best_c3_a": self.best_c3_a,
                "best_c3_b": self.best_c3_b, "best_c3_delta": self.best_c3_delta,
                "qualification_a": self.qualification_a, "qualification_b": self.qualification_b,
                "qualification_agreed": self.qualification_agreed,
                "identical": self.identical}


def _best_c3(report: WorkflowReport) -> float | None:
    costs = [(p.candidate.c3_km2_s2, p.candidate.candidate_id) for p in report.promoted]
    return min(costs)[0] if costs else None


def compare_workflow_reports(a: WorkflowReport, b: WorkflowReport) -> WorkflowComparison:
    """Compare two workflow runs: same promoted ids, best-C3 delta, qualification verdicts."""
    if not isinstance(a, WorkflowReport) or not isinstance(b, WorkflowReport):
        raise WorkflowError("compare_workflow_reports: expected two WorkflowReport objects",
                            category="invalid_form")
    promoted_a = tuple(p.candidate.candidate_id for p in a.promoted)
    promoted_b = tuple(p.candidate.candidate_id for p in b.promoted)
    qual_a = None if a.qualification is None else a.qualification.passed
    qual_b = None if b.qualification is None else b.qualification.passed
    return WorkflowComparison(
        request_id_a=a.request_id, request_id_b=b.request_id,
        plan_digest_a=a.plan_digest, plan_digest_b=b.plan_digest,
        promoted_a=promoted_a, promoted_b=promoted_b,
        same_promoted=promoted_a == promoted_b,
        best_c3_a=_best_c3(a), best_c3_b=_best_c3(b),
        best_c3_delta=None if _best_c3(a) is None or _best_c3(b) is None else _best_c3(b) - _best_c3(a),
        qualification_a=qual_a, qualification_b=qual_b,
        qualification_agreed=qual_a == qual_b)


# ------------------------------------------------------------------- bundle
def workflow_bundle(report: WorkflowReport, plan: MissionPlan,
                    request: TransferRequest) -> dict:
    """The sealed bundle: plan, request, input candidates and report.

    Input candidates are the screened records, in input order, so a
    replay screens exactly the data the run screened. The policy is
    carried in the screening report document.
    """
    if not isinstance(report, WorkflowReport):
        raise WorkflowError("workflow_bundle: expected a WorkflowReport", category="invalid_form")
    if not isinstance(plan, MissionPlan):
        raise WorkflowError("workflow_bundle: expected a MissionPlan", category="invalid_form")
    if not isinstance(request, TransferRequest):
        raise WorkflowError("workflow_bundle: expected a TransferRequest", category="invalid_form")
    return {
        "schema_version": WORKFLOW_SCHEMA_VERSION,
        "artifact_kind": WORKFLOW_BUNDLE_KIND,
        "plan": plan.to_dict(),
        "request": request.to_document(),
        "inputs": {"candidates": [s.candidate.to_document()
                                  for s in report.screening.screened]},
        "report": report.to_document(),
    }


def write_workflow_bundle(report: WorkflowReport, plan: MissionPlan,
                          request: TransferRequest, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(workflow_bundle(report, plan, request), indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    return path


def _load_bundle(source) -> dict:
    if isinstance(source, (str, Path)):
        try:
            doc = json.loads(Path(source).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise WorkflowError(f"cannot load workflow bundle {source}: {exc}",
                                category="invalid_bundle") from None
    else:
        doc = source
    if not isinstance(doc, Mapping) or doc.get("schema_version") != WORKFLOW_SCHEMA_VERSION \
            or doc.get("artifact_kind") != WORKFLOW_BUNDLE_KIND:
        raise WorkflowError(
            f"workflow bundle: schema_version={doc.get('schema_version') if isinstance(doc, Mapping) else None!r} "
            f"artifact_kind={doc.get('artifact_kind') if isinstance(doc, Mapping) else None!r}; expected "
            f"{WORKFLOW_SCHEMA_VERSION!r} / {WORKFLOW_BUNDLE_KIND!r}", category="invalid_bundle")
    return dict(doc)


@dataclass(frozen=True)
class ReplayCheck:
    name: str
    passed: bool
    detail: str = ""

    def to_document(self) -> dict:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}


@dataclass(frozen=True)
class WorkflowReplayResult:
    """Offline replay verdict: screening and comparison re-derived, qualification sealed."""

    request_id: str
    plan_id: str
    plan_digest: str
    checks: tuple
    qualification_replayed: bool = False

    @property
    def verdict(self) -> str:
        return "passed" if self.checks and all(c.passed for c in self.checks) else "failed"

    def to_document(self) -> dict:
        return {"request_id": self.request_id, "plan_id": self.plan_id,
                "plan_digest": self.plan_digest,
                "checks": [c.to_document() for c in self.checks],
                "qualification_replayed": self.qualification_replayed,
                "verdict": self.verdict}


def replay_workflow_bundle(source) -> WorkflowReplayResult:
    """Replay a sealed bundle offline: no evaluator, propagator or network.

    Re-parses the plan (against :data:`WORKFLOW_TOOLS`) and request
    (recomputing cited constants and the qualified pair), re-screens
    the stored input candidates, and re-runs the E19-03 independent
    comparison on every promoted candidate. Qualification is re-parsed
    and bound to the request but not re-run -- it needs the evaluator;
    the result records ``qualification_replayed=False``. Mismatches
    against the sealed report are failed checks, not exceptions;
    unparseable bundles raise :class:`WorkflowError`.
    """
    doc = _load_bundle(source)
    try:
        plan = parse_plan(doc["plan"], supported_tools=WORKFLOW_TOOLS)
    except (KeyError, TypeError, InvalidPlanError) as exc:
        raise WorkflowError(f"workflow bundle plan is invalid: {exc}", category="invalid_bundle") from None
    try:
        request = TransferRequest.from_document(doc["request"])
    except (KeyError, TypeError, TransferContractError) as exc:
        raise WorkflowError(f"workflow bundle request is invalid: {exc}", category="invalid_bundle") from None
    try:
        report = WorkflowReport.from_document(doc["report"])
    except WorkflowError as exc:
        # A tampered report is a failed replay, not a crash: the plan and
        # request parsed, so say exactly which sealed evidence broke.
        return WorkflowReplayResult(request_id=request.request_id, plan_id=plan.id,
                                    plan_digest=plan.digest(),
                                    checks=(ReplayCheck("report_digest", False, str(exc)),),
                                    qualification_replayed=False)
    except (KeyError, TypeError) as exc:
        raise WorkflowError(f"workflow bundle report is malformed: {exc}", category="invalid_bundle") from None
    try:
        input_candidates = tuple(TransferCandidate.from_document(c)
                                 for c in doc["inputs"]["candidates"])
    except (KeyError, TypeError, TransferContractError) as exc:
        raise WorkflowError(f"workflow bundle inputs are invalid: {exc}", category="invalid_bundle") from None

    checks: list[ReplayCheck] = []
    checks.append(ReplayCheck(
        "plan_digest", plan.digest() == report.plan_digest and plan.id == report.plan_id,
        f"plan {plan.id!r} digest {plan.digest()} vs report {report.plan_id!r} {report.plan_digest}"))
    checks.append(ReplayCheck(
        "request_binding", plan.metadata.get("request_id") == request.request_id
        == report.request_id,
        f"plan {plan.metadata.get('request_id')!r}, request {request.request_id!r}, "
        f"report {report.request_id!r}"))
    checks.append(ReplayCheck(
        "inputs_match_screened",
        input_candidates == tuple(s.candidate for s in report.screening.screened),
        f"{len(input_candidates)} input candidate(s) vs "
        f"{len(report.screening.screened)} screened record(s)"))
    try:
        replayed = screen_candidates(request, input_candidates,
                                     rank_by=report.screening.policy.rank_by)
        screening_ok = len(replayed) == len(report.screening.screened) and all(
            r.candidate.candidate_id == s.candidate.candidate_id
            and r.assessment.feasible == s.assessment.feasible
            and r.rank == s.rank and r.cost == s.cost
            and {(v.constraint, v.limit, v.actual) for v in r.assessment.violations}
            == {(v.constraint, v.limit, v.actual) for v in s.assessment.violations}
            for r, s in zip(replayed, report.screening.screened))
        if screening_ok and not report.screening.policy.require_high_fidelity:
            replayed_full = screen_and_promote(request, input_candidates,
                                               policy=report.screening.policy)
            screening_ok = replayed_full == report.screening
        checks.append(ReplayCheck(
            "screening_rederived", screening_ok,
            "re-screened assessments, ranks and costs match the sealed screening report"))
    except (ScreeningError, TransferContractError) as exc:
        checks.append(ReplayCheck("screening_rederived", False, str(exc)))
    for promoted in report.promoted:
        candidate = promoted.candidate
        try:
            reassessed = assess_candidate(candidate, request)
            indep_ok = (reassessed.feasible
                        and compare_assessments(candidate, request)
                        and not compare_frozen_observables(candidate, request))
            detail = "production and independent reference agree on assessment and frozen observables"
        except (TransferContractError, QualificationError) as exc:
            indep_ok = False
            detail = str(exc)
        checks.append(ReplayCheck(
            f"independent_reference:{candidate.candidate_id}", indep_ok, detail))
    if report.qualification is not None:
        checks.append(ReplayCheck(
            "qualification_sealed",
            report.qualification.request_id == request.request_id,
            f"qualification for {report.qualification.request_id!r} passed={report.qualification.passed} "
            "(sealed: re-parsed, not re-run -- it needs the evaluator)"))
    else:
        checks.append(ReplayCheck("qualification_sealed", True,
                                  "run had no evaluator; no qualification was sealed"))
    return WorkflowReplayResult(request_id=request.request_id, plan_id=plan.id,
                                plan_digest=plan.digest(), checks=tuple(checks),
                                qualification_replayed=False)


__all__ = [
    "DEFAULT_QUALIFICATION_STEPS", "STAGE_KINDS", "TOOL_DECLARATIONS",
    "WORKFLOW_BUNDLE_KIND", "WORKFLOW_REPORT_KIND", "WORKFLOW_SCHEMA_VERSION",
    "WORKFLOW_TOOLS", "CandidateComparison", "ReplayCheck", "WorkflowComparison",
    "WorkflowDraft", "WorkflowError", "WorkflowReplayResult", "WorkflowReport",
    "approve_workflow_plan", "build_workflow", "compare_workflow_reports",
    "edit_workflow_plan", "replay_workflow_bundle", "review_workflow_plan",
    "run_workflow", "workflow_bundle", "write_workflow_bundle",
]
