"""Natural-language plan review and approval (E18-04), on top of E18-02.

``draft_plan`` turns a statement into a :class:`~orbitopt.mission.plan.MissionPlan`
through an E14 :class:`~orbitopt.agent.providers.ChatProvider` and the E14
tool registry. The model never writes IR directly: it returns a structured
draft against :data:`REVIEW_OUTPUT_SCHEMA`, the draft is checked
deterministically (missing requirements, unknown tools), then parsed with
:func:`~orbitopt.mission.plan.parse_plan` against the registry's tool ids.
IR errors go back to the model as one repair turn each, as in the E14
compiler; a draft the model itself flags, or one with a missing requirement,
comes back as :class:`NeedsClarification`, not as a guessed plan.

``review_plan`` is the deterministic half, usable with no provider at all:
it validates a plan against a registry, reports per-stage applicability
(applicable, tool-less, unregistered, or inapplicable -- a registered tool
whose bindings miss a required input, name an unknown input, break the
input schema, fall outside the domain, or declare an output the tool does
not return, with the spec's cost class, domain and assumptions) and
per-kind resource budgets (stage requirements summed against the matching
plan budget). A parsed draft that is inapplicable gets repair turns, then
comes back as :class:`NeedsClarification` when only a required input is
missing and as :class:`Unsupported` otherwise. ``render_review_report`` is
the display form of that report, including the tools' assumptions.
Approval is :func:`approve_resolved`: it re-validates
and binds :func:`~orbitopt.mission.plan.approve` to the plan's current
digest, optionally requiring a caller-supplied ``expected_digest`` so an
approval cannot be taken on a plan that was edited after it was reviewed.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from jsonschema import Draft202012Validator

from orbitopt.agent.providers import LLMProvider, Message, ProviderError, StructuredOutputError, Usage
from orbitopt.mission.plan import (
    _UNSET,
    InvalidPlanError,
    MissionPlan,
    approve,
    parse_plan,
    validate_approval,
    validate_plan,
)
from orbitopt.optimization.units import UnitError, parse_unit

DEFAULT_MAX_TOKENS = 4096
MAX_REPAIR_ROUNDS = 2

QUESTION_KINDS = ("missing_requirement", "ambiguity", "unsupported_tool", "other")
UNSUPPORTED_CATEGORIES = ("unsupported_tool", "missing_requirement", "other")

REVIEW_OUTPUT_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "required": ["status", "plan", "questions", "assumptions", "unsupported_reason"],
    "properties": {
        "status": {"enum": ["draft", "needs_clarification", "unsupported"]},
        "plan": {"anyOf": [{"type": "null"}, {"type": "object", "additionalProperties": True}]},
        "questions": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["kind", "text"],
            "properties": {"kind": {"enum": list(QUESTION_KINDS)}, "text": {"type": "string"},
                           "about": {"type": "string"}}}},
        "assumptions": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["about", "text"],
            "properties": {"about": {"type": "string"}, "text": {"type": "string"}}}},
        "unsupported_reason": {"anyOf": [{"type": "null"}, {
            "type": "object", "additionalProperties": False, "required": ["category", "explanation"],
            "properties": {"category": {"enum": list(UNSUPPORTED_CATEGORIES)},
                           "explanation": {"type": "string"}}}]},
    },
}


# --------------------------------------------------------------------- outcomes
@dataclass(frozen=True)
class Question:
    kind: str
    text: str
    about: str = ""


@dataclass(frozen=True)
class Assumption:
    about: str
    text: str


@dataclass(frozen=True)
class UnsupportedReason:
    category: str
    explanation: str


@dataclass(frozen=True)
class ReviewIssue:
    """One deterministic finding: a JSON-pointer path, a code, a message."""

    code: str
    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path or '/'}: [{self.code}] {self.message}"


@dataclass(frozen=True)
class Applicability:
    """Whether one stage's tool applies: registered in the registry, or not."""

    stage_id: str
    tool_id: str | None
    status: str  # "applicable" | "tool_less" | "unregistered" | "inapplicable"
    cost_class: str | None = None
    deterministic: bool | None = None
    replay_tolerance: float | None = None
    domain: Mapping[str, Any] = field(default_factory=dict)
    assumptions: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    issues: tuple[ReviewIssue, ...] = ()
    required_inputs: tuple[str, ...] = ()
    missing_required: tuple[str, ...] = ()
    unknown_inputs: tuple[str, ...] = ()

    def to_dict(self) -> dict:
        return {"stage_id": self.stage_id, "tool_id": self.tool_id, "status": self.status,
                "cost_class": self.cost_class, "deterministic": self.deterministic,
                "replay_tolerance": self.replay_tolerance, "domain": dict(self.domain),
                "assumptions": list(self.assumptions), "inputs": list(self.inputs),
                "outputs": list(self.outputs),
                "issues": [asdict(i) for i in self.issues],
                "required_inputs": list(self.required_inputs),
                "missing_required": list(self.missing_required),
                "unknown_inputs": list(self.unknown_inputs)}


@dataclass(frozen=True)
class BudgetRow:
    """Stage requirements summed by (kind, unit) against the matching plan budget."""

    kind: str
    unit: str
    required: float
    budget_name: str | None
    limit: float | None
    status: str  # "within_budget" | "over_budget" | "no_budget" | "unit_mismatch"

    def to_dict(self) -> dict:
        return {"kind": self.kind, "unit": self.unit, "required": self.required,
                "budget_name": self.budget_name, "limit": self.limit, "status": self.status}


@dataclass(frozen=True)
class ReviewReport:
    """The deterministic review of one plan: validity, applicability, budgets, gaps."""

    plan_id: str
    valid: bool
    errors: tuple[ReviewIssue, ...]
    applicability: tuple[Applicability, ...]
    budgets: tuple[BudgetRow, ...]
    unused_budgets: tuple[str, ...]
    missing: tuple[ReviewIssue, ...]
    assumptions: tuple[Assumption, ...] = ()

    def to_dict(self) -> dict:
        return {"plan_id": self.plan_id, "valid": self.valid,
                "errors": [asdict(e) for e in self.errors],
                "applicability": [a.to_dict() for a in self.applicability],
                "budgets": [b.to_dict() for b in self.budgets],
                "unused_budgets": list(self.unused_budgets),
                "missing": [asdict(m) for m in self.missing],
                "assumptions": [asdict(a) for a in self.assumptions]}

    @property
    def ok(self) -> bool:
        return self.valid and not self.missing and all(
            a.status in ("applicable", "tool_less") for a in self.applicability) and all(
            b.status == "within_budget" for b in self.budgets)


@dataclass(frozen=True)
class Drafted:
    """A plan that parsed and validated, with its deterministic review."""

    plan: MissionPlan
    assumptions: tuple[Assumption, ...]
    report: ReviewReport
    usage: Usage
    attempts: int
    outcome: str = "drafted"


@dataclass(frozen=True)
class NeedsClarification:
    questions: tuple[Question, ...]
    draft: Mapping[str, Any] | None = None
    usage: Usage = Usage(0, 0, 0)
    attempts: int = 0
    outcome: str = "needs_clarification"


@dataclass(frozen=True)
class Unsupported:
    reason: UnsupportedReason
    usage: Usage = Usage(0, 0, 0)
    attempts: int = 0
    outcome: str = "unsupported"


@dataclass(frozen=True)
class ReviewFailed:
    errors: tuple[ReviewIssue, ...]
    raw: str | None = None
    usage: Usage = Usage(0, 0, 0)
    attempts: int = 0
    outcome: str = "review_failed"


ReviewOutcome = Drafted | NeedsClarification | Unsupported | ReviewFailed


# ------------------------------------------------------------------ deterministic review
def _registry_ids(registry) -> frozenset[str]:
    if registry is None:
        from orbitopt.agent.tools import builtin_registry
        registry = builtin_registry()
    return frozenset(spec.tool_id for spec in registry.list())


# Plan binding types that may supply a JSON Schema input type. An integer is
# a number, so it may supply a "number" input; nothing supplies "integer"
# except an integer binding.
_PLAN_TYPES_FOR: Mapping[str, frozenset[str]] = {
    "number": frozenset({"number", "integer"}),
    "integer": frozenset({"integer"}),
    "string": frozenset({"text", "string"}),
    "boolean": frozenset({"boolean"}),
    "array": frozenset({"array"}),
    "object": frozenset({"object"}),
}
CLARIFICATION_ISSUE_CODES = frozenset({"missing_required_input"})
"""Applicability issues that ask the user for a value, not a capability refusal."""


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _outside_domain(value: Any, interval) -> bool:
    values = value if isinstance(value, (list, tuple)) else (value,)
    return any(_is_number(v) and not interval.contains(v) for v in values)


def _check_stage_applicability(stage, spec, index: int) -> Applicability:
    """Whether ``stage``'s bindings conform to ``spec``'s typed contract.

    Registered is not applicable: every required input must be bound, every
    bound name must be a declared input, a constant must satisfy the input
    schema and the declared domain (never extrapolated), a binding's plan
    type must match the JSON type, and a declared output must be one the
    tool returns. Each failure is a :class:`ReviewIssue` with a code the
    drafter can repair or the reviewer can report explicitly.
    """
    properties = spec.input_schema.get("properties", {}) if isinstance(spec.input_schema, Mapping) else {}
    required = tuple(spec.input_schema.get("required", ())) if isinstance(spec.input_schema, Mapping) else ()
    bound = {b.name for b in stage.inputs if isinstance(b.name, str)}
    missing_required = tuple(name for name in required if name not in bound)
    unknown_inputs = tuple(b.name for b in stage.inputs if isinstance(b.name, str) and b.name not in properties)
    issues: list[ReviewIssue] = [
        ReviewIssue("missing_required_input", f"/stages/{index}/inputs",
                    f"stage {stage.id!r} does not bind required input {name!r} of {spec.tool_id}")
        for name in missing_required]
    for j, binding in enumerate(stage.inputs):
        path = f"/stages/{index}/inputs/{j}"
        prop = properties.get(binding.name) if isinstance(binding.name, str) else None
        if prop is None:
            if isinstance(binding.name, str):
                issues.append(ReviewIssue("unknown_input", f"{path}/name",
                                          f"stage {stage.id!r} binds {binding.name!r}, which "
                                          f"{spec.tool_id} does not take"))
            continue
        prop_type = prop.get("type") if isinstance(prop, Mapping) else None
        if isinstance(prop_type, str) and prop_type in _PLAN_TYPES_FOR \
                and isinstance(binding.type, str) and binding.type not in _PLAN_TYPES_FOR[prop_type]:
            issues.append(ReviewIssue("input_type_mismatch", f"{path}/type",
                                      f"binding {binding.name!r} has type {binding.type!r} but "
                                      f"{spec.tool_id} expects a {prop_type} input"))
        if binding.kind == "constant" and binding.value is not _UNSET:
            if isinstance(prop, Mapping):
                problems = sorted(Draft202012Validator(prop).iter_errors(binding.value),
                                  key=lambda e: list(map(str, e.absolute_path)))
                if problems:
                    issues.append(ReviewIssue("invalid_input", f"{path}/value",
                                              f"constant {binding.name!r}={binding.value!r} violates "
                                              f"{spec.tool_id}'s input schema: {problems[0].message}"))
            interval = spec.domain.get(binding.name)
            if interval is not None and _outside_domain(binding.value, interval):
                issues.append(ReviewIssue("out_of_domain", f"{path}/value",
                                          f"constant {binding.name!r}={binding.value!r} is outside "
                                          f"{spec.tool_id}'s domain [{interval.lower}, {interval.upper}]"))
    out_properties = spec.output_schema.get("properties", {}) if isinstance(spec.output_schema, Mapping) else {}
    for j, output in enumerate(stage.outputs):
        if out_properties and isinstance(output.name, str) and output.name not in out_properties:
            issues.append(ReviewIssue("output_mismatch", f"/stages/{index}/outputs/{j}/name",
                                      f"stage {stage.id!r} declares output {output.name!r}, which "
                                      f"{spec.tool_id} does not return"))
    return Applicability(
        stage.id, stage.tool_id, "inapplicable" if issues else "applicable",
        spec.cost.cost_class, spec.deterministic, spec.replay_tolerance,
        {name: {"lower": interval.lower, "upper": interval.upper}
         for name, interval in spec.domain.items()},
        tuple(spec.assumptions),
        tuple(properties), tuple(out_properties),
        tuple(issues), required, missing_required, unknown_inputs)


def _applicability(plan: MissionPlan, registry) -> tuple[Applicability, ...]:
    if registry is None:
        from orbitopt.agent.tools import builtin_registry
        registry = builtin_registry()
    specs = {spec.tool_id: spec for spec in registry.list()}
    rows = []
    for index, stage in enumerate(plan.stages):
        if stage.tool_id is None:
            rows.append(Applicability(stage.id, None, "tool_less"))
            continue
        spec = specs.get(stage.tool_id)
        if spec is None:
            rows.append(Applicability(stage.id, stage.tool_id, "unregistered"))
            continue
        rows.append(_check_stage_applicability(stage, spec, index))
    return tuple(rows)


def _budgets(plan: MissionPlan) -> tuple[tuple[BudgetRow, ...], tuple[str, ...]]:
    """One row per requirement kind against its budget, in the budget's unit.

    Requirements of one kind are converted into the budget's unit and summed
    before the comparison (2 kg against a 1000 g budget is over budget).
    A requirement whose unit cannot be converted to the budget's (different
    dimension) makes the row ``unit_mismatch``, which is not ``ok``. Kinds
    with no budget are listed per unit as ``no_budget``.
    """
    by_kind: dict[str, list] = {}
    for stage in plan.stages:
        for req in stage.resources:
            by_kind.setdefault(req.kind, []).append(req)
    rows: list[BudgetRow] = []
    used: set[str] = set()
    for kind in sorted(by_kind):
        reqs = by_kind[kind]
        units = sorted({r.unit for r in reqs})
        match = next((b for b in plan.resources if b.kind == kind and b.unit in units), None) \
            or next((b for b in plan.resources if b.kind == kind), None)
        if match is None:
            for unit in units:
                rows.append(BudgetRow(kind, unit, sum(r.quantity for r in reqs if r.unit == unit),
                                      None, None, "no_budget"))
            continue
        used.add(match.name)
        required, mismatch = 0.0, False
        try:
            target = parse_unit(match.unit)
            for req in reqs:
                source = parse_unit(req.unit)
                if source.dims != target.dims:
                    mismatch = True
                    break
                required += req.quantity * source.scale / target.scale
        except UnitError:
            mismatch = True
        if mismatch:
            rows.append(BudgetRow(kind, "/".join(units), sum(r.quantity for r in reqs), match.name,
                                  match.limit, "unit_mismatch"))
        else:
            rows.append(BudgetRow(kind, match.unit, required, match.name, match.limit,
                                  "within_budget" if required <= match.limit else "over_budget"))
    return tuple(rows), tuple(b.name for b in plan.resources if b.name not in used)


def _missing_requirements(plan: MissionPlan) -> tuple[ReviewIssue, ...]:
    out: list[ReviewIssue] = []
    if not plan.verifier_requirements:
        out.append(ReviewIssue("no_verifier_requirement", "/verifier_requirements",
                               "no verifier requirement: the verifier has nothing independent to check"))
    # Tool-less stages and output-less stages are legal in the IR; they are
    # reported under applicability, not as missing requirements.
    for row in _budgets(plan)[0]:
        if row.status == "no_budget":
            out.append(ReviewIssue("requirement_without_budget", f"/resources",
                                   f"stages require {row.required:g} {row.kind} ({row.unit or 'count'}) "
                                   "but no resource budget covers it"))
    return tuple(out)


def review_plan(plan: MissionPlan, *, registry=None) -> ReviewReport:
    """Validate ``plan`` against ``registry`` and report applicability, budgets and gaps.

    ``registry`` is an E14 ``ToolRegistry``; ``None`` uses ``builtin_registry()``.
    Validation errors keep the IR's codes; applicability and budgets are
    computed from the plan as given, valid or not.
    """
    ids = _registry_ids(registry)
    errors = tuple(ReviewIssue(e.code.value, e.path, e.message)
                   for e in validate_plan(plan, supported_tools=ids))
    budgets, unused = _budgets(plan)
    applicability = _applicability(plan, registry)
    assumptions = tuple(Assumption(about=f"{row.stage_id} ({row.tool_id})", text=text)
                        for row in applicability for text in row.assumptions)
    return ReviewReport(plan.id, not errors, errors, applicability,
                        budgets, unused, _missing_requirements(plan), assumptions)


def render_review_report(report: ReviewReport) -> str:
    """The display form: validity, per-stage applicability, budgets, missing requirements."""
    lines = [f"PLAN {report.plan_id}: {'VALID' if report.valid else 'INVALID'}"]
    if report.errors:
        lines += [f"  error    {e}" for e in report.errors]
    lines.append("APPLICABILITY")
    for row in report.applicability:
        detail = f" cost={row.cost_class}" if row.cost_class else ""
        lines.append(f"  {row.stage_id:<20} {row.status:<12} {row.tool_id or '-'}"
                     + (f"  domain={row.domain}" if row.domain else "") + detail)
        lines += [f"    issue  {issue}" for issue in row.issues]
    if report.assumptions:
        lines.append("ASSUMPTIONS")
        lines += [f"  {a.about}: {a.text}" for a in report.assumptions]
    lines.append("BUDGETS")
    if not report.budgets and not report.unused_budgets:
        lines.append("  (no resource requirements or budgets)")
    for row in report.budgets:
        limit = "-" if row.limit is None else f"{row.limit:g} {row.unit}".strip()
        lines.append(f"  {row.kind:<16} {row.unit or '(count)':<10} required {row.required:g}  "
                     f"budget {row.budget_name or '-'}: {limit}  [{row.status}]")
    for name in report.unused_budgets:
        lines.append(f"  budget {name} is never required by any stage")
    if report.missing:
        lines.append("MISSING REQUIREMENTS")
        lines += [f"  {m}" for m in report.missing]
    return "\n".join(lines)


# ------------------------------------------------------------------------ drafting
def _missing_in_draft(plan: Any) -> tuple[Question, ...]:
    """Missing requirements visible in the raw draft, before IR parsing."""
    if not isinstance(plan, Mapping):
        return (Question("missing_requirement", "The draft carries no plan object.", "/plan"),)
    questions: list[Question] = []
    if not plan.get("id"):
        questions.append(Question("missing_requirement", "What is the plan id?", "/id"))
    if not plan.get("version"):
        questions.append(Question("missing_requirement", "What is the plan version?", "/version"))
    stages = plan.get("stages")
    if not isinstance(stages, list) or not stages:
        questions.append(Question("missing_requirement", "Which stages does the plan need?", "/stages"))
        return tuple(questions)
    for i, stage in enumerate(stages):
        if not isinstance(stage, Mapping):
            continue
        for j, binding in enumerate(stage.get("inputs") or ()):
            if isinstance(binding, Mapping) and binding.get("kind") == "constant" and "value" not in binding:
                questions.append(Question("missing_requirement",
                                          f"Stage {stage.get('id', i)!r} needs a value for constant "
                                          f"binding {binding.get('name')!r}.",
                                          f"/stages/{i}/inputs/{j}/value"))
        for j, resource in enumerate(stage.get("resources") or ()):
            if isinstance(resource, Mapping) and resource.get("quantity") is None:
                questions.append(Question("missing_requirement",
                                          f"Stage {stage.get('id', i)!r} needs a quantity for resource "
                                          f"{resource.get('name')!r}.", f"/stages/{i}/resources/{j}/quantity"))
    for i, budget in enumerate(plan.get("resources") or ()):
        if isinstance(budget, Mapping) and budget.get("limit") is None:
            questions.append(Question("missing_requirement",
                                      f"Resource budget {budget.get('name')!r} needs a limit.",
                                      f"/resources/{i}/limit"))
    for i, constraint in enumerate(plan.get("constraints") or ()):
        if isinstance(constraint, Mapping) and constraint.get("value") is None:
            questions.append(Question("missing_requirement",
                                      f"Constraint {constraint.get('name')!r} needs a value.",
                                      f"/constraints/{i}/value"))
    return tuple(questions)


def _render_tools(registry) -> str:
    if registry is None:
        from orbitopt.agent.tools import builtin_registry
        registry = builtin_registry()
    lines = []
    for spec in registry.list():
        domain = ", ".join(f"{k} in [{v.lower}, {v.upper}]" for k, v in spec.domain.items()) or "unbounded"
        props = spec.input_schema.get("properties", {}) if isinstance(spec.input_schema, Mapping) else {}
        required = ", ".join(spec.input_schema.get("required", ())) or "none"
        outputs = ", ".join(spec.output_schema.get("properties", {})) if isinstance(spec.output_schema, Mapping) else ""
        lines.append(f"- {spec.tool_id}: {spec.description} cost={spec.cost.cost_class}, "
                     f"required inputs: {required}; inputs: {', '.join(props)}; outputs: {outputs}; "
                     f"domain: {domain}; assumptions: {'; '.join(spec.assumptions)}")
    return "\n".join(lines) or "(no tools registered)"


def _build_messages(prompt: str, registry) -> tuple[Message, ...]:
    return (
        Message("system", "You draft a mission plan in the mission-plan-1.0 JSON shape "
                          "(id, version, stages with tool_id/depends_on/inputs/outputs/resources, "
                          "resources budgets, constraints, verifier_requirements). Use only the "
                          "registered tools below, or tool_id null for a tool-less stage. A stage "
                          "binding reads source_stage.source_output and the producer must be in "
                          "depends_on; a constant binding needs a value. Bind every required input "
                          "of a chosen tool, with constant values inside its input schema and domain, "
                          "and declare only outputs that tool returns. Reply with only the "
                          "required JSON. If a requirement is missing, say needs_clarification and "
                          "ask; if no registered tool can do the work in domain, say unsupported."),
        Message("user", f"Registered tools:\n{_render_tools(registry)}\n\nPlan request:\n{prompt}"),
    )


def _repair_message(issues: Sequence[ReviewIssue]) -> str:
    return ("Your previous draft did not validate:\n" +
            "\n".join(f"- {issue}" for issue in issues) +
            "\nReply again with only the corrected JSON value.")


def draft_plan(prompt: str, provider: LLMProvider, *, registry=None,
               max_tokens: int = DEFAULT_MAX_TOKENS, seed: int | None = None,
               max_repair_rounds: int = MAX_REPAIR_ROUNDS) -> ReviewOutcome:
    """Draft a mission plan from ``prompt`` through ``provider``; see the module docstring.

    Provider failures other than ``StructuredOutputError`` propagate.
    """
    if registry is None:
        from orbitopt.agent.tools import builtin_registry
        registry = builtin_registry()
    ids = frozenset(spec.tool_id for spec in registry.list())
    messages = _build_messages(prompt, registry)
    usage, raw, last_errors = Usage(0, 0, 0), None, ()
    for round_no in range(1, 2 + max_repair_rounds):
        try:
            response = provider.generate_structured(messages, REVIEW_OUTPUT_SCHEMA,
                                                    max_tokens=max_tokens, seed=seed)
        except StructuredOutputError as exc:
            return ReviewFailed(tuple(ReviewIssue("structured_output", "", e) for e in exc.errors),
                                exc.raw_text, usage + exc.usage, round_no)
        usage, raw = usage + response.usage, response.text
        data = response.parsed
        if data.get("status") == "unsupported" and data.get("unsupported_reason"):
            reason = data["unsupported_reason"]
            return Unsupported(UnsupportedReason(reason["category"], reason["explanation"]), usage, round_no)
        if data.get("status") == "needs_clarification" or data.get("questions"):
            questions = tuple(Question(q["kind"], q["text"], q.get("about", "")) for q in data["questions"]) or (
                Question("other", "The model asked for clarification without a question; please restate the request."),)
            return NeedsClarification(questions, data.get("plan"), usage, round_no)
        if data.get("status") == "unsupported":
            return Unsupported(UnsupportedReason(
                "other", "The model reported the request unsupported without a reason; "
                         "no registered tool was selected for it."), usage, round_no)
        plan_doc = data.get("plan")
        missing = _missing_in_draft(plan_doc)
        if missing:
            return NeedsClarification(missing, plan_doc if isinstance(plan_doc, Mapping) else None,
                                      usage, round_no)
        unknown = tuple(ReviewIssue("unknown_tool", f"/stages/{i}/tool_id",
                                    f"tool {stage.get('tool_id')!r} is not registered")
                        for i, stage in enumerate(plan_doc.get("stages") or ())
                        if isinstance(stage, Mapping) and isinstance(stage.get("tool_id"), str)
                        and stage["tool_id"] and stage["tool_id"] not in ids)
        if unknown:
            if round_no <= max_repair_rounds:
                last_errors = unknown
                messages += (Message("assistant", response.text), Message("user", _repair_message(unknown)))
                continue
            return Unsupported(UnsupportedReason("unsupported_tool", unknown[0].message), usage, round_no)
        try:
            plan = parse_plan(plan_doc, supported_tools=ids)
        except InvalidPlanError as exc:
            last_errors = tuple(ReviewIssue(e.code.value, e.path, e.message) for e in exc.errors)
            if round_no <= max_repair_rounds:
                messages += (Message("assistant", response.text), Message("user", _repair_message(last_errors)))
                continue
            return ReviewFailed(last_errors, raw, usage, round_no)
        report = review_plan(plan, registry=registry)
        issues = tuple(issue for row in report.applicability if row.status == "inapplicable"
                       for issue in row.issues)
        if issues:
            if round_no <= max_repair_rounds:
                last_errors = issues
                messages += (Message("assistant", response.text), Message("user", _repair_message(issues)))
                continue
            if all(issue.code in CLARIFICATION_ISSUE_CODES for issue in issues):
                return NeedsClarification(
                    tuple(Question("missing_requirement", issue.message, issue.path) for issue in issues),
                    plan_doc if isinstance(plan_doc, Mapping) else None, usage, round_no)
            # A registered tool whose bindings fall outside its schema, domain
            # or outputs cannot do this work; say so instead of drafting it.
            return Unsupported(UnsupportedReason(
                "unsupported_tool", "; ".join(str(issue) for issue in issues)), usage, round_no)
        return Drafted(plan, tuple(Assumption(a["about"], a["text"]) for a in data.get("assumptions") or ()),
                       report, usage, round_no)
    return ReviewFailed(last_errors, raw, usage, max_repair_rounds + 1)


# ------------------------------------------------------------------------ approval
def approve_resolved(plan: MissionPlan, approver: str, approved_at: str, *,
                     expected_digest: str | None = None, registry=None,
                     supported_tools: Any = None, expires_at: str | None = None,
                     note: str = "", now=None) -> MissionPlan:
    """Approve ``plan`` bound to its resolved digest.

    Re-validates against ``supported_tools`` (or the ``registry``'s ids, or
    the E14 built-ins when neither is given) and raises ``InvalidPlanError``
    when the plan is not valid, or ``ValueError`` when ``expected_digest``
    differs from ``plan.digest()`` -- the digest the reviewer actually saw.
    Any later semantic edit makes the returned approval stale, per
    :func:`~orbitopt.mission.plan.validate_plan`.
    """
    if expected_digest is not None and expected_digest != plan.digest():
        raise ValueError(f"resolved digest mismatch: expected {expected_digest}, plan resolves to {plan.digest()}")
    if supported_tools is None:
        supported_tools = _registry_ids(registry)
    # A previous approval (stale after an edit) must not block re-approval.
    unapproved = replace(plan, approval=None)
    errors = validate_plan(unapproved, supported_tools=supported_tools, now=now)
    if errors:
        raise InvalidPlanError(errors)
    approved = approve(unapproved, approver, approved_at, expires_at=expires_at, note=note)
    errors = validate_approval(approved, approved.approval, now=now)
    if errors:  # empty approver, unparseable or inverted timestamps
        raise InvalidPlanError(errors)
    return approved


# --------------------------------------------------------------------------- CLI
def draft_plan_file(prompt_file, output, provider, *, report=None) -> dict:
    """Draft a plan from a prompt file and write it only when the draft validates.

    The report (default ``<output stem>.draft.json``) is always written and
    returned: outcome, questions, assumptions, review report, usage. A
    provider failure is a ``CommandError`` (``orbitopt.agent.commands``).
    """
    from orbitopt.optimization.commands import CommandError

    try:
        prompt = Path(prompt_file).read_text(encoding="utf-8")
    except OSError as exc:
        raise CommandError(f"{prompt_file}: cannot read: {exc.strerror or exc}") from None
    output = Path(output)
    report_path = Path(report) if report is not None else output.with_name(output.stem + ".draft.json")
    try:
        outcome = draft_plan(prompt, provider)
    except (ProviderError, StructuredOutputError) as exc:
        raise CommandError(f"the provider failed: {exc}") from None
    summary: dict[str, Any] = {"outcome": outcome.outcome, "accepted": isinstance(outcome, Drafted),
                               "attempts": outcome.attempts, "usage": asdict(outcome.usage),
                               "plan_path": None, "plan_digest": None, "report_path": str(report_path),
                               "assumptions": [], "questions": [], "unsupported": None, "errors": []}
    if isinstance(outcome, Drafted):
        summary.update(plan_path=str(output), plan_digest=outcome.plan.digest(),
                       assumptions=[asdict(a) for a in outcome.assumptions],
                       review=outcome.report.to_dict())
        _write(output, json.dumps(outcome.plan.to_dict(), indent=2) + "\n")
    elif isinstance(outcome, NeedsClarification):
        summary["questions"] = [asdict(q) for q in outcome.questions]
        if isinstance(outcome.draft, Mapping):
            summary["draft"] = outcome.draft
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
