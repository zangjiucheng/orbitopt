"""``compile_problem``: natural language to a validated IR problem, through structured output only.

One compile is at most ``1 + MAX_REPAIR_ROUNDS`` rounds. Each round makes one
``generate_structured`` call against ``COMPILER_OUTPUT_SCHEMA`` (the provider
retries a reply that is not schema-valid JSON once, on its own) and then
judges the reply deterministically, in this order:

1. the model reports the request unsupported: a claim that contradicts what
   the format expresses (a listed tool covers it, several objectives, a
   discrete choice) earns one deterministic capability repair turn, otherwise
   ``Unsupported`` with a diagnostic code; a draft needing a variable kind, a
   soft constraint or a tool id the caller did not list is ``Unsupported``;
2. the model asks questions, or leaves a parameter value or rhs null:
   ``NeedsClarification``;
3. the compiler converts the draft to an IR dict and runs ``parse_problem``;
   IR errors and unit-hint mismatches go back to the model as a repair turn;
4. the owner's text mentions randomness, dynamics or penalties that no
   assumption addresses, two objectives conflict, or several objectives come
   without trade-off wording the owner really used (the compiler backfills
   the quote from the owner's own sentence when the statement carries it):
   ``NeedsClarification``;
5. an authorisation quote is not the owner's words, or a revision changes a
   locked constraint, user objective, domain or parameter without one:
   ``RejectedUnauthorizedChange``;
6. a numeric bound stated in the owner's text is missing from the problem:
   a repair turn;
7. otherwise ``Compiled``.

When the repair rounds run out, the result is ``CompileFailed`` with the last
round's errors. The model's text is only ever parsed as JSON and its strings
become IR field values; expressions run only through the IR's validated
evaluator.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, replace
from functools import partial
from typing import Any, Callable, Mapping, Sequence

from orbitopt.agent.equivalence import conflicting_objectives
from orbitopt.agent.providers import LLMProvider, Message, StructuredOutputError, Usage
from orbitopt.optimization import (
    InvalidProblemError,
    OptimizationProblem,
    VerificationPolicy,
    parse_problem,
    parse_unit,
)

from .authorization import (
    PromptText,
    authorization_violations,
    extract_statements,
    quote_in,
    split_prompt,
    uncovered_statements,
)
from .outcome import (
    Assumption,
    CompileFailed,
    Compiled,
    CompileOutcome,
    CompilerErrorCode,
    CompilerIssue,
    Issue,
    NeedsClarification,
    Question,
    RejectedUnauthorizedChange,
    Unsupported,
    UnsupportedReason,
)
from .prompts import build_messages, render_known_tools, repair_message, tool_ids_of
from .schema import COMPILER_OUTPUT_SCHEMA, CompilerOutput, assumed_items, draft_to_ir_dict

MAX_REPAIR_ROUNDS = 2
"""Repair turns after the first round, so at most three ``generate_structured`` calls per compile."""
DEFAULT_MAX_TOKENS = 4096
IR_VARIABLE_KINDS = ("continuous", "integer", "binary", "discrete")

TRADEOFF_PHRASES = ("trade-off", "trade off", "tradeoff", "non-dominated", "nondominated", "pareto",
                    "\u6743\u8861", "\u975e\u652f\u914d")
"""Wording that asks for a trade-off front; the last two are the Chinese terms (权衡, 非支配)."""

_MAX_FRONT_POINTS = re.compile(r"(?:up to|at most|no more than)\s+(\d+)\b[^\n。]{0,48}?(?:non-?dominated|pareto|front)"
                               r"|最多\s*(\d+)\s*[个]?\s*[^\n。]{0,16}?(?:非支配|支配点)", re.IGNORECASE)
"""'... up to 50 non-dominated points' / '... 最多 50 个非支配点': the requested front size, if any."""

_CATEGORY_CODES: dict[str, CompilerErrorCode] = {
    "variable_kind": CompilerErrorCode.VARIABLE_KIND_OUTSIDE_IR,
    "soft_constraint": CompilerErrorCode.SOFT_CONSTRAINT,
    "unsupported_model": CompilerErrorCode.UNKNOWN_TOOL_ID,
    "stochastic": CompilerErrorCode.STOCHASTIC,
    "dynamic": CompilerErrorCode.DYNAMIC,
    "semi_infinite": CompilerErrorCode.SEMI_INFINITE,
    "other": CompilerErrorCode.OTHER,
}
"""Diagnostic code per ``UnsupportedReason.category``, so every refusal carries a structured code."""

UNSUPPORTED_MARKERS: dict[str, tuple[str, ...]] = {
    "stochastic": ("expected value", "expectation", "probability", "stochastic", "random", "uncertain",
                   "chance constraint", "variance",
                   "\u671f\u671b", "\u6982\u7387", "\u968f\u673a", "\u4e0d\u786e\u5b9a"),
    "dynamic": ("differential equation", "over time", "time-varying", "control law",
                "\u5fae\u5206\u65b9\u7a0b", "\u968f\u65f6\u95f4"),
    "soft_constraint": ("penalty", "penalize", "penalise", "soft constraint", "preferably",
                        "\u60e9\u7f5a", "\u8f6f\u7ea6\u675f"),
}
"""Phrases that suggest the IR cannot express the request; the Chinese entries are, in order, expectation,
probability, random, uncertain; differential equation, over time; penalty, soft constraint."""

Verdict = Callable[..., CompileOutcome]


def compile_problem(prompt: str, provider: LLMProvider, *, base_problem: OptimizationProblem | None = None,
                    policy: VerificationPolicy | None = None, max_tokens: int = DEFAULT_MAX_TOKENS,
                    unit_hints: Mapping[str, str] | None = None, known_tool_ids: Sequence[str] = (),
                    known_tools: Sequence[object] = (),
                    attachments: Sequence[str] = (), problem_id: str | None = None,
                    seed: int | None = None) -> CompileOutcome:
    """Compile ``prompt`` into an IR problem, or say why not.

    ``base_problem`` makes this a revision: the result is diffed against it
    and every change must be authorised by the owner's own words.
    ``attachments`` (and bracketed ``[Attached ...]`` blocks inside the
    prompt) are shown to the model as untrusted information. ``policy``
    becomes the problem's verification policy. ``unit_hints`` maps a variable
    or parameter name to the unit it must use. ``known_tool_ids`` are the
    tool ids a ``ToolCall`` may name; ``known_tools`` describes some of them
    (a ``ToolSpec``, an ``(id, note)`` pair or a bare id) and extends the
    known set — the model receives a Known tools section rendered from the
    descriptions, so it refuses a request only when nothing listed covers it.
    ``problem_id`` defaults to the base problem's id, else to ``nl-`` and a
    digest of the prompt.

    Returns one of the five ``CompileOutcome`` classes. Provider failures
    other than ``StructuredOutputError`` (unavailable, budget exceeded,
    replay mismatch) propagate.
    """
    text = split_prompt(prompt, attachments)
    if problem_id is None:
        problem_id = base_problem.id if base_problem is not None else \
            "nl-" + hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:12]
    verification = None if policy is None else {k: list(v) if isinstance(v, tuple) else v
                                                for k, v in asdict(policy).items()}
    known = tuple(sorted(set(known_tool_ids) | set(tool_ids_of(known_tools))))
    messages = build_messages(text, base_problem=base_problem, unit_hints=unit_hints, known_tool_ids=known,
                              known_tools=known_tools)
    usage, attempts = Usage(0, 0, 0), 0
    issues: list[Issue] = []
    raw = None
    for round_no in range(1, 2 + MAX_REPAIR_ROUNDS):
        attempts += 1
        try:
            response = provider.generate_structured(messages, COMPILER_OUTPUT_SCHEMA, max_tokens=max_tokens,
                                                    seed=seed)
        except StructuredOutputError as exc:
            errors = tuple(CompilerIssue(CompilerErrorCode.STRUCTURED_OUTPUT, "", e) for e in exc.errors)
            return CompileFailed(errors, exc.raw_text, usage + exc.usage, attempts)
        usage, raw = usage + response.usage, response.text
        verdict = _judge(CompilerOutput.from_dict(response.parsed), text, base=base_problem,
                         known_tool_ids=known, known_tools=known_tools, round_no=round_no,
                         unit_hints=unit_hints, problem_id=problem_id, verification=verification)
        if callable(verdict):
            return verdict(usage=usage, attempts=attempts)
        issues = verdict
        messages += (Message("assistant", response.text), Message("user", repair_message(issues)))
    return CompileFailed(tuple(issues), raw, usage, attempts)


def _judge(output: CompilerOutput, text: PromptText, *, base: OptimizationProblem | None,
           known_tool_ids: Sequence[str], known_tools: Sequence[object], round_no: int,
           unit_hints: Mapping[str, str] | None, problem_id: str,
           verification: Mapping[str, Any] | None) -> Verdict | list[Issue]:
    """An outcome constructor awaiting ``usage`` and ``attempts``, or the issues to send back for repair."""
    draft = output.problem
    if output.status == "unsupported":
        reason = output.unsupported_reason or UnsupportedReason(
            "other", "the model reported the request as unsupported without giving a reason")
        answer = _misrefusal_answer(reason, known_tool_ids, known_tools)
        if answer is not None:
            issue = CompilerIssue(CompilerErrorCode.CAPABILITY_MISREFUSAL, "/unsupported_reason", answer)
            if round_no <= MAX_REPAIR_ROUNDS:
                return [issue]  # one capability-correction repair turn, no fresh guessing beyond the facts
            return partial(Unsupported, reason, diagnostics=(issue,))
        return partial(Unsupported, reason,
                       diagnostics=(CompilerIssue(_CATEGORY_CODES[reason.category], "/unsupported_reason",
                                                  reason.explanation),))
    refusals = _draft_unsupported(draft, known_tool_ids) if draft is not None else []
    if refusals:
        reason, issues = refusals[0]
        return partial(Unsupported, reason, diagnostics=tuple(issues))
    if output.status == "needs_clarification" or output.questions:
        questions = output.questions or (Question("other", "The model asked for clarification without a "
                                                           "question; please restate the problem."),)
        return partial(NeedsClarification, tuple(questions), draft)
    if draft is None:
        return [CompilerIssue(CompilerErrorCode.MISSING_PROBLEM, "", "status is \"compiled\" but problem is null")]
    missing = _missing_values(draft)
    if missing:
        return partial(NeedsClarification, missing, draft)

    assumptions = _assumptions(output, draft)
    try:
        problem = parse_problem(draft_to_ir_dict(draft, problem_id=problem_id, assumptions=assumptions,
                                                 verification=verification))
    except InvalidProblemError as exc:
        return list(exc.errors)
    issues = _unit_hint_issues(problem, unit_hints or {})
    if issues:
        return issues

    conflicts = conflicting_objectives(problem)
    if conflicts:
        return partial(NeedsClarification, tuple(
            Question("conflicting_objectives", f"Objectives {a!r} and {b!r} pull the same quantity in opposite "
                                               "directions. Which one do you want?", f"objectives/{a}")
            for a, b in conflicts), draft)
    problem, gate_questions = _multiobjective_gate(problem, output, text)
    questions = _marker_questions(text.owner, output.assumptions) + gate_questions
    if questions:
        return partial(NeedsClarification, tuple(questions), draft)
    violations = authorization_violations(problem, base, output.authorized_changes, text)
    if violations:
        return partial(RejectedUnauthorizedChange, tuple(violations))
    trusted_quotes = [c.quote for c in output.authorized_changes if quote_in(c.quote, text.owner)]
    uncovered = uncovered_statements(extract_statements(text.owner), problem,
                                     [a.text for a in output.assumptions], trusted_quotes)
    if uncovered:
        def _uncovered(st):
            about = f" about {st.variable}" if st.variable else ""
            pool = (f"number bound to {st.variable} in" if st.variable
                    else "bound, rhs, parameter or literal in")
            return CompilerIssue(CompilerErrorCode.UNCOVERED_STATEMENT, "",
                                 f"the owner stated {st.text!r} ({st.direction} {st.value:g}"
                                 f"{' ' + st.unit if st.unit else ''}{about}) "
                                 f"but no {pool} the problem carries it; add it, or explain "
                                 "in assumptions why it is not a constraint")
        return [_uncovered(st) for st in uncovered]
    return partial(Compiled, problem, assumptions)


def _misrefusal_answer(reason: UnsupportedReason, known_tool_ids: Sequence[str],
                       known_tools: Sequence[object]) -> str | None:
    """Deterministic correction when an ``unsupported`` claim contradicts what the format expresses.

    Returns the text of a capability repair turn, or ``None`` when nothing the
    model claims is actually expressible. The claim is matched against the
    draft's own content and the known tools, never against a model of the
    statement — the repair restates only facts the compiler holds.
    """
    claim = reason.explanation.casefold()
    if known_tool_ids and any(tool.lower() in claim for tool in known_tool_ids):
        described = render_known_tools(known_tools)
        return ("the request was refused although a KNOWN TOOL covers it: a listed tool is a black-box function "
                "the format calls wherever an expression is allowed "
                "(\"tool_id\", \"args\", \"constants\", \"output\"). Re-express the model as a reference to one of "
                + ", ".join(known_tool_ids) + (":\n" + described if described else "") + " "
                "If a text input (e.g. an integrand) is fixed by the statement, pass it in \"constants\".")
    for phrase in ("multi-objective", "multiple objective", "only one objective", "single objective",
                   "cannot express two objective", "two objectives", "trade-off", "tradeoff", "non-dominated",
                   "pareto"):
        if phrase in claim:
            return ("the format supports any number of objectives: a trade-off request compiles to one objective "
                    "per named quantity with the owner's words in \"tradeoff_quote\", and the runtime enumerates "
                    "the non-dominated set, so 'return up to K non-dominated points' is a solver setting an "
                    "\"assumptions\" entry covers — not a reason for \"unsupported\"")
    for phrase in ("discrete", "categorical", "choice among", "choice between", "selection among"):
        if phrase in claim:
            return ("the format has discrete variables (a finite \"choices\" list) and integer variables, so a "
                    "selection among finitely many named options is expressible as an integer over option indices "
                    "or a discrete variable, with the option-to-code mapping stated in \"assumptions\"")
    for phrase in ("integr", "quadrature", "black-box", "black box", "external function", "simulation model"):
        if phrase in claim and known_tool_ids:
            return ("a model the owner mentions may already be a listed tool: black-box function references are "
                    "expressions in this format. Check the Known tools section before refusing:\n"
                    + render_known_tools(known_tools))
    return None


def _multiobjective_gate(problem: OptimizationProblem, output: CompilerOutput,
                         text: PromptText) -> tuple[OptimizationProblem, list[Question]]:
    """Accept a multi-objective draft whose trade-off wording the owner really used; else ask.

    The model's own quote is verified first; when it is missing, the compiler
    backfills it deterministically from the first trade-off phrase in the
    owner's text — no LLM guessing. A valid gate records
    ``metadata["multi_objective"]`` (quote and, when stated, the requested
    front size) so downstream solvers see the structure.
    """
    if len(problem.objectives) <= 1:
        return problem, []
    if output.tradeoff_quote and quote_in(output.tradeoff_quote, text.owner):
        quote = output.tradeoff_quote
    else:
        quote = _tradeoff_sentence(text.owner)
        if quote is None:
            names = ", ".join(repr(o.name) for o in problem.objectives)
            return problem, [Question("ambiguity", f"The draft has objectives {names} but the statement does not "
                                                  "ask for a trade-off. Is one of them primary, or do you want "
                                                  "the trade-off front?", "objectives")]
    match = _MAX_FRONT_POINTS.search(text.owner)
    max_points = next((int(g) for g in match.groups() if g), None) if match else None
    meta = {**(problem.metadata or {}),
            "multi_objective": {"tradeoff_quote": quote, "max_points": max_points,
                                "front": "runtime enumerates the non-dominated set"}}
    return replace(problem, metadata=meta), []


def _tradeoff_sentence(owner: str) -> str | None:
    """The owner's own sentence carrying the first trade-off phrase, or None."""
    folded = owner.casefold()
    for phrase in TRADEOFF_PHRASES:
        at = folded.find(phrase)
        if at < 0:
            continue
        left = max((owner.rfind(sep, 0, at) for sep in ".!?。！？;；\n"), default=-1) + 1
        rights = [pos for pos in (owner.find(sep, at) for sep in ".!?。！？;；\n") if pos >= 0]
        sentence = owner[left:min(rights) if rights else len(owner)].strip(" ,，、:：;；-—")
        if quote_in(sentence, owner):
            return sentence
    return None


def _draft_unsupported(draft: Mapping[str, Any],
                       known_tool_ids: Sequence[str]) -> list[tuple[UnsupportedReason, list[Issue]]]:
    """Every way the draft itself asks for something outside the IR, each with its diagnostic code."""
    refusals: list[tuple[UnsupportedReason, list[Issue]]] = []
    for v in draft["variables"]:
        if v["kind"] not in IR_VARIABLE_KINDS:
            reason = UnsupportedReason("variable_kind", f"variable {v['name']!r} has kind {v['kind']!r}; the IR has "
                                                        "only continuous, integer, binary and discrete numeric "
                                                        "variables (a categorical set of options maps to an "
                                                        "integer or discrete one)")
            refusals.append((reason, [CompilerIssue(CompilerErrorCode.VARIABLE_KIND_OUTSIDE_IR,
                                                   f"/variables/{v['name']}/kind", reason.explanation)]))
    for c in draft["constraints"]:
        if c.get("soft"):
            reason = UnsupportedReason("soft_constraint", f"constraint {c['name']!r} is soft; IR constraints are "
                                                          "all hard and it has no penalty terms")
            refusals.append((reason, [CompilerIssue(CompilerErrorCode.SOFT_CONSTRAINT,
                                                   f"/constraints/{c['name']}/soft", reason.explanation)]))
    for item in (*draft["objectives"], *draft["constraints"]):
        expr = item["expression"]
        if isinstance(expr, Mapping) and expr["tool_id"] not in known_tool_ids:
            reason = UnsupportedReason("unsupported_model", f"{item['name']!r} needs tool {expr['tool_id']!r}, which "
                                                            "is not a known tool id")
            refusals.append((reason, [CompilerIssue(CompilerErrorCode.UNKNOWN_TOOL_ID,
                                                   f"{item['name']}", reason.explanation)]))
    for model in draft.get("requested_models", ()):
        if model not in known_tool_ids:
            reason = UnsupportedReason("unsupported_model", f"the request needs the model {model!r}, which is "
                                                            "neither an expression over the variables nor a known "
                                                            "tool id")
            refusals.append((reason, [CompilerIssue(CompilerErrorCode.UNKNOWN_TOOL_ID,
                                                   "/requested_models", reason.explanation)]))
    return refusals


def _missing_values(draft: Mapping[str, Any]) -> tuple[Question, ...]:
    return tuple(
        [Question("missing_parameter", f"What is the value of {p['name']!r}?", f"parameters/{p['name']}")
         for p in draft["parameters"] if p["value"] is None]
        + [Question("missing_parameter", f"What is the right-hand side of constraint {c['name']!r}?",
                    f"constraints/{c['name']}") for c in draft["constraints"] if c["rhs"] is None])


def _assumptions(output: CompilerOutput, draft: Mapping[str, Any]) -> tuple[Assumption, ...]:
    """The model's assumptions, plus one entry for every assumed item it left unexplained."""
    explained = {a.about for a in output.assumptions}
    added = [Assumption(item, "added by the model without a stated reason") for item in assumed_items(draft)
             if item not in explained and item.split("/", 1)[1] not in explained]
    return output.assumptions + tuple(added)


def _unit_hint_issues(problem: OptimizationProblem, hints: Mapping[str, str]) -> list[Issue]:
    issues = []
    for group, items in (("variables", problem.variables), ("parameters", problem.parameters)):
        for i, item in enumerate(items):
            hint = hints.get(item.name)
            if hint is None:
                continue
            got, want = parse_unit(item.unit), parse_unit(hint)
            if got.dims != want.dims or abs(got.scale - want.scale) > 1e-12 * want.scale:
                issues.append(CompilerIssue(CompilerErrorCode.UNIT_HINT_MISMATCH, f"/{group}/{i}/unit",
                                            f"{item.name!r} must be in {hint!r}, got {item.unit!r}"))
    return issues


def _marker_questions(owner: str, assumptions: Sequence[Assumption]) -> list[Question]:
    lowered = owner.casefold()
    notes = " ".join(a.text.casefold() for a in assumptions)
    return [Question("unsupported_feature",
                     f"The statement mentions {phrase!r}, which suggests a {category.replace('_', ' ')} problem that "
                     "the IR cannot express. Is the problem deterministic with hard constraints only?", category)
            for category, phrases in UNSUPPORTED_MARKERS.items() for phrase in phrases
            if phrase in lowered and phrase not in notes]
