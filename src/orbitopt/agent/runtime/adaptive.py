"""LLM-assisted adaptive invocation (E14C-03): rules by default, the model only on a trigger.

The LLM-driven arm of E14 costs its rule-based sibling 11.1x the function
evaluations and 91.7x the wall clock for no rise in success rate, and on LP,
QP and MILP a deterministic classification already says which solver to use.
So the agent runs a fast path by default — the compiled problem, ``classify``,
and ``RuleBasedPlanner`` — and asks the Research Agent only where no rule can
answer:

| Trigger | Fires when |
|---|---|
| ``modeling_ambiguity`` | the compile left the reading open (an assumption, an open question) |
| ``structure_unrecognised`` | ``classify`` gave a class that is on no fast path |
| ``solver_stall`` | a solve stalled or would not converge, or the remedy table is exhausted |
| ``scientific_hypothesis`` | the answer needs a hypothesis no rule owns: a scalarisation, or what a black box computes |

Every proposal the model is asked for carries its trigger in the trace
(``Proposal.trigger``, one of the fields the trace digest covers), so a run
directory says on its own which calls were made, why, and — because a
fast-path proposal records ``null`` — which were made by rule.
``AdaptiveConfig`` says which triggers may fire, which classes are on the fast
path and how many consults one run may make; ``to_dict`` of it is what an
experiment records as its provenance.

The model is consulted for one proposal at a time and the rules keep the run
afterwards: a trigger is a question, not a hand-over of the loop.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

from orbitopt.optimization.classify import ProblemClass

from .model import FailureKind, LlmConsult, LlmTrigger, Proposal
from .planners import Planner, PlannerState, PlannerUnavailable, RuleBasedPlanner

FAST_PATH_CLASSES = frozenset({ProblemClass.LP, ProblemClass.CONVEX_QP, ProblemClass.MILP, ProblemClass.NLP})
"""The classes whose next step a rule can be trusted on: the fast path E14C-03 asks for."""

HYPOTHESIS_CLASSES = frozenset({ProblemClass.MULTI_OBJECTIVE, ProblemClass.BLACK_BOX})
"""Classes where a solver choice is meaningless before a hypothesis is made: how to scalarise, what the tool computes."""

STALL_KINDS = frozenset({FailureKind.STALLED, FailureKind.NON_CONVERGENCE})
"""Diagnoses that mean the run is not getting anywhere on its own."""

ONCE_TRIGGERS = frozenset({LlmTrigger.MODELING_AMBIGUITY, LlmTrigger.SCIENTIFIC_HYPOTHESIS})
"""Triggers that state a fact about the problem, so asking twice asks the same question twice."""

DETAIL_LIMIT = 480
"""Trigger details are kept under the trace schema's 512-character field."""

RULE_EXHAUSTED = "no remedy left for"
"""The rationale prefix ``RuleBasedPlanner`` gives the stop it means when its remedy table is spent."""


def _clip(text: str) -> str:
    return text if len(text) <= DETAIL_LIMIT else text[:DETAIL_LIMIT - 1] + "…"


def _enum(values: Any, kind: type, what: str) -> frozenset:
    try:
        return frozenset(kind(v) for v in values)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{what}: {exc}") from exc


@dataclass(frozen=True)
class AdaptiveConfig:
    """What may make an adaptive run ask its model: the triggers, the fast path, and the cap.

    ``triggers`` are the ones allowed to fire, ``fast_path`` the classes that
    never raise ``structure_unrecognised``, ``stall_kinds`` the diagnoses that
    raise ``solver_stall``, and ``max_escalations`` the most consults one run
    may make, whatever fires. ``ambiguity`` is the open reading the compile
    found, if any: the detail of the first ``modeling_ambiguity`` consult. It
    is the one thing the planner cannot see for itself, since the run starts
    after the compile is over.
    """

    triggers: frozenset = frozenset(LlmTrigger)
    fast_path: frozenset = FAST_PATH_CLASSES
    stall_kinds: frozenset = STALL_KINDS
    max_escalations: int = 3
    ambiguity: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "triggers", _enum(self.triggers, LlmTrigger, "triggers"))
        object.__setattr__(self, "fast_path", _enum(self.fast_path, ProblemClass, "fast_path"))
        object.__setattr__(self, "stall_kinds", _enum(self.stall_kinds, FailureKind, "stall_kinds"))
        if self.max_escalations < 0:
            raise ValueError(f"max_escalations must not be negative: {self.max_escalations}")

    def to_dict(self) -> dict:
        """The config as JSON: what an experiment records so a reader can tell which arm ran."""
        return {"triggers": sorted(t.value for t in self.triggers),
                "fast_path": sorted(c.value for c in self.fast_path),
                "stall_kinds": sorted(k.value for k in self.stall_kinds),
                "max_escalations": self.max_escalations, "ambiguity": self.ambiguity}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AdaptiveConfig":
        """The config a ``to_dict`` wrote; a name no trigger, class or failure is a ``ValueError``."""
        unknown = sorted(set(data) - {"triggers", "fast_path", "stall_kinds", "max_escalations", "ambiguity"})
        if unknown:
            raise ValueError(f"unknown adaptive config keys: {unknown}")
        defaults = cls()
        return cls(frozenset(data.get("triggers", defaults.triggers)),
                   frozenset(data.get("fast_path", defaults.fast_path)),
                   frozenset(data.get("stall_kinds", defaults.stall_kinds)),
                   int(data.get("max_escalations", defaults.max_escalations)), data.get("ambiguity"))


class AdaptivePlanner:
    """The rules by default, and the model on a trigger: an adaptive run's planner (E14C-03).

    ``rules`` decides every step and is asked first, so the fast path costs
    nothing extra. ``llm`` answers the consults; without one the planner is
    the rule planner and no call is possible at all. A trigger fires at most
    ``max_escalations`` times per run in total; ``modeling_ambiguity`` and
    ``scientific_hypothesis`` fire once each, since they state a fact that one
    answer cannot change. A provider that is down becomes a rejected proposal
    carrying its trigger and the provider's error, and the loop ends there with the
    incumbent standing: the rules answered every step up to the question, and an
    unanswered question is not an answer. It is never a ``planner_failed`` run.

    ``escalations`` is every trigger that fired, in order — the same list the
    trace holds, one entry per LLM call, for a caller that wants it without
    reading the trace back.
    """

    name = "adaptive"

    def __init__(self, llm: Planner | None = None, *, config: AdaptiveConfig | None = None,
                 rules: RuleBasedPlanner | None = None):
        self.llm = llm
        self.config = config or AdaptiveConfig()
        self.rules = rules or RuleBasedPlanner()
        self.escalations: tuple[LlmConsult, ...] = ()

    @property
    def provider(self) -> str | None:
        return None if self.llm is None else self.llm.provider

    @property
    def model(self) -> str | None:
        return None if self.llm is None else self.llm.model

    def propose(self, state: PlannerState) -> Proposal:
        plan = self.rules.plan(state)
        consult = self._novel(self.consult_for(state, plan))
        if consult is None:
            return Proposal(plan)
        self.escalations += (consult,)
        try:
            answer = self.llm.propose(replace(state, consult=consult))
        except PlannerUnavailable as exc:
            return Proposal(None, 0, f"the {consult.trigger.value} consult could not run: {exc}", trigger=consult)
        return Proposal(answer.raw, answer.tokens, answer.error, trigger=consult)

    def consult_for(self, state: PlannerState, plan: Mapping[str, Any] | None = None) -> LlmConsult | None:
        """Why this step needs the model, or ``None`` to run the rule plan.

        First the reading, then the structure, then the run: an ambiguous
        statement makes every later answer worthless, and a problem no rule
        owns is worth asking about before a solver spends the budget. What
        ``propose`` will not do is ask the same question twice: a repeat of the
        consult that was just made means nothing has changed since it was
        answered, so the rules keep the run.
        """
        cfg = self.config
        if self.llm is None or len(self.escalations) >= cfg.max_escalations:
            return None
        fired = frozenset(c.trigger for c in self.escalations)
        if cfg.ambiguity and self._may_fire(LlmTrigger.MODELING_AMBIGUITY, fired):
            return LlmConsult(LlmTrigger.MODELING_AMBIGUITY, _clip(str(cfg.ambiguity)))
        problem_class = state.structure.problem_class
        if problem_class not in cfg.fast_path and problem_class in HYPOTHESIS_CLASSES \
                and self._may_fire(LlmTrigger.SCIENTIFIC_HYPOTHESIS, fired):
            return LlmConsult(LlmTrigger.SCIENTIFIC_HYPOTHESIS, _clip(
                f"the problem is {problem_class.value}: no rule owns the hypothesis the answer needs, so the plan "
                f"must state it before naming a solver"))
        if problem_class not in cfg.fast_path and self._may_fire(LlmTrigger.STRUCTURE_UNRECOGNISED, fired):
            return LlmConsult(LlmTrigger.STRUCTURE_UNRECOGNISED, _clip(
                f"classify gave {problem_class.value}, which is on no fast path, so the solver choice is not one a "
                f"rule can be trusted on"))
        last = state.solves[-1] if state.solves else None
        if last is not None and last.diagnosis is not None and self._may_fire(LlmTrigger.SOLVER_STALL, fired):
            if last.diagnosis.kind in cfg.stall_kinds:
                return LlmConsult(LlmTrigger.SOLVER_STALL, _clip(
                    f"the solve at {last.index} with {last.decision.solver_id} was diagnosed "
                    f"{last.diagnosis.kind.value}: {last.diagnosis.detail}"))
            step = self.rules.plan(state) if plan is None else plan
            if step.get("action") == "stop" and str(step.get("rationale", "")).startswith(RULE_EXHAUSTED):
                return LlmConsult(LlmTrigger.SOLVER_STALL, _clip(
                    f"{step.get('rationale')}: after {len(state.solves)} solves the rule path has nothing left to "
                    f"try, so the next step needs something other than a rule"))
        return None

    def _may_fire(self, trigger: LlmTrigger, fired: frozenset) -> bool:
        """Whether ``trigger`` is enabled and, for one of the once-only kinds, has not fired yet."""
        return trigger in self.config.triggers and (trigger not in fired or trigger not in ONCE_TRIGGERS)

    def _novel(self, consult: LlmConsult | None) -> LlmConsult | None:
        """``consult``, unless it is the one just made: nothing changed since that answer, so the rules keep the run."""
        return None if consult is None or (self.escalations and self.escalations[-1] == consult) else consult
