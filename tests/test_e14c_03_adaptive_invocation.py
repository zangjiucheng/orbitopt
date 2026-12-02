"""E14C-03: adaptive LLM invocation — the fast path calls nothing, and every call says why it happened.

The gates are the task's acceptance criteria in test form. A fast-path class (LP, convex QP, MILP, NLP) runs the
rules, sends no request at all, and reaches where the rules reach on their own. Where a trigger fires, the trace
and the prompt both say which one. The policy is configurable and its config round-trips, because an experiment
records it. A model that cannot answer leaves the run to the rules rather than ending it. No test needs a key:
the model is a ``MockProvider`` script.
"""
from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest

from orbitopt.agent.providers import MockProvider, ProviderError
from orbitopt.cli import main
from orbitopt.agent.runtime import (TRACE_SCHEMA, AdaptiveConfig, AdaptivePlanner, LLMPlanner, LlmTrigger,
                                    Proposal, RecordKind, RuleBasedPlanner, RunStatus, StopReason, check_run,
                                    load_trace, replay, save_run, solve, trace_digest, upgrade_trace)
from orbitopt.optimization import Budget, OptimizationProblem, Termination
from orbitopt.optimization.classify import ProblemClass
from orbitopt.optimization.solvers import SlsqpSolver, SolverRegistry
from orbitopt.optimization.verification import canonical_json, file_digest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks"))

import e14_common as C  # noqa: E402

FAST_PATH = ("lp-wyndor-d2", "cqp-worked-d2", "knapsack-p01-n10", "rosenbrock-disk-d2")
"""One catalogue instance of each class E14C-03 puts on the fast path."""


def ir(instance_id: str) -> OptimizationProblem:
    return C.instance_ir(C.P.by_id(instance_id))


def tools(instance_id: str):
    return C.tools_for(C.P.by_id(instance_id))


def adaptive_run(instance_id: str, provider, config=None, **kwargs):
    planner = AdaptivePlanner(LLMPlanner(provider), config=config)
    return solve(ir(instance_id), planner=planner, tools=tools(instance_id), **kwargs), planner


def triggers_of(outcome) -> list[str]:
    return [it["proposal"]["trigger"]["trigger"] for it in outcome.trace.to_dict()["iterations"]
            if it["proposal"]["trigger"]]


def replays_equal(outcome) -> bool:
    """The run directory replays equal, so the trigger fields round-trip through replay."""
    run_dir = Path(tempfile.mkdtemp(prefix="e14c03-"))
    save_run(outcome, run_dir)
    return replay(run_dir).equal


# --------------------------------------------------------------------------------------------------- the fast path
@pytest.mark.parametrize("instance_id", FAST_PATH)
def test_a_fast_path_class_costs_no_request_and_no_tokens(instance_id):
    provider = MockProvider([])  # one request would raise, and the trace would carry the reason for it
    outcome, planner = adaptive_run(instance_id, provider)
    assert provider.requests == [], "the fast path is the rules: nothing is asked of a model"
    assert planner.escalations == () and triggers_of(outcome) == []
    assert outcome.trace.to_dict()["usage"]["tokens"] == 0
    assert outcome.trace.provider == "mock", "a run that called nothing still says what stood behind the planner"


@pytest.mark.parametrize("instance_id", FAST_PATH)
def test_the_fast_path_reaches_where_the_rules_alone_reach(instance_id):
    """Success not below E-rule: on the fast path an adaptive run is the rule run, trace shape aside."""
    rule = solve(ir(instance_id), planner=RuleBasedPlanner(), tools=tools(instance_id))
    outcome, _ = adaptive_run(instance_id, MockProvider([]))
    assert outcome.status is rule.status and outcome.stop_reason is rule.stop_reason
    if rule.result is not None:
        assert outcome.result is not None
        for name, value in rule.result.objective_values.items():
            assert outcome.result.objective_values[name] == pytest.approx(value, rel=1e-6)
            assert outcome.result.objective_values.keys() == rule.result.objective_values.keys()
    assert replays_equal(outcome)


def test_a_fast_path_proposal_records_that_no_rule_needed_asking():
    outcome, _ = adaptive_run("lp-wyndor-d2", MockProvider([]))
    trace = outcome.trace.to_dict()
    assert [it["proposal"]["trigger"] for it in trace["iterations"]] == [None] * len(trace["iterations"])
    assert trace["schemaVersion"] == "1.4" and TRACE_SCHEMA == "agent-trace-1.4.json"


# ----------------------------------------------------------------------------------------------------- the triggers
@pytest.mark.parametrize("instance_id,trigger", [
    ("mo-schaffer-d1", "scientific_hypothesis"),   # two objectives: no rule owns the scalarisation
    ("integ-exp-1e-10", "scientific_hypothesis"),  # a black box: what the tool computes is the hypothesis
    ("rosenbrock-d2", "structure_unrecognised"),   # a class on no fast path
])
def test_a_trigger_fires_and_the_ask_names_it(instance_id, trigger):
    provider = MockProvider([json.dumps({"action": "stop", "rationale": "the model's one answer"})])
    outcome, planner = adaptive_run(instance_id, provider)
    assert triggers_of(outcome) == [trigger]
    assert [c.trigger.value for c in planner.escalations] == [trigger]
    assert planner.escalations[0].detail, "a trigger is a reason, not a flag"
    sent = json.loads(provider.requests[0].messages[-1].content)
    assert sent["consult"] == {"trigger": trigger, "detail": planner.escalations[0].detail}
    assert outcome.trace.to_dict()["usage"]["tokens"] > 0


def test_the_same_question_is_not_asked_twice_in_a_row():
    """A repeat consult means nothing changed since the answer, so the rules keep the run."""
    provider = MockProvider([json.dumps({"action": "solve", "solver_id": "scipy.slsqp"})] * 6)
    outcome, planner = adaptive_run("rosenbrock-d2", provider, budget=Budget(max_iterations=6))
    assert len(planner.escalations) == 1, [c.trigger.value for c in planner.escalations]


@pytest.mark.parametrize("config,instance_id", [
    (AdaptiveConfig(triggers=frozenset()), "rosenbrock-d2"),
    (AdaptiveConfig(max_escalations=0), "mo-schaffer-d1"),
    (AdaptiveConfig(triggers=[LlmTrigger.SOLVER_STALL]), "mo-schaffer-d1"),
    (AdaptiveConfig(fast_path=list(ProblemClass)), "rosenbrock-d2"),
])
def test_a_policy_that_allows_nothing_runs_the_rules(config, instance_id):
    provider = MockProvider([])
    outcome, planner = adaptive_run(instance_id, provider, config=config)
    assert provider.requests == [] and planner.escalations == () and triggers_of(outcome) == []


def test_an_ambiguous_reading_is_asked_about_first():
    provider = MockProvider([json.dumps({"action": "stop", "rationale": "asked about the reading"})])
    outcome, planner = adaptive_run("rosenbrock-d2", provider,
                                    config=AdaptiveConfig(ambiguity="'closest' is a norm or a square of one"))
    assert triggers_of(outcome) == ["modeling_ambiguity"]
    assert planner.escalations[0].detail.startswith("'closest' is a norm")


class Stalling(SlsqpSolver):
    """Honest about stalling: it reports ``stalled`` until its tolerance is loosened (E14-05's fixture)."""

    CAPABILITY = replace(SlsqpSolver.CAPABILITY, solver_id="test.stalling")

    def solve(self, problem, *, options=None, **kwargs):
        result = super().solve(problem, options=options, **kwargs)
        if (options or {}).get("ftol", 1e-10) < 1e-9:
            return replace(result, termination=Termination.STALLED, solver_converged=False, message="line search")
        return result


def test_a_stalled_solve_raises_the_stall_trigger():
    provider = MockProvider([json.dumps({"action": "stop", "rationale": "asked once the rules stalled"})])
    planner = AdaptivePlanner(LLMPlanner(provider))
    outcome = solve(ir("cqp-worked-d2"), planner=planner, registry=SolverRegistry([Stalling()]))
    assert triggers_of(outcome) == ["solver_stall"], "a fast-path class is asked about only when it gets stuck"
    assert "test.stalling" in planner.escalations[0].detail


def test_a_stall_may_fire_again_where_a_hypothesis_may_not():
    """``solver_stall`` describes a run, which can change; a hypothesis about the problem cannot."""
    provider = MockProvider([json.dumps({"action": "solve", "solver_id": "scipy.slsqp"})] * 8)
    planner = AdaptivePlanner(LLMPlanner(provider), config=AdaptiveConfig(max_escalations=4))
    solve(ir("cqp-worked-d2"), planner=planner, registry=SolverRegistry([Stalling()]),
          budget=Budget(max_iterations=8))
    fired = [c.trigger for c in planner.escalations]
    assert fired and set(fired) == {LlmTrigger.SOLVER_STALL}
    assert all(a != b for a, b in zip(fired, fired[1:])), "never the same consult twice in a row"


def test_a_model_that_cannot_answer_is_a_refused_step_not_a_failed_run():
    """The rules answered every step up to the question; its reason and the failure are both recorded.

    Strict mode (E14C Q-10) keeps the pre-Q-10 behaviour: the step is refused
    as a violation, the rules keep the run, and the provider's error travels
    with the refusal. The default fallback mode is the subject of
    ``test_e14c_10_provider_reliability``.
    """
    provider = MockProvider([ProviderError("connection reset")])
    outcome, planner = adaptive_run("rosenbrock-d2", provider,
                                    config=AdaptiveConfig(on_provider_failure="strict"))
    assert outcome.stop_reason is StopReason.PLANNER_STOP, "a step the model could not answer is refused, not fatal"
    assert outcome.status is RunStatus.VERIFIED and outcome.result is not None
    refused = [it for it in outcome.trace.iterations if it.kind is RecordKind.REJECTED]
    assert len(planner.escalations) == 1 == len(refused)
    assert refused[0].proposal.trigger.trigger is LlmTrigger.STRUCTURE_UNRECOGNISED
    assert "connection reset" in refused[0].proposal.error
    assert refused[0].proposal.provider_error.fallback == "failed_proposal"


# -------------------------------------------------------------------------------------------------------- the policy
def test_the_trigger_policy_round_trips_as_json():
    config = AdaptiveConfig(triggers=[LlmTrigger.SOLVER_STALL], fast_path=["lp"], stall_kinds=["stalled"],
                            max_escalations=1, ambiguity="a norm or a square")
    data = config.to_dict()
    assert data == {"triggers": ["solver_stall"], "fast_path": ["lp"], "stall_kinds": ["stalled"],
                    "max_escalations": 1, "ambiguity": "a norm or a square", "on_provider_failure": "fallback"}
    assert AdaptiveConfig.from_dict(data) == config
    json.dumps(data)


def test_the_trigger_policy_refuses_a_name_it_does_not_own():
    with pytest.raises(ValueError, match="not-a-trigger"):
        AdaptiveConfig(triggers=["not-a-trigger"])
    with pytest.raises(ValueError, match="unknown adaptive config keys"):
        AdaptiveConfig.from_dict({"max_escalation": 2})
    with pytest.raises(ValueError, match="max_escalations"):
        AdaptiveConfig(max_escalations=-1)


def test_the_fast_path_is_the_classes_the_task_named_and_every_trigger_is_on_by_default():
    assert {c.value for c in AdaptiveConfig().fast_path} == {"lp", "convex_qp", "milp", "nlp"}
    assert set(AdaptiveConfig().triggers) == set(LlmTrigger)


def test_the_prompt_carries_a_consult_only_on_a_triggered_ask():
    """Nothing else moves, so every cassette recorded before 1.3 still replays byte for byte."""
    plain = MockProvider([json.dumps({"action": "stop", "rationale": "the plain LLM planner"})])
    solve(ir("rosenbrock-d2"), planner=LLMPlanner(plain))
    before = json.loads(plain.requests[0].messages[-1].content)
    assert "consult" not in before
    asked = MockProvider([json.dumps({"action": "stop", "rationale": "the adaptive planner"})])
    solve(ir("rosenbrock-d2"), planner=AdaptivePlanner(LLMPlanner(asked)))
    after = json.loads(asked.requests[0].messages[-1].content)
    assert set(after) - set(before) == {"consult"}
    assert after == {**before, "consult": {"trigger": "structure_unrecognised", "detail": after["consult"]["detail"]}}


# ------------------------------------------------------------------------------------------------ trace and schema
def test_a_trigger_survives_the_trace_round_trip_and_the_schema():
    provider = MockProvider([json.dumps({"action": "stop", "rationale": "the model's one answer"})])
    outcome, planner = adaptive_run("mo-schaffer-d1", provider)
    trace = outcome.trace.to_dict()  # validates against agent-trace-1.4.json on the way out
    fired = [it["proposal"] for it in trace["iterations"] if it["proposal"]["trigger"]]
    assert len(fired) == 1
    assert Proposal.from_dict(fired[0]).trigger == planner.escalations[0]
    assert Proposal.from_dict(fired[0]).to_dict() == fired[0]


def test_an_older_trace_still_loads_and_upgrades_to_an_empty_trigger(tmp_path):
    outcome = solve(ir("lp-wyndor-d2"), planner=RuleBasedPlanner(), tools=tools("lp-wyndor-d2"))
    save_run(outcome, tmp_path)
    trace = json.loads((tmp_path / "trace.json").read_text())
    trace["schemaVersion"] = "1.2"
    for item in trace["iterations"]:
        del item["proposal"]["trigger"]
        del item["proposal"]["provider_error"]
    trace["digest"] = trace_digest(trace)
    (tmp_path / "trace.json").write_bytes(canonical_json(trace))
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["files"]["trace.json"] = file_digest(canonical_json(trace))
    manifest["trace_digest"] = trace["digest"]
    (tmp_path / "manifest.json").write_bytes(canonical_json(manifest))

    assert load_trace(tmp_path) == trace  # loads as recorded, against agent-trace-1.2.json
    upgraded = upgrade_trace(trace)
    assert upgraded["schemaVersion"] == "1.4"
    assert [it["proposal"]["trigger"] for it in upgraded["iterations"]] == [None] * len(upgraded["iterations"])
    assert [it["proposal"]["provider_error"] for it in upgraded["iterations"]] == [None] * len(upgraded["iterations"])
    assert check_run(tmp_path).verified


# ------------------------------------------------------------------------------------------------- the campaign arm
def test_the_adaptive_cell_records_its_policy_and_its_asks(tmp_path):
    import bench_e14_agent_iteration as E
    row = E.run_cell("E-adaptive", C.P.by_id("lp-wyndor-d2"), 0, tmp_path, provider=MockProvider([]))
    assert row["arm_id"] == "E-adaptive" and row["status"] == "success"
    assert row["adaptive"] == AdaptiveConfig().to_dict()
    assert row["llm_triggers"] == [] and row["tokens_in"] == 0 and row["replay"]["equal"]

    row = E.run_cell("E-adaptive", C.P.by_id("rosenbrock-d2"), 0, tmp_path / "b",
                     provider=MockProvider([json.dumps({"action": "stop", "rationale": "asked"})]),
                     adaptive=AdaptiveConfig(max_escalations=1))
    assert [t["trigger"] for t in row["llm_triggers"]] == ["structure_unrecognised"]
    assert row["adaptive"]["max_escalations"] == 1 and row["tokens_in"] > 0 and row["replay"]["equal"]


REPO = Path(__file__).resolve().parents[1]
CASES = {c["id"]: c for c in json.loads((REPO / "tests/data/agent/formulation_cases.json").read_text())["cases"]}


def test_the_cli_asks_nothing_on_the_fast_path(tmp_path, capsys):
    """``--planner adaptive`` on an LP: configured from the command line, and it sends no request.

    The mock's replies are the compile's, so a planner that asked the model for a step of the run
    would find the cassette empty and the run would not come back with zero tokens.
    """
    case = CASES["FC-017"]
    prompt, replies = tmp_path / "p.txt", tmp_path / "p.replies.json"
    prompt.write_text(case["prompt"], encoding="utf-8")
    replies.write_text(json.dumps(case["replies"]), encoding="utf-8")
    problem_file, run_dir = tmp_path / "problem.json", tmp_path / "run"

    def run(*argv):
        with pytest.raises(SystemExit) as stop:
            main([str(a) for a in argv])
        return stop.value.code, json.loads(capsys.readouterr().out)

    code, compiled = run("agent", "compile", "--prompt-file", prompt, "-o", problem_file, "--provider", "mock",
                         "--mock-replies", replies, "--json")
    assert code == 0 and compiled["outcome"] == "compile"
    code, solved = run("agent", "solve", problem_file, "--planner", "adaptive", "--provider", "mock",
                       "--mock-replies", replies, "--llm-triggers", "solver_stall", "--max-llm-consults", "1",
                       "--max-iterations", 10, "--max-evaluations", 4000, "-o", run_dir, "--json")
    assert code == 0 and solved["verified"] and solved["usage"]["tokens"] == 0 and solved["llm_triggers"] == []
    assert json.loads((run_dir / "trace.json").read_text())["schemaVersion"] == "1.4"
