"""E14C Q-10: adaptive provider reliability — a provider that fails costs the run its step, not its answer.

The gates are the task's acceptance criteria in test form. Every provider
failure mode is typed (auth, rate limit, timeout, network, malformed output,
budget exceeded), every failure falls back deterministically on the rule-based
plan within the remaining budget (the safe default for scientific compute),
and the run trace carries the full provenance of both the failure and the
fallback: what failed, what it cost, which mode ran, what answered instead.
Budget accounting stays exact across the failed call and the fallback.
No test needs a key: the failures are ``MockProvider`` script items.
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from orbitopt.agent.providers import (
    BudgetExceededError,
    MalformedResponseError,
    MockProvider,
    ProviderAccountError,
    ProviderFailureKind,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
    UsageMeter,
    classify_provider_error,
)
from orbitopt.agent.runtime import (AdaptiveConfig, AdaptivePlanner, LLMPlanner, Proposal, ProviderErrorRecord,
                                    RecordKind, RuleBasedPlanner, RunStatus, StopReason, check_run, load_trace,
                                    replay, save_run, solve, trace_digest, upgrade_trace)
from orbitopt.optimization.verification import canonical_json, file_digest
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks"))

import e14_common as C  # noqa: E402

AMBIGUITY = "is 'closest' a norm or the square of one"
"""An open reading, so the first step of every run below raises a ``modeling_ambiguity`` consult."""


def ir():
    return C.instance_ir(C.P.by_id("lp-wyndor-d2"))


def tools():
    return C.tools_for(C.P.by_id("lp-wyndor-d2"))


def adaptive_run(provider, config=None, **kwargs):
    planner = AdaptivePlanner(LLMPlanner(provider), config=config or AdaptiveConfig(ambiguity=AMBIGUITY))
    return solve(ir(), planner=planner, tools=tools(), **kwargs), planner


@pytest.fixture(scope="module")
def rule_run():
    """What the same run reaches with no provider at all: the availability floor the fallback must hold."""
    return solve(ir(), planner=RuleBasedPlanner(), tools=tools())


FAILURES = [
    (ProviderAccountError("environment variable LLM_API_KEY is not set"), "auth"),
    (ProviderRateLimitError("429: slow down"), "rate_limit"),
    (ProviderTimeoutError("read timed out after 30s"), "timeout"),
    (ProviderUnavailableError("HTTP 500 from upstream"), "network"),
    (MalformedResponseError("body is not a chat completion"), "malformed_output"),
    (BudgetExceededError("call budget exhausted", kind="calls", limit=1, used=2), "budget_exceeded"),
]
"""One injected failure per taxonomy kind."""


# -------------------------------------------------------------------------------------- the fallback, every kind
@pytest.mark.parametrize("failure,kind", FAILURES, ids=[k for _, k in FAILURES])
def test_every_provider_failure_falls_back_on_the_rule_plan(failure, kind, rule_run):
    """The step the provider could not answer is answered by the rule; the run reaches what the rules reach."""
    outcome, planner = adaptive_run(MockProvider([failure]))
    assert outcome.status is rule_run.status is RunStatus.VERIFIED
    assert outcome.stop_reason is rule_run.stop_reason
    assert outcome.result.objective_values == pytest.approx(dict(rule_run.result.objective_values), rel=1e-9)
    refused = [it for it in outcome.trace.iterations if it.kind is RecordKind.REJECTED]
    assert refused == [], "a failure the fallback answered is not a violation"
    asked = outcome.trace.iterations[0]
    assert asked.kind is RecordKind.SOLVE and asked.proposal.raw == rule_run.trace.iterations[0].proposal.raw
    record = asked.proposal.provider_error
    assert record is not None and record.kind is ProviderFailureKind(kind)
    assert record.provider == "mock" and record.mode == "fallback" and record.fallback == "rule_plan"
    assert record.exception == type(failure).__name__ and record.message == str(failure)
    assert asked.proposal.error.startswith(f"the modeling_ambiguity consult could not run: {type(failure).__name__}")
    assert planner.provider_errors == (record,)


@pytest.mark.parametrize("failure,kind", FAILURES, ids=[k for _, k in FAILURES])
def test_the_failure_record_names_exactly_the_kind_the_taxonomy_defines(failure, kind):
    assert classify_provider_error(failure) is ProviderFailureKind(kind)


def test_a_failure_of_another_shape_is_not_classified_as_a_provider_failure():
    with pytest.raises(TypeError, match="not a provider failure"):
        classify_provider_error(ValueError("a bug is not an outage"))


# --------------------------------------------------------------------------------- the failure, real end to end
def test_malformed_output_from_the_model_falls_back_and_its_tokens_are_billed(rule_run):
    """A reply that never validates is the malformed_output kind: the failed attempts cost tokens and a step."""
    outcome, planner = adaptive_run(MockProvider(["{not json", "{also not json"]))
    assert outcome.status is RunStatus.VERIFIED and outcome.stop_reason is rule_run.stop_reason
    record = outcome.trace.iterations[0].proposal.provider_error
    assert record.kind is ProviderFailureKind.MALFORMED_OUTPUT
    assert record.tokens > 0 and "structured output failed" in record.message
    assert outcome.trace.to_dict()["usage"]["tokens"] == record.tokens
    assert planner.provider_errors[0] is record


def test_a_budget_refusal_before_the_call_costs_nothing_and_still_answers_the_step(rule_run):
    """The meter refused the call itself: no request left the process, no token was spent, the run still ran."""
    provider = MockProvider(["never sent"], meter=UsageMeter(max_calls=0))
    outcome, planner = adaptive_run(provider)
    assert provider.requests == [] and provider.meter.calls == 0
    assert outcome.status is RunStatus.VERIFIED and outcome.stop_reason is rule_run.stop_reason
    record = outcome.trace.iterations[0].proposal.provider_error
    assert record.kind is ProviderFailureKind.BUDGET_EXCEEDED
    assert record.tokens == 0 and record.calls == 0
    assert outcome.trace.to_dict()["usage"]["tokens"] == 0


def test_a_budget_crossing_after_the_call_bills_the_response_and_the_run_goes_on(rule_run):
    """The call that crossed ``max_tokens`` is spent, recorded and answered by the rule — not lost."""
    long_rationale = " ".join(f"word{i:02d}" for i in range(60))
    reply = json.dumps({"action": "stop", "rationale": long_rationale})
    meter = UsageMeter(max_tokens=40)
    outcome, planner = adaptive_run(MockProvider([reply], meter=meter))
    record = outcome.trace.iterations[0].proposal.provider_error
    assert record.kind is ProviderFailureKind.BUDGET_EXCEEDED
    assert record.tokens == meter.usage.total > 40, "the crossing response's usage is billed, overrun and all"
    assert outcome.status is RunStatus.VERIFIED and outcome.stop_reason is rule_run.stop_reason
    assert outcome.trace.to_dict()["usage"]["tokens"] == record.tokens


# ------------------------------------------------------------------------------------------------- strict mode
@pytest.mark.parametrize("failure,kind", [FAILURES[0], FAILURES[1], FAILURES[3], FAILURES[4]],
                         ids=["auth", "rate_limit", "network", "malformed_output"])
def test_strict_mode_refuses_the_step_instead_of_answering_it(failure, kind, rule_run):
    """``on_provider_failure="strict"`` keeps the pre-Q-10 behaviour: a violation, a rule-kept run, no hand-over."""
    outcome, planner = adaptive_run(MockProvider([failure]), config=AdaptiveConfig(
        ambiguity=AMBIGUITY, on_provider_failure="strict"))
    refused = [it for it in outcome.trace.iterations if it.kind is RecordKind.REJECTED]
    assert len(refused) == 1 and refused[0].proposal.raw is None
    assert refused[0].proposal.provider_error.kind is ProviderFailureKind(kind)
    assert refused[0].proposal.provider_error.mode == "strict"
    assert refused[0].proposal.provider_error.fallback == "failed_proposal"
    assert outcome.status is RunStatus.VERIFIED and outcome.stop_reason is rule_run.stop_reason, \
        "strict mode still leaves the run to the rules: only the step is refused"


def test_a_plain_llm_planner_failure_is_recorded_as_a_refused_step_not_a_fallback():
    """Only the adaptive planner falls back; a plain LLM run's malformed reply is a refused step, and says so."""
    outcome = solve(ir(), planner=LLMPlanner(MockProvider(["{not json", "{also not json"])), tools=tools())
    first = outcome.trace.iterations[0]
    assert first.kind is RecordKind.REJECTED and first.proposal.raw is None
    record = first.proposal.provider_error
    assert record.kind is ProviderFailureKind.MALFORMED_OUTPUT
    assert record.fallback == "failed_proposal" and record.mode == "strict", "no rule plan answered this step"


def test_a_proposal_cannot_claim_a_fallback_it_did_not_make():
    record = ProviderErrorRecord(ProviderFailureKind.NETWORK, "mock", "ProviderUnavailableError", "down",
                                 mode="fallback", fallback="rule_plan")
    with pytest.raises(ValueError, match="fallback"):
        Proposal(None, 0, "the consult could not run", provider_error=record)
    with pytest.raises(ValueError, match="fallback"):
        Proposal({"action": "stop", "rationale": "rule"}, 0, "the consult could not run",
                 provider_error=replace(record, mode="strict", fallback="failed_proposal"))


def test_strict_mode_stops_on_the_budget_as_before():
    """A budget refusal is a stop reason even in strict mode; strict accounting, no silent fallback."""
    meter = UsageMeter(max_tokens=40)
    long_rationale = " ".join(f"word{i:02d}" for i in range(60))
    outcome, planner = adaptive_run(MockProvider([json.dumps({"action": "stop", "rationale": long_rationale})],
                                                 meter=meter),
                                    config=AdaptiveConfig(ambiguity=AMBIGUITY, on_provider_failure="strict"))
    assert outcome.stop_reason is StopReason.MAX_TOKENS
    assert planner.provider_errors == (), "strict mode stops the loop on the refusal; no fallback was made"
    assert meter.usage.total > 40, "the crossing call is charged to the meter even when strict mode stops"


# -------------------------------------------------------------------- provenance: trace, schema, replay, config
def test_the_fallback_is_a_full_provenance_record_in_the_strict_trace(rule_run, tmp_path):
    """The saved run names provider, kind, exception, message, cost, mode and outcome — and replays equal."""
    outcome, _ = adaptive_run(MockProvider([ProviderRateLimitError("429: slow down")]))
    save_run(outcome, tmp_path)
    assert check_run(tmp_path).verified
    trace = json.loads((tmp_path / "trace.json").read_text())
    assert trace["schemaVersion"] == "1.4" and trace["provider"] == "mock"
    record = trace["iterations"][0]["proposal"]["provider_error"]
    assert record == {"kind": "rate_limit", "provider": "mock", "exception": "ProviderRateLimitError",
                      "message": "429: slow down", "tokens": 0, "calls": None, "cost_usd": None,
                      "mode": "fallback", "fallback": "rule_plan"}
    assert Proposal.from_dict(trace["iterations"][0]["proposal"]).provider_error.kind is ProviderFailureKind.RATE_LIMIT
    assert load_trace(tmp_path) == trace
    assert replay(tmp_path).equal, "the fallback replays: the recorded rule plan answers again identically"


def test_a_1_3_adaptive_trace_keeps_its_triggers_and_replays(tmp_path):
    """A pre-Q-10 run that did consult the model still loads, upgrades without losing its triggers, and replays."""
    reply = json.dumps({"action": "stop", "rationale": "the model's one answer"})
    outcome, _ = adaptive_run(MockProvider([reply]))
    save_run(outcome, tmp_path)
    trace = json.loads((tmp_path / "trace.json").read_text())
    trace["schemaVersion"] = "1.3"
    for item in trace["iterations"]:
        del item["proposal"]["provider_error"]
    triggers = [item["proposal"]["trigger"] for item in trace["iterations"]]
    assert any(triggers), "the run must hold a real consult for this to test anything"
    trace["digest"] = trace_digest(trace)
    (tmp_path / "trace.json").write_bytes(canonical_json(trace))
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    manifest["files"]["trace.json"] = file_digest(canonical_json(trace))
    manifest["trace_digest"] = trace["digest"]
    (tmp_path / "manifest.json").write_bytes(canonical_json(manifest))

    assert load_trace(tmp_path) == trace  # validated against agent-trace-1.3.json
    upgraded = upgrade_trace(trace)
    assert [it["proposal"]["trigger"] for it in upgraded["iterations"]] == triggers
    assert all(it["proposal"]["provider_error"] is None for it in upgraded["iterations"])
    report = replay(tmp_path, tools=tools())
    assert report.equal, (report.integrity, report.differences)


def test_the_failure_and_fallback_round_trip_through_the_proposal_dict(rule_run):
    outcome, _ = adaptive_run(MockProvider([ProviderTimeoutError("read timed out after 30s")]))
    raw = outcome.trace.iterations[0].proposal.to_dict()
    assert Proposal.from_dict(raw).to_dict() == raw
    json.dumps(raw)


def test_the_cli_summary_names_the_consult_the_provider_could_not_answer(tmp_path, capsys):
    """A verified run whose model never answered must say so where the user reads the result, not only in the trace."""
    from orbitopt.cli import main
    case = next(c for c in json.loads((REPO / "tests/data/agent/formulation_cases.json").read_text())["cases"]
                if c["id"] == "FC-017")
    prompt, replies, garbage = tmp_path / "p.txt", tmp_path / "p.replies.json", tmp_path / "garbage.json"
    prompt.write_text(case["prompt"], encoding="utf-8")
    replies.write_text(json.dumps(case["replies"]), encoding="utf-8")
    garbage.write_text(json.dumps(["{not json", "{also not json"]), encoding="utf-8")
    problem_file = tmp_path / "problem.json"

    def run(*argv):
        with pytest.raises(SystemExit) as stop:
            main([str(a) for a in argv])
        return stop.value.code, capsys.readouterr().out

    code, _ = run("agent", "compile", "--prompt-file", prompt, "-o", problem_file, "--provider", "mock",
                  "--mock-replies", replies, "--json")
    assert code == 0
    solve_args = ("agent", "solve", problem_file, "--planner", "adaptive", "--provider", "mock",
                  "--mock-replies", garbage, "--modeling-ambiguity", AMBIGUITY, "--max-iterations", 10,
                  "--max-evaluations", 4000)
    code, out = run(*solve_args, "-o", tmp_path / "run-json", "--json")
    solved = json.loads(out)
    assert code == 0 and solved["verified"]
    [failure] = solved["llm_provider_errors"]
    assert failure["trigger"] == "modeling_ambiguity" and failure["kind"] == "malformed_output"
    assert failure["fallback"] == "rule_plan"
    code, out = run(*solve_args, "-o", tmp_path / "run-text")
    assert "llm failed   malformed_output" in out and "answered by the rule plan" in out


def test_the_fallback_mode_is_provenance_that_round_trips():
    config = AdaptiveConfig(on_provider_failure="strict")
    assert AdaptiveConfig.from_dict(config.to_dict()) == config
    assert config.to_dict()["on_provider_failure"] == "strict"
    assert AdaptiveConfig.from_dict({}).on_provider_failure == "fallback", "fallback is the default"
    with pytest.raises(ValueError, match="on_provider_failure"):
        AdaptiveConfig(on_provider_failure="hopeful")
