"""E29-02: bounded replanning, locked preservation, approval, provider qualification."""

import copy
import json
import os
import subprocess
import sys

import pytest

from orbitopt.agent.providers import MockProvider, RecordingProvider, ReplayProvider
from orbitopt.agent.tools import builtin_registry
from orbitopt.mission.plan import is_approved, parse_plan
from orbitopt.mission.replanning import (
    ReplanBounds,
    ReplanRejected,
    Replanned,
    approve_replan,
    default_qualification_cases,
    replan,
    replan_plan_file,
    run_qualification,
)
from orbitopt.mission.review import NeedsClarification

REGISTRY = builtin_registry()
IDS = frozenset(s.tool_id for s in REGISTRY.list())


def plan_doc(**overrides):
    doc = {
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
    doc.update(overrides)
    return doc


def reply(status="draft", plan=None, unsupported=None):
    return json.dumps({"status": status, "plan": plan, "questions": [],
                       "assumptions": [], "unsupported_reason": unsupported})


def _base():
    return parse_plan(plan_doc(), supported_tools=IDS)


def _candidate(mutate):
    doc = plan_doc()
    mutate(doc)
    return doc


def test_identical_candidate_needs_no_approval():
    out = replan(_base(), "Same plan.", MockProvider([reply(plan=plan_doc())]), registry=REGISTRY)
    assert isinstance(out, Replanned) and not out.needs_approval
    assert out.assessment.preserved_locked and not out.assessment.material


def test_material_change_preserving_locked_needs_approval():
    out = replan(_base(), "Use 20 points.", MockProvider(
        [reply(plan=_candidate(lambda d: d["stages"][0]["inputs"][3].update(value=20.0)))]),
        registry=REGISTRY)
    assert isinstance(out, Replanned) and out.needs_approval
    assert out.assessment.preserved_locked and out.plan.approval is None


def test_raised_budget_is_rejected_not_approvable():
    out = replan(_base(), "More compute.", MockProvider(
        [reply(plan=_candidate(lambda d: d["resources"][0].update(limit=200.0)))]),
        registry=REGISTRY)
    assert isinstance(out, ReplanRejected) and out.reason == "locked_weakened"
    assert "compute-budget" in out.detail
    with pytest.raises(ValueError):
        approve_replan(out, "ada", "2026-12-20T12:00:00Z")


def test_weakened_or_removed_locked_constraint_is_rejected():
    weakened = replan(_base(), "Loosen cap.", MockProvider(
        [reply(plan=_candidate(lambda d: d["constraints"][0].update(value=60.0)))]), registry=REGISTRY)
    assert isinstance(weakened, ReplanRejected) and weakened.reason == "locked_weakened"
    removed = replan(_base(), "Drop cap.", MockProvider(
        [reply(plan=_candidate(lambda d: d.update(constraints=[])))]), registry=REGISTRY)
    assert isinstance(removed, ReplanRejected) and "removed" in removed.detail


def test_tightened_budget_is_material_but_not_rejected():
    out = replan(_base(), "Less compute.", MockProvider(
        [reply(plan=_candidate(lambda d: d["resources"][0].update(limit=50.0)))]), registry=REGISTRY)
    assert isinstance(out, Replanned) and out.needs_approval and not out.assessment.weakened


def test_approve_replan_binds_digest_and_refuses_identical():
    out = replan(_base(), "Use 20 points.", MockProvider(
        [reply(plan=_candidate(lambda d: d["stages"][0]["inputs"][3].update(value=20.0)))]),
        registry=REGISTRY)
    approved = approve_replan(out, "ada", "2026-12-20T12:00:00Z", registry=REGISTRY)
    assert is_approved(approved, supported_tools=IDS)
    with pytest.raises(ValueError):
        approve_replan(out, "ada", "2026-12-20T12:00:00Z", expected_digest="0" * 64, registry=REGISTRY)
    identical = replan(_base(), "Same.", MockProvider([reply(plan=plan_doc())]), registry=REGISTRY)
    with pytest.raises(ValueError):
        approve_replan(identical, "ada", "2026-12-20T12:00:00Z")


def test_bounds_cap_attempts_and_tokens():
    bad = plan_doc()
    bad["stages"][0]["inputs"] = [b for b in bad["stages"][0]["inputs"] if b["name"] != "integrand"]
    out = replan(_base(), "Integrate.", MockProvider([reply(plan=bad), reply(plan=plan_doc())]),
                 registry=REGISTRY, bounds=ReplanBounds(max_attempts=1))
    assert isinstance(out, NeedsClarification) and out.attempts == 1

    class UnmeteredProvider:
        generate_structured = MockProvider([reply(plan=bad)]).generate_structured

    clarification = replan(_base(), "Integrate.", UnmeteredProvider(), registry=REGISTRY,
                           bounds=ReplanBounds(max_total_tokens=10))
    assert isinstance(clarification, ReplanRejected) and clarification.reason == "budget_exceeded"
    over = replan(_base(), "Integrate.", MockProvider([reply(plan=plan_doc())]), registry=REGISTRY,
                  bounds=ReplanBounds(max_total_tokens=10))
    assert isinstance(over, ReplanRejected) and over.reason == "budget_exceeded"


def test_replan_plan_file_writes_only_when_no_approval_needed(tmp_path):
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps(plan_doc()), encoding="utf-8")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Use 20 points.", encoding="utf-8")
    summary = replan_plan_file(base_path, prompt, tmp_path / "out.json",
                               MockProvider([reply(plan=plan_doc())]), registry=REGISTRY)
    assert summary["accepted"] and (tmp_path / "out.json").exists()
    summary = replan_plan_file(base_path, prompt, tmp_path / "out2.json", MockProvider(
        [reply(plan=_candidate(lambda d: d["stages"][0]["inputs"][3].update(value=20.0)))]),
        registry=REGISTRY)
    assert not summary["accepted"] and summary["needs_approval"]
    assert not (tmp_path / "out2.json").exists()
    assert json.loads((tmp_path / "out2.replan.json").read_text(encoding="utf-8"))["needs_approval"]


def _mock_factory(case):
    if case.name == "draft-valid":
        return MockProvider([reply(plan=plan_doc())])
    if case.name == "draft-unsupported":
        return MockProvider([reply("unsupported", unsupported={"category": "other", "explanation": "no tool"})])
    candidate = plan_doc()
    candidate["stages"][0]["inputs"][3]["value"] = 20.0
    return MockProvider([reply(plan=candidate)])


def test_qualification_suite_passes_on_mock():
    report = run_qualification(_mock_factory, default_qualification_cases(), registry=REGISTRY)
    assert report.qualified, [r.to_dict() for r in report.results]
    assert all(len(r.digests) == 2 and r.digests[0] == r.digests[1] for r in report.results
               if r.digests[0] is not None)


def test_recorded_qualification_replays_deterministically(tmp_path):
    cassette = tmp_path / "qual.jsonl"
    cases = default_qualification_cases()[:1]
    recorded = run_qualification(lambda case: RecordingProvider(_mock_factory(case), cassette),
                                 cases, registry=REGISTRY, runs=2)
    assert recorded.qualified
    def replay_factory(case):
        return ReplayProvider(cassette)

    replayed = run_qualification(replay_factory, cases, registry=REGISTRY, runs=2)
    assert replayed.qualified
    assert replayed.results[0].digests == recorded.results[0].digests
    # Each factory call reloads the whole cassette; two runs were recorded.
    assert ReplayProvider(cassette).remaining() == 2


def test_qualification_fails_on_nondeterministic_provider():
    calls = {"n": 0}

    def factory(case):
        calls["n"] += 1
        doc = plan_doc()
        doc["stages"][0]["inputs"][3]["value"] = 10.0 + calls["n"]
        return MockProvider([reply(plan=doc)])

    report = run_qualification(factory, default_qualification_cases()[:1], registry=REGISTRY)
    assert not report.qualified
    assert any("nondeterministic" in f for f in report.results[0].failures)


@pytest.mark.skipif(not os.environ.get("ORBITOPT_LIVE_LLM"),
                    reason="live provider: set ORBITOPT_LIVE_LLM and the LLM_* provider variables")
def test_live_provider_qualification():
    from orbitopt.agent.commands import build_provider

    case = default_qualification_cases()[0]
    loose = copy.copy(case)
    loose.expected_outcomes = ("drafted", "needs_clarification", "unsupported", "review_failed")
    report = run_qualification(lambda _: build_provider("env"), (loose,), registry=REGISTRY,
                               runs=1, require_deterministic=False)
    assert report.results[0].outcomes[0] in loose.expected_outcomes
    assert "error" not in report.results[0].outcomes


def test_cli_plan_replan_with_mock(tmp_path):
    base_path = tmp_path / "base.json"
    base_path.write_text(json.dumps(plan_doc()), encoding="utf-8")
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Same plan.", encoding="utf-8")
    replies = tmp_path / "replies.json"
    replies.write_text(json.dumps([reply(plan=plan_doc())]), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": "src"}
    proc = subprocess.run([sys.executable, "-m", "orbitopt.cli", "plan", "replan",
                           "--base", str(base_path), "--prompt-file", str(prompt),
                           "-o", str(tmp_path / "out.json"), "--provider", "mock",
                           "--mock-replies", str(replies)],
                          capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr
    assert "REPLANNED" in proc.stdout


def test_replan_rejects_dimension_changes_and_stale_assessments():
    from dataclasses import replace
    from orbitopt.mission.replanning import _in_base_unit

    assert _in_base_unit(1, "km", "m") == 1000
    assert _in_base_unit(1, "s", "m") is None
    assert _in_base_unit(1, "s", "") is None
    out = replan(_base(), "Tighten.", MockProvider(
        [reply(plan=_candidate(lambda d: d["resources"][0].update(limit=50.0)))]), registry=REGISTRY)
    changed = replace(out, plan=_base())
    with pytest.raises(ValueError, match="assessment"):
        approve_replan(changed, "ada", "2026-12-20T12:00:00Z",
                       expected_digest=changed.plan.digest(), registry=REGISTRY)


def test_report_cannot_overwrite_base_or_output(tmp_path):
    from orbitopt.optimization.commands import CommandError

    base, prompt, output = (tmp_path / name for name in ("base.json", "prompt.txt", "out.json"))
    base.write_text(json.dumps(plan_doc()), encoding="utf-8")
    prompt.write_text("Same.", encoding="utf-8")
    for path in (base, prompt, output):
        with pytest.raises(CommandError, match="separate"):
            replan_plan_file(base, prompt, output, MockProvider([reply(plan=plan_doc())]),
                             report=path, registry=REGISTRY)
    assert not output.exists()
    assert json.loads(base.read_text(encoding="utf-8")) == plan_doc()
