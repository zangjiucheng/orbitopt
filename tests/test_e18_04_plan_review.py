"""E18-04: natural-language plan review and approval.

Mock provider drafts, clarification (model and deterministic), repair of
unknown tools and IR errors, applicability and budget review, recorded
cassette replay with no model call, a live-provider test that runs only
when ORBITOPT_LIVE_LLM is set, graphical (PlanEdit) editing, digest-bound
approval, and the Qt panel offscreen.
"""

import copy
import json
import os
import subprocess
import sys

import pytest

from orbitopt.agent.providers import MockProvider, RecordingProvider, ReplayProvider
from orbitopt.agent.tools import builtin_registry
from orbitopt.mission.plan import InvalidPlanError, is_approved, validate_plan
from orbitopt.mission.plan_editing import PlanDraft, PlanEdit, apply_edits, blank_plan
from orbitopt.mission.review import (
    Drafted,
    NeedsClarification,
    ReviewFailed,
    Unsupported,
    approve_resolved,
    draft_plan,
    draft_plan_file,
    render_review_report,
    review_plan,
)

REGISTRY = builtin_registry()
IDS = frozenset(s.tool_id for s in REGISTRY.list())


def plan_doc(**overrides):
    doc = {
        "schemaVersion": "1.0", "id": "demo", "version": "0.1.0", "title": "demo",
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
        "constraints": [{"name": "compute-cap", "subject": "compute-budget", "sense": "<=", "value": 50.0, "unit": ""}],
        "verifier_requirements": [{"name": "check", "method": "independent_propagation",
                                   "observable": "value", "tolerance": 1e-6}],
    }
    doc.update(overrides)
    return doc


def reply(status="draft", plan=None, questions=(), unsupported=None):
    return json.dumps({"status": status, "plan": plan, "questions": list(questions),
                       "assumptions": [], "unsupported_reason": unsupported})


def draft_with(doc, registry=REGISTRY):
    return draft_plan("Integrate over [0, 1] and report.", MockProvider([reply(plan=doc)]),
                      registry=registry)


def test_draft_validates_and_review_shows_applicability_and_budgets():
    out = draft_with(plan_doc())
    assert isinstance(out, Drafted) and out.attempts == 1
    assert validate_plan(out.plan, supported_tools=IDS) == []
    assert {a.stage_id: a.status for a in out.report.applicability} == {
        "quad": "applicable", "report": "tool_less"}
    assert out.report.budgets[0].status == "within_budget"
    text = render_review_report(out.report)
    assert "APPLICABILITY" in text and "BUDGETS" in text and "numerics.gauss_legendre.v1" in text


def test_model_clarification_is_needs_clarification():
    out = draft_plan("Integrate?", MockProvider([reply("needs_clarification", None, questions=[
        {"kind": "missing_requirement", "text": "What interval?", "about": "/stages/0"}])]),
        registry=REGISTRY)
    assert isinstance(out, NeedsClarification)
    assert out.questions[0].text == "What interval?"


def test_deterministic_missing_constant_value_is_clarified():
    doc = plan_doc()
    doc["stages"][0]["inputs"][0].pop("value")
    out = draft_with(doc)
    assert isinstance(out, NeedsClarification)
    assert out.questions[0].kind == "missing_requirement" and "value" in out.questions[0].text


def test_unknown_tool_gets_one_repair_turn_then_drafts():
    bad = plan_doc()
    bad["stages"][0]["tool_id"] = "numerics.gauss_legendre.v9"
    out = draft_plan("Integrate.", MockProvider([reply(plan=bad), reply(plan=plan_doc())]),
                     registry=REGISTRY)
    assert isinstance(out, Drafted) and out.attempts == 2


def test_unrepairable_draft_is_review_failed():
    bad = plan_doc()
    bad["version"] = "not-semver"
    out = draft_plan("Integrate.", MockProvider([reply(plan=bad)] * 3), registry=REGISTRY)
    assert isinstance(out, ReviewFailed) and out.attempts == 3


def test_model_unsupported_is_unsupported():
    out = draft_plan("Fly anywhere.", MockProvider([reply("unsupported", None, unsupported={
        "category": "unsupported_tool", "explanation": "no tool flies anywhere"})]), registry=REGISTRY)
    assert isinstance(out, Unsupported) and out.reason.category == "unsupported_tool"


def test_review_flags_over_budget_no_budget_and_unregistered():
    doc = plan_doc()
    doc["stages"][0]["resources"][0]["quantity"] = 250.0
    doc["stages"][0]["tool_id"] = "orbit.unknown.v1"
    doc["stages"][1]["resources"] = [{"name": "data", "kind": "data", "quantity": 3.0, "unit": ""}]
    report = review_plan(draft_with(plan_doc()).plan if False else _parse(doc))
    assert report.budgets[0].status == "over_budget"
    assert any(b.status == "no_budget" for b in report.budgets)
    assert report.applicability[0].status == "unregistered"
    assert not report.valid


def _parse(doc):
    from orbitopt.mission.plan import parse_plan

    try:
        return parse_plan(doc, supported_tools=IDS)
    except InvalidPlanError:
        from orbitopt.mission.plan import MissionPlan
        return MissionPlan.from_dict(doc)


def test_review_flags_missing_verifier_requirement_and_unused_budget():
    doc = plan_doc()
    doc["verifier_requirements"] = []
    doc["resources"].append({"name": "spare", "kind": "data", "limit": 5.0, "unit": ""})
    report = review_plan(_parse(doc))
    assert any(m.code == "no_verifier_requirement" for m in report.missing)
    assert "spare" in report.unused_budgets


def test_recorded_cassette_replays_without_a_model(tmp_path):
    cassette = tmp_path / "cassette.jsonl"
    out = draft_plan("Integrate.", RecordingProvider(MockProvider([reply(plan=plan_doc())]), cassette),
                     registry=REGISTRY)
    assert isinstance(out, Drafted)
    replayed = ReplayProvider(cassette)
    again = draft_plan("Integrate.", replayed, registry=REGISTRY)
    assert isinstance(again, Drafted) and again.plan.digest() == out.plan.digest()
    replayed.assert_exhausted()


@pytest.mark.skipif(not os.environ.get("ORBITOPT_LIVE_LLM"),
                    reason="live provider: set ORBITOPT_LIVE_LLM and the LLM_* provider variables")
def test_live_provider_draft():
    from orbitopt.agent.commands import build_provider

    provider = build_provider("env")
    out = draft_plan("Integrate f(x)=x over [0, 1] with Gauss-Legendre and report the value.",
                     provider, registry=REGISTRY)
    assert out.outcome in ("drafted", "needs_clarification", "unsupported", "review_failed")


def test_draft_plan_file_writes_only_valid_drafts(tmp_path):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Integrate.", encoding="utf-8")
    summary = draft_plan_file(prompt, tmp_path / "plan.json", MockProvider([reply(plan=plan_doc())]))
    assert summary["accepted"] and summary["plan_digest"]
    assert json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))["id"] == "demo"
    summary = draft_plan_file(prompt, tmp_path / "nope.json",
                              MockProvider([reply("needs_clarification", None, questions=[
                                  {"kind": "ambiguity", "text": "Which function?"}])]))
    assert not summary["accepted"] and not (tmp_path / "nope.json").exists()


def test_cli_plan_draft_with_mock(tmp_path):
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Integrate.", encoding="utf-8")
    replies = tmp_path / "replies.json"
    replies.write_text(json.dumps([reply(plan=plan_doc())]), encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": "src"}
    proc = subprocess.run([sys.executable, "-m", "orbitopt.cli", "plan", "draft",
                           "--prompt-file", str(prompt), "-o", str(tmp_path / "plan.json"),
                           "--provider", "mock", "--mock-replies", str(replies)],
                          capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr
    assert "DRAFTED" in proc.stdout


def test_plan_editing_set_add_remove_and_digest():
    draft = PlanDraft.start(plan_doc(), supported_tools=IDS)
    assert draft.valid and draft.digest
    edited = draft.apply(PlanEdit("set", "resources", 0, "limit", 200.0))
    assert edited.valid and edited.digest != draft.digest
    assert edited.doc["resources"][0]["limit"] == 200.0
    assert apply_edits(draft.base, edited.edits) == edited.doc
    added = draft.apply(PlanEdit("add", "verifier_requirements"))
    assert added.valid and len(added.doc["verifier_requirements"]) == 2
    removed = added.apply(PlanEdit("remove", "verifier_requirements", 1))
    assert removed.doc == draft.doc
    bad = draft.apply(PlanEdit("set", "resources", 0, "limit", -1.0))
    assert not bad.valid and bad.issues
    assert PlanDraft.start(blank_plan(), supported_tools=IDS).valid


def test_editing_a_locked_constraint_moves_the_protected_fingerprint():
    draft = PlanDraft.start(plan_doc(), supported_tools=IDS)
    edited = draft.apply(PlanEdit("set", "constraints", 0, "value", 49.0))
    assert edited.protected_changed
    assert edited.locked_fingerprint != draft.locked_fingerprint


def test_approve_resolved_binds_to_the_resolved_digest():
    plan = _parse(plan_doc())
    approved = approve_resolved(plan, "ada", "2026-12-20T12:00:00Z",
                                expected_digest=plan.digest(), registry=REGISTRY)
    assert approved.approval.plan_digest == plan.digest()
    assert is_approved(approved, supported_tools=IDS, now="2026-12-21T00:00:00Z")
    with pytest.raises(ValueError):
        approve_resolved(plan, "ada", "2026-12-20T12:00:00Z", expected_digest="0" * 64,
                         registry=REGISTRY)
    import dataclasses
    with pytest.raises(InvalidPlanError):
        approve_resolved(dataclasses.replace(plan, version="1"), "ada", "2026-12-20T12:00:00Z",
                         registry=REGISTRY)
    from orbitopt.mission.plan import approve
    edited = dataclasses.replace(approved, version="0.2.0")
    assert not is_approved(edited, supported_tools=IDS, now="2026-12-21T00:00:00Z")


# ------------------------------------------------------------------ Qt panel
@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_panel_shows_review_and_edits_cells(qapp):
    from orbitopt.viz.plan_review import PlanReviewPanel

    panel = PlanReviewPanel(registry=REGISTRY)
    panel.set_plan(plan_doc())
    assert "numerics.gauss_legendre.v1" in panel.review_text.toPlainText()
    assert panel.digest_label.text().startswith("Digest: ") and panel.approve_button.isEnabled()
    before = panel.draft.digest
    table = panel._tables["resources"]
    table.item(0, 2).setText("200")  # limit column
    assert panel.draft.doc["resources"][0]["limit"] == 200.0
    assert panel.draft.digest != before


def test_panel_approves_bound_to_shown_digest(qapp):
    from orbitopt.viz.plan_review import PlanReviewPanel

    panel = PlanReviewPanel(registry=REGISTRY)
    panel.set_plan(plan_doc())
    seen = []
    panel.approved.connect(seen.append)
    panel.approver.setText("ada")
    panel.approved_at.setText("2026-12-20T12:00:00Z")
    panel._approve()
    assert seen and seen[0].approval.plan_digest == panel.draft.digest


# ---------------------------------------------------------------- acceptance regressions
from orbitopt.mission.plan import MissionPlan, approve, parse_plan  # noqa: E402


def test_approve_resolved_refuses_an_invalid_approval():
    plan = parse_plan(plan_doc(), supported_tools=IDS)
    with pytest.raises(InvalidPlanError):
        approve_resolved(plan, "", "2026-01-01T00:00:00Z", supported_tools=IDS)
    with pytest.raises(InvalidPlanError):
        approve_resolved(plan, "alice", "not-a-date", supported_tools=IDS)


def test_edited_approved_plan_can_be_reapproved():
    approved = approve_resolved(parse_plan(plan_doc(), supported_tools=IDS), "alice",
                                "2026-01-01T00:00:00Z", supported_tools=IDS)
    doc = approved.to_dict()
    doc["resources"][0]["limit"] = 90.0
    edited = MissionPlan.from_dict(doc)
    again = approve_resolved(edited, "alice", "2026-01-02T00:00:00Z",
                             expected_digest=edited.digest(), supported_tools=IDS)
    assert is_approved(again, supported_tools=IDS)
    # The editor drops the stale approval so the draft stays valid and approvable,
    # and keeps it across an edit that does not move the digest.
    draft = PlanDraft.start(approved.to_dict(), supported_tools=IDS)
    assert "approval" in draft.apply(PlanEdit("set", "stages", 1, "description", "words")).doc
    edited_draft = draft.apply(PlanEdit("set", "resources", 0, "limit", 90.0))
    assert edited_draft.valid and "approval" not in edited_draft.doc


def test_digest_covers_constant_values_exactly():
    def with_value(value):
        doc = plan_doc()
        doc["stages"][0]["inputs"][0] = {"name": "a", "type": "obj", "kind": "constant", "value": value}
        return MissionPlan.from_dict(doc).digest()

    assert with_value({"description": "ALPHA"}) != with_value({"description": "BETA"})
    assert with_value(100000000000001) != with_value(100000000000002)
    # The schema's own descriptions stay cosmetic.
    doc = plan_doc()
    doc["stages"][0]["description"] = "anything"
    assert MissionPlan.from_dict(doc).digest() == MissionPlan.from_dict(plan_doc()).digest()


def test_huge_integer_and_list_tool_id_do_not_crash():
    doc = plan_doc()
    doc["resources"][0]["limit"] = 10 ** 400
    with pytest.raises(InvalidPlanError):
        parse_plan(doc, supported_tools=IDS)
    bad = plan_doc()
    bad["stages"][0]["tool_id"] = ["numerics.gauss_legendre.v1"]
    out = draft_plan("x", MockProvider([reply(plan=bad)] * 3), registry=REGISTRY)
    assert isinstance(out, ReviewFailed)


def test_budget_review_converts_units():
    doc = plan_doc(constraints=[], resources=[{"name": "prop", "kind": "propellant", "limit": 1000.0, "unit": "g"}])
    doc["stages"][0]["resources"] = [{"name": "p", "kind": "propellant", "quantity": 2.0, "unit": "kg"}]
    report = review_plan(parse_plan(doc, supported_tools=IDS), registry=REGISTRY)
    assert report.budgets[0].status == "over_budget" and report.budgets[0].required == pytest.approx(2000.0)
    assert not report.ok
    doc["stages"][0]["resources"][0]["unit"] = "s"
    mismatch = review_plan(parse_plan(doc, supported_tools=IDS), registry=REGISTRY)
    assert mismatch.budgets[0].status == "unit_mismatch" and not mismatch.ok


def test_constraint_on_dotted_stage_id():
    doc = plan_doc(constraints=[{"name": "c", "subject": "q.uad.value", "sense": "<=", "value": 1.0, "unit": ""}])
    doc["stages"][0]["id"] = "q.uad"
    doc["stages"][1]["depends_on"] = ["q.uad"]
    doc["stages"][1]["inputs"][0]["source_stage"] = "q.uad"
    assert validate_plan(MissionPlan.from_dict(doc), supported_tools=IDS) == []
    doc["constraints"][0]["subject"] = "q.uad.nope"
    codes = {e.code.value for e in validate_plan(MissionPlan.from_dict(doc), supported_tools=IDS)}
    assert codes == {"unknown_output"}


def test_protected_change_visible_when_base_was_invalid():
    base = plan_doc()
    base["stages"][0]["tool_id"] = "not.registered.v1"
    draft = (PlanDraft.start(base, supported_tools=IDS)
             .apply(PlanEdit("set", "stages", 0, "tool_id", "numerics.gauss_legendre.v1"))
             .apply(PlanEdit("set", "resources", 0, "limit", 1e9)))
    assert draft.valid and draft.protected_changed


def test_draft_plan_file_unwritable_output_is_a_command_error(tmp_path):
    from orbitopt.optimization.commands import CommandError

    prompt = tmp_path / "p.txt"
    prompt.write_text("Integrate.")
    with pytest.raises(CommandError):
        draft_plan_file(prompt, tmp_path / "missing" / "plan.json", MockProvider([reply(plan=plan_doc())]))
