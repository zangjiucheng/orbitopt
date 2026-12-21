"""E29-01: applicability-aware planning and clarification.

Typed selection from the registered tools (required inputs, input schema,
domain, binding types and declared outputs), explicit unsupported results,
assumptions in the review, and plan diffs in the editor.
"""

import json
import os

import pytest

from orbitopt.agent.providers import MockProvider
from orbitopt.agent.tools import builtin_registry
from orbitopt.mission.plan import MissionPlan, parse_plan
from orbitopt.mission.plan_editing import PlanDraft, PlanEdit, diff_plans, render_plan_diff
from orbitopt.mission.review import (
    Drafted,
    NeedsClarification,
    Unsupported,
    draft_plan,
    render_review_report,
    review_plan,
)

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
        "constraints": [{"name": "compute-cap", "subject": "compute-budget", "sense": "<=", "value": 50.0, "unit": ""}],
        "verifier_requirements": [{"name": "check", "method": "independent_propagation",
                                   "observable": "value", "tolerance": 1e-6}],
    }
    doc.update(overrides)
    return doc


def reply(status="draft", plan=None, questions=(), unsupported=None):
    return json.dumps({"status": status, "plan": plan, "questions": list(questions),
                       "assumptions": [], "unsupported_reason": unsupported})


def _parse(doc):
    return parse_plan(doc, supported_tools=IDS)


def _row(doc):
    return review_plan(_parse(doc), registry=REGISTRY).applicability[0]


def test_typed_plan_is_applicable_and_review_shows_assumptions():
    report = review_plan(_parse(plan_doc()), registry=REGISTRY)
    assert report.applicability[0].status == "applicable"
    assert report.ok
    assert report.assumptions and report.assumptions[0].about.startswith("quad")
    text = render_review_report(report)
    assert "ASSUMPTIONS" in text and "integrand" in text.lower()


def test_missing_required_input_is_inapplicable_not_registered():
    doc = plan_doc()
    doc["stages"][0]["inputs"] = [b for b in doc["stages"][0]["inputs"] if b["name"] != "integrand"]
    row = _row(doc)
    assert row.status == "inapplicable"
    assert row.missing_required == ("integrand",)
    assert {i.code for i in row.issues} == {"missing_required_input"}
    assert not review_plan(_parse(doc), registry=REGISTRY).ok


def test_out_of_domain_and_unknown_input_and_output_mismatch():
    doc = plan_doc()
    doc["stages"][0]["inputs"][3]["value"] = 9999  # n domain is 1..256
    doc["stages"][0]["inputs"].append({"name": "bogus", "type": "number", "kind": "constant", "value": 1.0})
    doc["stages"][0]["outputs"].append({"name": "nope", "type": "number"})
    row = _row(doc)
    assert row.status == "inapplicable"
    codes = {i.code for i in row.issues}
    assert {"out_of_domain", "unknown_input", "output_mismatch"} <= codes


def test_wrong_binding_type_and_bad_constant_are_inapplicable():
    doc = plan_doc()
    doc["stages"][0]["inputs"][3]["type"] = "text"  # n is an integer input
    doc["stages"][0]["inputs"][0]["value"] = 42  # integrand must be a string
    codes = {i.code for i in _row(doc).issues}
    assert {"input_type_mismatch", "invalid_input"} <= codes


def test_draft_repairs_missing_required_input_then_drafts():
    bad = plan_doc()
    bad["stages"][0]["inputs"] = [b for b in bad["stages"][0]["inputs"] if b["name"] != "integrand"]
    out = draft_plan("Integrate.", MockProvider([reply(plan=bad), reply(plan=plan_doc())]), registry=REGISTRY)
    assert isinstance(out, Drafted) and out.attempts == 2 and out.report.ok


def test_draft_unrepairable_missing_input_asks_for_clarification():
    bad = plan_doc()
    bad["stages"][0]["inputs"] = [b for b in bad["stages"][0]["inputs"] if b["name"] != "integrand"]
    out = draft_plan("Integrate.", MockProvider([reply(plan=bad)] * 3), registry=REGISTRY)
    assert isinstance(out, NeedsClarification)
    assert out.questions[0].kind == "missing_requirement" and "integrand" in out.questions[0].text


def test_draft_out_of_domain_is_explicitly_unsupported():
    bad = plan_doc()
    bad["stages"][0]["inputs"][3]["value"] = 9999
    out = draft_plan("Integrate with 9999 points.", MockProvider([reply(plan=bad)] * 3), registry=REGISTRY)
    assert isinstance(out, Unsupported) and out.reason.category == "unsupported_tool"
    assert "out_of_domain" in out.reason.explanation or "9999" in out.reason.explanation


def test_draft_unsupported_without_reason_is_explicitly_unsupported():
    out = draft_plan("Fly anywhere.", MockProvider([reply("unsupported")]), registry=REGISTRY)
    assert isinstance(out, Unsupported) and out.reason.category == "other"


def test_diff_reports_changed_added_and_removed_by_key():
    base, edited = plan_doc(), plan_doc()
    edited["resources"][0]["limit"] = 200.0
    edited["verifier_requirements"].append({"name": "extra", "method": "analytical", "observable": "value"})
    edited["constraints"] = []
    changes = diff_plans(base, edited)
    by_key = {(c.section, c.key, c.kind): c for c in changes}
    assert by_key[("resources", "compute-budget", "changed")].field == "limit"
    assert by_key[("verifier_requirements", "extra", "added")].after["method"] == "analytical"
    assert ("constraints", "compute-cap", "removed") in by_key
    text = render_plan_diff(changes)
    assert "~ resources[compute-budget].limit: 100.0 -> 200.0" in text
    assert "+ verifier_requirements[extra]" in text


def test_diff_reorder_is_not_a_change_and_draft_exposes_diff():
    base, edited = plan_doc(), plan_doc()
    edited["stages"] = list(reversed(edited["stages"]))
    assert diff_plans(base, edited) == ()
    assert render_plan_diff(()) == "(no changes from base)"
    draft = PlanDraft.start(plan_doc(), supported_tools=IDS).apply(
        PlanEdit("set", "resources", 0, "limit", 200.0))
    assert [(c.field, c.before, c.after) for c in draft.diff] == [("limit", 100.0, 200.0)]
    assert MissionPlan.from_dict(draft.doc).digest() == draft.digest


@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])


def test_panel_shows_assumptions_and_diff(qapp):
    from orbitopt.viz.plan_review import PlanReviewPanel

    panel = PlanReviewPanel(registry=REGISTRY)
    panel.set_plan(plan_doc())
    assert "ASSUMPTIONS" in panel.review_text.toPlainText()
    assert panel.diff_text.toPlainText() == "(no changes from base)"
    panel._tables["resources"].item(0, 2).setText("200")  # limit column
    assert "resources[compute-budget].limit: 100.0 -> 200.0" in panel.diff_text.toPlainText()
    assert panel.draft.diff
