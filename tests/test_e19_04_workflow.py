"""E19-04: the no-code Earth-Mars workflow (#561).

The form builds an E19-01 request and an E18-02 plan; review, edits
and approval are the E18 contract; screening/promotion/qualification
are the E19-02/E19-03 functions over injected data only. Unsupported
destinations and unavailable data are refused, never guessed.
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys

import pytest

from orbitopt.astro import workflow as wf
from orbitopt.astro.qualification import EvaluatorObservables
from orbitopt.astro.screening import PropagationResult
from orbitopt.astro.transfer import Epoch, TransferCandidate
from orbitopt.astro.workflow import (
    WorkflowError,
    approve_workflow_plan,
    build_workflow,
    compare_workflow_reports,
    edit_workflow_plan,
    replay_workflow_bundle,
    review_workflow_plan,
    run_workflow,
    workflow_bundle,
    write_workflow_bundle,
)
from orbitopt.mission.plan import InvalidPlanError, parse_plan
from orbitopt.mission.plan_editing import PlanEdit
from orbitopt.mission.review import render_review_report


def _candidate(cid="cand-1", **overrides):
    kwargs = dict(candidate_id=cid, request_id="earth-mars",
                  departure_epoch=Epoch.from_iso_utc("2026-09-01"), tof_days=200.0,
                  departure_vinf_km_s=3.6, arrival_vinf_km_s=2.9,
                  delta_v_km_s=0.1, arrival_periapsis_km=3889.5)
    kwargs.update(overrides)
    return TransferCandidate(**kwargs)


class ConstantEvaluator:
    def evaluate(self, request, departure_epoch, tof_days):
        return EvaluatorObservables(departure_vinf_km_s=3.5, arrival_vinf_km_s=3.0,
                                    delta_v_km_s=0.1, arrival_periapsis_km=3889.5)


class EchoPropagator:
    def propagate(self, candidate, request):
        return PropagationResult(
            fidelity="high-fidelity", model="echo", converged=True,
            departure_epoch=candidate.departure_epoch, tof_days=candidate.tof_days,
            departure_vinf_km_s=candidate.departure_vinf_km_s,
            arrival_vinf_km_s=candidate.arrival_vinf_km_s,
            delta_v_km_s=candidate.delta_v_km_s,
            arrival_periapsis_km=candidate.arrival_periapsis_km)


def _approved(form=None):
    draft = build_workflow({"destination": "mars", "require_high_fidelity": False,
                            **(form or {})})
    approved = approve_workflow_plan(draft.plan, "reviewer", "2026-12-21T00:00:00Z",
                                     expected_digest=draft.plan.digest())
    return draft, approved


# --- form -> request + plan -------------------------------------------------

def test_form_defaults_to_preset_request_and_validates():
    draft = build_workflow({"destination": "mars"})
    assert (draft.request.origin, draft.request.destination) == ("earth", "mars")
    assert draft.request.constraints.departure.max_c3_km2_s2 == 36.0
    assert draft.request.departure_window.start.mjd2000_utc == 9740.0
    assert review_workflow_plan(draft.plan).ok
    assert render_review_report(review_workflow_plan(draft.plan)).startswith("PLAN earth-mars: VALID")


def test_form_overrides_windows_and_bounds():
    draft = build_workflow({
        "destination": "mars", "plan_id": "my-mars",
        "departure_start": "2026-10-01", "departure_end": "2026-12-01",
        "arrival_start": "2027-01-01", "arrival_end": "2027-06-01",
        "max_c3_km2_s2": 20.0, "min_tof_days": 150.0})
    assert draft.request.request_id == "my-mars" == draft.plan.id
    assert draft.request.constraints.departure.max_c3_km2_s2 == 20.0
    assert draft.request.constraints.transfer.min_tof_days == 150.0
    assert draft.request.constraints.transfer.max_tof_days == 320.0  # preset kept


@pytest.mark.parametrize("form", [
    {"destination": "venus"}, {"destination": "moon"}, {"destination": "pluto"},
    {"origin": "mars", "destination": "earth"}, {"origin": "earth", "destination": "earth"},
])
def test_unsupported_destinations_are_rejected(form):
    with pytest.raises(WorkflowError) as exc:
        build_workflow(form)
    assert exc.value.category == "unsupported_destination"


def test_missing_destination_and_unknown_keys_are_invalid_form():
    with pytest.raises(WorkflowError) as exc:
        build_workflow({})
    assert exc.value.category == "invalid_form"
    with pytest.raises(WorkflowError) as exc:
        build_workflow({"destination": "mars", "colour": "red"})
    assert exc.value.category == "invalid_form"
    with pytest.raises(WorkflowError):  # partial window set
        build_workflow({"destination": "mars", "departure_start": "2026-09-01"})


# --- E18 review / edits / approval -----------------------------------------

def test_review_flags_unregistered_tool_and_edit_moves_digest():
    draft = build_workflow({"destination": "mars"})
    doc = draft.plan.to_dict()
    edited = edit_workflow_plan(doc, [PlanEdit("set", "stages", 0, "tool_id", "transfer.screen.v2")])
    assert not edited.valid
    report = review_workflow_plan(parse_plan(doc, supported_tools=wf.WORKFLOW_TOOLS))
    assert report.ok
    assert edited.issues


def test_edit_drops_stale_approval_and_reapproval_works():
    draft, approved = _approved()
    edited = edit_workflow_plan(approved.to_dict(),
                                [PlanEdit("set", "verifier_requirements", 0, "tolerance", 1e-6)])
    assert edited.valid and edited.digest != approved.digest()
    assert edited.doc.get("approval") is None  # digest moved: stale approval dropped
    reapproved = approve_workflow_plan(edited.plan, "reviewer", "2026-12-21T01:00:00Z",
                                       expected_digest=edited.digest)
    assert reapproved.approval is not None and reapproved.digest() == edited.digest


def test_approval_refuses_stale_expected_digest_and_bad_approver():
    draft = build_workflow({"destination": "mars"})
    with pytest.raises(ValueError):
        approve_workflow_plan(draft.plan, "reviewer", "2026-12-21T00:00:00Z",
                              expected_digest="0" * 64)
    with pytest.raises(InvalidPlanError):
        approve_workflow_plan(draft.plan, "  ", "2026-12-21T00:00:00Z")


# --- run: injected data only -------------------------------------------------

def test_run_screens_and_promotes_injected_candidates():
    draft, approved = _approved({"max_promoted": 2})
    report = run_workflow(draft.request, approved,
                          candidates=[_candidate("c1"), _candidate("c2", departure_vinf_km_s=3.9),
                                      _candidate("bad", departure_vinf_km_s=9.0)],
                          policy=draft.policy)
    assert [p.candidate.candidate_id for p in report.promoted] == ["c1", "c2"]
    assert report.qualification is None and report.passed
    assert report.screening.rejected[0].candidate_id == "bad"
    assert all(c.passed for c in report.comparison)


def test_run_with_propagator_promotes_high_fidelity():
    draft = build_workflow({"destination": "mars"})
    approved = approve_workflow_plan(draft.plan, "reviewer", "2026-12-21T00:00:00Z",
                                     expected_digest=draft.plan.digest())
    report = run_workflow(draft.request, approved, candidates=[_candidate()],
                          propagator=EchoPropagator(), policy=draft.policy)
    assert report.passed and report.promoted[0].propagation is not None


def test_run_refuses_unapproved_plan():
    draft = build_workflow({"destination": "mars", "require_high_fidelity": False})
    with pytest.raises(WorkflowError) as exc:
        run_workflow(draft.request, draft.plan, candidates=[_candidate()], policy=draft.policy)
    assert exc.value.category == "unapproved_plan"


def test_run_refuses_unavailable_data():
    draft, approved = _approved()
    with pytest.raises(WorkflowError) as exc:  # no candidates, no evaluator
        run_workflow(draft.request, approved, policy=draft.policy)
    assert exc.value.category == "unavailable_data"
    with pytest.raises(WorkflowError) as exc:  # empty candidate data
        run_workflow(draft.request, approved, candidates=[], policy=draft.policy)
    assert exc.value.category == "unavailable_data"
    high_fidelity = build_workflow({"destination": "mars"})  # default policy needs a propagator
    approved_hf = approve_workflow_plan(high_fidelity.plan, "reviewer", "2026-12-21T00:00:00Z",
                                        expected_digest=high_fidelity.plan.digest())
    with pytest.raises(WorkflowError) as exc:
        run_workflow(high_fidelity.request, approved_hf, candidates=[_candidate()],
                     policy=high_fidelity.policy)
    assert exc.value.category == "unavailable_data"


def test_run_with_evaluator_generates_candidates_and_qualifies():
    draft, approved = _approved()
    report = run_workflow(draft.request, approved, evaluator=ConstantEvaluator(),
                          policy=draft.policy)
    assert report.mode == "evaluator" and report.qualification is not None
    assert report.qualification.passed and report.passed


# --- comparison ---------------------------------------------------------------

def test_compare_workflow_reports():
    draft, approved = _approved()
    a = run_workflow(draft.request, approved, candidates=[_candidate("c1")], policy=draft.policy)
    b = run_workflow(draft.request, approved, candidates=[_candidate("c1"),
                                                           _candidate("c2", departure_vinf_km_s=3.9)],
                     policy=draft.policy)
    comparison = compare_workflow_reports(a, b)
    assert comparison.same_promoted is False and comparison.best_c3_delta == 0.0
    assert compare_workflow_reports(a, a).identical


# --- bundle + offline replay ---------------------------------------------------

def test_bundle_round_trip_and_replay_rederives_screening(tmp_path):
    draft, approved = _approved()
    report = run_workflow(draft.request, approved,
                          candidates=[_candidate("c1"), _candidate("c2", departure_vinf_km_s=3.9)],
                          policy=draft.policy)
    path = write_workflow_bundle(report, approved, draft.request, tmp_path / "bundle.json")
    result = replay_workflow_bundle(path)
    assert result.verdict == "passed" and not result.qualification_replayed
    assert {c.name for c in result.checks if c.passed} >= {"plan_digest", "screening_rederived"}


def test_replay_detects_tampering_and_rejects_unsupported_request(tmp_path):
    draft, approved = _approved()
    report = run_workflow(draft.request, approved, candidates=[_candidate()], policy=draft.policy)
    bundle = workflow_bundle(report, approved, draft.request)
    tampered = copy.deepcopy(bundle)
    tampered["report"]["screening"]["screened"][0]["cost"] += 1.0
    assert replay_workflow_bundle(tampered).verdict == "failed"
    bad_request = copy.deepcopy(bundle)
    bad_request["request"]["destination"]["name"] = "venus"
    with pytest.raises(WorkflowError) as exc:
        replay_workflow_bundle(bad_request)
    assert exc.value.category == "invalid_bundle"


def test_workflow_report_from_document_verifies_digest():
    draft, approved = _approved()
    report = run_workflow(draft.request, approved, candidates=[_candidate()], policy=draft.policy)
    assert wf.WorkflowReport.from_document(report.to_document()).digest == report.digest
    doc = report.to_document()
    doc["mode"] = "evaluator"
    with pytest.raises(WorkflowError) as exc:
        wf.WorkflowReport.from_document(doc)
    assert exc.value.category == "digest_mismatch"


# --- CLI -----------------------------------------------------------------------

def test_cli_build_review_approve_run_replay_compare(tmp_path):
    import os

    existing_pp = os.environ.get("PYTHONPATH", "")
    pp = f"src{os.pathsep}{existing_pp}" if existing_pp else "src"
    env = dict(os.environ, PYTHONPATH=pp)
    def cli(*args, expect=0):
        result = subprocess.run([sys.executable, "-m", "orbitopt", "transfer", *args],
                                capture_output=True, text=True, env=env)
        assert result.returncode == expect, result.stdout + result.stderr
        return result

    form = tmp_path / "form.json"
    form.write_text(json.dumps({"destination": "mars", "max_promoted": 2}), encoding="utf-8")
    cli("build", "--form", str(form), "--plan", str(tmp_path / "plan.json"),
        "--request", str(tmp_path / "req.json"))
    cli("review", "--plan", str(tmp_path / "plan.json"))
    cli("approve", "--plan", str(tmp_path / "plan.json"), "-o", str(tmp_path / "approved.json"),
        "--approver", "reviewer", "--approved-at", "2026-12-21T00:00:00Z")
    candidates = tmp_path / "cands.json"
    candidates.write_text(json.dumps([_candidate("c1").to_document(),
                                      _candidate("c2", departure_vinf_km_s=3.9).to_document()]),
                          encoding="utf-8")
    cli("run", "--plan", str(tmp_path / "approved.json"), "--request", str(tmp_path / "req.json"),
        "--candidates", str(candidates), "-o", str(tmp_path / "bundle.json"))
    assert "replay passed" in cli("replay", "--bundle", str(tmp_path / "bundle.json")).stdout
    cli("compare", "--a", str(tmp_path / "bundle.json"), "--b", str(tmp_path / "bundle.json"))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"destination": "venus"}), encoding="utf-8")
    cli("build", "--form", str(bad), "--plan", str(tmp_path / "x.json"),
        "--request", str(tmp_path / "y.json"), expect=2)
    malformed = tmp_path / "not_a_bundle.json"
    malformed.write_text("{}", encoding="utf-8")
    cli("compare", "--a", str(malformed), "--b", str(tmp_path / "bundle.json"), expect=2)


def test_form_invalid_constraints_and_windows_raise_workflow_error():
    with pytest.raises(WorkflowError) as exc:
        build_workflow({"destination": "mars", "max_c3_km2_s2": -5.0})
    assert exc.value.category == "invalid_form"
    with pytest.raises(WorkflowError) as exc:
        build_workflow({"destination": "mars",
                        "departure_start": "2027-02-01", "departure_end": "2026-09-01",
                        "arrival_start": "2026-12-01", "arrival_end": "2028-02-01"})
    assert exc.value.category == "invalid_form"


def test_workflow_report_rejects_missing_or_empty_digest_and_bad_comparison():
    draft, approved = _approved()
    report = run_workflow(draft.request, approved, candidates=[_candidate()], policy=draft.policy)
    for mutation in (lambda d: d.pop("digest"), lambda d: d.__setitem__("digest", "")):
        doc = report.to_document()
        mutation(doc)
        with pytest.raises(WorkflowError) as exc:
            wf.WorkflowReport.from_document(doc)
        assert exc.value.category == "digest_mismatch"
    doc = report.to_document()
    doc["comparison"][0]["assessments_agree"] = "false"
    with pytest.raises(WorkflowError) as exc:
        wf.WorkflowReport.from_document(doc)
    assert exc.value.category == "invalid_bundle"


def test_replay_catches_tampered_input_values_and_deleted_digest():
    draft, approved = _approved()
    report = run_workflow(draft.request, approved, candidates=[_candidate("c1")], policy=draft.policy)
    bundle = workflow_bundle(report, approved, draft.request)
    # Tampering arrival_vinf_km_s in inputs (same id, same rank/cost) must fail inputs_match_screened
    tampered = copy.deepcopy(bundle)
    tampered["inputs"]["candidates"][0]["arrival_vinf_km_s"] += 0.25
    res = replay_workflow_bundle(tampered)
    assert res.verdict == "failed"
    assert any(c.name == "inputs_match_screened" and not c.passed for c in res.checks)
    # Deleting report.digest must fail replay (never silently recomputed!)
    tampered2 = copy.deepcopy(bundle)
    tampered2["report"].pop("digest")
    assert replay_workflow_bundle(tampered2).verdict == "failed"
    # Tightening request so promoted candidate becomes infeasible must fail replay
    tampered3 = copy.deepcopy(bundle)
    tampered3["request"]["constraints"]["departure"]["max_c3_km2_s2"] = 1.0
    res3 = replay_workflow_bundle(tampered3)
    assert res3.verdict == "failed"
    assert any(c.name == "independent_reference:c1" and not c.passed for c in res3.checks)
