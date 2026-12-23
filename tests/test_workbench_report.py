"""Scientific report builder: pure, Qt-free, driven by duck-typed fakes.

The builder must never round a missing piece up into a pass: an empty
report says so, a run-view status carries ``report_source`` verbatim, and
only the guard's re-grade is called independent.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from orbitopt.viz.workbench.report import build_report, report_html, write_report
from orbitopt.viz.workbench.sequence import CLAIMS, REPORT, StageView, State


def _session(**overrides):
    session = SimpleNamespace(
        prompt="", example=None,
        provider=SimpleNamespace(label="Offline mock (no network)", kind="mock", real=False, model=None),
        planner="rule", seed=0, phase="idle",
        draft=None, confirmed=None, limits=None,
        compile_view=None, replay_result=None, result=None,
        run_view=lambda: None,
    )
    return SimpleNamespace(**{**session.__dict__, **overrides})


def _runner(**overrides):
    runner = SimpleNamespace(
        outputs={}, uncertainty=None,
        sequence=[SimpleNamespace(kind="compile"), SimpleNamespace(kind="confirm"),
                  SimpleNamespace(kind="solve.agent"), SimpleNamespace(kind="verify.guard")],
        states=lambda: {"compile": StageView("compile", State.IDLE),
                        "confirm": StageView("confirm", State.IDLE)},
        next=lambda: SimpleNamespace(kind="compile", action="run"),
        global_status=lambda: SimpleNamespace(label="NOT RUN", passed=0, total=4, text="NOT RUN", stale=False),
    )
    return SimpleNamespace(**{**runner.__dict__, **overrides})


def _view(**overrides):
    view = SimpleNamespace(
        meters=[SimpleNamespace(label="Iterations", used=3.0, limit=10.0, unit=""),
                SimpleNamespace(label="Tokens", used=42.0, limit=1000.0, unit="")],
        status="verified", stop_reason="converged", rows=[object(), object(), object()],
        objective_name="f", sense="minimize", best_label="iteration-0002",
        best={"solver_id": "s1", "x": [0.5, 0.5], "objective_values": {"f": 0.5}},
        verdict="passed",
        statuses=[SimpleNamespace(name=c, outcome="passed", reason="ok") for c in CLAIMS],
        report_source="screen of iteration-0002 only: no final verification ran",
        budget=(),
    )
    return SimpleNamespace(**{**view.__dict__, **overrides})


def test_empty_report_says_not_run_and_derives_limitations():
    report = build_report(_session(), _runner(), folder=Path("/tmp/project"))
    assert report.format == "orbitopt.workbench.report/1"
    assert report.project == "project"
    assert dict(report.inputs)["Provider kind"] == "mock"
    assert dict(report.inputs)["Limits"] == "runtime defaults, no project limits set"
    assert report.assumptions == () and report.budgets == () and report.verdicts == ()
    assert report.outputs == ("Stage compile: idle", "Stage confirm: idle")  # stage states only, no run
    assert not report.replay.available and report.replay.status == "not run"
    assert not report.replay.digest_checked
    limitations = " ".join(report.limitations)
    assert "no model is called" in limitations
    assert "Independent verdict not run" in limitations
    assert "No robust pair or statistical audit" in limitations
    assert "Replay not yet checked" in limitations
    assert "Project sets no limits" in limitations
    assert "No run recorded" in limitations and "no run outputs" in limitations
    assert dict(report.meta)["Next step"].startswith("Compile")
    assert dict(report.meta)["Global status"] == "NOT RUN"


def test_compile_assumptions_and_unsupported_entries():
    view = SimpleNamespace(outcome="compile", assumptions=({"field": "c", "value": 3.0}, {"note": "x"}),
                           unsupported={"demand": "no upper bound handling"})
    report = build_report(_session(compile_view=view), _runner())
    assert "c: 3.0" in report.assumptions
    assert any('"note": "x"' in a for a in report.assumptions)
    assert any("Unsupported compile entry: no upper bound handling" in l for l in report.limitations)


def test_run_view_budgets_outputs_and_statuses_carry_report_source():
    report = build_report(_session(run_view=lambda: _view()), _runner())
    assert [(b.label, b.used, b.limit) for b in report.budgets] == [("Iterations", 3.0, 10.0),
                                                                     ("Tokens", 42.0, 1000.0)]
    assert "Run status: verified" in report.outputs
    assert "Iterations: 3" in report.outputs
    assert any("Best point" in o and "0.5" in o for o in report.outputs)
    assert any(o.startswith("Stage compile: idle") for o in report.outputs)
    assert [v.claim for v in report.verdicts] == list(CLAIMS)
    assert all(v.source == "screen of iteration-0002 only: no final verification ran" for v in report.verdicts)
    assert all(v.source != "independent guard re-grade" for v in report.verdicts)
    assert not any("Global optimality not certified" in l for l in report.limitations)  # optimality passed here


def test_guard_verdicts_are_independent_and_optimality_limitation_is_derived():
    guard = SimpleNamespace(verdict="passed",
                            statuses={c: "passed" for c in CLAIMS} | {"optimality_certified": "not_assessed"},
                            reasons={c: "checked" for c in CLAIMS}, notes=())
    report = build_report(_session(run_view=lambda: _view()), _runner(outputs={REPORT: guard}))
    assert all(v.source == "independent guard re-grade" for v in report.verdicts)
    assert {v.claim: v.outcome for v in report.verdicts}["optimality_certified"] == "not_assessed"
    assert any("Global optimality not certified" in l for l in report.limitations)
    assert not any("Independent verdict not run" in l for l in report.limitations)


def test_replay_result_and_project_limits_are_reported():
    replay = SimpleNamespace(status="EQUAL", digest_checked=True, path=Path("/tmp/project/runs/run-1"),
                             parts=[SimpleNamespace(name="replay", status="EQUAL")])
    project = SimpleNamespace(name="Half plane",
                              limits=SimpleNamespace(max_iterations=5, max_evaluations=None,
                                                     max_wall_s=None, max_tokens=None),
                              runs=[], solver=SimpleNamespace(mode="agent", planner="rule", seed=0))
    report = build_report(_session(replay_result=replay, result=object()), _runner(), project, folder=Path("/tmp/project"))
    assert report.project == "Half plane"
    assert report.replay.available and report.replay.status == "EQUAL" and report.replay.digest_checked
    assert "run-1" in report.replay.detail
    assert "max_iterations=5" in dict(report.inputs)["Limits"]
    assert not any("Project sets no limits" in l for l in report.limitations)
    assert not any("Replay not yet checked" in l for l in report.limitations)


def test_draft_and_confirmed_digests():
    session = _session(draft=SimpleNamespace(digest="sha256:aa", valid=True),
                       confirmed=SimpleNamespace(digest=lambda: "sha256:bb"))
    report = build_report(session, _runner())
    assert dict(report.inputs)["Draft digest"] == "sha256:aa"
    assert dict(report.inputs)["Confirmed digest"] == "sha256:bb"


def test_to_dict_is_json_ready_and_write_report_roundtrips(tmp_path):
    report = build_report(_session(run_view=lambda: _view(), prompt="Minimize <x> & y"),
                          _runner())
    doc = report.to_dict()
    assert json.loads(json.dumps(doc)) == doc
    assert doc["budgets"][0] == {"label": "Iterations", "used": 3.0, "limit": 10.0, "unit": ""}
    json_path, html_path = tmp_path / "report.json", tmp_path / "report.html"
    assert write_report(report, json_path, html_path) == doc
    assert json.loads(json_path.read_text(encoding="utf-8")) == doc
    page = html_path.read_text(encoding="utf-8")
    for heading in ("Inputs", "Assumptions", "Budgets", "Outputs", "Independent verdicts", "Limitations", "Replay"):
        assert f"<h2>{heading}</h2>" in page
    assert "Minimize &lt;x&gt; &amp; y" in page  # escaped, never raw markup
    assert "<script" not in page
    assert "not run / none recorded" in report_html(doc)  # empty Assumptions section


def test_budget_events_become_outputs_and_a_limitation():
    report = build_report(_session(run_view=lambda: _view(budget=({"resource": "iterations", "used": 10},))),
                          _runner())
    assert any(o.startswith("Budget event:") for o in report.outputs)
    assert any("budget limit cut the run short" in l for l in report.limitations)


def test_a_diverged_or_self_only_replay_is_a_limitation():
    from orbitopt.viz.optimize import backend

    def report_for(parts, digest_checked):
        result = backend.ReplayResult(Path("run"), parts, None, None, {}, digest_checked)
        return build_report(_session(result=object(), replay_result=result), _runner())

    diverged = report_for((backend.ReplayPart("replay", backend.DIVERGED, ("x",)),), True)
    assert diverged.replay.status == "DIVERGED"
    assert any(line.startswith("Replay diverged") for line in diverged.limitations)
    self_only = report_for((backend.ReplayPart("replay", backend.EQUAL),), False)
    assert self_only.replay.status == "UNVERIFIED"
    assert any("own manifest" in line for line in self_only.limitations)
    equal = report_for((backend.ReplayPart("replay", backend.EQUAL),), True)
    assert not [line for line in equal.limitations if line.startswith("Replay")]


def test_a_replay_result_without_a_path_still_reports():
    result = SimpleNamespace(status="DIVERGED", digest_checked=False, path=None, parts=())
    report = build_report(_session(result=object(), replay_result=result), _runner())
    assert report.replay.detail.startswith("replay: DIVERGED")
