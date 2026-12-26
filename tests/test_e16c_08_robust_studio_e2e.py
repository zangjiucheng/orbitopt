"""E16C-08: The robust pair end to end — the workbench page, the sealed bytes, the verdict.

One suite walks the full user workflow under every criterion the page offers —
configure, run, badges and panels, reopen the artifact from disk in a fresh
page, replay — and then the fail-closed half of the same story: a starved run
renders FAILED with the note that says what to raise, claims no solver made
render NOT_ASSESSED and never PASSED, a contradicted or tampered artifact
reopens as FAILED/TAMPERED, and a refused criterion writes nothing at all.
Export/import round-trips strict-JSON bytes and re-grades every verdict, the
chance certificate's bounds and the DRO ambiguity radius survive the sealed
bytes, and a replay from the persisted record re-derives both stored answers.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from test_e16_09_robust_routing import PRICES, ROUTES, SOURCING  # noqa: E402
from test_e16_09_robust_studio import COVER_DOC, LOSS_DOC  # noqa: E402

from orbitopt.viz.robust import analysis, studio  # noqa: E402

pytest.importorskip("PySide6")

from test_e16_09_robust_studio_workspace import badges, cell, choose, page, pair_on_screen, run  # noqa: E402, F401

COVER_PRICES = [{"name": n, "distribution": {"kind": "uniform", "lower": 1.0, "upper": 5.0}} for n in ("d1", "d2")]


def _start(page, document, *, criterion: str = "expectation", **sizes) -> None:
    """The document in the workbench with every parameter uncertain, one click before the run."""
    page.load_problem(document)
    page.set_uncertainty(True)
    choose(page, criterion)
    for name, value in sizes.items():
        getattr(page.uncertainty, name).setValue(value)


def _set_cover_bounds(page):
    """The uniform(1, 5) quotes the routing tests use, typed into the parameter table."""
    for row in range(page.uncertainty.parameters.rowCount()):
        cell(page, row, "lower").setText("1")
        cell(page, row, "upper").setText("5")


def _reject_constant(token):
    raise AssertionError(f"artifact is not strict JSON: {token}")


def _files(directory: Path) -> dict[str, bytes]:
    return {str(p.relative_to(directory)): p.read_bytes()
            for p in sorted(directory.rglob("*")) if p.is_file()}


def _reseal_robust(directory: Path, **changes) -> None:
    """Rewrite the robust side's result and seal it again properly: no digest is left stale."""
    from orbitopt.optimization.uncertainty import parse_uncertain_problem
    from orbitopt.optimization.result import OptimizationResult
    from orbitopt.optimization.verification.artifact import seal_run

    record = json.loads((directory / "robust.json").read_text())
    wrapper = parse_uncertain_problem(record["document"])
    stored = OptimizationResult.from_dict(json.loads((directory / "robust" / "result.json").read_text()))
    seal_run(wrapper, dataclasses.replace(stored, **changes), [], directory / "robust")


# ------------------------------------------------------------------- happy paths, page-driven

@pytest.mark.parametrize("criterion", sorted(ROUTES))
def test_a_page_visit_configures_runs_badges_reopens_and_replays_under_every_criterion(page, criterion):  # noqa: F811
    """The whole visit under one criterion: run from the widgets, both badges pass, every panel fills, the
    experiment reopens from disk with the badge its bytes carry, and replay reproduces it."""
    page.load_robust_example()
    choose(page, criterion)
    page.uncertainty.samples.setValue(64)
    page.uncertainty.seed.setValue(1)
    run(page)
    found = badges(page)
    assert found["deterministic"] == found["robust"] == "PASSED", found
    assert not {"FAILED", "TAMPERED"} & set(found.values()), found
    view, robust = page.robust.view, page.robust
    assert view["robust_solver"] == ROUTES[criterion]
    assert view["robust"]["x"] == pytest.approx({"x1": 2.0, "x2": 8.0}, abs=1e-3)   # the routing tests' answer

    # every panel renders from the sealed bytes: five tail rows, the Pareto pair, two sensitivity axes
    assert robust.table_tails.rowCount() == 5
    assert len(robust.pareto._points) == 2
    assert robust.table_sensitivity.rowCount() == 2
    if criterion == "worst-case":   # the counterpart records the scenario it paid its worst case at
        assert robust.table_worst.rowCount() >= 1

    page.new()
    page.open_run(Path(view["directory"]))
    assert robust.view["directory"] == view["directory"] and badges(page)["robust"] == "PASSED"
    run(page)
    assert robust.replay_note.text().startswith("EQUAL"), robust.replay_note.text()


def test_chance_bounds_the_covering_constraint_and_its_certificate_survives_the_bytes(page):  # noqa: F811
    """A chance run on the covering problem passes, and the Clopper-Pearson certificate the solver
    sealed — empirical rate between ordered bounds at 95% confidence, the certified upper bound inside
    the requested epsilon — is the same dict the page shows and the strict-JSON file stores."""
    _start(page, COVER_DOC, criterion="chance", samples=32, seed=1)
    _set_cover_bounds(page)
    run(page)
    view = page.robust.view
    assert badges(page)["robust"] == "PASSED" and view["robust_solver"] == "orbitopt.risk"

    solver_evidence = next(item for item in view["robust"]["evidence"] if item["kind"] == "solver")
    certificates = solver_evidence["data"]["violation_certificates"]
    (bound,) = certificates.values()
    assert {"certified_violation_lower_bound", "certified_violation_upper_bound",
            "confidence_level", "empirical_rate", "sample_size"} <= set(bound)
    assert 0.0 <= bound["certified_violation_lower_bound"] <= bound["empirical_rate"]
    assert bound["empirical_rate"] <= bound["certified_violation_upper_bound"] <= 1.0
    assert bound["confidence_level"] == pytest.approx(0.95) and bound["sample_size"] > 0
    assert bound["certified_violation_upper_bound"] <= 0.1 + 1e-9   # 1 - alpha, the requested risk

    sealed = json.loads((Path(view["directory"]) / "robust" / "result.json").read_text())
    stored = next(item for item in sealed["evidence"] if item["kind"] == "solver")
    assert stored["data"]["violation_certificates"] == certificates   # the panel's numbers are the file's


def test_chance_on_the_bundled_example_refuses_before_a_run_and_writes_nothing(page):  # noqa: F811
    """The example's one constraint reads no price: the form says so, and there is no run to start."""
    page.load_robust_example()
    choose(page, "chance")
    why = page.uncertainty.error_label.text()
    assert "no constraint (need)" in why and "reads an uncertain parameter" in why
    page.primary_button.click()
    assert not page.busy and not page.folder.exists()


def test_a_solver_s_refusal_shows_on_the_form_and_writes_no_run(page):  # noqa: F811
    """What only the solver can refuse is found in the run: its message shows, and nothing is recorded."""
    document = json.loads(json.dumps(COVER_DOC))
    document["constraints"][0]["sense"] = "=="
    _start(page, document, criterion="dro", samples=32)
    run(page)
    assert "split into two inequalities" in page.message_label.text(), page.log.toPlainText()
    assert page.editors.currentWidget() is page._pages["uncertainty"] and page.project.runs == ()
    assert page.stage_chips["solve.robust-pair"].text().endswith("failed")


def test_claims_no_solver_made_render_not_assessed_and_never_passed(page):  # noqa: F811
    """An expectation run passes on what SAA did claim; the two claims it never made — independent
    verification and an optimality certificate — read NOT_ASSESSED with a reason, not PASSED."""
    page.load_robust_example()
    page.uncertainty.samples.setValue(64)
    run(page)
    found, notes = badges(page), badges(page, 3)
    assert found["robust"] == "PASSED"
    for claim in ("independently_verified", "optimality_certified"):
        assert found[f"robust: {claim}"] == "NOT_ASSESSED"
        assert "does not claim" in notes[f"robust: {claim}"]
    assert not {"FAILED", "TAMPERED"} & set(found.values())


# ------------------------------------------------------------------- fail-closed rendering

def test_a_starved_chance_run_renders_failed_and_names_the_budget(page):  # noqa: F811
    """Out of solver budget the run seals and reads FAILED: the robust badge fails, the deterministic
    badge still passes, and the note says what to raise. The reopened run keeps the FAILED badge."""
    _start(page, COVER_DOC, criterion="chance", samples=32, budget=20000, seed=1)
    _set_cover_bounds(page)
    run(page)
    found, notes, view = badges(page), badges(page, 3), page.robust.view
    assert found["robust"] == "FAILED" and found["robust: solver_converged"] == "FAILED"
    assert found["deterministic"] == "PASSED" and "FAILED" not in found["deterministic: solver_converged"]
    assert "raise the solver budget" in notes["robust"]
    assert view["robust"]["termination"] == "max_evaluations"
    assert page.runner.global_status().label == "FAILED"

    page.new()
    page.open_run(Path(view["directory"]))
    assert badges(page)["robust"] == "FAILED"          # fail-closed lives in the bytes
    assert page.runner.global_status().label == "FAILED"


def test_a_falsified_or_tampered_copy_reopens_as_failed_never_passed(page, tmp_path):  # noqa: F811
    """Open first a robust run that records a worst-case cost its design does not attain and then a
    byte-tampered one: the Verification tab reads FAILED and TAMPERED, the notes name the mismatch and
    the digest, and neither the robust side nor the title-bar chip ever reads passed."""
    view = studio.run_experiment(tmp_path, "loss worst", LOSS_DOC,
                                 {"criterion": "worst-case", "uncertain": [{"name": "d1"}, {"name": "d2"}]},
                                 samples=16, saltelli=4, seed=0)
    lie = tmp_path / "lie"
    studio.export_experiment(Path(view["directory"]), lie)
    stored = json.loads((lie / "robust" / "result.json").read_text())
    _reseal_robust(lie, objective_values={"cost": float(stored["objective_values"]["cost"]) - 100.0})

    page.open_run(lie)
    assert badges(page)["robust"] == "FAILED" and badges(page)["deterministic"] == "PASSED"
    assert "cost" in badges(page, 3)["robust"] and page.runner.global_status().label == "FAILED"

    tampered = lie / "robust" / "result.json"
    tampered.write_text(tampered.read_text().replace('"objective_values"', '"objective_valuesX"', 1))
    page.open_run(lie)
    assert badges(page)["robust"] == "TAMPERED" and "digest" in badges(page, 3)["robust"]
    assert page.runner.global_status().label == "TAMPERED"


# ------------------------------------------------------------------- export / import / replay

def test_export_writes_strict_bytes_that_open_again(page, tmp_path, monkeypatch):  # noqa: F811
    """Export through the button, byte for byte, every artifact strict JSON (no NaN or Infinity); the copy
    opens in a new project with its badges PASSED."""
    from PySide6.QtWidgets import QFileDialog

    page.load_robust_example()
    page.uncertainty.samples.setValue(128)
    run(page)
    source = Path(page.robust.view["directory"])
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(tmp_path / "out")))
    page.robust.export_button.click()
    exported = tmp_path / "out" / source.name
    assert _files(exported) == _files(source)          # byte-identical, every file
    for name, blob in _files(exported).items():
        if name.endswith(".json"):
            json.loads(blob.decode("utf-8"), parse_constant=_reject_constant)   # strict JSON, per file
    page.robust.export_button.click()
    assert "already exists" in page.message_label.text()

    page.new()
    page.open_run(exported)
    assert pair_on_screen(page) and badges(page)["robust"] == "PASSED"


def test_a_bare_sealed_run_opens_to_look_at_only(page, tmp_path):  # noqa: F811
    view = studio.run_experiment(tmp_path, "pair", LOSS_DOC,
                                 {"criterion": "expectation", "uncertain": [{"name": "d1"}, {"name": "d2"}]},
                                 samples=16, saltelli=4, seed=0)
    page.open_run(Path(view["directory"]) / "deterministic")
    assert pair_on_screen(page) and badges(page)["deterministic"] == "PASSED"
    assert not page.robust.replay_button.isEnabled() and page.session.draft is None


def test_export_import_replay_refuse_a_lie_and_a_failed_pair(tmp_path):
    """A flipped byte in an exported copy comes back as verdict ``tampered`` and a run that sealed FAILED
    comes back as verdict ``failed`` — the import outcome says so and a bare failed sealed run cannot be
    imported at all; replay of an honest pair reproduces both stored answers exactly."""
    view = studio.run_experiment(tmp_path, "honest", LOSS_DOC,
                                 {"criterion": "expectation", "uncertain": [{"name": "d1"}, {"name": "d2"}]},
                                 samples=32, saltelli=4, seed=1)
    exported = tmp_path / "copy"
    studio.export_experiment(view["directory"], exported)
    flipped = exported / "robust" / "result.json"
    flipped.write_text(flipped.read_text().replace('"objective_values"', '"objective_valuesX"', 1))
    outcome = studio.import_experiment(exported, tmp_path / "history")
    assert outcome["verdict"] == "tampered" and outcome["view"]["deterministic"]["verdict"] == "passed"

    starved = studio.run_experiment(tmp_path, "starved", LOSS_DOC,
                                    {"criterion": "expectation", "uncertain": [{"name": "d1"},
                                                                               {"name": "d2"}]},
                                    samples=32, saltelli=4, seed=1, budget=200)
    assert starved["robust"]["verdict"] == "failed"   # budget out before a design: sealed, never sealed over
    failed_import = studio.import_experiment(Path(starved["directory"]), tmp_path / "history")
    assert failed_import["verdict"] == "failed"

    import shutil

    from orbitopt.optimization import OptimizationProblem, Termination
    from orbitopt.optimization.result import OptimizationResult
    from orbitopt.optimization.verification.artifact import seal_run

    failed_run = tmp_path / "failed-run"
    shutil.copytree(Path(starved["directory"]) / "deterministic", failed_run)
    stored_det = OptimizationResult.from_dict(json.loads((failed_run / "result.json").read_text()))
    seal_run(OptimizationProblem.from_dict(LOSS_DOC),
             dataclasses.replace(stored_det, termination=Termination.MAX_EVALUATIONS, solver_converged=False),
             [], failed_run)
    with pytest.raises(ValueError, match="failed grading"):
        studio.import_sealed_run(failed_run, tmp_path / "bare")

    report = studio.replay_experiment(view["directory"])
    assert report["consistent"] and set(report["sides"]) == {"deterministic", "robust"}
    for side in report["sides"].values():
        assert side["equal"] and side["dx"] <= studio.REPLAY_TOL and side["d_objective"] <= studio.REPLAY_TOL
        assert side["termination"] == side["stored_termination"]


def test_a_dro_run_seals_the_ambiguity_set_its_solver_actually_used(tmp_path):
    """The DRO badge says verified because the sealed bytes say so: the first-moment set the config
    folded (mean, radius) is the radius the solver attacked each item at, its worst case sits above
    the reference value, and the optimality evidence closes the duality gap."""
    view = studio.run_experiment(tmp_path, "dro", SOURCING,
                                 {"criterion": "dro", "uncertain": PRICES},
                                 samples=32, saltelli=4, seed=1)
    assert view["robust_solver"] == "orbitopt.dro" and view["robust"]["verdict"] == "passed"
    (ambiguity,) = view["document"]["uncertainty"]["ambiguity_sets"]
    assert ambiguity["kind"] == "moment" and "cov_radius" not in ambiguity

    evidence = {item["kind"]: item for item in view["robust"]["evidence"]}
    items = evidence["analytical"]["data"]["items"]
    attacked = {name: item for name, item in items.items() if item["kind"] == "moment-first"}
    assert attacked and all(item["radius"] == pytest.approx(ambiguity["mean_radius"])
                            for item in attacked.values())              # scope: what it used, sealed
    assert all(item["worst_value"] >= item["reference_value"] - 1e-9    # minimize: worst is worst
               and item["duality_gap"] <= 1e-6 for item in attacked.values())
    assert evidence["optimality_certificate"]["data"]["duality_gap"] <= 1e-6


def test_a_dro_scope_violation_refuses_naming_the_boundary_and_writes_nothing(tmp_path):
    """A dro-scored equality is outside orbitopt.dro's scope: the refusal names the split it needs,
    and no experiment directory appears."""
    from orbitopt.optimization import Constraint, Objective, OptimizationProblem, Parameter, Variable

    eq = OptimizationProblem(
        id="eq-dro", title="equality under an adversarial law",
        variables=(Variable("x", lower=0.0, upper=12.0),),
        parameters=(Parameter("d1", 3.0, "", ""),),
        objectives=(Objective("cost", "x + d1"),),
        constraints=(Constraint("eq", "d1*x", "==", 9.0),)).to_dict()
    with pytest.raises(ValueError, match=r"orbitopt\.dro needs an equality scored by dro_expectation "
                                         r"split into two inequalities"):
        studio.run_experiment(tmp_path / "eq", "eq", eq,
                              {"criterion": "dro", "constraint": "eq",
                               "uncertain": [{"name": "d1",
                                              "distribution": {"kind": "uniform", "lower": 1.0,
                                                               "upper": 5.0}}]},
                              samples=32, saltelli=4, seed=1)
    assert not (tmp_path / "eq").exists()


def test_every_route_replays_from_the_persisted_record_to_the_stored_answers(tmp_path):
    """Replay re-solves from the run record alone — solver ids, seed, budget — and finds the same x,
    the same objectives and the same termination on every route the studio sealed."""
    runs = (("expectation", LOSS_DOC, {"criterion": "expectation", "uncertain": [{"name": "d1"},
                                                                                 {"name": "d2"}]}),
            ("worst-case", LOSS_DOC, {"criterion": "worst-case", "uncertain": [{"name": "d1"},
                                                                              {"name": "d2"}]}),
            ("dro", SOURCING, {"criterion": "dro", "uncertain": PRICES}))
    for name, doc, spec in runs:
        view = studio.run_experiment(tmp_path, name, doc, spec, samples=16, saltelli=4, seed=2)
        report = studio.replay_experiment(view["directory"])
        assert report["consistent"], (name, report["sides"])


def test_badges_render_from_the_view_exactly_as_the_page_renders_them(tmp_path):
    """The page and the read model agree on the verdict table: a starved chance run shows FAILED rows
    for exactly the claims that failed, and the two verdicts the page headlines match the view."""
    view = studio.run_experiment(tmp_path, "cover", COVER_DOC, {"criterion": "chance", "alpha": 0.9,
                                                                "uncertain": COVER_PRICES},
                                 samples=32, saltelli=4, seed=1, budget=20000)
    badges = {b["run"]: b for b in analysis.verification_badges(view)}
    assert badges["robust"]["verdict"] == "failed" and badges["deterministic"]["verdict"] == "passed"
    assert badges["robust: solver_converged"]["verdict"] == "failed"
    assert "raise the solver budget" in badges["robust"]["note"]
    assert badges["robust: constraints_satisfied"]["verdict"] == "passed"   # claims grade apart
