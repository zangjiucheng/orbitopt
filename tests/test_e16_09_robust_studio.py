"""E16-09: the Robust Optimization Studio's Qt-free core end to end.

A spec becomes an IR 1.0 wrapper, a run seals a deterministic/robust pair,
replay re-finds both, and the panels read only stored bytes. Every optimality
or verification claim is checked against the sealed artifacts themselves:
tampering one byte of a sealed file flips a verdict, importing grades through
the same guard that wrote it, and a criterion no merged solver scores refuses
before anything is written.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from orbitopt.optimization import (  # noqa: E402
    Constraint,
    Objective,
    OptimizationProblem,
    Parameter,
    Variable,
)
from orbitopt.viz.robust import analysis, config, studio  # noqa: E402

LOSS = OptimizationProblem(
    id="studio-loss", title="Quadratic loss under uncertain demand",
    variables=(Variable("x", lower=-20.0, upper=40.0, unit="t"),),
    parameters=(Parameter("d1", 3.0, "t", "demand one"), Parameter("d2", 3.0, "t", "demand two")),
    objectives=(Objective("cost", "(x - d1)**2 + (x - d2)**2", unit="t**2"),))

COVER = OptimizationProblem(
    id="studio-cover", title="Capacity against uncertain unit prices",
    variables=(Variable("x1", lower=0.0, upper=12.0, unit="m"), Variable("x2", lower=0.0, upper=12.0, unit="m")),
    parameters=(Parameter("d1", 3.0, "", "price one"), Parameter("d2", 3.0, "", "price two")),
    objectives=(Objective("cost", "0.5*(d1*x1 + d2*x2) + 0.5*(x1 + x2)", unit="m"),),
    constraints=(Constraint("cover", "d1*x1 + d2*x2", ">=", 18.0, unit="m"),))

LOSS_DOC = LOSS.to_dict()
COVER_DOC = COVER.to_dict()


def wrapped(problem=LOSS_DOC, **spec_fields):
    """The wrapper document a UI run spec would produce."""
    return {"schemaVersion": "1.0", "problem": json.loads(json.dumps(problem)),
            "uncertainty": config.uncertainty_section(problem, spec_fields)}


def test_config_folds_the_spec_into_the_ir_and_the_ir_validates_it():
    document = wrapped(problem=COVER_DOC, criterion="worst-case", constraint="cover",
                       uncertain=[{"name": "d1"}, {"name": "d2"}])
    wrapper, errors = config.validate_wrapped(document)
    assert errors == [] and wrapper.xi_names == ("d1", "d2")
    assert config.solver_choice(document) == "robust-counterpart"
    rows = config.criteria_of(document)
    assert rows == [{"label": "Worst case", "target": "cost"}, {"label": "Worst case", "target": "cover"}]
    section = config.uncertainty_section(COVER_DOC, {"criterion": "expectation", "uncertain": [{"name": "d1"}]})
    assert "sets" not in section and section["parameters"][0]["distribution"]["kind"] == "uniform"


@pytest.mark.parametrize("criterion", ["expectation", "worst-case", "cvar"])
def test_the_alpha_the_ui_always_sends_lands_only_on_cvar(criterion):
    document = wrapped(criterion=criterion, alpha=0.8, uncertain=[{"name": "d1"}, {"name": "d2"}])
    assert config.validate_wrapped(document)[1] == []
    operator = document["uncertainty"]["objective_operators"][0]
    assert operator.get("alpha") == (0.8 if criterion == "cvar" else None)


def test_a_constraint_that_reads_no_uncertain_parameter_stays_nominal():
    doc = dataclasses.replace(COVER, constraints=COVER.constraints + (
        Constraint("cap", "x1 + x2", "<=", 20.0, unit="m"),)).to_dict()
    document = wrapped(problem=doc, criterion="expectation", uncertain=[{"name": "d1"}])
    assert config.validate_wrapped(document)[1] == []
    assert [op["name"] for op in document["uncertainty"]["constraint_operators"]] == ["cover"]


def test_unknown_criterion_and_parameter_refuse():
    with pytest.raises(KeyError):
        config.uncertainty_section(COVER_DOC, {"criterion": "minimax", "uncertain": [{"name": "d1"}]})
    with pytest.raises(KeyError):
        config.uncertainty_section(COVER_DOC, {"criterion": "expectation", "uncertain": [{"name": "nope"}]})


def test_expectation_pair_runs_seals_and_loads(tmp_path):
    view = studio.run_experiment(tmp_path, "loss expectation", LOSS_DOC,
                                 {"criterion": "expectation",
                                  "uncertain": [{"name": "d1", "distribution": {"kind": "uniform",
                                                                                "lower": 1.0, "upper": 5.0}},
                                                {"name": "d2", "distribution": {"kind": "uniform",
                                                                                "lower": 1.0, "upper": 5.0}}]},
                                 samples=96, saltelli=16, seed=7)
    assert view["deterministic"]["verdict"] == "passed"
    assert view["robust"]["verdict"] == "passed"
    assert view["robust"]["termination"] == "converged"
    assert abs(view["deterministic"]["x"]["x"] - 3.0) < 0.5
    validation = view["validation"]
    assert len(validation["xi"]) == 96 and len(validation["designs"]["robust"]["values"]) == 96
    det, rob = validation["designs"]["deterministic"], validation["designs"]["robust"]
    assert det["values"] != rob["values"]
    assert json.loads((Path(view["directory"]) / "deterministic" / "evidence.json").read_bytes())["evidence"][0][
        "kind"] == "alternate_solver"


def test_worst_case_pair_records_scenarios(tmp_path):
    view = studio.run_experiment(tmp_path, "cover worst", COVER_DOC,
                                 {"criterion": "worst-case", "constraint": "cover",
                                  "uncertain": [{"name": "d1", "distribution": {"kind": "uniform",
                                                                                "lower": 1.0, "upper": 5.0}},
                                                {"name": "d2", "distribution": {"kind": "uniform",
                                                                                "lower": 1.0, "upper": 5.0}}]},
                                 samples=64, saltelli=16, seed=3)
    assert view["robust"]["verdict"] == "passed"
    assert view["robust"]["termination"] == "converged"
    rows = analysis.worst_case_rows(view["robust"], view["nominals"])
    assert rows and all(row["deviation"] is not None for row in rows)
    assert any("constraint cover" == row["item"] for row in rows)
    assert view["robust"]["x"]["x1"] + view["robust"]["x"]["x2"] > 17.0


def test_replay_re_finds_the_stored_answers(tmp_path):
    view = studio.run_experiment(tmp_path, "loss replay", LOSS_DOC,
                                 {"criterion": "expectation",
                                  "uncertain": [{"name": "d1"}, {"name": "d2"}]},
                                 samples=64, saltelli=16, seed=11)
    report = studio.replay_experiment(view["directory"])
    assert report["consistent"], report
    assert report["sides"]["robust"]["d_objective"] < 1e-6


def test_tampering_a_sealed_file_flips_the_verdict(tmp_path):
    view = studio.run_experiment(tmp_path, "loss tamper", LOSS_DOC,
                                 {"criterion": "expectation", "uncertain": [{"name": "d1"}, {"name": "d2"}]},
                                 samples=48, saltelli=8, seed=5)
    result_path = Path(view["directory"]) / "robust" / "result.json"
    result = json.loads(result_path.read_text())
    result["x"]["x"] = float(result["x"]["x"]) + 1e-9
    result_path.write_text(json.dumps(result, indent=1))
    again = studio.load_experiment(view["directory"])
    assert again["robust"]["verdict"] == "tampered"
    assert "digest" in again["robust"]["verdict_note"]
    det_path = Path(view["directory"]) / "deterministic" / "result.json"
    det_path.write_text(det_path.read_text().replace('"x":', '"X":', 1))
    again = studio.load_experiment(view["directory"])
    assert again["deterministic"]["verdict"] != "passed"


def test_export_import_roundtrip_grades_again(tmp_path):
    view = studio.run_experiment(tmp_path, "loss export", LOSS_DOC,
                                 {"criterion": "expectation", "uncertain": [{"name": "d1"}, {"name": "d2"}]},
                                 samples=48, saltelli=8, seed=2)
    exported = tmp_path / "out"
    studio.export_experiment(view["directory"], exported)
    into = tmp_path / "history"
    into.mkdir()
    outcome = studio.import_experiment(exported, into)
    assert outcome["verdict"] == "passed"
    imported = outcome["view"]
    assert imported["deterministic"]["verdict"] == "passed"
    assert imported["robust"]["verdict"] == "passed"
    assert imported["robust"]["x"] == view["robust"]["x"]


def test_import_sealed_run_outside_the_studio(tmp_path):
    view = studio.run_experiment(tmp_path, "loss sealed", LOSS_DOC,
                                 {"criterion": "expectation", "uncertain": [{"name": "d1"}, {"name": "d2"}]},
                                 samples=48, saltelli=8, seed=9)
    root = tmp_path / "history"
    root.mkdir()
    outcome = studio.import_sealed_run(Path(view["directory"]) / "deterministic", root)
    assert outcome["verdict"] in ("passed", "not_assessed")
    imported = studio.load_experiment(outcome["directory"])
    assert imported["verification_only"] is True
    assert imported["deterministic"]["verdict"] in ("passed", "not_assessed")
    assert any(badge["run"] == "robust" for badge in analysis.verification_badges(imported))


def test_a_criterion_the_problem_cannot_carry_refuses_before_writing(tmp_path):
    target = tmp_path / "never"
    with pytest.raises(ValueError, match="no constraints"):
        studio.run_experiment(target, "loss chance", LOSS_DOC,
                              {"criterion": "chance", "alpha": 0.9,
                               "uncertain": [{"name": "d1"}, {"name": "d2"}]}, samples=32)
    assert not list(target.glob("loss*"))


def test_the_cdf_of_a_large_sample_reaches_one():
    """Above 256 values the CDF is drawn on a subsample; each point keeps its rank in the full sample."""
    summary = analysis.tail_summary([float(v) for v in range(384)])
    assert summary["cdf"]["p"][-1] == pytest.approx(1.0) and len(summary["cdf"]["x"]) == 256
    assert summary["cdf"]["p"][0] == pytest.approx(1 / 384)


def test_analysis_read_models_render_from_stored_bytes(tmp_path):
    view = studio.run_experiment(tmp_path, "loss panels", LOSS_DOC,
                                 {"criterion": "expectation", "uncertain": [{"name": "d1"}, {"name": "d2"}]},
                                 samples=128, saltelli=32, seed=4)
    validation = view["validation"]
    det = analysis.tail_summary(validation["designs"]["deterministic"]["values"])
    rob = analysis.tail_summary(validation["designs"]["robust"]["values"])
    assert det["count"] == 128 and rob["cdf"]["p"][-1] == pytest.approx(1.0)
    assert det["tails"]["0.95"]["cvar"] >= det["tails"]["0.95"]["var"]
    compare = analysis.compare_summaries(det, rob)
    assert compare["available"] and abs(compare["mean"]["delta"]) < 1e-9
    pair = analysis.pareto_points(view)
    assert len(pair["points"]) == 2
    sensitivity = analysis.sensitivity_rows(validation)
    assert sensitivity["method"] == "saltelli-first-order" and len(sensitivity["rows"]) == 2
    assert set(sensitivity["rows"][0]) == {"axis", "score"}
    badges = analysis.verification_badges(view)
    assert any(b["run"] == "deterministic" and b["verdict"] == "passed" for b in badges)
    assert any(b["run"] == "robust" and b["verdict"] == "passed" for b in badges)
