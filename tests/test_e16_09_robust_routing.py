"""The criteria of the Uncertainty editor each reach the solver that scores them, or say why not (E16-09 routing).

``config.solver_choice`` asks the registry, so every criterion the editor lists
runs end to end on the bundled two-supplier example through the Qt-free core,
except chance constraints, whose one constraint reads no price: that refusal
names the constraint. Every verdict obeys the false-pass rule: a run that did
not converge, or whose design breaks a constraint no uncertainty reaches, never
reads passed.
"""

from __future__ import annotations

import dataclasses
import json
from importlib import resources
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from orbitopt.optimization import Constraint, Objective, OptimizationProblem, Parameter, Variable  # noqa: E402
from orbitopt.optimization.result import OptimizationResult  # noqa: E402
from orbitopt.optimization.solvers.registry import default_registry  # noqa: E402
from orbitopt.optimization.uncertainty import parse_uncertain_problem  # noqa: E402
from orbitopt.viz.robust import config, studio  # noqa: E402

EXAMPLE = json.loads(resources.files("orbitopt").joinpath("data", "robust", "two-supplier-sourcing.json")
                     .read_text(encoding="utf-8"))
SOURCING = EXAMPLE["problem"]
PRICES = [{"name": p["name"], "distribution": p["distribution"]} for p in EXAMPLE["uncertainty"]["parameters"]]

COVER = OptimizationProblem(
    id="studio-cover", title="Capacity against uncertain unit prices",
    variables=(Variable("x1", lower=0.0, upper=12.0, unit="m"), Variable("x2", lower=0.0, upper=12.0, unit="m")),
    parameters=(Parameter("d1", 3.0, "", "price one"), Parameter("d2", 3.0, "", "price two")),
    objectives=(Objective("cost", "0.5*(d1*x1 + d2*x2) + 0.5*(x1 + x2)", unit="m"),),
    constraints=(Constraint("cover", "d1*x1 + d2*x2", ">=", 18.0, unit="m"),)).to_dict()
COVER_PRICES = [{"name": n, "distribution": {"kind": "uniform", "lower": 1.0, "upper": 5.0}} for n in ("d1", "d2")]

ROUTES = {"expectation": "orbitopt.saa", "worst-case": "robust-counterpart", "mean-variance": "orbitopt.saa",
          "cvar": "orbitopt.risk", "dro": "orbitopt.dro"}


def sourcing(criterion, **spec):
    return {"criterion": criterion, "alpha": 0.9, "risk_aversion": 1.0, "uncertain": PRICES, **spec}


def test_every_listed_criterion_is_routed_or_refused():
    """The page lists no criterion the router does not know what to do with."""
    assert set(ROUTES) | {"chance"} == set(config.RISK_CRITERIA)


@pytest.mark.parametrize("criterion", sorted(ROUTES))
def test_each_criterion_routes_to_a_registered_solver_that_takes_it(criterion):
    document = config.wrapped_document(SOURCING, sourcing(criterion))
    chosen = config.solver_choice(document)
    assert chosen == ROUTES[criterion]
    solver = default_registry().get(chosen)   # a registered id, not a name nothing answers to
    check = getattr(solver, "uncertainty_rejection", None)
    if check is not None:
        assert check(parse_uncertain_problem(document)) is None


@pytest.mark.parametrize("criterion", sorted(ROUTES))
def test_the_example_runs_to_a_passed_robust_design_under_every_criterion_that_applies(tmp_path, criterion):
    """Each criterion buys 2 t spot and 8 t on contract (the quotes say 6 and 4) and both sides pass."""
    view = studio.run_experiment(tmp_path, criterion, SOURCING, sourcing(criterion), samples=64, saltelli=8,
                                 seed=1)
    robust = view["robust"]
    assert view["robust_solver"] == ROUTES[criterion]
    assert robust["termination"] == "converged", robust["verdict_note"]
    assert robust["verdict"] == "passed", robust["verdict_note"]
    assert view["deterministic"]["verdict"] == "passed"
    assert robust["x"] == pytest.approx({"x1": 2.0, "x2": 8.0}, abs=1e-3)
    assert robust["x"]["x1"] + robust["x"]["x2"] >= 10.0 - 1e-6   # the tonnes the plan must buy
    designs = view["validation"]["designs"]
    assert designs["robust"]["mean"] < designs["deterministic"]["mean"]


def test_chance_on_the_example_refuses_naming_the_constraint_that_reads_no_price(tmp_path):
    with pytest.raises(ValueError, match=r"no constraint \(need\) reads an uncertain parameter \(p1, p2\)"):
        studio.run_experiment(tmp_path / "never", "chance", SOURCING, sourcing("chance"), samples=32)
    assert not (tmp_path / "never").exists()


def test_chance_bounds_every_constraint_that_reads_xi_at_one_minus_alpha():
    section = config.uncertainty_section(COVER, {"criterion": "chance", "alpha": 0.8, "uncertain": COVER_PRICES})
    assert [op["name"] for op in section["objective_operators"]] == ["cost"]
    assert section["objective_operators"][0]["operator"] == "expectation"
    (bound,) = section["constraint_operators"]
    assert bound["name"] == "cover" and bound["operator"] == "chance"
    assert bound["epsilon"] == pytest.approx(0.2)


def test_chance_runs_end_to_end_and_its_verdict_follows_convergence(tmp_path):
    """At the default budget the risk solver converges and passes; starved of budget it stops, and the
    stopped run reads failed with a note that says what to change."""
    spec = {"criterion": "chance", "alpha": 0.9, "uncertain": COVER_PRICES}
    view = studio.run_experiment(tmp_path, "cover chance", COVER, spec, samples=32, saltelli=4, seed=1)
    assert view["robust_solver"] == "orbitopt.risk"
    assert view["robust"]["termination"] == "converged" and view["robust"]["verdict"] == "passed"

    starved = studio.run_experiment(tmp_path, "cover starved", COVER, spec, samples=32, saltelli=4, seed=1,
                                    budget=20000)
    assert starved["robust"]["termination"] == "max_evaluations"
    assert starved["robust"]["verdict"] == "failed"
    assert "raise the solver budget" in starved["robust"]["verdict_note"]


def test_mean_variance_takes_the_risk_aversion_the_page_sends():
    document = config.wrapped_document(SOURCING, sourcing("mean-variance", risk_aversion=2.5))
    assert document["uncertainty"]["objective_operators"][0]["risk_aversion"] == 2.5
    assert config.validate_wrapped(document)[1] == []
    assert "risk_aversion" not in config.wrapped_document(SOURCING, sourcing("cvar"))["uncertainty"][
        "objective_operators"][0]


def test_dro_ranges_over_a_first_moment_set_the_ir_accepts():
    document = config.wrapped_document(SOURCING, sourcing("dro"))
    (ambiguity,) = document["uncertainty"]["ambiguity_sets"]
    assert ambiguity["kind"] == "moment" and "cov_radius" not in ambiguity
    assert ambiguity["mean"] == pytest.approx([3.5, 3.2])
    assert config.validate_wrapped(document)[1] == []


def test_a_problem_no_solver_takes_refuses_with_every_solvers_reason():
    """A CVaR objective under a worst-case constraint: each candidate names what it cannot carry."""
    document = config.wrapped_document(COVER, {"criterion": "cvar", "alpha": 0.9, "uncertain": COVER_PRICES})
    section = document["uncertainty"]
    section["sets"] = [{"name": "u0", "kind": "interval", "names": ["d1", "d2"], "lower": [1.0, 1.0],
                        "upper": [5.0, 5.0]}]
    section["constraint_operators"] = [{"name": "cover", "operator": "worst_case", "set": "u0"}]
    with pytest.raises(ValueError, match="no merged solver scores this problem") as refused:
        config.solver_choice(document)
    for solver_id in ("robust-counterpart", "orbitopt.saa", "orbitopt.risk", "orbitopt.dro"):
        assert solver_id in str(refused.value)


def test_a_sealed_design_that_breaks_a_constraint_no_uncertainty_reaches_fails(tmp_path):
    """The robust side's feasibility claim is re-checked where it can be: 'need' reads no price, so a design
    below 10 t breaks it under every law, whatever the solver recorded."""
    from orbitopt.optimization.verification.artifact import seal_run

    view = studio.run_experiment(tmp_path, "dro", SOURCING, sourcing("dro"), samples=32, saltelli=4, seed=1)
    directory = Path(view["directory"])
    wrapper = parse_uncertain_problem(json.loads((directory / "robust.json").read_text())["document"])
    stored = OptimizationResult.from_dict(json.loads((directory / "robust" / "result.json").read_text()))
    seal_run(wrapper, dataclasses.replace(stored, x={"x1": 0.0, "x2": 0.0}), [], directory / "robust")

    robust = studio.load_experiment(directory)["robust"]
    assert robust["verdict"] == "failed"
    assert "'need'" in robust["verdict_note"]
    assert robust["grades"]["constraints_satisfied"]["outcome"] == "failed"
