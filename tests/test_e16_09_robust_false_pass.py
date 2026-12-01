"""A robust run is graded on what it earned: one that did not converge never reads passed (E16 false pass).

Worst-case objectives that are nonlinear in ``x`` or in ``xi`` go through the
cutting-plane loop. The Studio used to stop such a run on its evaluation
budget with a design far from the robust optimum, record the master's lower
bound as the design's cost, and still grade the robust side ``passed``
because its verifier only recomputed digests. These tests pin the analytic
optimum of two such problems, the honesty of a stopped run's reported value,
and a verdict that a non-converged or mis-valued sealed run can never pass.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from orbitopt.optimization import Objective, OptimizationProblem, Parameter, Variable  # noqa: E402
from orbitopt.optimization.problem import Budget  # noqa: E402
from orbitopt.optimization.result import OptimizationResult, Termination  # noqa: E402
from orbitopt.optimization.solvers.registry import default_registry  # noqa: E402
from orbitopt.optimization.uncertainty import parse_uncertain_problem  # noqa: E402
from orbitopt.viz.robust import analysis, config, studio  # noqa: E402

LOSS_DOC = OptimizationProblem(
    id="studio-loss", title="Quadratic loss under uncertain demand",
    variables=(Variable("x", lower=-20.0, upper=40.0, unit="t"),),
    parameters=(Parameter("d1", 3.0, "t", "demand one"), Parameter("d2", 3.0, "t", "demand two")),
    objectives=(Objective("cost", "(x - d1)**2 + (x - d2)**2", unit="t**2"),)).to_dict()

EXPOSURE_DOC = OptimizationProblem(
    id="exposure", title="Exponential price exposure",
    variables=(Variable("x", lower=0.0, upper=10.0, unit=""),),
    parameters=(Parameter("k", 0.0, "", "log price"),),
    objectives=(Objective("cost", "(x - 4)**2 + x*exp(k)", unit=""),)).to_dict()


def uniform(lower, upper):
    return {"kind": "uniform", "lower": lower, "upper": upper}


LOSS_WORST = {"criterion": "worst-case", "uncertain": [{"name": "d1", "distribution": uniform(2.5, 5.0)},
                                                       {"name": "d2", "distribution": uniform(2.5, 5.0)}]}
EXPOSURE_WORST = {"criterion": "worst-case", "uncertain": [{"name": "k", "distribution": uniform(-1.0, 1.0)}]}


def loss_worst_case(x):
    """max over [2.5, 5]^2 of (x - d1)^2 + (x - d2)^2: each square peaks at the farther end of its interval."""
    return 2.0 * max((x - 2.5) ** 2, (x - 5.0) ** 2)


def solve(doc, spec, **kwargs):
    wrapper = parse_uncertain_problem(config.wrapped_document(doc, spec))
    return default_registry().solve_with(wrapper, "robust-counterpart", seed=0, **kwargs)


def test_worst_case_quadratic_loss_reaches_its_analytic_optimum(tmp_path):
    """2*max((x-2.5)^2, (x-5)^2) is least where both squares meet: x = 3.75, worst-case cost 3.125."""
    view = studio.run_experiment(tmp_path, "loss worst", LOSS_DOC, LOSS_WORST, samples=16, saltelli=4, seed=0)
    robust = view["robust"]
    assert robust["termination"] == "converged", robust["message"]
    assert robust["x"]["x"] == pytest.approx(3.75, abs=1e-4)
    assert robust["objective_values"]["cost"] == pytest.approx(3.125, rel=1e-5)
    assert robust["verdict"] == "passed"


def test_worst_case_exponential_exposure_reaches_its_analytic_optimum():
    """For x >= 0 the worst k in [-1, 1] is 1, so the robust cost (x-4)^2 + e*x is least at x = 4 - e/2.

    The loop stops on a value gap of ``cut_tol * (1 + |f|)``, about 1e-6 here, and this minimum is smooth
    with curvature 2, so the design is pinned only to about sqrt(1e-6) = 1e-3 while its cost is pinned tight.
    """
    result = solve(EXPOSURE_DOC, EXPOSURE_WORST, budget=Budget(max_evaluations=studio.DEFAULT_BUDGET))
    x_star = 4.0 - math.e / 2.0
    assert result.termination is Termination.CONVERGED, result.message
    assert result.x["x"] == pytest.approx(x_star, abs=2e-3)
    assert result.objective_values["cost"] == pytest.approx((x_star - 4.0) ** 2 + math.e * x_star, rel=1e-6)
    assert result.optimality_certified and result.independently_verified


def test_a_stopped_cutting_plane_run_reports_the_worst_case_of_its_own_design():
    """Stopped early, the run is honest about it: no convergence, no certificate, and the cost it reports
    is what its design actually risks, not the cutting-plane master's lower bound."""
    result = solve(LOSS_DOC, LOSS_WORST, budget=Budget(max_evaluations=studio.DEFAULT_BUDGET),
                   options={"max_cutting_rounds": 2})
    assert result.termination is Termination.MAX_ITERATIONS
    assert not result.solver_converged and not result.optimality_certified
    assert result.objective_values["cost"] == pytest.approx(loss_worst_case(result.x["x"]), rel=1e-9)


def _reseal_robust(directory: Path, **changes) -> None:
    """Rewrite the robust side's result and seal it again properly: no digest is left stale."""
    from orbitopt.optimization.verification.artifact import seal_run

    record = json.loads((directory / "robust.json").read_text())
    wrapper = parse_uncertain_problem(record["document"])
    stored = OptimizationResult.from_dict(json.loads((directory / "robust" / "result.json").read_text()))
    seal_run(wrapper, dataclasses.replace(stored, **changes), [], directory / "robust")


@pytest.fixture(scope="module")
def converged_pair(tmp_path_factory):
    view = studio.run_experiment(tmp_path_factory.mktemp("pair"), "loss worst", LOSS_DOC, LOSS_WORST,
                                 samples=16, saltelli=4, seed=0)
    return Path(view["directory"])


@pytest.mark.parametrize("termination", [Termination.MAX_EVALUATIONS, Termination.MAX_ITERATIONS,
                                         Termination.TIMEOUT])
def test_a_sealed_robust_run_that_did_not_converge_is_never_graded_passed(converged_pair, tmp_path, termination):
    """Every claim still reads true and every digest is intact; only the termination says the solver stopped.
    The verdict, the badges and the CLI's own grading must all refuse to call that a pass."""
    directory = tmp_path / "copy"
    studio.export_experiment(converged_pair, directory)
    _reseal_robust(directory, termination=termination, solver_converged=True, constraints_satisfied=True,
                   independently_verified=True, optimality_certified=True)

    view = studio.load_experiment(directory)
    assert view["robust"]["verdict"] != "passed"
    badges = {b["run"]: b for b in analysis.verification_badges(view)}
    assert badges["robust"]["verdict"] != "passed"
    assert "not converged" in badges["robust"]["note"]
    assert badges["robust: solver_converged"]["verdict"] == "failed"
    assert badges["robust: optimality_certified"]["verdict"] != "passed"

    from orbitopt.optimization.commands import verify_sealed_run

    assert verify_sealed_run(directory / "robust")["verified"] is False


def test_a_sealed_robust_run_whose_cost_its_design_does_not_attain_fails(converged_pair, tmp_path):
    """A recorded worst-case cost below what the design scores at its own recorded scenario is a lie."""
    directory = tmp_path / "copy"
    studio.export_experiment(converged_pair, directory)
    stored = json.loads((directory / "robust" / "result.json").read_text())
    _reseal_robust(directory, objective_values={"cost": float(stored["objective_values"]["cost"]) - 100.0})

    view = studio.load_experiment(directory)
    assert view["robust"]["verdict"] == "failed"
    assert "cost" in view["robust"]["verdict_note"]
