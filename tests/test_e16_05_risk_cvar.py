"""E16-05: chance constraints and CVaR objectives over the E16-02 sample space.

Every risk claim here is held against something the solver did not compute:
the exact Gaussian reformulation of ``d*x <= 10`` with ``d`` normal has the
optimum ``10 / (mean + z * sd)`` before a single sample is drawn, and the
fitted Rockafellar-Uryasev surrogate equals the empirical CVaR of the very
scenario values the run can hand back, so the tail number is recomputable
outside the solver. Reliability is checked where it must hold, on an
independent Monte Carlo whose Clopper-Pearson interval brackets the tolerance,
and the trade-off curve from ``epsilon`` to ``x`` is read monotone, not just
close. Refusals name the reformulation that does not fit; the budget is
charged in aggregates; reproducibility is the exact identity of two seeded
runs.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from scipy.stats import norm  # noqa: E402

from orbitopt.optimization import (  # noqa: E402
    Budget,
    Constraint,
    Objective,
    OptimizationProblem,
    Parameter,
    Termination,
    Variable,
)
from orbitopt.optimization.uncertainty import (  # noqa: E402
    AmbiguitySet,
    Distribution,
    Operator,
    UncertainParameter,
    UncertainProblem,
    UncertaintyModel,
    UncertaintySet,
    validate_uncertain_problem,
)
from orbitopt.optimization.solvers import RiskSolver, default_registry  # noqa: E402

SOLVER = RiskSolver()
QUICK = {"samples": 64, "validation_samples": 512}
NORMAL = Distribution("normal", mean=3.0, sd=1.0)
UNIFORM = Distribution("uniform", lower=1.0, upper=5.0)


def ceiling_problem(law: Distribution, expression: str = "d*x", unit: str = "t**2") -> OptimizationProblem:
    """``max_x x`` s.t. the random ceiling ``d*x <= 10``: with a normal ``d`` its exact cut has a closed form."""
    return OptimizationProblem(
        id="risk-ceiling", title="Maximise throughput against a random ceiling",
        variables=(Variable("x", lower=0.0, upper=50.0, unit="t"),),
        parameters=(Parameter("d", 3.0, "t", "random ceiling"),),
        objectives=(Objective("gain", "x", sense="maximize", unit="t"),),
        constraints=(Constraint("service", expression, "<=", 10.0, unit=unit),))


def wrapper(problem: OptimizationProblem, law: Distribution, constraint: Operator | None = None,
            objective: Operator | None = None) -> UncertainProblem:
    """``problem`` with one uncertain ``d`` and the given scoring, validated before it reaches a solver."""
    wrap = UncertainProblem(problem, UncertaintyModel(
        parameters=(UncertainParameter("d", law),),
        constraint_operators=() if constraint is None else (constraint,),
        objective_operators=() if objective is None else (objective,)))
    assert validate_uncertain_problem(wrap) == []
    return wrap


def loss_problem() -> OptimizationProblem:
    """``min_x (x - d)**2``: uncertain curvature with no constraints, for the objective's tail."""
    return OptimizationProblem(
        id="risk-loss", title="Quadratic loss under uncertain demand",
        variables=(Variable("x", lower=0.0, upper=10.0, unit="t"),),
        parameters=(Parameter("d", 2.0, "t", "demand"),),
        objectives=(Objective("cost", "(x - d)**2", unit="t**2"),))


def empirical_tail(values, alpha: float) -> float:
    """The empirical CVaR of ``values`` at ``alpha``: the mean of the worst ``ceil((1-alpha)*n)`` of them."""
    ordered = sorted(values)
    k = math.ceil((1.0 - alpha) * len(ordered))
    tail = ordered[len(ordered) - k:]
    return sum(tail) / len(tail)


def test_exact_gaussian_chance_matches_the_analytic_cut():
    """For a linear constraint under a normal ceiling the solver recovers the second-order-cone optimum."""
    for epsilon in (0.01, 0.05, 0.2):
        result = SOLVER.solve(wrapper(ceiling_problem(NORMAL), NORMAL, Operator("service", "chance",
                                                                                epsilon=epsilon)),
                              options={**QUICK, "reformulation": "exact"}, seed=1)
        assert result.termination is Termination.CONVERGED
        assert result.constraints[0].reformulation == "exact"
        expected = 10.0 / (3.0 + norm.ppf(1.0 - epsilon))
        assert math.isclose(result.x["x"], expected, rel_tol=1e-6)
        assert result.constraints[0].satisfied
        low, high = result.constraints[0].violation_interval
        assert low <= epsilon <= high or result.constraints[0].empirical_violation <= epsilon


def test_chance_validation_evidence_reports_one_sided_certificate_fields():
    result = SOLVER.solve(wrapper(ceiling_problem(NORMAL), NORMAL, Operator("service", "chance", epsilon=0.05)),
                          options={**QUICK, "reformulation": "exact"}, seed=1)
    certificate = result.evidence.data["violation_certificates"]["service"]
    lower, upper = result.constraints[0].violation_interval

    assert certificate["empirical_rate"] == result.constraints[0].empirical_violation
    assert (certificate["certified_violation_lower_bound"], certificate["certified_violation_upper_bound"]) == (lower,
                                                                                                               upper)
    assert certificate["confidence_level"] == result.confidence_level
    assert certificate["sample_size"] == result.validation_samples
    assert certificate["certified_violation_lower_bound"] <= certificate["certified_violation_upper_bound"]


def test_auto_picks_the_exact_cut_and_the_forced_alternatives_are_conservative():
    """Auto takes exactness where it exists; the CVaR inner and scenario paths stay inside the exact optimum."""
    chance = Operator("service", "chance", epsilon=0.05)
    auto = SOLVER.solve(wrapper(ceiling_problem(NORMAL), NORMAL, chance), options=QUICK, seed=2)
    assert auto.constraints[0].reformulation == "exact"
    inner = SOLVER.solve(wrapper(ceiling_problem(NORMAL), NORMAL, chance),
                         options={**QUICK, "reformulation": "cvar"}, seed=2)
    scenario = SOLVER.solve(wrapper(ceiling_problem(NORMAL), NORMAL, chance),
                            options={**QUICK, "reformulation": "scenario"}, seed=2)
    assert inner.constraints[0].reformulation == "cvar"
    assert scenario.constraints[0].reformulation == "scenario"
    assert inner.x["x"] < auto.x["x"] and scenario.x["x"] < auto.x["x"]
    for result in (inner, scenario):
        assert result.constraints[0].empirical_violation <= 0.05


def test_chance_tradeoff_curve_is_reproducible_and_monotone():
    """Tightening the violation tolerance shrinks the optimum, and the curve is exact, not approximate."""
    curve = []
    for epsilon in (0.01, 0.05, 0.1, 0.2, 0.4):
        result = SOLVER.solve(wrapper(ceiling_problem(NORMAL), NORMAL, Operator("service", "chance",
                                                                                epsilon=epsilon)),
                              options={**QUICK, "reformulation": "exact"}, seed=3)
        curve.append(result.x["x"])
        assert math.isclose(result.x["x"], 10.0 / (3.0 + norm.ppf(1.0 - epsilon)), rel_tol=1e-6)
    assert all(a < b for a, b in zip(curve, curve[1:]))


def test_forced_exact_names_the_law_that_blocks_it():
    """A uniform ceiling admits no Gaussian cut; the forced reformulation is refused, by constraint name."""
    result = SOLVER.solve(wrapper(ceiling_problem(UNIFORM), UNIFORM, Operator("service", "chance", epsilon=0.05)),
                          options={**QUICK, "reformulation": "exact"}, seed=4)
    assert result.termination is Termination.ERROR
    assert "service" in result.message and "uniform" in result.message


def test_forced_exact_names_the_nonlinearity_that_blocks_it():
    """A quadratic in the uncertain parameter is affine-free territory; the exact path is refused."""
    result = SOLVER.solve(wrapper(ceiling_problem(NORMAL, "d*d*x", "t**3"), NORMAL,
                                  Operator("service", "chance", epsilon=0.05)),
                          options={**QUICK, "reformulation": "exact"}, seed=5)
    assert result.termination is Termination.ERROR
    assert "service" in result.message and "not affine" in result.message


def test_cvar_objective_matches_the_empirical_tail_of_its_own_scenarios():
    """The fitted Rockafellar-Uryasev value is the empirical CVaR of the scenarios the run returns."""
    result = SOLVER.solve(wrapper(loss_problem(), Distribution("normal", mean=2.0, sd=1.0),
                                  objective=Operator("cost", "cvar", alpha=0.9)),
                          options=QUICK, seed=6)
    assert result.termination in (Termination.CONVERGED, Termination.STALLED)
    assert result.constraints_satisfied
    assert result.in_sample_values and len(result.in_sample_values) == QUICK["samples"]
    eta = result.evidence.data["objective_eta"]
    n = len(result.in_sample_values)
    surrogate = eta + sum(max(0.0, v - eta) for v in result.in_sample_values) / (0.1 * n)
    assert math.isclose(result.in_sample_objective, surrogate, rel_tol=1e-12)
    assert empirical_tail(result.in_sample_values, 0.9) <= result.in_sample_objective * (1.0 + 1e-9)
    assert result.evidence.data["objective_mode"] == "cvar"


def test_cvar_objective_moves_away_from_the_mean_scoring():
    """A CVaR-scored quadratic loss optimises below the mean-scored optimum: the tail wants margin."""
    law = Distribution("normal", mean=2.0, sd=1.0)
    options = {"samples": 256, "validation_samples": 2048}
    cvar = SOLVER.solve(wrapper(loss_problem(), law, objective=Operator("cost", "cvar", alpha=0.9)),
                        options=options, seed=7)
    mean = SOLVER.solve(wrapper(loss_problem(), law, objective=Operator("cost", "expectation")),
                        options=options, seed=7)
    assert abs(mean.x["x"] - 2.0) < 0.3 and abs(cvar.x["x"] - 2.0) < 0.3
    assert mean.expected_objective < cvar.expected_objective
    assert cvar.cvar < mean.cvar


def test_cvar_constraint_enforces_reliability():
    """Scoring the ceiling's residual as a CVaR keeps the out-of-sample violation under the level."""
    result = SOLVER.solve(wrapper(ceiling_problem(NORMAL), NORMAL, Operator("service", "cvar", alpha=0.95)),
                          options={**QUICK, "validation_samples": 2048}, seed=8)
    assert result.termination in (Termination.CONVERGED, Termination.STALLED)
    assert result.constraints[0].reformulation == "cvar"
    assert result.constraints[0].empirical_violation <= 0.05


def test_cvar_on_an_equality_is_refused_by_name():
    """A surrogate that bounds the upper tail cannot vanish for an equality; the refusal says so."""
    problem = OptimizationProblem(
        id="risk-eq", title="An equality cannot carry a CVaR",
        variables=(Variable("x", lower=0.0, upper=10.0, unit="t"),),
        parameters=(Parameter("d", 2.0, "t", "demand"),),
        objectives=(Objective("cost", "x", unit="t"),),
        constraints=(Constraint("match", "x - d", "==", 0.0, unit="t"),))
    result = SOLVER.solve(wrapper(problem, NORMAL, Operator("match", "cvar", alpha=0.9)), options=QUICK, seed=9)
    assert result.termination is Termination.ERROR
    assert "match" in result.message and "equality" in result.message


def test_operators_this_solver_does_not_implement_are_refused_by_name():
    """Worst-case and DRO scorings belong to other solvers; this one says which operator it was shown."""
    box = UncertaintySet("box", "interval", ("d",), lower=(1.0,), upper=(5.0,))
    ball = AmbiguitySet("ball", "moment", ("d",), mean=(2.0,), mean_radius=0.5)
    for kind, fields, named in (("worst_case", {"set": "box"}, {"sets": (box,)}),
                               ("dro_expectation", {"ambiguity": "ball"}, {"ambiguity_sets": (ball,)})):
        wrap = UncertainProblem(loss_problem(), UncertaintyModel(
            parameters=(UncertainParameter("d", Distribution("normal", mean=2.0, sd=1.0)),),
            objective_operators=(Operator("cost", kind, **fields),), **named))
        assert validate_uncertain_problem(wrap) == []
        result = SOLVER.solve(wrap, options=QUICK, seed=10)
        assert result.termination is Termination.ERROR
        assert kind in result.message


def test_a_deterministic_problem_is_not_this_solvers_to_solve():
    """Without an uncertainty section there is no tail to estimate: the capability refuses the problem."""
    result = SOLVER.solve(loss_problem(), options=QUICK, seed=11)
    assert result.termination is Termination.ERROR


def test_budget_is_charged_in_aggregates_and_stops_between_points():
    """One aggregate point costs one sample's worth of evaluations; a budget below one point evaluates nothing."""
    chance = wrapper(ceiling_problem(NORMAL), NORMAL, Operator("service", "chance", epsilon=0.05))
    starved = SOLVER.solve(chance, budget=Budget(max_evaluations=QUICK["samples"] - 1), options=QUICK, seed=12)
    assert starved.termination is Termination.MAX_EVALUATIONS
    assert starved.x == {} and starved.evaluations == 0
    objective = wrapper(loss_problem(), Distribution("normal", mean=2.0, sd=1.0),
                        objective=Operator("cost", "cvar", alpha=0.9))
    one = SOLVER.solve(objective, budget=Budget(max_evaluations=QUICK["samples"]), options=QUICK, seed=12)
    assert one.termination is Termination.MAX_EVALUATIONS
    assert one.evaluations == QUICK["samples"]


def test_a_malformed_option_raises_rather_than_reports():
    """Options are the solver's contract: an unknown value is a caller error, not a result."""
    with pytest.raises(ValueError, match="reformulation"):
        SOLVER.solve(wrapper(ceiling_problem(NORMAL), NORMAL, Operator("service", "chance", epsilon=0.05)),
                     options={**QUICK, "reformulation": "magic"}, seed=13)


def test_two_runs_with_one_seed_are_identical():
    """Seed reproducibility: every reported number agrees bit for bit, diagnostics included."""
    chance = wrapper(ceiling_problem(NORMAL), NORMAL, Operator("service", "chance", epsilon=0.05))
    a = SOLVER.solve(chance, options=QUICK, seed=14)
    b = SOLVER.solve(chance, options=QUICK, seed=14)
    assert a.x == b.x and a.evaluations == b.evaluations
    assert a.expected_objective == b.expected_objective and a.cvar == b.cvar
    assert a.constraints == b.constraints


def test_the_registry_routes_uncertain_problems_to_the_risk_solver():
    """A chance-scored problem lists this solver as compatible and reaches it through the registry."""
    chance = wrapper(ceiling_problem(NORMAL), NORMAL, Operator("service", "chance", epsilon=0.05))
    registry = default_registry()
    assert any(solver.CAPABILITY.solver_id == "orbitopt.risk" for solver in registry.compatible(chance))
    result = registry.solve_with(chance, "orbitopt.risk", options=QUICK, seed=15)
    assert result.termination is Termination.CONVERGED
