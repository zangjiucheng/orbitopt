"""E15-05 Bayesian optimization: the acquisition functions and the solver that uses them.

Two layers get tested. The pure acquisition math is checked against hand-rolled
expectations, not the implementation echoing itself: EI is positive where the
surrogate looks promising and zero where it is certain and not, PI is a
probability, UCB explores harder as ``beta`` grows, the feasibility functions
are Gaussian tail probabilities with the E14 residual convention, and the
constrained score is zero wherever a constraint cannot hold. Then the solver is
checked against what the E14 contract promises: it stays inside its budget, it
never claims convergence (the E14C-04 rule that a surrogate is not a proof), it
finds the neighbourhood of a known optimum, it respects an inequality, and it is
reachable through the default registry and able to drive a real E15 simulation
through a ``ToolCall`` and hand a guard-re-verifiable result back.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np

import orbitopt.science as sci
from orbitopt.optimization.expressions import ToolCall
from orbitopt.optimization.problem import Budget, Constraint, Objective, OptimizationProblem, Variable, VerificationPolicy
from orbitopt.optimization.result import Termination
from orbitopt.optimization.solvers import BayesianOptimizationSolver, default_registry
from orbitopt.optimization.solvers.bayesian import EVALUATION_CAP
from orbitopt.optimization.verification.guard import verify_result
from orbitopt.science.acquisition import (ACQUISITIONS, acquisition, constraint_feasibility, equality_feasibility,
                                          expected_improvement, inequality_feasibility, knowledge_gradient,
                                          probability_of_improvement, upper_confidence_bound)

_SQRT = math.sqrt(2.0)


def _norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / _SQRT))


# ----------------------------------------------------------------------------------------------- acquisition math
def test_expected_improvement_is_positive_when_promising_and_zero_when_certain_worse():
    # certain (std 0) points collapse to the positive part of the gap to the incumbent.
    ei = expected_improvement([0.0, 1.0, 2.0], [0.0, 0.0, 0.0], best=1.0)
    assert ei[0] == pytest.approx(1.0)  # mean 0, one below best
    assert ei[1] == pytest.approx(0.0)  # mean equals best: nothing gained
    assert ei[2] == pytest.approx(0.0)  # certain and worse: not a negative improvement


def test_expected_improvement_closed_form_matches_a_hand_computation():
    mean, std, best = 0.0, 1.0, 1.0  # margin = 1, z = 1
    z = (best - mean) / std
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    expected = (best - mean) * _norm_cdf(z) + std * pdf
    assert expected_improvement([mean], [std], best)[0] == pytest.approx(expected)


def test_probability_of_improvement_is_a_probability_with_the_certain_limit():
    pi = probability_of_improvement([0.0, 1.0, 2.0], [1.0, 1.0, 0.0], best=1.0)
    assert all(0.0 <= p <= 1.0 for p in pi)
    assert pi[0] == pytest.approx(_norm_cdf(1.0))
    assert pi[1] == pytest.approx(_norm_cdf(0.0))  # 0.5
    assert pi[2] == pytest.approx(0.0)  # certain and worse


def test_upper_confidence_bound_explores_harder_as_beta_grows():
    low_beta = upper_confidence_bound([0.0, 0.0], [1.0, 0.1], beta=1.0)
    high_beta = upper_confidence_bound([0.0, 0.0], [1.0, 0.1], beta=10.0)
    assert high_beta[0] > low_beta[0]  # the uncertain point gains more
    assert high_beta[0] - low_beta[0] == pytest.approx((10.0 - 1.0) * 1.0)  # the gap is the extra std weighting


def test_uncertainty_agnostic_when_the_model_reports_no_std():
    # A model with no std (std=None) is read as certain, so EI is the raw positive gap.
    assert expected_improvement([0.0, 3.0], None, best=1.0).tolist() == pytest.approx([1.0, 0.0])


def test_feasibility_probabilities_follow_the_e14_residual_convention():
    # inequality: P(residual <= allowance)
    assert inequality_feasibility([0.0], [1.0], allowance=1.0)[0] == pytest.approx(_norm_cdf(1.0))
    assert inequality_feasibility([5.0], [0.0], allowance=1.0)[0] == pytest.approx(0.0)  # certain violation
    assert inequality_feasibility([-5.0], [0.0], allowance=1.0)[0] == pytest.approx(1.0)  # certain hold
    # equality: mass inside |residual| <= allowance
    assert equality_feasibility([0.0], [1.0], allowance=1.0)[0] == pytest.approx(_norm_cdf(1.0) - _norm_cdf(-1.0))
    assert equality_feasibility([0.0], [0.0], allowance=1.0)[0] == pytest.approx(1.0)  # certain, inside band
    assert equality_feasibility([3.0], [0.0], allowance=1.0)[0] == pytest.approx(0.0)  # certain, outside band


def test_constraint_feasibility_dispatches_on_equality():
    assert constraint_feasibility([0.0], [1.0], 1.0, equality=False)[0] == pytest.approx(
        inequality_feasibility([0.0], [1.0], 1.0)[0])
    assert constraint_feasibility([0.0], [1.0], 1.0, equality=True)[0] == pytest.approx(
        equality_feasibility([0.0], [1.0], 1.0)[0])


def test_acquisition_dispatch_covers_every_named_score():
    assert acquisition("ei", [0.0], [1.0], best=1.0)[0] == pytest.approx(expected_improvement([0.0], [1.0], 1.0)[0])
    assert acquisition("UCB", [0.0], [1.0], best=1.0, beta=3.0)[0] == pytest.approx(
        upper_confidence_bound([0.0], [1.0], beta=3.0)[0])
    assert acquisition("kg", [0.0], [1.0], best=1.0, latent_std=[0.5])[0] == pytest.approx(
        knowledge_gradient([0.0], [1.0], 1.0, latent_std=[0.5])[0])
    assert set(ACQUISITIONS) == {"ei", "pi", "ucb", "kg"}
    with pytest.raises(ValueError):
        acquisition("nope", [0.0], [1.0], best=1.0)


def test_the_knowledge_gradient_is_ei_when_one_observation_pins_the_surface():
    """No observation noise means no distinction: the mean update is the whole story."""
    mean, std, best = [330.0, 332.0, 328.5], [2.0, 1.0, 3.0], 331.0
    assert knowledge_gradient(mean, std, best, latent_std=std) == pytest.approx(expected_improvement(mean, std, best))
    assert knowledge_gradient(mean, std, best) == pytest.approx(expected_improvement(mean, std, best))


def test_the_knowledge_gradient_discounts_a_point_that_a_noisy_sample_cannot_resolve():
    """Equal EI, different knowledge: at the incumbent, only the low-noise point can move the mean."""
    mean, std, best = [331.0, 331.0], [1.0, 1.0], 331.0
    resolved = knowledge_gradient(mean, std, best, latent_std=[0.9, 0.1])
    assert resolved[0] < expected_improvement(mean, std, best)[0]
    assert resolved[1] == pytest.approx(expected_improvement([331.0], [0.01], 331.0)[0], rel=1e-9)
    assert resolved[1] < 0.02 * resolved[0]
    assert np.all(resolved <= expected_improvement(mean, std, best) + 1e-12)


def test_the_knowledge_gradient_is_the_expected_mean_update_it_claims():
    """Simulate the purchase the score describes and average what it leaves behind."""
    mean = np.array([330.0, 332.0, 328.5])
    std = np.array([2.0, 1.0, 3.0])
    latent = np.array([0.4, 0.9, 0.2])
    draw = np.random.default_rng(0)
    surface = mean + draw.normal(0.0, latent, size=(200_000, mean.size))
    observed = surface + draw.normal(0.0, np.sqrt(std ** 2 - latent ** 2), size=(200_000, mean.size))
    updated = mean + (latent ** 2 / std ** 2) * (observed - mean)
    sampled = np.maximum(0.0, 331.0 - updated).mean(axis=0)
    assert knowledge_gradient(mean, std, 331.0, latent_std=latent) == pytest.approx(sampled, rel=0.05)


# ------------------------------------------------------------------------------------------------------ solver
_FAST = {"restarts": 1, "pool_size": 300}
"""Test-time solver options: one marginal-likelihood restart and a modest pool keep these tests quick."""


def _quadratic(budget=30, constraints=()):
    return OptimizationProblem(
        id="q", variables=(Variable("x0", lower=-3, upper=3), Variable("x1", lower=-3, upper=3)),
        objectives=(Objective("f", "x0**2 + (x1 - 1)**2"),), constraints=constraints,
        budget=Budget(max_evaluations=budget))


def test_capability_declares_a_black_box_heuristic_that_never_converges():
    cap = BayesianOptimizationSolver().capability
    assert cap.available
    assert cap.max_form.value == 4  # Form.BLACK_BOX
    assert cap.convergence == "heuristic"
    assert cap.needs_finite_bounds and not cap.supports_integers
    assert cap.supports_constraints and cap.supports_equality
    assert not cap.is_global and not cap.multiobjective


def test_solver_recovers_the_neighbourhood_of_a_known_optimum():
    r = BayesianOptimizationSolver().solve(_quadratic(), budget=Budget(max_evaluations=40), seed=1, options=_FAST)
    assert r.x["x0"] == pytest.approx(0.0, abs=0.4)
    assert r.x["x1"] == pytest.approx(1.0, abs=0.4)
    assert r.objective_values["f"] < 0.5


def test_solver_never_exceeds_the_budget_and_never_claims_convergence():
    solver = BayesianOptimizationSolver()
    for budget in (3, 6, 12, 40):
        r = solver.solve(_quadratic(budget), budget=Budget(max_evaluations=budget), seed=2, options=_FAST)
        assert r.evaluations <= budget
        assert not r.solver_converged
        assert r.termination in (Termination.MAX_EVALUATIONS, Termination.STALLED)
        assert r.constraints_satisfied  # an unconstrained optimum always satisfies "no constraints"


def test_solver_is_deterministic_for_a_seed():
    solver = BayesianOptimizationSolver()
    first = solver.solve(_quadratic(), budget=Budget(max_evaluations=30), seed=7, options=_FAST)
    second = solver.solve(_quadratic(), budget=Budget(max_evaluations=30), seed=7, options=_FAST)
    assert first.x == second.x
    assert first.evaluations == second.evaluations


def test_solver_honours_an_inequality_constraint():
    con = (Constraint("g", "x0 + x1", ">=", 1.5),)
    r = BayesianOptimizationSolver().solve(_quadratic(constraints=con), budget=Budget(max_evaluations=45), seed=3,
                                          options=_FAST)
    assert r.constraints_satisfied
    assert r.constraint_residuals["g"] <= 1e-6  # canonical residual <= 0 within tolerance


@pytest.mark.parametrize("name", ("ei", "pi", "ucb"))
def test_every_acquisition_names_a_result(name):
    r = BayesianOptimizationSolver().solve(_quadratic(), budget=Budget(max_evaluations=24), seed=4,
                                          options={**_FAST, "acquisition": name})
    assert r.termination in (Termination.MAX_EVALUATIONS, Termination.STALLED)
    assert r.solver_converged is False


def test_a_budget_past_the_cap_stops_at_the_cap_without_claiming_the_budget_ran_out():
    valley = OptimizationProblem(
        id="rosenbrock", variables=(Variable("x0", lower=-2, upper=2), Variable("x1", lower=-1, upper=3)),
        objectives=(Objective("f", "(1 - x0)**2 + 100*(x1 - x0**2)**2"),))  # keeps EI positive past the cap
    r = BayesianOptimizationSolver().solve(valley, budget=Budget(max_evaluations=10 * EVALUATION_CAP), seed=5,
                                          options=_FAST)
    assert r.evaluations == EVALUATION_CAP
    assert r.termination is Termination.MAX_ITERATIONS and not r.solver_converged


def test_solver_is_in_the_default_registry_and_compatible_with_a_black_box():
    registry = default_registry()
    assert registry.get("scipy.bayesian_optimization") is not None
    compatible = [s.capability.solver_id for s in registry.compatible(_quadratic())]
    assert "scipy.bayesian_optimization" in compatible
    # a solver that cannot spend the budget is never ranked ahead of one that can take the same problems
    assert compatible.index("scipy.differential_evolution") < compatible.index("scipy.bayesian_optimization")


# -------------------------------------------------------------------------------------------- E15 bridge + guard
def test_solver_drives_a_real_e15_simulation_through_a_tool_call_and_the_guard_rechecks_it():
    case = sci.REGISTRY["e15.heat-1d-steady"]
    window = sci.design_window(case, fraction=0.35)
    canonical_flux = float(case.compute_reference().values["flux_left"])

    def sim(**kwargs):
        return dict(case.evaluate(dict(kwargs), "fdm-2nd").outputs)

    tools = {"sim.heat": sim}
    variables = tuple(Variable(name, "continuous", lower=lo, upper=hi, unit=unit)
                      for name, lo, hi, unit in zip(window.names, window.lower_si, window.upper_si, window.unit))
    args = {name: name for name in window.names}
    problem = OptimizationProblem(
        id="heat-bo", variables=variables,
        objectives=(Objective("T_mid", ToolCall("sim.heat", args, {}, output="T_mid"), "minimize", "K"),),
        constraints=(Constraint("flux_cap", ToolCall("sim.heat", args, {}, output="flux_left"), "<=", canonical_flux,
                                "W/m^2"),),
        budget=Budget(max_evaluations=30),
        verification=VerificationPolicy(constraint_tol=1e-3, objective_rtol=1e-3, required=("constraints_satisfied",)))

    result = BayesianOptimizationSolver().solve(problem, budget=Budget(max_evaluations=30), tools=tools, seed=1,
                                               options={"restarts": 1})
    assert result.constraints_satisfied
    # a simulation-driven minimum below the canonical mid-point, on a point the guard re-evaluates independently
    assert result.objective_values["T_mid"] < float(case.compute_reference().values["T_mid"]) - 1.0
    report = verify_result(problem, result, tools=tools)
    assert report.verdict.value == "passed"
    assert report.statuses["constraints_satisfied"].outcome.value == "passed"
    # the guard honoured E14C-04: a budgeted surrogate run never certifies optimality or convergence
    assert report.statuses["solver_converged"].outcome.value == "failed"
