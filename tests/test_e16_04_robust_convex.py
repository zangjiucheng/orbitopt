"""E16-04: robust convex optimization via exact counterparts and cutting planes.

Box (LP), ellipsoidal (SOCP), budgeted and polyhedral (LP-dual) counterparts
match analytical worst-case solutions; the dual gap is zero and the KKT
certificate holds; the worst-case realization xi* of every attacked item lies in
its set and independently defeats a fresh adversarial search; infeasible and
unbounded counterparts are reported as such; a maximized objective is reported
and cross-checked in declared space; a non-dualizable item falls back to
cutting-plane rounds that close the gap; and the solver sits in the registry,
refusing plain deterministic problems.
"""

from math import exp, sqrt

import pytest

from orbitopt.optimization import (
    Constraint,
    InvalidProblemError,
    Objective,
    OptimizationProblem,
    Parameter,
    Termination,
    Variable,
)
from orbitopt.optimization.robust import (
    SOLVER_ID,
    RobustCounterpartSolver,
    RobustSolution,
    RobustUnsupportedError,
    solve_robust,
)
from orbitopt.optimization.solvers.registry import default_registry
from orbitopt.optimization.uncertainty import (
    Operator,
    UncertainParameter,
    UncertainProblem,
    UncertaintyModel,
    UncertaintySet,
)
from orbitopt.uncertainty.sets import PolyhedralSet

VARS = (Variable("x1", lower=0.0, upper=4.0), Variable("x2", lower=0.0, upper=6.0))


def uncertain(expression, constraints=(), sets=(), constraint_operators=()):
    problem = OptimizationProblem(
        id="e16-04", title="robust convex smoke",
        variables=VARS,
        parameters=(Parameter("a1", 1.0, "", ""), Parameter("a2", 1.0, "", "")),
        objectives=(Objective("cost", expression),),
        constraints=tuple(constraints),
    )
    return UncertainProblem(problem, UncertaintyModel(
        parameters=(UncertainParameter("a1"), UncertainParameter("a2")),
        sets=tuple(sets),
        objective_operators=(Operator("cost", "worst_case", set=sets[0].name),),
        constraint_operators=tuple(constraint_operators),
    ))


BOX = UncertaintySet("box", "interval", ("a1", "a2"), lower=(0.8, 0.8), upper=(1.2, 1.2))
ELL = UncertaintySet("ell", "ellipsoid", ("a1", "a2"), center=(1.0, 1.0), radius=0.5, weights=(1.0, 1.0))
BUD1 = UncertaintySet("bud1", "norm-budget", ("a1", "a2"), gamma=1, radius=0.2, norm="linf")
BUD2 = UncertaintySet("bud2", "norm-budget", ("a1", "a2"), gamma=2, radius=0.2, norm="linf")


def assert_worst_inside_set(sol, up):
    for key, xi in sol.scenarios.items():
        assert set(xi) == {"a1", "a2"}
        ir_set = up.uncertainty.sets[0]
        if ir_set.kind == "interval":
            for n, v in xi.items():
                i = ir_set.names.index(n)
                assert ir_set.lower[i] - 1e-9 <= v <= ir_set.upper[i] + 1e-9
        elif ir_set.kind == "ellipsoid":
            d = [(xi[n] - c) / w for n, c, w in zip(("a1", "a2"), ir_set.center, ir_set.weights)]
            assert sqrt(sum(v * v for v in d)) <= ir_set.radius + 1e-9
        else:
            nominal = {p.name: p.value for p in up.problem.parameters}
            for n, v in xi.items():
                assert abs(v - nominal[n]) <= ir_set.radius * (ir_set.weights[i2]
                    if ir_set.weights and (i2 := ir_set.names.index(n)) is not None else 1.0) + 1e-9


def test_box_counterpart_matches_reference_lp():
    up = uncertain("a1 * x1 - a2 * x2", sets=(BOX,))
    sol = solve_robust(up)
    assert sol.termination is Termination.CONVERGED
    assert sol.x == pytest.approx({"x1": 0.0, "x2": 6.0}, abs=1e-7)
    assert sol.objective_values["cost"] == pytest.approx(-4.8, abs=1e-7)
    assert sol.duality_gap <= 1e-9
    assert sol.certified and sol.independently_verified
    worst = sol.scenarios["objective/cost"]
    assert worst["a2"] == pytest.approx(0.8, abs=1e-9)
    assert 0.8 - 1e-9 <= worst["a1"] <= 1.2 + 1e-9
    assert sol.duals, "an LP counterpart must come back with duals"
    assert_worst_inside_set(sol, up)


def test_ellipsoidal_counterpart_is_an_socp_with_zero_gap():
    up = uncertain("a1 * x1 + a2 * x2", (Constraint("demand", "x1 + x2", ">=", 4.0),), (ELL,),
                   (Operator("demand", "identity"),))
    sol = solve_robust(up)
    assert sol.termination is Termination.CONVERGED
    assert sol.x == pytest.approx({"x1": 2.0, "x2": 2.0}, abs=1e-5)
    assert sol.objective_values["cost"] == pytest.approx(4.0 + 0.5 * sqrt(8.0), abs=1e-5)
    assert sol.certified and sol.independently_verified
    assert sol.upper_bound - sol.lower_bound <= 1e-5 * (1.0 + abs(sol.lower_bound))
    assert_worst_inside_set(sol, up)


def test_budgeted_gamma_one_matches_bertsimas_reference():
    up = uncertain("a1 * x1 + a2 * x2", (Constraint("demand", "x1 + x2", ">=", 5.4),), (BUD1,),
                   (Operator("demand", "identity"),))
    sol = solve_robust(up)
    assert sol.termination is Termination.CONVERGED
    assert sol.x == pytest.approx({"x1": 2.7, "x2": 2.7}, abs=1e-6)
    assert sol.objective_values["cost"] == pytest.approx(5.94, abs=1e-6)
    assert sol.certified and sol.independently_verified
    assert_worst_inside_set(sol, up)


def test_budgeted_gamma_two_equals_the_box_lp():
    cons = (Constraint("demand", "x1 + x2", ">=", 5.4),)
    ops = (Operator("demand", "identity"),)
    budgeted = solve_robust(uncertain("a1 * x1 + a2 * x2", cons, (BUD2,), ops))
    boxed = solve_robust(uncertain("a1 * x1 + a2 * x2", cons, (BOX,), ops))
    assert budgeted.independently_verified and boxed.independently_verified
    assert budgeted.objective_values["cost"] == pytest.approx(6.48, abs=1e-7)
    assert budgeted.objective_values["cost"] == pytest.approx(
        boxed.objective_values["cost"], abs=1e-7)


def test_polyhedral_counterpart_dualizes_to_an_lp():
    # U = {a1 + a2 <= 2, a1 >= 0.8, a2 >= 0.8}: worst of a1*x1 + a2*x2 at x1 = x2 is 2*2.7,
    # and the LP dual min{2'y : W'y = a(x), y >= 0} attains it, so the counterpart is exact.
    poly = PolyhedralSet(coefficients=((1.0, 1.0), (-1.0, 0.0), (0.0, -1.0)), bounds=(2.0, -0.8, -0.8))
    up = uncertain("a1 * x1 + a2 * x2", (Constraint("demand", "x1 + x2", ">=", 5.4),), (BOX,),
                   (Operator("demand", "identity"),))
    sol = solve_robust(up, kernel_sets={"box": poly})
    assert sol.termination is Termination.CONVERGED
    assert sol.x == pytest.approx({"x1": 2.7, "x2": 2.7}, abs=1e-7)
    assert sol.objective_values["cost"] == pytest.approx(5.4, abs=1e-7)
    assert sol.styles["objective/cost"] == "polyhedral"
    assert sol.duality_gap <= 1e-9
    assert sol.certified and sol.independently_verified
    assert_worst_inside_set(sol, up)


def test_infeasible_counterpart_is_reported_not_silenced():
    up = uncertain("a1 * x1 + a2 * x2",
                   (Constraint("floor", "x1", ">=", 2.0), Constraint("ceil", "a1 * x1", "<=", 1.8)),
                   (BOX,), (Operator("ceil", "worst_case", set="box"),))
    sol = solve_robust(up)
    assert sol.termination is Termination.INFEASIBLE
    assert "infeasible" in sol.message.lower()


def test_unbounded_worst_case_is_reported_not_a_bogus_optimum():
    # x1 is free and the attacked objective can be pushed to -infinity; the artificial
    # bounds of the counterpart LP must not let HiGHS call that an optimum.
    problem = OptimizationProblem(
        id="e16-04-free", title="unbounded robust",
        variables=(Variable("x1"),),
        parameters=(Parameter("a1", 1.0, "", ""), Parameter("a2", 1.0, "", "")),
        objectives=(Objective("cost", "a1 * x1"),), constraints=(),
    )
    up = UncertainProblem(problem, UncertaintyModel(
        parameters=(UncertainParameter("a1"), UncertainParameter("a2")),
        sets=(BOX,), objective_operators=(Operator("cost", "worst_case", set="box"),)))
    sol = solve_robust(up)
    assert sol.termination is Termination.UNBOUNDED
    assert "unbounded" in sol.message


def test_maximized_objective_is_certified_in_declared_space():
    # worst of a1*x1 - a2*x2 at (4, 0) is 0.8*4 = 3.2, reported declared (not negated),
    # and the oracle cross-check reads the same space, so the answer stays certified.
    problem = OptimizationProblem(
        id="e16-04-max", title="maximize the worst case",
        variables=(Variable("x1", lower=-4.0, upper=4.0), Variable("x2", lower=0.0, upper=6.0)),
        parameters=(Parameter("a1", 1.0, "", ""), Parameter("a2", 1.0, "", "")),
        objectives=(Objective("cost", "a1 * x1 - a2 * x2", sense="maximize"),), constraints=(),
    )
    up = UncertainProblem(problem, UncertaintyModel(
        parameters=(UncertainParameter("a1"), UncertainParameter("a2")),
        sets=(BOX,), objective_operators=(Operator("cost", "worst_case", set="box"),)))
    sol = solve_robust(up)
    assert sol.termination is Termination.CONVERGED
    assert sol.x == pytest.approx({"x1": 4.0, "x2": 0.0}, abs=1e-7)
    assert sol.objective_values["cost"] == pytest.approx(3.2, abs=1e-7)
    assert sol.lower_bound == pytest.approx(3.2, abs=1e-7)
    assert sol.upper_bound == pytest.approx(3.2, abs=1e-7)
    assert sol.certified and sol.independently_verified
    assert_worst_inside_set(sol, up)


def test_cutting_plane_closes_the_gap_on_a_convex_non_dualizable_item():
    up = uncertain("a1 * exp(x1) + 0.5 * a2 * exp(x2)",
                   (Constraint("cap", "a1 * exp(x1) + a2 * exp(x2)", "<=", 6.0),),
                   (BOX,), (Operator("cap", "worst_case", set="box"),))
    sol = solve_robust(up, options={"max_cutting_rounds": 60})
    assert sol.termination is Termination.CONVERGED
    assert sol.x == pytest.approx({"x1": 0.0, "x2": 0.0}, abs=1e-6)
    assert sol.objective_values["cost"] == pytest.approx(1.8, abs=1e-6)
    assert sol.upper_bound - sol.lower_bound <= 1e-6
    assert sol.certified and sol.independently_verified
    assert "cutting-plane" in sol.method


def test_frozen_scenario_cut_solves_a_non_polynomial_worst_case():
    up = uncertain("a1 ** 2 * x1 + a2 * x2",
                   (Constraint("spread", "a1 * x1 - x2", ">=", 0.5),),
                   (BOX,), (Operator("spread", "worst_case", set="box"),))
    sol = solve_robust(up, options={"max_cutting_rounds": 40})
    assert sol.termination is Termination.CONVERGED
    assert sol.x == pytest.approx({"x1": 0.625, "x2": 0.0}, abs=1e-5)
    assert sol.objective_values["cost"] == pytest.approx(0.9, abs=1e-5)
    assert sol.certified and sol.independently_verified


def test_worst_case_equality_needs_both_sides():
    up = uncertain("a1 * x1 + a2 * x2", (Constraint("balance", "a1 * x1", "==", 0.0),),
                   (BOX,), (Operator("balance", "worst_case", set="box"),))
    sol = solve_robust(up)
    assert sol.termination is Termination.CONVERGED
    assert sol.x["x1"] == pytest.approx(0.0, abs=1e-9)
    assert sol.certified and sol.independently_verified


def test_a_non_convex_item_without_a_closed_form_is_refused():
    up = uncertain("a1 * x1 + a2 * x2", (Constraint("bad", "a1 * log(x1 + 1.0) - x2", "<=", 3.0),),
                   (BOX,), (Operator("bad", "worst_case", set="box"),))
    with pytest.raises(RobustUnsupportedError):
        solve_robust(up)


def test_registry_carries_the_robust_solver_and_it_refuses_plain_problems():
    solver = default_registry().get(SOLVER_ID)
    assert isinstance(solver, RobustCounterpartSolver)
    assert solver.capability.solver_id == SOLVER_ID
    plain = OptimizationProblem(id="plain", title="plain", variables=(Variable("x1", lower=0.0, upper=3.0),),
                                objectives=(Objective("cost", "x1 ** 2"),), constraints=())
    result = solver.solve(plain)
    assert result.termination is Termination.ERROR
    assert "UncertainProblem" in result.message


def test_options_are_validated_before_anything_is_built():
    up = uncertain("a1 * x1 + a2 * x2", sets=(BOX,))
    solver = RobustCounterpartSolver()
    with pytest.raises(InvalidProblemError):
        solver.solve(up, options={"max_cutting_rounds": 0})
    with pytest.raises(InvalidProblemError):
        solver.solve(up, options={"max_cutting_rounds": 40, "cut_tol": 10.0})
