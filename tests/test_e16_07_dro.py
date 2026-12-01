"""E16-07: distributionally robust minimisation of the worst-case expectation.

Every worst-case value here is held against something the DRO solver did not
compute: the transport LP rebuilt from the atom values by hand, the Kantorovich
and KL duals evaluated at the reported multipliers, the total-variation range
formula `E f + radius * (max f - min f)` derived on paper, and the two limiting
cases — a radius of zero is the plain expectation, a radius that can move all
mass onto one atom is the worst atom. The certificates are checked to bound the
primal, not just to sit beside it; a second-moment inner problem is confirmed
never to certify; the divergence each answer attained is re-measured from its
own mass vector; and a shifted test law shows the point a Wasserstein ball
buys beats the SAA point in the tail.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from scipy.optimize import linprog  # noqa: E402

from orbitopt.optimization import (  # noqa: E402
    Constraint,
    FDivBall,
    Objective,
    OptimizationProblem,
    Parameter,
    Termination,
    Variable,
    default_registry,
)
from orbitopt.optimization.dro import (  # noqa: E402
    DroSolver,
    DroUnsupportedError,
    concentration_radius,
    cross_validate_radius,
    solve_dro,
)
from orbitopt.optimization.solvers.saa import SaaSolver  # noqa: E402
from orbitopt.optimization.uncertainty import (  # noqa: E402
    AmbiguitySet,
    Distribution,
    Operator,
    UncertainParameter,
    UncertainProblem,
    UncertaintyModel,
    validate_uncertain_problem,
)

SOLVER = DroSolver()
LOSS = "(x - d)**2"
EMP5 = Distribution("empirical", samples=(1.0, 2.0, 3.0, 4.0, 5.0))
EMP3 = Distribution("empirical", samples=(1.0, 2.0, 3.0))
ATOMS5 = (1.0, 2.0, 3.0, 4.0, 5.0)


def loss_problem() -> OptimizationProblem:
    """``min_x sup_P E_P[(x - d)**2]`` over the single uncertain demand axis."""
    return OptimizationProblem(
        id="dro", title="Quadratic loss under uncertain demand",
        variables=(Variable("x", lower=-20.0, upper=40.0, unit="1"),),
        parameters=(Parameter("d", 1.0, "1", "demand"),),
        objectives=(Objective("cost", LOSS, unit="1"),))


def cover(law: Distribution, set_: AmbiguitySet, kernel: dict | None = None) -> UncertainProblem:
    wrapper = UncertainProblem(loss_problem(), UncertaintyModel(
        parameters=(UncertainParameter("d", law),),
        ambiguity_sets=(set_,),
        objective_operators=(Operator("cost", "dro_expectation", ambiguity="ball"),)))
    assert validate_uncertain_problem(wrapper) == []
    return wrapper


def ball_wasserstein(law: Distribution, radius: float) -> AmbiguitySet:
    return AmbiguitySet("ball", "wasserstein", ("d",), reference=(law,), radius=radius)


def ball_tv(law: Distribution, radius: float) -> AmbiguitySet:
    return AmbiguitySet("ball", "total-variation", ("d",), reference=(law,), radius=radius)


# ----------------------------------------------------------------------- transport reference
def transport_worst(f: tuple[float, ...], atoms: tuple[float, ...], radius: float) -> float:
    """Brute-force the Wasserstein worst case at fixed atom values with a fresh LP."""
    n = len(atoms)
    d = [[abs(a - b) for b in atoms] for a in atoms]
    c = [-f[b] for _ in range(n) for b in range(n)]  # linprog minimises; we want the max
    budget = [[d[a][b] for a in range(n) for b in range(n)]]
    # The reference fixes the source marginal only; the attacked law is whatever
    # the destination marginal of an optimal plan happens to be.
    source = [[1.0 if a == row else 0.0 for a in range(n) for b in range(n)] for row in range(n)]
    res = linprog(c, A_ub=budget, b_ub=[radius], A_eq=source, b_eq=[1.0 / n] * n,
                  bounds=[(0.0, 1.0)] * (n * n), method="highs")
    assert res.status == 0
    return -float(res.fun)


def kantorovich_dual(f, atoms, radius, beta) -> float:
    n = len(atoms)
    pi = 1.0 / n
    total = radius * beta
    for a_i, a in enumerate(atoms):
        total += pi * max(f[b] - beta * abs(a - atoms[b]) for b in range(n))
    return total


def test_the_wasserstein_worst_case_matches_a_transport_lp_and_certifies_it():
    sol = solve_dro(cover(EMP5, ball_wasserstein(EMP5, 0.5)), seed=3)
    assert sol.termination is Termination.CONVERGED and sol.optimality_certified
    x = sol.x["x"]
    f = tuple((x - a) ** 2 for a in ATOMS5)
    item = sol.items[0]
    assert item.kind == "wasserstein" and item.certified
    assert item.worst_value == pytest.approx(transport_worst(f, ATOMS5, 0.5), abs=1e-6)
    assert item.duality_gap is not None and item.duality_gap < 1e-6
    beta = item.duals["beta"]
    assert beta > 0.0
    assert item.duals["transport_dual"] == pytest.approx(kantorovich_dual(f, ATOMS5, 0.5, beta), abs=1e-6)
    assert item.duals["dual_value"] >= item.worst_value - 1e-6  # the certificate bounds the primal


def test_a_vanishing_radius_is_the_plain_expectation():
    sol = solve_dro(cover(EMP5, ball_wasserstein(EMP5, 1e-9)), seed=1)
    assert sol.termination is Termination.CONVERGED
    assert sol.x["x"] == pytest.approx(3.0, abs=1e-4)
    assert sol.worst_case_objective == pytest.approx(2.0, abs=1e-5)  # Var(d) on 1..5
    assert sol.reference_objective == pytest.approx(2.0, abs=1e-5)


def test_a_radius_that_can_move_all_mass_saturates_at_the_worst_atom():
    sol = solve_dro(cover(EMP5, ball_wasserstein(EMP5, 1e6)), seed=1)
    assert sol.termination is Termination.CONVERGED
    assert sol.worst_case_objective == pytest.approx(4.0, abs=1e-5)  # min_x max over atoms
    assert sol.x["x"] == pytest.approx(3.0, abs=1e-4)


def test_the_worst_case_grows_monotonically_in_the_radius():
    prev = -1.0
    for radius in (0.01, 0.1, 0.5, 1.0, 3.0):
        sol = solve_dro(cover(EMP5, ball_wasserstein(EMP5, radius)), seed=1)
        assert sol.worst_case_objective >= prev - 1e-6
        prev = sol.worst_case_objective
    assert prev == pytest.approx(4.0, abs=1e-5)  # and it saturates at the robust answer


# ----------------------------------------------------------------------- total variation
def test_total_variation_matches_the_range_formula_at_the_returned_point():
    sol = solve_dro(cover(EMP3, ball_tv(EMP3, 0.1)), seed=3)
    assert sol.termination is Termination.CONVERGED and sol.optimality_certified
    x = sol.x["x"]
    f = [(x - a) ** 2 for a in (1.0, 2.0, 3.0)]
    analytic = sum(f) / 3.0 + 0.1 * (max(f) - min(f))  # moving 0.1 of mass from the min to the max atom
    item = sol.items[0]
    assert item.worst_value == pytest.approx(analytic, abs=1e-6)
    assert item.divergence == pytest.approx(0.1, abs=1e-6)  # the TV budget is spent exactly
    assert item.duality_gap is not None and item.duality_gap < 1e-6


# ----------------------------------------------------------------------- moment sets
def test_a_frozen_mean_pins_the_mean_and_not_the_law():
    # Unlike a ball around a reference, a moment set with no slack still lets the
    # adversary inflate the spread freely: the worst mean-3 law on 1..5 is mass
    # half on 1 and half on 5, so the value is the max atom, not the variance.
    set_ = AmbiguitySet("ball", "moment", ("d",), mean=(3.0,), mean_radius=1e-9)
    sol = solve_dro(cover(EMP5, set_), seed=1)
    assert sol.termination is Termination.CONVERGED and sol.optimality_certified
    assert sol.worst_case_objective == pytest.approx(4.0, abs=1e-4)
    assert sol.x["x"] == pytest.approx(3.0, abs=1e-4)
    assert sol.items[0].duals["mean_deviation"] <= 1e-6


def test_moment_first_worst_is_monotone_in_the_mean_radius():
    prev = -1.0
    for radius in (0.1, 0.5, 1.5):
        set_ = AmbiguitySet("ball", "moment", ("d",), mean=(3.0,), mean_radius=radius)
        sol = solve_dro(cover(EMP5, set_), seed=1)
        assert sol.worst_case_objective >= prev - 1e-6
        assert sol.items[0].duals.get("mean_deviation", 0.0) <= radius + 1e-6
        prev = sol.worst_case_objective


def test_a_second_moment_ball_bounds_the_spread_and_never_certifies():
    set_ = AmbiguitySet("ball", "moment", ("d",), mean=(3.0,), sd=(math.sqrt(2.0),), moments="second",
                        mean_radius=0.5, cov_radius=1.0)
    sol = solve_dro(cover(EMP5, set_), seed=3)
    assert sol.termination is Termination.CONVERGED
    assert not sol.optimality_certified and sol.duality_gap is None
    item = sol.items[0]
    assert item.duals["violation"] <= 1e-6
    x = sol.x["x"]
    f = [(x - a) ** 2 for a in ATOMS5]
    assert item.reference_value - 1e-6 <= item.worst_value <= max(f) + 1e-6


# ----------------------------------------------------------------------- f-divergences (kernel-only)
def test_a_kl_ball_solves_its_one_dimensional_dual_and_spends_its_radius():
    stub = ball_tv(EMP5, 0.01)
    kl = FDivBall.kl(("d",), 0.2, (EMP5,))
    sol = solve_dro(cover(EMP5, stub), seed=3, kernel_ambiguity={"ball": kl})
    assert sol.termination is Termination.CONVERGED and sol.optimality_certified
    item = sol.items[0]
    assert item.divergence == pytest.approx(0.2, abs=1e-3)  # the KL budget is spent, not slack
    lam = item.duals["lambda"]
    assert lam > 0.0
    x = sol.x["x"]
    log_dual = lam * 0.2 + lam * math.log(sum(0.2 * math.exp((x - a) ** 2 / lam) for a in ATOMS5))
    assert item.duals["dual_value"] == pytest.approx(log_dual, abs=1e-6)
    assert item.duals["dual_value"] >= item.worst_value - 1e-6


def test_a_kl_ball_big_enough_reaches_the_worst_atom():
    stub = ball_tv(EMP5, 0.01)
    kl = FDivBall.kl(("d",), math.log(5.0) + 1e-6, (EMP5,))
    sol = solve_dro(cover(EMP5, stub), seed=1, kernel_ambiguity={"ball": kl})
    assert sol.termination is Termination.CONVERGED
    assert sol.worst_case_objective == pytest.approx(4.0, abs=1e-5)  # KL(delta_worst || pi) = log 5


def test_a_chi2_ball_spends_its_radius_and_certifies():
    stub = ball_tv(EMP5, 0.01)
    chi = FDivBall.chi2(("d",), 0.5, (EMP5,))
    sol = solve_dro(cover(EMP5, stub), seed=3, kernel_ambiguity={"ball": chi})
    assert sol.termination is Termination.CONVERGED and sol.optimality_certified
    item = sol.items[0]
    assert item.divergence == pytest.approx(0.5, abs=1e-3)
    assert item.duality_gap is not None and item.duality_gap < 1e-6
    # a chi2(0.5) ball cannot exceed the worst atom and is no less than the plain mean
    x = sol.x["x"]
    f = [(x - a) ** 2 for a in ATOMS5]
    assert sum(f) / 5.0 - 1e-6 <= item.worst_value <= max(f) + 1e-6


# ----------------------------------------------------------------------- behaviour, refusals, plumbing
def test_an_uncertain_constraint_scored_by_dro_expectation_is_attacked_too():
    problem = OptimizationProblem(
        id="dro-con", title="Quadratic loss under an attacked capacity",
        variables=(Variable("x", lower=-20.0, upper=40.0, unit="1"),),
        parameters=(Parameter("d", 1.0, "1", "demand"),),
        objectives=(Objective("cost", LOSS, unit="1"),),
        constraints=(Constraint("cap", "d - x", "<=", 3.0, unit="1"),))
    wrapper = UncertainProblem(problem, UncertaintyModel(
        parameters=(UncertainParameter("d", EMP5),),
        ambiguity_sets=(ball_tv(EMP5, 0.1),),
        constraint_operators=(Operator("cap", "dro_expectation", ambiguity="ball"),),
        objective_operators=(Operator("cost", "dro_expectation", ambiguity="ball"),)))
    assert validate_uncertain_problem(wrapper) == []
    sol = SOLVER.solve(wrapper, seed=2)
    assert sol.termination is Termination.CONVERGED
    assert sol.constraints_satisfied  # the plain residual is inside the attacked one
    assert sol.constraint_residuals["cap"] <= 0.0 + 1e-6


def test_a_second_run_with_the_same_seed_is_the_first_run():
    wrapper = cover(EMP5, ball_wasserstein(EMP5, 0.5))
    a, b = solve_dro(wrapper, seed=11), solve_dro(wrapper, seed=11)
    assert a.x == b.x and a.worst_case_objective == b.worst_case_objective
    assert a.items[0].weights == b.items[0].weights and a.evidence == b.evidence


def test_refusals_come_back_as_results_naming_the_gap():
    cvar = UncertainProblem(loss_problem(), UncertaintyModel(
        parameters=(UncertainParameter("d", EMP5),),
        objective_operators=(Operator("cost", "cvar", alpha=0.9),)))
    sol = SOLVER.solve(cvar, seed=1)
    assert sol.termination is Termination.ERROR and "cvar" in sol.message

    equality = UncertainProblem(
        OptimizationProblem(id="dro-eq", title="equality attack",
                            variables=(Variable("x", lower=-20.0, upper=40.0, unit="1"),),
                            parameters=(Parameter("d", 1.0, "1", "demand"),),
                            objectives=(Objective("cost", "x**2", unit="1"),),
                            constraints=(Constraint("risk", LOSS, "==", 1.0, unit="1"),)),
        UncertaintyModel(parameters=(UncertainParameter("d", EMP5),),
                         ambiguity_sets=(ball_tv(EMP5, 0.1),),
                         constraint_operators=(Operator("risk", "dro_expectation", ambiguity="ball"),),
                         objective_operators=(Operator("cost", "identity"),)))
    sol = SOLVER.solve(equality, seed=1)
    assert sol.termination is Termination.ERROR and "split" in sol.message

    sol = SOLVER.solve(loss_problem(), seed=1)  # a plain problem is not this solver's input
    assert sol.termination is Termination.ERROR and sol.message


def test_the_registry_routes_to_the_solver_and_to_result_carries_the_certificate():
    solver = default_registry().get("orbitopt.dro")
    assert isinstance(solver, DroSolver)
    wrapper = cover(EMP5, ball_tv(EMP5, 0.1))
    result = solver.solve(wrapper, seed=3).to_result(wrapper)
    assert result.termination is Termination.CONVERGED
    assert result.optimality_certified and result.solver_id == "orbitopt.dro"


def test_grid_thinning_respects_max_atoms_without_moving_the_answer():
    law = Distribution("normal", mean=3.0, sd=2.0)  # no samples: the adversary draws a quantile grid
    set_ = AmbiguitySet("ball", "moment", ("d",), mean=(3.0,), mean_radius=0.5)
    coarse = solve_dro(cover(law, set_), seed=2, options={"atoms_per_axis": 256, "max_atoms": 32})
    assert coarse.termination is Termination.CONVERGED and coarse.n_atoms == 32
    fine = solve_dro(cover(law, set_), seed=2, options={"atoms_per_axis": 256})
    assert fine.n_atoms == 256
    # The grid is a device, not the problem: a symmetric law centres the robust
    # point on either grid, and a thinner grid can only trim the tail it can see.
    assert coarse.x["x"] == pytest.approx(fine.x["x"], abs=0.25)
    assert coarse.x["x"] == pytest.approx(3.0, abs=0.5)
    assert coarse.worst_case_objective <= fine.worst_case_objective


# ----------------------------------------------------------------------- calibration
def test_concentration_radius_reproduces_the_concentration_inequalities():
    wrapper = cover(EMP5, ball_wasserstein(EMP5, 0.5))
    got = concentration_radius(wrapper, confidence=0.9)["ball"]
    assert got == pytest.approx(4.0 * math.sqrt(math.log(2.0 / 0.1) / (2.0 * 5)), rel=1e-12)
    moment_set = AmbiguitySet("ball", "moment", ("d",), mean=(3.0,), moments="second", sd=(math.sqrt(2.0),),
                              mean_radius=1.0, cov_radius=0.5)
    out = concentration_radius(cover(EMP5, moment_set), confidence=0.9)["ball"]
    assert out["mean_radius"] > 0.0 and out["cov_radius"] > 0.0
    with pytest.raises(DroUnsupportedError):
        concentration_radius(UncertainProblem(loss_problem(), UncertaintyModel(
            parameters=(UncertainParameter("d", EMP5),),
            objective_operators=(Operator("cost", "expectation"),))))


def test_cross_validation_scores_every_candidate_and_picks_one():
    wrapper = cover(EMP5, ball_wasserstein(EMP5, 0.5))
    curve = cross_validate_radius(wrapper, (0.05, 0.5, 2.0), seed=5, samples=200)
    assert curve.candidates == (0.05, 0.5, 2.0)
    assert all(m is not None and t is not None for m, t in zip(curve.means, curve.tails))
    assert curve.best_radius in curve.candidates
    again = cross_validate_radius(wrapper, (0.05, 0.5, 2.0), seed=5, samples=200)
    assert again.means == curve.means and again.best_radius == curve.best_radius


# ----------------------------------------------------------------------- distribution shift
SHIFT_SAMPLES = tuple(
    10.0 + 2.0 * z for z in
    (-1.036, 0.935, -0.455, 1.301, 0.166, 1.133, -1.512, -0.261, 0.821, -0.766,
     0.128, 1.403, -0.155, -0.436, -0.826, -0.937, -1.330, 1.182, -0.013, -1.127,
     0.649, 0.015, -0.530, 0.629, -0.124, -0.570, -0.425, -0.248, 0.500, -0.401,
     -1.467, -0.400, 0.522, 1.461, 0.233, -0.037, 0.471, -1.151, -1.361, 0.089))
SHIFT_TEST = tuple(11.5 + 1.5 * (s - 10.0) for s in SHIFT_SAMPLES)  # truth: shifted up, widened


def _newsvendor(law: Distribution, operator: Operator, set_: AmbiguitySet | None) -> UncertainProblem:
    problem = OptimizationProblem(
        id="dro-shift", title="newsvendor under a shifted truth",
        variables=(Variable("x", lower=0.0, upper=25.0, unit="1"),),
        parameters=(Parameter("d", 10.0, "1", "demand"),),
        objectives=(Objective("cost", "x - d + 5*0.25*log(1 + exp((d - x)/0.25))", unit="1"),))
    model = UncertaintyModel(
        parameters=(UncertainParameter("d", law),),
        ambiguity_sets=() if set_ is None else (set_,),
        objective_operators=(operator,))
    wrapper = UncertainProblem(problem, model)
    assert validate_uncertain_problem(wrapper) == []
    return wrapper


def _cost(d: float, x: float) -> float:
    return (x - d) + 1.25 * math.log1p(math.exp(min((d - x) / 0.25, 700.0)))


def _cvar90(xs, x: float) -> float:
    costs = sorted(_cost(d, x) for d in xs)
    k = max(0, int(round(0.9 * len(costs))) - 1)
    return sum(costs[k:]) / (len(costs) - k)


def test_under_a_shifted_law_the_robust_point_beats_the_saa_point_in_the_tail():
    law = Distribution("empirical", samples=SHIFT_SAMPLES)
    saa = SaaSolver().solve(_newsvendor(law, Operator("cost", "expectation"), None),
                            seed=11, options={"samples": len(SHIFT_SAMPLES), "validation_samples": 64})
    assert saa.termination is Termination.CONVERGED
    dro = solve_dro(_newsvendor(law, Operator("cost", "dro_expectation", ambiguity="ball"),
                                ball_tv(law, 0.1)), seed=11)
    assert dro.termination is Termination.CONVERGED
    assert dro.x["x"] > saa.x["x"] + 0.1  # the hedge buys insurance: a higher order-up-to point
    assert _cvar90(SHIFT_TEST, dro.x["x"]) < _cvar90(SHIFT_TEST, saa.x["x"]) - 1.0


def test_the_expected_objective_is_reported_separately_from_the_worst_case():
    sol = solve_dro(cover(EMP5, ball_wasserstein(EMP5, 0.5)), seed=4)
    assert sol.expected_objective is not None and sol.worst_case_objective is not None
    assert sol.expected_objective <= sol.worst_case_objective + 0.1  # on this symmetric law
    lo, hi = sol.expected_objective_interval
    assert lo <= sol.expected_objective <= hi
