"""E16-03: Sample Average Approximation over the E16-02 sample space.

Every optimality claim here is held against something the solver did not
compute: the optimum of ``min_x E_xi[(x - xi)**2]`` is the mean of the law, for
the laws whose mean has a closed form (and the truncated normal's, which comes
from ``scipy.stats``), and the optimum of the allocation instance is the
projection of an analytic point onto a constraint whose expectation is known
before a single sample is drawn. Out-of-sample optimism, gap bounds, adaptive
growth and antithetic pairing are read off the same reference values; refusals
name the operator that is not theirs; and reproducibility is the exact identity
of two seeded runs, not a tolerance.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from scipy.stats import truncnorm  # noqa: E402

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
    UncertaintyClass,
    UncertaintyModel,
    UncertaintySet,
    classify_uncertainty,
    parse_uncertain_problem,
    validate_uncertain_problem,
)
from orbitopt.optimization.solvers import SaaSolver, default_registry  # noqa: E402

SOLVER = SaaSolver()
QUICK = {"samples": 64, "validation_samples": 128, "batches": 4}
NORMAL = Distribution("normal", mean=3.0, sd=2.0)
UNIFORM = Distribution("uniform", lower=1.0, upper=5.0)
EXPONENTIAL = Distribution("exponential", rate=0.5)
LOGNORMAL = Distribution("lognormal", median=2.0, sigma_log=0.5)  # a log takes a dimensionless parameter
EMPIRICAL = Distribution("empirical", samples=(1.0, 2.0, 3.0, 4.0, 5.0))
TRUNCATED = Distribution("truncated-normal", mean=3.0, sd=2.0, lower=1.0, upper=8.0)

BOX = UncertaintySet("box", "interval", ("d",), lower=(1.0,), upper=(5.0,))
BALL = AmbiguitySet("ball", "moment", ("d",), mean=(3.0,), mean_radius=0.5)


def loss_problem(law: Distribution, unit: str = "t", objective_unit: str | None = None) -> OptimizationProblem:
    """``min_x E[(x - d)**2]``: its optimum is the mean of ``d``, and the optimum value its variance."""
    return OptimizationProblem(
        id=f"saa-{law.kind}", title="Quadratic loss under uncertain demand",
        variables=(Variable("x", lower=-20.0, upper=40.0, unit=unit),),
        parameters=(Parameter("d", 1.0, unit, "demand"),),
        objectives=(Objective("cost", "(x - d)**2", unit=objective_unit or f"{unit}**2"),))


def cover(problem: OptimizationProblem, law: Distribution = NORMAL, objective: str | None = "expectation",
          **fields: object) -> UncertainProblem:
    """``problem`` under ``law``, scored by ``objective`` (or by nothing), validated before it reaches a solver."""
    sets, ambiguity = fields.pop("sets", ()), fields.pop("ambiguity_sets", ())
    constraints = fields.pop("constraint_operators", ())
    wrapper = UncertainProblem(problem, UncertaintyModel(
        parameters=(UncertainParameter("d", law),), sets=sets, ambiguity_sets=ambiguity, constraint_operators=constraints,
        objective_operators=() if objective is None else (Operator("cost", objective, **fields),)))
    assert validate_uncertain_problem(wrapper) == []
    return wrapper


def loss_case(law: Distribution = NORMAL, unit: str = "t", **options) -> "SaaResult":
    problem = loss_problem(law, "1", "1") if unit == "1" else loss_problem(law, unit)
    return SOLVER.solve(cover(problem, law), seed=7, options={**QUICK, **options})


# --------------------------------------------------------------------------------------- reference optima
def test_the_sample_average_finds_the_mean_and_its_value_the_variance():
    result = loss_case()
    assert result.termination is Termination.CONVERGED and result.solver_converged
    assert result.constraints_satisfied and result.x["x"] == pytest.approx(3.0, abs=0.3)
    assert result.xi == ("d",) and result.n_samples == 64 and len(result.batches) == 4
    assert result.expected_objective == pytest.approx(4.0, abs=0.6)  # the optimal value is Var(d) = 4
    low, high = result.expected_objective_interval
    assert low <= result.expected_objective <= high
    assert math.isclose(result.optimality_gap, result.upper_bound - result.lower_bound, abs_tol=1e-12)
    assert result.lower_bound <= 4.06 and result.upper_bound >= 3.94  # the batch bounds hold on the true optimum
    assert result.gap_interval[0] <= result.optimality_gap <= result.gap_interval[1]
    assert "Monte Carlo" in result.message and result.iterations >= 4


def test_the_reported_point_is_the_one_that_validated_best_not_the_one_that_fitted_best():
    result = loss_case()
    best = min(result.batches, key=lambda b: b.out_of_sample_objective)
    assert result.x == best.x and result.n_samples == best.n_samples
    assert result.in_sample_objective == pytest.approx(sum(b.in_sample_objective for b in result.batches)
                                                       / len(result.batches), rel=1e-12)
    assert all(b.evaluations > 0 and b.out_of_sample_interval[0] <= b.out_of_sample_objective
               <= b.out_of_sample_interval[1] for b in result.batches)
    assert sum(b.evaluations for b in result.batches) <= result.evaluations
    assert len({b.in_sample_objective for b in result.batches}) > 1  # one cube per batch: the surrogates differ


def test_the_out_of_sample_estimate_comes_from_a_sample_the_fit_never_saw():
    thin = loss_case(validation_samples=16)
    wide = loss_case(validation_samples=4096)
    assert thin.expected_objective != wide.expected_objective  # a different validation sample, a different estimate
    thin_width = thin.expected_objective_interval[1] - thin.expected_objective_interval[0]
    wide_width = wide.expected_objective_interval[1] - wide.expected_objective_interval[0]
    assert wide_width < thin_width  # the interval is the validation sample's own precision, and nothing else
    assert wide.expected_objective == pytest.approx(4.0, abs=0.4) and thin.expected_objective == pytest.approx(4.0,
                                                                                                                abs=1.6)


TRUNCATED_MEAN = float(truncnorm.stats(-1.0, 2.5, loc=3.0, scale=2.0, moments="m"))
TRUNCATED_VARIANCE = float(truncnorm.stats(-1.0, 2.5, loc=3.0, scale=2.0, moments="v"))


@pytest.mark.parametrize("law, mean, variance, unit", [
    (UNIFORM, 3.0, 16.0 / 12.0, "t"), (EXPONENTIAL, 2.0, 4.0, "t"), (EMPIRICAL, 3.0, 2.0, "t"),
    (TRUNCATED, TRUNCATED_MEAN, TRUNCATED_VARIANCE, "t"),
    (LOGNORMAL, 2.0 * math.exp(0.125), 4.0 * math.exp(0.5) * (math.exp(0.25) - 1.0), "1")],
    ids=["uniform", "exponential", "empirical", "truncated-normal", "lognormal"])
def test_every_declared_law_is_sampled_in_its_own_units_and_optimised_to_its_own_mean(law, mean, variance, unit):
    result = loss_case(law, unit)
    assert result.termination is Termination.CONVERGED
    assert result.x["x"] == pytest.approx(mean, abs=0.5)
    assert result.expected_objective == pytest.approx(variance + (result.x["x"] - mean) ** 2, abs=1.2)


def test_weighted_empirical_rows_are_weighted_as_declared():
    law = Distribution("empirical", samples=(0.0, 1.0), weights=(3.0, 1.0))
    result = loss_case(law, samples=8, batches=2, validation_samples=64)
    assert result.x["x"] == pytest.approx(0.25, abs=0.02)  # the exact weighted mean: one cube, one optimum


def test_a_deterministic_objective_under_an_uncertain_constraint_is_still_averaged():
    problem = OptimizationProblem(
        id="saa-allocation", title="Two-site allocation under uncertain capacity",
        variables=(Variable("x1", lower=0.0, upper=10.0, unit="t"), Variable("x2", lower=0.0, upper=10.0, unit="t")),
        parameters=(Parameter("d", 3.0, "t", "capacity available"), Parameter("t1", 2.0, "t", "site one target"),
                    Parameter("t2", 1.0, "t", "site two target")),
        objectives=(Objective("cost", "(x1 - t1)**2 + (x2 - t2)**2", unit="t**2"),),
        constraints=(Constraint("capacity", "d - x1 - x2", ">=", 0.0, unit="t"),))
    result = SOLVER.solve(cover(problem, UNIFORM, None, constraint_operators=(Operator("capacity", "expectation"),)),
                          seed=3, options={**QUICK, "samples": 128})
    assert result.termination is Termination.CONVERGED and result.constraints_satisfied
    assert result.x["x1"] + result.x["x2"] == pytest.approx(3.0, abs=0.25)  # the constraint's expectation binds
    assert result.objective_values["cost"] == pytest.approx(0.0, abs=0.05)  # (2, 1) is the analytic optimum
    assert result.constraint_residuals["capacity"] == pytest.approx(0.0, abs=0.25)
    assert result.expected_objective_interval[0] == pytest.approx(result.expected_objective, abs=1e-9)


# ------------------------------------------------------------------------------- variance reduction
def test_antithetic_pairs_make_the_sample_mean_of_a_uniform_exact():
    result = loss_case(UNIFORM, samples=8, antithetic=True, batches=2, validation_samples=512)
    assert result.antithetic and result.termination is Termination.CONVERGED
    # Each mirrored pair averages to the midpoint exactly, so every batch here fits the *true* mean: the answer is
    # as good as a 8-row sample can be, four times tighter than the 0.2 a lone 8-row Monte Carlo averages to.
    assert result.x["x"] == pytest.approx(3.0, abs=0.02)
    assert result.expected_objective == pytest.approx(4.0 / 3.0, abs=0.12)


@pytest.mark.parametrize("target, sizes", [(0.5, [256]), (0.05, [256, 512])], ids=["target-met", "target-missed"])
def test_adaptive_refinement_grows_only_while_the_gap_stays_wide_of_its_target(target, sizes):
    result = loss_case(UNIFORM, adaptive=True, samples=256, max_samples=512, gap_target=target, batches=4,
                       validation_samples=1024)
    assert [r.n_samples for r in result.rounds] == sizes
    assert result.n_samples == sizes[-1]
    assert result.x["x"] == pytest.approx(3.0, abs=0.05)
    if len(sizes) == 1:
        assert result.rounds[0].gap_interval[1] <= target * abs(result.rounds[0].upper_bound)


def test_common_random_numbers_reuse_the_sample_the_smaller_round_already_fitted():
    grown = loss_case(UNIFORM, adaptive=True, samples=16, max_samples=128, gap_target=1e-6, batches=2,
                      validation_samples=256, method="sobol")
    assert [r.n_samples for r in grown.rounds] == [16, 32, 64, 128]
    fitted = loss_case(UNIFORM, samples=128, batches=2, validation_samples=256, method="sobol")
    assert [b.in_sample_objective for b in grown.batches] == [b.in_sample_objective for b in fitted.batches]
    widths = [(r.upper_bound - r.lower_bound) / 2 for r in grown.rounds]
    assert widths[-1] < widths[0] and grown.rounds[-1].optimality_gap <= grown.rounds[0].optimality_gap


def test_growth_stops_for_a_method_whose_cube_is_not_nested():
    result = loss_case(UNIFORM, adaptive=True, method="latin-hypercube", gap_target=1e-6, batches=2,
                       validation_samples=256, crn=True)
    assert len(result.rounds) == 1 and result.n_samples == 64
    assert result.rounds[0].gap_interval[1] > 1e-6  # the method stopped the growth, not the gap target


def test_growth_without_common_random_numbers_redraws_the_sample_every_round():
    redrawn = loss_case(UNIFORM, adaptive=True, samples=16, max_samples=64, crn=False, gap_target=1e-6, batches=2,
                        validation_samples=256, method="sobol")
    assert [r.n_samples for r in redrawn.rounds] == [16, 32, 64]
    fitted = loss_case(UNIFORM, samples=64, batches=2, validation_samples=256, method="sobol")
    assert [b.in_sample_objective for b in redrawn.batches] != [b.in_sample_objective for b in fitted.batches]


# ------------------------------------------------------------------------------------------ the mean-variance arm
def test_mean_variance_penalises_the_spread_without_moving_the_optimum():
    # For a squared loss on a normal law the variance term is 2*sd**4 + 4*sd**2*(x - mu)**2, so the penalty
    # scales the curvature around the same optimum and adds 2*sd**4 = 8 to the value at it.
    solved = {risk: SOLVER.solve(cover(loss_problem(NORMAL), NORMAL, "mean_variance", risk_aversion=risk), seed=7,
                                 options=QUICK) for risk in (0.05, 1.0)}
    for risk, result in solved.items():
        assert result.termination is Termination.CONVERGED
        assert result.x["x"] == pytest.approx(3.0, abs=0.35)
        assert result.in_sample_objective > 4.0 - 0.9 + (risk - 0.05) * 6.0
    assert solved[1.0].in_sample_objective > solved[0.05].in_sample_objective + 6.0


# ------------------------------------------------------------------------------------------- backend and budget
def test_a_population_inner_solver_reaches_the_same_optimum():
    result = loss_case(NORMAL, inner="differential-evolution", samples=32, batches=2, validation_samples=64)
    assert result.termination in (Termination.CONVERGED, Termination.STALLED)
    assert result.x["x"] == pytest.approx(3.0, abs=0.35)


def test_a_maximised_objective_is_reported_in_its_declared_sense():
    problem = OptimizationProblem(
        id="saa-profit", title="Profit under uncertain price",
        variables=(Variable("x", lower=0.0, upper=10.0, unit="t"),),
        parameters=(Parameter("d", 3.0, "t", "realised target"),),
        objectives=(Objective("cost", "-(x - d)**2", unit="t**2", sense="maximize"),))
    result = SOLVER.solve(cover(problem, UNIFORM), seed=11, options=QUICK)
    assert result.termination is Termination.CONVERGED and result.x["x"] == pytest.approx(3.0, abs=0.3)
    assert result.in_sample_objective <= 0.0 and result.expected_objective <= 0.0
    assert result.lower_bound <= result.upper_bound  # the bounds stay ordered once the sense is flipped back
    assert result.optimality_gap >= 0.0
    low, high = result.expected_objective_interval
    assert low <= result.expected_objective <= high  # and so does the interval around the reported value


def test_a_budget_of_one_aggregate_stops_after_that_one_and_keeps_what_it_found():
    result = SOLVER.solve(cover(loss_problem(NORMAL), NORMAL), budget=Budget(max_evaluations=64), seed=5,
                          options=QUICK)
    assert result.termination is Termination.MAX_EVALUATIONS and result.evaluations == 64
    assert result.x == {} and not result.solver_converged and "budget" in result.message


def test_a_budget_that_cannot_cover_one_aggregate_spends_nothing():
    result = SOLVER.solve(cover(loss_problem(NORMAL), NORMAL), budget=Budget(max_evaluations=8), seed=5, options=QUICK)
    assert result.termination is Termination.MAX_EVALUATIONS and result.evaluations == 0 and result.x == {}


def test_the_wall_clock_budget_ends_the_run_on_the_batches_already_done():
    result = SOLVER.solve(cover(loss_problem(NORMAL), NORMAL), budget=Budget(max_wall_s=0.0), seed=5, options=QUICK)
    assert result.termination is Termination.TIMEOUT and result.x == {} and "wall-clock" in result.message


# --------------------------------------------------------------------------------------------- reproducibility
def test_a_fixed_seed_reproduces_every_number_of_the_run():
    options = {"adaptive": True, "samples": 32, "max_samples": 64, "antithetic": True, "batches": 3,
               "validation_samples": 96}
    first, second = loss_case(UNIFORM, **options), loss_case(UNIFORM, **options)
    assert first.x == second.x and first.evaluations == second.evaluations
    assert first.expected_objective == second.expected_objective
    assert first.lower_bound == second.lower_bound and first.upper_bound == second.upper_bound
    assert [(r.n_samples, r.optimality_gap) for r in first.rounds] == \
           [(r.n_samples, r.optimality_gap) for r in second.rounds]
    assert [b.in_sample_objective for b in first.batches] == [b.in_sample_objective for b in second.batches]
    other = SOLVER.solve(cover(loss_problem(UNIFORM), UNIFORM), seed=8, options=QUICK)
    assert other.x != first.x and other.expected_objective != first.expected_objective


# ------------------------------------------------------------------------------------------------- refusals
def test_a_deterministic_problem_is_not_this_solvers_to_answer():
    result = SOLVER.solve(loss_problem(NORMAL), seed=1)
    assert result.termination is Termination.ERROR and result.x == {}
    assert "uncertainty section" in result.message


@pytest.mark.parametrize("objective, fields, sets, ambiguity", [
    ("worst_case", {"set": "box"}, (BOX,), ()), ("cvar", {"alpha": 0.9}, (), ()),
    ("dro_expectation", {"ambiguity": "ball"}, (), (BALL,))],
    ids=["worst_case", "cvar", "dro_expectation"])
def test_an_operator_this_solver_does_not_implement_is_refused_by_name(objective, fields, sets, ambiguity):
    result = SOLVER.solve(cover(loss_problem(NORMAL), NORMAL, objective, sets=sets, ambiguity_sets=ambiguity,
                                **fields), seed=1, options=QUICK)
    assert result.termination is Termination.ERROR and result.x == {} and result.evaluations == 0
    assert objective in result.message


@pytest.mark.parametrize("constraint, fields", [("chance", {"epsilon": 0.1}), ("worst_case", {"set": "box"}),
                                                ("cvar", {"alpha": 0.9})], ids=["chance", "worst_case", "cvar"])
def test_a_risk_constraint_is_refused_rather_than_quietly_averaged(constraint, fields):
    problem = OptimizationProblem(
        id="saa-risky", title="Loss with a risky capacity",
        variables=(Variable("x", lower=-20.0, upper=40.0, unit="t"),),
        parameters=(Parameter("d", 3.0, "t", "demand"),),
        objectives=(Objective("cost", "(x - d)**2", unit="t**2"),),
        constraints=(Constraint("capacity", "d - x", ">=", -30.0, unit="t"),))
    wrapper = UncertainProblem(problem, UncertaintyModel(
        parameters=(UncertainParameter("d", NORMAL),), sets=(BOX,) if fields.get("set") else (),
        objective_operators=(Operator("cost", "expectation"),),
        constraint_operators=(Operator("capacity", constraint, **fields),)))
    assert validate_uncertain_problem(wrapper) == []
    result = SOLVER.solve(wrapper, seed=1, options=QUICK)
    assert result.termination is Termination.ERROR and constraint in result.message
    assert "averages every constraint" in result.message


def test_the_uncertainty_that_an_objective_needs_cannot_be_left_unscored_by_the_ir_itself():
    problem = loss_problem(NORMAL)
    wrapper = UncertainProblem(problem, UncertaintyModel(parameters=(UncertainParameter("d", NORMAL),)))
    assert [e.code.value for e in validate_uncertain_problem(wrapper)] == ["uncovered_uncertainty"]


def test_an_uneven_sample_size_for_antithetic_variates_is_a_value_error():
    with pytest.raises(ValueError, match="even sample size"):
        SOLVER.solve(cover(loss_problem(NORMAL), NORMAL), seed=1, options={"samples": 33, "antithetic": True})


def test_an_option_out_of_its_declared_range_is_rejected():
    with pytest.raises(ValueError):
        SOLVER.solve(cover(loss_problem(NORMAL), NORMAL), seed=1, options={"batches": 99})


# ------------------------------------------------------------------------ capability metadata and registry routing
def test_the_solver_declares_the_uncertainty_classes_it_implements():
    capability = SOLVER.capability
    assert capability.solver_id == "orbitopt.saa" and capability.requires_uncertainty
    assert SOLVER.UNCERTAINTY.classes == (UncertaintyClass.EXPECTATION, UncertaintyClass.MEAN_VARIANCE)
    assert SOLVER.UNCERTAINTY.rejection(classify_uncertainty(cover(loss_problem(NORMAL), NORMAL))) is None
    assert classify_uncertainty(cover(loss_problem(NORMAL), NORMAL)).axes == 1
    risky = UncertainProblem(loss_problem(NORMAL), UncertaintyModel(
        parameters=(UncertainParameter("d", NORMAL),), sets=(BOX,),
        objective_operators=(Operator("cost", "worst_case", set="box"),)))
    assert SOLVER.UNCERTAINTY.rejection(classify_uncertainty(risky)) is not None


def test_a_capability_that_requires_uncertainty_is_kept_away_from_deterministic_problems():
    registry = default_registry()
    assert registry.get("orbitopt.saa").capability.solver_id == "orbitopt.saa"
    deterministic = [s.capability.solver_id for s in registry.compatible(loss_problem(NORMAL))]
    assert deterministic and "orbitopt.saa" not in deterministic
    assert "orbitopt.saa" in [s.capability.solver_id for s in registry.compatible(cover(loss_problem(NORMAL), NORMAL))]


def test_the_uncertainty_section_survives_the_json_boundary_the_solver_reads():
    document = cover(loss_problem(NORMAL), NORMAL).to_dict()
    result = SOLVER.solve(parse_uncertain_problem(document), seed=7, options=QUICK)
    assert result.termination is Termination.CONVERGED and result.x["x"] == pytest.approx(3.0, abs=0.3)


def test_the_run_records_its_statistics_as_evidence_for_the_digest_it_answered():
    wrapper = cover(loss_problem(NORMAL), NORMAL)
    result = SOLVER.solve(wrapper, seed=7, options={**QUICK, "method": "latin-hypercube"})
    evidence = result.evidence[0]
    assert evidence.kind == "solver" and evidence.producer == "orbitopt.saa"
    assert evidence.problem_digest == result.problem_digest == wrapper.problem.digest()
    data = evidence.data
    assert data["xi"] == ["d"] and data["objective"] == "cost" and data["samples"] == 64 and data["batches"] == 4
    assert data["method"] == "latin-hypercube" and data["seed"] == 7 and data["backend"] == "scipy"
    assert data["expected_objective"] == pytest.approx(result.expected_objective, rel=1e-12)
    assert data["lower_bound"] == pytest.approx(result.lower_bound, rel=1e-12)
    assert data["upper_bound"] > data["lower_bound"] and data["optimality_gap"] >= 0.0
