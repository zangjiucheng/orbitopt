"""E16-06: surrogate-assisted robust optimization over design and uncertainty jointly.

Every robustness claim here is held against what the problem says before any
surrogate speaks: the worst-case optimum of ``min_x max_{d in [1,5]} (x - d)**2``
is ``3.0`` with value ``4.0``, the expectation optimum of the same loss under the
truncated normal is its mean, and the thermal instance's robust design can be
read off the algebra — the half-width of the uncertain heat flux is ``20 * k / L``,
so the defended point takes the longest conduction length and pays only the
nominal-tracking penalty. Refusals name the operator that is not the solver's;
reproducibility is the exact identity of two seeded runs; the two uncertainties
are reported apart and move apart when the budget changes; and the budget is
spent to the evaluation, so the comparison against the deterministic twin is a
comparison at the same cost.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

from orbitopt.optimization import (  # noqa: E402
    Budget, Constraint, Objective, OptimizationProblem, Parameter, Termination, Variable,
)
from orbitopt.optimization.uncertainty import (  # noqa: E402
    AmbiguitySet, Distribution, Operator, UncertainParameter, UncertainProblem, UncertaintyClass, UncertaintyModel,
    UncertaintySet, validate_uncertain_problem,
)
from orbitopt.optimization.solvers import (  # noqa: E402
    BayesianOptimizationSolver, RobustSurrogateSolver, default_registry,
)

SOLVER = RobustSurrogateSolver()
SOLVER_ID = "orbitopt.robust-surrogate"
QUICK = {"validation_samples": 64, "xi_samples": 16, "adversarial_samples": 16, "pool_size": 96, "restarts": 1}
LAW = Distribution("truncated-normal", mean=3.0, sd=1.0, lower=1.0, upper=5.0)
BOX = UncertaintySet("box", "interval", ("d",), lower=(1.0,), upper=(5.0,))
BALL = AmbiguitySet("ball", "moment", ("d",), mean=(3.0,), mean_radius=0.5)


def quad(constraint: Constraint | None = None) -> OptimizationProblem:
    """``min_x (x - d)**2`` on ``[0, 10]``: the worst case over ``[1, 5]`` peaks at ``x = 3``."""
    return OptimizationProblem(
        id="robust-quad", title="Quadratic loss under uncertain demand",
        variables=(Variable("x", lower=0.0, upper=10.0, unit="1"),),
        parameters=(Parameter("d", 3.0, "1", "demand"),),
        objectives=(Objective("cost", "(x - d)**2", unit="1"),),
        constraints=() if constraint is None else (constraint,))


def wrap(problem: OptimizationProblem, operator: Operator,
         laws: tuple = (UncertainParameter("d", LAW),),
         sets: tuple = ()) -> UncertainProblem:
    wrapper = UncertainProblem(problem, UncertaintyModel(parameters=laws, sets=sets,
                                                         objective_operators=(operator,)))
    assert validate_uncertain_problem(wrapper) == []
    return wrapper


def robust(operator: Operator, problem: OptimizationProblem | None = None, cap: int = 120, seed: int = 3,
           **options) -> "object":
    laws = (UncertainParameter("d", LAW),)
    sets = (BOX,) if operator.operator == "worst_case" else ()
    wrapper = wrap(problem or quad(), operator, laws=laws, sets=sets)
    return SOLVER.solve(wrapper, budget=Budget(max_evaluations=cap), seed=seed, options={**QUICK, **options})


WORST = Operator("cost", "worst_case", set="box")
MEAN = Operator("cost", "expectation")
TAIL = Operator("cost", "cvar", alpha=0.9)


# -------------------------------------------------------------------------------------- registry and refusals

def test_the_registry_lists_the_robust_solver_only_for_uncertain_problems():
    registry = default_registry()
    assert any(c.solver_id == SOLVER_ID for c in registry.capabilities())
    assert all(s.capability.solver_id != SOLVER_ID for s in registry.compatible(quad()))
    assert any(s.capability.solver_id == SOLVER_ID
               for s in registry.compatible(wrap(quad(), WORST, sets=(BOX,))))


def test_a_plain_deterministic_problem_is_refused():
    result = SOLVER.solve(quad(), budget=Budget(max_evaluations=40), seed=1)
    assert result.termination is Termination.ERROR and not result.solver_converged and result.x == {}
    assert "uncertainty" in result.message.lower()


def test_operators_that_belong_to_other_solvers_are_refused_by_name():
    result = robust(Operator("cost", "mean_variance", risk_aversion=1.0))
    assert result.termination is Termination.ERROR
    assert "mean_variance" in result.message


def test_a_distributionally_robust_objective_and_ambiguity_sets_are_refused():
    problem = quad(Constraint("flow", "d - x", ">=", -30.0, unit="1"))
    laws = (UncertainParameter("d", LAW),)
    dro = UncertainProblem(problem, UncertaintyModel(
        parameters=laws, ambiguity_sets=(BALL,),
        objective_operators=(Operator("cost", "dro_expectation", ambiguity="ball"),),
        constraint_operators=(Operator("flow", "expectation"),)))
    assert validate_uncertain_problem(dro) == []
    result = SOLVER.solve(dro, budget=Budget(max_evaluations=64), seed=3, options=QUICK)
    assert result.termination is Termination.ERROR and "dro_expectation" in result.message
    guarded = UncertainProblem(problem, UncertaintyModel(
        parameters=laws, sets=(BOX,), ambiguity_sets=(BALL,), objective_operators=(WORST,),
        constraint_operators=(Operator("flow", "dro_expectation", ambiguity="ball"),)))
    assert validate_uncertain_problem(guarded) == []
    result = SOLVER.solve(guarded, budget=Budget(max_evaluations=64), seed=3, options=QUICK)
    assert result.termination is Termination.ERROR and "ambiguity" in result.message


def test_a_constraint_scored_by_more_than_expectation_is_refused():
    problem = quad(Constraint("flow", "d - x", ">=", -30.0, unit="1"))
    wrapper = UncertainProblem(problem, UncertaintyModel(
        parameters=(UncertainParameter("d", LAW),),
        objective_operators=(MEAN,), constraint_operators=(Operator("flow", "cvar", alpha=0.9),)))
    assert validate_uncertain_problem(wrapper) == []
    result = SOLVER.solve(wrapper, budget=Budget(max_evaluations=64), seed=3, options=QUICK)
    assert result.termination is Termination.ERROR and "flow" in result.message and "cvar" in result.message


# ---------------------------------------------------------------------------------------- the three operators

def test_the_worst_case_run_defends_the_whole_set():
    result = robust(WORST)
    assert result.termination is Termination.MAX_EVALUATIONS and not result.solver_converged
    assert result.evaluations == 120  # the budget is spent to the evaluation
    assert result.x["x"] == pytest.approx(3.0, abs=0.25)
    assert 3.4 <= result.worst_case_objective <= 4.1  # the true defended value is (3 - 1)**2 = 4
    low, high = result.worst_case_interval
    assert low <= result.worst_case_objective <= high
    assert result.uncertainty_class == "worst_case" and result.xi == ("d",)
    assert result.aleatoric_std > 0.2 and result.epistemic_std is not None and result.epistemic_std < 1.0
    assert result.surrogate_points == result.evaluations


def test_the_worst_case_over_an_ellipsoid_set_is_defended_too():
    ball = UncertaintySet("ball", "ellipsoid", ("d",), center=(3.0,), radius=1.0)
    wrapper = wrap(quad(), Operator("cost", "worst_case", set="ball"),
                   laws=(UncertainParameter("d", None),), sets=(ball,))
    result = SOLVER.solve(wrapper, budget=Budget(max_evaluations=120), seed=5, options=QUICK)
    assert result.termination is Termination.MAX_EVALUATIONS and result.evaluations == 120
    assert result.x["x"] == pytest.approx(3.0, abs=0.4)  # symmetric set: the defended point is its centre
    assert result.worst_case_objective == pytest.approx(1.0, abs=0.4)  # the ellipsoid reaches d = 4 from x = 3


@pytest.mark.parametrize("seed", [0, 2, 11])
def test_the_adversary_probes_both_ends_of_the_set_whatever_the_seed(seed):
    ball = UncertaintySet("ball", "ellipsoid", ("d",), center=(3.0,), radius=1.0)
    wrapper = wrap(quad(), Operator("cost", "worst_case", set="ball"),
                   laws=(UncertainParameter("d", None),), sets=(ball,))
    result = SOLVER.solve(wrapper, budget=Budget(max_evaluations=120), seed=seed, options=QUICK)
    x = result.x["x"]
    assert max((x - 2.0) ** 2, (x - 4.0) ** 2) == pytest.approx(1.0, abs=0.1)  # the true defended value at x


def test_worst_case_needs_no_law_when_the_set_is_enough():
    wrapper = wrap(quad(), WORST, laws=(UncertainParameter("d", None),), sets=(BOX,))
    result = SOLVER.solve(wrapper, budget=Budget(max_evaluations=120), seed=3, options=QUICK)
    assert result.termination is Termination.MAX_EVALUATIONS and result.evaluations == 120
    assert result.x["x"] == pytest.approx(3.0, abs=0.25)
    assert result.expected_objective is None  # no law: no expectation is reported
    assert result.worst_case_objective == pytest.approx(4.0, abs=0.6)


def test_the_expectation_run_finds_the_laws_mean_and_its_variance():
    result = robust(MEAN)
    assert result.evaluations == 120 and result.termination is Termination.MAX_EVALUATIONS
    assert result.x["x"] == pytest.approx(3.0, abs=0.4)  # the optimum is the mean of the law
    assert result.expected_objective == pytest.approx(0.78, abs=0.35)  # the optimal value is the truncated variance
    low, high = result.expected_objective_interval
    assert low <= result.expected_objective <= high


def test_the_cvar_run_scores_the_tail_and_reports_its_level():
    result = robust(TAIL)
    assert result.evaluations == 120 and result.cvar_alpha == pytest.approx(0.9)
    low, high = result.cvar_objective_interval
    assert low <= result.cvar_objective <= high
    assert result.cvar_objective >= result.expected_objective  # the 0.9-tail mean cannot undercut the mean
    assert result.x["x"] == pytest.approx(3.0, abs=0.6)


def test_constraints_are_averaged_and_still_hold_at_the_reported_point():
    result = robust(Operator("cost", "worst_case", set="box"), problem=quad(Constraint("floor", "x", ">=", 2.0,
                                                                                        unit="1")))
    assert result.constraints_satisfied and result.termination is Termination.MAX_EVALUATIONS
    assert result.constraint_residuals["floor"] == pytest.approx(2.0 - result.x["x"], abs=0.3)  # g <= 0 residual
    assert result.x["x"] >= 2.0 - 1e-6


def test_a_constraint_that_cuts_off_the_robust_optimum_still_holds_at_the_reported_point():
    # x >= 3.5 excludes the unconstrained defended point x = 3, whose bound is lower than any feasible design's:
    # the report has to be chosen among the feasible evaluations, not by the bound alone.
    result = robust(WORST, problem=quad(Constraint("floor", "x", ">=", 3.5, unit="1")))
    assert result.constraints_satisfied and result.termination is Termination.MAX_EVALUATIONS
    assert result.x["x"] >= 3.5 - 1e-6


# ----------------------------------------------------------------- both uncertainties, the same, and apart

def test_two_runs_of_one_seed_and_options_produce_one_result():
    first = robust(WORST)
    second = robust(WORST)
    assert first.x == second.x and first.termination is second.termination
    assert first.worst_case_objective == second.worst_case_objective
    assert first.aleatoric_std == second.aleatoric_std and first.epistemic_std == second.epistemic_std
    assert first.wall_time_s != first.aleatoric_std  # wall time is measured, not the statistics replayed


def test_a_larger_budget_buys_epistemic_shrinkage_not_different_aleatoric_scatter():
    # 64 rows validate. With 46 to search, this noiseless loss is known down to round-off; more would compare noise.
    thin = robust(MEAN, cap=70)
    wide = robust(MEAN, cap=110)
    assert thin.epistemic_std is not None and wide.epistemic_std < thin.epistemic_std
    assert 0.5 * thin.aleatoric_std < wide.aleatoric_std < 2.0 * thin.aleatoric_std


def test_the_wall_clock_stop_reports_instead_of_raising():
    import time

    started = time.perf_counter()
    result = SOLVER.solve(wrap(quad(), WORST, sets=(BOX,)), budget=Budget(max_wall_s=4.0), seed=3, options=QUICK)
    assert result.termination is Termination.TIMEOUT
    assert result.x and result.evaluations > 0
    assert time.perf_counter() - started < 60  # the stop is honoured, not fought


def test_evidence_names_the_operator_and_the_split_uncertainties():
    result = robust(WORST)
    (item,) = result.evidence
    assert item.kind == "robust-surrogate" and item.producer == SOLVER_ID
    assert item.problem_digest == result.problem_digest
    assert item.data["operator"] == "worst_case" and item.data["aleatoric_std"] > 0
    assert item.data["epistemic_std"] is not None and item.data["surrogate_points"] == result.surrogate_points


# --------------------------------------------------------------------------------------- failure behaviour

def test_a_forced_refusal_under_the_raise_policy_is_an_error_that_says_so(monkeypatch):
    import orbitopt.science.surrogates.recovery as recovery
    from orbitopt.science.surrogates.gp import GaussianProcess, SurrogateFitError

    class _RefuseEverything(GaussianProcess):
        def fit(self, dataset):
            raise SurrogateFitError("forced refusal")

    monkeypatch.setattr(recovery, "GaussianProcess", _RefuseEverything)
    result = robust(WORST, recovery_policy="raise")
    assert result.termination is Termination.ERROR and "refused to fit" in result.message


def test_a_recuperated_fit_continues_the_run_and_is_recorded(monkeypatch):
    import orbitopt.science.surrogates.recovery as recovery
    from orbitopt.science.surrogates.gp import GaussianProcess, SurrogateFitError

    class _RefusesTheSearch:
        def __init__(self, **hyper):
            self.hyper = dict(hyper)
            self.inner = GaussianProcess(**hyper) if "length_scale" in hyper else None

        def fit(self, dataset):
            if self.inner is not None:
                return self.inner.fit(dataset)
            raise SurrogateFitError("forced search refusal")

        @property
        def label(self) -> str:
            return f"gp(restarts={self.hyper.get('restarts', 2)}, " \
                   f"{'pinned' if self.inner is not None else 'all fitted'})"

    monkeypatch.setattr(recovery, "GaussianProcess", _RefusesTheSearch)
    result = robust(WORST)
    assert result.recovery_events and all(e["policy"] == "regularized-gp" for e in result.recovery_events)
    assert result.termination is Termination.MAX_EVALUATIONS and result.evaluations == 120
    assert 0.0 <= result.x["x"] <= 10.0 and math.isfinite(result.worst_case_objective)


# --------------------------------------------------------------------------------- the thermal acceptance case

TRACKING = 1.0
"""The weight of the thermal objective's ``(L - 1)**2`` tracking penalty."""


def thermal() -> OptimizationProblem:
    """A heat-flux setpoint whose disturbance enters as ``0.5 * (T1 - T0) * k / L``.

    The uncertain half-width of the achieved flux is ``20 * k / L`` at the set, so
    the defended design takes ``L = 2`` (half-width 12 at ``k = 1.2``, worst-case
    squared error about ``121``) while the nominal optimum sits at ``L = 1``
    through the tracking penalty, where the same set swings the error to well
    over ``400``. The penalty is weighted so the nominal optimum is one a
    150-evaluation twin can find: at a weight of ``0.001`` the nominal valley
    ``q = 105.5 - 50 / L`` is flat to the twin, which lands anywhere on it.
    """
    return OptimizationProblem(
        id="robust-thermal", title="Heat flux setpoint under uncertain boundary temperatures",
        variables=(Variable("q", lower=0.0, upper=200.0, unit="1"), Variable("L", lower=0.5, upper=2.0, unit="1")),
        parameters=(Parameter("T0", 300.0, "1", "sink temperature"), Parameter("T1", 400.0, "1", "source temperature"),
                    Parameter("k", 1.0, "1", "conductivity")),
        objectives=(Objective("cost", f"((q + 0.5 * (T1 - T0) * k / L) - 105.5)**2 + {TRACKING!r} * (L - 1)**2",
                              unit="1"),))


def thermal_wrap() -> UncertainProblem:
    laws = (UncertainParameter("T0", Distribution("truncated-normal", mean=300.0, sd=5.0, lower=290.0, upper=310.0)),
            UncertainParameter("T1", Distribution("truncated-normal", mean=400.0, sd=5.0, lower=390.0, upper=410.0)),
            UncertainParameter("k", Distribution("truncated-normal", mean=1.0, sd=0.1, lower=0.8, upper=1.2)))
    return wrap(thermal(), Operator("cost", "expectation"), laws=laws)


def thermal_eval(x, t0, t1, k):
    return (x["q"] + 0.5 * (t1 - t0) * k / x["L"] - 105.5) ** 2 + TRACKING * (x["L"] - 1.0) ** 2


def thermal_tail_metrics(x, seed=20261):
    """The exact worst case over the laws' supports and the 0.9-CVaR on one fixed independent sample.

    The flux error is multilinear in ``(T0, T1, k)``, so its square peaks at a
    corner of the support box: the worst case is the largest of the eight.
    """
    import itertools

    import numpy as np

    rng = np.random.default_rng(seed)
    worst = max(thermal_eval(x, *c) for c in itertools.product((290.0, 310.0), (390.0, 410.0), (0.8, 1.2)))
    law_draws = []
    for lo, hi, mu, sd in ((290.0, 310.0, 300.0, 5.0), (390.0, 410.0, 400.0, 5.0), (0.8, 1.2, 1.0, 0.1)):
        from scipy.stats import truncnorm
        a, b = (lo - mu) / sd, (hi - mu) / sd
        law_draws.append(truncnorm.rvs(a, b, loc=mu, scale=sd, size=256, random_state=int(rng.integers(1 << 30))))
    values = sorted(thermal_eval(x, law_draws[0][i], law_draws[1][i], law_draws[2][i]) for i in range(256))
    keep = max(1, math.ceil(0.1 * len(values)))
    return worst, sum(values[-keep:]) / keep


def test_thermal_robust_beats_the_nominal_deterministic_twin_at_the_same_budget():
    # 48 of the 150 evaluations validate the answer and the rest search the five-dimensional joint space; with 96
    # validation rows the search had 54 points and missed L = 2 on about one seed in eight.
    cap = 150
    robust_result = SOLVER.solve(thermal_wrap(), budget=Budget(max_evaluations=cap), seed=11,
                                 options={"validation_samples": 48, "xi_samples": 24, "pool_size": 160,
                                          "restarts": 2})
    assert robust_result.evaluations == cap and robust_result.termination is Termination.MAX_EVALUATIONS
    nominal = quad_free_twin(cap)
    robust_worst, robust_cvar = thermal_tail_metrics(robust_result.x)
    twin_worst, twin_cvar = thermal_tail_metrics(nominal)
    assert robust_worst < twin_worst and robust_cvar < twin_cvar
    assert robust_worst < 0.6 * twin_worst  # a genuine margin, not a tie at the noise floor
    assert robust_result.x["L"] > nominal["L"]  # the mechanism: the robust design takes the long length


def quad_free_twin(cap: int) -> dict:
    """The deterministic twin: the same thermal problem at its nominal parameters, solved by plain BO."""
    twin = OptimizationProblem(
        id="robust-thermal-nominal", title=thermal().title,
        variables=thermal().variables, objectives=thermal().objectives,
        parameters=tuple(Parameter(p.name, p.value, p.unit, p.description) for p in thermal().parameters))
    result = BayesianOptimizationSolver().solve(twin, budget=Budget(max_evaluations=cap), seed=11)
    assert result.evaluations <= cap and result.x
    return dict(result.x)
