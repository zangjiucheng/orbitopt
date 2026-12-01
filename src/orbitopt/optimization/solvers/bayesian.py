"""Bayesian optimization over the E15-03 Gaussian process, behind the E14 solver contract (E15-05).

A surrogate-assisted loop for problems where every evaluation is expensive: it
spends its budget one point at a time, each point chosen to be the most useful
one a fitted Gaussian process can name. The model is the E15-03
:class:`~orbitopt.science.surrogates.gp.GaussianProcess`, the acquisition
functions are :mod:`orbitopt.science.acquisition`, and the budget, the best
point, and the honest result are all the shared adapter's (see
:mod:`orbitopt.optimization.solvers.base`).

The loop, once per solve:

* draw a seeded Latin-hypercube *initial design* and evaluate every point, so
  the first surrogate has something to stand on;
* refit the objective surrogate on every point evaluated so far, refit one
  residual surrogate per constraint, and score a large fresh candidate pool with
  the acquisition times the probability each constraint holds;
* evaluate the single best pool point that was not already tried;
* stop when the evaluation budget, or ``EVALUATION_CAP`` if it is smaller, is spent.

Two things it never does, by design. It does not claim convergence: budget
exhaustion (or the cap) is the stop and ``solver_converged`` stays false, because a surrogate
that ran out of points has not proved anything about the true optimum (the E14C-04
semantics). And it does not report the surrogate's own minimum as the answer:
the result's ``x`` is always the best point the *evaluator* actually ran, so
whatever the surrogate believes, the number the caller reads was really
simulated. numpy, SciPy, the surrogate and the acquisition module are imported
inside ``_run``, the way every backend adapter here does, so importing this
module stays light.
"""

from __future__ import annotations

import math

from ..classify import Form
from ..result import Termination
from .base import AdapterSolver, BudgetExhausted, OptionSpec, Outcome, Run, SolverCapability

EVALUATION_CAP = 200
"""The most evaluations one solve spends, whatever the budget. Every step refits the surrogates on every point so
far, so a step costs about n**3 in the n points and a run about n**4: an E14 budget of thousands of cheap
evaluations would run for hours. A solve the cap ends reports ``max_iterations``, not the budget's stop."""

DEFAULT_UNBOUNDED_EVALUATIONS = EVALUATION_CAP
"""Evaluations a budgetless problem gives this solver: a stop a budget-exhausting loop must have."""

_MIN_INITIAL = 5
"""Floor on the initial design; small problems still get ``2 * d + 1`` points or this, whichever is larger."""

_POOL_PER_DIMENSION = 80
"""The default candidate pool is at least this many points per input dimension."""

_MIN_POOL = 400
"""Floor on the candidate pool: a thin pool makes the acquisition's maximiser arbitrary."""


class BayesianOptimizationSolver(AdapterSolver):
    """Expected-improvement Bayesian optimization on the E15-03 Gaussian process (``scipy`` backend).

    Single-objective, continuous, bounded, and black-box-or-simpler: it reads the
    problem only through counted evaluations, so it fits the general expensive
    case. Constraints are handled by a residual surrogate and a feasibility
    probability multiplied into the acquisition, and equalities are supported
    (their residual surrogate is scored against the ``|r| <= allowance`` band).
    Convergence is ``heuristic`` and the solver never sets it: running out of
    budget or of its ``EVALUATION_CAP`` is the stop it reports, and ``solver_converged`` is always false.

    Options: ``acquisition`` picks the score (``"ei"``, ``"pi"`` or ``"ucb"``),
    ``beta`` and ``xi`` are its tuning knobs, ``kernel`` is the GP kernel,
    ``pool_size`` is how many candidates each iteration scores, ``n_initial``
    fixes the initial design (0 chooses ``max(2 * d + 1, 5)`` within the budget),
    and ``restarts`` is how many marginal-likelihood starts each GP fit uses.
    """

    CAPABILITY = SolverCapability(
        solver_id="scipy.bayesian_optimization", backend="scipy", max_form=Form.BLACK_BOX,
        convergence="heuristic", needs_finite_bounds=True, supports_integers=False, supports_constraints=True,
        supports_equality=True, is_global=False, deterministic_given_seed=True, evaluation_cap=EVALUATION_CAP,
        options={"acquisition": OptionSpec(str, choices=("ei", "pi", "ucb"), default="ei"),
                 "beta": OptionSpec(float, 0.0, 50.0, default=2.0),
                 "xi": OptionSpec(float, 0.0, 1e6, default=0.0),
                 "kernel": OptionSpec(str, choices=("rbf", "matern32"), default="rbf"),
                 "pool_size": OptionSpec(int, 50, 1_000_000),
                 "n_initial": OptionSpec(int, 0, 500, default=0),
                 "restarts": OptionSpec(int, 1, 20, default=3),
                 "max_evaluations_if_unbounded": OptionSpec(int, 8, EVALUATION_CAP,
                                                            default=DEFAULT_UNBOUNDED_EVALUATIONS)})

    def _run(self, run: Run) -> Outcome:
        import numpy as np
        from scipy.stats import qmc

        from orbitopt.science.acquisition import acquisition as base_score, constraint_feasibility
        from orbitopt.science.surrogates import DatasetSource, DesignWindow, GaussianProcess, SurrogateDataset

        space, ev, problem = run.space, run.evaluator, run.problem
        dimension = len(space.variables)
        options = run.options
        acquisition = str(options.get("acquisition", "ei"))
        beta = float(options.get("beta", 2.0))
        xi = float(options.get("xi", 0.0))
        kernel = str(options.get("kernel", "rbf"))
        restarts = int(options.get("restarts", 3))
        cap = min(EVALUATION_CAP, ev.max_evaluations if ev.max_evaluations is not None
                  else int(options.get("max_evaluations_if_unbounded", DEFAULT_UNBOUNDED_EVALUATIONS)))

        lower = np.asarray(space.lower, dtype=float)
        upper = np.asarray(space.upper, dtype=float)
        window = DesignWindow(model_id=problem.digest()[:16] or "bo",
                              names=tuple(v.name for v in space.variables),
                              lower_si=tuple(lower), upper_si=tuple(upper),
                              unit=tuple(str(v.unit) for v in space.variables),
                              integer=tuple(bool(i) for i in space.integral))
        constraints = problem.constraints
        tol = problem.verification.constraint_tol
        allowances = [float(c.allowance(tol)) for c in constraints]
        equalities = [c.sense == "==" for c in constraints]

        points: list[tuple[tuple[float, ...], float, tuple[float, ...]]] = []
        seen: set[tuple[float, ...]] = set()

        def record(point) -> None:
            if point.failed or not math.isfinite(point.f[0]):
                return
            key = tuple(round(v, 9) for v in point.vector)
            seen.add(key)
            points.append((point.vector, point.f[0], point.g))

        def fit(target: list[float]):
            design = np.asarray([p[0] for p in points], dtype=float)
            y = np.asarray(target, dtype=float)
            dataset = SurrogateDataset(
                window=window, x_si=design, y=y, indices=tuple(range(len(target))),
                source=DatasetSource(model_id=window.model_id, fidelity="solve", output="objective",
                                     sampler="latin-hypercube", seed=int(run.seed), evaluations=len(target),
                                     wall_time_s=0.0, compute_kind="function_evaluations",
                                     compute_magnitude=float(len(target))))
            return GaussianProcess(kernel=kernel, restarts=restarts, seed=int(run.seed)).fit(dataset)

        initial = int(options.get("n_initial", 0)) or max(2 * dimension + 1, _MIN_INITIAL)
        initial = max(2, min(initial, cap - 1)) if cap >= 3 else max(1, cap)
        for cube in np.atleast_2d(qmc.LatinHypercube(d=dimension, seed=int(run.seed)).random(initial)):
            if ev.max_evaluations is not None and ev.count >= ev.max_evaluations:
                break
            if ev.count >= cap:
                break
            record(ev(list(window.denormalize(cube)[0])))

        iterations = 0
        budget_ends = ev.max_evaluations is None or ev.max_evaluations <= cap
        stop = Termination.MAX_EVALUATIONS if budget_ends else Termination.MAX_ITERATIONS
        while ev.count < cap:
            finite = [(v, f, g) for v, f, g in points]
            if len(finite) < 2:
                stop = Termination.STALLED
                break
            objectives = [f for _, f, _ in finite]
            best = min(objectives)
            try:
                objective_fit = fit(objectives)
            except Exception:  # noqa: BLE001 - a surrogate that will not fit ends the search honestly
                stop = Termination.STALLED
                break
            constraint_fits: list = []
            for index in range(len(constraints)):
                try:
                    constraint_fits.append(fit([g[index] for _, _, g in finite]))
                except Exception:  # noqa: BLE001 - a residual surrogate that will not fit does not block, it abstains
                    constraint_fits.append(None)
            pool = int(options.get("pool_size", 0)) or max(_MIN_POOL, _POOL_PER_DIMENSION * dimension)
            cube = np.atleast_2d(qmc.LatinHypercube(d=dimension, seed=int(run.seed) + 1000 * (iterations + 1))
                                 .random(pool))
            pool_si = window.denormalize(cube)
            objective_pred = objective_fit.predict(cube)
            score = base_score(acquisition, objective_pred.mean, objective_pred.std, best=best, beta=beta, xi=xi)
            for constraint_fit, allowance, equality in zip(constraint_fits, allowances, equalities):
                if constraint_fit is None:
                    continue  # a residual surrogate that did not fit abstains, rather than blocking or clearing
                constraint_pred = constraint_fit.predict(cube)
                score = score * constraint_feasibility(constraint_pred.mean, constraint_pred.std, allowance,
                                                       equality=equality)
            for row, key in enumerate(tuple(tuple(round(float(value), 9) for value in vec) for vec in pool_si)):
                if key in seen:
                    score[row] = 0.0
            if not np.any(score > 0.0):
                stop = Termination.STALLED
                break
            try:
                record(ev(list(pool_si[int(np.argmax(score))])))
            except BudgetExhausted as exhausted:
                stop = exhausted.termination
                break
            iterations += 1

        message = (f"{acquisition} Bayesian optimization spent {ev.count} of {cap} evaluations on {len(points)} "
                   f"finite points ({iterations} acquisition steps); reported x is the best point actually evaluated, "
                   f"not the surrogate minimum")
        return Outcome(converged=False, stop=stop, message=message, iterations=iterations)
