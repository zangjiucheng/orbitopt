"""Surrogate-assisted robust and risk-sensitive optimization (E16-06).

An :class:`~orbitopt.optimization.UncertainProblem` whose objective is scored by
``expectation``, ``worst_case`` or ``cvar`` asks for a point that is good when xi
varies, and every evaluation of such a problem is expensive. This solver answers
that with the E15 Gaussian process: it fits one surrogate over the joint space of
design variables ``x`` and uncertain parameters ``xi``, spends one true
evaluation per loop step on the point the surrogate says is most useful, and
validates the reported answer on rows the fit never steered toward.

Three acquisitions, one per uncertainty class:

* ``expectation`` scores candidates by the GP expected improvement of the
  *node-mean* posterior — the mean over a fixed Monte Carlo set of xi nodes, with
  its variance taken from :meth:`GaussianProcessFit.posterior_mean_variance_si`
  so the correlation between the nodes is accounted for, not averaged away;
* ``worst_case`` runs a minimax GP search: the acquisition is the highest upper
  confidence bound the posterior reaches over a sample of the uncertainty set,
  minimised over the design, so the model is driven down exactly where it is
  most adversarially uncertain;
* ``cvar`` draws joint posterior samples over the xi nodes, scores the empirical
  CVaR of each draw, and uses the posterior mean of those tail averages minus a
  multiple of their spread, so the exploration bonus sits on the risk measure.

Two uncertainties, kept apart. The scatter of the true objective over validation
draws of xi is aleatoric, reported as ``aleatoric_std``; the width of the fitted
GP posterior for the reported robust statistic is epistemic, reported as
``epistemic_std``, from the same corrected posterior covariance E15C-02
established (the node-mean variance under ``expectation``, the spread of the
posterior CVaR draws under ``cvar``, the latent standard deviation at the
adversarial node under ``worst_case``). Doubling the budget shrinks the epistemic
one and leaves the aleatoric one where the problem put it.

Fits go through :func:`~orbitopt.science.surrogates.recovery.fit_with_recovery`,
so a surrogate that refuses to factor does not kill the run unless the caller
asks for the ``raise`` policy, and every recovery is recorded in
``recovery_events``. The budget counts true evaluations like the rest of the
registry: the initial design, one evaluation per loop step, and the validation
rows are all charged, so ``budget.max_evaluations`` bounds the run exactly — on
the natural budget stop the validation reserve is spent to the row and the total
equals the cap, which is what makes a comparison against a deterministic twin at
the same cap like with like. Termination is ``MAX_EVALUATIONS`` on the budget
stop (the loop claims no convergence, as E15-05 decided), ``INFEASIBLE`` when no
evaluated point satisfies the averaged constraints, and ``ERROR`` for a forced
fit failure or a run that produced nothing usable.

``mean_variance``, ``chance`` and ``dro_expectation`` belong to other solvers and
are refused by name; so is any non-``expectation`` operator on a constraint,
because this solver averages constraint residuals and says so.
"""

from __future__ import annotations

import itertools
import math
import time
from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Sequence

from ..classify import Form, ProblemStructure, classify
from ..errors import InvalidProblemError
from ..expressions import EvaluationError
from ..problem import Budget, OptimizationProblem
from ..result import Evidence, Termination
from ..uncertainty import (Operator, UncertainProblem, UncertaintyCapability, UncertaintyClass, UncertaintySet,
                           classify_uncertainty, validate_uncertain_problem)
from ..units import parse_unit
from .base import (BudgetExhausted, OptionSpec, SolverCapability, Space, require_valid_options, require_valid,
                   backend_missing)
from .saa import _Counter, _Sampler, _t_multiplier, _with_values

DEFAULT_XI_SAMPLES = 32
"""Monte Carlo nodes each expectation or CVaR acquisition call scores a candidate over."""
DEFAULT_ADVERSARIAL_SAMPLES = 64
"""Uncertainty-set points each worst-case acquisition call ranges the maximiser over."""
DEFAULT_VALIDATION_SAMPLES = 128
"""Independent rows the reported point's statistics are validated on."""
DEFAULT_CONFIDENCE = 0.95
DEFAULT_BETA = 2.0
"""The exploration multiple on the posterior standard deviation, for worst case and CVaR."""
DEFAULT_UNBOUNDED_EVALUATIONS = 200
"""The assumed cap when the budget leaves ``max_evaluations`` open."""
POSTERIOR_DRAWS = 8
"""Joint posterior samples scored per candidate under the ``cvar`` acquisition."""
MIN_INITIAL = 2
"""A Gaussian process fit needs at least this many rows to say anything."""
MIN_VALIDATION_ROWS = 8
"""Fewer validated rows than this cannot carry the reported statistics."""
DEFAULT_CVAR_ALPHA = 0.95
"""The tail level a non-cvar problem's CVaR is reported at, so margins stay comparable."""


@dataclass(frozen=True)
class RobustSurrogateResult:
    """What a robust-surrogate run reports: the point, its validated risk statistics, and both uncertainties.

    The first fields mirror :class:`~orbitopt.optimization.OptimizationResult`,
    so one verification path reads both: ``x`` is the reported design, and
    ``objective_values`` and ``constraint_residuals`` are its validated reading —
    the objective averaged over validation draws of a law, or taken over
    uncertainty-set points, never the single evaluation sampled at acquisition
    time. Statistics are in the objective's declared sense; ``worst_case_objective``
    is the validated maximum and ``cvar_objective`` the validated tail average, so
    both compare with a deterministic twin's nominal run point for point.
    """

    problem_digest: str
    solver_id: str
    solver_converged: bool
    termination: Termination
    constraints_satisfied: bool
    x: dict[str, float]
    objective_values: dict[str, float]
    constraint_residuals: dict[str, float]
    evaluations: int
    iterations: int | None
    wall_time_s: float
    message: str
    evidence: tuple[Evidence, ...] = ()
    objective: str = ""
    xi: tuple[str, ...] = ()
    uncertainty_class: str = ""
    kernel: str = ""
    confidence_level: float = DEFAULT_CONFIDENCE
    surrogate_points: int = 0
    """Joint evaluations the run produced: every one that succeeded, the validation rows included."""
    expected_objective: float | None = None
    """The validated mean of the objective over law draws; ``None`` when no law covers the axes."""
    expected_objective_interval: tuple[float, float] | None = None
    worst_case_objective: float | None = None
    """The validated maximum of the objective over uncertainty-set points; ``None`` when no set covers it."""
    worst_case_interval: tuple[float, float] | None = None
    cvar_objective: float | None = None
    """The validated tail average of the objective at ``cvar_alpha``; ``None`` when no law or set validates it."""
    cvar_objective_interval: tuple[float, float] | None = None
    cvar_alpha: float | None = None
    aleatoric_std: float | None = None
    """The spread of the true objective over validation draws of xi: parameter uncertainty, not model error."""
    epistemic_std: float | None = None
    """The fitted GP's own standard deviation of the reported robust statistic: surrogate uncertainty."""
    recovery_events: tuple[dict[str, Any], ...] = ()


class _Plan:
    """The options of one robust-surrogate solve, resolved to concrete values."""

    def __init__(self, options: Mapping[str, Any]):
        self.n_initial = int(options.get("n_initial", 0))
        self.pool_size = int(options.get("pool_size", 0))
        self.xi_samples = int(options.get("xi_samples", DEFAULT_XI_SAMPLES))
        self.adversarial_samples = int(options.get("adversarial_samples", DEFAULT_ADVERSARIAL_SAMPLES))
        self.validation_samples = int(options.get("validation_samples", DEFAULT_VALIDATION_SAMPLES))
        self.confidence = float(options.get("confidence", DEFAULT_CONFIDENCE))
        self.beta = float(options.get("beta", DEFAULT_BETA))
        self.kernel = str(options.get("kernel", "rbf"))
        self.restarts = int(options.get("restarts", 3))
        self.policy = str(options.get("recovery_policy", "regularized-gp"))
        self.unbounded = int(options.get("max_evaluations_if_unbounded", DEFAULT_UNBOUNDED_EVALUATIONS))


class RobustSurrogateSolver:
    """GP-driven robust and CVaR optimization over design and uncertainty jointly.

    ``solve`` takes an :class:`~orbitopt.optimization.UncertainProblem` whose
    objective is scored by ``expectation``, ``worst_case`` or ``cvar`` (anything
    else, including a plain deterministic problem, is refused) and returns a
    :class:`RobustSurrogateResult`. ``seed`` drives the initial design, the node
    sets, the candidate pool and every refit, so two runs with one seed and no
    wall-clock limit reproduce exactly.
    """

    CAPABILITY = SolverCapability(
        solver_id="orbitopt.robust-surrogate", backend="scipy", max_form=Form.SMOOTH, convergence="none",
        requires_uncertainty=True, supports_constraints=True, supports_equality=True, needs_finite_bounds=True,
        options={"n_initial": OptionSpec(int, 0, 4096, default=0),
                 "pool_size": OptionSpec(int, 0, 1000000, default=0),
                 "xi_samples": OptionSpec(int, 8, 2048, default=DEFAULT_XI_SAMPLES),
                 "adversarial_samples": OptionSpec(int, 8, 4096, default=DEFAULT_ADVERSARIAL_SAMPLES),
                 "validation_samples": OptionSpec(int, 32, 4096, default=DEFAULT_VALIDATION_SAMPLES),
                 "confidence": OptionSpec(float, 0.5, 0.999, default=DEFAULT_CONFIDENCE),
                 "beta": OptionSpec(float, 0.0, 50.0, default=DEFAULT_BETA),
                 "kernel": OptionSpec(str, choices=("rbf", "matern32"), default="rbf"),
                 "restarts": OptionSpec(int, 1, 20, default=3),
                 "recovery_policy": OptionSpec(str, choices=("regularized-gp", "raise"), default="regularized-gp"),
                 "max_evaluations_if_unbounded": OptionSpec(int, 8, 1000000,
                                                            default=DEFAULT_UNBOUNDED_EVALUATIONS)})

    UNCERTAINTY = UncertaintyCapability("orbitopt.robust-surrogate",
                                        classes=(UncertaintyClass.EXPECTATION, UncertaintyClass.WORST_CASE,
                                                 UncertaintyClass.CVAR))
    """What this backend implements under uncertainty: the mean, the worst case, and the tail average."""

    @property
    def capability(self) -> SolverCapability:
        """The declared capability, with availability probed now."""
        return replace(self.CAPABILITY, unavailable_reason=backend_missing(self.CAPABILITY.backend))

    def uncertainty_rejection(self, wrapper: UncertainProblem) -> str | None:
        """Why this solver cannot carry ``wrapper``'s uncertainty section; ``None`` when it can.

        The objective has to be scored by one of the three operators this solver
        implements: ``mean_variance`` is SAA's trade-off, ``chance`` belongs on a
        constraint, and ``dro_expectation`` ranges over a set of laws this
        exact-law-and-set solver cannot range over. A ``worst_case`` objective
        needs its set to exist; a mean or tail average needs a law on every axis,
        because there is nothing to average over otherwise. Constraints are
        averaged as expectations, so an explicit other operator on one is refused
        by name rather than quietly reinterpreted.
        """
        model = wrapper.uncertainty
        scored = {o.name: o.operator for o in model.objective_operators}
        objective = wrapper.problem.objectives[0]
        operator = scored.get(objective.name) if isinstance(objective.name, str) else None
        if operator in ("mean_variance", "chance"):
            return (f"{self.CAPABILITY.solver_id} optimises expectation, worst case and CVaR, and {objective.name!r}"
                    f" is scored by {operator!r}")
        if operator == "dro_expectation":
            return (f"{self.CAPABILITY.solver_id} takes exact laws and exact sets only, and {objective.name!r} is "
                    "scored by 'dro_expectation' over a set of laws")
        if operator is None or operator == "identity":
            return (f"{self.CAPABILITY.solver_id} needs its objective scored by expectation, worst_case or cvar, "
                    f"and {objective.name!r} is scored by {'nothing' if operator is None else repr(operator)}")
        if operator == "worst_case":
            named = model.set_named(next(o.set for o in model.objective_operators if o.name == objective.name))
            if named is None:
                return f"{self.CAPABILITY.solver_id} needs the set a 'worst_case' objective ranges over to exist"
        if operator in ("expectation", "cvar"):
            lawless = sorted(item.name for item in model.parameters if item.distribution is None)
            if lawless:
                return (f"{self.CAPABILITY.solver_id} averages {operator!r} over a law, and uncertain parameter"
                        f"{'s' if len(lawless) > 1 else ''} {', '.join(repr(n) for n in lawless)} carr{'y' if len(lawless) > 1 else 'ies'} no law")
        if model.ambiguity_sets:
            return (f"{self.CAPABILITY.solver_id} takes exact laws and exact sets only, and the model declares "
                    f"{len(model.ambiguity_sets)} ambiguity set(s)")
        for item in model.constraint_operators:
            if item.operator != "expectation":
                return (f"{self.CAPABILITY.solver_id} averages every constraint as an expectation, and constraint "
                        f"{item.name!r} is scored by {item.operator!r}")
        return self.UNCERTAINTY.rejection(classify_uncertainty(wrapper))

    def solve(self, problem: OptimizationProblem | UncertainProblem, *, budget: Budget | None = None,
              seed: int = 0, x0: Mapping[str, float] | None = None, options: Mapping[str, Any] | None = None,
              tools: Mapping[str, Callable[..., Any]] | None = None,
              max_backend_iterations: int | None = None) -> RobustSurrogateResult:
        """Solve ``problem`` robustly against its uncertainty section, on a GP surrogate of the joint space.

        The options are this solver's ``CAPABILITY.options``. ``max_backend_iterations``
        bounds nothing here and is ignored: the loop spends one evaluation per
        step and stops on the budget.
        """
        started = time.perf_counter()
        wrapper = problem if isinstance(problem, UncertainProblem) else None
        if wrapper is not None:
            errors = validate_uncertain_problem(wrapper)
            if errors:
                raise InvalidProblemError(errors)
        inner = wrapper.problem if wrapper is not None else problem
        require_valid(inner)
        budget = inner.budget if budget is None else budget
        options = dict(options or {})
        capability = self.capability
        require_valid_options(capability, options, max_backend_iterations)
        axes = 0 if wrapper is None else len(wrapper.uncertainty.parameters)
        structure = classify(inner)
        refusal = (capability.unavailable_reason or capability.uncertainty_rejection(axes)
                   or capability.rejection(structure)
                   or (self.uncertainty_rejection(wrapper) if wrapper is not None else None))
        if refusal is not None:
            return _refused(inner, capability, structure, budget, seed, options, started, refusal)
        try:
            run = _Run(inner, wrapper, capability, structure, budget, int(seed), options, _Plan(options), x0, tools,
                       started)
        except Exception as exc:  # noqa: BLE001 - a law or unit this solver cannot use is an honest ERROR result
            return _refused(inner, capability, structure, budget, seed, options, started,
                            f"{type(exc).__name__}: {exc}")
        return run.run()

    def to_dict(self) -> dict:
        """The solver's identity and option defaults, JSON-safe, for a registry report."""
        return {"solver_id": self.CAPABILITY.solver_id, "backend": self.CAPABILITY.backend,
                "uncertainty_classes": [c.value for c in self.UNCERTAINTY.classes],
                "options": {name: spec.default for name, spec in self.CAPABILITY.options.items()}}


class _Run:
    """One robust-surrogate solve: the joint-space machinery and the budgeted loop around it."""

    def __init__(self, inner, wrapper, capability, structure, budget, seed, options, plan, x0, tools, started):
        import numpy as np
        from scipy.stats import qmc

        self.inner, self.wrapper, self.capability, self.structure = inner, wrapper, capability, structure
        self.budget, self.seed, self.options, self.plan, self.x0, self.tools, self.started = (budget, seed, options,
                                                                                              plan, x0, tools, started)
        self.space = Space.of(inner)
        self.dx = len(self.space.variables)
        self.objective = inner.objectives[0]
        self.sign = -1.0 if self.objective.sense == "maximize" else 1.0
        self.operators = {o.name: o for o in wrapper.uncertainty.objective_operators}
        self.operator: Operator = self.operators[self.objective.name]
        self.uncertainty_set = (wrapper.uncertainty.set_named(self.operator.set)
                                if self.operator.set is not None else None)
        self.parameters = {p.name: p for p in inner.parameters}
        self.parameter_units = {p.name: p.unit for p in inner.parameters}
        self.xi_names = list(wrapper.xi_names)
        self.all_laws = all(p.distribution is not None for p in wrapper.uncertainty.parameters)
        self.sampler = _Sampler(wrapper, inner) if self.all_laws else None
        self.scales = [parse_unit(v.unit).scale for v in self.space.variables] + \
            [parse_unit(self.parameter_units[n]).scale for n in self.xi_names]
        self.window = self._joint_window()
        self.counter = _Counter(budget, started)
        self.cap = budget.max_evaluations if budget.max_evaluations is not None else plan.unbounded
        self.points: list[dict[str, Any]] = []
        self.seen: set[tuple[float, ...]] = set()
        self.events: list[dict[str, Any]] = []
        self.iterations = 0
        self.stop: Termination | None = None
        self.fit = None
        self.qmc = qmc
        self.np = np

    # ---------------------------------------------------------------- the joint space

    def _joint_window(self):
        """The box the surrogate lives in: design bounds and, per xi axis, the law's support joined with its sets."""
        from orbitopt.science.surrogates import DesignWindow

        names, lows, highs, units = [], [], [], []
        for v in self.space.variables:
            scale = parse_unit(v.unit).scale
            names.append(v.name)
            lows.append(float(v.lower) * scale)
            highs.append(float(v.upper) * scale)
            units.append(v.unit)
        for name in self.xi_names:
            low, high = self._xi_bounds(name)
            scale = parse_unit(self.parameter_units[name]).scale
            names.append(name)
            lows.append(low * scale)
            highs.append(high * scale)
            units.append(self.parameter_units[name])
        for i, (low, high) in enumerate(zip(lows, highs)):
            if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
                if i < self.dx:
                    mid = 0.5 * (self.space.lower[i] + self.space.upper[i]) * self.scales[i]
                else:
                    mid = float(self.parameters[self.xi_names[i - self.dx]].value) * self.scales[i]
                lows[i], highs[i] = mid - 1.0, mid + 1.0
        return DesignWindow(model_id=f"robust-{self.wrapper.digest()[:16]}", names=tuple(names),
                            lower_si=tuple(lows), upper_si=tuple(highs), unit=tuple(units),
                            integer=tuple(False for _ in names))

    def _xi_bounds(self, name: str) -> tuple[float, float]:
        """Declared-unit bounds for one xi axis: the law's effective support joined with every set covering it."""
        law = next(i.distribution for i in self.wrapper.uncertainty.parameters if i.name == name)
        nominal = float(self.parameters[name].value)
        low = high = None
        if law is not None:
            if law.kind in ("uniform", "truncated-normal"):
                low, high = float(law.lower), float(law.upper)
            elif law.kind == "normal":
                low, high = float(law.mean) - 4.0 * float(law.sd), float(law.mean) + 4.0 * float(law.sd)
            elif law.kind == "lognormal":
                low = float(law.median) * math.exp(-4.0 * float(law.sigma_log))
                high = float(law.median) * math.exp(4.0 * float(law.sigma_log))
            elif law.kind == "exponential":
                low, high = 0.0, 10.0 / float(law.rate)
            elif law.kind == "empirical":
                low, high = min(float(v) for v in law.samples), max(float(v) for v in law.samples)
        for item in self.wrapper.uncertainty.sets:
            if name not in item.names:
                continue
            i = item.names.index(name)
            if item.kind == "interval":
                lo, hi = float(item.lower[i]), float(item.upper[i])
            else:
                center = float(item.center[i]) if item.center is not None else nominal
                # Absent weights mean one declared unit of the axis, and bounds here are declared.
                weight = 1.0 if item.weights is None else float(item.weights[i])
                lo, hi = center - float(item.radius) * weight, center + float(item.radius) * weight
            low = lo if low is None else min(low, lo)
            high = hi if high is None else max(high, hi)
        if low is None:
            spread = max(abs(nominal) * 0.1, 1.0)
            low, high = nominal - spread, nominal + spread
        return low, high

    def _x_si(self, points: Sequence[dict]) -> "np.ndarray":
        """Design rows of observations, in SI."""
        return self.np.array([q["z"][:self.dx] for q in points], dtype=float)

    def joint_rows(self, x_si, nodes_declared) -> "np.ndarray":
        """Joint SI rows: every design row against every declared-unit node, ``x`` varying slowest."""
        np = self.np
        p, m = x_si.shape[0], nodes_declared.shape[0]
        out = np.empty((p * m, self.window.dimension))
        out[:, :self.dx] = np.repeat(x_si, m, axis=0)
        out[:, self.dx:] = np.tile(np.asarray(nodes_declared, dtype=float)
                                   * np.asarray(self.scales[self.dx:]), (p, 1))
        return out

    # ------------------------------------------------------------------ observations

    def observe(self, x: Mapping[str, float], xi: Mapping[str, float]) -> bool:
        """One charged true evaluation of the IR at declared-unit ``x`` and ``xi``; whether it produced a row."""
        np = self.np
        self.counter.spend(1)
        variant = self.inner
        if xi:
            values = [float(xi[p]) for p in self.xi_names]
            variant = replace(self.inner, parameters=_with_values(self.inner.parameters, self.xi_names, values))
        try:
            ev = variant.evaluate(dict(x), self.tools)
        except EvaluationError as exc:
            self.counter.failures += 1
            self.counter.last_failure = str(exc)
            return False
        objective = float(ev.objectives[self.objective.name])
        x_declared = {v.name: float(x[v.name]) for v in self.space.variables}
        point = {"x": x_declared, "xi": {n: float(xi[n]) for n in self.xi_names if n in xi},
                 "objective": objective,
                 "residuals": {c.name: float(ev.residuals[c.name]) for c in self.inner.constraints},
                 "y": self.sign * objective}
        point["z"] = np.array([x_declared[v.name] * s for v, s in zip(self.space.variables, self.scales)]
                              + [point["xi"].get(n, float(self.parameters[n].value)) * self.scales[self.dx + i]
                                 for i, n in enumerate(self.xi_names)], dtype=float)
        self.seen.add(tuple(round(x_declared[v.name], 9) for v in self.space.variables))
        self.points.append(point)
        return True

    def dataset(self, values=None, name=None):
        """The surrogate dataset of every row so far, or of one constraint's residuals when given."""
        from orbitopt.science.surrogates import DatasetSource, SurrogateDataset

        np = self.np
        x_si = np.array([p["z"] for p in self.points], dtype=float)
        y = (np.asarray(values, dtype=float) if values is not None
             else np.array([p["y"] for p in self.points], dtype=float))
        return SurrogateDataset(window=self.window, x_si=x_si, y=y, indices=tuple(range(y.size)),
                                source=DatasetSource(model_id=self.window.model_id, fidelity="solve",
                                                     output=name or self.objective.name, sampler="latin-hypercube",
                                                     seed=self.seed, evaluations=y.size, wall_time_s=0.0,
                                                     compute_kind="function_evaluations",
                                                     compute_magnitude=float(y.size)))

    # --------------------------------------------------------------------- node sets

    def nodes(self) -> "np.ndarray":
        """Declared-unit xi rows the acquisition scores over: set points, or law draws."""
        if self.uncertainty_set is not None:
            return _set_points(self.uncertainty_set, self.parameters, self.plan.adversarial_samples,
                               self.seed + 73, self.xi_names)
        return self.sampler.values(self.sampler.cube(self.seed + 7717, self.plan.xi_samples, "latin-hypercube",
                                                     False))

    # ----------------------------------------------------------------- acquisitions

    def estimate(self, x_si, nodes) -> "np.ndarray":
        """Each design row's posterior estimate of its own robust statistic, in minimisation sense.

        The worst case is the highest upper confidence bound over the set, the
        bound the acquisition ranks designs by, so a design the model has not
        seen across the set cannot read as defended.
        """
        np = self.np
        m = nodes.shape[0]
        prediction = self.fit.predict_si(self.joint_rows(x_si, nodes))
        if self.operator.operator == "worst_case":
            return (prediction.mean + self.plan.beta * prediction.latent_std).reshape(-1, m).max(axis=1)
        means = prediction.mean.reshape(-1, m)
        if self.operator.operator == "cvar":
            keep = max(1, math.ceil((1.0 - float(self.operator.alpha)) * m))
            return np.sort(means, axis=1)[:, -keep:].mean(axis=1)
        return means.mean(axis=1)

    def cvar_draws(self, x_si, nodes) -> tuple:
        """Posterior mean and spread of the empirical CVaR per design row, over ``POSTERIOR_DRAWS`` joint draws."""
        np = self.np
        rng = np.random.default_rng(self.seed + 17 * (len(self.points) + 1))
        m = nodes.shape[0]
        rows_si = self.joint_rows(x_si, nodes)
        means = self.fit.predict_si(rows_si).mean.reshape(-1, m)
        keep = max(1, math.ceil((1.0 - float(self.operator.alpha)) * m))
        posterior_mean, spread = [], []
        for i in range(x_si.shape[0]):
            block = rows_si[i * m:(i + 1) * m]
            cov = self.fit.posterior_covariance_si(block)
            cov = 0.5 * (cov + cov.T)
            cov = cov + np.eye(m) * (1e-10 * max(float(np.max(np.diag(cov))), 1.0))
            try:
                root = np.linalg.cholesky(cov)
            except np.linalg.LinAlgError:
                root = np.zeros((m, m))
            draws = means[i][:, None] + root @ rng.standard_normal((m, POSTERIOR_DRAWS))
            tails = np.sort(draws, axis=0)[-keep:, :].mean(axis=0)
            posterior_mean.append(float(np.mean(tails)))
            spread.append(float(np.std(tails, ddof=1)) if tails.size > 1 else 0.0)
        return np.asarray(posterior_mean), np.asarray(spread)

    def scores(self, x_si, nodes) -> "np.ndarray":
        """One score per design row, lower preferred: the class acquisition, penalised for infeasibility."""
        from orbitopt.science.acquisition import acquisition as ei

        np = self.np
        m = nodes.shape[0]
        rows_si = self.joint_rows(x_si, nodes)
        if self.operator.operator == "worst_case":
            prediction = self.fit.predict_si(rows_si)
            pessimistic = prediction.mean.reshape(-1, m) + self.plan.beta * prediction.latent_std.reshape(-1, m)
            score = pessimistic.max(axis=1)
        elif self.operator.operator == "cvar":
            posterior_mean, spread = self.cvar_draws(x_si, nodes)
            score = posterior_mean - self.plan.beta * spread
        else:
            means = self.fit.predict_si(rows_si).mean.reshape(-1, m)
            variance = np.array([self.fit.posterior_mean_variance_si(rows_si[i * m:(i + 1) * m]).variance
                                 for i in range(x_si.shape[0])])
            best = float(np.min(self.estimate(self._x_si(self.points), nodes))) if self.points else math.inf
            score = -np.asarray(ei("ei", means.mean(axis=1), np.sqrt(np.clip(variance, 0.0, None)), best=best))
        if self.inner.constraints:
            feasibility = self._feasibility(x_si, nodes)
            if feasibility is not None:
                worst = feasibility.reshape(-1, m).min(axis=1)
                span = float(np.max(score) - np.min(score)) or 1.0
                score = score + (1.0 - worst) * span * 4.0
        return score

    def _feasibility(self, x_si, nodes):
        """Feasibility probability per joint row, from one residual GP per constraint; ``None`` when none can fit.

        A residual surrogate that refuses to factor abstains on that constraint,
        as E15-05 does, rather than stalling the loop: the final feasibility
        verdict comes from validated residuals, not from this penalty.
        """
        import numpy as np
        from orbitopt.science.acquisition import constraint_feasibility
        from orbitopt.science.surrogates import GaussianProcess

        tol = self.inner.verification.constraint_tol
        design = np.array([p["z"] for p in self.points], dtype=float)
        out = np.ones((x_si.shape[0] * nodes.shape[0],))
        any_fit = False
        for c in self.inner.constraints:
            target = np.array([p["residuals"][c.name] for p in self.points], dtype=float)
            try:
                con_fit, _ = _fit_or_none(self.dataset(values=target.tolist(), name=c.name), self.plan, self.seed)
                if con_fit is None:
                    continue
                pred = con_fit.predict_si(self.joint_rows(x_si, nodes))
                out = out * constraint_feasibility(pred.mean, pred.std, float(c.allowance(tol)),
                                                  equality=c.sense == "==")
                any_fit = True
            except Exception:  # noqa: BLE001 - an abstaining constraint is worse than a missing one only at the end
                continue
        return out if any_fit else None

    # ------------------------------------------------------------------------ the loop

    def initial_design(self) -> str | None:
        """The joint Latin hypercube plus ``x0`` at nominal xi; a refusal reason when the start is unusable."""
        np, qmc, plan = self.np, self.qmc, self.plan
        if self.cap < MIN_INITIAL + plan.validation_samples + 1:
            return (f"the budget of {self.cap} evaluations leaves no room for a {MIN_INITIAL}-point design, "
                    f"{plan.validation_samples} validation rows and an acquisition step")
        initial = plan.n_initial or (2 * self.window.dimension + 1)
        initial = max(MIN_INITIAL, min(initial, self.cap - plan.validation_samples - 1))
        lower = np.asarray(self.window.lower_si, dtype=float)
        upper = np.asarray(self.window.upper_si, dtype=float)
        try:
            for cube in np.atleast_2d(qmc.LatinHypercube(d=self.window.dimension, seed=self.seed).random(initial)):
                joint = lower + np.clip(cube, 0.0, 1.0) * (upper - lower)
                x = {v.name: float(joint[i]) / self.scales[i] for i, v in enumerate(self.space.variables)}
                xi = {n: float(joint[self.dx + i]) / self.scales[self.dx + i] for i, n in enumerate(self.xi_names)}
                self.observe(x, xi)
            if self.x0:
                self.observe({v.name: float(self.x0[v.name]) for v in self.space.variables if v.name in self.x0}, {})
        except BudgetExhausted as exc:
            self.stop = exc.termination
        if len(self.points) < MIN_INITIAL:
            return (f"the initial design produced no usable evaluation"
                    + (f"; the last failure: {self.counter.last_failure}" if self.counter.last_failure else ""))
        return None

    def _room_to_validate(self) -> bool:
        """Whether the wall-clock budget can still carry the validation rows, at the run's own evaluation pace."""
        deadline = self.counter.deadline
        if deadline is None or self.counter.count < 1:
            return True
        per_eval = (time.perf_counter() - self.started) / self.counter.count
        return time.perf_counter() + per_eval * (self.plan.validation_samples + 2) < deadline

    def loop(self) -> str | None:
        """One joint point per step until only the validation reserve and one step's margin are left."""
        from orbitopt.science.surrogates import fit_with_recovery

        np, plan = self.np, self.plan
        while self.counter.count + plan.validation_samples + 1 <= self.cap:
            if not self._room_to_validate():
                self.stop = Termination.TIMEOUT
                return None
            try:
                self.fit, event = fit_with_recovery(self.dataset(), kernel=plan.kernel, restarts=plan.restarts,
                                                    seed=self.seed, stage=f"acquisition-{self.iterations}",
                                                    policy=plan.policy)
            except Exception as exc:  # noqa: BLE001 - a refused fit under "raise" is an honest ERROR result
                return f"the surrogate refused to fit: {type(exc).__name__}: {exc}"
            if event is not None:
                self.events.append(event.to_dict())
            if self.stop is not None:
                return None
            pool = plan.pool_size or max(256, 64 * self.window.dimension)
            cube = np.atleast_2d(self.qmc.LatinHypercube(d=self.dx, seed=self.seed + 1000 * (self.iterations + 1))
                                  .random(pool))
            lo = np.asarray(self.space.lower, dtype=float)
            hi = np.asarray(self.space.upper, dtype=float)
            pool_declared = np.clip(cube, 0.0, 1.0) * (hi - lo) + lo
            pool_si = pool_declared * np.asarray(self.scales[:self.dx])
            nodes = self.nodes()
            score = self.scores(pool_si, nodes)
            for i, row in enumerate(pool_declared):
                if tuple(round(float(row[j]), 9) for j in range(self.dx)) in self.seen:
                    score[i] = math.inf
            if not np.any(score < math.inf):
                break
            x_declared = pool_declared[int(np.argmin(score))]
            x = {v.name: float(x_declared[i]) for i, v in enumerate(self.space.variables)}
            try:
                self.observe(x, self._pick_xi(x_declared, nodes))
            except BudgetExhausted as exc:
                self.stop = exc.termination
                return None
            self.iterations += 1
        return None

    def _pick_xi(self, x_declared, nodes) -> dict[str, float]:
        """The xi the selected design is evaluated at: the set node where its upper bound peaks, or a fresh draw.

        The worst-case score ranked the design by that bound, so evaluating
        there is what shrinks it.
        """
        np = self.np
        x_si = np.array([float(x_declared[i]) * self.scales[i] for i in range(self.dx)], dtype=float)[None, :]
        if self.uncertainty_set is not None:
            prediction = self.fit.predict_si(self.joint_rows(x_si, nodes))
            row = nodes[int(np.argmax(prediction.mean + self.plan.beta * prediction.latent_std))]
        else:
            row = self.sampler.values(self.sampler.cube(self.seed + 991 * (self.iterations + 1), 1,
                                                        "latin-hypercube", False))[0]
        return {n: float(row[i]) for i, n in enumerate(self.xi_names)}

    # ----------------------------------------------------------------- validation

    def validate(self, x: Mapping[str, float]) -> tuple[list[float], dict[str, float], int] | None:
        """The reported point on independent rows: declared-unit objective values, mean residuals, rows spent."""
        np = self.np
        n = self.plan.validation_samples
        if self.counter.max_evaluations is not None:
            n = min(n, self.counter.max_evaluations - self.counter.count)
        if self.counter.deadline is not None and self.counter.count > 0:
            per_eval = (time.perf_counter() - self.started) / self.counter.count
            n = min(n, int((self.counter.deadline - time.perf_counter()) / per_eval) - 2)
        floor = MIN_VALIDATION_ROWS if self.stop is None else 4
        if n < floor:
            return None
        residuals = {c.name: [] for c in self.inner.constraints}
        values = []
        if self.sampler is not None:
            cube = self.sampler.cube(self.seed + 40962, n, "latin-hypercube", False)
            rows = self.sampler.values(cube)
        else:
            rows = _set_points(self.uncertainty_set, self.parameters, n, self.seed + 991, self.xi_names)
        for row in rows:
            xi = {n_: float(row[i]) for i, n_ in enumerate(self.xi_names)}
            try:
                ok = self.observe(dict(x), xi)
            except BudgetExhausted as exc:
                self.stop = exc.termination
                break
            if not ok:
                continue
            point = self.points[-1]
            values.append(point["objective"])
            for name in residuals:
                residuals[name].append(point["residuals"][name])
        if not values or len(values) < floor:
            return None
        return values, {name: float(np.mean(rs)) for name, rs in residuals.items()}, len(values)

    def _satisfied(self, rows: Sequence[Mapping[str, float]]) -> bool:
        """Whether the mean of each constraint's residual over ``rows`` is within its allowance."""
        tol = self.inner.verification.constraint_tol
        for c in self.inner.constraints:
            mean = sum(row[c.name] for row in rows) / len(rows)
            if not (abs(mean) if c.sense == "==" else mean) <= c.allowance(tol):
                return False
        return True

    # -------------------------------------------------------------------- reporting

    def epistemic(self, x: Mapping[str, float], nodes) -> float | None:
        """The fitted GP's own spread of the reported robust statistic at ``x``."""
        np = self.np
        base = np.array([float(x[v.name]) * s for v, s in zip(self.space.variables, self.scales)],
                        dtype=float)[None, :]
        try:
            if self.operator.operator == "expectation":
                variance = self.fit.posterior_mean_variance_si(self.joint_rows(base, nodes)).variance
                return float(math.sqrt(max(float(variance), 0.0)))
            if self.operator.operator == "cvar":
                _, spread = self.cvar_draws(base, nodes)
                return float(spread[0])
            rows = self.joint_rows(base, nodes)
            means = self.fit.predict_si(rows).mean
            return float(self.fit.predict_si(rows[int(np.argmax(means))][None, :]).latent_std[0])
        except Exception:  # noqa: BLE001 - an unusable posterior says so as a missing std, not a crash
            return None

    def run(self) -> RobustSurrogateResult:
        """The whole solve: design, loop, refit, report, validate; the result tells how it ended."""
        from orbitopt.science.surrogates import fit_with_recovery

        np = self.np
        plan = self.plan
        problem = self.initial_design()
        if problem is None:
            problem = self.loop()
            event = None
            if problem is None:
                try:
                    refit, event = fit_with_recovery(self.dataset(), kernel=plan.kernel, restarts=plan.restarts,
                                                     seed=self.seed, stage="report", policy=plan.policy)
                except Exception as exc:  # noqa: BLE001 - no reportable fit is an honest ERROR result
                    problem = f"the surrogate refused to fit: {type(exc).__name__}: {exc}"
                if event is not None:
                    self.events.append(event.to_dict())
                # Keep the better-marginal-likelihood of the last loop fit and this refit: a fresh
                # optimization over one more row can land in a worse basin than the one that steered
                # the run, and the reported point must not be chosen on that weaker posterior.
                if problem is None and (self.fit is None
                                        or refit.log_marginal_likelihood >= self.fit.log_marginal_likelihood):
                    self.fit = refit
        if problem is not None or self.fit is None or not self.points:
            return _refused(self.inner, self.capability, self.structure, self.budget, self.seed, self.options,
                            self.started, problem or "no evaluated point to report",
                            evaluations=self.counter.count, recovery_events=self.events)
        nodes = self.nodes()
        designs: dict[tuple[float, ...], dict] = {}
        residuals_at: dict[tuple[float, ...], list[dict[str, float]]] = {}
        for point in self.points:
            key = tuple(round(point["x"][v.name], 9) for v in self.space.variables)
            residuals_at.setdefault(key, []).append(point["residuals"])
            best_so_far = designs.get(key)
            if best_so_far is None or point["y"] < best_so_far["y"]:
                designs[key] = point
        # The report is chosen among designs whose evaluations satisfy the averaged constraints; only when none
        # does is every design a candidate, and validation then reports the run INFEASIBLE.
        keys = [k for k in designs if self._satisfied(residuals_at[k])] or list(designs)
        x_si = np.array([[designs[k]["x"][v.name] * s for v, s in zip(self.space.variables, self.scales)]
                         for k in keys])
        estimate = self.estimate(x_si, nodes)
        reported = designs[keys[int(np.argmin(estimate))]]
        x = reported["x"]

        validated = self.validate(x)
        if validated is None:
            return _refused(self.inner, self.capability, self.structure, self.budget, self.seed, self.options,
                            self.started, "the reported point could not be validated on independent rows",
                            evaluations=self.counter.count, recovery_events=self.events)
        values, residuals, rows = validated
        alpha = float(self.operator.alpha) if self.operator.operator == "cvar" else DEFAULT_CVAR_ALPHA
        expected = float(np.mean(values)) if self.sampler is not None else None
        worst = float(np.max(values)) if self.uncertainty_set is not None else None
        keep = max(1, math.ceil((1.0 - alpha) * len(values)))
        cvar = float(np.mean(np.sort(values)[-keep:]))
        expected_interval = (_mean_interval(values, plan.confidence) if expected is not None else None)
        worst_interval = (_block_interval(values, None, plan.confidence) if worst is not None else None)
        cvar_interval = _block_interval(values, 1.0 - alpha, plan.confidence)
        aleatoric = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        epistemic = self.epistemic(x, nodes)

        feasible = self._satisfied([residuals])
        primary = {"expectation": expected, "worst_case": worst, "cvar": cvar}[self.operator.operator]
        if primary is None:
            primary = expected if expected is not None else worst
        statistic = {"expectation": "expected", "worst_case": "worst-case", "cvar": f"CVaR at {alpha:g}"}[
            self.operator.operator]
        message = (f"optimised {statistic!r} on {len(self.points)} joint rows over x and xi "
                   f"({', '.join(self.xi_names)}), validated on {rows} independent rows; aleatoric std "
                   f"{aleatoric:g}, epistemic std {'unknown' if epistemic is None else format(epistemic, 'g')}")
        evidence = Evidence(kind="robust-surrogate", summary=f"GP over x and xi, {self.operator.operator} operator",
                            data={"operator": self.operator.operator, "surrogate_points": len(self.points),
                                  "iterations": self.iterations, "validated_rows": rows,
                                  "aleatoric_std": aleatoric, "epistemic_std": epistemic,
                                  "recovery_events": len(self.events), "kernel": plan.kernel,
                                  "beta": plan.beta, "xi_samples": plan.xi_samples,
                                  "adversarial_samples": plan.adversarial_samples,
                                  "validation_samples": rows},
                            producer=self.capability.solver_id, problem_digest=self.inner.digest())
        return RobustSurrogateResult(problem_digest=self.inner.digest(), solver_id=self.capability.solver_id,
                                     solver_converged=False,
                                     termination=(Termination.INFEASIBLE if not feasible
                                                  else self.stop or Termination.MAX_EVALUATIONS),
                                     constraints_satisfied=feasible, x=dict(x),
                                     objective_values={self.objective.name: float(primary)},
                                     constraint_residuals={k: v for k, v in residuals.items()},
                                     evaluations=self.counter.count, iterations=self.iterations,
                                     wall_time_s=time.perf_counter() - self.started, message=message,
                                     evidence=(evidence,), objective=self.objective.name,
                                     xi=tuple(self.xi_names), uncertainty_class=self.operator.operator,
                                     kernel=plan.kernel, confidence_level=plan.confidence,
                                     surrogate_points=len(self.points), expected_objective=expected,
                                     expected_objective_interval=expected_interval, worst_case_objective=worst,
                                     worst_case_interval=worst_interval, cvar_objective=cvar,
                                     cvar_objective_interval=cvar_interval, cvar_alpha=alpha,
                                     aleatoric_std=aleatoric, epistemic_std=epistemic,
                                     recovery_events=tuple(self.events))


def _refused(inner: OptimizationProblem, capability: SolverCapability, structure: ProblemStructure,
             budget: Budget, seed: int, options: Mapping[str, Any], started: float, reason: str,
             termination: Termination = Termination.ERROR, evaluations: int = 0,
             recovery_events: Sequence = ()) -> RobustSurrogateResult:
    """An honest result for a run that produced no usable point."""
    return RobustSurrogateResult(problem_digest=inner.digest(), solver_id=capability.solver_id,
                                 solver_converged=False, termination=termination, constraints_satisfied=False, x={},
                                 objective_values={}, constraint_residuals={}, evaluations=evaluations,
                                 iterations=None, wall_time_s=time.perf_counter() - started, message=reason,
                                 objective=inner.objectives[0].name,
                                 confidence_level=float(options.get("confidence", DEFAULT_CONFIDENCE)),
                                 recovery_events=tuple(recovery_events))


def _fit_or_none(dataset, plan, seed):
    """The recovery-wrapped fit, or the failure as an event pair the caller can record; errors propagate."""
    from orbitopt.science.surrogates import fit_with_recovery

    return fit_with_recovery(dataset, kernel=plan.kernel, restarts=plan.restarts, seed=seed, stage="constraint",
                             policy=plan.policy)


def _mean_interval(values: Sequence[float], confidence: float) -> tuple[float, float]:
    """A Student-t interval on the mean of independent validation rows, as SAA validates its estimate."""
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return (mean, mean)
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    margin = _t_multiplier(n - 1, confidence) * sd / math.sqrt(n)
    return (mean - margin, mean + margin)


def _block_interval(values: Sequence[float], tail_fraction: float | None, confidence: float) -> "tuple[float, float]":
    """A block interval for a tail statistic: the Student-t spread of per-block statistics about the full one.

    ``tail_fraction`` of ``None`` asks for the block maximum (the worst-case
    band), ``1.0`` for the block mean (the mean band), and ``f`` in (0, 1) for
    the mean of the worst ``f`` share of each block (the CVaR band). The
    statistic is consistent with the full-sample one as the blocks grow; the
    interval is honest about the spread it can see, not about the bias a max of
    blocks carries below a max of rows.
    """
    np = __import__("numpy")
    arr = np.asarray(values, dtype=float)
    n = arr.size
    if n < 4:
        return (float(np.min(arr)), float(np.max(arr)))
    tail = 1 if tail_fraction is None else max(1, math.ceil(tail_fraction * n))
    blocks = max(2, min(8, n // max(2 * tail, 4)))
    size = n // blocks
    stats = []
    for i in range(blocks):
        block = arr[i * size:(i + 1) * size if i < blocks - 1 else n]
        if block.size == 0:
            continue
        k = block.size if tail_fraction is None else max(1, math.ceil(tail_fraction * block.size))
        stats.append(float(np.max(block)) if tail_fraction is None
                     else float(np.mean(np.sort(block)[-k:])))
    center = (float(np.max(arr)) if tail_fraction is None
              else float(np.mean(np.sort(arr)[-tail:])) if tail_fraction < 1.0 else float(np.mean(arr)))
    if len(stats) < 2:
        return (center, center)
    mean = float(np.mean(stats))
    sd = float(np.std(stats, ddof=1))
    margin = _t_multiplier(len(stats) - 1, confidence) * sd / math.sqrt(len(stats))
    return (center - margin, center + margin)


def _set_points(item: UncertaintySet, parameters: Mapping[str, Any], n: int, seed: int,
                xi_names: Sequence[str]) -> "Any":
    """``n`` declared-unit xi rows inside one uncertainty set, in ``xi_names`` order.

    Interval corners come first, then interior fills; ellipsoid points are drawn
    uniformly on the set (l2 sphere, or the per-axis box for an l-inf norm).
    Norm-budget points are Bertsimas-Sim-like: up to ``gamma`` axes at weighted
    fractions of the budget. Axes the set does not name sit at their nominal
    value.
    """
    import numpy as np

    dims = len(item.names)
    rng = np.random.default_rng(seed)
    rows: list[list[float]] = []
    if item.kind == "interval":
        corners = list(itertools.product(*[(float(item.lower[i]), float(item.upper[i])) for i in range(dims)]))
        rows = [list(corners[i % len(corners)]) for i in range(min(n, len(corners)))]
        while len(rows) < n:
            rows.append([float(item.lower[i]) + float(rng.random()) * (float(item.upper[i]) - float(item.lower[i]))
                         for i in range(dims)])
    else:
        center = [(float(item.center[i]) if item.center is not None else float(parameters[item.names[i]].value))
                  for i in range(dims)]
        weights = [1.0 if item.weights is None else float(item.weights[i]) for i in range(dims)]
        radius = float(item.radius)
        while len(rows) < n:
            if item.kind == "norm-budget":
                gamma = dims if item.gamma is None else min(int(item.gamma), dims)
                axes = rng.permutation(dims)[:gamma]
                row = list(center)
                for rank, i in enumerate(axes):
                    row[i] += radius * weights[i] * (1.0 if float(rng.random()) < 0.5 else -1.0) \
                        * float(rng.random())
                rows.append(row)
            elif str(item.norm or "2") == "inf":
                rows.append([center[i] + radius * weights[i] * (2.0 * float(rng.random()) - 1.0)
                             for i in range(dims)])
            else:
                u = rng.standard_normal(dims)
                u = u / float(np.linalg.norm(u) or 1.0)
                rows.append([center[i] + radius * weights[i] * float(u[i]) for i in range(dims)])
    by_axis = [dict(zip(item.names, row)) for row in rows[:n]]
    return np.array([[float(row.get(name, parameters[name].value)) for name in xi_names] for row in by_axis],
                    dtype=float)
