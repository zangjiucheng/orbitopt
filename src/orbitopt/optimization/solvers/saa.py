"""Sample Average Approximation (E16-03): optimise the sample mean of an uncertain objective.

An :class:`~orbitopt.optimization.UncertainProblem` whose items are scored by
``expectation`` or ``mean_variance`` asks for ``min_x E_xi[f(x, xi)]`` over a
law no quadrature closes over. SAA replaces the expectation with the mean over
``samples`` draws of xi, optimises that smooth deterministic surrogate, and
then says what the answer is worth: an in-sample value that is biased, an
independent out-of-sample estimate that is not, a lower and upper bound on the
true optimum built from replicated batches, and the optimality gap between
them. The reported ``x`` is the batch solution whose out-of-sample value is
best, so the selection itself is made on data the fit never saw.

Sampling is E16-02's: an :class:`~orbitopt.uncertainty.UncertaintyRegistry`
built from the problem's own uncertainty section maps seeded uniforms from
:func:`~orbitopt.uncertainty.unit_cube` to the declared units of each uncertain
parameter. ``method`` picks Monte Carlo, Latin hypercube or scrambled Sobol;
``antithetic`` mirrors every other row of the cube about 0.5, which leaves each
row marginally uniform and pairs them; ``crn`` grows the sample across adaptive
rounds by reusing its leading rows, which is exact for ``monte-carlo`` and
``sobol`` (their cubes are prefix-nested) and a redraw for ``latin-hypercube``,
where growth therefore stops; ``crn=False`` redraws the whole cube at every
round instead of extending it. Each batch draws its own training cube, and
validation always uses plain Monte Carlo from a separate stream, so the
out-of-sample estimate does not depend on how the fit sampled. The one IR law
kind the kernel has no class for, ``exponential``, is inverted from the same
uniforms here, so a declared law never decides what gets sampled.

The statistics treat the batch optima as independent replications. A
finite-sample minimum is biased *low* for a minimisation, so the mean of the
in-sample optima minus a ``confidence`` margin bounds the true optimum from
below; each batch's solution scored on its own independent sample is unbiased
for the value of a sample-selected solution, so the mean of those plus a margin
bounds it from above. Both margins are Student-t with ``batches - 1`` degrees
of freedom, so one batch gives point estimates and no interval, and the spread
an interval needs comes from replication, not from the sample itself.
``adaptive`` grows the sample by ``growth`` until the gap's upper confidence
limit is at most ``gap_target`` times the magnitude of the value being bounded,
or ``max_samples`` is reached. Every statistic is kept in the objective's
declared sense, a maximised objective included: the surrogate is negated for the
inner minimiser alone, and the reported batch values, bounds and gap are the
IR's own reading of the point.

Budget and termination follow the rest of the registry: ``budget`` limits
problem evaluations and seconds, one aggregate point costs one evaluation per
sample, a budget stop ends the run on the batches already done, and every random
choice comes from ``seed``, so a fixed seed and no wall-clock limit reproduce a
run exactly. Termination is ``ERROR`` for a refusal or a backend failure, the
budget stop if one bound the run, ``INFEASIBLE`` when no batch found a feasible
point, ``CONVERGED`` when every batch did and its backend converged, and
``STALLED`` otherwise. Two operators are deliberately outside this solver:
``worst_case`` belongs to a robust solver and ``cvar``/``chance`` to a
risk-measure one, so a problem carrying them is refused by name rather than
answered with a mean.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, replace
from inspect import signature
from typing import Any, Callable, Mapping, Sequence

from ..classify import Form, ProblemStructure, classify
from ..errors import InvalidProblemError
from ..expressions import Expression, ExpressionError, EvaluationError, ToolCall
from ..problem import Budget, OptimizationProblem, Parameter
from ..result import Evidence, Termination
from ..uncertainty import (Operator, UncertainProblem, UncertaintyCapability, UncertaintyClass,
                           classify_uncertainty, validate_uncertain_problem)
from .base import (BudgetExhausted, OptionSpec, Point, SolverCapability, Space, band_fraction, backend_missing,
                   require_valid_options, require_valid)
from .scipy_solvers import DEFAULT_SLSQP_FTOL

DEFAULT_SAMPLES = 64
DEFAULT_VALIDATION_SAMPLES = 256
DEFAULT_BATCHES = 4
DEFAULT_CONFIDENCE = 0.95
DEFAULT_GAP_TARGET = 0.02
DEFAULT_GROWTH = 2
DEFAULT_MAX_SAMPLES = 8192
VALIDATION_METHOD = "monte-carlo"
"""The validation sample is plain Monte Carlo, so the estimate does not depend on how the fit sampled."""
NESTED_METHODS = ("monte-carlo", "sobol")
"""The sampling methods whose cubes are prefix-nested, and so grow under ``crn`` without a redraw."""
NORMAL_QUANTILE_95 = 1.959963984540054
"""The multiplier a single batch falls back to, where replication cannot estimate a spread."""


@dataclass(frozen=True)
class SaaBatch:
    """One replication: its own training cube, its own solution, its own independent validation."""

    x: dict[str, float]
    objectives: dict[str, float]
    residuals: dict[str, float]
    in_sample_objective: float
    """The surrogate value this batch optimised, minimisation sense: biased below the true value of ``x``."""
    out_of_sample_objective: float
    """``x`` scored on this batch's independent sample, minimisation sense: unbiased for its true value."""
    out_of_sample_interval: tuple[float, float]
    n_samples: int
    evaluations: int
    iterations: int
    converged: bool
    feasible: bool


@dataclass(frozen=True)
class SaaRound:
    """One refinement round: the sample size it fitted at, and the bounds and gap that came out."""

    n_samples: int
    lower_bound: float
    upper_bound: float
    optimality_gap: float
    gap_interval: tuple[float, float]


@dataclass(frozen=True)
class SaaResult:
    """What an SAA run reports: the point, the honest value of that point, and how well it bounds the optimum.

    The first fields mirror :class:`~orbitopt.optimization.OptimizationResult`,
    so one verification path reads both: ``x``, ``objective_values`` and
    ``constraint_residuals`` describe the reported point under the sample
    average, in declared senses and units. Every other number is a statistic
    over the batches, stated in the objective's minimisation direction.
    """

    problem_digest: str
    solver_id: str
    termination: Termination
    solver_converged: bool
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
    n_samples: int = 0
    method: str = ""
    antithetic: bool = False
    confidence_level: float = DEFAULT_CONFIDENCE
    in_sample_objective: float | None = None
    """The reported point's surrogate value: in-sample, so biased in the optimisation direction."""
    expected_objective: float | None = None
    """The reported point's value on an independent sample: unbiased, and the answer's headline number."""
    expected_objective_interval: tuple[float, float] | None = None
    lower_bound: float | None = None
    """A ``confidence_level`` lower bound on the optimal value, from the batches' in-sample optima."""
    upper_bound: float | None = None
    """A ``confidence_level`` upper bound on the optimal value: the reported solution is worth at least this."""
    optimality_gap: float | None = None
    """``upper_bound - lower_bound``: how far from optimal the reported point may still be."""
    gap_interval: tuple[float, float] | None = None
    batches: tuple[SaaBatch, ...] = ()
    rounds: tuple[SaaRound, ...] = ()


class _Counter:
    """The evaluation budget of one SAA run, counted in problem evaluations."""

    def __init__(self, budget: Budget, started: float):
        self.count = 0
        self.failures = 0
        self.last_failure = ""
        self.max_evaluations = budget.max_evaluations
        self.deadline = None if budget.max_wall_s is None else started + budget.max_wall_s

    def spend(self, n: int) -> None:
        if self.max_evaluations is not None and self.count + n > self.max_evaluations:
            raise BudgetExhausted(Termination.MAX_EVALUATIONS,
                                  f"evaluation budget of {self.max_evaluations} exhausted")
        if self.deadline is not None and time.perf_counter() >= self.deadline:
            raise BudgetExhausted(Termination.TIMEOUT, "wall-clock budget exhausted")
        self.count += n


class _FitFailure(Exception):
    """Raised out of a backend's objective when a sampled evaluation is undefined at that point."""


class _Plan:
    """The options of one solve, resolved, and checked against each other."""

    def __init__(self, options: Mapping[str, Any], max_backend_iterations: int | None):
        self.samples = int(options.get("samples", DEFAULT_SAMPLES))
        self.validation_samples = int(options.get("validation_samples", DEFAULT_VALIDATION_SAMPLES))
        self.batches = int(options.get("batches", DEFAULT_BATCHES))
        self.confidence = float(options.get("confidence", DEFAULT_CONFIDENCE))
        self.method = str(options.get("method", "sobol"))
        self.antithetic = bool(options.get("antithetic", False))
        self.crn = bool(options.get("crn", True))
        self.inner = str(options.get("inner", "slsqp"))
        self.adaptive = bool(options.get("adaptive", False))
        self.gap_target = float(options.get("gap_target", DEFAULT_GAP_TARGET))
        self.growth = int(options.get("growth", DEFAULT_GROWTH))
        self.max_samples = max(int(options.get("max_samples", DEFAULT_MAX_SAMPLES)), self.samples)
        self.max_backend_iterations = max_backend_iterations
        self.nestable = self.method in NESTED_METHODS
        if self.antithetic and self.samples % 2:
            raise ValueError(f"antithetic variates need an even sample size, not {self.samples}")

    def grown(self, n: int) -> int:
        return min(self.growth * n, self.max_samples)


class _Sampler:
    """The uncertain axes of one problem, sampled through the E16-02 kernel.

    Every axis becomes a kernel random variable stated in the unit the embedded
    problem's parameter declares, over the law the uncertainty section gives it,
    so the inverse CDFs, the support windows and the column layout stay the
    registry's. The one IR law kind the kernel has no class for, ``exponential``,
    is inverted here from the same uniforms.
    """

    def __init__(self, wrapper: UncertainProblem, inner: OptimizationProblem):
        from orbitopt.uncertainty import (Empirical, LogNormal, Normal, RandomVariable, TruncatedNormal,
                                          UncertaintyError, UncertaintyRegistry, Uniform)

        self.names = list(wrapper.xi_names)
        parameters = {p.name: p for p in inner.parameters}
        registry, self.exponential = UncertaintyRegistry(), {}
        for item in wrapper.uncertainty.parameters:
            parameter = parameters.get(item.name)
            if parameter is None:
                raise UncertaintyError(f"uncertain parameter {item.name!r} is not a parameter of the problem")
            if item.distribution is None:
                raise UncertaintyError(f"uncertain parameter {item.name!r} carries no law to sample")
            law = item.distribution
            if law.kind == "exponential":
                self.exponential[item.name] = float(law.rate)
                continue
            build = {"uniform": lambda: Uniform(lower=law.lower, upper=law.upper),
                     "normal": lambda: Normal(mu=law.mean, sigma=law.sd),
                     "truncated-normal": lambda: TruncatedNormal(mu=law.mean, sigma=law.sd, lower=law.lower,
                                                                 upper=law.upper),
                     "lognormal": lambda: LogNormal(mu=math.log(law.median), sigma=law.sigma_log),
                     "empirical": lambda: Empirical(values=law.samples, weights=law.weights)}.get(law.kind)
            if build is None:
                raise UncertaintyError(f"law kind {law.kind!r} is not one SAA can sample")
            registry.register_variable(RandomVariable(name=item.name, unit=parameter.unit, distribution=build()))
        self.registry = registry
        self.dims = len(self.names)

    def cube(self, seed: int, n: int, method: str, antithetic: bool) -> Any:
        """``n`` rows of the unit cube for this problem's axes, mirrored in pairs when asked."""
        from orbitopt.uncertainty import unit_cube

        u = unit_cube(int(n), self.dims, int(seed), method)
        if antithetic:
            u = u.copy()
            u[1::2] = 1.0 - u[1::2]
        return u

    def values(self, u: Any) -> Any:
        """Declared-unit xi rows for a cube block, in :attr:`names` order."""
        import numpy as np

        if not self.exponential:
            return self.registry.sample_uniforms(self.names, u)
        columns = []
        for i, name in enumerate(self.names):
            rate = self.exponential.get(name)
            columns.append(-np.log1p(-u[:, i]) / rate if rate is not None
                           else self.registry.sample_uniforms([name], u[:, i:i + 1])[:, 0])
        return np.column_stack(columns)

    def variants(self, inner: OptimizationProblem, u: Any) -> tuple[OptimizationProblem, ...]:
        """One copy of ``inner`` per drawn xi, with that draw in its parameter: what one evaluation reads."""
        return tuple(replace(inner, parameters=_with_values(inner.parameters, self.names, row))
                     for row in self.values(u))

    def validate(self, inner: OptimizationProblem, x: Mapping[str, float], seed: int, n: int,
                 confidence: float, tools: Mapping[str, Callable[..., Any]] | None,
                 counter: _Counter) -> tuple[float, Any] | None:
        """The point's expected objective on ``n`` independent rows, and its interval; ``None`` if all failed.

        The plain Monte Carlo rows are drawn from their own stream, never
        reused by the fit, so this is an unbiased estimate of the quantity the
        optimisation was after.
        """
        from scipy.stats import t

        values, failed = [], 0
        for variant in self.variants(inner, self.cube(seed, n, VALIDATION_METHOD, False)):
            counter.spend(1)
            try:
                ev = variant.evaluate(x, tools)
            except EvaluationError:
                failed += 1
                continue
            values.append(float(ev.objectives[inner.objectives[0].name]))
        if not values:
            return None
        mean, sd = _spread(values)
        margin = 0.0 if len(values) < 2 else float(t.ppf((1.0 + confidence) / 2.0, len(values) - 1)) * sd \
            / math.sqrt(len(values))
        counter.failures += failed
        return mean, (mean - margin, mean + margin)


class _Fit:
    """One batch's surrogate: the sample average of the IR's own objective and residuals.

    The sample is fixed for the batch, so this is a deterministic function of
    ``x``, and one aggregate point costs one IR evaluation per drawn xi: a
    variant of the problem per row, with the IR's unit conversion, tools and
    feasibility rule inside each. The cache means a backend that asks for the
    objective and the constraints at one point pays for one aggregate
    evaluation, as the budget defines it.
    """

    def __init__(self, inner: OptimizationProblem, space: Space, variants: tuple[OptimizationProblem, ...],
                 operators: Mapping[str, Operator], tools: Mapping[str, Callable[..., Any]] | None,
                 counter: _Counter):
        self.inner, self.space, self.tools, self.counter = inner, space, tools, counter
        self.variants = variants
        self.n = len(variants)
        self.sign = -1.0 if inner.objectives[0].sense == "maximize" else 1.0
        self.objective_name = inner.objectives[0].name
        objective = operators.get(self.objective_name)
        self.risk_aversion = objective.risk_aversion if objective is not None \
            and objective.operator == "mean_variance" else None
        self._cache: dict[tuple[float, ...], Point] = {}
        self.best: Point | None = None
        self._best_key: tuple | None = None

    def __call__(self, vector: Sequence[float]) -> Point:
        key = tuple(float(v) for v in vector)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        self.counter.spend(self.n)
        point = self._evaluate(key)
        self._cache[key] = point
        rank = point.rank()
        if not point.failed and (self._best_key is None or rank < self._best_key):
            self.best, self._best_key = point, rank
        return point

    def objective(self, vector: Sequence[float]) -> float:
        point = self(vector)
        if point.failed:
            raise _FitFailure(self.counter.last_failure or "the objective is undefined at this point")
        return point.f[0]

    def residuals(self, vector: Sequence[float]) -> list[float]:
        point = self(vector)
        if point.failed:
            raise _FitFailure(self.counter.last_failure or "a constraint is undefined at this point")
        return list(point.g)

    def _evaluate(self, key: tuple[float, ...]) -> Point:
        x = self.space.decode(key)
        objective_values: list[float] = []
        residuals: dict[str, list[float]] = {c.name: [] for c in self.inner.constraints}
        for variant in self.variants:
            try:
                ev = variant.evaluate(x, self.tools)
            except EvaluationError as exc:
                self.counter.failures += 1
                self.counter.last_failure = str(exc)
                inf = math.inf
                return Point(x, {}, {}, (inf,), (inf,) * len(self.inner.constraints), False, inf, failed=True,
                             vector=key, band=inf)
            objective_values.append(float(ev.objectives[self.objective_name]))
            for name, column in residuals.items():
                column.append(float(ev.residuals[name]))
        mean, variance = _mean_variance(objective_values)
        aggregate = mean + (self.risk_aversion or 0.0) * variance
        values = {name: math.fsum(column) / len(column) for name, column in residuals.items()}
        f = (self.sign * aggregate,)
        g = tuple(_finite(values[c.name]) for c in self.inner.constraints)
        violation = sum(max(c.violation(r), 0.0) / c.allowance(1.0)
                        for c, r in zip(self.inner.constraints, g)) if all(map(math.isfinite, g)) else math.inf
        return Point(x, {self.objective_name: aggregate}, values, f, g,
                     self.inner.constraints_satisfied(x, values), violation, vector=key,
                     band=band_fraction(self.inner, values))


class SaaSolver:
    """Sample Average Approximation over an E16-02 sample space, with its optimality gap reported.

    ``solve`` takes an :class:`~orbitopt.optimization.UncertainProblem` (a
    deterministic problem is refused) and returns a :class:`SaaResult`. The inner
    minimisation of the surrogate is SLSQP by default, or differential evolution
    for a non-convex expectation, and both draw their randomness from ``seed``.
    """

    CAPABILITY = SolverCapability(
        solver_id="orbitopt.saa", backend="scipy", max_form=Form.SMOOTH, convergence="first_order",
        requires_uncertainty=True, supports_constraints=True, supports_equality=True, needs_finite_bounds=True,
        iteration_cap=True,
        options={"samples": OptionSpec(int, 8, 200000, default=DEFAULT_SAMPLES),
                 "validation_samples": OptionSpec(int, 8, 200000, default=DEFAULT_VALIDATION_SAMPLES),
                 "batches": OptionSpec(int, 1, 32, default=DEFAULT_BATCHES),
                 "confidence": OptionSpec(float, 0.5, 0.999, default=DEFAULT_CONFIDENCE),
                 "method": OptionSpec(str, choices=("monte-carlo", "latin-hypercube", "sobol")),
                 "antithetic": OptionSpec(bool),
                 "crn": OptionSpec(bool),
                 "inner": OptionSpec(str, choices=("slsqp", "differential-evolution")),
                 "adaptive": OptionSpec(bool),
                 "gap_target": OptionSpec(float, 1e-6, 1.0, tolerance=True, default=DEFAULT_GAP_TARGET),
                 "growth": OptionSpec(int, 2, 8, default=DEFAULT_GROWTH),
                 "max_samples": OptionSpec(int, 8, 1000000, default=DEFAULT_MAX_SAMPLES)})

    UNCERTAINTY = UncertaintyCapability("orbitopt.saa",
                                        classes=(UncertaintyClass.EXPECTATION, UncertaintyClass.MEAN_VARIANCE))
    """What this backend implements under uncertainty: the mean and the mean-variance trade-off, nothing else."""

    @property
    def capability(self) -> SolverCapability:
        """The declared capability, with availability probed now."""
        return replace(self.CAPABILITY, unavailable_reason=backend_missing(self.CAPABILITY.backend))

    def solve(self, problem: OptimizationProblem | UncertainProblem, *, budget: Budget | None = None,
              seed: int = 0, x0: Mapping[str, float] | None = None, options: Mapping[str, Any] | None = None,
              tools: Mapping[str, Callable[..., Any]] | None = None,
              max_backend_iterations: int | None = None) -> SaaResult:
        """Fit and validate the sample average of ``problem``, and bound how far its answer is from optimal.

        The options are this solver's ``CAPABILITY.options``. ``seed`` drives the
        training cubes, the validation cubes and the inner heuristic, so two runs
        with one seed and no wall-clock limit agree exactly.
        ``budget.max_iterations`` is the agent runtime's loop cap and is ignored
        here, as for every other solver.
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
            plan = _Plan(options, max_backend_iterations)
        except ValueError as exc:
            raise ValueError(f"{capability.solver_id}: {exc}") from None
        space = Space.of(inner)
        operators = _operators_by_name(wrapper)
        counter = _Counter(budget, started)
        try:
            sampler = _Sampler(wrapper, inner)
        except Exception as exc:  # noqa: BLE001 - a law this solver cannot sample is an honest ERROR result
            return _refused(inner, capability, structure, budget, seed, options, started,
                            f"{type(exc).__name__}: {exc}")
        rounds: list[SaaRound] = []
        kept: tuple[list[SaaBatch], _Bounds] | None = None
        failures: list[str] = []
        stop: Termination | None = None
        n = plan.samples
        while True:
            batches, round_stop, round_failures = _replicate(inner, space, sampler, operators, tools, counter, plan,
                                                             seed, n, x0, len(rounds))
            failures += round_failures
            stop = round_stop
            if batches:
                bounds = _bounds_of(batches, plan.confidence)
                rounds.append(SaaRound(n, bounds.lower, bounds.upper, bounds.gap, bounds.gap_interval))
                kept = (batches, bounds)
            if stop is not None or kept is None or not plan.adaptive:
                break
            scale = max(abs(kept[1].upper), abs(kept[1].lower))
            if kept[1].gap_interval[1] <= plan.gap_target * (scale or 1.0) or n >= plan.max_samples \
                    or (plan.crn and not plan.nestable):
                break
            n = plan.grown(n)
        batches, bounds = kept if kept is not None else ([], None)
        return _reported(inner, wrapper, capability, structure, budget, seed, options, plan, counter, batches,
                         bounds, stop, failures, rounds, n, started)

    def uncertainty_rejection(self, wrapper: UncertainProblem) -> str | None:
        """Why this solver cannot carry ``wrapper``'s uncertainty section; ``None`` when it can.

        Beyond the classes the capability names, the objective SAA minimises has
        to be one some expectation scores. An objective that reads no uncertain
        parameter needs no operator to be scored: its sample average is itself,
        and the solver still reports the out-of-sample estimate for it. Every
        constraint is averaged as an expectation, so an explicit other operator
        on a constraint is refused by name rather than quietly reinterpreted.
        """
        model = wrapper.uncertainty
        scored = {o.name: o.operator for o in model.objective_operators}
        objective = wrapper.problem.objectives[0]
        operator = scored.get(objective.name) if isinstance(objective.name, str) else None
        if operator not in ("expectation", "mean_variance"):
            if operator is None and not (_reads_uncertainty(objective) & set(wrapper.xi_names)):
                return None
            return (f"{self.CAPABILITY.solver_id} minimises an expected objective, and {objective.name!r} is scored "
                    f"by {operator or 'nothing'}")
        for item in model.constraint_operators:
            if item.operator != "expectation":
                return (f"{self.CAPABILITY.solver_id} averages every constraint as an expectation, and constraint "
                        f"{item.name!r} is scored by {item.operator!r}")
        return self.UNCERTAINTY.rejection(classify_uncertainty(wrapper))


def _reads_uncertainty(item: Any) -> frozenset[str]:
    """The names an objective or constraint reads, so a missing operator can be judged against them."""
    expression = getattr(item, "expression", None)
    sources = list(expression.args.values()) if isinstance(expression, ToolCall) else [expression]
    found: set[str] = set()
    for source in sources:
        try:
            found |= set(Expression(source).names) if isinstance(source, str) else set(source.names)
        except (ExpressionError, AttributeError):
            pass  # the IR validation reports a syntax problem; there is no need to repeat it
    return frozenset(found)


def _with_values(parameters: tuple[Parameter, ...], names: Sequence[str],
                 row: Sequence[float]) -> tuple[Parameter, ...]:
    values = dict(zip(names, row))
    return tuple(replace(p, value=float(values[p.name])) if p.name in values else p for p in parameters)


def _operators_by_name(wrapper: UncertainProblem) -> dict[str, Operator]:
    """The operator scoring each objective or constraint, by the item's name."""
    model = wrapper.uncertainty
    out = {o.name: o for o in model.constraint_operators}
    out.update({o.name: o for o in model.objective_operators})
    return out


def _replicate(inner: OptimizationProblem, space: Space, sampler: _Sampler, operators: Mapping[str, Operator],
               tools: Mapping[str, Callable[..., Any]] | None, counter: _Counter, plan: _Plan, seed: int, n: int,
               x0: Mapping[str, float] | None,
               round_index: int) -> tuple[list[SaaBatch], Termination | None, list[str]]:
    """Every batch of one round at sample size ``n``, the batches that completed, and why the round ended.

    With ``crn`` the round draws the leading rows it drew at every smaller sample
    size, so growth reuses the sample; without it the whole cube is drawn afresh,
    which is why the round index moves the stream.
    """
    batches, failures, stop = [], [], None
    shift = 0 if plan.crn else 1048576 * round_index
    for b in range(plan.batches):
        fit = _Fit(inner, space, sampler.variants(inner, sampler.cube(seed + shift + 977 * (b + 1), n, plan.method,
                                                                      plan.antithetic)), operators, tools, counter)
        before = counter.count
        try:
            point, iterations, converged = _minimize(fit, space, space.start(x0), plan, seed + b)
        except BudgetExhausted as exc:
            return batches, exc.termination, failures + [f"batch {b}: {exc}"]
        except _FitFailure as exc:
            return batches, Termination.ERROR, failures + [f"batch {b}: {exc}"]
        except Exception as exc:  # noqa: BLE001 - any backend failure becomes an honest ERROR result
            return batches, Termination.ERROR, failures + [f"batch {b}: {type(exc).__name__}: {exc}"]
        if point is None or point.failed:
            failures.append(f"batch {b}: every sampled evaluation failed, the last with: {counter.last_failure}")
            continue
        estimate = sampler.validate(inner, point.x, seed + 6007 * (b + 1), plan.validation_samples, plan.confidence,
                                    tools, counter)
        if estimate is None:
            failures.append(f"batch {b}: every validation evaluation failed, {counter.last_failure}")
            continue
        value, interval = estimate
        batches.append(SaaBatch(point.x, point.objectives, point.residuals, fit.sign * point.f[0], value, interval, n,
                                counter.count - before, iterations, converged, point.feasible))
    return batches, stop, failures


def _minimize(fit: _Fit, space: Space, start: list[float], plan: _Plan,
              seed: int) -> tuple[Point | None, int, bool]:
    """One seeded inner minimisation of a batch's surrogate: its best point, its iterations, and its verdict."""
    if plan.inner == "slsqp":
        from scipy.optimize import minimize

        ineq = [i for i, c in enumerate(fit.inner.constraints) if c.sense != "=="]
        eq = [i for i, c in enumerate(fit.inner.constraints) if c.sense == "=="]
        constraints = []
        if ineq:
            constraints.append({"type": "ineq", "fun": lambda v: [-fit(v).g[i] for i in ineq]})
        if eq:
            constraints.append({"type": "eq", "fun": lambda v: [fit(v).g[i] for i in eq]})
        options: dict[str, Any] = {"ftol": DEFAULT_SLSQP_FTOL}
        if plan.max_backend_iterations is not None:
            options["maxiter"] = plan.max_backend_iterations
        result = minimize(fit.objective, start, method="SLSQP", bounds=_scipy_bounds(space),
                          constraints=constraints, options=options)
    else:
        from numpy.random import default_rng
        from scipy.optimize import NonlinearConstraint, differential_evolution

        kwargs: dict[str, Any] = {"updating": "immediate", "workers": 1}
        if fit.inner.constraints:
            tol = fit.inner.verification.constraint_tol
            band = [c.allowance(tol) for c in fit.inner.constraints]
            kwargs["constraints"] = NonlinearConstraint(fit.residuals, [-b for b in band], band)
        if plan.max_backend_iterations is not None:
            kwargs["maxiter"] = plan.max_backend_iterations
        keyword = "rng" if "rng" in signature(differential_evolution).parameters else "seed"
        kwargs[keyword] = default_rng(seed)
        result = differential_evolution(fit.objective, list(zip(space.lower, space.upper)), **kwargs)
    iterations, converged = int(getattr(result, "nit", 0)), bool(result.success)
    point = fit(result.x)
    if fit.best is not None and (point.failed or fit.best.rank() <= point.rank()):
        point = fit.best
    return (None if point.failed else point), iterations, converged


def _scipy_bounds(space: Space) -> list[tuple[float | None, float | None]]:
    return [(lo if math.isfinite(lo) else None, hi if math.isfinite(hi) else None)
            for lo, hi in zip(space.lower, space.upper)]


def _mean_variance(values: Sequence[float]) -> tuple[float, float]:
    mean = math.fsum(values) / len(values)
    return mean, math.fsum((v - mean) ** 2 for v in values) / len(values)


def _spread(values: Sequence[float]) -> tuple[float, float]:
    """The mean of ``values`` and their standard deviation over one degree of freedom; 0.0 for one value."""
    mean = math.fsum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    return mean, math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))


def _t_multiplier(dof: int, level: float) -> float:
    """The two-sided Student-t multiplier at ``level``; the normal one when replication cannot estimate a spread."""
    if dof < 1:
        return NORMAL_QUANTILE_95
    from scipy.stats import t

    return float(t.ppf((1.0 + level) / 2.0, dof))


def _finite(value: float) -> float:
    return value if math.isfinite(value) else math.inf


@dataclass(frozen=True)
class _Bounds:
    """The batch statistics of one round, in the objective's minimisation direction."""

    in_sample: float
    expected: float
    expected_interval: tuple[float, float]
    lower: float
    upper: float
    gap: float
    gap_interval: tuple[float, float]


def _bounds_of(batches: Sequence[SaaBatch], level: float) -> _Bounds:
    """In-sample optima give the lower bound, out-of-sample values the upper, each with a Student-t margin."""
    multiplier = _t_multiplier(len(batches) - 1, level)
    in_mean, in_sd = _spread([b.in_sample_objective for b in batches])
    out_mean, out_sd = _spread([b.out_of_sample_objective for b in batches])
    standard_error = math.sqrt(len(batches))
    half_in, half_out = multiplier * in_sd / standard_error, multiplier * out_sd / standard_error
    gap = max(0.0, (out_mean + half_out) - (in_mean - half_in))
    half_gap = multiplier * (in_sd + out_sd) / standard_error
    return _Bounds(in_mean, out_mean, (out_mean - half_out, out_mean + half_out), in_mean - half_in,
                   out_mean + half_out, gap, (max(0.0, gap - half_gap), gap + half_gap))


def _refused(inner: OptimizationProblem, capability: SolverCapability, structure: ProblemStructure,
             budget: Budget, seed: int, options: Mapping[str, Any], started: float, reason: str,
             termination: Termination = Termination.ERROR, evaluations: int = 0) -> SaaResult:
    """An honest result for a run that produced no point: a refusal, a budget stop, or every batch failed."""
    return SaaResult(problem_digest=inner.digest(), solver_id=capability.solver_id, termination=termination,
                     solver_converged=False, constraints_satisfied=False, x={}, objective_values={},
                     constraint_residuals={}, evaluations=evaluations, iterations=None,
                     wall_time_s=time.perf_counter() - started, message=reason, objective=inner.objectives[0].name,
                     confidence_level=float(options.get("confidence", DEFAULT_CONFIDENCE)))


def _reported(inner, wrapper, capability, structure, budget, seed, options, plan, counter, batches, bounds, stop,
              failures, rounds, n, started) -> SaaResult:  # noqa: PLR0913 - one call reports the whole run
    """The result of a run that sampled: the selected point, its honest value, and the bounds on the optimum."""
    if not batches or bounds is None:
        reason = "; ".join(failures) if failures else "no batch produced a point whose own sample could be scored"
        return _refused(inner, capability, structure, budget, seed, options, started, reason,
                        termination=stop or Termination.ERROR, evaluations=counter.count)
    best = min(batches, key=lambda b: b.out_of_sample_objective)
    message = (f"{len(batches)} of {plan.batches} batches of {best.n_samples} {plan.method}"
               f"{' antithetic' if plan.antithetic else ''} samples, validated on {plan.validation_samples} "
               f"Monte Carlo rows each; ")
    if stop in (Termination.MAX_EVALUATIONS, Termination.TIMEOUT):
        termination = stop
        message += f"{stop.value.replace('_', ' ')}: " + "; ".join(failures)
    elif not best.feasible:
        termination = Termination.INFEASIBLE
        message += "no batch found a point satisfying the averaged constraints"
    else:
        termination = Termination.CONVERGED if all(b.converged and b.feasible for b in batches) \
            else Termination.STALLED
        message += ("converged; " if termination is Termination.CONVERGED else "")
        message += (f"optimality gap {bounds.gap:.4g} on [{bounds.gap_interval[0]:.4g}, "
                    f"{bounds.gap_interval[1]:.4g}] at level {plan.confidence:g}")
        if failures:
            message += "; " + "; ".join(failures)
    data = {"backend": capability.backend,
            "backend_version": str(getattr(sys.modules.get(capability.backend), "__version__", "not imported")),
            "problem_class": structure.problem_class.value, "seed": seed,
            "budget": {k: v for k, v in (("max_evaluations", budget.max_evaluations),
                                         ("max_wall_s", budget.max_wall_s),
                                         ("max_backend_iterations", plan.max_backend_iterations))
                       if v is not None},
            "options": dict(options), "xi": list(wrapper.xi_names), "objective": inner.objectives[0].name,
            "samples": best.n_samples, "batches": len(batches), "method": plan.method, "inner": plan.inner,
            "antithetic": plan.antithetic, "confidence": plan.confidence,
            "in_sample_objective": bounds.in_sample, "expected_objective": bounds.expected,
            "lower_bound": bounds.lower, "upper_bound": bounds.upper, "optimality_gap": bounds.gap}
    return SaaResult(
        problem_digest=inner.digest(), solver_id=capability.solver_id, termination=termination,
        solver_converged=termination is Termination.CONVERGED,
        constraints_satisfied=inner.constraints_satisfied(best.x, best.residuals), x=dict(best.x),
        objective_values={k: float(v) for k, v in best.objectives.items() if math.isfinite(v)},
        constraint_residuals={k: float(v) for k, v in best.residuals.items() if math.isfinite(v)},
        evaluations=counter.count, iterations=sum(b.iterations for b in batches),
        wall_time_s=time.perf_counter() - started, message=message,
        evidence=(Evidence("solver", f"{capability.solver_id} stopped: {termination.value}", data,
                           producer=capability.solver_id, problem_digest=inner.digest()),),
        objective=inner.objectives[0].name, xi=tuple(wrapper.xi_names), n_samples=best.n_samples,
        method=plan.method, antithetic=plan.antithetic, confidence_level=plan.confidence,
        in_sample_objective=bounds.in_sample, expected_objective=bounds.expected,
        expected_objective_interval=bounds.expected_interval, lower_bound=bounds.lower, upper_bound=bounds.upper,
        optimality_gap=bounds.gap, gap_interval=bounds.gap_interval,
        batches=tuple(batches), rounds=tuple(rounds))
