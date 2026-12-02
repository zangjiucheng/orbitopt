"""Risk-sensitive and chance-constrained optimization: minimize CVaR, keep violation probability under epsilon.

``orbitopt.risk`` is the E16-05 counterpart of ``orbitopt.saa``: both draw
scenarios through the E16-02 kernel and optimize a sampled surrogate with a
smooth backend, but where SAA averages, this solver asks for the tail. A
scored objective becomes a Rockafellar-Uryasev CVaR surrogate, ``eta + E[max(0,
f - eta)] / (1 - alpha)``, convex in the decision ``x`` jointly with the
auxiliary ``eta`` the solver appends to the search vector; the fitted surrogate
doubles as the in-sample CVaR, which the run then checks out of sample. A
chance constraint ``Pr(g(x, xi) <= 0) >= 1 - epsilon`` is a quantile statement
a smooth solver cannot see directly, so it is enforced the way the
robust-optimization literature hands a black-box pipeline:

* **Exact Gaussian reformulation** when the constraint's expression is affine
  in the uncertain parameters it reads and every such law is normal: the
  residual ``g(x, xi)`` is then Gaussian, and its mean and standard deviation
  come out of the mean problem and one ``mean + sd`` shift per axis (the
  expression is affine, so one shift per coordinate gives every coefficient),
  turning the chance constraint into the convex cut ``mean + Phi^-1(1 -
  epsilon) * sd <= 0``.
* **CVaR inner approximation** otherwise: ``CVaR_{1-epsilon}(g) <= 0`` implies
  the chance constraint and is convex, and it reuses the same auxiliary-``eta``
  surrogate, at tail fraction ``epsilon``, one ``eta`` per such constraint.
* **Scenario enforcement** when the option asks for it explicitly: every drawn
  residual must hold, the crudest and most conservative of the three.

The fit is therefore a smooth program in ``x`` plus the auxiliary variables,
by SLSQP; a plain expectation objective passes through unchanged, making this
solver a superset of the sampled-mean path with tail diagnostics attached.
Reported alongside the optimum: an out-of-sample Monte Carlo of the expected
objective with a Student-t interval, a per-chance-constraint empirical
violation probability with exact one-sided Clopper-Pearson bounds, and the empirical VaR
and CVaR of the validation values, because the surrogate the fit enforced is
not the reliability the user asked for, and the gap belongs on the record.
The budget is charged one problem evaluation per drawn scenario plus the mean
and shift evaluations an exact reformulation reads; a problem scored by an
operator this solver does not implement, or a forced exact reformulation on a
constraint that admits none, is refused by name rather than quietly softened.
"""

from __future__ import annotations

import ast
import math
import sys
import time
from dataclasses import dataclass, field, replace as dc_replace
from typing import Any, Callable, Mapping, Sequence

from ..classify import Form, ProblemStructure, classify
from ..errors import InvalidProblemError
from ..expressions import EvaluationError
from ..problem import Budget, Constraint, OptimizationProblem
from ..result import Evidence, Termination
from ..uncertainty import (Operator, UncertainProblem, UncertaintyCapability, UncertaintyClass,
                           classify_uncertainty, validate_uncertain_problem)
from .base import (BudgetExhausted, OptionSpec, Point, SolverCapability, Space, band_fraction, backend_missing,
                   require_valid_options, require_valid)
from .scipy_solvers import DEFAULT_SLSQP_FTOL
from .stochastic import (EvaluationCounter, UncertaintySampler, operators_by_name, reads_uncertainty, spread,
                         with_values)

DEFAULT_SAMPLES = 256
DEFAULT_VALIDATION_SAMPLES = 2048
DEFAULT_CONFIDENCE = 0.95


@dataclass(frozen=True)
class RiskConstraint:
    """One constraint of a risk run: how the solver enforced it, and how often it broke out of sample."""

    name: str
    operator: str
    level: float | None
    reformulation: str
    residual: float
    satisfied: bool
    empirical_violation: float | None = None
    violation_interval: tuple[float, float] | None = None


@dataclass(frozen=True)
class RiskResult:
    """A risk run: the surrogate optimum, and the empirical tail behaviour behind its claims.

    ``objective_values`` and ``constraint_residuals`` are the surrogate the fit
    optimized (a convex inner value where the truth is a quantile), never the
    empirical truth; ``constraints`` carries each risk constraint's empirical
    violation probability, ``var`` and ``cvar`` come from the validation
    sample, and ``in_sample_values`` lets a caller recompute the fitted
    Rockafellar-Uryasev value itself.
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
    iterations: int
    wall_time_s: float
    message: str = ""
    evidence: Evidence | None = None
    objective: str | None = None
    xi: tuple[str, ...] = ()
    n_samples: int = 0
    validation_samples: int = 0
    method: str = "sobol"
    antithetic: bool = False
    confidence_level: float = DEFAULT_CONFIDENCE
    report_alpha: float = DEFAULT_CONFIDENCE
    in_sample_objective: float | None = None
    expected_objective: float | None = None
    expected_objective_interval: tuple[float, float] | None = None
    var: float | None = None
    cvar: float | None = None
    in_sample_values: tuple[float, ...] = ()
    constraints: tuple[RiskConstraint, ...] = ()


class _Refusal(Exception):
    """Raised when a problem asks for a reformulation it does not admit."""


@dataclass(frozen=True)
class _ItemPlan:
    """One scored item reduced to the surrogate the solver will enforce for it."""

    name: str
    mode: str
    operator: str
    level: float | None
    tau: float | None = None
    eta: int | None = None
    axes: tuple[str, ...] = ()
    z: float | None = None


@dataclass(frozen=True)
class _Plans:
    """The whole run's plan: one per constraint, the objective's, and the auxiliary-variable count."""

    objective: _ItemPlan
    constraints: tuple[_ItemPlan, ...]
    by_name: Mapping[str, _ItemPlan]
    n_aux: int
    extras: int


@dataclass
class _Validation:
    """The independent Monte Carlo of the reported point, filled in by ``_validate``."""

    expected: float | None = None
    interval: tuple[float, float] | None = None
    var: float | None = None
    cvar: float | None = None
    violations: dict[str, tuple[float, tuple[float, float]]] = field(default_factory=dict)
    violation_counts: dict[str, tuple[int, int]] = field(default_factory=dict)
    failures: int = 0


class RiskSolver:
    """Minimize a CVaR objective subject to chance constraints, by smooth optimization of convex surrogates.

    ``solve`` takes an :class:`~orbitopt.optimization.UncertainProblem` (a
    deterministic problem is refused, as for SAA) and returns a
    :class:`RiskResult`. The ``reformulation`` option picks how chance
    constraints are enforced: ``auto`` takes the exact Gaussian cut whenever
    the constraint admits one and a convex inner CVaR approximation otherwise,
    ``exact`` and ``scenario`` force one and refuse the problems that do not
    fit it, and ``cvar`` always takes the inner approximation.
    """

    CAPABILITY = SolverCapability(
        solver_id="orbitopt.risk", backend="scipy", max_form=Form.SMOOTH, convergence="first_order",
        requires_uncertainty=True, supports_constraints=True, supports_equality=True, needs_finite_bounds=True,
        iteration_cap=True,
        options={"samples": OptionSpec(int, 8, 200000, default=DEFAULT_SAMPLES),
                 "validation_samples": OptionSpec(int, 8, 200000, default=DEFAULT_VALIDATION_SAMPLES),
                 "confidence": OptionSpec(float, 0.5, 0.999, default=DEFAULT_CONFIDENCE),
                 "report_alpha": OptionSpec(float, 0.5, 0.999, default=DEFAULT_CONFIDENCE),
                 "method": OptionSpec(str, choices=("monte-carlo", "latin-hypercube", "sobol")),
                 "antithetic": OptionSpec(bool),
                 "reformulation": OptionSpec(str, choices=("auto", "exact", "cvar", "scenario"), default="auto")})

    UNCERTAINTY = UncertaintyCapability("orbitopt.risk",
                                        classes=(UncertaintyClass.EXPECTATION, UncertaintyClass.CVAR,
                                                 UncertaintyClass.CHANCE))
    """What this backend implements under uncertainty: the tail score and the violation probability, nothing else."""

    @property
    def capability(self) -> SolverCapability:
        """The declared capability, with availability probed now."""
        return dc_replace(self.CAPABILITY, unavailable_reason=backend_missing(self.CAPABILITY.backend))

    def solve(self, problem: OptimizationProblem | UncertainProblem, *, budget: Budget | None = None,
              seed: int = 0, x0: Mapping[str, float] | None = None, options: Mapping[str, Any] | None = None,
              tools: Mapping[str, Callable[..., Any]] | None = None,
              max_backend_iterations: int | None = None) -> RiskResult:
        """Minimize the problem's risk objective subject to its chance-constrained feasible set.

        The options are this solver's ``CAPABILITY.options``. ``seed`` drives
        the training cube, the validation cube and the inner heuristic, so two
        runs with one seed and no wall-clock limit agree exactly.
        ``budget.max_iterations`` is the agent runtime's loop cap and is
        ignored here, as for every other solver.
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
        counter = EvaluationCounter(budget, started)
        try:
            sampler = UncertaintySampler(wrapper, inner, label=capability.solver_id)
            plans = _plans(inner, wrapper, operators_by_name(wrapper), plan)
            exact = _Exact(inner, plans, wrapper)
        except _Refusal as exc:
            return _refused(inner, capability, structure, budget, seed, options, started, str(exc))
        except Exception as exc:  # noqa: BLE001 - a law this solver cannot sample is an honest ERROR result
            return _refused(inner, capability, structure, budget, seed, options, started,
                            f"{type(exc).__name__}: {exc}")
        fit = _RiskFit(inner, space, sampler.variants(inner, sampler.cube(seed, plan.samples, plan.method,
                                                                          plan.antithetic)), plans, exact, tools,
                       counter)
        point, iterations, converged, stop, error = None, 0, False, None, None
        try:
            point, iterations, converged = _minimize(fit, space, x0, plan)
        except BudgetExhausted as exc:
            point, stop, converged = fit.best, exc.termination, False
        except _FitFailure as exc:
            point, error = fit.best, str(exc)
        except Exception as exc:  # noqa: BLE001 - any backend failure becomes an honest ERROR result
            point, error = None, f"{type(exc).__name__}: {exc}"
        validation = _Validation()
        if error is None and stop is None and point is not None and not point.failed:
            try:
                validation = _validate(sampler, inner, plans, point, seed, plan, counter, tools)
            except BudgetExhausted as exc:
                stop = exc.termination
        return _reported(inner, wrapper, capability, structure, budget, seed, options, plan, counter, plans, fit,
                         point, iterations, converged, stop, error, validation, started)

    def uncertainty_rejection(self, wrapper: UncertainProblem) -> str | None:
        """Why this solver cannot carry ``wrapper``'s uncertainty section; ``None`` when it can.

        Beyond the classes the capability names: the objective is minimized as
        a CVaR or an expectation (a plain objective that reads no uncertain
        parameter is still fit, and its tail is reported at ``report_alpha``),
        and every scored constraint carries a chance, cvar or expectation
        operator. A constraint that reads an uncertain parameter but carries no
        operator is refused too: this solver cannot guess a reliability for it.
        """
        model = wrapper.uncertainty
        scored = {o.name: o for o in model.objective_operators}
        objective = wrapper.problem.objectives[0]
        operator = scored[objective.name].operator if objective.name in scored else None
        if operator not in ("expectation", "cvar"):
            if operator is not None or reads_uncertainty(objective) & set(wrapper.xi_names):
                return (f"{self.CAPABILITY.solver_id} minimises a CVaR or expected objective, and "
                        f"{objective.name!r} is scored by {operator or 'nothing'}")
        for item in model.constraint_operators:
            if item.operator not in ("chance", "cvar", "expectation"):
                return (f"{self.CAPABILITY.solver_id} enforces constraints as chance, cvar or expectation "
                        f"operators, and constraint {item.name!r} is scored by {item.operator!r}")
        return self.UNCERTAINTY.rejection(classify_uncertainty(wrapper))


class _FitFailure(Exception):
    """Raised out of the backend's objective when a sampled evaluation is undefined at that point."""


class _Plan:
    """The validated options of one run, with the antithetic parity rule resolved."""

    def __init__(self, options: Mapping[str, Any], max_backend_iterations: int | None):
        self.samples = int(options.get("samples", DEFAULT_SAMPLES))
        self.validation_samples = int(options.get("validation_samples", DEFAULT_VALIDATION_SAMPLES))
        self.confidence = float(options.get("confidence", DEFAULT_CONFIDENCE))
        self.report_alpha = float(options.get("report_alpha", DEFAULT_CONFIDENCE))
        self.method = str(options.get("method", "sobol"))
        self.antithetic = bool(options.get("antithetic", False))
        self.reformulation = str(options.get("reformulation", "auto"))
        self.max_backend_iterations = max_backend_iterations
        if self.antithetic and self.samples % 2:
            raise ValueError("samples must be even when antithetic pairs are drawn")


def _plans(inner: OptimizationProblem, wrapper: UncertainProblem, operators: Mapping[str, Operator],
           plan: _Plan) -> _Plans:
    """Reduce every scored item to its surrogate, refusing forced reformulations the item does not admit."""
    from scipy.stats import norm

    xi = frozenset(wrapper.xi_names)
    laws = {item.name: item.distribution for item in wrapper.uncertainty.parameters}
    objective = inner.objectives[0]
    operator = operators.get(objective.name)
    n_aux = 0
    if operator is None:
        objective_plan = _ItemPlan(objective.name, "plain", "none", None)
    elif operator.operator == "expectation":
        objective_plan = _ItemPlan(objective.name, "mean", "expectation", None)
    else:
        objective_plan = _ItemPlan(objective.name, "cvar", "cvar", float(operator.alpha), tau=1.0
                                   - float(operator.alpha), eta=n_aux)
        n_aux += 1
    constraints, exact_count, exact_axes = [], 0, []
    for constraint in inner.constraints:
        item = operators.get(constraint.name)
        if item is None:
            constraints.append(_ItemPlan(constraint.name, "plain", "none", None))
            continue
        if item.operator == "expectation":
            constraints.append(_ItemPlan(constraint.name, "mean", "expectation", None))
        elif item.operator == "cvar":
            if constraint.sense == "==":
                raise _Refusal(f"orbitopt.risk cannot put a CVaR surrogate on equality constraint "
                               f"{constraint.name!r}: the surrogate bounds the upper tail, which cannot vanish "
                               "for an equality; score it as an expectation, or move the risk to an inequality")
            alpha = float(item.alpha)
            constraints.append(_ItemPlan(constraint.name, "cvar", "cvar", alpha, tau=1.0 - alpha, eta=n_aux,
                                         axes=_axes(constraint, xi)))
            n_aux += 1
        else:
            epsilon, axes = float(item.epsilon), _axes(constraint, xi)
            mode = _chance_mode(plan.reformulation, constraint, axes, laws)
            if mode == "exact":
                constraints.append(_ItemPlan(constraint.name, "exact", "chance", epsilon, axes=axes,
                                             z=float(norm.ppf(1.0 - epsilon))))
                exact_count, exact_axes = exact_count + 1, exact_axes + list(axes)
            elif mode == "scenario":
                constraints.append(_ItemPlan(constraint.name, "scenario", "chance", epsilon))
            else:
                constraints.append(_ItemPlan(constraint.name, "cvar", "chance", epsilon, tau=epsilon, eta=n_aux,
                                            axes=axes))
                n_aux += 1
    extras = (1 if exact_count else 0) + len(exact_axes)
    by_name = {p.name: p for p in constraints}
    return _Plans(objective_plan, tuple(constraints), by_name, n_aux, extras)


def _axes(constraint: Constraint, xi: frozenset[str]) -> tuple[str, ...]:
    return tuple(sorted(reads_uncertainty(constraint) & xi))


def _chance_mode(reformulation: str, constraint: Constraint, axes: Sequence[str],
                 laws: Mapping[str, Any]) -> str:
    """Which reformulation enforces one chance constraint; ``auto`` takes the exact cut when one exists."""
    affine, why = _affine_expression(constraint.expression, frozenset(axes))
    normal = all(laws[axis] is not None and laws[axis].kind == "normal" for axis in axes)
    if not normal:
        kinds = sorted({laws[axis].kind if laws[axis] is not None else "none" for axis in axes
                        if not (laws[axis] is not None and laws[axis].kind == "normal")})
        why = f"the uncertain parameters it reads carry {', '.join(map(repr, kinds))} laws, not normal ones"
    if reformulation == "exact":
        if not (affine and normal):
            raise _Refusal(f"orbitopt.risk cannot take chance constraint {constraint.name!r} as an exact Gaussian "
                           f"reformulation: {why}")
        return "exact"
    if affine and normal and reformulation == "auto":
        return "exact"
    return "scenario" if reformulation == "scenario" else "cvar"


def _affine_expression(expression: Any, xi: frozenset[str]) -> tuple[bool, str]:
    """Does one item's expression belong to the affine-in-xi grammar, and if not, what broke it."""
    node = expression.tree
    affine, _ = _affine_node(node.body if isinstance(node, ast.Expression) else node, xi)
    return affine, "its expression is not affine in the uncertain parameters it reads"


def _affine_node(node: ast.AST, xi: frozenset[str]) -> tuple[bool, frozenset[str]]:
    """``(affine, uncertain names read)`` for one AST node: constants, names, sums, ``xi`` times or over
    a parameter.
    """
    if isinstance(node, ast.Constant):
        return True, frozenset()
    if isinstance(node, ast.Name):
        return True, {node.id} & xi
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        return True, {node.value.id} & xi
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _affine_node(node.operand, xi)
    if isinstance(node, ast.BinOp):
        left_affine, left_reads = _affine_node(node.left, xi)
        right_affine, right_reads = _affine_node(node.right, xi)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            return left_affine and right_affine, left_reads | right_reads
        if isinstance(node.op, ast.Mult):
            if not left_reads and right_affine:
                return True, right_reads
            if not right_reads and left_affine:
                return True, left_reads
        if isinstance(node.op, ast.Div):
            return left_affine and not right_reads, left_reads | right_reads
    return False, _xi_reads(node, xi)


def _xi_reads(node: ast.AST, xi: frozenset[str]) -> frozenset[str]:
    found = {child.id for child in ast.walk(node) if isinstance(child, ast.Name) and child.id in xi}
    found |= {child.value.id for child in ast.walk(node) if isinstance(child, ast.Subscript)
              and isinstance(child.value, ast.Name) and child.value.id in xi}
    return frozenset(found)


class _Exact:
    """The mean problem and the one-sigma shifts the exact Gaussian reformulation reads, built once per run."""

    def __init__(self, inner: OptimizationProblem, plans: _Plans, wrapper: UncertainProblem):
        laws = {item.name: item.distribution for item in wrapper.uncertainty.parameters}
        axes = sorted({axis for p in plans.constraints if p.mode == "exact" for axis in p.axes})
        base = {axis: float(laws[axis].mean) for axis in axes}
        self.mean = _pinned(inner, base) if any(p.mode == "exact" for p in plans.constraints) else None
        self.shifts = {axis: _pinned(inner, {**base, axis: float(laws[axis].mean) + float(laws[axis].sd)})
                       for axis in axes}


def _pinned(inner: OptimizationProblem, values: Mapping[str, float]) -> OptimizationProblem:
    """``inner`` with every listed parameter pinned to a declared-unit value: a law's mean, or its mean plus
    a sigma.
    """
    names = sorted(values)
    return dc_replace(inner, parameters=with_values(inner.parameters, names, [values[name] for name in names]))


class _RiskFit:
    """The surrogate of one run: per-item plans over a fixed sample, the best point so far, and the scenario

    values behind each point's surrogate.

    The sample is fixed for the run, so this is a deterministic function of the
    extended vector ``x + eta``; one aggregate point costs one IR evaluation per
    drawn scenario, plus the mean and shift evaluations an exact reformulation
    reads. The cache means a backend that asks for objective and constraints at
    one point pays for one aggregate evaluation, as the budget defines it.
    """

    def __init__(self, inner: OptimizationProblem, space: Space, variants: tuple[OptimizationProblem, ...],
                 plans: _Plans, exact: _Exact, tools: Mapping[str, Callable[..., Any]] | None,
                 counter: EvaluationCounter):
        self.inner, self.space, self.tools, self.counter = inner, space, tools, counter
        self.variants, self.plans, self.exact = variants, plans, exact
        self.n = len(variants)
        self.n_vars = len(space.variables)
        self.objective_name = inner.objectives[0].name
        self.sign = -1.0 if inner.objectives[0].sense == "maximize" else 1.0
        self.stored: dict[tuple[float, ...], tuple[tuple[float, ...], float | None]] = {}
        self._cache: dict[tuple[float, ...], Point] = {}
        self.best: Point | None = None
        self._best_key: tuple | None = None

    def __call__(self, vector: Sequence[float]) -> Point:
        key = tuple(float(v) for v in vector)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        self.counter.spend(self.n + self.plans.extras)
        point = self._evaluate(key)
        self._cache[key] = point
        if not point.failed and (self._best_key is None or point.rank() < self._best_key):
            self.best, self._best_key = point, point.rank()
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

    def _failed(self, x: Mapping[str, float], key: tuple[float, ...]) -> Point:
        inf = math.inf
        return Point(dict(x), {}, {}, (inf,), (inf,) * len(self.inner.constraints), False, inf, failed=True,
                     vector=key, band=inf)

    def _evaluate(self, key: tuple[float, ...]) -> Point:
        x = self.space.decode(key[:self.n_vars])
        eta = key[self.n_vars:]
        objective_values: list[float] = []
        residuals: dict[str, list[float]] = {c.name: [] for c in self.inner.constraints}
        for variant in self.variants:
            try:
                ev = variant.evaluate(x, self.tools)
            except EvaluationError as exc:
                self.counter.failures += 1
                self.counter.last_failure = str(exc)
                return self._failed(x, key)
            objective_values.append(float(ev.objectives[self.objective_name]))
            for name, column in residuals.items():
                column.append(float(ev.residuals[name]))
        values: dict[str, float] = {}
        for constraint in self.inner.constraints:
            plan = self.plans.by_name[constraint.name]
            column = residuals[constraint.name]
            if plan.mode == "plain":
                values[constraint.name] = column[0]
            elif plan.mode == "mean":
                values[constraint.name] = math.fsum(column) / self.n
            elif plan.mode == "scenario":
                values[constraint.name] = max(column)
            elif plan.mode == "cvar":
                values[constraint.name] = _surrogate(column, eta[plan.eta], plan.tau)
            else:
                try:
                    mean, sd = self._exact_residual(constraint.name, plan, x)
                except EvaluationError as exc:
                    self.counter.failures += 1
                    self.counter.last_failure = str(exc)
                    return self._failed(x, key)
                values[constraint.name] = mean + plan.z * sd
        plan = self.plans.objective
        if plan.mode == "plain":
            declared = objective_values[0]
        elif plan.mode == "mean":
            declared = math.fsum(objective_values) / self.n
        else:
            declared = self.sign * _surrogate([self.sign * v for v in objective_values], eta[plan.eta], plan.tau)
        f = (self.sign * declared,)
        g = tuple(_finite(values[c.name]) for c in self.inner.constraints)
        violation = sum(max(c.violation(r), 0.0) / c.allowance(1.0)
                        for c, r in zip(self.inner.constraints, g)) if all(map(math.isfinite, g)) else math.inf
        if not any(map(math.isinf, f)):
            self.stored[key] = (tuple(objective_values),
                                eta[plan.eta] if plan.mode == "cvar" else None)
        return Point(x, {self.objective_name: declared}, values, f, g,
                     self.inner.constraints_satisfied(x, values), violation, vector=key,
                     band=band_fraction(self.inner, values))

    def _exact_residual(self, name: str, plan: _ItemPlan, x: Mapping[str, float]) -> tuple[float, float]:
        """The canonical residual's mean and standard deviation at ``x``, from the mean problem and one shift
        per axis.
        """
        mean = float(self.exact.mean.evaluate(x, self.tools).residuals[name])
        total = 0.0
        for axis in plan.axes:
            total += (float(self.exact.shifts[axis].evaluate(x, self.tools).residuals[name]) - mean) ** 2
        return mean, math.sqrt(total)


def _surrogate(values: Sequence[float], eta: float, tau: float) -> float:
    """The Rockafellar-Uryasev surrogate of ``values`` at tail fraction ``tau``: a convex upper bound on the CVaR."""
    return eta + math.fsum(max(0.0, v - eta) for v in values) / (tau * len(values))


def _minimize(fit: _RiskFit, space: Space, x0: Mapping[str, float] | None,
              plan: _Plan) -> tuple[Point | None, int, bool]:
    """One SLSQP minimisation of the surrogate over ``x`` plus the auxiliary ``eta`` variables."""
    from scipy.optimize import minimize

    ineq = [i for i, c in enumerate(fit.inner.constraints) if c.sense != "=="]
    eq = [i for i, c in enumerate(fit.inner.constraints) if c.sense == "=="]
    constraints = []
    if ineq:
        constraints.append({"type": "ineq", "fun": lambda v: [-fit(v).g[i] for i in ineq]})
    if eq:
        constraints.append({"type": "eq", "fun": lambda v: [fit(v).g[i] for i in eq]})
    bounds = _scipy_bounds(space) + [(None, None)] * fit.plans.n_aux
    options: dict[str, Any] = {"ftol": DEFAULT_SLSQP_FTOL}
    if plan.max_backend_iterations is not None:
        options["maxiter"] = plan.max_backend_iterations
    try:
        result = minimize(fit.objective, space.start(x0) + [0.0] * fit.plans.n_aux, method="SLSQP",
                          bounds=bounds, constraints=constraints, options=options)
    except BudgetExhausted:
        raise
    except Exception:
        return fit.best, 0, False
    return fit.best, int(getattr(result, "nfev", 0)), bool(getattr(result, "success", False))


def _scipy_bounds(space: Space) -> list[tuple[float | None, float | None]]:
    return [(lo if math.isfinite(lo) else None, hi if math.isfinite(hi) else None)
            for lo, hi in zip(space.lower, space.upper)]


def _finite(value: float) -> float:
    return value if math.isfinite(value) else math.inf


def _validate(sampler: UncertaintySampler, inner: OptimizationProblem, plans: _Plans, point: Point, seed: int,
              plan: _Plan, counter: EvaluationCounter, tools: Mapping[str, Callable[..., Any]] | None) -> _Validation:
    """An independent Monte Carlo of the reported point: expected objective, its tail, per-constraint violation rates.

    The plain Monte Carlo rows come from their own stream, never reused by the
    fit; the tail numbers are computed in the objective's minimisation sense
    and converted back, so a maximised objective's VaR is its worst-case-ish
    gain, not its loss.
    """
    out = _Validation()
    risk = [p for p in plans.constraints if p.mode not in ("plain", "mean")]
    columns: dict[str, list[float]] = {p.name: [] for p in risk}
    costs: list[float] = []
    for variant in sampler.variants(inner, sampler.cube(seed + 6007, plan.validation_samples, "monte-carlo",
                                                         False)):
        counter.spend(1)
        try:
            ev = variant.evaluate(point.x, tools)
        except EvaluationError:
            out.failures += 1
            continue
        costs.append(float(ev.objectives[inner.objectives[0].name]))
        for p in risk:
            columns[p.name].append(float(ev.residuals[p.name]))
    if not costs:
        return out
    sign = -1.0 if inner.objectives[0].sense == "maximize" else 1.0
    out.expected, sd = spread(costs)
    multiplier = float(_t_multiplier(len(costs) - 1, plan.confidence))
    margin = multiplier * sd / math.sqrt(len(costs))
    out.interval = (out.expected - margin, out.expected + margin)
    alpha = plans.objective.level if plans.objective.mode == "cvar" else plan.report_alpha
    out.var, out.cvar = _tail([sign * v for v in costs], alpha)
    out.var, out.cvar = sign * out.var, sign * out.cvar
    by_name = {c.name: c for c in inner.constraints}
    for p in risk:
        residuals = columns[p.name]
        allowance = by_name[p.name].allowance(inner.verification.constraint_tol)
        k = sum(1 for r in residuals if by_name[p.name].violation(r) > allowance)
        out.violations[p.name] = (k / len(residuals), _clopper_pearson(k, len(residuals), plan.confidence))
        out.violation_counts[p.name] = (k, len(residuals))
    return out


def _tail(values: list[float], alpha: float) -> tuple[float, float]:
    """Empirical VaR and CVaR at level ``alpha`` of the minimisation-sense ``values``: the quantile and its
    tail mean.
    """
    ordered = sorted(values)
    index = max(0, math.ceil(alpha * len(ordered)) - 1)
    tail = ordered[index:]
    return float(ordered[index]), math.fsum(tail) / len(tail)


def _clopper_pearson(k: int, n: int, confidence: float) -> tuple[float, float]:
    """Exact one-sided Clopper-Pearson endpoints for ``k`` violations in ``n`` draws, at ``confidence``."""
    from scipy.stats import beta

    low = 0.0 if k == 0 else min(1.0, max(0.0, float(beta.ppf(1.0 - confidence, k, n - k + 1))))
    high = 1.0 if k == n else min(1.0, max(0.0, float(beta.ppf(confidence, k + 1, n - k))))
    return low, high


def _t_multiplier(dof: int, level: float) -> float:
    """The two-sided Student-t multiplier at ``level``; the normal one when replication cannot estimate a spread."""
    if dof < 1:
        return 1.96
    from scipy.stats import t

    return float(t.ppf((1.0 + level) / 2.0, dof))


def _refused(inner: OptimizationProblem, capability: SolverCapability, structure: ProblemStructure,
             budget: Budget, seed: int, options: Mapping[str, Any], started: float, reason: str,
             termination: Termination = Termination.ERROR, evaluations: int = 0) -> RiskResult:
    """An honest result for a run that produced no point: a refusal, or every evaluation failed."""
    return RiskResult(problem_digest=inner.digest(), solver_id=capability.solver_id, termination=termination,
                      solver_converged=False, constraints_satisfied=False, x={}, objective_values={},
                      constraint_residuals={}, evaluations=evaluations, iterations=0,
                      wall_time_s=time.perf_counter() - started, message=reason, objective=inner.objectives[0].name,
                      confidence_level=float(options.get("confidence", DEFAULT_CONFIDENCE)))


def _reported(inner, wrapper, capability, structure, budget, seed, options, plan, counter, plans, fit, point,
              iterations, converged, stop, error, validation, started) -> RiskResult:  # noqa: PLR0913
    """The result of a run that sampled: the surrogate optimum, the modes that enforced it, and the empirical tail."""
    if point is None or error is not None:
        reason = error or (counter.last_failure if counter.last_failure else
                           "no point produced a value the surrogate could score")
        return _refused(inner, capability, structure, budget, seed, options, started, reason,
                        termination=stop or Termination.ERROR, evaluations=counter.count)
    message = (f"{plan.samples} {plan.method}{' antithetic' if plan.antithetic else ''} samples, validated on "
               f"{plan.validation_samples} Monte Carlo rows; ")
    if stop in (Termination.MAX_EVALUATIONS, Termination.TIMEOUT):
        termination = stop
        message += f"{stop.value.replace('_', ' ')} after {counter.count} evaluations"
    elif not point.feasible:
        termination = Termination.INFEASIBLE
        message += "no surrogate-feasible point was found; reporting the best point seen"
    elif converged:
        termination = Termination.CONVERGED
        message += f"converged in {iterations} function evaluations"
    else:
        termination = Termination.STALLED
        message += (f"the backend stopped at {iterations} evaluations without converging; reporting the best "
                      "point seen")
    if validation.failures:
        message += f"; {validation.failures} validation evaluations undefined"
    data = {"backend": capability.backend,
            "backend_version": str(getattr(sys.modules.get(capability.backend), "__version__", "not imported")),
            "problem_class": structure.problem_class.value, "seed": seed,
            "budget": {k: v for k, v in (("max_evaluations", budget.max_evaluations),
                                         ("max_wall_s", budget.max_wall_s),
                                         ("max_backend_iterations", plan.max_backend_iterations))
                       if v is not None},
            "options": dict(options), "xi": list(wrapper.xi_names), "objective": inner.objectives[0].name,
            "samples": plan.samples, "method": plan.method, "antithetic": plan.antithetic,
            "confidence": plan.confidence, "report_alpha": plan.report_alpha,
            "objective_mode": plans.objective.mode,
            "reformulations": {p.name: p.mode for p in plans.constraints},
             "empirical_violations": {k: v[0] for k, v in validation.violations.items()},
             "violation_certificates": {
                 name: {"empirical_rate": value[0], "certified_violation_lower_bound": value[1][0],
                        "certified_violation_upper_bound": value[1][1], "confidence_level": plan.confidence,
                        "sample_size": validation.violation_counts.get(name, (0, 0))[1]}
                 for name, value in validation.violations.items()},
             "expected_objective": validation.expected, "var": validation.var, "cvar": validation.cvar}
    by_name = {c.name: c for c in inner.constraints}
    recorded = fit.stored.get(point.vector)
    if recorded is not None and recorded[1] is not None:
        data["objective_eta"] = recorded[1]
    constraints = tuple(
        RiskConstraint(name=p.name, operator=p.operator, level=p.level, reformulation=p.mode,
                       residual=float(point.residuals[p.name]),
                       satisfied=by_name[p.name].violation(point.residuals[p.name]) <= by_name[p.name].allowance(
                           inner.verification.constraint_tol),
                       empirical_violation=validation.violations[p.name][0] if p.name in validation.violations
                       else None,
                       violation_interval=validation.violations[p.name][1] if p.name in validation.violations
                       else None)
        for p in plans.constraints)
    return RiskResult(
        problem_digest=inner.digest(), solver_id=capability.solver_id, termination=termination,
        solver_converged=termination is Termination.CONVERGED, constraints_satisfied=point.feasible,
        x=dict(point.x),
        objective_values={k: float(v) for k, v in point.objectives.items() if math.isfinite(v)},
        constraint_residuals={k: float(v) for k, v in point.residuals.items() if math.isfinite(v)},
        evaluations=counter.count, iterations=iterations, wall_time_s=time.perf_counter() - started,
        message=message,
        evidence=Evidence("solver", f"{capability.solver_id} stopped: {termination.value}", data,
                          producer=capability.solver_id, problem_digest=inner.digest()),
        objective=inner.objectives[0].name, xi=tuple(wrapper.xi_names), n_samples=plan.samples,
        validation_samples=plan.validation_samples, method=plan.method, antithetic=plan.antithetic,
        confidence_level=plan.confidence, report_alpha=plan.report_alpha,
        in_sample_objective=float(point.objectives[inner.objectives[0].name]),
        expected_objective=validation.expected, expected_objective_interval=validation.interval,
        var=validation.var, cvar=validation.cvar,
        in_sample_values=recorded[0] if recorded is not None else (), constraints=constraints)
