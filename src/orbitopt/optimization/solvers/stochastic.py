"""What the uncertainty-aware solvers share (E16-03, E16-05): a budget and an E16-02 sampler.

A stochastic solver spends its budget in aggregate points, one per drawn
scenario, so it counts like :class:`base.Evaluator` does but charges a whole
aggregate at once (:class:`EvaluationCounter`). The scenarios themselves come
from :class:`UncertaintySampler`, which turns one law per uncertain parameter
into declared-unit xi rows through the E16-02 kernel: seeded uniforms from
:func:`~orbitopt.uncertainty.unit_cube`, inverted through each law's own
quantile, with the one IR law kind the kernel has no class for, ``exponential``,
inverted from the same uniforms here. A scored item is drawn against a variant
of the embedded problem that carries the draw as its parameter value, so the
IR's unit conversion, tools and feasibility rule apply inside every draw. The
two solvers that consume this — ``orbitopt.saa`` and ``orbitopt.risk`` — differ
only in what they aggregate the rows into.
"""

from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import Any, Callable, Mapping, Sequence

from ..expressions import Expression, ExpressionError, EvaluationError, ToolCall
from ..problem import Budget, OptimizationProblem, Parameter
from ..result import Termination
from ..uncertainty import Operator, UncertainProblem
from .base import BudgetExhausted


class EvaluationCounter:
    """The evaluation budget of one stochastic run, counted in problem evaluations.

    One aggregate point costs one charge per drawn scenario, so a budget stop
    lands between aggregates, never inside one.
    """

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


class UncertaintySampler:
    """The uncertain axes of one problem, sampled through the E16-02 kernel.

    Every axis becomes a kernel random variable stated in the unit the embedded
    problem's parameter declares, over the law the uncertainty section gives it,
    so the inverse CDFs, the support windows and the column layout stay the
    registry's. ``label`` names the consuming solver in the one refusal this
    class can give: a law kind it cannot draw.
    """

    def __init__(self, wrapper: UncertainProblem, inner: OptimizationProblem, label: str = "this solver"):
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
                raise UncertaintyError(f"law kind {law.kind!r} is not one {label} can sample")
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
        return tuple(replace(inner, parameters=with_values(inner.parameters, self.names, row))
                     for row in self.values(u))

    def validate(self, inner: OptimizationProblem, x: Mapping[str, float], seed: int, n: int,
                 confidence: float, tools: Mapping[str, Callable[..., Any]] | None,
                 counter: EvaluationCounter) -> tuple[float, Any] | None:
        """The point's expected objective on ``n`` independent rows, and its interval; ``None`` if all failed.

        The plain Monte Carlo rows are drawn from their own stream, never
        reused by the fit, so this is an unbiased estimate of the quantity the
        optimisation was after.
        """
        from scipy.stats import t

        values, failed = [], 0
        for variant in self.variants(inner, self.cube(seed, n, "monte-carlo", False)):
            counter.spend(1)
            try:
                ev = variant.evaluate(x, tools)
            except EvaluationError:
                failed += 1
                continue
            values.append(float(ev.objectives[inner.objectives[0].name]))
        if not values:
            return None
        mean, sd = spread(values)
        margin = 0.0 if len(values) < 2 else float(t.ppf((1.0 + confidence) / 2.0, len(values) - 1)) * sd \
            / math.sqrt(len(values))
        counter.failures += failed
        return mean, (mean - margin, mean + margin)


def with_values(parameters: tuple[Parameter, ...], names: Sequence[str], row: Sequence[float]) -> tuple[Parameter, ...]:
    """``parameters`` with the ``names`` ones carrying ``row``'s values: one scenario's snapshot."""
    values = dict(zip(names, row))
    return tuple(replace(p, value=float(values[p.name])) if p.name in values else p for p in parameters)


def operators_by_name(wrapper: UncertainProblem) -> dict[str, Operator]:
    """The operator scoring each objective or constraint, by the item's name."""
    model = wrapper.uncertainty
    out = {o.name: o for o in model.constraint_operators}
    out.update({o.name: o for o in model.objective_operators})
    return out


def reads_uncertainty(item: Any) -> frozenset[str]:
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


def spread(values: Sequence[float]) -> tuple[float, float]:
    """The mean of ``values`` and their standard deviation over one degree of freedom; 0.0 for one value."""
    mean = math.fsum(values) / len(values)
    if len(values) < 2:
        return mean, 0.0
    return mean, math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))
