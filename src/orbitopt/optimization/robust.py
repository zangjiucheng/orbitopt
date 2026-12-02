"""Robust convex optimization: exact tractable robust counterparts, with a cutting-plane fallback.

E16-04. An :class:`~orbitopt.optimization.uncertainty.UncertainProblem` whose
items are scored ``worst_case`` asks for

    min_x  max_{xi in U} f(x, xi)   subject to  g_i(x, xi) <= 0  for all xi in U,

and, for a maximized objective, the mirror-image ``max_x min_xi``. For an item
affine in ``x`` and multi-affine in ``xi`` — every robust LP, and every robust
design an SOCP can carry — the inner maximum over the sets of
:mod:`orbitopt.uncertainty.sets` dualizes to an exact finite-dimensional
counterpart, so :func:`build_robust_counterpart` builds that counterpart
instead of sampling scenarios:

==========================  =========================================================  ==========
uncertainty set             worst of ``a0(x) + sum_j xi_j a_j(x)``                       counterpart
==========================  =========================================================  ==========
interval                    ``a0 + c.a + sum_j d_j |a_j|``                               LP
norm-budget, linf, gamma    ``a0 + c.a + min{gamma p + sum_j s_j : s_j + p >= d_j|a_j|}``  LP
norm-budget, l1, no gamma   ``a0 + c.a + max_j d_j |a_j|``                                LP
ellipsoid / l2, no gamma    ``a0 + c.a + || d_j a_j ||_2``                                SOCP
polyhedral (kernel set)     LP duality of the inner max: ``a0 + h'y``, ``W'y = a(x)``     LP
==========================  =========================================================  ==========

Absolute values become auxiliary nonnegative variables between two linear rows
(``rc_v``), the budget dual takes one ``rc_p`` and one ``rc_s`` per axis, the
epigraph variable is ``rc_t``, and a polyhedral dual one ``rc_y`` per axis. The
l2 norm stays a genuine second-order cone: a :class:`Row` whose cone matrix has
rows is a cone constraint, and the SOCP path solves it and then certifies the
KKT system — sufficiency for a convex problem, where the epigraph keeps Slater's
condition open.

When an item is not multi-affine in ``xi`` (``x * exp(xi)`` has no closed-form
dual) but is affine in ``x`` under a substituted scenario, :func:`solve_robust`
switches to outer approximation: the master keeps the closed-form rows that did
dualize plus one linear cut per scenario the oracle has visited, and the oracle
maximizes the item over its set by the kernel set's exact support where the item
is affine in ``xi``, by seeded differential evolution over the set's bounding box
where it is not. The master optimum is a lower bound on the robust optimum at
every round, so ``upper_bound - lower_bound`` on the reported
:class:`RobustSolution` is a gap certificate, not an accident, and the
worst violation drives the next cut.

Everything a counterpart contains is in **declared numerics**: the rows' numbers
are the values the IR's own ``evaluate`` reports (canonical residuals in
``<= 0`` / ``= 0`` form), and the kernel sets attached to a plan are declared
numerics, so the solution's ``x``, objective values and worst-case constraint
residuals line up with ``OptimizationProblem.evaluate`` without a second
conversion. The adversary that re-maximizes the optimum afterwards — the
``analytical`` evidence behind ``independently_verified`` — never reads a
counterpart row: it calls ``problem.evaluate`` with the nominal parameters
overwritten by trial scenarios (box corners, kernel samples, seeded evolution),
accepts only scenarios inside the set, and requires every recorded worst case to
dominate everything it finds.

The LP path calls ``scipy.optimize.linprog`` directly rather than re-dispatching
the counterpart through the registry, because the certificate needs HiGHS'
constraint marginals: for a feasible, bounded counterpart LP,
``|c'x* - (b_ub'y_ub + b_eq'y_eq)|`` is the strong-duality gap, and every
variable bound rides in ``A_ub`` as a row, so no multiplier is hidden in a bound.
Those same artificial bounds absorb a true improving ray, so a solved
counterpart pressed against one (after any cut item has had a round to bound
its own epigraph) is reported as ``UNBOUNDED`` rather than as an optimum; an
infeasible counterpart is HiGHS' own verdict.
numpy and scipy are imported inside functions, so importing this module — and
the solver registry that lists its solver — stays backend-free.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Sequence

from .classify import Form, _Expander
from .errors import InvalidProblemError
from .problem import Budget, Constraint, Objective, OptimizationProblem, Variable, canonical_digest, to_plain
from .result import Evidence, OptimizationResult, Termination
from .solvers.base import OptionSpec, SolverCapability
from .uncertainty import (UncertainProblem, UncertaintyClass, UncertaintySet, classify_uncertainty,
    validate_uncertain_problem)
from .units import parse_unit

SOLVER_ID = "robust-counterpart"
MAX_LP_BOUND = 1e12
"""A counterpart variable without an explicit finite bound gets +/- this: every bound must ride as an LP row for its marginal to enter the certificate, and a solved counterpart pressed against this bound is the unboundedness signal `_solve` reads."""
MAX_BOX_VERTICES = 4096
"""The dimension cap up to which the oracle and the verifier enumerate every box corner: exactness for a modest number of axes."""
MAX_ORACLE_RESTARTS = 3
"""Independent differential-evolution starts per oracle call; the best point inside the set wins."""
PENALTY = 1e9
"""A trial scenario outside the set scores this far below any point inside it, so the oracle cannot win by leaving U."""
DEFAULT_CUTTING_ROUNDS = 40
"""Cutting-plane rounds before the run stops with ``MAX_ITERATIONS``."""
DEFAULT_CUT_TOL = 1e-7
"""The master gap, and the worst violation, that the cutting-plane loop must close to call the answer converged."""
CERT_TOL = 1e-6
"""The strong-duality gap a certified LP answer may carry, relative to ``1 + |objective|``."""


class RobustUnsupportedError(Exception):
    """The problem is well-formed but neither the exact counterpart nor the cutting-plane path can carry it."""


class _NotExact(Exception):
    """Internal: this item has no closed-form robust counterpart; the cutting-plane path may still run."""


def _scale(unit: str) -> float:
    return parse_unit(unit).scale


def _axes(up: UncertainProblem) -> dict[str, float]:
    """The declared unit scale of every uncertain parameter, by name."""
    scales = {p.name: _scale(p.unit) for p in up.problem.parameters}
    return {name: scales[name] for name in up.xi_names}


def _nominal(up: UncertainProblem) -> dict[str, float]:
    """Each uncertain parameter's nominal value, in its declared unit."""
    return {p.name: float(p.value) for p in up.problem.parameters}


def _problem_at(up: UncertainProblem, xi: Mapping[str, float]) -> OptimizationProblem:
    """``up.problem`` with the uncertain parameters' declared values overwritten by ``xi``.

    The oracle and the verifier run through this problem's ``evaluate``: a path
    from the answer back to the expression that never reads a counterpart row.
    """
    parameters = tuple(replace(p, value=float(xi[p.name])) if p.name in xi else p
                       for p in up.problem.parameters)
    return replace(up.problem, parameters=parameters)


def _signed(up: UncertainProblem, kind: str, item: Objective | Constraint, flip: bool = False) -> float:
    """The sign turning ``item``'s reported value into the quantity the adversary maximizes.

    The canonical constraint residual already carries the ``>=`` flip; a
    worst-case equality attacks it from both sides, and ``flip`` asks for the
    mirrored side. A maximized objective is minimized, so it is negated.
    """
    sign = -1.0 if kind == "objective" and item.sense == "maximize" else 1.0
    if kind == "constraint" and item.sense == ">=":
        sign = -sign
    return -sign if flip else sign


@dataclass(frozen=True)
class Affine:
    """``constant + sum(name: coef)``, in the declared units of the item it came from."""

    constant: float = 0.0
    terms: Mapping[str, float] = field(default_factory=dict)

    def value(self, x: Mapping[str, float]) -> float:
        return self.constant + sum(c * x.get(n, 0.0) for n, c in self.terms.items())

    def source(self) -> str:
        parts = [f"{self.constant:.12g}"] if self.terms or self.constant != 0.0 else []
        parts += [f"{c:+.12g}*{n}" for n, c in sorted(self.terms.items())]
        return " ".join(parts) or "0"

    def offset(self, delta: float) -> "Affine":
        return Affine(self.constant + delta, self.terms)

    def scaled(self, factor: float) -> "Affine":
        return Affine(self.constant * factor, {n: c * factor for n, c in self.terms.items()})

    def negated(self) -> "Affine":
        return Affine(-self.constant, {n: -c for n, c in self.terms.items()})

    def with_terms(self, extra: Mapping[str, float]) -> "Affine":
        terms = dict(self.terms)
        for n, c in extra.items():
            terms[n] = terms.get(n, 0.0) + c
        return Affine(self.constant, {n: c for n, c in terms.items() if c})

    def plus(self, other: "Affine") -> "Affine":
        return self.with_terms(other.terms).offset(other.constant)


@dataclass(frozen=True)
class Row:
    """One counterpart constraint ``affine(x) + ||offsets + matrix @ x||_2 <= 0`` (or ``= 0``).

    A row whose cone matrix has rows is a second-order cone; every other row is
    affine. ``item`` names the IR item the row protects (``objective/<name>`` or
    ``constraint/<name>``), and for an attacked constraint the main row's value
    is exactly its worst-case canonical residual.
    """

    name: str
    affine: Affine
    norm: tuple[tuple[float, ...], tuple[tuple[tuple[str, float], ...], ...]] | None = None
    equality: bool = False
    item: str = ""

    @property
    def conic(self) -> bool:
        return bool(self.norm and self.norm[1])

    def value(self, x: Mapping[str, float]) -> float:
        out = self.affine.value(x)
        if self.conic:
            total = 0.0
            for offset, term in zip(self.norm[0], self.norm[1]):
                linear = offset + sum(c * x.get(n, 0.0) for n, c in term)
                total += linear * linear
            out += math.sqrt(total)
        return out

    def source(self) -> str:
        cone = ""
        if self.conic:
            inner = " + ".join(f"({Affine(o, dict(m)).source()})^2" for o, m in zip(*self.norm))
            cone = f" + sqrt({inner})"
        return f"{self.affine.source()}{cone} {'=' if self.equality else '<='} 0"


class _NormBall:
    """A declared-numerics ball ``{xi : ||(xi - centre) / radius||_norm <= 1}``, optionally axis-budgeted.

    :mod:`orbitopt.uncertainty.sets` carries a box, an ellipsoid and the
    l-infinity budget; the IR's remaining ``norm-budget`` sets (l1, and l2 with
    or without a budget) are exactly these balls, and this duck-typed set
    completes the kernel family under the same ``contains`` / ``support`` /
    ``worst_case`` / ``sample`` contract, so the oracle and the verifier treat
    every declared set one way. The worst case of a linear objective: one
    vertex for an l1 ball (a cardinality budget cannot cut into a single
    vertex, so ``gamma`` changes nothing there), the top-``gamma`` weighted
    axes for a budgeted l2 ball, every axis for the plain ball.
    """

    KIND = "norm-ball"

    def __init__(self, centre: Sequence[float], radius: Sequence[float], norm: str, gamma: int | None = None):
        self.centre = tuple(float(v) for v in centre)
        self.radius = tuple(float(v) for v in radius)
        self.norm = norm
        self.gamma = gamma

    @property
    def dimension(self) -> int:
        return len(self.centre)

    def contains(self, xi: Sequence[float], tol: float = 1e-9) -> bool:
        z = [(float(v) - c) / r for v, c, r in zip(xi, self.centre, self.radius)]
        moved = sum(1 for t in z if abs(t) > tol)
        over = math.sqrt(sum(t * t for t in z)) if self.norm == "l2" else sum(abs(t) for t in z)
        return over <= 1.0 + tol and (self.gamma is None or moved <= self.gamma + tol)

    def support(self, direction: Sequence[float]) -> float:
        return sum(d * v for d, v in zip(direction, self.worst_case(direction)))

    def worst_case(self, direction: Sequence[float]) -> tuple[float, ...]:
        """The scenario maximizing ``direction . xi`` over the set."""
        weight = [abs(d) * r for d, r in zip(direction, self.radius)]
        if self.norm == "l1":
            j = max(range(len(weight)), key=weight.__getitem__) if any(weight) else -1
            return tuple(cc + (r * math.copysign(1.0, d) if i == j and d else 0.0)
                         for i, (cc, r, d) in enumerate(zip(self.centre, self.radius, direction)))
        keep = range(len(weight)) if self.gamma is None else sorted(
            range(len(weight)), key=lambda i: -weight[i])[:int(self.gamma)]
        keep = [i for i in keep if weight[i] > 0.0]
        total = math.sqrt(sum(weight[i] ** 2 for i in keep))
        if total == 0.0:
            return tuple(self.centre)
        return tuple(cc + (r * r * d / total if i in keep else 0.0)
                     for i, (cc, r, d) in enumerate(zip(self.centre, self.radius, direction)))

    def sample(self, n: int, seed: int = 0):
        import numpy as np

        rng = np.random.default_rng(int(seed))
        d = self.dimension
        centre, radius = np.asarray(self.centre), np.asarray(self.radius)
        out = []
        while len(out) < int(n):
            raw = rng.normal(size=(4 * int(n), d))
            norm = np.abs(raw).sum(axis=1) if self.norm == "l1" else np.linalg.norm(raw, axis=1)
            raw *= rng.random(4 * int(n)) ** (1.0 / d) / np.where(norm > 0, norm, 1.0)[:, None]
            out.extend((centre + raw * radius).tolist())
        return np.asarray(out[:int(n)])


def _kernel_of(up: UncertainProblem, ir_set: UncertaintySet,
               kernel_sets: Mapping[str, Any] | None) -> tuple[Any, list[float], list[float]]:
    """``(declared kernel set, declared centres, declared per-axis deviations)`` for an IR set.

    Deviations are in each axis' declared unit: an interval half-width, or
    ``radius * weight`` for the ball and budget sets — an absent weight is the
    axis' own unit, which is what makes ``radius`` dimensionless. A degenerate
    interval axis (``lower == upper``) keeps deviation zero: the rows then take
    no auxiliary for it and the centre is the value it is pinned to, so an
    interval set dualizes through a budgeted kernel (radius zero pins its axis)
    rather than a ``BoxSet``, which forbids empty extents. An explicit
    ``kernel_sets`` entry overrides the derived kernel and is taken as the truth
    of the set — the way a ``PolyhedralSet``, which the IR does not model,
    enters a robust counterpart at all.
    """
    axes = _axes(up)
    nominal = _nominal(up)
    names = list(ir_set.names)
    if ir_set.kind == "interval":
        centre = [(float(lo) + float(hi)) / 2.0 for lo, hi in zip(ir_set.lower, ir_set.upper)]
        dev = [(float(hi) - float(lo)) / 2.0 for lo, hi in zip(ir_set.lower, ir_set.upper)]
    else:
        centre = [float(c) if c is not None else float(nominal[n]) for n, c in zip(names, ir_set.center or ())] \
            if ir_set.center is not None else [float(nominal[n]) for n in names]
        weights = list(ir_set.weights) if ir_set.weights is not None else None
        dev = [float(ir_set.radius) * (weights[i] if weights else axes[names[i]]) for i in range(len(names))]
    if kernel_sets and ir_set.name in kernel_sets:
        return kernel_sets[ir_set.name], centre, dev
    from orbitopt.uncertainty.sets import BudgetedSet, EllipsoidalSet
    if ir_set.kind == "interval":
        return BudgetedSet(centre=tuple(centre), radius=tuple(dev), gamma=float(len(names))), centre, dev
    if ir_set.kind == "ellipsoid" or (ir_set.kind == "norm-budget" and ir_set.norm == "l2"
                                      and ir_set.gamma is None):
        shape = tuple(tuple(dev[i] * dev[j] if i == j else 0.0 for j in range(len(names)))
                      for i in range(len(names)))
        return EllipsoidalSet(centre=tuple(centre), shape=shape), centre, dev
    if ir_set.kind == "norm-budget" and ir_set.norm == "linf":
        return (BudgetedSet(centre=tuple(centre), radius=tuple(dev),
                            gamma=float(ir_set.gamma if ir_set.gamma is not None else len(names))), centre, dev)
    return _NormBall(centre, dev, ir_set.norm, ir_set.gamma), centre, dev


def _bounds_of(kernel) -> tuple[list[float], list[float]]:
    """A bounding box of a kernel set, in declared numerics, for the differential-evolution oracle."""
    from orbitopt.uncertainty.sets import BoxSet, BudgetedSet, EllipsoidalSet, PolyhedralSet
    if isinstance(kernel, BoxSet):
        return list(kernel.lower), list(kernel.upper)
    if isinstance(kernel, BudgetedSet):
        return [c - r for c, r in zip(kernel.centre, kernel.radius)], \
               [c + r for c, r in zip(kernel.centre, kernel.radius)]
    if isinstance(kernel, EllipsoidalSet):
        shape = kernel.shape
        return [c - math.sqrt(shape[i][i]) for i, c in enumerate(kernel.centre)], \
               [c + math.sqrt(shape[i][i]) for i, c in enumerate(kernel.centre)]
    if isinstance(kernel, _NormBall):
        return [c - r for c, r in zip(kernel.centre, kernel.radius)], \
               [c + r for c, r in zip(kernel.centre, kernel.radius)]
    if isinstance(kernel, PolyhedralSet):
        low, high = kernel._bounding_box()
        return list(low), list(high)
    raise RobustUnsupportedError(f"kernel set {type(kernel).__name__} offers no bounding box to search")


def _expand_item(up: UncertainProblem, item: Objective | Constraint) -> dict:
    """The exact rational polynomial of ``item``: variables and xi axes carry their unit scale, fixed parameters their SI value.

    The caller divides the coefficients by the item's unit scale, so the
    polynomial at declared numerics is the expression's value in the item's own
    unit. Raises ``_NotExact`` for a tool call or an expansion that leaves an
    opaque atom (a non-polynomial in the axes, or an expansion so large the
    classifier boxed it away).
    """
    from .expressions import ToolCall
    if isinstance(item.expression, ToolCall):
        raise _NotExact(f"{item.name}: a tool call cannot be dualized")
    problem = getattr(up, "problem", up)
    axes = set(getattr(up, "xi_names", ()))
    variables = {v.name: _scale(v.unit) for v in problem.variables}
    if axes:
        variables.update(_axes(up))
    parameters = {p.name: p.value * _scale(p.unit) for p in problem.parameters if p.name not in axes}
    try:
        poly = _Expander(variables, parameters).expand(item.expression.tree)
    except KeyError as exc:
        raise _NotExact(f"{item.name}: unknown name {exc} in the expression") from None
    except InvalidProblemError as exc:
        raise _NotExact(f"{item.name}: {exc}") from None
    if any(str(name).startswith("@") for mono in poly for name, _ in mono):
        raise _NotExact(f"{item.name}: the expansion left an opaque atom")
    return poly


def _rhs_offset(up: UncertainProblem, item: Objective | Constraint, kind: str, flip: bool) -> float:
    """The right-hand side folded into the canonical form: ``sign * -rhs``, in the item's declared numerics."""
    return _signed(up, kind, item, flip) * -float(item.rhs) if isinstance(item, Constraint) else 0.0


def _split_item(up: UncertainProblem, item: Objective | Constraint, kind: str, flip: bool = False
                ) -> tuple[Affine, dict[str, Affine]]:
    """The robust split ``(a0, {xi_j: a_j})`` of ``item``'s signed residual: ``a0 + sum_j xi_j a_j``.

    The signed residual is what the adversary maximizes: the canonical
    constraint residual (right-hand side folded into ``a0``), or the objective
    negated when it is maximized. Declared numerics throughout; raises
    ``_NotExact`` unless the item is affine in ``x`` and multi-affine in the
    axes, which is what closed-form dualization needs.
    """
    poly = _expand_item(up, item)
    axes = set(up.xi_names)
    sign = _signed(up, kind, item, flip)
    item_scale = _scale(item.unit)
    a0 = Affine(0.0, {})
    per_xi: dict[str, Affine] = {}
    for mono, coef in poly.items():
        xi_name, x_name = None, None
        ok = True
        for name, power in mono:
            if name in axes:
                if power != 1 or xi_name is not None:
                    ok = False
                    break
                xi_name = name
            else:
                if power > 1 or x_name is not None:
                    ok = False
                    break
                x_name = name
        if not ok:
            raise _NotExact(f"{item.name}: monomial {dict(mono)} is not affine in x / multi-affine in xi")
        value = float(coef) * sign / item_scale
        piece = Affine(0.0, {x_name: value}) if x_name else Affine(value, {})
        if xi_name is None:
            a0 = a0.plus(piece)
        else:
            per_xi[xi_name] = per_xi.get(xi_name, Affine(0.0, {})).plus(piece)
    return a0.offset(_rhs_offset(up, item, kind, flip)), per_xi


def _nominal_affine(up: UncertainProblem, item: Objective | Constraint, kind: str, flip: bool = False) -> Affine:
    """The signed residual of ``item`` at the current parameter values, as an affine form in ``x``.

    The cutting-plane master-row test and builder: with a scenario substituted
    into the parameters, an item surviving this is affine in ``x`` and its row
    can join the LP master whatever it looks like in ``xi``.
    """
    poly = _expand_item(up, item)
    sign = _signed(up, kind, item, flip)
    item_scale = _scale(item.unit)
    out = Affine(0.0, {})
    for mono, coef in poly.items():
        if len(mono) > 1 or (mono and mono[0][1] > 1):
            raise _NotExact(f"{item.name}: not affine in x at this scenario")
        value = float(coef) * sign / item_scale
        out = out.plus(Affine(0.0, {mono[0][0]: value}) if mono else Affine(value, {}))
    return out.offset(_rhs_offset(up, item, kind, flip))


@dataclass(frozen=True)
class CounterpartPlan:
    """The deterministic counterpart of an uncertain problem, and everything needed to read it back.

    ``variables`` are the IR variables (declared bounds and unit) followed by
    the counterpart's auxiliaries (unit-free); ``rows`` are the robust
    constraints, attacked items first; ``worst_items`` lists ``(kind, name)``
    for every attacked item in row order; ``main_rows`` maps each such key to
    the row whose value is that item's worst-case canonical residual (its
    mirrored partner for a worst-case equality carries the ``_n`` suffix);
    ``cut_items`` lists attacked items with no closed form whose rows the
    cutting-plane loop appends; ``epigraph`` names the objective variable the
    minimization drives; ``kernel_sets`` maps each uncertainty-set name to the
    declared-numerics kernel set its rows were dualized from; ``styles`` names
    the dual form per attacked item.
    """

    variables: tuple[Variable, ...]
    rows: tuple[Row, ...]
    worst_items: tuple[tuple[str, str], ...]
    epigraph: str | None
    kernel_sets: Mapping[str, Any]
    styles: Mapping[str, str]
    main_rows: Mapping[str, str]
    cut_items: tuple[tuple[str, str], ...] = ()
    linearized: frozenset = frozenset()
    vertex_items: frozenset = frozenset()
    """Cut items convex in ``xi`` over a set that is its own bounding box: their worst case sits on a corner."""

    def digest(self) -> str:
        """A canonical digest of the counterpart itself: its variables and rows, not the IR document."""
        return canonical_digest({
            "variables": [{"name": v.name, "lower": v.lower, "upper": v.upper} for v in self.variables],
            "rows": [{"name": r.name, "constant": r.affine.constant, "terms": dict(r.affine.terms),
                      "norm": None if r.norm is None else [list(r.norm[0]), [dict(m) for m in r.norm[1]]],
                      "equality": r.equality, "item": r.item} for r in self.rows],
            "epigraph": self.epigraph,
            "worst_items": [list(w) for w in self.worst_items],
        })


def build_robust_counterpart(up: UncertainProblem,
                             kernel_sets: Mapping[str, Any] | None = None) -> CounterpartPlan:
    """The exact robust counterpart of ``up``, or :class:`RobustUnsupportedError`.

    Every item scored ``worst_case`` is dualized in closed form (the table at
    the top of this module); an item whose expression is not affine in ``x`` and
    multi-affine in the axes, or an unsupported operator (a quantile, a moment —
    anything that is not a worst case), raises: the counterpart this builds is
    exact and finite, and :func:`solve_robust` is the entry point that falls
    back to cutting-plane rounds instead. The result is unit-free: rows
    evaluate to canonical declared residuals, and the attached kernel sets live
    in the same declared numerics. Polyhedral protection — which the IR does
    not model — enters through ``kernel_sets``, whose ``PolyhedralSet`` is
    taken as the truth of the named set and dualized by LP duality into
    ``rc_y`` rows.
    """
    errors = validate_uncertain_problem(up)
    if errors:
        raise InvalidProblemError(errors)
    _require_worst_case(up)
    return _build(up, kernel_sets, exact_only=True)


def _require_worst_case(up: UncertainProblem) -> None:
    """Refuse a problem whose operators ask for something other than a worst case or a deterministic value."""
    extra = set(classify_uncertainty(up).classes) - {UncertaintyClass.WORST_CASE, UncertaintyClass.DETERMINISTIC}
    if extra:
        raise RobustUnsupportedError("robust counterparts implement worst_case scoring only, not "
                                     + " and ".join(sorted(c.value for c in extra)))
    for ops, kind in ((up.uncertainty.objective_operators, "objective"),
                      (up.uncertainty.constraint_operators, "constraint")):
        for op in ops:
            if op.operator not in ("worst_case", "identity"):
                raise RobustUnsupportedError(f"the {kind} {op.name!r} is scored {op.operator!r}; "
                                             "a robust counterpart needs worst_case or identity")


class _Aux:
    """Unique auxiliary variable names ``rc_*`` that never collide with an IR name."""

    def __init__(self, taken: set[str]):
        self.taken = taken
        self.n = 0

    def fresh(self, prefix: str) -> str:
        while True:
            self.n += 1
            name = f"{prefix}{self.n}"
            if name not in self.taken:
                self.taken.add(name)
                return name


def _worst_rows(rows: list[Row], extra_vars: list[Variable], ir_set: UncertaintySet, kernel,
                a0: Affine, per_xi: Mapping[str, Affine], centre: Sequence[float], dev: Sequence[float],
                aux: _Aux, offset: Affine, tag: str) -> str:
    """Append exact counterpart rows for ``worst_xi (a0 + sum_j xi_j a_j) + offset <= 0``; return the dual style.

    Every axis present in the item contributes its centre to the constant part;
    a pinned axis (zero deviation) stops there, a movable one adds its worst
    deviation: the box dual with one ``rc_v`` per axis, the budget dual with one
    ``rc_p`` and one ``rc_s`` per axis, the l1-ball dual with one shared
    ``rc_v``, the ellipsoid cone as a cone row, and the polyhedral kernel's LP
    dual with one ``rc_y`` per axis. The main row is named ``rc_{tag}`` and its
    value at any point is the worst canonical residual.
    """
    names = list(ir_set.names)
    present = [n for n in names if n in per_xi]
    if getattr(kernel, "KIND", "") == "polyhedral":
        # A polyhedron bounds the raw axis, not an offset from a centre: its dual row is a0 + h'y.
        return _polyhedral_rows(rows, extra_vars, kernel, a0, per_xi, names, aux, offset, tag)
    base = a0
    for name in present:
        base = base.plus(per_xi[name].scaled(centre[names.index(name)]))
    gamma = ir_set.gamma
    full_box = ir_set.kind == "interval" or (ir_set.kind == "norm-budget" and ir_set.norm == "linf"
                                             and (gamma is None or int(gamma) >= len(present)))
    if full_box:
        total = base
        for name in present:
            d = dev[names.index(name)]
            if d <= 0.0:
                continue
            v = aux.fresh("rc_v")
            aj = per_xi[name]
            rows.append(Row(f"rc_{tag}_{v}_a", aj.with_terms({v: -1.0}), item=f"rc_{tag}"))
            rows.append(Row(f"rc_{tag}_{v}_b", aj.negated().with_terms({v: -1.0}), item=f"rc_{tag}"))
            extra_vars.append(Variable(v, "continuous", 0.0, MAX_LP_BOUND, unit=""))
            total = total.with_terms({v: d})
        rows.append(Row(f"rc_{tag}", total.plus(offset), item=f"rc_{tag}"))
        return "box"
    if ir_set.kind == "norm-budget" and ir_set.norm == "linf":
        p = aux.fresh("rc_p")
        total = base
        for name in present:
            d = dev[names.index(name)]
            if d <= 0.0:
                continue
            s = aux.fresh("rc_s")
            aj = per_xi[name].scaled(d)
            rows.append(Row(f"rc_{tag}_{s}_a", aj.negated().with_terms({p: -1.0, s: -1.0}), item=f"rc_{tag}"))
            rows.append(Row(f"rc_{tag}_{s}_b", aj.with_terms({p: -1.0, s: -1.0}), item=f"rc_{tag}"))
            extra_vars.append(Variable(s, "continuous", 0.0, MAX_LP_BOUND, unit=""))
            total = total.with_terms({s: 1.0})
        extra_vars.append(Variable(p, "continuous", 0.0, MAX_LP_BOUND, unit=""))
        rows.append(Row(f"rc_{tag}", total.with_terms({p: float(gamma)}).plus(offset), item=f"rc_{tag}"))
        return "budget"
    if ir_set.kind == "norm-budget" and ir_set.norm == "l1" and gamma is None:
        v = aux.fresh("rc_v")
        extra_vars.append(Variable(v, "continuous", 0.0, MAX_LP_BOUND, unit=""))
        for name in present:
            d = dev[names.index(name)]
            if d <= 0.0:
                continue
            aj = per_xi[name].scaled(d)
            rows.append(Row(f"rc_{tag}_{v}_a", aj.with_terms({v: -1.0}), item=f"rc_{tag}"))
            rows.append(Row(f"rc_{tag}_{v}_b", aj.negated().with_terms({v: -1.0}), item=f"rc_{tag}"))
        rows.append(Row(f"rc_{tag}", base.with_terms({v: 1.0}).plus(offset), item=f"rc_{tag}"))
        return "l1-ball"
    if ir_set.kind == "ellipsoid" or (ir_set.kind == "norm-budget" and ir_set.norm == "l2" and gamma is None):
        offsets, matrix = [], []
        for name in present:
            d = dev[names.index(name)]
            if d <= 0.0:
                continue
            aj = per_xi[name]
            offsets.append(d * aj.constant)
            matrix.append(tuple((n, d * coef) for n, coef in aj.terms.items()))
        rows.append(Row(f"rc_{tag}", base.plus(offset), norm=(tuple(offsets), tuple(matrix)), item=f"rc_{tag}"))
        return "ellipsoid" if ir_set.kind == "ellipsoid" else "l2-ball"
    raise _NotExact(f"{ir_set.name}: norm {ir_set.norm!r} with gamma {gamma} has no closed-form dual")


def _polyhedral_rows(rows: list[Row], extra_vars: list[Variable], kernel, base: Affine,
                     per_xi: Mapping[str, Affine], names: Sequence[str], aux: _Aux, offset: Affine,
                     tag: str) -> str:
    """LP-dual rows for the worst case over ``{xi : W xi <= h}``: ``a0 + h'y`` with ``W'y = a(x)``, ``y >= 0``.

    The inner ``max`` of ``sum_j xi_j a_j(x)`` over a polyhedron is the LP
    dual ``min h'y s.t. W'y = a(x), y >= 0``; strong LP duality makes the pair
    exact, and the ``= 0`` rows tie the multiplier vector to the item's linear
    scenario part at every master iterate.
    """
    a, h = kernel.coefficients, kernel.bounds
    y_names = [aux.fresh("rc_y") for _ in range(len(names))]
    for y in y_names:
        extra_vars.append(Variable(y, "continuous", 0.0, MAX_LP_BOUND, unit=""))
    for j, name in enumerate(names):
        aj = per_xi.get(name, Affine(0.0, {}))
        row = aj.negated()
        for k, y in enumerate(y_names):
            if a[k][j]:
                row = row.with_terms({y: float(a[k][j])})
        rows.append(Row(f"rc_{tag}_y{j}", row, equality=True, item=f"rc_{tag}"))
    main = base
    for k, y in enumerate(y_names):
        if h[k]:
            main = main.with_terms({y: float(h[k])})
    rows.append(Row(f"rc_{tag}", main.plus(offset), item=f"rc_{tag}"))
    return "polyhedral"


def _build(up: UncertainProblem, kernel_sets: Mapping[str, Any] | None, exact_only: bool) -> CounterpartPlan:
    """Assemble the counterpart: closed-form rows where they exist, cut items for the loop where they do not."""
    problem = up.problem
    if len(problem.objectives) != 1:
        raise RobustUnsupportedError("a robust solve takes exactly one objective")
    if any(v.kind != "continuous" for v in problem.variables):
        raise RobustUnsupportedError("a robust counterpart takes continuous variables only")
    objective = problem.objectives[0]
    op = up.operator_for("objective", objective.name)
    attacked_objective = op is not None and op.operator == "worst_case"
    epigraph = _Aux({v.name for v in problem.variables} | {p.name for p in problem.parameters}).fresh("rc_t") \
        if attacked_objective else None
    aux = _Aux({v.name for v in problem.variables} | {p.name for p in problem.parameters}
               | ({epigraph} if epigraph else set()))
    rows: list[Row] = []
    extra_vars: list[Variable] = []
    styles: dict[str, str] = {}
    worst_items: list[tuple[str, str]] = []
    cut_items: list[tuple[str, str]] = []
    linearized: set[str] = set()
    vertex_items: set[str] = set()
    main_rows: dict[str, str] = {}
    kernels: dict[str, Any] = {}
    unsupported: list[str] = []

    def emit(kind: str, item: Objective | Constraint, tag: str) -> None:
        key = f"{kind}/{item.name}"
        item_op = up.operator_for(kind, item.name)
        if item_op is None or item_op.operator == "identity":
            aff = _nominal_affine(up, item, kind)
            equality = kind == "constraint" and item.sense == "=="
            rows.append(Row(f"rc_{tag}", aff, equality=equality, item=key))
            if equality:
                rows.append(Row(f"rc_{tag}_n", aff.negated(), equality=True, item=key))
            styles[key] = "nominal"
            return
        worst_items.append((kind, item.name))
        ir_set = up.uncertainty.set_named(item_op.set)
        if ir_set is None:
            raise RobustUnsupportedError(f"the operator on {key} names set {item_op.set!r}, which is not declared")
        kernel, centre, dev = _kernel_of(up, ir_set, kernel_sets)
        kernels[ir_set.name] = kernel
        offset = Affine(0.0, {epigraph: -1.0}) if kind == "objective" else Affine(0.0, {})
        mirrored = kind == "constraint" and item.sense == "=="
        try:
            for flip, suffix in ((False, ""), (True, "n")) if mirrored else ((False, ""),):
                a0, per_xi = _split_item(up, item, kind, flip)
                style = _worst_rows(rows, extra_vars, ir_set, kernel, a0, per_xi, centre, dev, aux, offset,
                                    tag + suffix)
                if style in ("ellipsoid", "l2-ball") and flip:
                    unsupported.append(f"{key}: a worst-case equality under a conic dual would need a rotated cone")
            styles[key] = style
            main_rows[key] = f"rc_{tag}"
        except _NotExact:
            if exact_only:
                raise RobustUnsupportedError(f"{key}: no closed-form robust counterpart") from None
            try:
                _nominal_affine(_problem_at(up, _nominal(up)), item, kind)
            except _NotExact:
                if not _probe_convex(up, item, kind):
                    raise RobustUnsupportedError(
                        f"{key}: neither multi-affine in xi nor numerically convex in x: no valid cut exists") \
                    from None
                linearized.add(key)
            cut_items.append((kind, item.name))
            if not mirrored and _corners_exact(up, item, kind, ir_set, kernel):
                vertex_items.add(key)
            styles[key] = "cutting-plane-linear" if key in linearized else "cutting-plane"

    emit("objective", objective, "obj")
    for i, constraint in enumerate(problem.constraints):
        emit("constraint", constraint, f"c{i}")
    if unsupported:
        raise RobustUnsupportedError(unsupported[0])
    variables = list(problem.variables)
    if epigraph:
        variables.append(Variable(epigraph, "continuous", -MAX_LP_BOUND, MAX_LP_BOUND, unit=""))
    variables.extend(extra_vars)
    return CounterpartPlan(tuple(variables), tuple(rows), tuple(worst_items), epigraph, kernels, styles,
                           main_rows, tuple(cut_items), frozenset(linearized), frozenset(vertex_items))


def _objective_affine(up: UncertainProblem, plan: CounterpartPlan) -> Affine:
    """The master's objective as an affine form to minimize: the epigraph, or the nominal objective itself."""
    if plan.epigraph:
        return Affine(0.0, {plan.epigraph: 1.0})
    objective = up.problem.objectives[0]
    row = next(r for r in plan.rows if r.name == "rc_obj")
    sign = -1.0 if objective.sense == "maximize" else 1.0
    return row.affine.scaled(sign)


def _lp_pack(plan: CounterpartPlan, rows: Sequence[Row], objective: Affine):
    """``(c, A_ub, b_ub, b_names, A_eq, b_eq, e_names)`` of every row plus one ``A_ub`` row per variable bound.

    Bounds enter as rows, not as linprog bounds, so their multipliers join the
    dual certificate; a variable without a finite bound carries none and the LP
    itself decides whether the counterpart is then unbounded.
    """
    import numpy as np

    names = [v.name for v in plan.variables]
    index = {n: i for i, n in enumerate(names)}
    c = np.zeros(len(names))
    for n, coef in objective.terms.items():
        c[index[n]] += coef
    ub_rows, ub_rhs, b_names, eq_rows, eq_rhs, e_names = [], [], [], [], [], []

    def add(aff: Affine, equality: bool, rhs: float, name: str) -> None:
        vec = np.zeros(len(names))
        for n, coef in aff.terms.items():
            vec[index[n]] = coef
        if equality:
            eq_rows.append(vec)
            eq_rhs.append(rhs)
            e_names.append(name)
        else:
            ub_rows.append(vec)
            ub_rhs.append(rhs)
            b_names.append(name)

    for row in rows:
        if row.conic:
            raise _NotExact(f"row {row.name} is a cone: the master is not an LP")
        add(row.affine, row.equality, -row.affine.constant, row.name)
    for v in plan.variables:
        if v.lower is not None:
            add(Affine(0.0, {v.name: -1.0}), False, -float(v.lower), f"lb/{v.name}")
        if v.upper is not None:
            add(Affine(0.0, {v.name: 1.0}), False, float(v.upper), f"ub/{v.name}")
    return (c, (np.array(ub_rows) if ub_rows else None), (np.array(ub_rhs) if ub_rows else None), b_names,
            (np.array(eq_rows) if eq_rows else None), (np.array(eq_rhs) if eq_rows else None), e_names)


def _lp_solve(plan: CounterpartPlan, rows: Sequence[Row], objective: Affine) -> dict:
    """Solve a counterpart LP and read its HiGHS marginals; ``{status, x, fun, y, gap}``.

    ``y`` maps each row name — counterpart rows and bound rows, ``lb/``/``ub/``
    prefixed — to its marginal; ``gap`` is ``|c'x* - (b_ub'y_ub + b_eq'y_eq)|``,
    the strong-duality residual of the primal-dual pair.
    """
    import numpy as np
    from scipy.optimize import linprog

    c, a_ub, b_ub, b_names, a_eq, b_eq, e_names = _lp_pack(plan, rows, objective)
    result = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                     bounds=[(None, None)] * c.size, method="highs")
    if result.status == 2:
        return {"status": "infeasible", "message": result.message}
    if result.status == 3:
        return {"status": "unbounded", "message": result.message}
    if result.status != 0:
        return {"status": "error", "message": f"HiGHS reported status {result.status}: {result.message}"}
    y_ub = np.asarray(result.ineqlin.marginals, dtype=float)
    y_eq = np.asarray(result.eqlin.marginals, dtype=float)
    dual = float(b_ub @ y_ub) if b_ub is not None else 0.0
    if b_eq is not None:
        dual += float(b_eq @ y_eq)
    return {"status": "optimal", "x": [float(v) for v in result.x], "fun": float(result.fun),
            "y": dict(zip(b_names, (float(v) for v in y_ub)), **{n: float(v) for n, v in zip(e_names, y_eq)}),
            "gap": abs(float(result.fun) - dual)}


def _slsqp_solve(plan: CounterpartPlan, rows: Sequence[Row], objective: Affine, x0: list[float],
                 maxiter: int) -> dict:
    """Solve a conic counterpart with SLSQP; ``{status, x, fun, message}`` plus the raw KKT material.

    The problem is convex (affine data, second-order cones, a linear
    objective), so a KKT point is optimal; ``_kkt_certificate`` below checks
    the system that the solver leaves behind.
    """
    from scipy.optimize import minimize

    index = {v.name: i for i, v in enumerate(plan.variables)}
    c_vec = [0.0] * len(index)
    for n, coef in objective.terms.items():
        c_vec[index[n]] += coef

    def obj(v):
        return sum(c * v[i] for i, c in enumerate(c_vec))

    cons = []
    for row in rows:
        if row.equality:
            cons.append({"type": "eq", "fun": (lambda v, r=row: r.value(dict(zip(index, v))))})
        else:
            cons.append({"type": "ineq", "fun": (lambda v, r=row: -r.value(dict(zip(index, v))))})
    bounds = [(v.lower if v.lower is not None else -MAX_LP_BOUND,
               v.upper if v.upper is not None else MAX_LP_BOUND) for v in plan.variables]
    import numpy as np

    result = minimize(obj, x0, jac=lambda v: np.asarray(c_vec), constraints=cons, bounds=bounds,
                      method="SLSQP", options={"maxiter": int(maxiter), "ftol": 1e-10})
    if not result.success:
        word = str(result.message).lower()
        status = "infeasible" if "infeasible" in word else "error"
        return {"status": status, "message": str(result.message)}
    return {"status": "optimal", "x": [float(v) for v in result.x], "fun": float(result.fun),
            "message": str(result.message)}


def _kkt_certificate(plan: CounterpartPlan, rows: Sequence[Row], objective: Affine, x: Mapping[str, float]
                     ) -> tuple[bool, str]:
    """Check the convex KKT system at ``x``: stationarity, dual feasibility, complementarity, primal feasibility.

    Gradients are central differences (the cone part is smooth wherever its
    norm is nonzero; at a cone vertex the check declines and says so). For a
    convex counterpart, a KKT point is a global optimum, so a clean check is a
    certificate; the multipliers come from the least-squares solution of the
    stationarity system over the active rows.
    """
    import numpy as np

    names = [v.name for v in plan.variables]
    point = np.array([x.get(n, 0.0) for n in names], dtype=float)
    c_vec = np.array([objective.terms.get(n, 0.0) for n in names], dtype=float)
    scale = max(1.0, float(np.linalg.norm(point)))
    grads, values = [], []
    for row in rows:
        base = row.value(x)
        grad = np.zeros(len(names))
        for i in range(len(names)):
            step = 1e-7 * max(1.0, abs(point[i]))
            plus = dict(x)
            minus = dict(x)
            plus[names[i]] = point[i] + step
            minus[names[i]] = point[i] - step
            grad[i] = (row.value(plus) - row.value(minus)) / (2.0 * step)
        grads.append(grad)
        values.append(base)
        if row.conic and abs(base) <= 0.0 and sum(g * g for g in grad) == 0.0:
            return False, "a cone is at its vertex: the KKT system is nonsmooth there"
    active = [i for i, v in enumerate(values) if v <= CERT_TOL * max(1.0, scale)]
    if not active:
        return (np.linalg.norm(c_vec) <= CERT_TOL, "no active constraint; stationarity needs c = 0")
    a = np.array([grads[i] for i in active]).T
    y, *_ = np.linalg.lstsq(a, -c_vec, rcond=None)
    stationarity = float(np.linalg.norm(a @ y + c_vec))
    tol = CERT_TOL * max(1.0, float(np.linalg.norm(c_vec))) * (1.0 + scale)
    if float(np.min(y)) < -tol:
        return False, "stationarity needs a negative multiplier on an active row"
    if stationarity > tol:
        return False, f"stationarity residual {stationarity:g} exceeds {tol:g}"
    for i in active:
        if abs(y[list(active).index(i)] * values[i]) > tol * max(1.0, scale):
            return False, "complementarity fails on an active row"
    worst = max(values)
    if worst > CERT_TOL * max(1.0, scale):
        return False, f"primal infeasibility {worst:g} at the purported optimum"
    return True, "KKT system certified at the optimum (convex: global)"


class _Budget:
    """The evaluation counter and deadline of one robust solve, shared by oracle, cuts and verification."""

    def __init__(self, budget: Budget | None, deadline: float | None):
        self.limit = int(budget.max_evaluations) if budget is not None and budget.max_evaluations else None
        self.deadline = deadline
        self.count = 0

    def spend(self, n: int = 1) -> None:
        self.count += int(n)

    def out(self) -> str | None:
        if self.limit is not None and self.count > self.limit:
            return "max_evaluations"
        if self.deadline is not None and time.monotonic() > self.deadline:
            return "timeout"
        return None


def _xi_dict(names: Sequence[str], values: Sequence[float]) -> dict[str, float]:
    return {n: float(v) for n, v in zip(names, values)}


def _item_value(up: UncertainProblem, item: Objective | Constraint, kind: str, x: Mapping[str, float],
                xi: Mapping[str, float], flip: bool, budget: _Budget) -> float:
    """The signed value of ``item`` at ``(x, xi)`` through the IR's own ``evaluate``: the oracle's and verifier's scalar.

    Constraint residuals come back canonical (``g <= 0`` form) from
    ``evaluate``, so the adversary maximizes them as they are; ``flip`` is the
    mirrored side of a worst-case equality. An objective is negated exactly
    when it is maximized, so the returned number is the quantity the robust
    problem upper-bounds.
    """
    budget.spend()
    evaluation = _problem_at(up, xi).evaluate(x)
    if kind == "objective":
        return _signed(up, kind, item, flip) * float(evaluation.objectives[item.name])
    return -float(evaluation.residuals[item.name]) if flip else float(evaluation.residuals[item.name])


def _probe_convex(up: UncertainProblem, item: Objective | Constraint, kind: str, trials: int = 24,
                  seed: int = 7) -> bool:
    """A numerical verdict on whether ``item`` is convex in ``x`` over the IR variables' box.

    Convexity is what makes a linearization cut a valid relaxation, and it is
    not decidable from the expression tree, so the probe samples the frozen
    nominal item along random segments of the variable box and accepts only if
    every midpoint obeys the convexity inequality within a numerical margin.
    It is a probe, not a proof — the adversarial verification of the final
    answer re-checks every worst case whatever this probe believed.
    """
    if kind == "constraint" and item.sense == "==":
        return False
    nominal = _nominal(up)
    frozen = _problem_at(up, nominal)
    probe = _Budget(None, None)
    lo = [float(v.lower) if v.lower is not None else -10.0 for v in frozen.variables]
    hi = [float(v.upper) if v.upper is not None else 10.0 for v in frozen.variables]
    names = [v.name for v in frozen.variables]
    state = seed * 2654435761 % 2147483647 or 1
    for _ in range(trials):
        a, b, mid = [], [], []
        for low, high in zip(lo, hi):
            r1 = (state := state * 48271 % 2147483647) / 2147483647
            r2 = (state := state * 48271 % 2147483647) / 2147483647
            a.append(low + r1 * (high - low))
            b.append(low + r2 * (high - low))
            mid.append(0.5 * (a[-1] + b[-1]))
        va = _item_value(up, item, kind, dict(zip(names, a)), nominal, False, probe)
        vb = _item_value(up, item, kind, dict(zip(names, b)), nominal, False, probe)
        vm = _item_value(up, item, kind, dict(zip(names, mid)), nominal, False, probe)
        if vm > 0.5 * (va + vb) + 1e-6 * (1.0 + max(abs(va), abs(vb))):
            return False
    return True


def _corners(low: Sequence[float], high: Sequence[float]) -> list[list[float]]:
    """Every corner of the box ``[low, high]``, when there are at most ``MAX_BOX_VERTICES`` of them."""
    if 1 << len(low) > MAX_BOX_VERTICES:
        return []
    return [[float(high[i]) if bits >> i & 1 else float(low[i]) for i in range(len(low))]
            for bits in range(1 << len(low))]


def _corners_exact(up: UncertainProblem, item: Objective | Constraint, kind: str, ir_set: UncertaintySet,
                   kernel, trials: int = 24, seed: int = 11) -> bool:
    """Whether the oracle may take ``item``'s worst case from the corners of its set alone.

    True when the set is its own bounding box (it holds every corner of it)
    and the item probes convex in ``xi`` along random segments of that box at
    designs drawn from the variable box: a convex function on a box peaks at a
    corner. Like ``_probe_convex`` this is a probe, not a proof, so the
    independent re-maximization in ``_verify`` still searches the whole set,
    and a corner it beats voids the cutting-plane certificate.
    """
    try:
        low, high = (list(map(float, b)) for b in _bounds_of(kernel))
    except RobustUnsupportedError:
        return False
    corners = _corners(low, high)
    if not corners or not all(math.isfinite(v) for v in low + high) \
            or not all(kernel.contains(c, tol=1e-7) for c in corners):
        return False
    names = list(ir_set.names)
    variables = up.problem.variables
    x_low = [float(v.lower) if v.lower is not None else -10.0 for v in variables]
    x_high = [float(v.upper) if v.upper is not None else 10.0 for v in variables]
    probe = _Budget(None, None)
    state = seed * 2654435761 % 2147483647 or 1

    def draw(lo: Sequence[float], hi: Sequence[float]) -> list[float]:
        nonlocal state
        out = []
        for a, b in zip(lo, hi):
            state = state * 48271 % 2147483647
            out.append(a + state / 2147483647 * (b - a))
        return out

    for _ in range(trials):
        x = dict(zip((v.name for v in variables), draw(x_low, x_high)))
        a, b = draw(low, high), draw(low, high)
        va, vb, vm = (_item_value(up, item, kind, x, _xi_dict(names, p), False, probe)
                      for p in (a, b, [(s + t) / 2.0 for s, t in zip(a, b)]))
        if vm > 0.5 * (va + vb) + 1e-6 * (1.0 + max(abs(va), abs(vb))):
            return False
    return True


def _item_grad(up: UncertainProblem, item: Objective | Constraint, kind: str, xi: Mapping[str, float],
               x: Mapping[str, float], flip: bool, budget: _Budget) -> dict[str, float]:
    """The gradient of ``item``'s signed value in ``x`` at ``(x, xi)``, by bounded central differences.

    Perturbations are clamped to the variable bounds, so a point on a bound
    yields a one-sided secant — exact for interior points, conservative
    elsewhere, and a cut through a kink is still a supporting hyperplane of a
    convex function.
    """
    grad = {}
    bounds = {v.name: (v.lower, v.upper) for v in up.problem.variables}
    for v in up.problem.variables:
        n = v.name
        h = 1e-6 * max(1.0, abs(float(x[n])))
        low, high = bounds[n]
        xp = dict(x)
        xm = dict(x)
        xp[n] = float(x[n]) + h if high is None else min(float(x[n]) + h, float(high))
        xm[n] = float(x[n]) - h if low is None else max(float(x[n]) - h, float(low))
        denom = xp[n] - xm[n]
        grad[n] = ((_item_value(up, item, kind, xp, xi, flip, budget)
                    - _item_value(up, item, kind, xm, xi, flip, budget)) / denom) if denom else 0.0
    return grad


def _cut_affine(up: UncertainProblem, item: Objective | Constraint, kind: str, xi: Mapping[str, float],
                x: Mapping[str, float], flip: bool, budget: _Budget) -> Affine:
    """The supporting hyperplane of ``item``'s signed value at ``x`` under scenario ``xi``.

    For a convex item this affine form never exceeds the true signed value of
    the same scenario anywhere, and the true value never exceeds the worst over
    the set — so it is the global underestimator the cutting-plane master needs.
    """
    value = _item_value(up, item, kind, x, xi, flip, budget)
    grad = _item_grad(up, item, kind, xi, x, flip, budget)
    terms = {n: g for n, g in grad.items() if g != 0.0}
    constant = value - sum(g * float(x[n]) for n, g in grad.items())
    return Affine(constant, terms)


def _worst_over(up: UncertainProblem, ir_set: UncertaintySet, kernel, item: Objective | Constraint, kind: str,
                x: Mapping[str, float], flip: bool, seed: int, budget: _Budget, corners_only: bool = False
                ) -> tuple[float, dict[str, float]]:
    """The oracle: ``max`` of the signed item over its set at ``x``, as ``(value, xi)``.

    A multi-affine item hits the kernel set's exact support — ``BudgetedSet``
    and ``PolyhedralSet`` carry it, so a budgeted, l-infinity, interval or
    polyhedral oracle is exact at every iterate. An item of the plan's
    ``vertex_items`` (``corners_only``) is convex in ``xi`` on a box set, so
    the best corner is its maximum. Otherwise the item is maximized by seeded
    differential evolution over the set's bounding box with an out-of-set
    penalty, plus the centre and the box corners, accepting only scenarios the
    set contains. The returned value is re-evaluated through ``evaluate``
    regardless of the path that found the scenario.
    """
    names = list(ir_set.names)
    try:
        a0, per_xi = _split_item(up, item, kind, flip)
        direction = [per_xi.get(name, Affine(0.0, {})).value(x) for name in names]
        xi = _xi_dict(names, kernel.worst_case(direction))
        if kernel.contains(list(xi.values()), tol=1e-7):
            return _item_value(up, item, kind, x, xi, flip, budget), xi
    except _NotExact:
        pass
    from scipy.optimize import differential_evolution

    low, high = _bounds_of(kernel)
    low, high = [float(v) for v in low], [float(v) for v in high]
    if any(not math.isfinite(v) for v in low + high):
        raise RobustUnsupportedError(f"{item.name}: its set has no finite bounding box for the oracle")

    def scored(v):
        xi = _xi_dict(names, v)
        if not kernel.contains(v, tol=1e-7):
            budget.spend()
            return PENALTY
        return -_item_value(up, item, kind, x, xi, flip, budget)

    corners = [(scored(point), _xi_dict(names, point)) for point in _corners(low, high)
               if kernel.contains(point, tol=1e-7)]
    if corners_only and not flip:
        best, xi = min(corners, key=lambda pair: pair[0])
        return -best, xi
    centre = _xi_dict(names, getattr(kernel, "centre", [(a + b) / 2 for a, b in zip(low, high)]))
    candidates = [(scored(list(centre.values())), centre)] + corners
    for attempt in range(MAX_ORACLE_RESTARTS):
        result = differential_evolution(scored, list(zip(low, high)), seed=int(seed) + 17 * attempt,
                                        maxiter=120, tol=1e-10, polish=True)
        point = [float(v) for v in result.x]
        if kernel.contains(point, tol=1e-7):
            candidates.append((scored(point), _xi_dict(names, point)))
    best, xi = min(candidates, key=lambda pair: pair[0])
    if best >= PENALTY / 2.0:
        raise RobustUnsupportedError(f"{item.name}: the oracle found no feasible scenario in {ir_set.name}")
    return -best, xi


def _initial_point(plan: CounterpartPlan, rows: Sequence[Row], x0: Mapping[str, float] | None
                   ) -> list[float]:
    """A start for SLSQP: IR variables at their midpoint (or ``x0``), auxiliaries at their defining rows' demand.

    Each auxiliary is set to the largest value its rows demand with everything
    else at zero — the exact ``|a_j(x0)|`` for a box ``rc_v``, the same demand
    for ``rc_p``/``rc_s``, the summed cone row (overestimating the max, which
    is safe for a start) for a conic main row — and the epigraph is then set to
    the objective main row's own worst estimate, which is the epigraph's very
    job. Feasibility of the rest is SLSQP's to find.
    """
    point: dict[str, float] = {}
    cone_names = {n for r in rows if r.norm for m in r.norm[1] for n, _ in m}
    for v in plan.variables:
        low = v.lower if v.lower is not None else 0.0
        high = v.upper if v.upper is not None else 0.0
        point[v.name] = float((x0 or {}).get(v.name, (low + high) / 2.0))
        if point[v.name] == 0.0 and v.name in cone_names:
            if v.upper is not None and math.isfinite(v.upper) and v.upper > 0.0:
                point[v.name] = 0.3 * float(v.upper)
            elif v.lower is not None and math.isfinite(v.lower) and v.lower < 0.0:
                point[v.name] = 0.3 * float(v.lower)
            else:
                point[v.name] = 1.0
    base = {n: point[n] for n in point if not n.startswith("rc_")}
    demand: dict[str, float] = {}
    for row in rows:
        if row.equality:
            continue
        value = row.value(base)
        if row.name == "rc_obj":
            continue
        for name in point:
            if not name.startswith("rc_") or name == plan.epigraph:
                continue
            coef = row.affine.terms.get(name)
            if coef:
                demand[name] = max(demand.get(name, 0.0), (value if coef < 0.0 else -value) / abs(coef))
    for name, need in demand.items():
        point[name] = max(need, 0.0)
    if plan.epigraph:
        obj_row = next((r for r in rows if r.name == "rc_obj"), None)
        if obj_row is not None:
            point[plan.epigraph] = max(point[plan.epigraph], obj_row.value(point))
    return [point[v.name] for v in plan.variables]


def _rows_dict(plan: CounterpartPlan, vector: Sequence[float]) -> dict[str, float]:
    return {v.name: float(val) for v, val in zip(plan.variables, vector)}


def _at_artificial_bound(plan: CounterpartPlan, point: dict[str, float]) -> bool:
    """True when the optimum pressed a variable against the bound the solver itself imposed on it.

    The counterpart LP cannot report unboundedness on its own: the epigraph,
    the auxiliary variables and any free IR variable carry +/- MAX_LP_BOUND or
    [0, MAX_LP_BOUND] so that every bound rides as a row, and those artificial
    bounds absorb a true improving ray into a finite point that sits on them.
    Touching one is therefore the signature of an unbounded robust problem;
    a genuinely bounded counterpart would have to want 1e12 of scale to fool it.
    """
    return any((v.lower is None or float(v.lower) <= -MAX_LP_BOUND) and val <= -0.99 * MAX_LP_BOUND
        or (v.upper is None or float(v.upper) >= MAX_LP_BOUND) and val >= 0.99 * MAX_LP_BOUND
        for v, val in ((v, point[v.name]) for v in plan.variables))


class RobustSolution:
    """The answer of one robust solve: the point, its worst cases, the certificate and the scenarios behind it.

    ``x`` carries only the IR variables; ``objective_values`` are declared
    values and senses at the worst-case scenario of the objective (not negated
    for a maximization), ``constraint_residuals`` are worst-case canonical
    residuals; ``scenarios`` maps ``kind/name`` to the worst-case axis values
    in declared numerics — the ``xi*(x*)`` the solution certificate is required
    to expose. ``lower_bound`` / ``upper_bound`` bound the robust optimum from
    the master and from the true worst case, ``duality_gap`` is the strong-
    duality residual of the LP counterpart, and ``to_result`` renders the whole
    bundle as the shared ``OptimizationResult``.
    """

    def __init__(self, termination: Termination, message: str, x: Mapping[str, float],
                 objective_values: Mapping[str, float], constraint_residuals: Mapping[str, float],
                 scenarios: Mapping[str, Mapping[str, float]], lower_bound: float | None,
                 upper_bound: float | None, duality_gap: float | None, duals: Mapping[str, float],
                 counterpart_digest: str, method: str, styles: Mapping[str, str], evaluations: int,
                 iterations: int, wall_time_s: float, converged: bool, certified: bool, verified: bool,
                 violations: float = 0.0):
        self.termination = termination
        self.message = message
        self.x = dict(x)
        self.objective_values = dict(objective_values)
        self.constraint_residuals = dict(constraint_residuals)
        self.scenarios = {k: dict(v) for k, v in scenarios.items()}
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.duality_gap = duality_gap
        self.duals = dict(duals)
        self.counterpart_digest = counterpart_digest
        self.method = method
        self.styles = dict(styles)
        self.evaluations = evaluations
        self.iterations = iterations
        self.wall_time_s = wall_time_s
        self.converged = converged
        self.certified = certified
        self.independently_verified = verified
        self.worst_violation = violations

    def to_result(self, up: UncertainProblem) -> OptimizationResult:
        """The shared result: statuses earned by the evidence this solution carries."""
        evidence = [Evidence(kind="analytical",
                             summary=("worst-case scenarios re-maximized independently: every recorded worst "
                                      "case dominates what the adversary found"
                                      if self.independently_verified else
                                      "worst-case scenarios recorded; independent re-maximization did not confirm "
                                      "every one"),
                             data={"scenarios": self.scenarios, "worst_violation": self.worst_violation},
                             producer=SOLVER_ID, problem_digest=up.digest()),
                    Evidence(kind="solver", summary=f"robust counterpart solved as {self.method}",
                             data={"counterpart_digest": self.counterpart_digest, "styles": self.styles,
                                   "duals": self.duals},
                             producer=SOLVER_ID, problem_digest=up.digest())]
        if self.duality_gap is not None or self.certified:
            evidence.append(Evidence(
                kind="optimality_certificate",
                summary=f"strong-duality gap {self.duality_gap:g}" if self.duality_gap is not None
                        else "convex KKT system certified at the optimum",
                data={"duality_gap": self.duality_gap, "lower_bound": self.lower_bound,
                      "upper_bound": self.upper_bound},
                producer=SOLVER_ID, problem_digest=up.digest()))
        return OptimizationResult(
            problem_digest=up.digest(), solver_id=SOLVER_ID, termination=self.termination,
            solver_converged=self.converged, constraints_satisfied=self.termination in (
                Termination.CONVERGED,) and self.worst_violation <= 1.0,
            independently_verified=self.independently_verified, optimality_certified=self.certified,
            x=self.x, objective_values=self.objective_values, constraint_residuals=self.constraint_residuals,
            evaluations=self.evaluations, iterations=self.iterations, wall_time_s=self.wall_time_s,
            message=self.message, evidence=tuple(evidence))


def _verify(up: UncertainProblem, plan: CounterpartPlan, x: Mapping[str, float],
            scenarios: Mapping[str, Mapping[str, float]], tol: float, budget: _Budget
            ) -> tuple[bool, list[str]]:
    """Independently re-maximize every recorded worst-case scenario by ``evaluate`` alone.

    The adversary uses the kernel set's geometry (support points, samples,
    bounding-box corners) and seeded evolution, never a counterpart row: a
    recorded scenario survives only if it is inside its set and no independent
    candidate beats it by more than ``tol``.
    """
    notes: list[str] = []
    ok = True
    for kind, name in plan.worst_items:
        key = f"{kind}/{name}"
        item = (up.problem.objectives[0] if kind == "objective"
                else next(c for c in up.problem.constraints if c.name == name))
        op = up.operator_for(kind, name)
        ir_set = up.uncertainty.set_named(op.set)
        kernel = plan.kernel_sets[ir_set.name]
        names = list(ir_set.names)
        xi = scenarios.get(key)
        if xi is None:
            continue
        if not kernel.contains([xi[n] for n in names], tol=1e-7):
            ok = False
            notes.append(f"{key}: the recorded scenario is outside {ir_set.name}")
            continue
        recorded = _item_value(up, item, kind, x, xi, False, budget)
        mirror = -_item_value(up, item, kind, x, xi, True, budget) if kind == "constraint" \
            and item.sense == "==" else None
        challengers = []
        low, high = _bounds_of(kernel)
        centre = getattr(kernel, "centre", [(float(a) + float(b)) / 2 for a, b in zip(low, high)])
        challengers.append(list(centre))
        if len(names) <= 12:
            for bits in range(1 << len(names)):
                challengers.append([float(high[i]) if bits >> i & 1 else float(low[i])
                                    for i in range(len(names))])
        try:
            challengers.extend([list(map(float, row)) for row in kernel.sample(32, seed=11)])
        except Exception:
            pass
        from scipy.optimize import differential_evolution

        def scored(v):
            if not kernel.contains(v, tol=1e-7):
                budget.spend()
                return PENALTY
            return -_item_value(up, item, kind, x, _xi_dict(names, v), False, budget)

        finite = all(math.isfinite(v) for v in list(low) + list(high))
        if finite:
            for attempt in range(MAX_ORACLE_RESTARTS):
                result = differential_evolution(scored, list(zip(low, high)), seed=2718 + attempt,
                                                maxiter=80, tol=1e-10, polish=True)
                challengers.append([float(v) for v in result.x])
        best = -math.inf
        for point in challengers:
            if not kernel.contains(point, tol=1e-7):
                continue
            best = max(best, _item_value(up, item, kind, x, _xi_dict(names, point), False, budget))
            if budget.out():
                break
        margin = tol * (1.0 + abs(recorded))
        if best > recorded + margin:
            ok = False
            notes.append(f"{key}: adversary found {best:g} against the recorded {recorded:g}")
        if mirror is not None:
            neg_best = -math.inf
            for point in challengers:
                if not kernel.contains(point, tol=1e-7):
                    continue
                neg_best = max(neg_best, _item_value(up, item, kind, x, _xi_dict(names, point), True, budget))
            if neg_best > mirror + margin:
                ok = False
                notes.append(f"{key}: the mirrored side found {neg_best:g} against the recorded {mirror:g}")
    return ok, notes


def solve_robust(up: UncertainProblem, *, budget: Budget | None = None, seed: int = 0,
                 x0: Mapping[str, float] | None = None, options: Mapping[str, Any] | None = None,
                 kernel_sets: Mapping[str, Any] | None = None,
                 max_backend_iterations: int | None = None) -> RobustSolution:
    """Solve ``up`` robustly: exact counterparts where they exist, cutting-plane rounds where they do not.

    Options: ``max_cutting_rounds`` (default ``DEFAULT_CUTTING_ROUNDS``, capped
    by ``max_backend_iterations``) and ``cut_tol`` (default
    ``DEFAULT_CUT_TOL``), the relative master gap and normalized violation the
    loop must reach. ``budget.max_wall_s`` ends the run with ``TIMEOUT`` and
    ``max_evaluations`` with ``MAX_EVALUATIONS``; ``kernel_sets`` overrides the
    kernel set of a named IR set (see :func:`build_robust_counterpart`).
    """
    started = time.monotonic()
    options = dict(options or {})
    rounds_cap = int(options.get("max_cutting_rounds", DEFAULT_CUTTING_ROUNDS))
    if max_backend_iterations is not None:
        rounds_cap = min(rounds_cap, int(max_backend_iterations))
    cut_tol = float(options.get("cut_tol", DEFAULT_CUT_TOL))
    deadline = started + budget.max_wall_s if budget is not None and budget.max_wall_s else None
    errors = validate_uncertain_problem(up)
    if errors:
        raise InvalidProblemError(errors)
    _require_worst_case(up)
    plan = _build(up, kernel_sets, exact_only=False)
    return _solve(up, plan, budget, seed, x0, rounds_cap, cut_tol, deadline, started)


def _item_by_key(up: UncertainProblem, kind: str, name: str) -> Objective | Constraint:
    if kind == "objective":
        return up.problem.objectives[0]
    return next(c for c in up.problem.constraints if c.name == name)


def _solve(up: UncertainProblem, plan: CounterpartPlan, budget: Budget | None, seed: int,
           x0: Mapping[str, float] | None, rounds_cap: int, cut_tol: float, deadline: float | None,
           started: float) -> RobustSolution:
    """The dispatcher below ``solve_robust``: master solves, oracle rounds, then one shared report.

    The master is the counterpart with its cut items represented only by the
    cuts visited so far, so its optimum is a lower bound on the robust optimum:
    the loop solves it, asks the oracle for the true worst of every cut item at
    that point, appends the violated items' supporting hyperplanes (the exact
    affine row of the item frozen at the worst scenario it found), and stops
    when the master gap and the worst normalized violation are both under
    ``cut_tol``. With no cut items the loop is a single round: the exact path.
    """
    state = _Budget(budget, deadline)
    objective = up.problem.objectives[0]
    obj_aff = _objective_affine(up, plan)
    conic = any(r.conic for r in plan.rows)
    method = ("lp-counterpart(HiGHS)" if not conic else "conic-counterpart(SLSQP)") \
        + ("+cutting-plane" if plan.cut_items else "")
    rows: list[Row] = list(plan.rows)
    scenarios: dict[str, dict[str, float]] = {}
    cut_values: dict[str, float] = {}
    oracle_values: dict[str, float] = {}
    duals: dict[str, float] = {}
    gap: float | None = None
    termination = Termination.CONVERGED
    message = ""
    converged = False
    certified = False
    lower_bound: float | None = None
    upper_bound: float | None = None
    point: Mapping[str, float] = {}
    fun = 0.0
    rounds = 0
    cuts = 0
    tol = up.problem.verification.constraint_tol
    constraints = {c.name: c for c in up.problem.constraints}
    while True:
        if conic:
            result, base_start = None, _initial_point(plan, rows, x0)
            for scale in (1.0, 1.7, 0.5, -1.0):
                result = _slsqp_solve(plan, rows, obj_aff, [scale * u for u in base_start], 4000)
                if result["status"] != "error":
                    break
        else:
            result = _lp_solve(plan, rows, obj_aff)
        if result["status"] == "infeasible":
            return _failure(Termination.INFEASIBLE,
                            "the robust counterpart master is infeasible, and it relaxes the robust problem: "
                            "so is the robust problem", up, plan, method, state, started, rounds)
        if result["status"] == "unbounded":
            return _failure(Termination.UNBOUNDED, "the robust counterpart master is unbounded, and it "
                            "relaxes the robust problem: so is the robust problem", up, plan, method, state,
                            started, rounds)
        if result["status"] != "optimal":
            return _failure(Termination.ERROR, result["message"], up, plan, method, state, started, rounds)
        rounds += 1
        point = _rows_dict(plan, result["x"])
        fun = result["fun"]
        if _at_artificial_bound(plan, point) and (not plan.cut_items or rounds > 1):
            return _failure(Termination.UNBOUNDED, "the robust counterpart pressed a free variable against the "
                            "solver's own bound: the worst-case problem is unbounded", up, plan, method, state,
                            started, rounds)
        lower_bound = fun
        if not conic:
            duals, gap = result["y"], result["gap"]
        if plan.cut_items:
            x_orig = {v.name: point[v.name] for v in up.problem.variables}
            violations = []
            for kind, name in plan.cut_items:
                key = f"{kind}/{name}"
                item = _item_by_key(up, kind, name)
                ir_set = up.uncertainty.set_named(up.operator_for(kind, name).set)
                value, xi = _worst_over(up, ir_set, plan.kernel_sets[ir_set.name], item, kind, x_orig,
                                        False, seed + 13 * rounds, state, key in plan.vertex_items)
                scenarios[key], cut_values[key] = xi, value
                if kind == "objective":
                    continue
                allowance = constraints[name].allowance(tol) or 1.0
                violations.append(constraints[name].violation(value) / allowance)
                if item.sense == "==":
                    mirror, mirror_xi = _worst_over(up, ir_set, plan.kernel_sets[ir_set.name], item, kind,
                                                    x_orig, True, seed + 13 * rounds, state)
                    scenarios[f"{key}_n"] = dict(mirror_xi)
                    violations.append(constraints[name].violation(mirror) / allowance)
            worst_violation = max(violations) if violations else 0.0
            upper_bound = cut_values.get(f"objective/{objective.name}", fun)
            gap_c = upper_bound - lower_bound
            converged = gap_c <= cut_tol * (1.0 + abs(upper_bound)) and worst_violation <= cut_tol
            if converged:
                break
            stopped = state.out()
            if stopped:
                termination = Termination.MAX_EVALUATIONS if stopped == "max_evaluations" \
                    else Termination.TIMEOUT
                message = f"the cutting-plane loop stopped on the run budget after {rounds} rounds"
                break
            if rounds >= rounds_cap:
                termination = Termination.MAX_ITERATIONS
                message = f"the cutting-plane loop stopped after {rounds} rounds without closing the gap"
                break
            for kind, name in plan.cut_items:
                key = f"{kind}/{name}"
                if key not in scenarios:
                    continue
                item = _item_by_key(up, kind, name)
                mirrored = kind == "constraint" and item.sense == "=="
                for flip, side in (((False, ""), (True, "_n")) if mirrored else ((False, ""),)):
                    scen = scenarios.get(f"{key}{side}", scenarios[key]) if side else scenarios[key]
                    cuts += 1
                    aff = (_cut_affine(up, item, kind, scen, x_orig, flip, state) if key in plan.linearized
                           else _nominal_affine(_problem_at(up, scen), item, kind, flip))
                    rows.append(Row(f"rc_cut_{name}_{cuts}{side}", aff.with_terms({plan.epigraph: -1.0})
                                    if kind == "objective" and plan.epigraph else aff, item=key))
        else:
            converged = True
            upper_bound = fun
            break
    x_orig = {v.name: point[v.name] for v in up.problem.variables}
    for kind, name in plan.worst_items:
        key = f"{kind}/{name}"
        if key in scenarios:
            continue
        item = _item_by_key(up, kind, name)
        if (kind, name) in plan.cut_items:
            continue
        ir_set = up.uncertainty.set_named(up.operator_for(kind, name).set)
        value, xi = _worst_over(up, ir_set, plan.kernel_sets[ir_set.name], item, kind, x_orig, False, seed,
                                state)
        scenarios[key], oracle_values[key] = xi, value
    residuals: dict[str, float] = {}
    for constraint in up.problem.constraints:
        key = f"constraint/{constraint.name}"
        if key in cut_values:
            residuals[constraint.name] = cut_values[key]
        else:
            row = plan.main_rows.get(key)
            row_obj = next((r for r in plan.rows if r.name == row), None) if row else \
                next(r for r in plan.rows if r.item == key)
            residuals[constraint.name] = row_obj.value(point) if row_obj is not None else 0.0
    if plan.epigraph:
        worst = cut_values.get(f"objective/{objective.name}", fun)
        objective_values = {objective.name: _signed(up, "objective", objective) * worst}
    else:
        row = next(r for r in plan.rows if r.name == "rc_obj")
        objective_values = {objective.name: _signed(up, "objective", objective) * row.affine.value(point)}
    if _signed(up, "objective", objective) < 0.0:
        lower_bound, upper_bound = (None if upper_bound is None else -upper_bound,
            None if lower_bound is None else -lower_bound)
    worst_violation = 0.0
    for constraint in up.problem.constraints:
        allowance = constraint.allowance(tol) or 1.0
        worst_violation = max(worst_violation, constraint.violation(residuals[constraint.name]) / allowance)
    if worst_violation > 1.0:
        message = message or f"worst-case violation {worst_violation:g} times the constraint tolerance"
    if converged and not plan.cut_items:
        if not conic:
            certified = gap is not None and gap <= CERT_TOL * (1.0 + abs(fun))
            message = message or (f"exact LP counterpart certified: duality gap {gap:g}" if certified
                                  else f"exact LP counterpart, duality gap {gap:g} too large to certify")
        else:
            xw = dict(point)
            certified, kkt_message = _kkt_certificate(plan, list(plan.rows), obj_aff, xw)
            message = message or kkt_message
        oracle_obj = oracle_values.get(f"objective/{objective.name}")
        if oracle_obj is not None:
            oracle_obj = _signed(up, "objective", objective) * oracle_obj
        if oracle_obj is not None and abs(objective_values[objective.name] - oracle_obj) > \
                CERT_TOL * (1.0 + abs(oracle_obj)):
            certified = False
            message = (message + "; " if message else "") + (
                f"counterpart value {objective_values[objective.name]:g} disagrees with the independent "
                f"oracle worst case {oracle_obj:g}")
    if converged and plan.cut_items:
        message = message or (f"cutting-plane converged: master gap {upper_bound - lower_bound:g}, "
                              f"worst violation {worst_violation:g} x tolerance")
    verified, notes = _verify(up, plan, x_orig, scenarios, max(cut_tol, tol), state)
    if converged and plan.cut_items:
        certified = verified
    if notes:
        message = (message + "; " if message else "") + "; ".join(notes)
    return RobustSolution(termination, message, x_orig, objective_values, residuals, scenarios, lower_bound,
                          upper_bound, gap, duals, plan.digest(), method, plan.styles, state.count, rounds,
                          time.monotonic() - started, converged and termination == Termination.CONVERGED,
                          certified, verified, worst_violation)


def _failure(termination: Termination, message: str, up: UncertainProblem, plan: CounterpartPlan, method: str,
             state: _Budget, started: float, rounds: int) -> RobustSolution:
    """A solution with no point: infeasible, unbounded or errored, carrying only the counterpart identity."""
    return RobustSolution(termination, message, {}, {}, {}, {}, None, None, None, {}, plan.digest(), method,
                          plan.styles, state.count, rounds, time.monotonic() - started, False, False, False)


@dataclass(frozen=True)
class _RobustCapability(SolverCapability):
    """The robust solver's declared capability: exact for convex uncertain problems, invisible to plain ones.

    ``rejection`` always names a reason: this solver dispatches on an
    ``UncertainProblem``, and a deterministic problem handed to ``solve`` is a
    category error, not a problem it can take.
    """

    def rejection(self, structure):
        return (f"{self.solver_id} takes an UncertainProblem with worst_case operators, not a "
                f"deterministic {structure.problem_class.value} problem")


class RobustCounterpartSolver:
    """The ``robust-counterpart`` solver: E16-04's exact counterparts and cutting-plane fallback as a registry citizen.

    ``solve`` duck-types its input: an ``UncertainProblem`` goes to
    :func:`solve_robust`; a plain ``OptimizationProblem`` comes back as an
    ``ERROR`` result saying what the solver takes, because auto-selection can
    never route to this solver anyway (see ``_RobustCapability``).
    """

    def __init__(self):
        self.capability = _RobustCapability(
            solver_id=SOLVER_ID, backend="scipy.optimize", max_form=Form.SMOOTH, convergence="certificate",
            supports_constraints=True, supports_equality=True, is_global=True, iteration_cap=True,
            options={"max_cutting_rounds": OptionSpec(int, 1, 500, default=DEFAULT_CUTTING_ROUNDS),
                     "cut_tol": OptionSpec(float, 1e-12, 1e-2, tolerance=True, default=DEFAULT_CUT_TOL)})

    def solve(self, problem, *, budget: Budget | None = None, seed: int = 0,
              x0: Mapping[str, float] | None = None, options: Mapping[str, Any] | None = None,
              tools: Mapping[str, Any] | None = None,
              max_backend_iterations: int | None = None) -> OptimizationResult:
        if not isinstance(problem, UncertainProblem):
            digest = canonical_digest(to_plain(problem))
            return OptimizationResult(problem_digest=digest, solver_id=SOLVER_ID, termination=Termination.ERROR,
                                      message=f"{SOLVER_ID} takes an UncertainProblem; this problem carries no "
                                              f"uncertainty model")
        for name, value in (options or {}).items():
            spec = self.capability.options.get(name)
            if spec is not None:
                reason = spec.errors(value)
                if reason:
                    raise InvalidProblemError([f"option {name!r}: {reason}"])
        solution = solve_robust(problem, budget=budget, seed=seed, x0=x0, options=options,
                                max_backend_iterations=max_backend_iterations)
        return solution.to_result(problem)
