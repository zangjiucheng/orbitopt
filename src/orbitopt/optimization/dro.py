"""Distributionally Robust Optimization (E16-07): ``min_x sup_{P in P} E_P[f(x, xi)]`` over ambiguity sets.

The uncertain items of an :class:`~orbitopt.optimization.UncertainProblem`
scored by ``dro_expectation`` ask for the expectation of a law the modeller
does not trust — only a set :math:`P` of laws they do. The solver plays the
adversary: it reweights the reference scenarios within the ambiguity set until
the expected value is as bad as the set allows, and lets an outer SLSQP
minimise that worst-case value. The worst-case expectation is a convex
functional of the point, so one smooth solver drives every attacked item at
once, and every family computes the inner supremum through a tractable dual, so
the answer carries a certificate, not just a number.

The inner supremum is taken over measures supported on a discretisation of the
reference — the *atom grid*: the joint product of the per-axis empirical
references for a ball set, or of quantile discretisations of the declared laws
for a moment set, thinned to ``max_atoms`` points. Every family then becomes
finite-dimensional:

* ``wasserstein``: a transport linear program — each reference atom's mass may
  move to any atom, with ``radius`` of ground distance affordable in total. At
  its optimal budget multiplier ``b`` the dual ``radius*b +
  E_ref[max_a f_a - b*d(a, x_ref)]`` is evaluated and reported.
* ``total-variation``: a linear program in the masses and their deviations
  from the reference, budgeted by ``0.5 * sum |p - pi| <= radius``.
* ``moment``: with ``moments="first"`` the mean bounds are linear in the masses
  and the inner program is a linear program; with ``moments="second"`` the
  diagonal variance bound is convex in the masses and the inner program goes
  to SLSQP, whose multipliers and constraint violations are reported.
* ``kl`` and general ``f``-divergence (kernel-level, see :class:`FDivBall`):
  the lambda-prox form ``inf_{t>0, h} t*radius + h + t*E_ref[phi*((f-h)/t)]``
  of the divergence dual; for KL the shift has a closed form and it collapses
  to the one-dimensional ``inf_t t*radius + t*log E_ref[exp(f/t)]``.

The dual value bounds the inner supremum from above at every point; its gap to
the primal mass vector is reported per item, ``duality_gap`` on the solution is
the worst of them, and ``optimality_certified`` says every attacked item closed
its gap. A second-moment set is first-order (SLSQP inner) and never counts as
certified. At ``radius = 0`` every family collapses to the empirical mean — the
sample-average limit — and at a radius that can move all mass onto the worst
atom to ``max_a f_a`` — the robust limit; the tests exercise both. The
objective is reported twice: the worst-case value the minimisation drove, and
the plain expected value on fresh Monte Carlo rows from the declared laws,
which is what a distribution-shift comparison against SAA reads.

Assumptions a certificate rests on, stated once: the adversary ranges over
measures on the atom grid, not over the continuum between atoms; the outer
problem is nonconvex in general, so the point is first-order, not proven
global; Wasserstein ground distances are per-axis in the declared units, which
is the unit-normalised space whose dimensionless radius the IR states; a
moment set discretises the declared law, so its moment constraints bind on
that discretisation; ``support`` is honoured only for ``interval`` sets.
The first of those is the certification boundary, and E16C-06 made it a value
the certificate carries instead of a paragraph here: every :class:`DroItem`
reports a :class:`DroScope` naming the support its worst case is exact over and
a :class:`DroValidity` recording the regularity that scope rests on. An
empirical reference earns ``EMPIRICAL_AMBIGUITY_EXACT``; a continuous law
replaced by a quantile grid earns ``CONTINUOUS_SUPPORT_APPROXIMATE`` only when
the caller declared a Lipschitz constant the grid does not refute and the
support is bounded, and ``CONTINUOUS_SUPPORT_UNVERIFIED`` otherwise;
``MOMENT_BOUND_EXACT``, the one tag that reaches off the grid, needs a
single-axis first-moment set whose clipped grid attains the closed-form bound
over the whole support, for an item the caller declared convex along that
axis (``convex=``): atom values can refute convexity between atoms but never
establish it. Regularity is never inferred from the nominal
scenario: what cannot be verified is reported unverified, and
``require_continuous_support=True`` turns a non-exact boundary into a refusal
rather than a number that could be read as a continuous guarantee.
numpy and scipy are imported inside functions, so importing this module — and
the solver registry that lists its solver — stays backend-free.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Callable, Mapping, Sequence

from .classify import Form, classify
from .errors import InvalidProblemError
from .problem import Budget, OptimizationProblem
from .result import Evidence, OptimizationResult, Termination
from .solvers.base import (BudgetExhausted, OptionSpec, Point, SolverCapability, Space, band_fraction,
                           backend_missing, require_valid, require_valid_options)
from .solvers.saa import (DEFAULT_VALIDATION_SAMPLES, _Counter, _FitFailure, _Sampler, _minimize,
                          _operators_by_name, _reads_uncertainty, _with_values)
from .solvers.scipy_solvers import DEFAULT_SLSQP_FTOL
from .uncertainty import (AmbiguitySet, Distribution, Operator, UncertainProblem, UncertaintyCapability,
                          UncertaintyClass, classify_uncertainty, validate_uncertain_problem)

SOLVER_ID = "orbitopt.dro"
DEFAULT_ATOMS_PER_AXIS = 16
"""Quantile points per axis when a moment set must discretise a parametric law."""
DEFAULT_MAX_ATOMS = 256
"""Cap on joint grid points: axes are thinned by mass-merging until the product fits."""
CERT_TOL = 1e-6
"""The inner primal-dual gap an item may carry, relative to ``1 + |value|``, and still count as certified."""
DEFAULT_CONFIDENCE = 0.95
DEFAULT_TAIL_LEVEL = 0.9
"""The quantile ``cross_validate_radius`` scores its tail criterion at."""
KL_LAMBDA_SPAN = (1e-9, 1e6)
"""The multiplier search span, in units of the objective's range plus one."""
LIPSCHITZ_TOL = 1e-9
"""The slack a declared Lipschitz constant is given when the grid's own atom pairs test it, relative to the
values' range: a constant the grid refutes by more than this earns no continuous-support scope."""


class DroUnsupportedError(Exception):
    """Raised when a problem's uncertainty section asks for something this solver does not implement."""


@dataclass(frozen=True)
class FDivBall:
    """A kernel-level f-divergence ambiguity ball ``{P : E_pi[phi(dP/dpi)] <= radius}``.

    The IR models ``moment``, ``wasserstein`` and ``total-variation`` only, so
    a divergence the IR does not model enters the way a ``PolyhedralSet``
    enters a robust counterpart: named against the IR set an operator refers
    to, in ``solve``'s ``kernel_ambiguity``, and taken as the truth of that
    set. ``conjugate`` is the convex conjugate ``phi*`` of the generator and
    ``density`` its argmax ``u*``, both on the scaled dual variable;
    ``divergence(p, pi)`` measures a found mass vector against the reference
    for the certificate. ``label`` names the family and selects the dual form:
    ``"kl"`` takes the closed-form one-dimensional path, anything else the
    two-dimensional lambda-prox form.
    """

    names: tuple[str, ...]
    radius: float
    reference: tuple[Distribution, ...]
    conjugate: Callable[[float], float]
    density: Callable[[float], float]
    label: str = "f-divergence"
    divergence: Callable[[Sequence[float], Sequence[float]], float] | None = None
    support: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "names", tuple(self.names))
        object.__setattr__(self, "reference", tuple(self.reference))

    @classmethod
    def kl(cls, names, radius: float, reference, support: str | None = None) -> FDivBall:
        """The KL ball ``sum p log(p/pi) <= radius``: generator ``u log u``, conjugate ``exp(s) - 1``."""
        def measured(p, pi):
            import math

            return sum(p[i] * math.log(p[i] / pi[i]) for i in range(len(p)) if p[i] > 0.0 and pi[i] > 0.0)

        return cls(tuple(names), float(radius), tuple(reference), math.expm1, math.exp, "kl", measured, support)

    @classmethod
    def chi2(cls, names, radius: float, reference, support: str | None = None) -> FDivBall:
        """The chi-square ball, generator ``(u-1)**2`` on densities: clipped conjugate ``-1`` below ``-2``."""
        def measured(p, pi):
            return sum(pi[i] * (p[i] / pi[i] - 1.0) ** 2 for i in range(len(p)) if pi[i] > 0.0)

        def conjugate(s):
            return -1.0 if s < -2.0 else s + s * s / 4.0

        return cls(tuple(names), float(radius), tuple(reference), conjugate,
                   lambda s: max(0.0, 1.0 + s / 2.0), "chi2", measured, support)


class DroScope(str, Enum):
    """Which support a DRO worst-case certificate is exact over — the boundary E16C-06 draws.

    The tags run from weakest to strongest in the sense that only
    :attr:`MOMENT_BOUND_EXACT` says anything about the continuum between atoms:

    ``CONTINUOUS_SUPPORT_UNVERIFIED``
        the model admits support the grid does not carry and nothing bounds how
        far the grid's answer sits below what sits there. This is the fail-closed
        tag: an undeclared or refuted Lipschitz constant, an unbounded support, a
        declared support reaching past the atoms, or a family with no continuum
        bound (a second-moment set) all land here.
    ``CONTINUOUS_SUPPORT_APPROXIMATE``
        a discretised continuous law whose caller-declared Lipschitz constant the
        grid does not refute, on a bounded support. ``continuum_slack`` on the
        validity is the first-order gap between this number and the true
        continuous worst case.
    ``EMPIRICAL_AMBIGUITY_EXACT``
        every attacked axis law is empirical and the grid carries the whole
        support the model declares, so the grid *is* the model's support and the
        dual is exact over it. Nothing is claimed off the atoms: a
        total-variation or divergence ball around a discrete reference still
        admits off-atom mass up to its budget, so the exactness is of the
        grid-supported set and the reported number is a lower bound on the
        declared ball's true supremum, by at most ``radius`` times the value
        range for TV.
    ``MOMENT_BOUND_EXACT``
        a single-axis first-moment set confined to a declared support whose grid
        carries both ends of it, whose attacked function the caller declared
        convex along the axis (and the grid values do not refute), and whose
        reported value equals the closed-form chord bound over the whole
        support within ``CERT_TOL``. This is the one tag whose guarantee holds for
        every law the IR admits, continuous ones included.
    """

    CONTINUOUS_SUPPORT_UNVERIFIED = "continuous_support_unverified"
    CONTINUOUS_SUPPORT_APPROXIMATE = "continuous_support_approximate"
    EMPIRICAL_AMBIGUITY_EXACT = "empirical_ambiguity_exact"
    MOMENT_BOUND_EXACT = "moment_bound_exact"

    @property
    def exact_on_model(self) -> bool:
        """Whether the reported worst case is the exact supremum over the model as attacked."""
        return self in (DroScope.EMPIRICAL_AMBIGUITY_EXACT, DroScope.MOMENT_BOUND_EXACT)

    @property
    def exact_on_support(self) -> bool:
        """Whether that exactness extends to every law the IR admits, continuum included."""
        return self is DroScope.MOMENT_BOUND_EXACT

    @property
    def rank(self) -> int:
        """The strength order: the weakest scope over a set of items is the smallest rank."""
        return (DroScope.CONTINUOUS_SUPPORT_UNVERIFIED, DroScope.CONTINUOUS_SUPPORT_APPROXIMATE,
                DroScope.EMPIRICAL_AMBIGUITY_EXACT, DroScope.MOMENT_BOUND_EXACT).index(self)


@dataclass(frozen=True)
class DroValidity:
    """The assumptions one DRO item's scope rests on, as measured at the reported point.

    ``support`` is ``discrete`` when the grid atoms are the whole support the
    model declares and ``continuous`` when support exists that the grid does not
    carry; ``support_bounded`` says the declared support (an ``interval`` set, or
    the law's own bounds) is finite on every attacked axis.
    ``support_carried`` says the grid carries both ends of that support, so no law
    the model admits puts mass where the grid has no atom. ``grid_cover`` is the
    largest ground-metric distance the grid leaves between a support point and
    the atom standing for it, ``None`` when no finite cover exists. ``lipschitz``
    is the constant the caller declared and ``lipschitz_measured`` the constant
    the atom values force along the grid lines, which bounds the ground-metric
    Lipschitz constant of the attacked function on this grid; ``lipschitz_gap``
    is how far the measurement exceeded the declaration (``None`` when either is
    unknown) and ``lipschitz_verified`` says a constant was declared and the grid
    did not refute it. ``convex_on_grid`` is the per-axis convexity of the
    attacked values over the sorted atoms, checked only for a single-axis item;
    it can refute the convexity the chord bound needs but not establish it, so
    ``convex_declared`` records that the caller asserted it. ``inner_exact`` says the
    family's inner supremum came from an LP or a closed-form dual rather than a
    first-order numerical solve. ``continuum_bound`` is a worst case computed off
    the grid by an independent formula, and ``continuum_slack`` how far this
    item's reported value sits below it.
    """

    support: str
    support_bounded: bool
    support_carried: bool = True
    grid_cover: float | None = None
    lipschitz: float | None = None
    lipschitz_measured: float | None = None
    lipschitz_gap: float | None = None
    lipschitz_verified: bool = False
    convex_on_grid: bool | None = None
    inner_exact: bool = True
    continuum_bound: float | None = None
    continuum_slack: float | None = None
    convex_declared: bool = False

    def to_dict(self) -> dict[str, Any]:
        """The record in strict-JSON form, for the evidence payload: a non-finite number reads as ``None``."""
        return {"support": self.support, "support_bounded": self.support_bounded,
                "support_carried": self.support_carried,
                "grid_cover": _json_float(self.grid_cover), "lipschitz": _json_float(self.lipschitz),
                "lipschitz_measured": _json_float(self.lipschitz_measured),
                "lipschitz_gap": _json_float(self.lipschitz_gap), "lipschitz_verified": self.lipschitz_verified,
                "convex_on_grid": self.convex_on_grid, "inner_exact": self.inner_exact,
                "continuum_bound": _json_float(self.continuum_bound), "continuum_slack": _json_float(
                    self.continuum_slack), "convex_declared": self.convex_declared}


def _json_float(value: float | None) -> float | None:
    """A finite float, or ``None``: strict JSON has no infinity."""
    return None if value is None or not math.isfinite(value) else float(value)


DETERMINISTIC_VALIDITY = DroValidity("discrete", True, True, 0.0)
"""What a deterministic item's certificate rests on: one point, which is its own grid."""


@dataclass(frozen=True)
class DroItem:
    """One attacked item: the worst-case value it reached, the mass that reached it, and its certificate."""

    name: str
    kind: str
    """``moment``, ``wasserstein``, ``total-variation``, a divergence label, or ``deterministic``."""
    is_objective: bool
    radius: float | None
    worst_value: float
    """The adversary's value at the reported point: the worst-case expectation, or worst residual."""
    reference_value: float
    """The plain reference expectation at the reported point: the ``radius = 0`` reading of the same point."""
    weights: tuple[float, ...] | None
    """The worst-case mass vector over the atom grid, when the grid is small enough to report."""
    duals: Mapping[str, Any] = field(default_factory=dict)
    duality_gap: float | None = None
    """The dual upper bound minus the primal value; ``None`` where the inner form has no computable gap."""
    divergence: float | None = None
    """The measured budget or divergence of the reported mass vector, when the family defines one."""
    certified: bool = False
    scope: DroScope = DroScope.CONTINUOUS_SUPPORT_UNVERIFIED
    """The support this item's worst case is exact over; the default is the fail-closed tag."""
    validity: DroValidity = DroValidity("continuous", False, None)
    """The regularity ``scope`` rests on, measured at the reported point."""


@dataclass(frozen=True)
class DROSolution:
    """What a DRO run reports: the point, its worst-case value, and what the plain law says about it.

    The first fields mirror :class:`~orbitopt.optimization.OptimizationResult`.
    ``objective_values`` and ``constraint_residuals`` are the worst-case
    quantities the minimisation drove, in declared senses and canonical signs:
    they are what feasibility of the reported point means under the model.
    ``expected_objective`` is the point's plain expected value on independent
    Monte Carlo rows from the declared laws — the honest out-of-sample number,
    and the one to compare against an SAA answer.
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
    items: tuple[DroItem, ...] = ()
    n_atoms: int = 0
    worst_case_objective: float | None = None
    reference_objective: float | None = None
    """The reported point's expectation over the reference atoms: the SAA reading of the DRO point."""
    expected_objective: float | None = None
    """The reported point's expected value on independent rows: unbiased for its true value."""
    expected_objective_interval: tuple[float, float] | None = None
    duality_gap: float | None = None
    """The worst inner primal-dual gap over the attacked items."""
    optimality_certified: bool = False
    scope: DroScope = DroScope.CONTINUOUS_SUPPORT_UNVERIFIED
    """The weakest scope over the attacked items: the boundary this whole answer holds to."""
    model_certified: bool = False
    """Every attacked item closed its duality gap, on an exact scope, with an exact inner solve."""
    continuous_support_certified: bool = False
    """``model_certified`` and every item ``MOMENT_BOUND_EXACT``: the bound holds over the continuum too."""

    def __post_init__(self):
        if self.continuous_support_certified and not self.scope.exact_on_support:
            raise ValueError(f"{SOLVER_ID}: a continuous-support certificate cannot carry scope {self.scope.value!r}")
        if self.model_certified and not self.scope.exact_on_model:
            raise ValueError(f"{SOLVER_ID}: a model-exact certificate cannot carry scope {self.scope.value!r}")

    def to_result(self, up: UncertainProblem) -> OptimizationResult:
        """The shared result: statuses earned by the dual certificates this solution carries."""
        return OptimizationResult(
            problem_digest=up.digest(), solver_id=SOLVER_ID, termination=self.termination,
            solver_converged=self.solver_converged, constraints_satisfied=self.constraints_satisfied,
            independently_verified=False, optimality_certified=self.optimality_certified,
            x=self.x, objective_values=self.objective_values, constraint_residuals=self.constraint_residuals,
            evaluations=self.evaluations, iterations=self.iterations, wall_time_s=self.wall_time_s,
            message=self.message, evidence=self.evidence)


@dataclass(frozen=True)
class RadiusCurve:
    """What a radius sweep cost and bought, one pair of numbers per candidate."""

    candidates: tuple[float, ...]
    means: tuple[float | None, ...]
    tails: tuple[float | None, ...]
    """Out-of-sample expected objective and its ``tail_level`` CVaR at each candidate radius."""
    tail_level: float
    criterion: str
    best_radius: float | None


class _Plan:
    """The options of one solve, resolved, and checked against each other."""

    def __init__(self, options: Mapping[str, Any], max_backend_iterations: int | None,
                 lipschitz: Mapping[str, float] | None = None, require_continuous_support: bool = False,
                 convex: Sequence[str] = ()):
        self.atoms_per_axis = int(options.get("atoms_per_axis", DEFAULT_ATOMS_PER_AXIS))
        self.max_atoms = int(options.get("max_atoms", DEFAULT_MAX_ATOMS))
        self.ground = str(options.get("ground_metric", "l2"))
        self.validation_samples = int(options.get("validation_samples", DEFAULT_VALIDATION_SAMPLES))
        self.confidence = float(options.get("confidence", DEFAULT_CONFIDENCE))
        self.max_backend_iterations = max_backend_iterations
        self.lipschitz = dict(lipschitz or {})
        self.require_continuous_support = bool(require_continuous_support)
        if isinstance(convex, str) or not all(isinstance(name, str) for name in convex):
            raise ValueError("convex must be a collection of attacked item names")
        self.convex = frozenset(convex)
        if self.ground not in ("l1", "l2", "linf"):
            raise ValueError(f"ground_metric must be one of l1, l2, linf, not {self.ground!r}")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in self.lipschitz.values()):
            raise ValueError("every lipschitz entry must be a number of the attacked item's own units")

    @property
    def inner(self) -> str:
        return "slsqp"


@dataclass(frozen=True)
class _Worst:
    """One inner supremum: its value, the mass attaining it, and the pieces of its certificate."""

    value: float
    p: Any
    duals: dict
    gap: float | None
    divergence: float | None
    first_order: bool = False


class _Inner:
    """One attacked item's adversary, built once from its ambiguity set and atom grid.

    ``worst(values)`` returns the worst-case expectation of the passed atom
    values (or residuals); the matrices the linear programs share across
    points are built in the constructor. ``kind`` is ``moment`` refined to
    ``moment-first``/``moment-second``, ``wasserstein``, ``total-variation``,
    ``kl`` or a divergence label.
    """

    def __init__(self, kind: str, positions: Any, weights: Any, radius: float, plan: _Plan,
                 ball: FDivBall | None = None, set_: AmbiguitySet | None = None):
        import numpy as np

        self.kind, self.pos, self.pi, self.radius, self.ball, self.set_ = kind, positions, weights, radius, ball, set_
        self.n = len(weights)
        self.log_pi = np.log(np.where(weights > 0.0, weights, 1e-300))
        if kind == "wasserstein":
            diff = positions[:, None, :] - positions[None, :, :]
            absdiff = np.abs(diff)
            self.cost = absdiff.sum(axis=-1) if plan.ground == "l1" else (absdiff.max(axis=-1) if plan.ground ==
                                                                          "linf" else np.sqrt((diff ** 2).sum(axis=-1)))
            eye = np.eye(self.n)
            self._lp = dict(A_ub=self.cost.reshape(1, -1), b_ub=np.array([self.radius]),
                            A_eq=np.tile(eye, (1, self.n)).reshape(self.n, -1), b_eq=np.array(weights),
                            bounds=[(0.0, 1.0)] * (self.n * self.n))
        elif kind == "total-variation":
            eye = np.eye(self.n)
            budget_row = np.hstack([np.zeros((1, self.n)), 0.5 * np.ones((1, self.n))])
            self._lp = dict(A_ub=np.vstack([budget_row, np.hstack([eye, -eye]), np.hstack([-eye, -eye])]),
                            b_ub=np.concatenate([np.array([self.radius]), weights, -weights]),
                            A_eq=np.hstack([np.ones((1, self.n)), np.zeros((1, self.n))]), b_eq=np.array([1.0]),
                            bounds=[(0.0, 1.0)] * (2 * self.n))
        elif kind == "moment-first":
            rows, rhs = [], []
            for i in range(len(set_.names)):
                column = positions[:, i] - float(set_.mean[i])
                rows += [column, -column]
                rhs += [float(set_.mean_radius or 0.0)] * 2
            self._lp = dict(A_ub=np.vstack(rows), b_ub=np.array(rhs), A_eq=np.ones(self.n).reshape(1, -1),
                            b_eq=np.array([1.0]), bounds=[(0.0, 1.0)] * self.n)

    def worst(self, values: Any) -> _Worst:
        import numpy as np

        f = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(f)):
            raise _FitFailure("an attacked item is undefined at this point")
        if self.kind in ("total-variation", "wasserstein", "moment-first"):
            return self._worst_lp(f)
        if self.kind == "moment-second":
            return self._worst_moment2(f)
        if self.kind == "kl":
            return self._worst_kl(f)
        return self._worst_fdiv(f)

    def _worst_lp(self, f) -> _Worst:
        import numpy as np
        from scipy.optimize import linprog

        m = self._lp
        c = (np.concatenate([-f, np.zeros(self.n)]) if self.kind == "total-variation" else
             -np.repeat(f, self.n) if self.kind == "wasserstein" else -f)
        res = linprog(c, A_ub=m["A_ub"], b_ub=m["b_ub"], A_eq=m["A_eq"], b_eq=m["b_eq"], bounds=m["bounds"],
                      method="highs")
        if not res.success:
            raise DroUnsupportedError(f"the inner {self.kind} program failed: {res.message}")
        x = res.x
        p = (x[:self.n] if self.kind != "wasserstein" else x.reshape(self.n, self.n).sum(axis=1))
        p = np.where(p > 0.0, p, 0.0)
        upper = -float(res.ineqlin.marginals @ m["b_ub"] + res.eqlin.marginals @ m["b_eq"])
        duals = dict(dual_value=upper)
        gap = upper + float(res.fun)
        if self.kind == "wasserstein":
            beta = float(-res.ineqlin.marginals[0])
            duals["beta"] = beta
            bound = (self.radius * beta + float(np.sum(self.pi * np.max(f[None, :] - beta * self.cost, axis=1)))
                     if beta > 0.0 else float(self.pi @ f))
            duals["transport_dual"] = bound
            gap = max(gap, bound + float(res.fun))
            duals["dual_value"] = min(upper, bound)
        elif self.kind == "total-variation":
            duals["tv"] = float(0.5 * np.sum(x[self.n:]))
        else:
            mean = p @ self.pos
            duals["mean_deviation"] = float(np.max(np.abs(mean - np.array(self.set_.mean)))) if self.n else 0.0
        return _Worst(-float(res.fun), p, duals, max(0.0, gap), duals.get("tv", duals.get("mean_deviation")))

    def _worst_moment2(self, f) -> _Worst:
        import numpy as np
        from scipy.optimize import minimize

        set_ = self.set_
        mean = np.array(set_.mean, dtype=float)
        sd = np.array(set_.sd, dtype=float)
        radius = float(set_.mean_radius or 0.0)
        var_bound = (float(set_.cov_radius) * sd) ** 2
        d = self.pos.shape[1]

        def fun(p):
            return -float(p @ f)

        def cons_mean(sign, i):
            def value(p):
                return radius - sign * float(p @ self.pos[:, i] - mean[i])
            return {"type": "ineq", "fun": value}

        def cons_var(i):
            def value(p):
                m = float(p @ self.pos[:, i])
                return float(var_bound[i] - p @ ((self.pos[:, i] - m) ** 2))
            return {"type": "ineq", "fun": value}

        constraints = ([{"type": "eq", "fun": lambda p: float(np.sum(p) - 1.0)}]
                       + [cons_mean(s, i) for i in range(d) for s in (1.0, -1.0)]
                       + [cons_var(i) for i in range(d)])
        res = minimize(fun, self.pi, method="SLSQP", constraints=constraints, bounds=[(0.0, 1.0)] * self.n,
                       options={"ftol": DEFAULT_SLSQP_FTOL * 10.0, "maxiter": 300})
        p = np.where(res.x > 0.0, res.x, 0.0)
        p = p / np.sum(p) if np.sum(p) > 0.0 else p
        mean_now = p @ self.pos
        violation = max([float(np.sum(p) - 1.0), *[abs(float(mean_now[i] - mean[i])) - radius for i in range(d)],
                         *[float(p @ ((self.pos[:, i] - mean_now[i]) ** 2)) - var_bound[i] for i in range(d)]])
        return _Worst(-float(res.fun), p, {"violation": violation}, None, None, first_order=True)

    def _worst_kl(self, f) -> _Worst:
        import numpy as np
        from scipy.optimize import minimize_scalar
        from scipy.special import logsumexp

        def g(lam):
            return lam * self.radius + lam * float(logsumexp(f / lam + self.log_pi))

        scale = 1.0 + float(np.max(f) - np.min(f))
        res = minimize_scalar(g, bounds=(scale * KL_LAMBDA_SPAN[0], scale * KL_LAMBDA_SPAN[1]), method="bounded",
                              options={"xatol": scale * 1e-10})
        lam = float(res.x)
        shifted = (f - float(np.max(f))) / lam
        p = self.pi * np.exp(shifted)
        p = p / float(np.sum(p))
        value = float(res.fun)
        gap = value - float(p @ f)
        duals = {"lambda": lam, "dual_value": value}
        measured = float(self.ball.divergence(p, self.pi)) if self.ball is not None and self.ball.divergence else None
        return _Worst(value, p, duals, max(0.0, gap), measured)

    def _worst_fdiv(self, f) -> _Worst:
        import numpy as np
        from scipy.optimize import minimize

        ball, pi = self.ball, self.pi

        def g(z):
            lam, shift = math.exp(z[0]), float(z[1])
            terms = [pi[i] * ball.conjugate((f[i] - shift) / lam) for i in range(self.n)]
            return lam * self.radius + float(np.sum(terms)) * lam + shift

        scale = 1.0 + float(np.max(f) - np.min(f))
        res = minimize(g, [math.log(0.5 * scale), float(np.max(f))], method="L-BFGS-B",
                       bounds=[(math.log(scale * KL_LAMBDA_SPAN[0]), math.log(scale * KL_LAMBDA_SPAN[1])),
                               (float(np.min(f)) - 10.0 * scale, float(np.max(f)) + 10.0 * scale)])
        if not res.success:
            raise DroUnsupportedError(f"the inner {ball.label} dual failed: {res.message}")
        lam, shift = math.exp(float(res.x[0])), float(res.x[1])
        p = pi * np.array([max(0.0, ball.density((f[i] - shift) / lam)) for i in range(self.n)])
        p = p / float(np.sum(p))
        value = float(res.fun)
        measured = float(ball.divergence(p, pi)) if ball.divergence else None
        return _Worst(value, p, {"lambda": lam, "shift": shift, "dual_value": value},
                      max(0.0, value - float(p @ f)), measured)


def _axis_atoms(law: Distribution, plan: _Plan) -> tuple[Any, Any]:
    """One axis' reference atoms ``(values, weights)`` in the parameter's declared unit.

    An empirical law is its own grid; any other law is replaced by its
    equal-weight quantile grid at ``(j + 0.5) / m``, which is a discretisation
    the solver can honestly call the reference it attacks.
    """
    import numpy as np

    if law.kind == "empirical":
        values = np.array(law.samples, dtype=float)
        weights = (np.array(law.weights, dtype=float) if law.weights is not None
                   else np.full(len(values), 1.0 / len(values)))
        order = np.argsort(values, kind="stable")  # ascending, so grid lines and the boundary facts agree
        return values[order], weights[order] / float(np.sum(weights))
    m = max(2, plan.atoms_per_axis)
    q = (np.arange(m) + 0.5) / m
    kind = law.kind
    if kind == "uniform":
        from scipy.stats import uniform as _uniform

        ppf = _uniform(loc=law.lower, scale=law.upper - law.lower).ppf
    elif kind == "normal":
        from scipy.stats import norm

        ppf = norm(loc=law.mean, scale=law.sd).ppf
    elif kind == "truncated-normal":
        from scipy.stats import truncnorm

        ppf = truncnorm((law.lower - law.mean) / law.sd, (law.upper - law.mean) / law.sd,
                        loc=law.mean, scale=law.sd).ppf
    elif kind == "lognormal":
        from scipy.stats import lognorm

        ppf = lognorm(s=law.sigma_log, scale=law.median).ppf
    elif kind == "exponential":
        from scipy.stats import expon

        ppf = expon(scale=1.0 / law.rate).ppf
    else:
        raise DroUnsupportedError(f"law kind {kind!r} is not one DRO can discretise")
    return np.array([float(v) for v in ppf(q)], dtype=float), np.full(m, 1.0 / m)


def _merge_axis(values: Any, weights: Any, keep: int) -> tuple[Any, Any]:
    """Thin one sorted axis to ``keep`` atoms by merging neighbours on cumulative mass."""
    import numpy as np

    order = np.argsort(values, kind="stable")
    values, weights = values[order], weights[order]
    total = float(np.sum(weights))
    target, buckets, mass = total / keep, [], 0.0
    pending_v, pending_w = [], []

    def flush():
        if not pending_v:
            return
        buckets.append((sum(v * w for v, w in zip(pending_v, pending_w)) / sum(pending_w), sum(pending_w)))
        pending_v.clear()
        pending_w.clear()

    for i in range(len(values)):
        pending_v.append(float(values[i]))
        pending_w.append(float(weights[i]))
        mass += float(weights[i])
        if mass >= target and len(buckets) + len(pending_v) <= keep and len(buckets) < keep - 1:
            flush()
            mass = 0.0
    flush()
    out = np.array([b[0] for b in buckets]), np.array([b[1] for b in buckets])
    return out[0], out[1] / float(np.sum(out[1]))


def _joint_grid(axes: list[tuple[Any, Any]]) -> tuple[Any, Any]:
    """The product grid over the axes: joint atom positions and product weights."""
    import numpy as np

    counts = [len(values) for values, _ in axes]
    index = np.stack(np.meshgrid(*[np.arange(c) for c in counts], indexing="ij"), axis=-1).reshape(-1, len(axes))
    positions = np.stack([axes[i][0][index[:, i]] for i in range(len(axes))], axis=1)
    weights = np.ones(counts)
    for i, (_, w) in enumerate(axes):
        shape = [1] * len(axes)
        shape[i] = len(w)
        weights = weights * w.reshape(shape)
    return positions, weights.reshape(-1)


def _grid_of(source: Any, names: tuple[str, ...], up: UncertainProblem,
             plan: _Plan) -> tuple[Any, Any, tuple[_AxisFacts, ...]]:
    """``(positions, weights, facts)`` for one ambiguity set or kernel ball, support-clipped and thinned.

    Ball sets attack their empirical ``reference`` per axis; a moment set
    discretises the declared law of each of its axes. An ``interval`` support
    bounds the axis and clips the atom values into it; any other support kind is
    refused. Axes are merged down until the joint product fits ``max_atoms``. The
    facts report each axis' law, its surviving atoms, the support bounds it was
    confined to and whether that bound was declared or read off the law, which is
    what a certification boundary is read off.
    """
    import numpy as np

    if getattr(source, "reference", None):
        laws = list(source.reference)
    elif source.kind == "moment":
        laws = []
        for name in names:
            law = up.uncertainty.distribution_of(name)
            if law is None:
                raise DroUnsupportedError(f"moment set {source.name!r} needs a declared law on {name!r} to attack")
            laws.append(law)
    else:
        raise DroUnsupportedError(f"ambiguity set {source.name!r} carries no reference to attack")
    if len(laws) != len(names):
        raise DroUnsupportedError(f"ambiguity set {source.name!r} gives {len(laws)} references for {len(names)} axes")
    support = up.uncertainty.set_named(source.support) if getattr(source, "support", None) else None
    if support is not None and support.kind != "interval":
        raise DroUnsupportedError(f"support set {support.name!r} is {support.kind}; DRO honours interval supports")
    axes, bounds, declared = [], [], []
    for name, law in zip(names, laws):
        values, weights = _axis_atoms(law, plan)
        lower, upper = _law_support(law)
        on_support = support is not None and name in support.names
        if on_support:
            # The set the IR declares, not the reference law's own bounds, is what every law here is confined to:
            # a support wider than the law's mass is support the model admits and the grid may fail to carry.
            j = support.names.index(name)
            lower, upper = float(support.lower[j]), float(support.upper[j])
            values = np.clip(values, lower, upper)
        axes.append((values, weights))
        bounds.append((lower, upper))
        declared.append(on_support)
    counts = [len(v) for v, _ in axes]
    thinned = [False] * len(axes)
    while int(np.prod(counts)) > plan.max_atoms:
        j = int(np.argmax(counts))
        if counts[j] <= 1 or len(axes) > plan.max_atoms:
            raise DroUnsupportedError(f"{int(np.prod(counts))} joint atoms cannot fit max_atoms={plan.max_atoms}")
        counts[j] = max(1, -(-counts[j] // 2))
        axes[j] = _merge_axis(axes[j][0], axes[j][1], counts[j])
        thinned[j] = True
    facts = tuple(_AxisFacts(law, tuple(float(v) for v in values), lower, upper, is_declared, was_thinned)
                  for law, (values, _), (lower, upper), is_declared, was_thinned
                  in zip(laws, axes, bounds, declared, thinned))
    positions, weights = _joint_grid(axes)
    return positions, weights, facts


@dataclass(frozen=True)
class _AxisFacts:
    """One attacked axis: its law, its grid atoms ascending, and the support bounds the grid was cut to."""

    law: Distribution
    values: tuple[float, ...]
    lower: float
    upper: float
    declared: bool = False
    """Whether an ``interval`` set confined this axis, rather than the bounds being read off the law."""
    thinned: bool = False
    """Whether ``max_atoms`` merged this axis' atoms: merged atoms are a different law, not the reference."""

    @property
    def bounded(self) -> bool:
        """Whether the declared support of this axis is finite on both sides."""
        return math.isfinite(self.lower) and math.isfinite(self.upper)

    @property
    def discrete(self) -> bool:
        """Whether the law is empirical and kept whole, so its atoms are its own support."""
        return self.law.kind == "empirical" and not self.thinned

    @property
    def edge(self) -> float:
        """How far a support end sits from the atom nearest it: zero when the grid carries both ends."""
        if not self.bounded or (not self.declared and self.discrete):
            return 0.0
        return max(self.values[0] - self.lower, self.upper - self.values[-1]) if self.values else math.inf

    @property
    def cover(self) -> float | None:
        """The furthest a support point can sit from the atom standing for it; ``None`` when unbounded.

        For an axis whose atoms are its whole support the cover is zero. Otherwise
        it is the largest half-gap between neighbouring atoms, or the overhang of a
        support end no atom sits at, whichever is larger.
        """
        if not self.bounded:
            return None
        edge = self.edge
        if self.discrete and edge == 0.0:
            return 0.0
        inner = max(((self.values[i + 1] - self.values[i]) / 2.0 for i in range(len(self.values) - 1)), default=0.0)
        return max(inner, edge)


def _law_support(law: Distribution) -> tuple[float, float]:
    """:meth:`Distribution.support_si` read in the parameter's declared unit, so no unit conversion applies."""
    if law.kind in ("uniform", "truncated-normal"):
        return float(law.lower), float(law.upper)
    if law.kind == "empirical" and law.samples:
        return min(law.samples), max(law.samples)
    if law.kind in ("lognormal", "exponential"):
        return 0.0, math.inf
    return -math.inf, math.inf


GROUND_FACTOR = {"l1": 1.0}
"""How a grid-line slope bound converts to a bound in the ground metric: one for l1, ``sqrt(d)`` for l2, ``d`` for
linf, since the l1 length of a monotone grid path is at most those multiples of the ground distance."""


def _ground_factor(ground: str, axes: int) -> float:
    return GROUND_FACTOR[ground] if ground == "l1" else (axes ** 0.5 if ground == "l2" else float(axes))


def _grid_slope(facts: Sequence[_AxisFacts], values: Sequence[float], ground: str) -> float | None:
    """The steepest slope the atom values force along grid lines, in the ground metric; ``None`` if unmeasurable.

    A function whose slope along every grid line is at most ``A`` is
    ``A * ground_factor``-Lipschitz over the grid in the ground metric, because
    the l1 length of the monotone grid path between two atoms bounds their
    ground distance. Two atoms sharing a position but differing in value force
    an infinite slope, which refutes every finite constant.
    """
    import numpy as np

    counts = tuple(len(axis.values) for axis in facts)
    if len(values) != int(math.prod(counts)):
        return None
    f = np.asarray(values, dtype=float).reshape(counts)
    tol = 1e-9 * (1.0 + float(np.max(np.abs(f))))
    slope = 0.0
    for i, axis in enumerate(facts):
        v = np.asarray(axis.values, dtype=float)
        slab, dv = np.moveaxis(f, i, 0), np.diff(v)
        rise = np.diff(slab, axis=0)
        for j in range(len(dv)):
            step = float(np.max(np.abs(rise[j])))
            if dv[j] > tol:
                slope = max(slope, step / float(dv[j]))
            elif step > tol:
                return math.inf
    return slope * _ground_factor(ground, len(facts))


def _axis_convex(positions: Sequence[float], values: Sequence[float], tol: float) -> bool:
    """Whether attacked atom values are convex over their axis: successive slopes that never fall.

    ``positions`` are the axis' sorted atom values and ``values`` the attacked
    function on them. Atoms the grid repeats count as one point, so a rise
    across a repeated position is a contradiction and answers no.
    """
    span = positions[-1] - positions[0]
    merged, slope = 1e-9 * (span + 1.0), []
    for i in range(len(positions) - 1):
        gap, rise = positions[i + 1] - positions[i], values[i + 1] - values[i]
        if gap > merged:
            slope.append(rise / gap)
        elif abs(rise) > tol:
            return False
    return all(slope[i + 1] >= slope[i] - 2.0 * tol for i in range(len(slope) - 1))


@dataclass(frozen=True)
class _Boundary:
    """What one attacked item's certificate is exact over: the family, its grid, and the declared regularity."""

    kind: str
    facts: tuple[_AxisFacts, ...]
    radius: float
    ground: str
    lipschitz: float | None = None
    mean: float | None = None
    convex_declared: bool = False
    """Whether the caller declared the attacked function convex along the axis: atom values cannot show it."""

    @property
    def discrete(self) -> bool:
        return all(axis.discrete for axis in self.facts)

    @property
    def carried(self) -> bool:
        """Whether every axis' grid sits on both ends of the support it was confined to."""
        return all(axis.edge == 0.0 for axis in self.facts)

    @property
    def cover(self) -> float | None:
        """The joint grid's cover in the ground metric: per-axis covers combined the way distances are."""
        covers = [axis.cover for axis in self.facts]
        if any(cover is None for cover in covers):
            return None
        if self.ground == "l1":
            return float(sum(covers))
        if self.ground == "linf":
            return float(max(covers))
        return float(math.sqrt(sum(cover * cover for cover in covers)))

    def continuum_bound(self, values: Sequence[float], convex: bool | None) -> float | None:
        """The exact supremum over every law the IR admits on the declared support, or ``None``.

        Only a first-moment set confined to a declared support has one, and only
        on one axis: for a convex attacked function the worst law over a support
        ``[a, b]`` with mean ``m`` is the two-point law on the ends, and the mean
        box being convex, the best such mean is an endpoint of it. A set with no
        declared support admits mass anywhere, so no chord over what the grid
        happens to carry bounds it.
        """
        if self.kind != "moment-first" or len(self.facts) != 1 or self.mean is None or convex is not True:
            return None
        axis, values = self.facts[0], tuple(values)
        if not axis.declared or not axis.bounded or axis.upper <= axis.lower or len(values) < 2:
            return None
        span = axis.upper - axis.lower
        tol = 1e-9 * max(span, abs(axis.upper), abs(axis.lower))
        if abs(axis.values[0] - axis.lower) > tol or abs(axis.values[-1] - axis.upper) > tol:
            return None
        a, b = axis.lower, axis.upper
        m_lo, m_hi = max(a, self.mean - self.radius), min(b, self.mean + self.radius)
        if m_lo > m_hi:
            return None
        ends = (values[0], values[-1])
        return max(((b - m) * ends[0] + (m - a) * ends[1]) / span for m in (m_lo, m_hi))

    def seal(self, value: float, values: Sequence[float]) -> tuple[DroScope, DroValidity]:
        """This item's scope and the assumptions behind it, measured from the values at the reported point.

        The order is the boundary's: an independently computed bound the grid
        attains is exact over the continuum; failing that, a grid whose atoms are
        the model's whole support is exact over what it attacks; failing that, a
        declared Lipschitz constant the grid does not refute bounds the gap to the
        continuum without closing it; failing that, nothing is claimed.
        """
        measured = _grid_slope(self.facts, values, self.ground)
        declared, cover = self.lipschitz, self.cover
        gap = None if declared is None or measured is None else max(0.0, measured - declared)
        verified = declared is not None and gap is not None and gap <= LIPSCHITZ_TOL * (1.0 + abs(declared) + gap)
        convex = None if len(self.facts) != 1 else _axis_convex(
            self.facts[0].values, values, 1e-9 * (1.0 + max(abs(min(values)), abs(max(values)))))
        bound = self.continuum_bound(values, convex if self.convex_declared else None)
        carried, on_atoms = self.carried, self.discrete and self.carried
        if bound is not None and abs(bound - value) <= CERT_TOL * (1.0 + abs(bound)):
            scope = DroScope.MOMENT_BOUND_EXACT
        elif on_atoms:
            scope = DroScope.EMPIRICAL_AMBIGUITY_EXACT
        elif verified and cover is not None and self.kind in CONTINUUM_FAMILIES:
            bound = max([value + cover * declared * _slack_factor(self.kind, self.radius)]
                        + ([] if bound is None else [bound]))
            scope = DroScope.CONTINUOUS_SUPPORT_APPROXIMATE
        else:
            scope = DroScope.CONTINUOUS_SUPPORT_UNVERIFIED
        return scope, DroValidity("discrete" if on_atoms else "continuous",
                                  all(axis.bounded for axis in self.facts), carried, cover, declared, measured, gap,
                                  verified, convex, self.kind != "moment-second", bound,
                                  None if bound is None else max(0.0, bound - value), self.convex_declared)


CONTINUUM_FAMILIES = ("wasserstein", "total-variation", "moment-first")
"""The attacked families for which a declared Lipschitz constant buys a continuum bound at all: the ones whose
worst case moves continuously with the reference law, unlike a second-moment set's inner quadratic program."""


def _slack_factor(kind: str, radius: float) -> float:
    """How many times the grid cover a Lipschitz constant is worth of slack, by family.

    A Wasserstein ball's value moves by at most ``L`` times how far its
    reference moved. A first-moment set is driven by a mean that a discretised
    law can be off by one cover, and the value by one more. A total-variation
    ball moves the whole value range, whose span a cover changes by at most
    ``2 L cover``, once per side of its ``radius`` budget, plus the range term.
    """
    if kind == "wasserstein":
        return 1.0
    if kind == "moment-first":
        return 2.0
    return 1.0 + 2.0 * radius


@dataclass(frozen=True)
class _Item:
    """One attacked item: its adversary, its atom variants of the problem, and what it scores."""

    name: str
    is_objective: bool
    kind: str
    radius: float | None
    inner: _Inner
    variants: tuple[OptimizationProblem, ...]
    deterministic: bool = False
    boundary: _Boundary | None = None


class _DroFit:
    """The worst-case surrogate: every attacked item reweighted by its adversary at each point.

    The grids are fixed, so the surrogate is a deterministic function of
    ``x``; one aggregate point costs one IR evaluation per atom of every
    attacked item (plus one for the unattacked items, evaluated once), and a
    backend that asks for the objective and the constraints at one point pays
    once. The adversary's mass vector and the atom values it was computed from
    are kept per point, so a certificate always describes the point reported
    with it and not merely the last point the backend probed.
    """

    def __init__(self, inner: OptimizationProblem, space: Space, items: Sequence[_Item],
                 tools: Mapping[str, Callable[..., Any]] | None, counter: _Counter):
        self.inner, self.space, self.tools, self.counter = inner, space, tools, counter
        self.items = tuple(items)
        self.sign = -1.0 if inner.objectives[0].sense == "maximize" else 1.0
        self.objective_name = inner.objectives[0].name
        self.n_evals = sum(len(item.variants) or 1 for item in items)
        self._cache: dict[tuple[float, ...], tuple] = {}
        self.best: Point | None = None
        self._best_key: tuple | None = None
        self.worst: dict[str, _Worst] = {}
        self.reference: dict[str, float] = {}
        self.values: dict[str, tuple[float, ...]] = {}

    def __call__(self, vector: Sequence[float]) -> Point:
        key = tuple(float(v) for v in vector)
        cached = self._cache.get(key)
        if cached is None:
            self.counter.spend(self.n_evals)
            point = self._evaluate(key)
            cached = (point, dict(self.worst), dict(self.reference), dict(self.values))
            self._cache[key] = cached
        else:
            self.worst, self.reference, self.values = cached[1], cached[2], cached[3]
        point = cached[0]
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
        import numpy as np

        x = self.space.decode(key)
        self.worst, self.reference, self.values = {}, {}, {}
        objective_worst = None
        values: dict[str, float] = {}
        for item in self.items:
            column, residuals = [], {item.name: []}
            if item.is_objective or not item.deterministic:
                for variant in item.variants:
                    try:
                        ev = variant.evaluate(x, self.tools)
                    except Exception as exc:
                        self.counter.failures += 1
                        self.counter.last_failure = str(exc)
                        inf = math.inf
                        return Point(x, {}, {}, (inf,), (inf,) * len(self.inner.constraints), False, inf,
                                     failed=True, vector=key, band=inf)
                    if item.is_objective:
                        column.append(float(ev.objectives[self.objective_name]))
                    else:
                        residuals[item.name].append(float(ev.residuals[item.name]))
            if item.deterministic:
                try:
                    ev = self.inner.evaluate(x, self.tools)
                except Exception as exc:
                    self.counter.failures += 1
                    self.counter.last_failure = str(exc)
                    inf = math.inf
                    return Point(x, {}, {}, (inf,), (inf,) * len(self.inner.constraints), False, inf, failed=True,
                                 vector=key, band=inf)
                column = [float(ev.objectives[self.objective_name])] if item.is_objective else []
                residuals = {item.name: [] if item.is_objective else [float(ev.residuals[item.name])]}
            array = np.array(column or residuals[item.name], dtype=float)
            reference = float(item.inner.pi @ array) if len(array) > 1 else float(array[0])
            worst = (item.inner.worst(array) if not item.deterministic
                     else _Worst(float(array[0]), None, {}, None, None))
            self.worst[item.name] = worst
            self.reference[item.name] = reference
            self.values[item.name] = tuple(float(v) for v in array)
            if item.is_objective:
                objective_worst = worst.value
            else:
                values[item.name] = worst.value
        g = tuple(_finite(values[c.name]) for c in self.inner.constraints)
        violation = (sum(max(c.violation(r), 0.0) / c.allowance(1.0) for c, r in zip(self.inner.constraints, g))
                     if all(map(math.isfinite, g)) else math.inf)
        return Point(x, {self.objective_name: objective_worst}, values, (self.sign * objective_worst,), g,
                     self.inner.constraints_satisfied(x, values), violation, vector=key,
                     band=band_fraction(self.inner, values))


def _finite(value: float) -> float:
    return value if math.isfinite(value) else math.inf


def _items_of(up: UncertainProblem, plan: _Plan,
              kernel: Mapping[str, FDivBall] | None) -> tuple[list[_Item], dict[str, dict]]:
    """Every attacked or plain item, with its adversary, atom variants and certification boundary built.

    A kernel ball replaces the IR set its name refers to, exactly as a
    ``kernel_sets`` entry overrides a robust counterpart's set. The second
    element maps each attacked IR set name to its grid size, for the evidence.
    """
    operators = _operators_by_name(up)
    items: list[_Item] = []
    grid_info: dict[str, dict] = {}
    lipschitz = plan.lipschitz
    for constraint in up.problem.constraints:
        operator = operators.get(constraint.name)
        reads = _reads_uncertainty(constraint) & set(up.xi_names)
        if operator is None or operator.operator == "identity":
            if reads:
                raise DroUnsupportedError(f"constraint {constraint.name!r} reads uncertain {sorted(reads)} but is "
                                          f"not scored by any risk operator")
            items.append(_plain(constraint.name, False))
            continue
        if operator.operator != "dro_expectation":
            raise DroUnsupportedError(f"constraint {constraint.name!r} is scored by {operator.operator!r}, which "
                                      f"{SOLVER_ID} does not implement")
        if constraint.sense == "==":
            raise DroUnsupportedError(f"constraint {constraint.name!r} is an equality scored by dro_expectation; "
                                      f"split it into two inequalities")
        items.append(_attacked(up, operator, constraint.name, False, plan, kernel, grid_info, lipschitz))
    objective = up.problem.objectives[0]
    operator = operators.get(objective.name) if isinstance(objective.name, str) else None
    reads = _reads_uncertainty(objective) & set(up.xi_names)
    if operator is None or operator.operator == "identity":
        if reads:
            raise DroUnsupportedError(f"objective {objective.name!r} reads uncertain {sorted(reads)} but is not "
                                      f"scored by any risk operator")
        items.append(_plain(objective.name, True))
    else:
        if operator.operator != "dro_expectation":
            raise DroUnsupportedError(f"objective {objective.name!r} is scored by {operator.operator!r}; "
                                      f"{SOLVER_ID} minimises a worst-case expectation")
        items.append(_attacked(up, operator, objective.name, True, plan, kernel, grid_info, lipschitz))
    unknown = sorted(set(lipschitz or {}) - {item.name for item in items})
    if unknown:
        raise ValueError(f"a Lipschitz constant was declared for {unknown}, which this problem does not attack")
    unknown = sorted(plan.convex - {item.name for item in items})
    if unknown:
        raise ValueError(f"convexity was declared for {unknown}, which this problem does not attack")
    return items, grid_info


def _plain(name: str, is_objective: bool) -> _Item:
    """An item reading no uncertain parameter: the adversary has nothing to say about it."""
    return _Item(name, is_objective, "deterministic", None, _NullInner(), (), deterministic=True)


class _NullInner:
    """The adversary of a deterministic item: a fixed reference weight of one."""

    pi = (1.0,)

    def worst(self, values):
        raise AssertionError("a deterministic item never calls worst()")


def _attacked(up: UncertainProblem, operator: Operator, name: str, is_objective: bool, plan: _Plan,
              kernel: Mapping[str, FDivBall] | None, grid_info: dict[str, dict],
              lipschitz: Mapping[str, float] | None = None) -> _Item:
    """One ``dro_expectation`` item: its set (or kernel ball), grid, adversary, atom variants and boundary."""

    key = operator.ambiguity
    ball = (kernel or {}).get(str(key))
    set_ = None if ball is not None else up.uncertainty.ambiguity_set_named(str(key))
    if ball is None and set_ is None:
        raise DroUnsupportedError(f"operator on {name!r} ranges over unknown ambiguity set {key!r}")
    source = ball if ball is not None else set_
    names = tuple(source.names) or tuple(up.xi_names)
    kind = ball.label if ball is not None else set_.kind
    if kind == "moment":
        kind = "moment-second" if set_.moments == "second" else "moment-first"
        if set_.moments == "second" and (not set_.sd or set_.cov_radius is None):
            raise DroUnsupportedError(f"moment set {set_.name!r} claims second moments without sd and cov_radius")
    positions, weights, facts = _grid_of(source, names, up, plan)
    if kind == "moment-first":
        radius = float(set_.mean_radius or 0.0)
    elif kind == "moment-second":
        radius = float(set_.cov_radius)
    else:
        radius = float(source.radius)
    inner = _Inner(kind, positions, weights, radius, plan, ball=ball, set_=set_)
    variants = tuple(replace(up.problem, parameters=_with_values(up.problem.parameters, names, row))
                     for row in positions)
    mean = float(set_.mean[0]) if kind == "moment-first" and len(names) == 1 and set_.mean else None
    declared = None if not lipschitz or name not in lipschitz else float(lipschitz[name])
    if declared is not None and (not math.isfinite(declared) or declared < 0.0):
        raise ValueError(f"a Lipschitz constant on {name!r} must be a finite non-negative number, not {declared!r}")
    boundary = _Boundary(kind, facts, radius, plan.ground, declared, mean, name in plan.convex)
    grid_info[str(key)] = {"kind": kind, "atoms": len(weights), "radius": radius,
                          "axes": [axis.law.kind for axis in facts],
                          "bounded": all(axis.bounded for axis in facts)}
    return _Item(name, is_objective, kind, radius, inner, variants, boundary=boundary)


class DroSolver:
    """Distributionally robust optimisation over moment, Wasserstein and divergence ambiguity sets.

    ``solve`` takes an :class:`~orbitopt.optimization.UncertainProblem` (a
    deterministic problem is refused) and returns a :class:`DROSolution`. A
    divergence the IR does not model enters through ``kernel_ambiguity``,
    keyed by the IR set an ``dro_expectation`` operator names, as a robust
    counterpart takes a ``PolyhedralSet`` through ``kernel_sets``.
    """

    CAPABILITY = SolverCapability(
        solver_id=SOLVER_ID, backend="scipy", max_form=Form.SMOOTH, convergence="first_order",
        requires_uncertainty=True, supports_constraints=True, supports_equality=True, needs_finite_bounds=True,
        iteration_cap=True,
        options={"atoms_per_axis": OptionSpec(int, 2, 2000, default=DEFAULT_ATOMS_PER_AXIS),
                 "max_atoms": OptionSpec(int, 4, 20000, default=DEFAULT_MAX_ATOMS),
                 "ground_metric": OptionSpec(str, choices=("l1", "l2", "linf")),
                 "validation_samples": OptionSpec(int, 8, 200000, default=DEFAULT_VALIDATION_SAMPLES),
                 "confidence": OptionSpec(float, 0.5, 0.999, default=DEFAULT_CONFIDENCE)})

    UNCERTAINTY = UncertaintyCapability(SOLVER_ID, classes=(UncertaintyClass.DISTRIBUTIONALLY_ROBUST,))
    """What this backend implements under uncertainty: the worst-case expectation, nothing else."""

    @property
    def capability(self) -> SolverCapability:
        """The declared capability, with availability probed now."""
        return replace(self.CAPABILITY, unavailable_reason=backend_missing(self.CAPABILITY.backend))

    def solve(self, problem: OptimizationProblem | UncertainProblem, *, budget: Budget | None = None,
              seed: int = 0, x0: Mapping[str, float] | None = None, options: Mapping[str, Any] | None = None,
              tools: Mapping[str, Callable[..., Any]] | None = None, max_backend_iterations: int | None = None,
              kernel_ambiguity: Mapping[str, FDivBall] | None = None,
              lipschitz: Mapping[str, float] | None = None,
              require_continuous_support: bool = False, convex: Sequence[str] = ()) -> DROSolution:
        """Minimise the worst-case expectation of ``problem`` and report what the plain law says about it.

        The options are this solver's ``CAPABILITY.options``;
        ``kernel_ambiguity`` replaces named ambiguity sets with kernel balls.
        ``lipschitz`` declares, per attacked item, a Lipschitz constant of its
        attacked quantity in the ground metric — the only route by which a
        discretised continuous law can be given a continuous-support scope, and
        the solver tests the declaration against the atom values instead of
        taking it on faith. ``convex`` names attacked items the caller declares
        convex along their axis, the premise of the moment chord bound; the atom
        values can refute it but never establish it, so without the declaration
        no item is tagged ``MOMENT_BOUND_EXACT``. ``require_continuous_support``
        refuses the run unless every attacked item earns a scope that is exact over the
        continuum the IR declares, rather than reporting a grid number under a
        weaker one. ``budget.max_iterations`` is the agent runtime's loop cap and
        is ignored here, as for every other solver.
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
        structure = classify(inner)
        refusal = (capability.unavailable_reason
                   or capability.uncertainty_rejection(0 if wrapper is None else len(wrapper.xi_names))
                   or capability.rejection(structure)
                   or (self.uncertainty_rejection(wrapper) if wrapper is not None
                       else f"{SOLVER_ID} takes an UncertainProblem; this problem carries no uncertainty model"))
        if refusal is not None:
            return _refused(inner, capability, budget, seed, options, started, refusal)
        try:
            plan = _Plan(options, max_backend_iterations, lipschitz, require_continuous_support, convex)
        except ValueError as exc:
            raise ValueError(f"{capability.solver_id}: {exc}") from None
        space = Space.of(inner)
        counter = _Counter(budget, started)
        try:
            items, grid_info = _items_of(wrapper, plan, kernel_ambiguity)
            fit = _DroFit(inner, space, items, tools, counter)
            point, iterations, converged = _minimize(fit, space, space.start(x0), plan, seed)
        except BudgetExhausted as exc:
            return _refused(inner, capability, budget, seed, options, started, str(exc), exc.termination,
                            counter.count)
        except (DroUnsupportedError, ValueError) as exc:
            return _refused(inner, capability, budget, seed, options, started, f"{type(exc).__name__}: {exc}",
                            evaluations=counter.count)
        except Exception as exc:  # noqa: BLE001 - any backend failure becomes an honest ERROR result
            return _refused(inner, capability, budget, seed, options, started, f"{type(exc).__name__}: {exc}",
                            evaluations=counter.count)
        if point is None or point.failed:
            return _refused(inner, capability, budget, seed, options, started,
                            f"every evaluation failed, the last with: {counter.last_failure}",
                            evaluations=counter.count)
        return _reported(inner, wrapper, capability, budget, seed, options, plan, counter, fit, point, iterations,
                         converged, items, grid_info, kernel_ambiguity, tools, started)

    def uncertainty_rejection(self, wrapper: UncertainProblem) -> str | None:
        """Why this solver cannot carry ``wrapper``'s uncertainty section; ``None`` when it can.

        Every scored item must be a worst-case expectation or read no uncertain
        parameter at all: this solver neither averages (that is SAA) nor
        maximises over a set (that is the robust counterpart), so a foreign
        operator is refused by name rather than quietly reinterpreted.
        """
        model = wrapper.uncertainty
        scored = {o.name: o for o in model.constraint_operators}
        scored.update({o.name: o for o in model.objective_operators})
        objective = wrapper.problem.objectives[0]
        operator = scored.get(objective.name) if isinstance(objective.name, str) else None
        if operator is not None and operator.operator not in ("dro_expectation", "identity"):
            return (f"{SOLVER_ID} minimises a worst-case expectation, and {objective.name!r} is scored by "
                    f"{operator.operator!r}")
        if operator is None and _reads_uncertainty(objective) & set(wrapper.xi_names):
            return (f"{SOLVER_ID} needs the objective {objective.name!r} to carry a dro_expectation operator, or to "
                    f"read no uncertain parameter")
        for item in model.constraint_operators:
            if item.operator not in ("dro_expectation", "identity"):
                return (f"{SOLVER_ID} hedges every uncertain constraint against its ambiguity set, and constraint "
                        f"{item.name!r} is scored by {item.operator!r}")
        if any(c.sense == "==" and c.name in scored and scored[c.name].operator == "dro_expectation"
               for c in wrapper.problem.constraints):
            return f"{SOLVER_ID} needs an equality scored by dro_expectation split into two inequalities"
        return self.UNCERTAINTY.rejection(classify_uncertainty(wrapper))


def solve_dro(up: UncertainProblem, *, budget: Budget | None = None, seed: int = 0,
              x0: Mapping[str, float] | None = None, options: Mapping[str, Any] | None = None,
              tools: Mapping[str, Callable[..., Any]] | None = None, max_backend_iterations: int | None = None,
              kernel_ambiguity: Mapping[str, FDivBall] | None = None,
              lipschitz: Mapping[str, float] | None = None,
              require_continuous_support: bool = False, convex: Sequence[str] = ()) -> DROSolution:
    """Solve ``up`` with the DRO solver: the module-level entry, as :func:`solve_robust` is for E16-04.

    ``lipschitz``, ``convex`` and ``require_continuous_support`` are the certification
    boundary inputs described on :meth:`DroSolver.solve`.
    """
    return DroSolver().solve(up, budget=budget, seed=seed, x0=x0, options=options, tools=tools,
                             max_backend_iterations=max_backend_iterations, kernel_ambiguity=kernel_ambiguity,
                             lipschitz=lipschitz, require_continuous_support=require_continuous_support,
                             convex=convex)


def _boundary_note(scope: DroScope, validity: DroValidity) -> str:
    """Why ``scope`` is what it is, in one clause: the boundary's own account of its limits."""
    if scope is DroScope.MOMENT_BOUND_EXACT:
        return ("the grid answer equals the closed-form bound over the whole declared support, so every law the "
                "IR admits is covered")
    if scope is DroScope.EMPIRICAL_AMBIGUITY_EXACT:
        return "the grid atoms are the support the model declares: exact as attacked, and claiming nothing off them"
    if scope is DroScope.CONTINUOUS_SUPPORT_APPROXIMATE:
        return (f"a grid cover of {validity.grid_cover:.3g} times the declared Lipschitz constant bounds the gap to "
                "the continuum, but does not close it")
    if not validity.support_bounded:
        return "the support is unbounded, so the grid omits support the model still admits mass on"
    if not validity.support_carried:
        return "the support the model admits reaches past the atoms the grid carries, and nothing spans the difference"
    if validity.convex_on_grid and not validity.convex_declared:
        return ("the atom values are convex, but convexity between atoms was not declared (convex=), so the chord "
                "is not shown to be the supremum over the continuum")
    if validity.lipschitz is None:
        return "a continuous law was discretised and no Lipschitz constant was declared, so nothing bounds the grid"
    if not validity.lipschitz_verified:
        return ("the declared Lipschitz constant is refuted by the atom values, so the discretised grid cannot "
                "report a continuous bound")
    return "this family's worst case has no closed-form continuum bound, so the grid value is all it can report"


def _refused(inner: OptimizationProblem, capability: SolverCapability, budget: Budget, seed: int,
             options: Mapping[str, Any], started: float, reason: str,
             termination: Termination = Termination.ERROR, evaluations: int = 0) -> DROSolution:
    """An honest result for a run that produced no point: a refusal, a budget stop, or all evaluations failed."""
    return DROSolution(problem_digest=inner.digest(), solver_id=capability.solver_id, termination=termination,
                       solver_converged=False, constraints_satisfied=False, x={}, objective_values={},
                       constraint_residuals={}, evaluations=evaluations, iterations=None,
                       wall_time_s=time.perf_counter() - started, message=reason,
                       objective=inner.objectives[0].name)


def _reported(inner, wrapper, capability, budget, seed, options, plan, counter, fit, point, iterations, converged,
              items, grid_info, kernel_ambiguity, tools, started) -> DROSolution:  # noqa: PLR0913
    """The result of a run that converged far enough to have a point: certificates, evidence, and the verdict."""
    fit(point.vector)
    dro_items, gaps = [], []
    for item in items:
        worst = fit.worst[item.name]
        reference = fit.reference[item.name]
        certified = (worst.gap is not None and worst.gap <= CERT_TOL * (1.0 + abs(worst.value))
                     and not worst.first_order)
        if worst.gap is not None:
            gaps.append(worst.gap)
        weights = (tuple(round(float(w), 9) for w in worst.p) if worst.p is not None and len(worst.p) <= 64 else None)
        scope, validity = ((DroScope.EMPIRICAL_AMBIGUITY_EXACT, DETERMINISTIC_VALIDITY) if item.boundary is None
                           else item.boundary.seal(worst.value, fit.values[item.name]))
        dro_items.append(DroItem(item.name, item.kind, item.is_objective, item.radius, worst.value, reference,
                                 weights, dict(worst.duals), worst.gap, worst.divergence, certified, scope, validity))
    gap = max(gaps) if gaps else None
    certified = bool(dro_items) and all(d.certified for d in dro_items)
    scope = min((d.scope for d in dro_items), key=lambda s: s.rank)
    model_certified = certified and all(d.scope.exact_on_model and d.validity.inner_exact for d in dro_items)
    continuous_certified = model_certified and scope is DroScope.MOMENT_BOUND_EXACT
    if plan.require_continuous_support and not continuous_certified:
        missing = "; ".join(f"{d.name}: {d.scope.value.replace('_', ' ')} - {_boundary_note(d.scope, d.validity)}"
                            for d in dro_items if d.scope is not DroScope.MOMENT_BOUND_EXACT)
        return _refused(inner, capability, budget, seed, options, started,
                        "require_continuous_support refused the run: no attacked item's certificate is exact over "
                        f"the continuum the IR declares ({missing})",
                        evaluations=counter.count)
    estimate, note = None, ""
    try:
        sampler = _Sampler(wrapper, inner)
        estimate = sampler.validate(inner, point.x, seed + 6007, plan.validation_samples, plan.confidence, tools,
                                    counter)
    except BudgetExhausted as exc:
        note = f"; out-of-sample validation stopped by {exc}"
    except Exception as exc:  # noqa: BLE001 - an unsampleable law costs the out-of-sample number, not the point
        note = f"; no out-of-sample estimate: {type(exc).__name__}: {exc}"
    if not point.feasible:
        termination = Termination.INFEASIBLE
        message = "no point satisfied the worst-case constraints"
    elif not converged:
        termination = Termination.STALLED
        message = f"the inner solver stalled; duality gap {gap:.4g}" if gap is not None else "the inner solver stalled"
    else:
        termination = Termination.CONVERGED
        message = (f"converged over {fit.n_evals} atoms; worst-case objective {point.objectives[fit.objective_name]:.6g}"
                   + (f"; duality gap {gap:.4g}" if gap is not None else "")
                   + f"; boundary {scope.value}")
    message += note
    if counter.failures:
        message += f"; {counter.failures} evaluations failed, the last: {counter.last_failure}"
    certificate = {"duality_gap": gap, "certified": all(d.certified for d in dro_items), "scope": scope.value,
                   "model_certified": model_certified, "continuous_support_certified": continuous_certified,
                   "items": {d.name: {"kind": d.kind, "radius": d.radius, "scope": d.scope.value,
                                      "note": _boundary_note(d.scope, d.validity), **d.validity.to_dict()}
                             for d in dro_items}}
    evidence = [Evidence("analytical", "worst-case measures over the atom grid, one per attacked item",
                         {"items": {d.name: {"kind": d.kind, "radius": d.radius, "worst_value": d.worst_value,
                                             "reference_value": d.reference_value, "divergence": d.divergence,
                                             "duality_gap": d.duality_gap, "weights": d.weights} for d in dro_items},
                          "grids": grid_info, "kernel_ambiguity": sorted(kernel_ambiguity or {}) or None},
                         producer=SOLVER_ID, problem_digest=inner.digest()),
                Evidence("solver", f"{SOLVER_ID} stopped: {termination.value}",
                         {"backend": capability.backend,
                          "backend_version": str(getattr(sys.modules.get("scipy"), "__version__", "not imported")),
                          "seed": seed, "atoms": fit.n_evals, "options": dict(options),
                          "xi": list(wrapper.xi_names), "objective": fit.objective_name,
                          "expected_objective": None if estimate is None else estimate[0],
                          "scope": scope.value},
                         producer=SOLVER_ID, problem_digest=inner.digest()),
                Evidence("optimality_certificate",
                         (f"every attacked item closed its inner duality gap to {gap:.3g}" if gap is not None
                          else "no inner dual gap was computable for this family mix"),
                          certificate, producer=SOLVER_ID, problem_digest=inner.digest())]
    return DROSolution(
        problem_digest=inner.digest(), solver_id=capability.solver_id, termination=termination,
        solver_converged=termination is Termination.CONVERGED,
        constraints_satisfied=inner.constraints_satisfied(point.x, point.residuals), x=dict(point.x),
        objective_values={k: float(v) for k, v in point.objectives.items() if math.isfinite(v)},
        constraint_residuals={k: float(v) for k, v in point.residuals.items() if math.isfinite(v)},
        evaluations=counter.count, iterations=iterations, wall_time_s=time.perf_counter() - started,
        message=message, evidence=tuple(evidence), objective=fit.objective_name, xi=tuple(wrapper.xi_names),
        items=tuple(dro_items), n_atoms=fit.n_evals,
        worst_case_objective=float(point.objectives[fit.objective_name]),
        reference_objective=fit.reference.get(fit.objective_name),
        expected_objective=None if estimate is None else estimate[0],
        expected_objective_interval=None if estimate is None else estimate[1], duality_gap=gap,
        optimality_certified=certified, scope=scope, model_certified=model_certified,
        continuous_support_certified=continuous_certified)


# --------------------------------------------------------------------------- radius calibration


def concentration_radius(problem: UncertainProblem | Mapping[str, Any], *, confidence: float = 0.95,
                         bins: int = 4, set_name: str | None = None) -> dict[str, Any]:
    """Radii a finite sample is supposed to cover, per ambiguity set: guidance, not a guarantee for one law.

    For a ``wasserstein`` set the bound is Massart's DKW inequality per axis
    (the one-dimensional Wasserstein-1 distance is the CDF deviation) summed
    over axes, which bounds the joint distance for a product coupling; for
    ``total-variation`` the sample is first binned (``bins`` quantile bins per
    axis, since a continuous law is never within TV of its empirical measure)
    and a per-bin Hoeffding bound is union-bounded over bins and axes; for a
    ``moment`` set the mean radius is the per-axis Hoeffding range bound and
    the ``cov_radius`` fraction inflates the sample spread by the chi-square
    quantile. Every ``beta = 1 - confidence`` is split over the axes and bins
    it applies to. A KL ball has no finite-sample coverage bound — its
    divergence from a continuous truth is infinite on any finite grid — and is
    refused with that advice. ``set_name`` narrows the answer to one set.
    """
    import math

    beta = 1.0 - float(confidence)
    up = (problem if isinstance(problem, UncertainProblem) else parse_mapping(problem))
    errors = validate_uncertain_problem(up)
    if errors:
        raise InvalidProblemError(errors)
    out: dict[str, Any] = {}
    for set_ in up.uncertainty.ambiguity_sets:
        if set_name is not None and set_.name != set_name:
            continue
        axes = list(set_.names) or list(up.xi_names)
        laws = list(set_.reference) if set_.reference else [up.uncertainty.distribution_of(n) for n in axes]
        if set_.kind == "kl" or any(law is None for law in laws):
            raise DroUnsupportedError(f"ambiguity set {set_.name!r} has no samples to concentrate around")
        samples = [list(law.samples) for law in laws]
        if any(len(s) < 4 for s in samples):
            raise DroUnsupportedError(f"ambiguity set {set_.name!r} needs empirical samples to concentrate around")
        d, n = len(axes), min(len(s) for s in samples)
        if set_.kind == "wasserstein":
            eps = math.sqrt(math.log(2.0 * d / beta) / (2.0 * n))
            out[set_.name] = float(sum(max(s) - min(s) for s in samples)) * eps
        elif set_.kind == "total-variation":
            eps = math.sqrt(math.log(4.0 * bins * d / beta) / (2.0 * n))
            out[set_.name] = 0.5 * bins * d * eps
        elif set_.kind == "moment":
            from scipy.stats import chi2

            eps = math.sqrt(math.log(2.0 * d / beta) / (2.0 * n))
            result: dict[str, Any] = {"mean_radius": float(max(_range(s) for s in samples)) * eps}
            if set_.moments == "second":
                inflate = []
                for s in samples:
                    m = sum(s) / len(s)
                    v = sum((x - m) ** 2 for x in s) / (len(s) - 1)
                    hi = math.sqrt(v * (len(s) - 1) / chi2.ppf(beta / (2.0 * d), len(s) - 1))
                    inflate.append(max(0.0, (hi - math.sqrt(v)) / math.sqrt(v)) if v > 0.0 else 1.0)
                result["cov_radius"] = float(max(inflate))
            out[set_.name] = result
        else:
            raise DroUnsupportedError(f"ambiguity set {set_.name!r} of kind {set_.kind!r} has no radius formula")
    if not out:
        raise DroUnsupportedError("the problem declares no ambiguity set to calibrate")
    return out


def _range(values: Sequence[float]) -> float:
    return max(values) - min(values)


def cross_validate_radius(problem: UncertainProblem, candidates: Sequence[float], *, criterion: str = "mean",
                          tail_level: float = DEFAULT_TAIL_LEVEL, samples: int = 256, seed: int = 0,
                          kernel_ambiguity: Mapping[str, FDivBall] | None = None,
                          options: Mapping[str, Any] | None = None,
                          budget: Budget | None = None) -> RadiusCurve:
    """Fit at each candidate radius on half the reference, score on rows the fit never saw, and pick.

    Each ball set's empirical reference is split by alternating index: the fit
    sees the even rows, and a candidate is judged by the expected objective
    (``criterion="mean"``) or its upper ``1 - tail_level`` CVaR
    (``criterion="tail"``) of the fitted point on ``samples`` Monte Carlo rows
    drawn from the parameters' declared laws. A ``moment`` set has its
    ``mean_radius`` set to the candidate (the ``cov_radius`` is left as
    declared); a ball set has its ``radius``. Kernel balls are rebuilt with the
    halved reference and the candidate radius. This is the honest way to choose
    a KL radius, which no finite-sample bound calibrates.
    """
    up = problem
    errors = validate_uncertain_problem(up)
    if errors:
        raise InvalidProblemError(errors)
    if criterion not in ("mean", "tail"):
        raise ValueError(f"criterion must be mean or tail, not {criterion!r}")
    candidates = [float(r) for r in candidates]
    means: list[float | None] = []
    tails: list[float | None] = []
    for radius in candidates:
        trained, trained_kernel = _reshaped_reference(up, kernel_ambiguity, radius)
        try:
            solution = solve_dro(trained, budget=budget, seed=seed, options=options,
                                 kernel_ambiguity=trained_kernel)
        except InvalidProblemError:
            means.append(None)
            tails.append(None)
            continue
        if solution.termination not in (Termination.CONVERGED, Termination.STALLED) or not solution.x:
            means.append(None)
            tails.append(None)
            continue
        values, _ = _out_of_sample(trained, solution.x, seed + 7717, samples, tail_level)
        if values is None:
            means.append(None)
            tails.append(None)
            continue
        means.append(values[0])
        tails.append(values[1])
    scores = tails if criterion == "tail" else means
    paired = [(r, s) for r, s in zip(candidates, scores) if s is not None]
    best = min(paired, key=lambda p: p[1])[0] if paired else None
    return RadiusCurve(tuple(candidates), tuple(means), tuple(tails), float(tail_level), criterion, best)


def _reshaped_reference(up: UncertainProblem, kernel: Mapping[str, FDivBall] | None,
                        radius: float) -> tuple[UncertainProblem, Mapping[str, FDivBall] | None]:
    """The problem with every ambiguity ball halved to its even-index reference rows and re-rounded to ``radius``."""
    sets = []
    for set_ in up.uncertainty.ambiguity_sets:
        if set_.kind == "moment":
            sets.append(replace(set_, mean_radius=float(radius)))
        else:
            fields: dict[str, Any] = {"radius": float(radius)}
            if set_.reference:
                fields["reference"] = tuple(_halved(law) for law in set_.reference)
            sets.append(replace(set_, **fields))
    rebuilt = None
    if kernel:
        rebuilt = {name: replace(ball, radius=float(radius), reference=tuple(_halved(law) for law in ball.reference))
                   for name, ball in kernel.items()}
    model = replace(up.uncertainty, ambiguity_sets=tuple(sets))
    return replace(up, problem=up.problem, uncertainty=model), rebuilt


def _halved(law: Distribution) -> Distribution:
    """The empirical law on this law's even-index samples (weights aligned when it has them)."""
    if law.kind != "empirical" or not law.samples:
        return law
    index = range(0, len(law.samples), 2)
    samples = tuple(law.samples[i] for i in index)
    weights = None if law.weights is None else tuple(law.weights[i] for i in index)
    return replace(law, samples=samples, weights=weights)


def _out_of_sample(up: UncertainProblem, x: Mapping[str, float], seed: int, n: int,
                   tail_level: float) -> tuple[tuple[float, float, float] | None, None]:
    """``(mean, tail, n)`` of the objective at ``x`` over ``n`` fresh rows of the declared laws, or ``None``."""
    import numpy as np

    try:
        sampler = _Sampler(up, up.problem)
        rows = sampler.variants(up.problem, sampler.cube(seed, n, "monte-carlo", False))
    except Exception:  # noqa: BLE001 - no samplable law means no out-of-sample number, which the curve reports
        return None, None
    sign = -1.0 if up.problem.objectives[0].sense == "maximize" else 1.0
    name = up.problem.objectives[0].name
    values = []
    for variant in rows:
        try:
            values.append(sign * float(variant.evaluate(x).objectives[name]))
        except Exception:  # noqa: BLE001 - an undefined row is skipped, the way validation skips one
            continue
    if not values:
        return None, None
    ordered = np.sort(np.array(values))[::-1]
    k = max(1, math.ceil((1.0 - float(tail_level)) * len(ordered)))
    return (float(np.mean(ordered)), float(np.mean(ordered[:k])), float(len(ordered))), None


def parse_mapping(document: Mapping[str, Any]) -> UncertainProblem:
    """The wrapper a document describes, validated on the way in: what ``concentration_radius`` accepts."""
    from .uncertainty import parse_uncertain_problem

    return parse_uncertain_problem(document)
