"""The uncertainty-aware layer on the optimization IR (E16-01, ADR optimization-0002).

An :class:`UncertainProblem` is a deterministic ``OptimizationProblem`` plus an
uncertainty section: which of the problem's parameters vary (the uncertain
parameters xi), how they vary (a :class:`Distribution`, an uncertainty set
:class:`UncertaintySet`, or both), which ambiguity set :class:`AmbiguitySet` a
distributionally robust operator ranges over, and which declarative
:class:`Operator` scores each objective and constraint. The problem classes the
epic names are all stated this way:

=================================  =====================================================
min E_xi[f(x, xi)]                 ``operator: "expectation"`` on the objective
min max_{xi in U} f(x, xi)         ``operator: "worst_case"``, with ``set``
min CVaR_alpha(f(x, xi))           ``operator: "cvar"``, with ``alpha``
min E[f] + lambda Var[f]           ``operator: "mean_variance"``, with ``risk_aversion``
Pr(g(x, xi) <= 0) >= 1 - epsilon   ``operator: "chance"``, with ``epsilon``
min sup_{P in P} E_P[f(x, xi)]     ``operator: "dro_expectation"``, with ``ambiguity``
=================================  =====================================================

Why the deterministic problem holds the names. An uncertain quantity must be
readable from an expression, and the deterministic IR only accepts an expression
whose names are declared. So each xi is a ``Parameter`` of the embedded problem,
which carries the two things that stay fixed about an uncertain quantity: its
unit and its nominal value. The uncertainty section adds the model of what
varies, by name. Two consequences are deliberate and load-bearing: the embedded
document is a valid deterministic problem on its own (a snapshot at nominal xi,
which is what a solver linearises at and what the guard's fingerprint protects),
and its digest is the unchanged deterministic digest, so nothing already hashed
and sealed about a problem moves when an uncertainty section is bolted on.

The rules that make the model mean one thing, as enforced by
:func:`validate_uncertain_problem`:

* Every uncertain parameter names a parameter of the embedded problem, names are
  unique, and each one carries a model: a distribution, or coverage by a set or
  an ambiguity set.
* An objective or constraint that reads an uncertain parameter must carry a
  non-``identity`` operator, and an operator on an item that reads none is
  rejected. Nothing may depend on xi and be scored as though it did not.
* ``expectation``, ``cvar``, ``mean_variance``, ``chance`` and ``dro_expectation``
  read the joint law of xi, so every uncertain parameter must carry a
  distribution. Marginals are independent: a dependence structure is a later
  epic's registry, not this schema.
* A ``worst_case`` names a set and a ``dro_expectation`` names an ambiguity set,
  and every declared set and ambiguity set must be named by at least one
  operator. A chance statement needs an inequality, ``cvar`` an ``alpha`` in
  (0, 1) and ``mean_variance`` a positive ``risk_aversion``.
* Each operator takes exactly the one extra field it needs, and each set,
  distribution and ambiguity-set kind takes exactly the fields its kind needs.

Units and scales. Vector bounds, centres, samples and moments are given in the
unit each axis declares. A ``lognormal`` is rejected on a dimensional parameter,
because its ``log`` is undefined on one. A set or ambiguity-set radius is
dimensionless: it bounds the space whose axis i is divided by that axis'
``weights`` scale, or by the axis' declared unit where no scale is given, so a set
may mix a density axis and a dimensionless one. A chance ``epsilon`` and a CVaR
``alpha`` are probabilities.

Construction never validates, exactly like the deterministic IR: build a
malformed model and :func:`validate_uncertain_problem` returns every problem with
a specific ``ErrorCode`` and a JSON-pointer path into the wrapper document.
:func:`parse_uncertain_problem` is the boundary for untrusted dicts, and raises
one ``InvalidProblemError`` carrying all of them. A document with no ``problem``
key is an ordinary deterministic problem document and parses through with an
empty uncertainty section, so every existing IR 1.0/1.1 document still reads
here. :func:`classify_uncertainty` and :class:`UncertaintyCapability` route a
problem to a backend that can take it.
"""

from __future__ import annotations

import keyword
import math
import numbers
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping

from .errors import ErrorCode, InvalidProblemError, ProblemError
from .expressions import Expression, ExpressionError, ToolCall
from .problem import (PROBLEM_SCHEMAS, OptimizationProblem, canonical_digest, load_schema, parse_problem,
                      schema_errors, to_plain)
from .units import DIMENSIONLESS, Unit, UnitError, format_dims, parse_unit

UNCERTAINTY_SCHEMA_VERSION = "1.0"
UNCERTAINTY_SCHEMA = "uncertain-optimization-problem-1.0.json"
UNCERTAINTY_SCHEMAS = {UNCERTAINTY_SCHEMA_VERSION: UNCERTAINTY_SCHEMA}
"""The wrapper schema for each ``schemaVersion`` that parses; ``to_dict`` writes the newest."""

OPERATORS = ("identity", "expectation", "worst_case", "cvar", "mean_variance", "chance", "dro_expectation")
OBJECTIVE_OPERATORS = ("identity", "expectation", "worst_case", "cvar", "mean_variance", "dro_expectation")
"""What an objective may be scored by: no chance operator, since an objective is not a feasibility statement."""
CONSTRAINT_OPERATORS = ("identity", "expectation", "worst_case", "cvar", "chance", "dro_expectation")
"""What a constraint may be scored by: no mean-variance trade-off, which belongs on an objective."""
SAMPLING_OPERATORS = frozenset({"expectation", "cvar", "mean_variance", "chance", "dro_expectation"})
"""Operators that read the joint law of xi, and so need every uncertain parameter distributed."""

MARGINAL_KINDS = ("uniform", "normal", "truncated-normal", "lognormal", "exponential", "empirical")
BOUNDED_MARGINAL_KINDS = frozenset({"uniform", "truncated-normal", "empirical"})
"""The law kinds with a bounded support: the ones a sampler cannot leave."""
SET_KINDS = ("interval", "ellipsoid", "norm-budget")
NORMS = ("l1", "l2", "linf")
AMBIGUITY_KINDS = ("moment", "wasserstein", "total-variation")
MOMENT_ORDERS = ("first", "second")

_DISTRIBUTION_FIELDS = ("lower", "upper", "mean", "sd", "median", "sigma_log", "rate", "samples", "weights")
_DISTRIBUTION_SPEC: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "uniform": (("lower", "upper"), ()),
    "normal": (("mean", "sd"), ()),
    "truncated-normal": (("lower", "upper", "mean", "sd"), ()),
    "lognormal": (("median", "sigma_log"), ()),
    "exponential": (("rate",), ()),
    "empirical": (("samples",), ("weights",)),
}
"""Per law kind: the fields it needs, then the fields it may also carry."""
_SET_SPEC: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "interval": (("lower", "upper"), ("center",)),
    "ellipsoid": (("radius",), ("center", "weights")),
    "norm-budget": (("radius", "norm"), ("center", "weights", "gamma")),
}
"""Per set kind: the fields it needs, then the fields it may also carry."""
_SET_FIELDS = ("center", "lower", "upper", "weights", "radius", "norm", "gamma")
_OPERATOR_FIELDS = {"identity": (), "expectation": (), "worst_case": ("set",), "cvar": ("alpha",),
                    "mean_variance": ("risk_aversion",), "chance": ("epsilon",), "dro_expectation": ("ambiguity",)}
_OPERATOR_EXTRA = ("alpha", "epsilon", "risk_aversion", "set", "ambiguity")


def _set(obj: Any, **values: Any) -> None:
    for name, value in values.items():
        object.__setattr__(obj, name, value)


def _frozen(obj: Any, *names: str) -> None:
    """Freeze the named sequence fields, so a hand-built model digests like a parsed one."""
    _set(obj, **{name: tuple(getattr(obj, name)) for name in names if getattr(obj, name) is not None})


def _number(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _valid_name(name: Any) -> bool:
    return isinstance(name, str) and name.isidentifier() and not keyword.iskeyword(name) \
        and not name.startswith("_")


class UncertaintyClass(str, Enum):
    """What a problem is optimised against, derived from its operators by :func:`classify_uncertainty`."""

    DETERMINISTIC = "deterministic"
    EXPECTATION = "expectation"
    WORST_CASE = "worst_case"
    CVAR = "cvar"
    MEAN_VARIANCE = "mean_variance"
    CHANCE = "chance"
    DISTRIBUTIONALLY_ROBUST = "distributionally_robust"


_OPERATOR_CLASS = {"expectation": UncertaintyClass.EXPECTATION, "worst_case": UncertaintyClass.WORST_CASE,
                   "cvar": UncertaintyClass.CVAR, "mean_variance": UncertaintyClass.MEAN_VARIANCE,
                   "chance": UncertaintyClass.CHANCE, "dro_expectation": UncertaintyClass.DISTRIBUTIONALLY_ROBUST}


@dataclass(frozen=True)
class Distribution:
    """How one uncertain parameter varies: a law kind and the parameters that kind needs.

    Bounds, means, standard deviations, medians and samples are in the unit the
    parameter declares, ``rate`` in the inverse of it, and ``sigma_log`` and
    ``weights`` dimensionless. ``uniform`` and ``truncated-normal`` take
    ``lower``/``upper``, ``normal`` ``mean``/``sd``, ``truncated-normal`` all four,
    ``lognormal`` ``median``/``sigma_log``, ``exponential`` ``rate``, and
    ``empirical`` ``samples`` with optional ``weights`` (one positive weight per
    sample; absent means equal). Construction validates nothing: see
    :func:`validate_uncertain_problem`.
    """

    kind: str
    lower: float | None = None
    upper: float | None = None
    mean: float | None = None
    sd: float | None = None
    median: float | None = None
    sigma_log: float | None = None
    rate: float | None = None
    samples: tuple[float, ...] = ()
    weights: tuple[float, ...] | None = None

    def __post_init__(self):
        _frozen(self, "samples", "weights")

    def to_si(self, unit: str | Unit) -> dict:
        """This law with every quantity in SI: what a sampler or a robust solver consumes.

        ``unit`` is the parameter's declared unit. Every quantity is multiplied by
        the unit's scale, divided by it for ``rate``, and left alone when the field
        is dimensionless. Only the fields this kind carries appear.
        """
        scale = parse_unit(unit).scale if isinstance(unit, str) else unit.scale
        out: dict[str, Any] = {"kind": self.kind}
        for name in _DISTRIBUTION_FIELDS:
            value = getattr(self, name)
            if value is None or value == ():
                continue
            factor = 1.0 / scale if name == "rate" else 1.0 if name in ("sigma_log", "weights") else scale
            if name in ("samples", "weights"):
                out[name] = [v * factor for v in value]
            else:
                out[name] = value * factor
        return out

    def support_si(self, unit: str | Unit) -> tuple[float, float]:
        """The closed support in SI, with ``inf`` on an unbounded side.

        An empirical law reports its observed extremes, so a caller can tell a
        support the law may leave from one it may not.
        """
        scale = parse_unit(unit).scale if isinstance(unit, str) else unit.scale
        if self.kind in ("uniform", "truncated-normal"):
            return self.lower * scale, self.upper * scale
        if self.kind == "empirical" and self.samples:
            return min(self.samples) * scale, max(self.samples) * scale
        if self.kind in ("lognormal", "exponential"):
            return 0.0, math.inf
        return -math.inf, math.inf

    @property
    def bounded(self) -> bool:
        """Whether the law cannot leave a bounded interval: ``uniform``, ``truncated-normal``, ``empirical``."""
        return self.kind in BOUNDED_MARGINAL_KINDS


@dataclass(frozen=True)
class UncertainParameter:
    """One uncertain parameter of the embedded problem, and its law if it has one.

    ``name`` must name a ``Parameter`` of the embedded problem: its unit and its
    nominal value are read from there and never repeated here.
    """

    name: str
    distribution: Distribution | None = None


@dataclass(frozen=True)
class UncertaintySet:
    """A set U of xi values that a worst-case operator ranges over.

    ``names`` are the axes, in the order every vector here is aligned with.
    ``center`` defaults to each axis' nominal value and is given in their units.
    ``interval`` bounds each axis with ``lower``/``upper``; ``ellipsoid`` is
    ``center + radius * weights * u`` over the unit l2 ball; ``norm-budget`` is the
    Bertsimas-Sim set, ``radius`` on the ``norm`` of the weighted deviations with
    at most ``gamma`` axes at the bound at once (``None`` is every axis).
    ``weights`` are per-axis positive scales, absent meaning each axis' own unit,
    which is what makes ``radius`` dimensionless.
    """

    name: str
    kind: str
    names: tuple[str, ...] = ()
    center: tuple[float, ...] | None = None
    lower: tuple[float, ...] | None = None
    upper: tuple[float, ...] | None = None
    weights: tuple[float, ...] | None = None
    radius: float | None = None
    norm: str | None = None
    gamma: int | None = None

    def __post_init__(self):
        _frozen(self, "names", "center", "lower", "upper", "weights")


@dataclass(frozen=True)
class AmbiguitySet:
    """A set P of laws that a distributionally robust operator ranges over.

    ``moment`` fixes ``mean`` for every law here within ``mean_radius`` (that is
    ``moments="first"``, the default), and with ``moments="second"`` the diagonal
    ``sd`` too, within ``cov_radius`` as a fraction of that spread. ``wasserstein`` and ``total-variation`` are balls of
    ``radius`` around the empirical ``reference`` (one distribution per axis, each
    of kind ``empirical``), a total-variation radius being a probability below 1.
    ``support`` names an uncertainty set that every law here is confined to.
    """

    name: str
    kind: str
    names: tuple[str, ...] = ()
    mean: tuple[float, ...] = ()
    sd: tuple[float, ...] = ()
    moments: str | None = None
    mean_radius: float | None = None
    cov_radius: float | None = None
    reference: tuple[Distribution, ...] = ()
    radius: float | None = None
    support: str | None = None

    def __post_init__(self):
        _frozen(self, "names", "mean", "sd", "reference")


@dataclass(frozen=True)
class Operator:
    """How one objective or constraint is scored when xi varies.

    Only the field its operator takes may be set: ``set`` for ``worst_case``,
    ``alpha`` in (0, 1) for ``cvar``, ``risk_aversion`` above 0 for
    ``mean_variance``, ``epsilon`` in (0, 1) for ``chance``, ``ambiguity`` for
    ``dro_expectation``, and nothing for ``identity`` or ``expectation``.
    """

    name: str
    operator: str
    alpha: float | None = None
    epsilon: float | None = None
    risk_aversion: float | None = None
    set: str | None = None
    ambiguity: str | None = None


@dataclass(frozen=True)
class UncertaintyModel:
    """The uncertainty section: what varies, over what sets, and how each item is scored."""

    parameters: tuple[UncertainParameter, ...] = ()
    sets: tuple[UncertaintySet, ...] = ()
    ambiguity_sets: tuple[AmbiguitySet, ...] = ()
    objective_operators: tuple[Operator, ...] = ()
    constraint_operators: tuple[Operator, ...] = ()

    def __post_init__(self):
        _frozen(self, "parameters", "sets", "ambiguity_sets", "objective_operators", "constraint_operators")

    @property
    def xi_names(self) -> tuple[str, ...]:
        """The uncertain parameter names, in declaration order."""
        return tuple(p.name for p in self.parameters)

    def distribution_of(self, name: str) -> Distribution | None:
        """The law of uncertain parameter ``name``, or ``None`` when it has none."""
        return next((p.distribution for p in self.parameters if p.name == name), None)

    def set_named(self, name: str) -> UncertaintySet | None:
        """The uncertainty set called ``name``, or ``None``."""
        return next((item for item in self.sets if item.name == name), None)

    def ambiguity_set_named(self, name: str) -> AmbiguitySet | None:
        """The ambiguity set called ``name``, or ``None``."""
        return next((item for item in self.ambiguity_sets if item.name == name), None)

    def to_dict(self) -> dict:
        """The JSON-ready dict form; every field is written, defaults included."""
        return to_plain(self)

    @classmethod
    def from_dict(cls, data: Mapping) -> "UncertaintyModel":
        """Inverse of ``to_dict`` for schema-valid input; use :func:`parse_uncertain_problem` for untrusted input."""
        return cls(
            parameters=tuple(UncertainParameter(item["name"],
                                                _distribution(item["distribution"])
                                                if item.get("distribution") is not None else None)
                             for item in data.get("parameters", ())),
            sets=tuple(_uncertainty_set(item) for item in data.get("sets", ())),
            ambiguity_sets=tuple(_ambiguity_set(item) for item in data.get("ambiguity_sets", ())),
            objective_operators=tuple(_operator(item) for item in data.get("objective_operators", ())),
            constraint_operators=tuple(_operator(item) for item in data.get("constraint_operators", ())),
        )


def _distribution(data: Mapping) -> Distribution:
    rest = {key: value for key, value in data.items() if key not in ("kind", "samples")}
    return Distribution(kind=data["kind"], samples=tuple(data.get("samples", ())), **rest)


def _uncertainty_set(data: Mapping) -> UncertaintySet:
    rest = {key: value for key, value in data.items() if key != "names"}
    return UncertaintySet(names=tuple(data["names"]), **rest)


def _ambiguity_set(data: Mapping) -> AmbiguitySet:
    rest = {key: value for key, value in data.items() if key not in ("names", "reference")}
    return AmbiguitySet(names=tuple(data["names"]),
                        reference=tuple(_distribution(item) for item in data.get("reference", ())), **rest)


def _operator(data: Mapping) -> Operator:
    return Operator(**data)


@dataclass(frozen=True)
class UncertainProblem:
    """A deterministic optimization problem and the uncertainty scored on top of it.

    ``problem`` is the ``OptimizationProblem`` whose objectives, constraints,
    variables and nominal parameters everything else refers to; ``uncertainty`` is
    the section over it. The pair round-trips through
    ``to_dict``/``from_dict`` and digests machine-independently, and
    :meth:`problem_digest` is the unchanged deterministic digest of ``problem``.
    """

    problem: OptimizationProblem
    uncertainty: UncertaintyModel = UncertaintyModel()

    @property
    def id(self) -> str:
        """The embedded problem's id; the wrapper carries no id of its own."""
        return self.problem.id

    @property
    def xi_names(self) -> tuple[str, ...]:
        """The uncertain parameter names, in declaration order."""
        return self.uncertainty.xi_names

    def operator_for(self, kind: str, name: str) -> Operator | None:
        """The operator on objective (``kind="objective"``) or constraint ``name``; ``None`` when it has none."""
        items = self.uncertainty.objective_operators if kind == "objective" \
            else self.uncertainty.constraint_operators
        return next((item for item in items if item.name == name), None)

    def deterministic(self) -> OptimizationProblem:
        """The problem with the uncertainty section dropped: the snapshot at nominal xi."""
        return self.problem

    def to_dict(self) -> dict:
        """The JSON-ready wrapper document; the embedded problem keeps its own ``schemaVersion``."""
        return {"schemaVersion": UNCERTAINTY_SCHEMA_VERSION, "problem": self.problem.to_dict(),
                "uncertainty": to_plain(self.uncertainty)}

    @classmethod
    def from_dict(cls, data: Mapping) -> "UncertainProblem":
        """Inverse of ``to_dict`` for schema-valid input; use :func:`parse_uncertain_problem` for untrusted input."""
        return cls(problem=OptimizationProblem.from_dict(data["problem"]),
                   uncertainty=UncertaintyModel.from_dict(data.get("uncertainty", {})))

    def digest(self) -> str:
        """SHA-256 of every semantic field of the pair; titles, descriptions and metadata are excluded.

        Such a problem carries two digests: this one pins the whole contract,
        uncertainty included, and :meth:`problem_digest` pins the deterministic
        problem exactly as the IR 1.1 digest has always hashed it. See
        ``canonical_digest`` for the float quantisation.
        """
        data = {"schemaVersion": UNCERTAINTY_SCHEMA_VERSION, "problem": self.problem.to_dict(),
                "uncertainty": to_plain(self.uncertainty)}
        problem = data["problem"]
        for key in ("title", "description", "metadata"):
            problem.pop(key, None)
        for key in ("variables", "parameters", "objectives", "constraints"):
            problem[key] = [{k: v for k, v in item.items() if k != "description"} for item in problem[key]]
        return canonical_digest(data)

    def problem_digest(self) -> str:
        """``self.problem.digest()``: unchanged by adding, changing or removing the uncertainty section."""
        return self.problem.digest()


def parse_uncertain_problem(data: Mapping) -> UncertainProblem:
    """Parse an untrusted dict: wrapper schema, embedded schema, build, then value rules.

    A document whose ``problem`` key is absent is an ordinary deterministic
    problem document: it parses through ``parse_problem`` and comes back wrapped
    with an empty uncertainty section, so every IR 1.0 and 1.1 document reads
    here. Raises one ``InvalidProblemError`` carrying every error of the first
    failing stage.
    """
    if not isinstance(data, Mapping) or "problem" not in data:
        return UncertainProblem(parse_problem(data))
    errors = schema_errors(data, UNCERTAINTY_SCHEMAS.get(data.get("schemaVersion"), UNCERTAINTY_SCHEMA))
    inner = data["problem"]
    if isinstance(inner, Mapping):
        inner_errors = schema_errors(inner, PROBLEM_SCHEMAS.get(inner.get("schemaVersion"),
                                                                PROBLEM_SCHEMAS[max(PROBLEM_SCHEMAS)]))
        errors += [ProblemError(e.code, "/problem" + e.path, e.message) for e in inner_errors]
    if errors:
        raise InvalidProblemError(errors)
    problem = UncertainProblem.from_dict(data)
    errors = validate_uncertain_problem(problem)
    if errors:
        raise InvalidProblemError(errors)
    return problem


class _Collector:
    """One error per finding, with a path: the same shape ``problem._Collector`` gives the IR."""

    def __init__(self):
        self.errors: list[ProblemError] = []

    def __call__(self, code: ErrorCode, path: str, message: str) -> None:
        self.errors.append(ProblemError(code, path, message))

    def enum(self, value: Any, allowed: tuple[str, ...], path: str) -> bool:
        if value not in allowed:
            self(ErrorCode.INVALID_VALUE, path, f"{value!r} is not one of {list(allowed)}")
            return False
        return True

    def finite(self, value: Any, path: str) -> bool:
        if not _number(value):
            self(ErrorCode.INVALID_VALUE, path, f"{value!r} is not a number")
            return False
        if not math.isfinite(value):
            self(ErrorCode.NON_FINITE, path, f"{value!r} is not finite")
            return False
        return True

    def positive(self, value: Any, path: str, what: str) -> None:
        if self.finite(value, path) and value <= 0:
            self(ErrorCode.INVALID_VALUE, path, f"{what} must be positive, got {value}")

    def probability(self, value: Any, path: str, what: str) -> None:
        if self.finite(value, path) and not 0.0 < value < 1.0:
            self(ErrorCode.INVALID_VALUE, path, f"{what} must lie in the open interval (0, 1), got {value}")

    def unique_names(self, items: Iterable[Any], path: str) -> None:
        seen: set[str] = set()
        for i, item in enumerate(items):
            name = item.name
            duplicate = isinstance(name, str) and name in seen
            if isinstance(name, str):
                seen.add(name)  # declared even when invalid, so later checks do not cascade
            if not _valid_name(name):
                self(ErrorCode.INVALID_NAME, f"{path}/{i}/name",
                     f"{name!r} is not a valid name (an identifier, not a keyword, not starting with '_')")
            elif duplicate:
                self(ErrorCode.DUPLICATE_NAME, f"{path}/{i}/name", f"name {name!r} is declared twice")

    def unit(self, text: Any, path: str) -> Unit | None:
        try:
            return parse_unit(text)
        except (UnitError, TypeError) as exc:
            self(ErrorCode.UNKNOWN_UNIT, path, str(exc))
            return None

    def axes(self, names: Any, path: str, kind: str, xi: Mapping[str, str],
             covered: set[str]) -> list[Unit] | None:
        """Check a set's axes and return their units when every axis is sound.

        Reports an empty or repeated axis list and an axis that is no declared
        uncertain parameter, and marks each sound axis in ``covered``.
        """
        if not (isinstance(names, tuple) and names):
            self(ErrorCode.INVALID_VALUE, f"{path}/names", f"a {kind} needs at least one axis")
            return None
        if len(set(names)) != len(names):
            self(ErrorCode.DUPLICATE_NAME, f"{path}/names", f"a {kind} may not repeat an axis")
            return None
        units: list[Unit] = []
        for i, axis in enumerate(names):
            unit = xi.get(axis)
            if unit is None:
                self(ErrorCode.UNKNOWN_NAME, f"{path}/names/{i}",
                     f"axis {axis!r} is not a declared uncertain parameter")
                return None
            covered.add(axis)
            parsed = self.unit(unit, f"{path}/names/{i}")
            if parsed is None:
                return None
            units.append(parsed)
        return units

    def vector(self, values: Any, axes: int, path: str, what: str, positive: bool = False) -> bool:
        """A vector of finite numbers with one entry per axis, positive ones when asked."""
        if values is None or not isinstance(values, tuple):
            self(ErrorCode.MODEL_FIELDS, path, f"{what} is missing")
            return False
        if len(values) != axes:
            self(ErrorCode.INVALID_VALUE, path, f"{what} has {len(values)} entries for {axes} axes")
            return False
        ok = True
        for i, value in enumerate(values):
            where = f"{path}/{i}"
            if not self.finite(value, where):
                ok = False
            elif positive and value <= 0:
                self(ErrorCode.INVALID_VALUE, where, f"{what} entries must be positive, got {value}")
                ok = False
        return ok


def validate_uncertain_problem(problem: UncertainProblem) -> list[ProblemError]:
    """Every problem with ``problem``'s uncertainty section and its agreement with the embedded problem.

    The embedded problem's own rules are ``validate_problem``'s and are not
    repeated here: pass the pair to both. Paths point into the wrapper document,
    so the embedded problem's fields are rooted at ``/problem``. Empty means valid.
    """
    err = _Collector()
    model = problem.uncertainty
    declared = {p.name: p.unit for p in problem.problem.parameters if isinstance(p.name, str)}

    xi: dict[str, str] = {}
    covered: set[str] = set()
    for i, item in enumerate(model.parameters):
        path = f"/uncertainty/parameters/{i}"
        name = item.name
        if not _valid_name(name):
            err(ErrorCode.INVALID_NAME, f"{path}/name",
                f"{name!r} is not a valid name (an identifier, not a keyword, not starting with '_')")
            continue
        if name in xi:
            err(ErrorCode.DUPLICATE_NAME, f"{path}/name", f"uncertain parameter {name!r} is declared twice")
            continue
        if name not in declared:
            err(ErrorCode.UNKNOWN_NAME, f"{path}/name",
                f"{name!r} is not a parameter of the embedded problem; an uncertain quantity must be a declared "
                "parameter, whose unit and nominal value it carries")
            continue
        xi[name] = declared[name]
        if item.distribution is not None:
            _check_distribution(err, item.distribution, f"{path}/distribution", name, declared[name])
    err.unique_names(model.sets, "/uncertainty/sets")
    err.unique_names(model.ambiguity_sets, "/uncertainty/ambiguity_sets")
    err.unique_names(model.objective_operators, "/uncertainty/objective_operators")
    err.unique_names(model.constraint_operators, "/uncertainty/constraint_operators")

    for i, item in enumerate(model.sets):
        _check_set(err, item, f"/uncertainty/sets/{i}", xi, covered)
    for i, item in enumerate(model.ambiguity_sets):
        _check_ambiguity(err, item, f"/uncertainty/ambiguity_sets/{i}", xi, covered, model)

    for kind, items, allowed, targets in (
            ("objective", model.objective_operators, OBJECTIVE_OPERATORS,
             {o.name: o for o in problem.problem.objectives if isinstance(o.name, str)}),
            ("constraint", model.constraint_operators, CONSTRAINT_OPERATORS,
             {c.name: c for c in problem.problem.constraints if isinstance(c.name, str)})):
        for i, item in enumerate(items):
            _check_operator(err, item, f"/uncertainty/{kind}_operators/{i}", kind, allowed, targets, model)

    _check_dependencies(err, problem, xi, covered)
    return err.errors


def _check_distribution(err: _Collector, d: Distribution, path: str, who: str, unit_text: str) -> None:
    if not err.enum(d.kind, MARGINAL_KINDS, f"{path}/kind"):
        return
    needed, optional = _DISTRIBUTION_SPEC[d.kind]
    for name in _DISTRIBUTION_FIELDS:
        value = getattr(d, name)
        where = f"{path}/{name}"
        empty = value is None or value == ()
        if name in needed:
            if empty:
                err(ErrorCode.MODEL_FIELDS, where, f"a {d.kind} law for {who!r} needs {name}")
        elif name not in optional and not empty:
            err(ErrorCode.MODEL_FIELDS, where, f"a {d.kind} law takes no {name}")
    if d.kind in ("uniform", "truncated-normal"):
        both = all(err.finite(getattr(d, side), f"{path}/{side}") for side in ("lower", "upper"))
        if both and d.lower > d.upper:
            err(ErrorCode.BOUNDS_ORDER, f"{path}/lower", f"lower {d.lower} exceeds upper {d.upper} for {who!r}")
    if d.kind in ("normal", "truncated-normal"):
        err.positive(d.sd, f"{path}/sd", f"the standard deviation of {who!r}")
    if d.kind == "lognormal":
        err.positive(d.median, f"{path}/median", f"the median of {who!r}")
        err.positive(d.sigma_log, f"{path}/sigma_log", f"the log-scale sigma of {who!r}")
        unit = err.unit(unit_text, f"{path}/kind")
        if unit is not None and unit.dims != DIMENSIONLESS:
            err(ErrorCode.UNIT_MISMATCH, f"{path}/kind",
                f"a lognormal on {who!r} is undefined: it takes the log of the parameter, whose unit "
                f"{unit_text!r} is {format_dims(unit.dims)}")
    if d.kind == "exponential":
        err.positive(d.rate, f"{path}/rate", f"the rate of {who!r}")
    if d.kind == "empirical" and d.samples:
        if all(err.finite(v, f"{path}/samples/{i}") for i, v in enumerate(d.samples)) \
                and d.weights is not None:
            err.vector(d.weights, len(d.samples), f"{path}/weights", f"the weights of {who!r}", positive=True)


def _check_set(err: _Collector, item: UncertaintySet, path: str, xi: Mapping[str, str],
               covered: set[str]) -> None:
    if not err.enum(item.kind, SET_KINDS, f"{path}/kind"):
        return
    if err.axes(item.names, path, f"{item.kind} set", xi, covered) is None:
        return
    needed, optional = _SET_SPEC[item.kind]
    for name in _SET_FIELDS:
        value = getattr(item, name)
        where = f"{path}/{name}"
        if name in needed:
            if value is None:
                err(ErrorCode.MODEL_FIELDS, where, f"an {item.kind} set needs {name}")
        elif name not in optional and value is not None:
            err(ErrorCode.MODEL_FIELDS, where, f"an {item.kind} set takes no {name}")
    if item.kind == "interval":
        lower = err.vector(item.lower, len(item.names), f"{path}/lower", f"the lower bounds of {item.name!r}")
        upper = err.vector(item.upper, len(item.names), f"{path}/upper", f"the upper bounds of {item.name!r}")
        if lower and upper:
            for i, (low, high) in enumerate(zip(item.lower, item.upper)):
                if low > high:
                    err(ErrorCode.BOUNDS_ORDER, f"{path}/lower/{i}",
                        f"axis {item.names[i]!r} has lower {low} above upper {high}")
        return
    if item.radius is not None:
        err.positive(item.radius, f"{path}/radius", f"the radius of {item.name!r}")
    if item.center is not None:
        err.vector(item.center, len(item.names), f"{path}/center", f"the centre of {item.name!r}")
    if item.weights is not None:
        err.vector(item.weights, len(item.names), f"{path}/weights", f"the axis scales of {item.name!r}",
                   positive=True)
    if item.kind == "norm-budget" and item.gamma is not None \
            and not (isinstance(item.gamma, int) and not isinstance(item.gamma, bool)
                     and 1 <= item.gamma <= len(item.names)):
        err(ErrorCode.INVALID_VALUE, f"{path}/gamma",
            f"a dispersion budget of {item.gamma!r} is not an integer in [1, {len(item.names)}]")


def _check_ambiguity(err: _Collector, item: AmbiguitySet, path: str, xi: Mapping[str, str], covered: set[str],
                     model: UncertaintyModel) -> None:
    if not err.enum(item.kind, AMBIGUITY_KINDS, f"{path}/kind"):
        return
    if err.axes(item.names, path, f"{item.kind} ambiguity set", xi, covered) is None:
        return
    if item.support is not None and model.set_named(item.support) is None:
        err(ErrorCode.UNKNOWN_NAME, f"{path}/support", f"support {item.support!r} is no declared uncertainty set")
    if item.kind == "moment":
        if item.moments is not None and not err.enum(item.moments, MOMENT_ORDERS, f"{path}/moments"):
            return
        err.vector(item.mean, len(item.names), f"{path}/mean", f"the moment mean of {item.name!r}")
        err.positive(item.mean_radius, f"{path}/mean_radius", f"the mean radius of {item.name!r}")
        if (item.moments or "first") == "second":
            err.vector(item.sd, len(item.names), f"{path}/sd", f"the moment spread of {item.name!r}",
                       positive=True)
            if item.cov_radius is not None:
                err.finite(item.cov_radius, f"{path}/cov_radius")
        elif item.cov_radius is not None:
            err(ErrorCode.MODEL_FIELDS, f"{path}/cov_radius", "a first-moment set fixes no covariance")
        return
    if item.moments is not None or item.mean or item.sd or item.mean_radius is not None \
            or item.cov_radius is not None:
        err(ErrorCode.MODEL_FIELDS, path, f"a {item.kind} ball declares no moments")
    if len(item.reference) != len(item.names):
        err(ErrorCode.MODEL_FIELDS, f"{path}/reference",
            f"a {item.kind} ball needs one empirical reference per axis, got {len(item.reference)}")
    else:
        for i, ref in enumerate(item.reference):
            if ref.kind != "empirical":
                err(ErrorCode.INVALID_VALUE, f"{path}/reference/{i}/kind",
                    f"the reference of axis {item.names[i]!r} must be empirical, not {ref.kind!r}")
            else:
                _check_distribution(err, ref, f"{path}/reference/{i}", item.names[i], xi[item.names[i]])
    if item.radius is not None:
        err.positive(item.radius, f"{path}/radius", f"the radius of {item.name!r}")
        if item.kind == "total-variation":
            err.probability(item.radius, f"{path}/radius", "a total-variation radius is a probability that")


def _check_operator(err: _Collector, item: Operator, path: str, kind: str, allowed: tuple[str, ...],
                    targets: Mapping[str, Any], model: UncertaintyModel) -> None:
    name = item.name
    if isinstance(name, str) and name not in targets:
        err(ErrorCode.UNKNOWN_NAME, f"{path}/name", f"{kind} {name!r} is not declared by the embedded problem")
    if not err.enum(item.operator, allowed, f"{path}/operator"):
        return
    for field_name in _OPERATOR_EXTRA:
        value = getattr(item, field_name)
        if field_name in _OPERATOR_FIELDS[item.operator]:
            if value is None:
                err(ErrorCode.MODEL_FIELDS, f"{path}/{field_name}",
                    f"{item.operator} on {name!r} needs {field_name}")
        elif value is not None:
            err(ErrorCode.MODEL_FIELDS, f"{path}/{field_name}", f"{item.operator} takes no {field_name}")
    if item.operator == "cvar":
        err.probability(item.alpha, f"{path}/alpha", "the CVaR level of")
    if item.operator == "chance":
        err.probability(item.epsilon, f"{path}/epsilon", "the tolerated violation probability of")
        target = targets.get(name)
        if target is not None and getattr(target, "sense", None) == "==":
            err(ErrorCode.INVALID_VALUE, f"{path}/operator",
                f"a chance operator on equality constraint {name!r} states nothing: an equality is met exactly or "
                "not at all, so put the risk on an inequality")
    if item.operator == "mean_variance":
        err.positive(item.risk_aversion, f"{path}/risk_aversion", f"the risk aversion of {name!r}")
    if item.operator == "worst_case" and item.set is not None and model.set_named(item.set) is None:
        err(ErrorCode.UNKNOWN_NAME, f"{path}/set", f"set {item.set!r} is no declared uncertainty set")
    if item.operator == "dro_expectation" and item.ambiguity is not None \
            and model.ambiguity_set_named(item.ambiguity) is None:
        err(ErrorCode.UNKNOWN_NAME, f"{path}/ambiguity", f"ambiguity set {item.ambiguity!r} is not declared")
    if item.operator in SAMPLING_OPERATORS:
        lawless = sorted(name for name in model.xi_names if model.distribution_of(name) is None)
        if lawless:
            err(ErrorCode.MISSING_UNCERTAINTY_MODEL, path,
                f"{item.operator} on {name!r} reads the joint law of xi, but " + ", ".join(lawless)
                + " carry no distribution")


def _reads_xi(item: Any, uncertain: frozenset[str]) -> frozenset[str]:
    """The uncertain parameters an objective's or constraint's expression reads."""
    expression = getattr(item, "expression", None)
    found: set[str] = set()
    sources: list[Any] = [expression]
    if isinstance(expression, ToolCall):
        sources = list(expression.args.values())
    for source in sources:
        if isinstance(source, Expression):
            try:
                found |= set(source.names)
            except ExpressionError:
                pass  # ``validate_problem`` reports the syntax; no need to repeat it
        elif isinstance(source, str):
            try:
                found |= set(Expression(source).names)
            except ExpressionError:
                pass
    return frozenset(found) & uncertain


def _check_dependencies(err: _Collector, problem: UncertainProblem, xi: Mapping[str, str],
                        covered: frozenset[str] | set[str]) -> None:
    """Every dependency on xi scored, every operator scoring a real dependency, and every set and law accounted for."""
    model = problem.uncertainty
    uncertain = frozenset(xi)
    operators: dict[tuple[str, str], Operator] = \
        {("objective", o.name): o for o in model.objective_operators}
    operators.update({("constraint", o.name): o for o in model.constraint_operators})
    used: set[str] = set()
    used_ambiguity: set[str] = set()
    for group, items, path in (("objective", problem.problem.objectives, "/problem/objectives"),
                               ("constraint", problem.problem.constraints, "/problem/constraints")):
        for i, item in enumerate(items):
            reads = _reads_xi(item, uncertain)
            operator = operators.get((group, getattr(item, "name", "")))
            declared = None if operator is None else operator.operator
            if reads and declared in (None, "identity"):
                err(ErrorCode.UNCOVERED_UNCERTAINTY, f"{path}/{i}",
                    f"{group} {item.name!r} reads uncertain parameter(s) {', '.join(sorted(reads))} and is scored "
                    f"by {'identity' if declared else 'no operator'}: name an operator for it")
            if operator is None or declared == "identity":
                continue
            if not reads:
                err(ErrorCode.UNCOVERED_UNCERTAINTY, f"{path}/{i}",
                    f"{group} {item.name!r} is scored by {declared!r} but reads no uncertain parameter")
            if operator.set is not None:
                used.add(operator.set)
            if operator.ambiguity is not None:
                used_ambiguity.add(operator.ambiguity)
    support_of = {item.support for item in model.ambiguity_sets
                  if isinstance(item, AmbiguitySet) and isinstance(item.support, str) and item.name in used_ambiguity}
    for i, item in enumerate(model.sets):
        if isinstance(item.name, str) and item.name not in used and item.name not in support_of:
            err(ErrorCode.UNCOVERED_UNCERTAINTY, f"/uncertainty/sets/{i}",
                f"set {item.name!r} is declared but no worst_case operator ranges over it and no ambiguity set "
                f"clips to it")
    for i, item in enumerate(model.ambiguity_sets):
        if isinstance(item.name, str) and item.name not in used_ambiguity:
            err(ErrorCode.UNCOVERED_UNCERTAINTY, f"/uncertainty/ambiguity_sets/{i}",
                f"ambiguity set {item.name!r} is declared but no dro_expectation operator ranges over it")
    for i, item in enumerate(model.parameters):
        if item.distribution is None and item.name in xi and item.name not in covered:
            err(ErrorCode.MISSING_UNCERTAINTY_MODEL, f"/uncertainty/parameters/{i}",
                f"uncertain parameter {item.name!r} carries no law, and no set or ambiguity set speaks for it")


@dataclass(frozen=True)
class UncertaintyStructure:
    """What a solver must be able to do to take a problem: derived, never declared.

    ``classes`` are the ways its items are scored, ``axes`` how many uncertain
    parameters it has, and ``bounded_support`` whether every uncertain parameter
    with a law has one a sampler cannot leave.
    """

    classes: tuple[UncertaintyClass, ...] = (UncertaintyClass.DETERMINISTIC,)
    axes: int = 0
    bounded_support: bool = True

    def requires(self) -> str:
        """One line saying what this structure asks of a solver."""
        return f"{'+'.join(c.value for c in self.classes)} over {self.axes} uncertain parameter(s)" \
            f"{'' if self.bounded_support else ' with unbounded support'}"


def classify_uncertainty(problem: UncertainProblem) -> UncertaintyStructure:
    """Derive what a solver must support. Never validates, so an unvalidated problem still classifies.

    A problem with no operators and no uncertain parameter is
    ``UncertaintyClass.DETERMINISTIC``, which every capability accepts. Classes
    come back in the order of ``UncertaintyClass``.
    """
    model = problem.uncertainty
    found = {_OPERATOR_CLASS[o.operator] for o in (*model.objective_operators, *model.constraint_operators)
             if o.operator in _OPERATOR_CLASS}
    classes = (UncertaintyClass.DETERMINISTIC,) if not found \
        else tuple(c for c in UncertaintyClass if c in found)
    bounded = all(p.distribution.bounded for p in model.parameters if p.distribution is not None)
    return UncertaintyStructure(classes=classes, axes=len(model.parameters), bounded_support=bounded)


@dataclass(frozen=True)
class UncertaintyCapability:
    """What one solver backend can do under uncertainty, for routing a problem to it.

    ``classes`` are the ways of scoring an item the backend implements,
    ``max_axes`` the largest number of uncertain parameters it will take (``None``
    is unbounded), and ``bounded_support_required`` whether it refuses a law whose
    support is unbounded. A structure with no uncertainty in it asks nothing of a
    backend, so every capability accepts it and ``classes`` states only what an
    uncertainty-aware problem needs.
    """

    id: str
    classes: tuple[UncertaintyClass, ...] = (UncertaintyClass.DETERMINISTIC,)
    max_axes: int | None = None
    bounded_support_required: bool = False

    @property
    def class_set(self) -> frozenset[UncertaintyClass]:
        """``classes`` as a set, for matching."""
        return frozenset(self.classes)

    def rejection(self, structure: UncertaintyStructure) -> str | None:
        """Why this backend cannot take ``structure``, or ``None`` when it can."""
        if UncertaintyClass.DETERMINISTIC in structure.classes:
            return None
        missing = set(structure.classes) - self.class_set
        if missing:
            return f"{self.id} implements no " + " and ".join(sorted(c.value for c in missing))
        if self.max_axes is not None and structure.axes > self.max_axes:
            return f"{self.id} takes at most {self.max_axes} uncertain parameter(s), this has {structure.axes}"
        if self.bounded_support_required and not structure.bounded_support:
            return f"{self.id} needs every uncertain law to have bounded support"
        return None

    def accepts(self, structure: UncertaintyStructure) -> bool:
        """Whether this backend can take ``structure``; the reason it cannot is ``rejection``."""
        return self.rejection(structure) is None


def compatible_capabilities(capabilities: Iterable[UncertaintyCapability],
                            structure: UncertaintyStructure) -> tuple[UncertaintyCapability, ...]:
    """The capabilities that can take ``structure``, in the order given; empty when none can."""
    return tuple(c for c in capabilities if c.accepts(structure))
