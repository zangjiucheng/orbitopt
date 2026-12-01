"""Typed random variables: a name, physical units, a distribution, support bounds (E16-02).

A :class:`RandomVariable` is the unit of the registry: one named uncertain
quantity with a distribution over it, the unit it is stated in, and an
optional support window that declared it must respect. Scalar variables
(normal, beta, empirical ...) and multivariate correlated ones (correlated
Gaussian, copula) share the type — the distribution's dimension is the
variable's — so solvers iterate one protocol instead of two.

Values live in the declared unit, not SI: a design margin stated in ``km`` is
registered in ``km``, and :meth:`to_si` scales the whole specification by the
unit's SI factor when a caller works in SI (E15-07's ``InputUncertainty`` is
such a caller, via the bridge). Unit strings are checked against the
optimization IR's grammar (:func:`orbitopt.optimization.parse_unit`) at
construction, so an unknown symbol fails at the registry boundary rather than
mid-run.

An ``integer`` variable (a panel count, a burn stage) declares finite
integral support, and the registry's sampler rounds its column; everything
else samples continuously and rounds nothing.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from ..optimization.units import UnitError, parse_unit
from .distributions import Distribution, distribution_from_dict
from .errors import UncertaintyError


def _bounds_spec(value, name: str, dimension: int) -> tuple[float, ...]:
    """Normalize one side of a support window to a finite-or-infinite tuple."""
    if value is None:
        return tuple(-math.inf if name == "lower" else math.inf for _ in range(dimension))
    if isinstance(value, (int, float)):
        values: Sequence = (value,) * dimension
    else:
        values = tuple(value)
    if len(values) != dimension:
        raise UncertaintyError(f"support {name} bounds have {len(values)} entries for a {dimension}-D variable")
    out = []
    for v in values:
        try:
            v = float(v)
        except (TypeError, ValueError) as exc:
            raise UncertaintyError(f"support {name} bound {v!r} is not a number") from exc
        if math.isnan(v):
            raise UncertaintyError(f"support {name} bound is NaN")
        out.append(v)
    return tuple(out)


def _units_spec(units, dimension: int) -> tuple[str, ...]:
    if isinstance(units, str):
        out = (units,) * dimension
    else:
        out = tuple(units)
        if len(out) != dimension:
            raise UncertaintyError(f"{len(out)} units given for a {dimension}-D variable")
    for unit in out:
        try:
            parse_unit(unit)
        except UnitError as exc:
            raise UncertaintyError(f"unit {unit!r} is not in the IR's grammar: {exc}") from exc
    return out


@dataclass(frozen=True)
class RandomVariable:
    """One registered uncertain quantity: named, unit-typed, distributed, bounded.

    ``lower``/``upper`` are the support window in the declared unit (``None``
    leaves that side to the distribution). The window must cut the
    distribution's support to a non-empty interval, or the variable would
    sample a region the declaration forbids.
    """

    name: str
    unit: str | tuple[str, ...]
    distribution: Distribution
    lower: float | Sequence[float] | None = None
    upper: float | Sequence[float] | None = None
    integer: bool = False

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name or self.name != self.name.strip():
            raise UncertaintyError(f"random variable name {self.name!r} is blank")
        if not isinstance(self.distribution, Distribution):
            raise UncertaintyError(f"random variable {self.name}: distribution {self.distribution!r} is "
                                   f"not a registry distribution")
        dimension = self.distribution.dimension
        object.__setattr__(self, "unit", _units_spec(self.unit, dimension))
        lower = _bounds_spec(self.lower, "lower", dimension)
        upper = _bounds_spec(self.upper, "upper", dimension)
        if any(not lo < hi for lo, hi in zip(lower, upper)):
            raise UncertaintyError(f"random variable {self.name}: every support interval needs lower < upper")
        dist_low, dist_high = self.distribution.support()
        for axis, (lo, hi) in enumerate(zip(lower, upper)):
            cut_low, cut_high = max(lo, dist_low[axis]), min(hi, dist_high[axis])
            if not cut_low < cut_high:
                raise UncertaintyError(f"random variable {self.name}: support window axis {axis} "
                                       f"[{lo}, {hi}] leaves the distribution's support "
                                       f"[{dist_low[axis]}, {dist_high[axis]}] empty")
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)
        object.__setattr__(self, "integer", bool(self.integer))
        cut_low, cut_high = self.support_bounds
        if self.integer:
            if dimension != 1:
                raise UncertaintyError(f"random variable {self.name}: integer typing needs a scalar, got "
                                       f"{dimension} dimensions")
            if not (math.isfinite(cut_low[0]) and math.isfinite(cut_high[0])):
                raise UncertaintyError(f"random variable {self.name}: an integer variable needs finite "
                                       f"support to round inside")

    @property
    def dimension(self) -> int:
        """How many coordinates this variable occupies in a sample row."""
        return self.distribution.dimension

    @property
    def is_vector(self) -> bool:
        """Whether this variable is multivariate."""
        return self.dimension > 1

    @property
    def support_bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """The effective support: the window intersected with the distribution's support."""
        dist_low, dist_high = self.distribution.support()
        return (tuple(max(lo, dl) for lo, dl in zip(self.lower, dist_low)),
                tuple(min(hi, dh) for hi, dh in zip(self.upper, dist_high)))

    def mean_si(self) -> np.ndarray:
        """The mean, per dimension, in SI."""
        return self.distribution.mean() * self.si_scale()

    def si_scale(self) -> float:
        """Multiply a value in the declared unit by this to get SI (all dims share one scale per unit)."""
        return parse_unit(self.unit[0]).scale

    def conform(self, values: np.ndarray) -> np.ndarray:
        """Clip to the effective support; an integer variable also rounds to its unit grid."""
        values = np.asarray(values, dtype=float)
        low, high = self.support_bounds
        values = np.clip(values, np.array(low), np.array(high))
        if self.integer:
            values = np.clip(np.round(values), np.array(low), np.array(high))
        return values

    def to_dict(self) -> dict:
        """Plain-data description round-tripped by :func:`random_variable_from_dict`."""
        def side(bounds: tuple[float, ...]) -> list:
            return [None if not math.isfinite(v) else v for v in bounds]

        defaults = _bounds_spec(None, "lower", self.dimension), _bounds_spec(None, "upper", self.dimension)
        return {"name": self.name,
                "unit": self.unit[0] if isinstance(self.unit, tuple) and len(set(self.unit)) == 1
                else list(self.unit),
                "distribution": self.distribution.to_dict(),
                "lower": None if self.lower == defaults[0] else side(self.lower),
                "upper": None if self.upper == defaults[1] else side(self.upper),
                "integer": self.integer}

    @classmethod
    def from_dict(cls, data: Mapping) -> "RandomVariable":
        """A variable written by ``to_dict``."""
        if not isinstance(data, Mapping):
            raise UncertaintyError(f"a random variable must deserialize from a mapping, got "
                                   f"{type(data).__name__}")
        try:
            return cls(name=data["name"], unit=data["unit"],
                       distribution=distribution_from_dict(data["distribution"]),
                       lower=data.get("lower"), upper=data.get("upper"), integer=data.get("integer", False))
        except KeyError as exc:
            raise UncertaintyError(f"random variable is missing the field {exc.args[0]!r}") from exc


def random_variable_from_dict(data: Mapping) -> RandomVariable:
    """Rebuild a variable from the dict its ``to_dict`` wrote (module-level dispatch)."""
    return RandomVariable.from_dict(data)
