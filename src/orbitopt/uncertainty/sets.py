"""Deterministic uncertainty sets for robust optimization, with their support functions (E16-02).

A robust solver is asked ``max_{xi in U} c . xi`` for many directions ``c``, so
every set here is built around exactly two queries: ``support(direction)``
(sup of the linear objective over the set) and ``worst_case(direction)`` (a
point where the sup is attained, returned beside the value so a solver sees
the scenario, not just the price). Box, ellipsoid and the Bertsimas-Sim
budgeted set answer both in closed form — the budgeted one by the classical
result that the worst case of a linear objective over a gamma-budgeted box
sorts the coefficients by size, spends floor(gamma) full deviations and one
fractional, and no LP is needed; the polyhedral set answers both through one
``scipy.optimize.linprog`` call and reports unboundedness instead of inventing
a number. ``sample`` draws volume-uniform points from the set (rejection where
no direct map exists), seeded, for sets used as empirical scenario generators.

Sets carry their dimension's unit and a centre in that unit: the radius or
matrix is a deviation from the centre, matching how robust designs state
themselves ("nominal value, plus how far it can move").
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from scipy.optimize import linprog

from .errors import UncertaintyError


def _vector(values: Sequence[float], label: str) -> np.ndarray:
    try:
        vec = np.array(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise UncertaintyError(f"{label} is not a numeric vector") from exc
    if vec.ndim != 1 or vec.size == 0:
        raise UncertaintyError(f"{label} must be a non-empty 1-D vector, got shape {vec.shape}")
    if not np.all(np.isfinite(vec)):
        raise UncertaintyError(f"{label} must have finite entries")
    return vec


@dataclass(frozen=True)
class UncertaintySet:
    """Base of every registry uncertainty set: containment, worst case, seeded sampling.

    ``support`` is sup ``direction . x`` over the set; ``worst_case`` returns a
    maximizing point for the same direction; ``sample`` returns ``(n, d)``
    points drawn from the uniform measure on the set under ``seed``.
    """

    KIND: ClassVar[str] = ""

    @property
    def kind(self) -> str:
        """The dispatch key this set serializes under."""
        return type(self).KIND

    @property
    def dimension(self) -> int:
        """How many coordinates the set lives in."""
        raise NotImplementedError

    def contains(self, x: Sequence[float], tol: float = 1e-9) -> bool:
        """Whether ``x`` lies in the set, widened by ``tol``."""
        raise NotImplementedError

    def support(self, direction: Sequence[float]) -> float:
        """Sup of ``direction . x`` over the set; raises when the sup is infinite."""
        raise NotImplementedError

    def worst_case(self, direction: Sequence[float]) -> np.ndarray:
        """A point of the set attaining ``support(direction)``."""
        raise NotImplementedError

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        """``n`` volume-uniform points, deterministic under ``seed``."""
        raise NotImplementedError

    def to_dict(self) -> dict:
        """Plain-data description round-tripped by :func:`uncertainty_set_from_dict`."""
        raise NotImplementedError


@dataclass(frozen=True)
class BoxSet(UncertaintySet):
    """An axis-aligned box ``[lower, upper]`` in the declared unit."""

    lower: tuple[float, ...]
    upper: tuple[float, ...]

    KIND: ClassVar[str] = "box"

    def __post_init__(self):
        low = _vector(self.lower, "box lower bounds")
        high = _vector(self.upper, "box upper bounds")
        if low.shape != high.shape:
            raise UncertaintyError(f"box bounds have {low.size} lowers and {high.size} uppers")
        if not np.all(low < high):
            raise UncertaintyError("every box interval needs lower < upper")
        object.__setattr__(self, "lower", tuple(float(v) for v in low))
        object.__setattr__(self, "upper", tuple(float(v) for v in high))

    @property
    def center(self) -> np.ndarray:
        """The box centre."""
        return (np.asarray(self.lower) + np.asarray(self.upper)) / 2.0

    @property
    def radius(self) -> np.ndarray:
        """Half-width of each interval."""
        return (np.asarray(self.upper) - np.asarray(self.lower)) / 2.0

    @property
    def dimension(self) -> int:
        return len(self.lower)

    def contains(self, x, tol: float = 1e-9) -> bool:
        v = _vector(x, "box membership point")
        return bool(np.all(v >= np.asarray(self.lower) - tol) and np.all(v <= np.asarray(self.upper) + tol))

    def support(self, direction) -> float:
        c = _vector(direction, "support direction")
        if c.size != self.dimension:
            raise UncertaintyError(f"direction has {c.size} entries for a {self.dimension}-D box")
        low, high = np.asarray(self.lower), np.asarray(self.upper)
        return float(np.maximum(c * low, c * high).sum())

    def worst_case(self, direction) -> np.ndarray:
        c = _vector(direction, "support direction")
        low, high = np.asarray(self.lower), np.asarray(self.upper)
        return np.where(c >= 0.0, high, low)

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        low, high = np.asarray(self.lower), np.asarray(self.upper)
        return low + rng.random((int(n), self.dimension)) * (high - low)

    def to_dict(self) -> dict:
        return {"kind": self.kind, "lower": list(self.lower), "upper": list(self.upper)}


@dataclass(frozen=True)
class EllipsoidalSet(UncertaintySet):
    """The ellipsoid ``{x : (x - centre)^T shape^-1 (x - centre) <= 1}`` with SPD shape matrix.

    ``shape`` is the ellipsoid's covariance-like matrix (its square root maps
    the unit ball onto the set), so the support function is the closed-form
    ``c . centre + sqrt(c^T shape c)`` and the worst point is the centre plus
    ``shape c / sqrt(c^T shape c)`` — the same pair robust LP solvers consume.
    """

    centre: tuple[float, ...]
    shape: tuple[tuple[float, ...], ...]

    KIND: ClassVar[str] = "ellipsoidal"

    def __post_init__(self):
        centre = _vector(self.centre, "ellipsoid centre")
        try:
            shape = np.array(self.shape, dtype=float)
        except (TypeError, ValueError) as exc:
            raise UncertaintyError("ellipsoid shape is not a numeric matrix") from exc
        if shape.ndim != 2 or shape.shape != (centre.size, centre.size):
            raise UncertaintyError(f"ellipsoid shape is {shape.shape} for a {centre.size}-D centre")
        if not np.all(np.isfinite(shape)):
            raise UncertaintyError("ellipsoid shape must have finite entries")
        if not np.allclose(shape, shape.T, atol=1e-12):
            raise UncertaintyError("ellipsoid shape must be symmetric")
        try:
            np.linalg.cholesky(shape)
        except np.linalg.LinAlgError as exc:
            raise UncertaintyError("ellipsoid shape must be symmetric positive definite") from exc
        object.__setattr__(self, "centre", tuple(float(v) for v in centre))
        object.__setattr__(self, "shape", tuple(tuple(float(v) for v in row) for row in shape))

    @property
    def dimension(self) -> int:
        return len(self.centre)

    def _factor(self) -> np.ndarray:
        return np.linalg.cholesky(np.array(self.shape, dtype=float))

    def contains(self, x, tol: float = 1e-9) -> bool:
        v = _vector(x, "ellipsoid membership point")
        delta = v - np.asarray(self.centre)
        quad = float(delta @ np.linalg.solve(np.array(self.shape, dtype=float), delta))
        return quad <= 1.0 + tol

    def support(self, direction) -> float:
        c = _check_direction(direction, self.dimension, "ellipsoid")
        return float(c @ np.asarray(self.centre) + math.sqrt(c @ np.array(self.shape, dtype=float) @ c))

    def worst_case(self, direction) -> np.ndarray:
        c = _check_direction(direction, self.dimension, "ellipsoid")
        shape = np.array(self.shape, dtype=float)
        scaled = shape @ c
        return np.asarray(self.centre) + scaled / math.sqrt(c @ scaled)

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        d = self.dimension
        direction = rng.standard_normal((int(n), d))
        direction /= np.linalg.norm(direction, axis=1, keepdims=True)
        radius = rng.random((int(n), 1)) ** (1.0 / d)
        return np.asarray(self.centre) + direction * radius @ self._factor().T

    def to_dict(self) -> dict:
        return {"kind": self.kind, "centre": list(self.centre),
                "shape": [list(row) for row in self.shape]}


@dataclass(frozen=True)
class PolyhedralSet(UncertaintySet):
    """The polyhedron ``{x : A x <= b}``, worst-cased by one LP per direction.

    The set may be unbounded; ``support`` then raises ``UncertaintyError``
    rather than returning an infinite price, because a robust solver asked for
    an unbounded worst case has a modelling bug, not a large answer.
    ``sample`` needs a bounded set (it rejection-samples the axis-aligned
    bounding box, found by one LP per axis) and raises for an unbounded one.
    """

    coefficients: tuple[tuple[float, ...], ...]
    bounds: tuple[float, ...]

    KIND: ClassVar[str] = "polyhedral"

    def __post_init__(self):
        try:
            a = np.array(self.coefficients, dtype=float)
        except (TypeError, ValueError) as exc:
            raise UncertaintyError("polyhedral coefficients are not a numeric matrix") from exc
        b = _vector(self.bounds, "polyhedral bounds")
        if a.ndim != 2 or a.shape[0] != b.size or a.shape[0] == 0:
            raise UncertaintyError(f"polyhedral set needs one finite bound per row, got A {a.shape}, b {b.shape}")
        if not np.all(np.isfinite(a)):
            raise UncertaintyError("polyhedral coefficients must be finite")
        object.__setattr__(self, "coefficients", tuple(tuple(float(v) for v in row) for row in a))
        object.__setattr__(self, "bounds", tuple(float(v) for v in b))

    @property
    def dimension(self) -> int:
        return len(self.coefficients[0])

    def _arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return np.array(self.coefficients, dtype=float), np.asarray(self.bounds, dtype=float)

    def _solve(self, c: np.ndarray, sense: float) -> np.ndarray | None:
        a, b = self._arrays()
        result = linprog(sense * c, A_ub=a, b_ub=b, method="highs")
        if result.status == 3:
            return None
        if not result.success:
            raise UncertaintyError(f"polyhedral LP failed ({result.message}); the set may be empty")
        return np.asarray(result.x, dtype=float)

    def contains(self, x, tol: float = 1e-9) -> bool:
        v = _vector(x, "polyhedral membership point")
        a, b = self._arrays()
        return bool(np.all(a @ v <= b + tol))

    def support(self, direction) -> float:
        c = _check_direction(direction, self.dimension, "polyhedral")
        x = self._solve(c, -1.0)
        if x is None:
            raise UncertaintyError(f"polyhedral support is unbounded along direction {tuple(c)}")
        return float(c @ x)

    def worst_case(self, direction) -> np.ndarray:
        c = _check_direction(direction, self.dimension, "polyhedral")
        x = self._solve(c, -1.0)
        if x is None:
            raise UncertaintyError(f"polyhedral worst case is unbounded along direction {tuple(c)}")
        return x

    def _bounding_box(self) -> tuple[np.ndarray, np.ndarray]:
        low, high = np.zeros(self.dimension), np.zeros(self.dimension)
        for axis in range(self.dimension):
            c = np.zeros(self.dimension)
            c[axis] = 1.0
            top = self._solve(c, -1.0)
            bottom = self._solve(c, +1.0)
            if top is None or bottom is None:
                raise UncertaintyError(f"polyhedral set is unbounded along axis {axis}; sampling needs a "
                                       f"bounded set")
            low[axis], high[axis] = float(c @ bottom), float(c @ top)
        return low, high

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        low, high = self._bounding_box()
        drawn, attempts = [], 0
        while sum(len(block) for block in drawn) < int(n) and attempts < 200:
            batch = low + rng.random((max(4 * int(n), 64), self.dimension)) * (high - low)
            a, b = self._arrays()
            drawn.append(batch[np.all(batch @ a.T <= b[None, :], axis=1)])
            attempts += 1
        kept = np.concatenate(drawn) if drawn else np.empty((0, self.dimension))
        if len(kept) < int(n):
            raise UncertaintyError("polyhedral rejection sampling could not fill the sample; the set fills "
                                   "too little of its bounding box — pass a bounded box instead")
        return kept[:int(n)]

    def to_dict(self) -> dict:
        return {"kind": self.kind, "coefficients": [list(row) for row in self.coefficients],
                "bounds": list(self.bounds)}


@dataclass(frozen=True)
class BudgetedSet(UncertaintySet):
    """The Bertsimas-Sim set: a box where at most ``gamma`` radii of deviation may be spent.

    ``{x : x_i = centre_i + z_i radius_i, |z_i| <= 1, sum |z_i| <= gamma}``.
    ``gamma = 0`` is the centre point, ``gamma >= dimension`` is the whole
    box, and in between the worst case of a linear objective costs the
    ``floor(gamma)`` largest ``|c_i| radius_i`` in full and the next one
    fractionally — the closed-form protection that makes budgeted robust
    optimization tractable. ``prob_bad`` reports the classical bound that the
    true (unprotected) optimum violates the budgeted protection by more than
    the price paid, with violation probability at most
    ``exp(-gamma^2 / dimension)`` for independent symmetric deviations.
    """

    centre: tuple[float, ...]
    radius: tuple[float, ...]
    gamma: float

    KIND: ClassVar[str] = "budgeted"

    def __post_init__(self):
        centre = _vector(self.centre, "budgeted centre")
        radius = _vector(self.radius, "budgeted radius")
        if centre.size != radius.size:
            raise UncertaintyError(f"budgeted set has {centre.size} centres and {radius.size} radii")
        if not np.all(radius >= 0.0):
            raise UncertaintyError("budgeted radii must be non-negative")
        gamma = float(self.gamma)
        if not math.isfinite(gamma) or gamma < 0.0:
            raise UncertaintyError(f"budgeted gamma must be a finite non-negative number, got {self.gamma!r}")
        object.__setattr__(self, "centre", tuple(float(v) for v in centre))
        object.__setattr__(self, "radius", tuple(float(v) for v in radius))
        object.__setattr__(self, "gamma", gamma)

    @property
    def dimension(self) -> int:
        return len(self.centre)

    def box(self) -> BoxSet:
        """The full box the budget is taken against."""
        centre, radius = np.asarray(self.centre), np.asarray(self.radius)
        return BoxSet(lower=tuple(centre - radius), upper=tuple(centre + radius))

    def prob_bad(self) -> float:
        """Bertsimas-Sim violation bound ``exp(-gamma^2 / d)`` for symmetric independent deviations."""
        return math.exp(-self.gamma ** 2 / self.dimension) if self.gamma < self.dimension else 0.0

    def _budget_allocation(self, c: np.ndarray) -> np.ndarray:
        """Per-coordinate deviation multiplier in [-1, 1] spending the gamma on the largest |c| radius."""
        radius = np.asarray(self.radius, dtype=float)
        weight = np.abs(c) * radius
        order = np.argsort(-weight, kind="stable")
        deviation = np.zeros(c.size)
        budget = min(self.gamma, float(c.size))
        for index in order:
            if budget <= 0.0:
                break
            step = min(1.0, budget)
            deviation[index] = step * math.copysign(1.0, c[index]) if c[index] != 0.0 else 0.0
            budget -= step
        return deviation

    def contains(self, x, tol: float = 1e-9) -> bool:
        v = _vector(x, "budgeted membership point")
        centre, radius = np.asarray(self.centre), np.asarray(self.radius)
        if np.any(np.abs(v - centre)[radius == 0.0] > tol):
            return False
        z = (v - centre) / np.where(radius > 0.0, radius, 1.0)
        return bool(np.all(np.abs(z) <= 1.0 + tol) and np.sum(np.abs(z)) <= self.gamma + tol)

    def support(self, direction) -> float:
        c = _check_direction(direction, self.dimension, "budgeted")
        deviation = self._budget_allocation(c)
        return float(c @ np.asarray(self.centre) + np.sum(c * np.asarray(self.radius) * deviation))

    def worst_case(self, direction) -> np.ndarray:
        c = _check_direction(direction, self.dimension, "budgeted")
        return np.asarray(self.centre) + np.asarray(self.radius) * self._budget_allocation(c)

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        rng = np.random.default_rng(int(seed))
        centre, radius = np.asarray(self.centre), np.asarray(self.radius)
        d, gamma = self.dimension, self.gamma
        if gamma >= d:
            return self.box().sample(int(n), int(seed))
        kept, attempts = [], 0
        while sum(len(block) for block in kept) < int(n) and attempts < 200:
            z = 2.0 * rng.random((max(4 * int(n), 64), d)) - 1.0
            z *= np.where(np.abs(z).sum(axis=1, keepdims=True) <= gamma, 1.0,
                          gamma / np.maximum(np.abs(z).sum(axis=1, keepdims=True), 1e-15))
            kept.append(centre + z * radius)
            attempts += 1
        return np.concatenate(kept)[:int(n)]

    def to_dict(self) -> dict:
        return {"kind": self.kind, "centre": list(self.centre), "radius": list(self.radius),
                "gamma": self.gamma}


def _check_direction(direction: Sequence[float], dimension: int, label: str) -> np.ndarray:
    c = _vector(direction, f"{label} support direction")
    if c.size != dimension:
        raise UncertaintyError(f"direction has {c.size} entries for a {dimension}-D {label} set")
    return c


_UNCERTAINTY_SET_BUILDERS: dict[str, Callable[[Mapping], UncertaintySet]] = {
    BoxSet.KIND: lambda d: BoxSet(lower=tuple(d["lower"]), upper=tuple(d["upper"])),
    EllipsoidalSet.KIND: lambda d: EllipsoidalSet(centre=tuple(d["centre"]),
                                                  shape=tuple(tuple(row) for row in d["shape"])),
    PolyhedralSet.KIND: lambda d: PolyhedralSet(coefficients=tuple(tuple(row) for row in d["coefficients"]),
                                                bounds=tuple(d["bounds"])),
    BudgetedSet.KIND: lambda d: BudgetedSet(centre=tuple(d["centre"]), radius=tuple(d["radius"]),
                                            gamma=d["gamma"]),
}

UNCERTAINTY_SET_KINDS = tuple(_UNCERTAINTY_SET_BUILDERS)
"""Every ``kind`` string a serialized uncertainty set may carry."""


def uncertainty_set_from_dict(data: Mapping) -> UncertaintySet:
    """Rebuild an uncertainty set from the dict its ``to_dict`` wrote."""
    if not isinstance(data, Mapping):
        raise UncertaintyError(f"an uncertainty set must deserialize from a mapping, got {type(data).__name__}")
    kind = data.get("kind")
    builder = _UNCERTAINTY_SET_BUILDERS.get(kind) if isinstance(kind, str) else None
    if builder is None:
        raise UncertaintyError(f"uncertainty set kind {kind!r} is not one of {UNCERTAINTY_SET_KINDS}")
    try:
        return builder(data)
    except KeyError as exc:
        raise UncertaintyError(f"{kind} set is missing the parameter {exc.args[0]!r}") from exc
