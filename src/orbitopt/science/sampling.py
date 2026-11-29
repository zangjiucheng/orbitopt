"""Space-filling samplers for initial designs, and the metrics that judge them (E15-02).

A design of experiments starts from points, not from a solver's opinion: the
samplers here fill the unit cube in the four standard space-filling ways
(Latin hypercube, Sobol', stratified, and an adaptive greedy max-min design),
each deterministic in its seed, and each measured by the two criteria E15-02
is accepted against — the largest empty separation (``min_distance``) and the
anchored L2 discrepancy (``l2_discrepancy``). Points come back in the unit
cube; ``orbitopt.science.design`` maps them onto a contract's bounded inputs
and charges the sampling budget for them.

Everything here is standard library. The Sobol' direction numbers are tabulated
rather than taken from an optional dependency, so that a base install can plan
experiments — the same rule the experiment contract follows.

The point type is a tuple of floats in ``[0, 1)``. Samplers take
``(n, dims, seed)`` and always return exactly ``n`` points, so a design can be
reproduced from ``(sampler, n, dims, seed)`` alone.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Iterator, Sequence

from .errors import DesignError

Point = tuple[float, ...]
"""One design point in the unit cube, one coordinate per model input."""

Design = tuple[Point, ...]
"""A design: an ordered tuple of unit-cube points."""

MAX_POINTS = 2048
"""The largest design a sampler will build: the metrics are quadratic in ``n``."""

SOBOL_BITS = 32
"""Direction numbers are 32-bit, so a Sobol' index below 2**32 is exactly representable."""

SOBOL_DEPTH = 14
"""Tabulated direction numbers per dimension: enough for 2**14 Sobol' points, far past ``MAX_POINTS``."""

MAX_SOBOL_DIMS = 8
"""The dimensions tabulated below; a wider design needs a different sampler."""

SOBOL_POOL_BITS = 11
"""An adaptive design draws from at most 2**11 candidates: the greedy scan is quadratic."""

SOBOL_DIRECTION_NUMBERS = (
    (1, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3),
    (1, 1, 3, 5, 15, 17, 51, 85, 255, 257, 771, 1285, 3855, 4369),
    (1, 1, 5, 15, 15, 45, 105, 75, 347, 977, 917, 3007, 6847, 4157),
    (1, 1, 7, 7, 21, 35, 107, 49, 151, 1015, 997, 3059, 5083, 13057),
    (1, 3, 3, 9, 9, 9, 83, 231, 399, 469, 1141, 1309, 1351, 11603),
    (1, 3, 1, 5, 31, 59, 57, 173, 55, 579, 1729, 3013, 4447, 4219),
    (1, 1, 3, 7, 17, 51, 85, 221, 187, 629, 495, 3795, 5805, 2175),
    (1, 3, 7, 15, 27, 43, 27, 63, 183, 931, 1203, 1731, 6855, 13263),
)
"""Joe and Kuo's standard Sobol' direction numbers ``m_i`` for dimensions 1 to 8, ``i`` up to 14.

The direction number of dimension ``d`` and digit ``i`` is ``v_i = m_i *
2 ** (32 - i)``; every ``m_i`` is odd and below ``2 ** i``, which the tests
check, and the tests also compare the unshifted sequence against a reference
implementation. Tabulated instead of generated from a primitive-polynomial
recurrence: fourteen digits per dimension covers a design of 2**14 points,
more than ``MAX_POINTS`` allows, and a table a test can check is worth more
than a recurrence that cannot be checked without the table.
"""


def _direction_numbers(initial: Sequence[int]) -> list[int]:
    """The direction numbers ``v_i = m_i * 2**(32-i)`` of one Sobol' dimension, indexed from digit 1."""
    return [initial[i - 1] << (SOBOL_BITS - i) if i <= len(initial) else 0 for i in range(1, SOBOL_BITS + 1)]


def _sobol_indices(n: int, dims: int) -> Iterator[list[int]]:
    """The first ``n`` Sobol' numerators (each ``q = numerator * 2**-32``), in index order.

    Point ``j`` is the digitwise XOR of the direction numbers whose digit is
    set in ``j``, so the numerators are exactly the set of the sequence's first
    ``n`` points and the order is the sequence's own.
    """
    directions = [_direction_numbers(row) for row in SOBOL_DIRECTION_NUMBERS[:dims]]
    yield [0] * dims
    for index in range(1, n):
        state = [0] * dims
        bits, position = index, 0
        while bits:
            if bits & 1:
                for j in range(dims):
                    state[j] ^= directions[j][position]
            bits >>= 1
            position += 1
        yield state


def _validate(n: int, dims: int) -> None:
    """``DesignError`` unless ``n`` and ``dims`` describe a design a sampler can build."""
    problems = []
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        problems.append(f"n must be a positive integer, got {n!r}")
    if not isinstance(dims, int) or isinstance(dims, bool) or dims < 1:
        problems.append(f"dims must be a positive integer, got {dims!r}")
    if isinstance(n, int) and n > MAX_POINTS:
        problems.append(f"n = {n} is past the limit of {MAX_POINTS} (the metrics are quadratic in n)")
    if problems:
        raise DesignError("cannot sample a design", problems)


def _shift(numerators: Iterator[list[int]], n: int, dims: int, seed: int | None) -> Design:
    """Turn Sobol' numerators into points, optionally by a random digital shift at the design's resolution.

    A shift is a per-dimension multiple of ``1 / 2**m``, where ``2**m`` is the
    smallest power of two at least ``n``, so it rotates each dimension inside
    its own ``2**m`` grid and keeps the one-point-per-box balance of every
    projection. ``seed=None`` means no shift, the plain Sobol' set.
    """
    bits = (n - 1).bit_length()
    if seed is None or not bits:
        deltas = [0] * dims
    else:
        rng = random.Random(seed)
        deltas = [rng.randrange(1 << bits) << (SOBOL_BITS - bits) for _ in range(dims)]
    modulo = 1 << SOBOL_BITS
    scale = 2.0 ** -SOBOL_BITS
    return tuple(tuple(((value + delta) % modulo) * scale for value, delta in zip(numerator, deltas))
                 for numerator in numerators)


def sobol(n: int, dims: int, seed: int | None = 0) -> Design:
    """The first ``n`` points of a ``dims``-dimensional Sobol' sequence, digitally shifted by ``seed``.

    ``seed=None`` asks for the unshifted sequence, whose first ``2**m`` points
    put exactly one point in each box of every one-dimensional ``2**m`` grid —
    the property the tests check, alongside a point-for-point comparison with a
    reference implementation. Up to ``MAX_SOBOL_DIMS`` dimensions; the
    ``SOBOL_DEPTH`` tabulated digits reach further than ``MAX_POINTS`` allows.
    """
    _validate(n, dims)
    if dims > MAX_SOBOL_DIMS:
        raise DesignError(f"a Sobol' design of {dims} dimensions is past the tabulated sequence",
                          [f"tabulated dimensions: 1 to {MAX_SOBOL_DIMS}"])
    return _shift(_sobol_indices(n, dims), n, dims, seed)


def uniform(n: int, dims: int, seed: int | None = 0) -> Design:
    """``n`` independent uniform points: the baseline every space-filling sampler is measured against."""
    _validate(n, dims)
    rng = random.Random(seed)
    return tuple(tuple(rng.random() for _ in range(dims)) for _ in range(n))


def latin_hypercube(n: int, dims: int, seed: int | None = 0) -> Design:
    """Latin hypercube: one point in each horizontal and vertical stratum of every dimension.

    Each dimension gets its own random permutation of the ``n`` strata and an
    independent jitter inside the stratum, so every one-dimensional projection
    covers the range exactly once whatever the other dimensions do.
    """
    _validate(n, dims)
    return _lhs_block(random.Random(seed), n, dims)


def stratified(n: int, dims: int, seed: int | None = 0) -> Design:
    """Stratified sampling: one jittered point in each cell of the coarsest grid the budget covers.

    ``k`` is the largest integer with ``k ** dims <= n``, so the first
    ``k ** dims`` points take one cell each, in random order. A remainder
    (only when ``n`` is not a perfect ``dims``-th power) is filled by a Latin
    hypercube over the whole cube rather than by reusing a cell, keeping the
    one-point-per-cell property of the stratified part.
    """
    _validate(n, dims)
    rng = random.Random(seed)
    k = max(1, int(round(n ** (1.0 / dims))))
    while k > 1 and k ** dims > n:
        k -= 1
    cells = k ** dims
    order = rng.sample(range(cells), cells) if k > 1 else list(range(cells))
    points = []
    for cell in order[:n]:
        digits, rest = [], cell
        for _ in range(dims):
            rest, digit = divmod(rest, k)
            digits.append(digit)
        points.append(tuple((digit + rng.random()) / k for digit in digits))
    if cells < n:
        points.extend(_lhs_block(rng, n - cells, dims))
    return tuple(points)


def _lhs_block(rng: random.Random, count: int, dims: int) -> Design:
    """``count`` Latin-hypercube points: one per stratum of each dimension, from ``rng`` so streams compose."""
    columns = [[(stratum + rng.random()) / count for stratum in rng.sample(range(count), count)]
               for _ in range(dims)]
    return tuple(tuple(column[index] for column in columns) for index in range(count))


def adaptive_pool_size(n: int, dims: int) -> int:
    """How many candidate points :func:`adaptive` draws from: at least ``32 * n * dims``, a power of two, capped.

    Powers of two keep the candidate pool a Sobol' net; the cap keeps the greedy
    scan quadratic in at most 2048 candidates.
    """
    _validate(n, dims)
    return 1 << min(SOBOL_POOL_BITS, max(6, (32 * n * dims - 1).bit_length()))


def adaptive(n: int, dims: int, seed: int | None = 0) -> Design:
    """Adaptive initial design: grow a max-min design point by point over a seeded candidate pool.

    The pool is ``adaptive_pool_size(n, dims)`` Sobol' candidates. The design starts at the pooled
    point closest to the cube centre and then adds, one at a time, the pooled
    point whose distance to everything already chosen is largest — the greedy
    k-centre rule. It spends its points where the design is thinnest, which is
    what makes it an *adaptive* initial design rather than a fixed grid, and
    it is deterministic in ``(n, dims, seed)`` because both the pool and the
    tie-breaks are.
    """
    _validate(n, dims)
    if n > 1024:
        raise DesignError(f"an adaptive design is capped at 1024 points, got {n}")
    pool = sobol(adaptive_pool_size(n, dims), dims, seed)
    centre = 0.5
    start = min(range(len(pool)), key=lambda i: (sum((c - centre) ** 2 for c in pool[i]), i))
    chosen = [start]
    best = [min(_squared_distance(point, pool[i]) for i in chosen) for point in pool]
    best[start] = -1.0
    while len(chosen) < n:
        index = max(range(len(pool)), key=lambda i: (best[i], -i))
        chosen.append(index)
        for i, point in enumerate(pool):
            distance = _squared_distance(point, pool[index])
            if distance < best[i]:
                best[i] = distance
    return tuple(pool[i] for i in chosen[:n])


def _squared_distance(a: Point, b: Point) -> float:
    """Squared Euclidean distance between two unit-cube points."""
    return sum((x - y) ** 2 for x, y in zip(a, b))


SAMPLERS: dict[str, Callable[[int, int, int | None], Design]] = {
    "uniform": uniform, "lhs": latin_hypercube, "sobol": sobol, "stratified": stratified, "adaptive": adaptive,
}
"""Sampler name -> ``f(n, dims, seed) -> Design``; the names a design record may carry.

``uniform`` is the baseline the space-filling samplers are judged against in
the tests and the report; a campaign plans with the other four.
"""

SPACE_FILLING_SAMPLERS = ("lhs", "sobol", "stratified", "adaptive")
"""The names E15-02 is accepted on: the four space-filling strategies."""


def validate_sampler(name: str) -> str:
    """``name`` when a sampler of that name exists; ``DesignError`` listing the ones that do."""
    if name not in SAMPLERS:
        raise DesignError(f"no sampler named {name!r}", [f"known samplers: {', '.join(sorted(SAMPLERS))}"])
    return name


def min_distance(points: Sequence[Point]) -> float:
    """The largest separation that is still empty: the smallest pairwise distance, 0.0 for one point.

    A space-filling design maximizes this; two coincident points give 0.0.
    """
    if len(points) < 2:
        return 0.0
    closest = math.inf
    for i, a in enumerate(points):
        for b in points[i + 1:]:
            distance = _squared_distance(a, b)
            if distance < closest:
                closest = distance
    return math.sqrt(closest)


def l2_discrepancy(points: Sequence[Point]) -> float:
    """The anchored L2 discrepancy of ``points``: how far the empirical volume is from the true one on average.

    Defined as ``sqrt(integral of delta(t) ** 2 dt)`` where
    ``delta(t)`` is (fraction of points in the box anchored at the origin and
    ending at ``t``) minus that box's volume. The closed form evaluated here is

    ``3 ** -dims - 2 / n * sum_j prod_i (1 - x_ji ** 2) / 2 + 1 / n ** 2 * sum_jk prod_i (1 - max(x_ji, x_ki))``

    which the tests re-derive from the integral by exact piecewise
    integration. Lower is better; the cost is quadratic in ``n``.
    """
    if not points:
        raise DesignError("the discrepancy of no points is not defined")
    dims = len(points[0])
    n = len(points)
    second = sum(math.prod((1.0 - coordinate * coordinate) / 2.0 for coordinate in point) for point in points)
    third = 0.0
    for i, a in enumerate(points):
        for j in range(i, n):
            product = math.prod(1.0 - max(x, y) for x, y in zip(a, points[j]))
            third += product if i == j else 2.0 * product
    squared = 3.0 ** -dims - 2.0 * second / n + third / (n * n)
    return math.sqrt(max(squared, 0.0))


@dataclass(frozen=True)
class SpaceFillingMetrics:
    """The two criteria E15-02 is accepted against, plus what they were computed on."""

    count: int
    dims: int
    min_distance: float
    discrepancy: float

    def to_dict(self) -> dict:
        return {"count": self.count, "dims": self.dims, "min_distance": self.min_distance,
                "discrepancy": self.discrepancy}

    @classmethod
    def from_dict(cls, data) -> "SpaceFillingMetrics":
        """One schema-valid metrics dict."""
        return cls(count=data["count"], dims=data["dims"], min_distance=data["min_distance"],
                   discrepancy=data["discrepancy"])


def space_filling_metrics(points: Sequence[Point]) -> SpaceFillingMetrics:
    """The space-filling quality of a design: its largest empty separation and its L2 discrepancy."""
    if not points:
        raise DesignError("a design with no points has no space-filling metrics")
    dims = {len(point) for point in points}
    if len(dims) != 1:
        raise DesignError("design points have different dimensions", [f"seen: {sorted(dims)}"])
    outside = sorted({c for point in points for c in point if not 0.0 <= c < 1.0})
    if outside:
        raise DesignError("design points must lie in [0, 1)", [f"out of range: {outside[:5]}"])
    return SpaceFillingMetrics(len(points), len(points[0]), min_distance(points), l2_discrepancy(points))
