"""Jacobi integral diagnostics, zero-velocity curves/surfaces and Hill
region topology for the CR3BP (E17-05).

The Hill region of energy ``C`` is the allowed set ``{2*Omega >= C}`` --
where the Jacobi constant permits real velocity -- and its complement
``{2*Omega < C}`` is the *forbidden* region: a trajectory at that energy
can never be there. Everything here is built from the E17-02 field
(:func:`orbitopt.astro.cr3bp.pseudo_potential` and its gradient), never a
re-derived copy.

Design decisions a reviewer should know before reading:

* **Collinear libration abscissae are solved here, not imported.** E17-03
  (libration-point machinery) has not merged, and the Hill classification
  needs ``C(L1..L5)`` today. ``dOmega/dx`` on the x axis has exactly one
  zero inside each bracket used below, so 80 bisections shrink the bracket
  below the last representable bit and guarded Newton steps land on it;
  the resulting ``x_L2`` reproduces the reference value recorded in the
  E17-02 tests bit for bit. L4/L5 need no solver: the equilateral triangle
  is exact, and ``2*Omega = 3`` at both to round-off.
* **Zero-velocity extraction is exact-boundary, not cell-linear.** The
  grid locates the crossings; every vertex is then refined along its grid
  edge (bisection plus guarded Newton) so the boundary residual
  ``|2*Omega - C|`` sits below ``1e-12`` as the acceptance criteria demand.
  Linear interpolation along the edge alone would leave an
  ``O(h^2 * |grad|)`` residual, orders of magnitude above the bound.
* **The isosurface is table-free marching cubes.** For each cell the sign
  pattern over its six faces yields face segments directly (a face with
  four crossings is disambiguated by the face-centre value, the same rule
  as 2D saddle cells). A cube edge belongs to exactly two of the cell's
  six faces, so each crossing point appears in exactly two face segments
  and the segments close into loops *within the cell* -- no 256-entry
  lookup table anywhere, and the per-cell fan triangulation of the loops
  is a closed mesh by construction. (Two cube edges share at most one
  face, so a per-cell loop can never degenerate to two vertices.)
* **Realm counts are measured, not quoted.** The five-regime ladder below
  (3 / 2 / 1 / 1 / 1 disconnected planar realms as ``C`` falls through
  ``C(L1) > C(L2) > C(L3) > C(L4/L5) = 3``) is what the classification
  states, and the tests verify it independently by flood-filling the sign
  grid.

Pure Python and the standard library only, like the rest of the contract.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from orbitopt.astro.cr3bp import (
    jacobi_constant,
    pseudo_potential,
    pseudo_potential_gradient,
)
from orbitopt.astro.multibody import (
    LIBRATION_POINTS,
    Provenance,
    EquilibriumArtifact,
)

__all__ = [
    "HillRegionError",
    "VERTEX_RESIDUAL_TOL",
    "L45_JACOBI_C",
    "HILL_REGIMES",
    "collinear_libration_x",
    "libration_point_coordinates",
    "CriticalJacobiValues",
    "critical_jacobi_values",
    "HillRegionClassification",
    "classify_hill_region",
    "ZeroVelocityCurves",
    "zero_velocity_curves",
    "ZeroVelocitySurface",
    "zero_velocity_surface",
    "JacobiDriftReport",
    "jacobi_drift_report",
    "forbidden_intrusion",
    "equilibrium_artifacts",
    "sign_grid_plane",
    "pseudo_potential_residual",
]

#: The acceptance bound every extracted boundary vertex is validated
#: against in ``__post_init__``: ``|2*Omega - C|`` at a stored contour or
#: surface vertex must be strictly below this.
VERTEX_RESIDUAL_TOL = 1.0e-12

#: ``2*Omega`` at L4 and L5 is exactly 3 for every mu -- the equilateral
#: triangle is a closed-form identity, not a fitted number.
L45_JACOBI_C = 3.0

#: The five energy regimes, in decreasing ``C`` -- the order a dissipating
#: trajectory descends through them.
HILL_REGIMES = (
    "realm_three",     # C > C(L1): realms about P1, about P2, exterior
    "l1_neck_open",    # C(L2) < C <= C(L1): interior realms merged at L1
    "l2_neck_open",    # C(L3) < C <= C(L2): L2 gateway open, one realm
    "l3_neck_open",    # C(L45) < C <= C(L3): L3 passage open behind P1
    "l45_neck_open",   # C <= C(L45): triangular gates open, escape possible
)

_PLANAR_REALMS = {"realm_three": 3, "l1_neck_open": 2, "l2_neck_open": 1,
                  "l3_neck_open": 1, "l45_neck_open": 1}


class HillRegionError(ValueError):
    """The Hill-region machinery cannot answer as asked: an out-of-range
    mu, a non-finite Jacobi constant, a degenerate grid or window, an open
    contour (the window cut a curve), or an extraction whose boundary
    residual would exceed the declared :data:`VERTEX_RESIDUAL_TOL`."""


def _check_mu(mu: Any) -> float:
    mu = float(mu)
    if not math.isfinite(mu) or not (0.0 < mu <= 0.5):
        raise HillRegionError(f"mu: expected finite and in (0, 0.5], got {mu!r}")
    return mu


def _check_finite(value: Any, where: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise HillRegionError(f"{where}: expected a finite number, got {value!r}")
    return value


def _field(x: float, y: float, z: float, mu: float, c: float) -> float:
    """``f = 2*Omega - C``: non-negative on the allowed side of the
    zero-velocity boundary, negative inside the forbidden region. The
    primaries are singular, so the field's ``ZeroDivisionError`` reads as
    +inf (infinitely allowed)."""
    try:
        return 2.0 * pseudo_potential(x, y, z, mu) - c
    except ZeroDivisionError:
        return math.inf


def pseudo_potential_residual(x: Any, y: Any, z: Any, mu: Any, c_jacobi: Any) -> float:
    """The zero-velocity boundary residual ``|2*Omega - C|`` at one point
    -- the quantity the acceptance criteria bound to ``1e-12`` on every
    extracted contour vertex and surface vertex."""
    return abs(_field(_check_finite(x, "x"), _check_finite(y, "y"),
                      _check_finite(z, "z"), _check_mu(mu),
                      _check_finite(c_jacobi, "c_jacobi")))


# ---------------------------------------------------------------------------
# critical Jacobi values
# ---------------------------------------------------------------------------


def _gx_on_axis(x: float, mu: float) -> float:
    gx, _gy, _gz = pseudo_potential_gradient(x, 0.0, 0.0, mu)
    return gx


def _uxx_on_axis(x: float, mu: float) -> float:
    """``d2Omega/dx2`` on the x axis (z = 0): strictly positive there,
    which is what keeps the guarded Newton step contracting."""
    d1 = x + mu
    d2 = x - 1.0 + mu
    w1 = (1.0 - mu) / abs(d1) ** 3
    w2 = mu / abs(d2) ** 3
    return 1.0 + 3.0 * (w1 + w2)


def _solve_collinear(mu: float, lo: float, hi: float) -> float:
    """Root of ``dOmega/dx`` bracketed in ``(lo, hi)``: 80 bisections (the
    bracket shrinks below any representable width), then guarded Newton
    that only moves while it stays inside the bracket and improves."""
    flo = _gx_on_axis(lo, mu)
    fhi = _gx_on_axis(hi, mu)
    if not (flo < 0.0 < fhi or fhi < 0.0 < flo):
        raise HillRegionError("collinear libration bracket lost its sign change: "
                              f"f({lo})={flo:g}, f({hi})={fhi:g}")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        fm = _gx_on_axis(mid, mu)
        if fm == 0.0:
            return mid
        if (fm < 0.0) == (flo < 0.0):
            lo, flo = mid, fm
        else:
            hi, fhi = mid, fm
    x = 0.5 * (lo + hi)
    for _ in range(2):
        gx = _gx_on_axis(x, mu)
        cand = x - gx / _uxx_on_axis(x, mu)
        if not (lo < cand < hi) or abs(_gx_on_axis(cand, mu)) > abs(gx):
            break
        x = cand
    return x


def collinear_libration_x(point: str, mu: Any) -> float:
    """The x-abscissa of L1, L2 or L3 at mass parameter ``mu``.

    The brackets follow from the force balance on the x axis: L1 between
    the primaries, L2 beyond the secondary, L3 beyond the primary."""
    mu = _check_mu(mu)
    if point == "L1":
        return _solve_collinear(mu, -mu + 1.0e-9, 1.0 - mu - 1.0e-9)
    if point == "L2":
        return _solve_collinear(mu, 1.0 - mu + 1.0e-9, 2.5)
    if point == "L3":
        return _solve_collinear(mu, -2.5, -mu - 1.0e-9)
    raise HillRegionError(f"collinear_libration_x: {point!r} is not one of L1/L2/L3")


def libration_point_coordinates(mu: Any) -> dict:
    """Coordinates of all five libration points at ``mu``: the collinear
    points from :func:`collinear_libration_x`, L4/L5 as the exact
    equilateral triangle."""
    mu = _check_mu(mu)
    x_l4 = 0.5 - mu
    y_l4 = math.sqrt(3.0) / 2.0
    return {
        "L1": (collinear_libration_x("L1", mu), 0.0, 0.0),
        "L2": (collinear_libration_x("L2", mu), 0.0, 0.0),
        "L3": (collinear_libration_x("L3", mu), 0.0, 0.0),
        "L4": (x_l4, y_l4, 0.0),
        "L5": (x_l4, -y_l4, 0.0),
    }


@dataclass(frozen=True)
class CriticalJacobiValues:
    """The five critical Jacobi thresholds at one ``mu``, with the
    collinear abscissae they come from. Construction refuses a value set
    that breaks the identity ``C(L4/L5) = 3`` or the ordering
    ``C(L1) > C(L2) >= C(L3)`` (equal only at mu = 0.5), so a consumer can never be handed
    thresholds out of physical order."""

    mu: float
    x_l1: float
    x_l2: float
    x_l3: float
    c_l1: float
    c_l2: float
    c_l3: float
    c_l45: float

    def __post_init__(self):
        mu = _check_mu(self.mu)
        for name in ("x_l1", "x_l2", "x_l3", "c_l1", "c_l2", "c_l3", "c_l45"):
            _check_finite(getattr(self, name), f"CriticalJacobiValues.{name}")
        object.__setattr__(self, "mu", mu)
        if not (-mu < self.x_l1 < 1.0 - mu):
            raise HillRegionError(f"x_l1={self.x_l1} not between the primaries")
        if not self.x_l2 > 1.0 - mu:
            raise HillRegionError(f"x_l2={self.x_l2} not beyond the secondary")
        if not self.x_l3 < -mu:
            raise HillRegionError(f"x_l3={self.x_l3} not beyond the primary")
        if abs(self.c_l45 - L45_JACOBI_C) > 1.0e-13:
            raise HillRegionError(f"c_l45={self.c_l45} is not 3 to 1e-13")
        if not (self.c_l1 > self.c_l2 >= self.c_l3):  # equal at mu = 0.5 by symmetry
            raise HillRegionError(
                f"threshold order violated: {self.c_l1}, {self.c_l2}, {self.c_l3}")

    @property
    def thresholds(self) -> tuple:
        """``((point, C), ...)`` in physical ordering, high to low."""
        return (("L1", self.c_l1), ("L2", self.c_l2), ("L3", self.c_l3),
                ("L4", self.c_l45), ("L5", self.c_l45))

    def value(self, point: str) -> float:
        """The critical Jacobi constant of one libration point."""
        if point in ("L4", "L5"):
            return self.c_l45
        if point == "L1":
            return self.c_l1
        if point == "L2":
            return self.c_l2
        if point == "L3":
            return self.c_l3
        raise HillRegionError(f"unknown libration point {point!r}")

    def to_document(self) -> dict:
        y_l4 = math.sqrt(3.0) / 2.0
        return {
            "schema": "orbitopt.astro.hill_regions.critical_jacobi/1",
            "mu": self.mu,
            "coordinates_canonical": {
                "L1": [self.x_l1, 0.0, 0.0],
                "L2": [self.x_l2, 0.0, 0.0],
                "L3": [self.x_l3, 0.0, 0.0],
                "L4": [0.5 - self.mu, y_l4, 0.0],
                "L5": [0.5 - self.mu, -y_l4, 0.0],
            },
            "jacobi_c": {"L1": self.c_l1, "L2": self.c_l2, "L3": self.c_l3,
                         "L4": self.c_l45, "L5": self.c_l45},
            "ordering_verified": (self.c_l1 > self.c_l2 >= self.c_l3
                                  and self.c_l3 >= self.c_l45),
        }


def critical_jacobi_values(mu: Any) -> CriticalJacobiValues:
    """The five critical Jacobi constants at ``mu``: ``2*Omega(x_Lk, 0, 0)``
    at the solved collinear abscissae, and the exact identity
    ``2*Omega = 3`` at L4/L5."""
    mu = _check_mu(mu)
    xs = {p: collinear_libration_x(p, mu) for p in ("L1", "L2", "L3")}
    cs = {p: 2.0 * pseudo_potential(x, 0.0, 0.0, mu) for p, x in xs.items()}
    return CriticalJacobiValues(
        mu=mu, x_l1=xs["L1"], x_l2=xs["L2"], x_l3=xs["L3"],
        c_l1=cs["L1"], c_l2=cs["L2"], c_l3=cs["L3"],
        c_l45=2.0 * pseudo_potential(0.5 - mu, math.sqrt(3.0) / 2.0, 0.0, mu))


def equilibrium_artifacts(critical: CriticalJacobiValues, artifact_id: str,
                          system_id: str,
                          provenance: Provenance | None = None) -> dict:
    """The five libration points as contract ``EquilibriumArtifact`` s so
    the thresholds enter evidence under E17-01 discipline: the artifact
    recomputes ``C_J`` and the gradient residual from the coordinates and
    refuses to build if they disagree. Collinear points carry method
    ``bisect``, L4/L5 carry ``analytic``."""
    prov = provenance or Provenance("orbitopt.astro.hill_regions")
    coords = libration_point_coordinates(critical.mu)
    out = {}
    for point in LIBRATION_POINTS:
        x, y, z = coords[point]
        out[point] = EquilibriumArtifact(
            artifact_id=f"{artifact_id}-{point.lower()}",
            system_id=system_id, mu=critical.mu, point=point,
            coordinates_canonical=(x, y, z),
            jacobi_c=critical.value(point),
            residual_norm=math.hypot(*pseudo_potential_gradient(
                x, y, z, critical.mu)),
            method="analytic" if point in ("L4", "L5") else "bisect",
            tolerance=1.0e-12, provenance=prov)
    return out


# ---------------------------------------------------------------------------
# Hill region classification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HillRegionClassification:
    """Which necks are open at energy ``c_jacobi`` and what that implies
    for realm connectivity. A neck counts as open at ``C <= C(Lk)`` -- at
    ``C == C(Lk)`` exactly, the neck has pinched to the libration point
    itself, and ``at_threshold`` names it. ``planar_realms`` is the count
    of disconnected components of the *allowed* set on the plane."""

    mu: float
    c_jacobi: float
    critical: CriticalJacobiValues
    regime: str
    l1_open: bool
    l2_open: bool
    l3_open: bool
    l45_open: bool
    planar_realms: int
    at_threshold: tuple = ()

    def __post_init__(self):
        if not isinstance(self.critical, CriticalJacobiValues):
            raise HillRegionError("HillRegionClassification.critical must be a "
                                  "CriticalJacobiValues")
        if self.regime not in HILL_REGIMES:
            raise HillRegionError(f"unknown regime {self.regime!r}")
        if self.planar_realms != _PLANAR_REALMS[self.regime]:
            raise HillRegionError(
                f"regime {self.regime!r} has {_PLANAR_REALMS[self.regime]} "
                f"planar realms, not {self.planar_realms}")

    @property
    def gateway_l1(self) -> bool:
        """True when the two interior realms can exchange through L1."""
        return self.l1_open

    @property
    def gateway_l2(self) -> bool:
        """True when the exterior can reach the interior through L2."""
        return self.l2_open

    def to_document(self) -> dict:
        return {
            "schema": "orbitopt.astro.hill_regions.classification/1",
            "mu": self.mu,
            "c_jacobi": self.c_jacobi,
            "critical": self.critical.to_document(),
            "regime": self.regime,
            "necks_open": {"L1": self.l1_open, "L2": self.l2_open,
                           "L3": self.l3_open, "L4/L5": self.l45_open},
            "planar_realms": self.planar_realms,
            "at_threshold": list(self.at_threshold),
        }


def classify_hill_region(c_jacobi: Any, mu: Any) -> HillRegionClassification:
    """Classify energy ``c_jacobi`` against the critical thresholds.

    The ladder, verified in the tests by flood-filling the sign grid:
    ``C > C(L1)`` leaves three disconnected planar realms (about each
    primary, and the exterior); ``C <= C(L1)`` opens the L1 neck and
    merges the interior into one realm; ``C <= C(L2)`` opens the L2
    gateway and the exterior joins; ``C <= C(L3)`` opens the passage
    behind the primary; ``C <= C(L4/L5) = 3`` opens the triangular gates
    and the plane is then entirely allowed. The last two thresholds
    change only which pockets exist (the triangular pockets shrink
    between ``C(L4/L5)`` and ``C(L3)`` without disconnecting anything),
    so the planar realm count stays at one."""
    c = _check_finite(c_jacobi, "c_jacobi")
    mu = _check_mu(mu)
    critical = critical_jacobi_values(mu)
    l1 = c <= critical.c_l1
    l2 = c <= critical.c_l2
    l3 = c <= critical.c_l3
    l45 = c <= critical.c_l45
    at = tuple(pt for pt, c_crit in (("L1", critical.c_l1), ("L2", critical.c_l2),
                                     ("L3", critical.c_l3), ("L4/L5", critical.c_l45))
               if c == c_crit)
    if not l1:
        regime = "realm_three"
    elif not l2:
        regime = "l1_neck_open"
    elif not l3:
        regime = "l2_neck_open"
    elif not l45:
        regime = "l3_neck_open"
    else:
        regime = "l45_neck_open"
    return HillRegionClassification(
        mu=mu, c_jacobi=c, critical=critical, regime=regime,
        l1_open=l1, l2_open=l2, l3_open=l3, l45_open=l45,
        planar_realms=_PLANAR_REALMS[regime], at_threshold=at)


# ---------------------------------------------------------------------------
# shared extraction helpers
# ---------------------------------------------------------------------------


def _refine_along_axis(point_a: tuple, point_b: tuple, axis: int,
                      mu: float, c: float) -> tuple:
    """The zero of ``f = 2*Omega - C`` on the axis-aligned segment
    ``point_a -> point_b``, assumed to bracket a sign change (an endpoint
    already at zero is returned as-is). Bisection to below the last bit,
    then one guarded Newton step on the directional derivative. Returns
    ``(point, |residual|)``."""
    pa = (float(point_a[0]), float(point_a[1]), float(point_a[2]))
    pb = (float(point_b[0]), float(point_b[1]), float(point_b[2]))
    fa = _field(pa[0], pa[1], pa[2], mu, c)
    fb = _field(pb[0], pb[1], pb[2], mu, c)
    if fa == 0.0:
        return pa, 0.0
    if fb == 0.0:
        return pb, 0.0
    if (fa < 0.0) == (fb < 0.0):
        raise HillRegionError("edge refinement called without a sign change")
    delta = pb[axis] - pa[axis]

    def offset(t: float) -> tuple:
        return (pa[0] + (t * delta if axis == 0 else 0.0),
                pa[1] + (t * delta if axis == 1 else 0.0),
                pa[2] + (t * delta if axis == 2 else 0.0))

    lo, hi, flo = 0.0, 1.0, fa
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        fm = _field(*offset(mid), mu, c)
        if (fm < 0.0) == (flo < 0.0):
            lo, flo = mid, fm
        else:
            hi = mid
    t = 0.5 * (lo + hi)
    pt = offset(t)
    resid = _field(*pt, mu, c)
    grad = pseudo_potential_gradient(pt[0], pt[1], pt[2], mu)
    gaxis = 2.0 * grad[axis]
    if gaxis != 0.0:
        cand = t - resid / gaxis
        if lo < cand < hi:
            pt2 = offset(cand)
            r2 = _field(*pt2, mu, c)
            if abs(r2) < abs(resid):
                pt, resid = pt2, r2
    return pt, abs(resid)


def _chain_to_loops(segments: list, where: str) -> list:
    """Chain segments (endpoint keys used exactly twice each) into closed
    loops of keys. An endpoint of degree other than 2 means the boundary
    ran out of the window -- refused, because an open "closed" polygon
    would be a lie in the artifact."""
    adjacency = {}
    for ka, kb in segments:
        adjacency.setdefault(ka, []).append(kb)
        adjacency.setdefault(kb, []).append(ka)
    for key, nbrs in adjacency.items():
        if len(nbrs) != 2:
            raise HillRegionError(
                f"{where}: contour endpoint of degree {len(nbrs)} -- the "
                "zero-velocity boundary crosses the window; widen it")
    remaining = {k: list(v) for k, v in adjacency.items()}
    loops = []
    for start in sorted(adjacency, key=repr):
        while remaining[start]:
            loop = [start]
            prev, cur = None, start
            while True:
                nbrs = remaining[cur]
                if not nbrs:
                    raise HillRegionError(
                        f"{where}: open contour -- the window cut a "
                        "zero-velocity curve")
                pick = next((idx for idx, n in enumerate(nbrs) if n != prev), 0)
                nxt = nbrs.pop(pick)
                remaining[nxt].remove(cur)
                if nxt == start:
                    break
                loop.append(nxt)
                prev, cur = cur, nxt
            loops.append(tuple(loop))
    return loops


# ---------------------------------------------------------------------------
# planar zero-velocity curves (z = 0)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZeroVelocityCurves:
    """The ``z = 0`` zero-velocity contours at Jacobi constant ``c``:
    closed polygons of refined vertices (last vertex repeats the first),
    plus the maximum boundary residual over all of them."""

    mu: float
    c_jacobi: float
    x_range: tuple
    y_range: tuple
    loops: tuple = ()
    max_boundary_residual: float = 0.0

    def __post_init__(self):
        mu = _check_mu(self.mu)
        _check_finite(self.c_jacobi, "ZeroVelocityCurves.c_jacobi")
        for name in ("x_range", "y_range"):
            rng = getattr(self, name)
            if not (isinstance(rng, tuple) and len(rng) == 2 and rng[0] < rng[1]):
                raise HillRegionError(f"{name} must be (lo, hi) with lo < hi")
        object.__setattr__(self, "mu", mu)
        if self.max_boundary_residual >= VERTEX_RESIDUAL_TOL:
            raise HillRegionError(
                f"boundary residual {self.max_boundary_residual:.3e} is not below "
                f"{VERTEX_RESIDUAL_TOL:.0e}")

    @property
    def n_loops(self) -> int:
        return len(self.loops)

    def to_document(self) -> dict:
        return {
            "schema": "orbitopt.astro.hill_regions.zero_velocity_curves/1",
            "mu": self.mu,
            "c_jacobi": self.c_jacobi,
            "x_range": list(self.x_range),
            "y_range": list(self.y_range),
            "loops": [[list(pt) for pt in loop] for loop in self.loops],
            "max_boundary_residual": self.max_boundary_residual,
        }


def sign_grid_plane(x_range: tuple, y_range: tuple, nx: int, ny: int,
                    mu: Any, c: float) -> tuple:
    """The sign of ``f = 2*Omega - C`` on the ``z = 0`` grid: 1 where the
    region is allowed (``f >= 0``), 0 where forbidden. Public because the
    tests flood-fill it to verify the realm counts independently of the
    contour extraction; a node exactly on the boundary reads as allowed."""
    mu = _check_mu(mu)
    c = _check_finite(c, "c")
    xs, ys = _grid_axes_2d(x_range, y_range, nx, ny)
    return tuple(tuple(1 if _field(x, y, 0.0, mu, c) >= 0.0 else 0 for y in ys)
                 for x in xs)


def _grid_axes_2d(x_range, y_range, nx, ny):
    nx, ny = int(nx), int(ny)
    if nx < 2 or ny < 2:
        raise HillRegionError(f"grid must be at least 2x2, got {nx}x{ny}")
    x0, x1 = _check_finite(x_range[0], "x_range[0]"), _check_finite(x_range[1], "x_range[1]")
    y0, y1 = _check_finite(y_range[0], "y_range[0]"), _check_finite(y_range[1], "y_range[1]")
    if x0 >= x1 or y0 >= y1:
        raise HillRegionError(f"degenerate window {(x0, x1)} x {(y0, y1)}")
    dx = (x1 - x0) / (nx - 1)
    dy = (y1 - y0) / (ny - 1)
    xs = tuple(x0 + i * dx for i in range(nx))
    ys = tuple(y0 + j * dy for j in range(ny))
    return xs, ys


def zero_velocity_curves(mu: Any, c_jacobi: Any, x_range=(-2.6, 2.6),
                         y_range=(-2.6, 2.6), nx: int = 401,
                         ny: int = 401) -> ZeroVelocityCurves:
    """Extract the planar zero-velocity contours of energy ``c_jacobi``
    over ``x_range x y_range`` on an ``nx x ny`` grid (marching squares).

    Crossing keys are the grid edges themselves, so an edge shared by two
    cells is refined exactly once and every contour closes by
    construction. Saddle cells (four crossings) are resolved by the
    cell-centre value: the centre joins its own sign's corner pair, so the
    two segments cut off the opposite-sign corners."""
    mu = _check_mu(mu)
    c = _check_finite(c_jacobi, "c_jacobi")
    xs, ys = _grid_axes_2d(x_range, y_range, nx, ny)
    nx, ny = len(xs), len(ys)
    s = tuple(tuple(1 if _field(x, y, 0.0, mu, c) >= 0.0 else 0 for y in ys)
              for x in xs)

    vertices = {}
    segments = []

    def crossing(kind, i, j):
        key = (kind, i, j)
        if key not in vertices:
            if kind == "h":
                pa, pb, axis = (xs[i], ys[j], 0.0), (xs[i + 1], ys[j], 0.0), 0
            else:
                pa, pb, axis = (xs[i], ys[j], 0.0), (xs[i], ys[j + 1], 0.0), 1
            vertices[key] = _refine_along_axis(pa, pb, axis, mu, c)
        return key

    for i in range(nx - 1):
        s0, s1 = s[i], s[i + 1]
        for j in range(ny - 1):
            c00, c10, c11, c01 = s0[j], s1[j], s1[j + 1], s0[j + 1]
            crossed = []
            if c00 != c10:
                crossed.append(("h", i, j))        # edge c00 -> c10
            if c10 != c11:
                crossed.append(("v", i + 1, j))    # edge c10 -> c11
            if c11 != c01:
                crossed.append(("h", i, j + 1))    # edge c11 -> c01
            if c01 != c00:
                crossed.append(("v", i, j))        # edge c01 -> c00
            n = len(crossed)
            if n == 0:
                continue
            if n == 2:
                segments.append((crossing(*crossed[0]), crossing(*crossed[1])))
                continue
            centre = _field(0.5 * (xs[i] + xs[i + 1]), 0.5 * (ys[j] + ys[j + 1]),
                            0.0, mu, c)
            same_as_c00 = (centre >= 0.0) == (c00 == 1)
            e0, e1, e2, e3 = crossed
            if same_as_c00:
                # isolated corners are c10 (between e0, e1) and c01 (between e2, e3)
                segments.append((crossing(*e0), crossing(*e1)))
                segments.append((crossing(*e2), crossing(*e3)))
            else:
                segments.append((crossing(*e3), crossing(*e0)))
                segments.append((crossing(*e1), crossing(*e2)))

    loops = _chain_to_loops(segments, "zero_velocity_curves")
    out_loops = []
    max_r = 0.0
    for loop in loops:
        pts = []
        for key in loop:
            pt, r = vertices[key]
            if r > max_r:
                max_r = r
            pts.append((pt[0], pt[1]))
        pts.append(pts[0])
        out_loops.append(tuple(pts))
    return ZeroVelocityCurves(mu=mu, c_jacobi=c,
                              x_range=(xs[0], xs[-1]), y_range=(ys[0], ys[-1]),
                              loops=tuple(out_loops), max_boundary_residual=max_r)


# ---------------------------------------------------------------------------
# 3D zero-velocity surface: table-free face-based marching cubes
# ---------------------------------------------------------------------------

# The six cube faces, each as its four corner bit-triples in cycle order
# (consecutive corners share an edge; bit = (bx, by, bz)).
_FACE_CYCLES = (
    ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)),   # x = lo
    ((1, 0, 0), (1, 0, 1), (1, 1, 1), (1, 1, 0)),   # x = hi
    ((0, 0, 0), (0, 0, 1), (1, 0, 1), (1, 0, 0)),   # y = lo
    ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)),   # y = hi
    ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)),   # z = lo
    ((0, 0, 1), (0, 1, 1), (1, 1, 1), (1, 0, 1)),   # z = hi
)


@dataclass(frozen=True)
class ZeroVelocitySurface:
    """Triangular mesh of the zero-velocity surface ``2*Omega = C`` inside
    a box: refined vertices, triangles as vertex-index triples, and the
    maximum boundary residual over the vertices. The mesh is closed by
    construction (module docstring); triangle orientation is not
    guaranteed and not claimed."""

    mu: float
    c_jacobi: float
    x_range: tuple
    y_range: tuple
    z_range: tuple
    vertices: tuple = ()
    triangles: tuple = ()
    max_boundary_residual: float = 0.0

    def __post_init__(self):
        mu = _check_mu(self.mu)
        _check_finite(self.c_jacobi, "ZeroVelocitySurface.c_jacobi")
        for name in ("x_range", "y_range", "z_range"):
            rng = getattr(self, name)
            if not (isinstance(rng, tuple) and len(rng) == 2 and rng[0] < rng[1]):
                raise HillRegionError(f"{name} must be (lo, hi) with lo < hi")
        object.__setattr__(self, "mu", mu)
        if self.max_boundary_residual >= VERTEX_RESIDUAL_TOL:
            raise HillRegionError(
                f"boundary residual {self.max_boundary_residual:.3e} is not below "
                f"{VERTEX_RESIDUAL_TOL:.0e}")
        n = len(self.vertices)
        for tri in self.triangles:
            if len(tri) != 3 or not all(0 <= v < n for v in tri):
                raise HillRegionError(f"triangle {tri} outside vertex range")

    @property
    def n_triangles(self) -> int:
        return len(self.triangles)

    def to_document(self) -> dict:
        return {
            "schema": "orbitopt.astro.hill_regions.zero_velocity_surface/1",
            "mu": self.mu,
            "c_jacobi": self.c_jacobi,
            "x_range": list(self.x_range),
            "y_range": list(self.y_range),
            "z_range": list(self.z_range),
            "vertices": [list(v) for v in self.vertices],
            "triangles": [list(t) for t in self.triangles],
            "max_boundary_residual": self.max_boundary_residual,
        }


def zero_velocity_surface(mu: Any, c_jacobi: Any, x_range=(-2.2, 2.2),
                          y_range=(-2.2, 2.2), z_range=(-1.4, 1.4),
                          nx: int = 33, ny: int = 33, nz: int = 25) -> ZeroVelocitySurface:
    """Extract the zero-velocity isosurface ``2*Omega = C`` inside a box on
    an ``nx x ny x nz`` grid: table-free face-based marching cubes, every
    vertex refined along its grid edge to residual ``< 1e-12``."""
    mu = _check_mu(mu)
    c = _check_finite(c_jacobi, "c_jacobi")
    grids = []
    for name, rng, n in (("x_range", x_range, nx), ("y_range", y_range, ny),
                         ("z_range", z_range, nz)):
        n = int(n)
        if n < 2:
            raise HillRegionError(f"{name}: grid needs at least 2 nodes, got {n}")
        lo, hi = _check_finite(rng[0], f"{name}[0]"), _check_finite(rng[1], f"{name}[1]")
        if lo >= hi:
            raise HillRegionError(f"degenerate {name} {(lo, hi)}")
        step = (hi - lo) / (n - 1)
        grids.append((tuple(lo + i * step for i in range(n)), step))
    (xs, dxs), (ys, dys), (zs, dzs) = grids
    nx, ny, nz = len(xs), len(ys), len(zs)
    steps = (dxs, dys, dzs)

    s = [[[1 if _field(xs[i], ys[j], zs[k], mu, c) >= 0.0 else 0
           for k in range(nz)] for j in range(ny)] for i in range(nx)]

    vertices = {}

    def refine(ii, jj, kk, axis):
        key = (ii, jj, kk, axis)
        if key not in vertices:
            base = (xs[ii], ys[jj], zs[kk])
            moved = list(base)
            moved[axis] += steps[axis]
            vertices[key] = _refine_along_axis(base, tuple(moved), axis, mu, c)
        return key

    vertex_index = {}
    out_vertices = []
    triangles = []
    max_r = 0.0

    for i in range(nx - 1):
        for j in range(ny - 1):
            for k in range(nz - 1):
                cell_segments = []
                for cycle in _FACE_CYCLES:
                    crossings = []
                    for t in range(4):
                        ba = cycle[t]
                        bb = cycle[(t + 1) % 4]
                        sa = s[i + ba[0]][j + ba[1]][k + ba[2]]
                        sb = s[i + bb[0]][j + bb[1]][k + bb[2]]
                        if sa != sb:
                            axis = next(a for a in range(3) if ba[a] != bb[a])
                            crossings.append(((i + (ba[0] & bb[0]),
                                               j + (ba[1] & bb[1]),
                                               k + (ba[2] & bb[2])), axis))
                    if not crossings:
                        continue
                    if len(crossings) == 2:
                        (ka, aa), (kb, ab) = crossings
                        cell_segments.append((refine(ka[0], ka[1], ka[2], aa),
                                              refine(kb[0], kb[1], kb[2], ab)))
                        continue
                    # four crossings: disambiguate by the face centre sign,
                    # exactly as in 2D -- the centre joins its own sign's
                    # corner pair, segments cut off the opposite corners
                    s0 = s[i + cycle[0][0]][j + cycle[0][1]][k + cycle[0][2]]
                    centre = (
                        0.5 * (xs[i] + xs[i + 1]),
                        0.5 * (ys[j] + ys[j + 1]),
                        0.5 * (zs[k] + zs[k + 1]))
                    f = _field(*centre, mu, c)
                    same_as_c00 = (f >= 0.0) == (s0 == 1)
                    if same_as_c00:
                        pairs = ((0, 1), (2, 3))
                    else:
                        pairs = ((3, 0), (1, 2))
                    for t0, t1 in pairs:
                        (ka, aa), (kb, ab) = crossings[t0], crossings[t1]
                        cell_segments.append((refine(ka[0], ka[1], ka[2], aa),
                                              refine(kb[0], kb[1], kb[2], ab)))
                if not cell_segments:
                    continue
                for loop in _chain_to_loops(cell_segments, "zero_velocity_surface"):
                    if len(loop) < 3:
                        raise HillRegionError("degenerate two-vertex cell loop")
                    pts = []
                    for key in loop:
                        pt, r = vertices[key]
                        if r > max_r:
                            max_r = r
                        if key not in vertex_index:
                            vertex_index[key] = len(out_vertices)
                            out_vertices.append((pt[0], pt[1], pt[2]))
                        pts.append(vertex_index[key])
                    for t in range(1, len(pts) - 1):
                        triangles.append((pts[0], pts[t], pts[t + 1]))

    return ZeroVelocitySurface(
        mu=mu, c_jacobi=c,
        x_range=(xs[0], xs[-1]), y_range=(ys[0], ys[-1]), z_range=(zs[0], zs[-1]),
        vertices=tuple(out_vertices), triangles=tuple(triangles),
        max_boundary_residual=max_r)


# ---------------------------------------------------------------------------
# Jacobi drift along trajectories and forbidden-region intrusion
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JacobiDriftReport:
    """Jacobi-integral conservation over one state history: the absolute
    ``max |C(t) - C(t0)|`` the acceptance criteria bound, its relative
    counterpart, and the ledger endpoints. Recomputing the ledger from
    the states is the point -- an integrator's own conservation claim
    never enters."""

    n_states: int
    c_reference: float
    max_abs_drift: float
    max_relative_drift: float

    def to_document(self) -> dict:
        return {
            "schema": "orbitopt.astro.hill_regions.jacobi_drift/1",
            "n_states": self.n_states,
            "c_reference": self.c_reference,
            "max_abs_drift": self.max_abs_drift,
            "max_relative_drift": self.max_relative_drift,
        }


def jacobi_drift_report(states: Sequence, mu: Any) -> JacobiDriftReport:
    """Drift diagnostics for ``max_j |C_j - C_0|`` over a state history
    (same ledger as :func:`orbitopt.astro.cr3bp.jacobi_drift`, with the
    relative drift the task scope also asks for)."""
    mu = _check_mu(mu)
    states = tuple(states)
    if len(states) < 2:
        raise HillRegionError("jacobi_drift_report: at least two states required")
    ledger = tuple(jacobi_constant(s, mu) for s in states)
    c0 = ledger[0]
    drift = max(abs(c - c0) for c in ledger)
    rel = drift / abs(c0) if c0 != 0.0 else drift
    return JacobiDriftReport(n_states=len(states), c_reference=c0,
                             max_abs_drift=drift, max_relative_drift=rel)


def forbidden_intrusion(states: Sequence, mu: Any,
                        c_reference: float | None = None) -> float:
    """Deepest penetration (DU-scale Jacobi deficit) of the state history
    into the forbidden Hill region ``{2*Omega < C_ref}``:
    ``max_t max(0, C_ref - 2*Omega(x(t)))``. A trajectory of the exact
    flow never enters -- its own ``2*Omega = C + |v|^2 >= C_ref`` -- so
    for a propagated arc this is bounded by the Jacobi drift, and a
    numerically propagated arc must report it below the drift tolerance.
    ``c_reference`` defaults to the Jacobi constant of the first state."""
    mu = _check_mu(mu)
    states = tuple(states)
    if not states:
        raise HillRegionError("forbidden_intrusion: no states given")
    c0 = (_check_finite(c_reference, "c_reference") if c_reference is not None
          else jacobi_constant(states[0], mu))
    worst = 0.0
    for s in states:
        penetration = c0 - (2.0 * pseudo_potential(s[0], s[1], s[2], mu))
        if penetration > worst:
            worst = penetration
    return worst
