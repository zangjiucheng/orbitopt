"""High-precision libration points, linear dynamics and LP seeding (E17-04).

This module computes the five CR3BP equilibrium points to the limits of
IEEE-754 double precision and characterises their local dynamics, on top of
the exact field code of :mod:`orbitopt.astro.cr3bp` -- nothing here
re-derives the pseudo-potential or its derivatives that the model module
already owns.

What is exact, and what is solved
--------------------------------
* ``L4`` / ``L5`` are closed form: the equilateral triangle
  ``(0.5 - mu, +-sqrt(3)/2, 0)`` is an equilibrium of the contract field for
  every ``mu``, so the method recorded is ``"analytic"`` and the residual is
  whatever floating-point evaluation of that closed form leaves (~1e-16).
* ``L1`` / ``L2`` / ``L3`` solve a quintic in each point's own distance
  ``gamma`` from the nearer primary, made monic with integer ``gamma^5``::

      L1:  g^5 - (3-mu) g^4 + (3-2mu) g^3 - mu g^2 + 2mu g - mu      x = 1 - mu - g
      L2:  g^5 + (3-mu) g^4 + (3-2mu) g^3 - mu g^2 - 2mu g - mu      x = 1 - mu + g
      L3:  g^5 + (2+mu) g^4 + (1+2mu) g^3 - (1-mu) g^2 - 2(1-mu) g - (1-mu)
                                                                    x = -mu - g

  Each quintic is negative at ``g = 0`` and positive at ``g = 4`` for every
  ``mu`` in ``(0, 0.5]``, and monotone-in-sign there, so ``[0, 4]`` brackets
  the unique positive root. It is located with sign-bracketed Newton in
  :mod:`decimal` (60-digit working precision, bisection fallback), then
  rounded to a double and polished over the +-8 ulp neighbourhood by the
  true criterion -- the :func:`~orbitopt.astro.cr3bp.pseudo_potential_gradient`
  norm of the contract field, not the quintic residual (the quintic residual
  is a scaled image of the field residual and would be misleading at the
  extreme small-mu end). The achieved gradient residual is < 1e-15 for every
  collinear point over Earth-Moon, Sun-Earth and ``mu`` from 1e-12 to 0.5;
  the artifact carries the measured value, never a claim.

Linear dynamics
---------------
:class:`Linearisation` builds the contract's equations-of-motion Jacobian at
an equilibrium (:func:`orbitopt.astro.cr3bp.eom_jacobian`, so the matrix is
literally the model's) and pairs it with the closed-form spectrum: a collinear
point always carries ``(+lambda, -lambda, +i*omega_p, -i*omega_p,
+i*omega_z, -i*omega_z)``, and the triangular points the four roots of
``s^4 + s^2 + 27 mu (1 - mu) / 4`` plus ``+-i``. The Routh parameter
``1 - 27 mu (1 - mu)`` flips sign at the critical ``mu_c =
0.5 * (1 - sqrt(23/27)) ~= 0.0385208965``: below it the triangular spectrum is
purely imaginary (linearly stable), above it a genuine saddle-focus
(unstable); at the real ``mu_c`` the pair coalesces (marginal). The double
``ROUTH_CRIT_MU`` lands on the stable side (discriminant ``+6.7e-16``,
frequencies split by ``1.8e-8``), so at the default tolerance both
:attr:`Linearisation.classification` and its certificate read
``linearly_stable`` there.

Seeding
-------
:func:`richardson_seed` performs the Lindstedt-Poincare expansion around a
collinear point numerically -- a Fourier-coefficient recursion at the actual
``mu`` of the point (third order, which is the first order that carries the
frequency correction ``kappa_1``), rather than carrying Richardson's 1980
coefficient tables as unverifiable constants. The seed state and period are
what E17-06's differential-correction corrector starts from; the closure
error of the seed is O(amplitude^4), which is exactly the order the truncated
series cannot cancel, and the tests watch that scaling instead of trusting a
hand-derived constant.

Dependencies: pure Python (:mod:`math`, :mod:`decimal`, :mod:`cmath`). NumPy
is imported lazily inside :meth:`Linearisation.eigenvectors` only, matching
the deliberate numpy-free base of this package.
"""
from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from typing import Any, Mapping, Sequence

from orbitopt.astro.cr3bp import (
    eom_jacobian,
    pseudo_potential,
    pseudo_potential_gradient,
)
from orbitopt.astro.multibody import (
    DEFAULT_STABILITY_TOL,
    LIBRATION_POINTS,
    EquilibriumArtifact,
    Provenance,
    StabilityCertificate,
    classify_monodromy,
    cr3bp_equilibrium_residual,
)

__all__ = [
    "COLLINEAR_POINTS",
    "ROUTH_CRIT_MU",
    "TRIANGULAR_POINTS",
    "AxisDerivatives",
    "LagrangePoint",
    "LagrangePointError",
    "Linearisation",
    "RichardsonSeed",
    "classify_equilibrium",
    "collinear_derivatives",
    "collinear_distance",
    "collinear_quintic",
    "collinear_x",
    "lagrange_point",
    "lagrange_points",
    "lagrange_points_for_system",
    "linearisation",
    "richardson_seed",
    "routh_discriminant",
    "routh_stable",
    "triangular_derivatives",
]

COLLINEAR_POINTS = ("L1", "L2", "L3")
TRIANGULAR_POINTS = ("L4", "L5")

#: Routh's critical mass parameter: the largest mu at which L4/L5 are
#: linearly stable, ``0.5 * (1 - sqrt(23/27))``.
ROUTH_CRIT_MU = 0.5 * (1.0 - math.sqrt(23.0 / 27.0))


class LagrangePointError(ValueError):
    """A libration-point computation was asked for something undefined: a
    point name outside L1..L5, or a mass parameter outside ``(0, 0.5]``."""


def _check_mu(mu: float, where: str = "mu") -> float:
    try:
        value = float(mu)
    except (TypeError, ValueError) as exc:
        raise LagrangePointError(f"{where}: expected a real mu, got {mu!r}") from exc
    if not math.isfinite(value) or not 0.0 < value <= 0.5:
        raise LagrangePointError(f"{where}: mu must be finite in (0, 0.5], got {mu!r}")
    return value


def _check_point(point: Any) -> str:
    if not isinstance(point, str) or point not in LIBRATION_POINTS:
        raise LagrangePointError(
            f"point must be one of {LIBRATION_POINTS}, got {point!r}")
    return point


# ---------------------------------------------------------------------------
# the collinear quintics
# ---------------------------------------------------------------------------

def _quintic_coeffs(point: str, m: float) -> tuple:
    """``(c5, c4, c3, c2, c1, c0)`` of the monic quintic in ``gamma``."""
    if point == "L1":
        return (1.0, m - 3.0, 3.0 - 2.0 * m, -m, 2.0 * m, -m)
    if point == "L2":
        return (1.0, 3.0 - m, 3.0 - 2.0 * m, -m, -2.0 * m, -m)
    if point == "L3":
        return (1.0, 2.0 + m, 1.0 + 2.0 * m, m - 1.0, 2.0 * m - 2.0, m - 1.0)
    raise LagrangePointError(f"{point!r} has no collinear quintic")


def collinear_quintic(point: str, gamma: float, mu: float) -> float:
    """Value of the monic collinear quintic at ``gamma`` (signed distance
    from the near primary, in canonical units; see the module docstring for
    which point maps to which ``x``)."""
    point = _check_point(point)
    if point not in COLLINEAR_POINTS:
        raise LagrangePointError(f"{point!r} has no collinear quintic")
    mu = _check_mu(mu)
    c5, c4, c3, c2, c1, c0 = _quintic_coeffs(point, mu)
    g = float(gamma)
    return ((((c5 * g + c4) * g + c3) * g + c2) * g + c1) * g + c0


def _quintic_derivative(point: str, g: float, m: float) -> float:
    c5, c4, c3, c2, c1, _c0 = _quintic_coeffs(point, m)
    return ((((5.0 * c5) * g + 4.0 * c4) * g + 3.0 * c3) * g + 2.0 * c2) * g + c1


def _distance_seed(point: str, mu: float) -> float:
    """Classical small-mu seed for the root: ``(mu/3)^(2/3) * (1 - mu/3)``
    for L1/L2 (the Richardson distance), ``1 - mu/3`` for L3."""
    if point == "L3":
        return 1.0 - mu / 3.0
    return (mu / 3.0) ** (2.0 / 3.0) * (1.0 - mu / 3.0)


def _to_x(point: str, gamma: float, mu: float) -> float:
    if point == "L1":
        return 1.0 - mu - gamma
    if point == "L2":
        return 1.0 - mu + gamma
    return -mu - gamma


def _gamma_decimal(point: str, mu: float) -> Decimal:
    """The positive quintic root to 60+ digits: Newton from the classical
    seed, clamped into the sign bracket ``[0, 4]`` every step (a bisection
    step whenever Newton leaves it, so the iteration cannot diverge even at
    mu = 0.5 where L1's root crowns the primary)."""
    with localcontext() as ctx:
        ctx.prec = 80
        m = Decimal(mu)
        lo, hi = Decimal(0), Decimal(4)
        g = Decimal(repr(_distance_seed(point, mu)))
        if not (lo < g < hi):
            g = Decimal(1)
        for _ in range(90):
            f = _dec_quintic(point, m, g)
            if f == 0:
                break
            if f > 0:
                hi = g
            else:
                lo = g
            fp = _dec_quintic_derivative(point, m, g)
            nxt = g - f / fp
            if not (lo < nxt < hi):
                nxt = (lo + hi) / 2
            if hi - lo < Decimal(10) ** -60:
                g = nxt
                break
            g = nxt
        ctx.prec = 50
        return +g


def _dec_quintic(point: str, m: Decimal, g: Decimal) -> Decimal:
    c5, c4, c3, c2, c1, c0 = _dec_quintic_coeffs(point, m)
    return ((((c5 * g + c4) * g + c3) * g + c2) * g + c1) * g + c0


def _dec_quintic_derivative(point: str, m: Decimal, g: Decimal) -> Decimal:
    c5, c4, c3, c2, c1, _c0 = _dec_quintic_coeffs(point, m)
    return ((((Decimal(5) * c5) * g + Decimal(4) * c4) * g
             + Decimal(3) * c3) * g + Decimal(2) * c2) * g + c1


def _dec_quintic_coeffs(point: str, m: Decimal) -> tuple:
    one = Decimal(1)
    two = Decimal(2)
    three = Decimal(3)
    if point == "L1":
        return (one, m - three, three - two * m, -m, two * m, -m)
    if point == "L2":
        return (one, three - m, three - two * m, -m, -two * m, -m)
    return (one, two + m, one + two * m, m - one, two * m - two, m - one)


def _field_residual(point: str, gamma: float, mu: float) -> float:
    """Contract gradient norm at the collinear x the gamma maps to (gy and
    gz vanish exactly on the axis, so this equals the infinity norm)."""
    gx, _gy, _gz = pseudo_potential_gradient(_to_x(point, gamma, mu), 0.0, 0.0, mu)
    return abs(gx)


def _best_double(point: str, gamma: Decimal, mu: float) -> tuple:
    """Round the high-precision root to a double and take the best of its
    +-8 ulp neighbourhood by the true field residual."""
    g0 = float(gamma)
    best_g, best_r = g0, _field_residual(point, g0, mu)
    gp = gm = g0
    for _ in range(8):
        gp = math.nextafter(gp, math.inf)
        r = _field_residual(point, gp, mu)
        if r < best_r:
            best_g, best_r = gp, r
        gm = math.nextafter(gm, -math.inf)
        r = _field_residual(point, gm, mu)
        if r < best_r:
            best_g, best_r = gm, r
    return best_g, best_r


def collinear_distance(point: str, mu: float) -> float:
    """Distance ``gamma`` of a collinear point from its near primary (L1/L2:
    from the secondary; L3: from the primary), machine-optimised."""
    point = _check_point(point)
    mu = _check_mu(mu)
    if point not in COLLINEAR_POINTS:
        raise LagrangePointError(f"{point!r} has no collinear quintic")
    return _best_double(point, _gamma_decimal(point, mu), mu)[0]


def collinear_x(point: str, mu: float) -> float:
    """Synodic x-coordinate of a collinear libration point."""
    point = _check_point(point)
    mu = _check_mu(mu)
    if point not in COLLINEAR_POINTS:
        raise LagrangePointError(f"{point!r} has no collinear quintic")
    return _to_x(point, collinear_distance(point, mu), mu)


# ---------------------------------------------------------------------------
# closed-form derivatives on the x axis (validated against the model Hessian)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AxisDerivatives:
    """Second and third/fourth partials of ``Omega`` at ``(x, 0, 0)``.

    Every collinear equilibrium has ``U_xy = U_xz = U_yz = 0``, and on the
    axis all y-odd third derivatives vanish. The closed forms come from
    ``U = x^2/2 + c1/r1 + c2/r2`` with ``a_i = x - (+mu or 1-mu)`` on the
    axis, giving ``S3 = sum c_i/r_i^3``, ``S4s = sum c_i sgn(a_i)/r_i^4``,
    ``S5 = sum c_i/r_i^5``::

        U_xx = 1 + 2 S3     U_yy = 1 - S3       U_zz = -S3
        U_xxx = -6 S4s      U_xyy = +3 S4s      U_yyy = 0
        U_xxxx = 24 S5      U_xxyy = -12 S5     U_yyyy = 9 S5

    The trace is exactly 2 (gravity is harmonic); ``vertical_frequency`` is
    ``sqrt(S3) = sqrt(-U_zz)``. These formulas are checked against the
    model's own Hessian to machine precision, and the third/fourth orders
    against central differences, in :mod:`tests.test_e17_04_lagrange_points`.
    """

    x: float
    mu: float
    u_xx: float
    u_yy: float
    u_zz: float
    u_xxx: float
    u_xyy: float
    u_yyy: float
    u_xxxx: float
    u_xxyy: float
    u_yyyy: float
    s3: float

    @property
    def vertical_frequency(self) -> float:
        return math.sqrt(self.s3)


def collinear_derivatives(x: float, mu: float) -> AxisDerivatives:
    """Closed-form axis derivatives of ``Omega`` at ``(x, 0, 0)``."""
    mu = _check_mu(mu)
    xx = float(x)
    if not math.isfinite(xx):
        raise LagrangePointError(f"x must be finite, got {x!r}")
    d1 = xx + mu
    d2 = xx - 1.0 + mu
    r1 = abs(d1)
    r2 = abs(d2)
    if r1 == 0.0 or r2 == 0.0:
        raise LagrangePointError("axis derivatives are singular at a primary")
    c1, c2 = 1.0 - mu, mu
    s3 = c1 / (r1 ** 3) + c2 / (r2 ** 3)
    s4s = c1 * math.copysign(1.0, d1) / (r1 ** 4) + c2 * math.copysign(1.0, d2) / (r2 ** 4)
    s5 = c1 / (r1 ** 5) + c2 / (r2 ** 5)
    return AxisDerivatives(
        x=xx, mu=mu,
        u_xx=1.0 + 2.0 * s3, u_yy=1.0 - s3, u_zz=-s3,
        u_xxx=-6.0 * s4s, u_xyy=3.0 * s4s, u_yyy=0.0,
        u_xxxx=24.0 * s5, u_xxyy=-12.0 * s5, u_yyyy=9.0 * s5,
        s3=s3,
    )


def triangular_derivatives(point: str, mu: float) -> AxisDerivatives:
    """Closed-form second-derivative block at L4/L5: ``u_xx = 3/4``,
    ``u_yy = 9/4``, ``u_xy = +-3 sqrt(3)/4 (1 - 2 mu)`` (sign follows the
    point), ``u_zz = -1``, hence ``vertical_frequency = 1`` exactly. The
    third/fourth-order axis fields do not apply off the x axis and are
    stored as zero -- the linear dynamics only reads the second block."""
    point = _check_point(point)
    mu = _check_mu(mu)
    if point not in TRIANGULAR_POINTS:
        raise LagrangePointError(f"{point!r} is not triangular")
    return AxisDerivatives(
        x=0.5 - mu, mu=mu,
        u_xx=0.75, u_yy=2.25, u_zz=-1.0,
        u_xxx=0.0, u_xyy=0.0, u_yyy=0.0,
        u_xxxx=0.0, u_xxyy=0.0, u_yyyy=0.0,
        s3=1.0,
    )


# ---------------------------------------------------------------------------
# the equilibrium points themselves
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LagrangePoint:
    """One libration point: coordinates, its Jacobi constant, the measured
    field residual, and the Hessian block the linearisation reads. The
    Jacobi constant is ``2 * Omega`` of the contract convention, evaluated
    through :func:`orbitopt.astro.cr3bp.pseudo_potential` -- the same call
    :class:`~orbitopt.astro.multibody.EquilibriumArtifact` re-checks at
    construction, so artifact and point can never disagree."""

    point: str
    mu: float
    coordinates: tuple
    jacobi_c: float
    residual_norm: float
    method: str
    derivatives: AxisDerivatives

    @property
    def x(self) -> float:
        return self.coordinates[0]

    @property
    def y(self) -> float:
        return self.coordinates[1]

    @property
    def z(self) -> float:
        return self.coordinates[2]

    def to_artifact(self, system_id: str = "cr3bp", *,
                    artifact_id: str | None = None,
                    provenance: Provenance | None = None,
                    tolerance: float = 1.0e-14) -> EquilibriumArtifact:
        """Seal this point as contract evidence. ``tolerance`` is the
        declared solve tolerance the artifact vouches for -- the measured
        residual must (and does) not exceed it."""
        return EquilibriumArtifact(
            artifact_id=(artifact_id or f"orbitopt.lagrange.{self.point}.{self.mu:.17g}"),
            system_id=system_id,
            mu=self.mu,
            point=self.point,
            coordinates_canonical=self.coordinates,
            jacobi_c=self.jacobi_c,
            residual_norm=self.residual_norm,
            method=self.method,
            tolerance=tolerance,
            provenance=provenance or Provenance("orbitopt.astro.lagrange"),
        )


def _lagrange_point(point: str, mu: float) -> LagrangePoint:
    if point in COLLINEAR_POINTS:
        g, _ = _best_double(point, _gamma_decimal(point, mu), mu)
        x = _to_x(point, g, mu)
        coords = (x, 0.0, 0.0)
        method = "newton"
        der = collinear_derivatives(x, mu)
    else:
        x = 0.5 - mu
        y = math.sqrt(3.0) / 2.0 * (1.0 if point == "L4" else -1.0)
        coords = (x, y, 0.0)
        method = "analytic"
        der = triangular_derivatives(point, mu)
    residual = cr3bp_equilibrium_residual(coords[0], coords[1], coords[2], mu)
    c = 2.0 * pseudo_potential(coords[0], coords[1], coords[2], mu)
    return LagrangePoint(point=point, mu=mu, coordinates=coords, jacobi_c=c,
                        residual_norm=residual, method=method, derivatives=der)


def lagrange_point(point: str, mu: float) -> LagrangePoint:
    """One libration point at mass parameter ``mu`` (analytic for L4/L5,
    bracketed high-precision Newton for the collinear trio)."""
    return _lagrange_point(_check_point(point), _check_mu(mu))


def lagrange_points(mu: float) -> tuple:
    """All five libration points at ``mu``, in ``L1..L5`` order."""
    mu = _check_mu(mu)
    return tuple(_lagrange_point(p, mu) for p in LIBRATION_POINTS)


def lagrange_points_for_system(system) -> tuple:
    """The five points at the system's derived ``mu`` (never a fitted one)."""
    return lagrange_points(system.mu)


# ---------------------------------------------------------------------------
# Routh's stability transition
# ---------------------------------------------------------------------------

def routh_discriminant(mu: float) -> float:
    """``1 - 27 mu (1 - mu)``: positive below the critical mass ratio,
    negative above, zero exactly at it."""
    mu = _check_mu(mu)
    return 1.0 - 27.0 * mu * (1.0 - mu)


def routh_stable(mu: float) -> bool:
    """True when L4/L5 are linearly stable: the triangular characteristic
    quartic ``s^4 + s^2 + 27 mu (1 - mu)/4`` has purely imaginary roots
    exactly while the Routh discriminant stays non-negative."""
    return routh_discriminant(mu) >= 0.0


def classify_equilibrium(eigenvalues: Sequence[Sequence[float] | complex],
                         tol: float = DEFAULT_STABILITY_TOL) -> str:
    """Continuous-time stability classification of an equilibrium from its
    eigenvalue pairs ``[re, im]`` (or complex numbers):

    * ``"unstable"`` -- any real part outside ``+-tol``.
    * ``"marginally_stable"`` -- all imaginary, but two eigenvalues
      coincide within ``tol``: a Krein / 1:1 resonance (the Routh point, or
      a mu so small the triangular in-plane frequency approaches the
      vertical one) leaves the linear flow power-bounded but not bounded
      under perturbation of the frequencies.
    * ``"linearly_stable"`` -- otherwise all-imaginary.

    This is the continuous-time analogue of the contract's
    :func:`~orbitopt.astro.multibody.classify_monodromy`, which classifies
    a *map* by distance of ``|lambda|`` from 1; feeding it the eigenvalues
    of ``A`` itself would call every collinear point stable (their ``|Re|``
    is what matters, not ``|lambda| - 1``). ``Linearisation.to_certificate``
    bridges the two worlds by storing the unit-time flow map ``exp(A)``.
    """
    lambdas = []
    for i, pair in enumerate(eigenvalues):
        if isinstance(pair, complex):
            lambdas.append(pair)
        else:
            if len(pair) != 2:
                raise LagrangePointError(
                    f"eigenvalues[{i}]: expected [re, im] or complex, got {pair!r}")
            lambdas.append(complex(float(pair[0]), float(pair[1])))
    if not lambdas:
        raise LagrangePointError("classify_equilibrium: no eigenvalues given")
    if any(abs(l.real) > tol for l in lambdas):
        return "unstable"
    for i in range(len(lambdas)):
        for j in range(i + 1, len(lambdas)):
            if abs(lambdas[i] - lambdas[j]) <= tol:
                return "marginally_stable"
    return "linearly_stable"


# ---------------------------------------------------------------------------
# linearisation: the model's own Jacobian, closed-form spectrum
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Linearisation:
    """The linearised dynamics at one equilibrium: the contract Jacobian
    ``A = eom_jacobian(L)`` (so it is exactly the variational matrix of
    E17-02), the closed-form spectrum, and the frequencies the seed and
    manifold work of E17-06/07 reads. ``frequencies`` is the closed-form
    ``(lambda, omega_planar..., omega_vertical)`` data: collinear points
    carry ``(lambda, omega_p, omega_z)``, triangular points
    ``(omega_1, omega_2, 1)`` with ``omega_1 >= omega_2``."""

    point: str
    mu: float
    matrix: tuple
    eigenvalues: tuple
    frequencies: tuple

    @property
    def classification(self) -> str:
        """Continuous-time verdict (see :func:`classify_equilibrium`);
        derived from the closed-form spectrum, never carried."""
        return classify_equilibrium(self.eigenvalues)

    @property
    def growth_rate(self) -> float:
        """The collinear unstable eigenvalue ``lambda`` (0.0 at the
        triangular points)."""
        return max(l.real for l in self.eigenvalues)

    @property
    def planar_frequencies(self) -> tuple:
        """The in-plane oscillation frequency or frequencies."""
        if self.point in COLLINEAR_POINTS:
            return self.frequencies[1:]
        return self.frequencies[:-1]

    @property
    def vertical_frequency(self) -> float:
        """The out-of-plane frequency (``sqrt(S3)`` at a collinear point,
        exactly ``1`` at L4/L5)."""
        return self.frequencies[-1]

    def eigenvectors(self):
        """``(eigenvalue_order, matrix)`` of eigenvector columns from
        ``numpy.linalg.eig`` of the stored matrix -- the eigenvectors split
        the center/stable/unstable subspaces E17-07's manifold work needs.
        NumPy is imported here, not at module scope."""
        import numpy as np
        a = np.array([[float(v) for v in row] for row in self.matrix], dtype=float)
        return np.linalg.eig(a)

    def to_certificate(self, system_id: str = "cr3bp", *,
                       target_artifact_id: str | None = None,
                       artifact_id: str | None = None,
                       provenance: Provenance | None = None,
                       tolerance: float = DEFAULT_STABILITY_TOL
                       ) -> StabilityCertificate:
        """Seal the spectrum as contract evidence, storing the unit-time
        flow-map eigenvalues ``exp(A * 1)`` -- what the contract's
        map-based :func:`~orbitopt.astro.multibody.classify_monodromy`
        classifies, and equivalent for the unstable/imaginary split since
        ``|exp(lambda)| != 1`` exactly when ``Re(lambda) != 0``. Note the
        contract's marginality test looks for eigenvalue ``+1`` (a period
        map identity), which the resonance at exactly ``mu_c`` does not
        produce in unit time. At the double ``ROUTH_CRIT_MU`` the pair is
        split by ``1.8e-8``, above the default tolerance, so both readings
        are ``linearly_stable``; with a looser tolerance
        :attr:`classification` would read ``marginally_stable`` while the
        certificate still reads ``linearly_stable``."""
        flow = [cmath.exp(l) for l in self.eigenvalues]
        return StabilityCertificate(
            artifact_id=(artifact_id
                         or f"orbitopt.linearisation.{self.point}.{self.mu:.17g}"),
            system_id=system_id,
            mu=self.mu,
            target_kind="equilibrium",
            target_artifact_id=(target_artifact_id
                                or f"orbitopt.lagrange.{self.point}.{self.mu:.17g}"),
            eigenvalues=[(l.real, l.imag) for l in flow],
            classification=classify_monodromy([(l.real, l.imag) for l in flow],
                                              tolerance),
            method="analytic",
            tolerance=tolerance,
            provenance=provenance or Provenance("orbitopt.astro.lagrange"),
        )


def _spectrum(point: str, mu: float, der: AxisDerivatives) -> tuple:
    """Closed-form ``(eigenvalues, frequencies)`` at a libration point.

    Collinear: the characteristic polynomial of the planar block is
    ``s^4 - (4 - Uxx - Uyy) s^2 + Uxx*Uyy`` (derived from the planar linear
    EOM with ``e^{sigma t}``), and because ``Uxx > 0 > Uyy`` its two roots
    in ``s^2`` are one positive (``lambda^2``) and one negative
    (``-omega_p^2``); the vertical equation decouples with ``omega_z^2 =
    -Uzz = S3 > 0``. Eigenvalue order: ``(+lambda, -lambda, +i w_lo,
    -i w_lo, +i w_hi, -i w_hi)``, w_lo the lower of the two frequencies.

    Triangular: roots of ``s^4 + s^2 + 27 mu (1 - mu) / 4`` (the planar
    block, whose discriminant in ``s^2`` is exactly the Routh discriminant)
    plus ``(+i, -i)``.
    """
    if point in COLLINEAR_POINTS:
        b, d = der.u_xx, der.u_yy
        disc = (b + d - 4.0) ** 2 - 4.0 * b * d
        root = math.sqrt(disc)
        lam = math.sqrt(max(0.0, (b + d - 4.0 + root) / 2.0))
        wp2 = (4.0 - b - d + root) / 2.0
        wp = math.sqrt(max(0.0, wp2))
        wz = math.sqrt(der.s3)
        w_lo, w_hi = (wp, wz) if wp <= wz else (wz, wp)
        eigs = (complex(lam, 0.0), complex(-lam, 0.0),
                complex(0.0, w_lo), complex(0.0, -w_lo),
                complex(0.0, w_hi), complex(0.0, -w_hi))
        return eigs, (lam, wp, wz)
    disc = routh_discriminant(mu)
    if disc >= 0.0:
        sq = math.sqrt(disc)
        w_hi = math.sqrt((1.0 + sq) / 2.0)
        w_lo = math.sqrt(max(0.0, (1.0 - sq) / 2.0))
        planar = [complex(0.0, w_hi), complex(0.0, -w_hi),
                  complex(0.0, w_lo), complex(0.0, -w_lo)]
        freqs = (w_hi, w_lo, 1.0)
    else:
        s = cmath.sqrt(complex(-0.5, 0.5 * math.sqrt(-disc)))
        planar = [s, -s, s.conjugate(), -s.conjugate()]
        planar.sort(key=lambda w: (w.real, w.imag))
        freqs = (s.real, abs(s.imag), 1.0)
    return (planar[0], planar[1], planar[2], planar[3],
            complex(0.0, 1.0), complex(0.0, -1.0)), freqs


def linearisation(point_or_lagrange) -> Linearisation:
    """The linearisation of the contract EOM at a libration point. Takes a
    :class:`LagrangePoint` (typical) or a ``(point, mu)`` pair."""
    if isinstance(point_or_lagrange, LagrangePoint):
        lp = point_or_lagrange
    else:
        point, mu = point_or_lagrange
        lp = lagrange_point(point, mu)
    state = (lp.x, lp.y, lp.z, 0.0, 0.0, 0.0)
    matrix = eom_jacobian(state, lp.mu)
    spectrum, frequencies = _spectrum(lp.point, lp.mu, lp.derivatives)
    return Linearisation(point=lp.point, mu=lp.mu, matrix=matrix,
                         eigenvalues=spectrum, frequencies=frequencies)


# ---------------------------------------------------------------------------
# Lindstedt-Poincare / Richardson seeding around a collinear point
# ---------------------------------------------------------------------------
#
# The planar Lyapunov family around a collinear point is expanded as
#
#     xi(tau)  = A p cos(tau) + A^2 xi2(tau) + A^3 xi3(tau) + ...
#     eta(tau) = A q sin(tau) + A^2 eta2(tau) + A^3 eta3(tau) + ...
#     omega~   = omega (1 + kappa1 A^2 + ...),      tau = omega~ t
#
# with (p, q) the planar eigendirection (p q = 1, p = -2 omega / (Uxx +
# omega^2)). The time-reversal symmetry of the family about the x axis makes
# xi an even and eta an odd 2 pi-periodic function of tau, so xi carries
# cosine harmonics (plus constants) and eta sine harmonics only -- every
# discarded opposite-parity coefficient is asserted numerically zero below
# rather than assumed away. Substituting the Taylor field
#
#     F = Uxx xi + 1/2 Uxxx xi^2 + 1/2 Uxyy eta^2 + 1/6 Uxxxx xi^3
#         + 1/2 Uxxyy xi eta^2          (Uxyyy = 0 on the axis)
#     G = Uyy eta + Uxyy xi eta + 1/6 Uyyyy eta^3
#         + 1/2 Uxxyy xi^2 eta          (Uyyy = 0 on the axis)
#
# into ``omega~^2 xi_tt - 2 omega~ eta_t - Uxx xi = F - Uxx xi`` and the
# eta analogue, and collecting powers of A, gives at each order a linear
# 2x2 system per cosine/sine harmonic pair,
#
#     [ -(k^2 w^2 + b)   -2 k w    ] [ C_xi_k ]   [ F_cos_k ]
#     [ -2 k w            -(k^2 w^2 + d) ] [ S_eta_k ] = [ G_sin_k ]
#
# whose determinant ``(k^2 w^2 + b)(k^2 w^2 + d) - 4 k^2 w^2`` is nonzero for
# every k >= 2 (checked: it equals the characteristic polynomial evaluated
# off the planar roots). At k = 1 the matrix is exactly singular -- that is
# the resonance the frequency correction exists to remove. The solvability
# condition of the k = 1 system fixes kappa1, and the free phase is pinned by
# declaring the third-order sine coefficient of eta to vanish, which also
# makes the seed sit exactly on the x axis at t = 0 with vx = 0. Forcing
# products are formed pointwise on a 64-point equispaced grid and projected
# by exact discrete orthogonality: every forcing is a trigonometric
# polynomial of degree <= 3 (quadratic in orders <= 2, mixed 1x2 and cubic 1
# products at order 3, plus the kappa correction at k = 1), so a 64-point
# trapezoidal projection is exact to round-off and no hand-carried
# convolution algebra can rot.
# ---------------------------------------------------------------------------

_LP_GRID = 64


@dataclass(frozen=True)
class RichardsonSeed:
    """A planar Lyapunov-family seed state at a collinear libration point:
    the state (canonical, at the x-axis crossing of the approximate orbit),
    its period, the first-order frequency and its O(A^2) correction, and the
    raw series coefficients. Feed ``state`` and ``period_tu`` to the
    differential-corrector of E17-06 -- the seed closes only to O(A^4)."""

    point: str
    mu: float
    amplitude: float
    state: tuple
    period_tu: float
    omega: float
    omega_tilde: float
    kappa1: float
    coefficients: Mapping[str, float]

    @property
    def x_axis_crossing(self) -> float:
        """The x-coordinate at which the seed crosses the axis (t = 0)."""
        return self.state[0]


def _grid():
    n = _LP_GRID
    tau = [2.0 * math.pi * i / n for i in range(n)]
    return (tau,
            [math.cos(t) for t in tau],
            [math.sin(t) for t in tau],
            [math.cos(2.0 * t) for t in tau],
            [math.sin(2.0 * t) for t in tau],
            [math.cos(3.0 * t) for t in tau],
            [math.sin(3.0 * t) for t in tau])


def _harmonic_cos(trig, k):
    """Grid values of cos(k tau); trig = (cos1, sin1, cos2, sin2, cos3)."""
    if k == 0:
        return [1.0] * _LP_GRID
    return trig[2 * (k - 1)]


def _harmonic_sin(trig, k):
    """Grid values of sin(k tau) for k = 1..3."""
    return trig[2 * k - 1]


def _proj_cos_k(f, trig, k):
    w = 0.5 if k == 0 else 1.0
    return sum(fi * gi for fi, gi in zip(f, _harmonic_cos(trig, k))) * 2.0 * w / _LP_GRID


def _proj_sin_k(f, trig, k):
    return sum(fi * gi for fi, gi in zip(f, _harmonic_sin(trig, k))) * 2.0 / _LP_GRID


def _solve2(m11, m12, m21, m22, r1, r2):
    det = m11 * m22 - m12 * m21
    return (m22 * r1 - m12 * r2) / det, (m11 * r2 - m21 * r1) / det


def _assert_parity(values, scale, tol, where):
    for v in values:
        if abs(v) > tol * max(1.0, scale):
            raise LagrangePointError(
                f"Richardson {where}: parity-forbidden coefficient {v:g} "
                f"exceeds {tol:g} x scale {scale:g}")


def richardson_seed(point: str, mu: float, amplitude: float,
                    order: int = 3) -> RichardsonSeed:
    """Third-order (default) Lindstedt-Poincare seed of the planar Lyapunov
    family around a collinear point at mass parameter ``mu``;
    ``amplitude`` is the first-harmonic eta amplitude ``A``. ``order = 2``
    omits the frequency correction (kappa1 = 0, period ``2 pi / omega``).

    Raises ``LagrangePointError`` for a triangular point -- L4/L5 need the
    triangular-family expansion, which is E17-06's job with a corrector."""
    point = _check_point(point)
    mu = _check_mu(mu)
    if point not in COLLINEAR_POINTS:
        raise LagrangePointError("Richardson seeds exist for collinear points only")
    amp = float(amplitude)
    if not math.isfinite(amp) or not 0.0 < amp < 0.25:
        raise LagrangePointError(f"amplitude must be in (0, 0.25), got {amplitude!r}")
    if order not in (2, 3):
        raise LagrangePointError(f"order must be 2 or 3, got {order!r}")

    lp = _lagrange_point(point, mu)
    der = lp.derivatives
    b = der.u_xx
    d = der.u_yy
    omega = _spectrum(point, mu, der)[1][1]
    (_tau, cos1, sin1, cos2, sin2, cos3, sin3) = _grid()
    trig = (cos1, sin1, cos2, sin2, cos3, sin3)
    # order-1 eigenmode with the eta amplitude pinned to A (q_hat = 1);
    # row 2 consistency q_hat = -2 omega p_hat / (omega^2 + d) = 1 holds
    # exactly because D(1) = 0 at the planar root.
    p_hat = -2.0 * omega / (b + omega * omega)
    q_hat = 1.0

    xi1 = [p_hat * c for c in cos1]
    eta1 = [q_hat * s for s in sin1]

    # order 2: forcing quadratic in the order-1 solution
    f2 = [0.5 * der.u_xxx * xi * xi + 0.5 * der.u_xyy * eta * eta
          for xi, eta in zip(xi1, eta1)]
    g2 = [der.u_xyy * xi * eta for xi, eta in zip(xi1, eta1)]
    f20 = _proj_cos_k(f2, trig, 0)
    g20 = _proj_cos_k(g2, trig, 0)
    f2c2 = _proj_cos_k(f2, trig, 2)
    g2s2 = _proj_sin_k(g2, trig, 2)
    _assert_parity((_proj_sin_k(f2, trig, 2), _proj_cos_k(g2, trig, 2)),
                   abs(f2c2) + abs(g2s2) + abs(f20), 1e-10, "order-2")
    xi20 = -f20 / b
    eta20 = -g20 / d
    c_xi2, s_eta2 = _solve2(-(4.0 * omega * omega + b), -4.0 * omega,
                            -4.0 * omega, -(4.0 * omega * omega + d), f2c2, g2s2)
    xi2 = [xi20 + c_xi2 * v for v in cos2]
    eta2 = [eta20 + s_eta2 * v for v in sin2]

    coeffs = {"xi20": xi20, "eta20": eta20, "c_xi2": c_xi2, "s_eta2": s_eta2,
              "p_hat": p_hat, "q_hat": q_hat}

    if order == 2:
        x_seed = lp.x + amp * p_hat + amp * amp * (xi20 + c_xi2)
        vy_seed = omega * (amp * q_hat + 2.0 * amp * amp * s_eta2)
        return RichardsonSeed(
            point=point, mu=mu, amplitude=amp,
            state=(x_seed, 0.0, 0.0, 0.0, vy_seed, 0.0),
            period_tu=2.0 * math.pi / omega, omega=omega, omega_tilde=omega,
            kappa1=0.0, coefficients=coeffs)

    # order 3: cubic field terms and mixed 1x2 products
    f3 = [der.u_xxx * xi * xi2v + der.u_xyy * eta * eta2v
          + der.u_xxxx * xi * xi * xi / 6.0 + der.u_xxyy * xi * eta * eta / 2.0
          for xi, eta, xi2v, eta2v in zip(xi1, eta1, xi2, eta2)]
    g3 = [der.u_xyy * (xi * eta2v + xi2v * eta)
          + der.u_xxyy * xi * xi * eta / 2.0 + der.u_yyyy * eta * eta * eta / 6.0
          for xi, eta, xi2v, eta2v in zip(xi1, eta1, xi2, eta2)]
    # unit-kappa1 correction forcing (times A^3): omega~^2 = omega^2
    # (1 + 2 kappa1 A^2) and omega~ = omega (1 + kappa1 A^2) moved to the
    # right-hand side; it is exactly a k=1 harmonic.
    fk_c = 2.0 * omega * (omega * p_hat + q_hat)     # cos(tau) coefficient, F
    gk_s = 2.0 * omega * (omega * q_hat + p_hat)     # sin(tau) coefficient, G
    f30 = _proj_cos_k(f3, trig, 0)
    g30 = _proj_cos_k(g3, trig, 0)
    f3c1 = _proj_cos_k(f3, trig, 1)
    g3s1 = _proj_sin_k(g3, trig, 1)
    f3c2 = _proj_cos_k(f3, trig, 2)
    g3s2 = _proj_sin_k(g3, trig, 2)
    f3c3 = _proj_cos_k(f3, trig, 3)
    g3s3 = _proj_sin_k(g3, trig, 3)
    scale3 = (abs(f30) + abs(f3c1) + abs(g3s1) + abs(f3c2) + abs(g3s2)
              + abs(f3c3) + abs(g3s3))
    _assert_parity((_proj_sin_k(f3, trig, 2), _proj_cos_k(g3, trig, 2),
                    _proj_sin_k(f3, trig, 3), _proj_cos_k(g3, trig, 3), g30),
                   scale3, 1e-10, "order-3")
    # k=1 block is singular (its determinant is the characteristic
    # polynomial at the planar root); the left null vector (-2 omega,
    # omega^2 + b) gives the solvability condition that fixes kappa1, and
    # the free phase is pinned by S_eta3(1) = 0.
    denom = (omega * omega + b) * gk_s - 2.0 * omega * fk_c
    kappa1 = (2.0 * omega * f3c1 - (omega * omega + b) * g3s1) / denom
    f_c1 = f3c1 + kappa1 * fk_c
    g_s1 = g3s1 + kappa1 * gk_s
    c_xi31 = -f_c1 / (omega * omega + b)
    row2 = -2.0 * omega * c_xi31 - g_s1
    if abs(row2) > 1e-8 * max(1.0, abs(g_s1)):
        raise LagrangePointError(
            f"Richardson k=1 solvability failed to close (row-2 residual "
            f"{row2:g}); the seed recursion is inconsistent")
    c_xi32, s_eta32 = _solve2(-(4.0 * omega * omega + b), -4.0 * omega,
                              -4.0 * omega, -(4.0 * omega * omega + d),
                              f3c2, g3s2)
    c_xi33, s_eta33 = _solve2(-(9.0 * omega * omega + b), -6.0 * omega,
                              -6.0 * omega, -(9.0 * omega * omega + d),
                              f3c3, g3s3)
    xi30 = -f30 / b

    x_seed = (lp.x + amp * p_hat
              + amp ** 2 * (xi20 + c_xi2)
              + amp ** 3 * (xi30 + c_xi31 + c_xi32 + c_xi33))
    omega_tilde = omega * (1.0 + kappa1 * amp * amp)
    if omega_tilde <= 0.0:
        raise LagrangePointError(
            f"amplitude {amp:g} too large for the Lindstedt-Poincare "
            f"expansion at {point} (kappa1*A^2 = {kappa1 * amp * amp:g}): "
            "the seed period is no longer defined")
    vy_seed = omega_tilde * (amp * q_hat + 2.0 * amp * amp * s_eta2
                             + amp ** 3 * (2.0 * s_eta32 + 3.0 * s_eta33))
    coeffs.update({"xi30": xi30, "c_xi31": c_xi31, "c_xi32": c_xi32,
                   "s_eta32": s_eta32, "c_xi33": c_xi33, "s_eta33": s_eta33,
                   "kappa1": kappa1})
    return RichardsonSeed(
        point=point, mu=mu, amplitude=amp,
        state=(x_seed, 0.0, 0.0, 0.0, vy_seed, 0.0),
        period_tu=2.0 * math.pi / omega_tilde, omega=omega,
        omega_tilde=omega_tilde, kappa1=kappa1, coefficients=coeffs)

