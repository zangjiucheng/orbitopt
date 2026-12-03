"""Spherical-harmonic gravity: EGM2008-class models, GCRS to body-fixed.

:class:`SphericalHarmonicGravityModel` turns a :class:`GravityField`
(see :mod:`.coefficients`) into a contract-conforming force model:

* acceleration from the fully normalized harmonic expansion, evaluated
  with the upward recursions of :mod:`.legendre` -- every quantity is
  O(1) up to the poles, no ``1/sin(phi)`` form appears anywhere, and the
  theta-derivative of each basis function comes from the two-term ladder
  identity instead of a differentiated recursion (that is what keeps the
  near-polar evaluation accurate);
* the position is rotated GCRS -> body-fixed by the body's prime meridian
  (IAU-82 linear GMST for Earth -- the same formula as
  :func:`orbitopt.launch_windows.gmst_deg`), the acceleration is rotated
  back, and the Jacobian transforms as ``R3(g)^T J_body R3(g)``;
* analytical partials: the acceleration pipeline itself is differentiated
  by forward-mode dual numbers, so the Jacobian cannot drift from the
  acceleration -- and the linearization of a pole-safe pipeline is
  pole-safe. On the rotation axis (radius 0) the horizontal directions
  are undefined; the pipeline nudges x by 1 mm there, a <1e-9 relative
  change of the acceleration for any orbital radius.

Prime meridian per body: Earth uses the linear GMST of
:mod:`orbitopt.launch_windows`; Moon and Mars use the IAU mean figure
rotation (constant rate, no libration or polar motion) -- declared in the
metadata accuracy line, which is why the lunar and Martian fields are
pluggable catalogue loads, not registry built-ins.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from ..contract import ForceModelMetadata
from ..errors import ContractRegistrationError
from ..validity import ValidityDomain
from ...data_provenance import DataSource
from .coefficients import GravityField, load_catalog_field
from .legendre import alf_table

#: IAU-82 linear GMST constants -- identical to orbitopt.launch_windows,
#: and a test binds the two implementations together.
_GMST0_DEG = 280.46061837
_GMST_RATE_DEG_DAY = 360.98564736629
#: IAU mean figure rotations (meridian [deg] and rate [deg/day] at J2000):
#: the Moon is synchronous, so its meridian follows its mean longitude.
_MOON_MERIDIAN0_DEG, _MOON_RATE_DEG_DAY = 214.23 + 180.0, 13.17639648
_MARS_W0_DEG, _MARS_RATE_DEG_DAY = 176.662, 350.89198226

GCRS = "GCRS"  # the one inertial frame this model speaks, per .frames.INERTIAL_FRAMES

_ZERO_J = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def prime_meridian_rad(body: str, t_mjd2000: float) -> float:
    """Angle of the body-fixed x axis from the GCRS x axis [rad].

    Earth: IAU-82 linear GMST (identical to
    :func:`orbitopt.launch_windows.gmst_deg`); Moon/Mars: IAU mean figure
    rotation at constant rate. Precession/nutation -- and lunar libration
    -- are deliberately not modelled, consistent with the package's
    GCRS ~ mean-of-date convention (see :mod:`orbitopt.launch_windows`).
    """
    d = float(t_mjd2000) - 0.5
    if body == "earth":
        g_deg = (_GMST0_DEG + _GMST_RATE_DEG_DAY * d) % 360.0
    elif body == "moon":
        g_deg = (_MOON_MERIDIAN0_DEG + _MOON_RATE_DEG_DAY * d) % 360.0
    elif body == "mars":
        g_deg = (_MARS_W0_DEG + _MARS_RATE_DEG_DAY * d) % 360.0
    else:
        raise ContractRegistrationError(f"no prime meridian model for body {body!r}")
    return math.radians(g_deg)


class _Dual:
    """Forward-mode dual number with three tangent directions (one per
    input axis), so one pass through the acceleration pipeline yields a
    full Jacobian column."""

    __slots__ = ("v", "g")

    def __init__(self, value: float, grads: tuple):
        self.v = value
        self.g = grads

    def __add__(self, other):
        if isinstance(other, _Dual):
            return _Dual(self.v + other.v, tuple(a + b for a, b in zip(self.g, other.g)))
        return _Dual(self.v + other, self.g)

    __radd__ = __add__

    def __sub__(self, other):
        if isinstance(other, _Dual):
            return _Dual(self.v - other.v, tuple(a - b for a, b in zip(self.g, other.g)))
        return _Dual(self.v - other, self.g)

    def __rsub__(self, other):
        return _Dual(other - self.v, tuple(-b for b in self.g))

    def __neg__(self):
        return _Dual(-self.v, tuple(-b for b in self.g))

    def __mul__(self, other):
        if isinstance(other, _Dual):
            return _Dual(self.v * other.v,
                         tuple(a * other.v + self.v * b for a, b in zip(self.g, other.g)))
        return _Dual(self.v * other, tuple(a * other for a in self.g))

    __rmul__ = __mul__

    def __truediv__(self, other):
        if isinstance(other, _Dual):
            inv = 1.0 / other.v
            return _Dual(self.v * inv,
                         tuple((a - self.v * b * inv) * inv for a, b in zip(self.g, other.g)))
        inv = 1.0 / other
        return _Dual(self.v * inv, tuple(a * inv for a in self.g))

    def __rtruediv__(self, other):
        return _Dual(other, tuple(0.0 for _ in self.g)) / self


def _sqrt(x):
    if isinstance(x, _Dual):
        r = math.sqrt(x.v)
        return _Dual(r, tuple(0.5 * t / r for t in x.g))
    return math.sqrt(x)


def _cos(x):
    if isinstance(x, _Dual):
        return _Dual(math.cos(x.v), tuple(-math.sin(x.v) * t for t in x.g))
    return math.cos(x)


def _sin(x):
    if isinstance(x, _Dual):
        return _Dual(math.sin(x.v), tuple(math.cos(x.v) * t for t in x.g))
    return math.sin(x)


def _atan2(y, x):
    if isinstance(y, _Dual) or isinstance(x, _Dual):
        vy = y.v if isinstance(y, _Dual) else float(y)
        vx = x.v if isinstance(x, _Dual) else float(x)
        gy = y.g if isinstance(y, _Dual) else (0.0, 0.0, 0.0)
        gx = x.g if isinstance(x, _Dual) else (0.0, 0.0, 0.0)
        s = vx * vx + vy * vy
        return _Dual(math.atan2(vy, vx), tuple((vx * a - vy * b) / s for a, b in zip(gy, gx)))
    return math.atan2(y, x)


def _to_dual(x, value: float):
    """``x`` as a ``_Dual`` carrying the tangents it already has (or none)."""
    return x if isinstance(x, _Dual) else _Dual(float(x), (0.0, 0.0, 0.0))


@dataclass(frozen=True)
class SphericalHarmonicGravityModel:
    """A force model around one :class:`GravityField`, truncated to degree
    ``n_max`` and order ``m_max``, stated in the GCRS.

    The contract theta is ``{"field": <catalogue id>, "n_max": n, "m_max":
    m}``: a registered model is reconfigured by NAME, never by shipping
    coefficient arrays through a config file -- a stale or hand-tuned
    coefficient table must fail the catalogue's digest, not silently
    change an orbit. A model built from :func:`~.coefficients.load_gfc`
    (``field_id=None``) reports ``parameters()["field"] = None``, refuses
    catalogue swaps, and stays tunable in ``n_max`` / ``m_max``.
    """

    field: GravityField
    n_max: int = -1
    m_max: int = -1
    field_id: str | None = None
    model_id: str = ""

    def __post_init__(self):
        if not isinstance(self.field, GravityField):
            raise ContractRegistrationError(
                "SphericalHarmonicGravityModel.field must be a GravityField -- load one with "
                "orbitopt.environment.gravity.load_catalog_field / load_gfc")
        if self.n_max is not None and self.n_max >= 0 and self.n_max > self.field.n_max:
            raise ContractRegistrationError(
                f"{self.field.name}: cannot model degree {self.n_max} of a field truncated at "
                f"{self.field.n_max}")
        n_max = self.field.n_max if self.n_max in (-1, None) else int(self.n_max)
        m_max = n_max if self.m_max in (-1, None) else int(self.m_max)
        if n_max < 0 or m_max < 0:
            raise ContractRegistrationError("spherical-harmonic gravity: n_max and m_max must be >= 0")
        m_max = min(m_max, n_max)
        if n_max != self.field.n_max or m_max != self.field.n_max:
            object.__setattr__(self, "field", self.field.truncated(n_max, m_max))
        model_id = self.model_id or f"{self.field.body}-gravity-{self.field.name.lower()}-{n_max}"
        object.__setattr__(self, "n_max", n_max)
        object.__setattr__(self, "m_max", m_max)
        object.__setattr__(self, "model_id", model_id)
        terms = []
        for n in range(0, n_max + 1):
            row = tuple((m, self.field.c_nm[n][m], self.field.s_nm[n][m])
                        for m in range(0, min(n, m_max) + 1)
                        if self.field.c_nm[n][m] != 0.0 or self.field.s_nm[n][m] != 0.0 or n == 0)
            terms.append(row)
        object.__setattr__(self, "_terms", tuple(terms))

    @property
    def metadata(self) -> ForceModelMetadata:
        meridian = {"earth": "IAU-82 linear GMST (identical to orbitopt.launch_windows.gmst_deg)",
                    "moon": "IAU mean synchronous rotation (libration ignored)",
                    "mars": "IAU mean figure rotation (linear)"}[self.field.body]
        polar = (" The horizontal Jacobian components lose digits as 1/cos(lat) for "
                 "|lat| > ~89.99 deg; the axis itself is nudged by 1 mm (<1e-9 relative "
                 "acceleration change), never a singularity.")
        return ForceModelMetadata(
            model_id=self.model_id, frame=GCRS,
            validity=ValidityDomain(100.0e3, None, None, None, "error",
                                    "below ~100 km a truncated geopotential is meaningless; above, "
                                    "the field is valid through GEO and beyond, limited only by its "
                                    "truncation degree." + polar),
            fidelity="high-fidelity",
            accuracy=f"complete to degree/order ({self.n_max}, {self.m_max}) of {self.field.name}; "
                     f"error below the truncated tail, O(1e-9) m/s^2 at LEO for n >= 20; prime "
                     f"meridian: {meridian}",
            reference=(f"{self.field.citation} | normalization: ICGEM fully_normalized; recursion: "
                       "Holmes & Featherstone (1991), J. Geodesy 65:219-225; gradient: normalized "
                       "spherical-harmonic gradient per Montenbruck & Gill, Satellite Orbit, "
                       "revised ed., sec. 3.5"),
            provenance=(
                DataSource(item="gm_m3_s2", provenance="official", source=self.field.source,
                           accuracy="as published", as_of=self.field.retrieved_utc),
                DataSource(item="reference_radius_m", provenance="official", source=self.field.source,
                           accuracy="as published", as_of=self.field.retrieved_utc),
                DataSource(item="normalized_coefficients", provenance="official",
                           source=self.field.source, accuracy="as published",
                           as_of=self.field.retrieved_utc)),
            supports_partials=True,
            summary=f"{self.field.name} spherical harmonic gravity, d/o {self.n_max}/{self.m_max}")

    def parameters(self) -> dict:
        return {"field": self.field_id, "n_max": self.n_max, "m_max": self.m_max}

    def with_parameters(self, theta: Mapping) -> "SphericalHarmonicGravityModel":
        unknown = set(theta) - {"field", "n_max", "m_max"}
        if unknown:
            raise ContractRegistrationError(
                f"{self.model_id}: unknown theta keys {sorted(unknown)} (allowed: field, n_max, m_max)")
        field_id = theta.get("field", self.field_id)
        n_max = int(theta.get("n_max", self.n_max))
        m_max = int(theta.get("m_max", self.m_max))
        if "field" in theta and theta["field"] is not None and self.field_id is None:
            raise ContractRegistrationError(
                f"{self.model_id}: built from a file, not the catalogue -- only n_max/m_max are "
                "tunable on file-loaded models")
        if field_id is None or field_id == self.field_id:
            field = self.field
        else:
            field = load_catalog_field(str(field_id))
        if field.body != self.field.body:
            raise ContractRegistrationError(
                f"{self.model_id}: theta field {field_id!r} is a {field.body!r} field, this model "
                f"is stated for {self.field.body!r}")
        return SphericalHarmonicGravityModel(field=field, n_max=n_max, m_max=m_max,
                                             field_id=field_id, model_id=self.model_id)

    # -- evaluation ---------------------------------------------------------

    def _meridian_rad(self, t_mjd2000: float) -> float:
        return prime_meridian_rad(self.field.body, t_mjd2000)

    def acceleration(self, sample) -> tuple:
        g = self._meridian_rad(sample.t_mjd2000)
        cg, sg = math.cos(g), math.sin(g)
        x, y, z = sample.r_m
        _, ax, ay, az = self._field(cg * x + sg * y, -sg * x + cg * y, z)
        return (cg * ax - sg * ay, sg * ax + cg * ay, az)

    def potential(self, sample) -> float:
        """The field's potential U [m^2/s^2] at the sample position --
        energy-conservation and cross-check support, not contract-scope."""
        g = self._meridian_rad(sample.t_mjd2000)
        cg, sg = math.cos(g), math.sin(g)
        x, y, z = sample.r_m
        u, _, _, _ = self._field(cg * x + sg * y, -sg * x + cg * y, z)
        return u

    def partials(self, sample) -> tuple:
        """Analytical ``(J_r, J_v)``: ``J_v`` identically zero, ``J_r`` the
        forward-mode exact Jacobian of ``acceleration`` in GCRS with
        ``J_r[i][j] = d a_i / d x_j``."""
        g = self._meridian_rad(sample.t_mjd2000)
        cg, sg = math.cos(g), math.sin(g)
        x, y, z = sample.r_m
        ex = _Dual(x, (1.0, 0.0, 0.0))
        ey = _Dual(y, (0.0, 1.0, 0.0))
        ez = _Dual(z, (0.0, 0.0, 1.0))
        bx = ex * cg + ey * sg
        by = ex * (-sg) + ey * cg
        _, ax, ay, az = self._field(bx, by, ez)
        # ax.g is the gradient of body-frame a_x wrt the input, so rows are
        # mixed across outputs (ax with ay) exactly as acceleration() mixes them
        gx, gy, gz = ax.g, ay.g, az.g
        j_r = ((cg * gx[j] - sg * gy[j] for j in range(3)),
               (sg * gx[j] + cg * gy[j] for j in range(3)), gz)
        return tuple(row if isinstance(row, tuple) else tuple(row) for row in j_r), _ZERO_J

    def _field(self, x, y, z):
        """``(U, ax, ay, az)`` from body-frame coordinates, U in m^2/s^2.

        The same code path serves floats (acceleration, potential) and
        duals (partials): every operation routes through the module
        helpers, so the Jacobian is the derivative of the acceleration
        itself, not of a re-derived formula.
        """
        if isinstance(x, _Dual) and x.v == 0.0 and isinstance(y, _Dual) and y.v == 0.0 \
                or (not isinstance(x, _Dual) and x == 0.0 and y == 0.0):
            x = _to_dual(x, 0.0)
            x = _Dual(x.v + 1.0e-3, x.g)  # axis: nudge off the coordinate singularity
        gm, radius = self.field.gm_m3_s2, self.field.radius_m
        r = _sqrt(x * x + y * y + z * z)
        rho = _sqrt(x * x + y * y)
        lam = _atan2(y, x)
        p, dp = alf_table(self.n_max, rho / r, z / r)  # colatitude: sin = rho/r, cos = z/r
        cl, sl = _cos(lam), _sin(lam)
        cm = [1.0]
        sm = [0.0]
        for _ in range(1, self.m_max + 1):
            cm.append(cm[-1] * cl - sm[-1] * sl)
            sm.append(sm[-1] * cl + cm[-2] * sl)
        q = radius / r
        qpow = 1.0
        u_sum = 0.0
        ur_sum = 0.0
        uphi_sum = 0.0
        ulam_sum = 0.0
        for n in range(0, self.n_max + 1):
            for m, cbar, sbar in self._terms[n]:
                cs = cbar * cm[m] + sbar * sm[m]
                term = cs * p[n][m]
                u_sum += qpow * term
                ur_sum += (n + 1) * qpow * term
                uphi_sum += qpow * (cs * (-dp[n][m]))
                if m:
                    ulam_sum += qpow * m * (sbar * cm[m] - cbar * sm[m]) * p[n][m]
            qpow *= q
        inv_r = 1.0 / r
        u0 = gm * inv_r * u_sum
        ur = -gm * inv_r * inv_r * ur_sum
        uphi = gm * inv_r * uphi_sum
        ulam = gm * inv_r * ulam_sum
        # gravity = +grad U with U = +GM/r + harmonics (geodesy convention)
        rho2 = rho * rho
        ax = ur * (x * inv_r) - uphi * (z * x / (rho * r * r)) - ulam * (y / rho2)
        ay = ur * (y * inv_r) - uphi * (z * y / (rho * r * r)) + ulam * (x / rho2)
        az = ur * (z * inv_r) + uphi * (rho / (r * r))
        return u0, ax, ay, az
