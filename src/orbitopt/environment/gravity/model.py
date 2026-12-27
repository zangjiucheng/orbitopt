"""Spherical-harmonic gravity: EGM2008-class models, GCRS to body-fixed.

:class:`SphericalHarmonicGravityModel` turns a :class:`GravityField`
(see :mod:`.coefficients`) into a contract-conforming force model:

* acceleration from the fully normalized harmonic expansion, evaluated
  with the upward recursions of :mod:`.legendre` -- every quantity is
  O(1) up to the poles, no ``1/sin(phi)`` form appears anywhere, and the
  theta-derivative of each basis function comes from the two-term ladder
  identity instead of a differentiated recursion (that is what keeps the
  near-polar evaluation accurate);
* the position is rotated GCRS -> body-fixed by the body's orientation
  matrix ``M`` (:func:`body_fixed_rotation`), the acceleration is rotated
  back, and the Jacobian transforms as ``M^T J_body M``;
* analytical partials: the acceleration pipeline itself is differentiated
  by forward-mode dual numbers, so the Jacobian cannot drift from the
  acceleration -- and the linearization of a pole-safe pipeline is
  pole-safe. On the rotation axis (radius 0) the horizontal directions
  are undefined; the pipeline nudges x by 1 mm there, a <1e-9 relative
  change of the acceleration for any orbital radius.

Orientation per body: Earth is precessed from J2000 to the mean equator and
equinox of date (IAU 1976, Lieske et al. 1977) and then rotated by the linear
GMST of :mod:`orbitopt.launch.launch_windows`, which is measured from that equinox;
nutation (pole <= 9.2") and polar motion (<= 0.5") are not modelled. Without
the precession the pole would drift 20" a year from J2000 -- ~1e-4 m/s^2 of
misdirected J2 at LEO by 2026. Moon and Mars use the
IAU WGCCRE 2009 pole and prime meridian (Archinal et al. 2011, the values of
NAIF's pck00010), ``M = R3(W) R1(90 deg - dec0) R3(90 deg + ra0)`` -- their
poles sit 24 deg (Moon) and 37 deg (Mars) from the GCRS z axis, so a
z-axis rotation is not an approximation for them. The lunar field is
evaluated in the IAU mean-Earth/polar-axis frame, which differs from the
principal-axis frame of a GRAIL-class field by ~0.03 deg (~0.8 km at the
surface) -- declared in the metadata accuracy line, which is why the lunar
and Martian fields are pluggable catalogue loads, not registry built-ins.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from ..contract import ForceModelMetadata
from ..errors import ContractRegistrationError
from ..validity import ValidityDomain
from ...data_provenance import DataSource
from ...timescales import SECONDS_PER_DAY, utc_mjd2000_to_tdb_seconds
from .coefficients import GravityField, load_catalog_field
from .legendre import alf_table

#: IAU-82 linear GMST constants -- identical to orbitopt.launch.launch_windows,
#: and a test binds the two implementations together.
_GMST0_DEG = 280.46061837
_GMST_RATE_DEG_DAY = 360.98564736629
#: IAU WGCCRE 2009 Moon orientation (Archinal et al. 2011, Celest. Mech. Dyn.
#: Astr. 109:101, Table 2; NAIF pck00010 BODY301_*): pole right ascension and
#: declination [deg] and prime meridian [deg] as (constant, rate) pairs -- per
#: Julian century for the pole, per day for W, plus W's -1.4e-12 deg/day^2 --
#: and the periodic terms in the arguments E1..E13 [deg, deg/day].
_MOON_POLE_RA = (269.9949, 0.0031)
_MOON_POLE_DEC = (66.5392, 0.0130)
_MOON_W = (38.3213, 13.17635815, -1.4e-12)
_MOON_E = ((125.045, -0.0529921), (250.089, -0.1059842), (260.008, 13.0120009),
           (176.625, 13.3407154), (357.529, 0.9856003), (311.589, 26.4057084),
           (134.963, 13.0649930), (276.617, 0.3287146), (34.226, 1.7484877),
           (15.134, -0.1589763), (119.743, 0.0036096), (239.961, 0.1643573),
           (25.053, 12.9590088))
_MOON_RA_SIN = (-3.8787, -0.1204, 0.0700, -0.0172, 0.0, 0.0072, 0.0, 0.0, 0.0, -0.0052, 0.0,
                0.0, 0.0043)
_MOON_DEC_COS = (1.5419, 0.0239, -0.0278, 0.0068, 0.0, -0.0029, 0.0009, 0.0, 0.0, 0.0008, 0.0,
                 0.0, -0.0009)
_MOON_W_SIN = (3.5610, 0.1208, -0.0642, 0.0158, 0.0252, -0.0066, -0.0047, -0.0046, 0.0028,
               0.0052, 0.0040, 0.0019, -0.0044)
#: IAU WGCCRE 2009 Mars orientation (same source; NAIF pck00010 BODY499_*).
_MARS_POLE_RA = (317.68143, -0.1061)
_MARS_POLE_DEC = (52.88650, -0.0609)
_MARS_W = (176.630, 350.89198226)
#: IAU WGCCRE 2009 Venus orientation (Archinal et al. 2011; NAIF pck00010 BODY299_*; retrograde).
_VENUS_POLE_RA = (272.76, 0.0)
_VENUS_POLE_DEC = (67.16, 0.0)
_VENUS_W = (160.20, -1.4813688)
#: IAU WGCCRE 2009 Mercury orientation (Archinal et al. 2011; NAIF pck00010 BODY199_*).
_MERCURY_POLE_RA = (281.0097, -0.0328)
_MERCURY_POLE_DEC = (61.4143, -0.0049)
_MERCURY_W = (329.5469, 6.1385025)

GCRS = "GCRS"  # the one inertial frame this model speaks, per .frames.INERTIAL_FRAMES

_ZERO_J = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))


def _iau_orientation_deg(body: str, t_mjd2000: float) -> tuple[float, float, float]:
    """IAU ``(ra0, dec0, W)`` [deg] of Moon, Mars, Venus or Mercury at a UTC MJD2000 epoch.

    The IAU angles run on TDB days past J2000: the UTC label is converted
    first (69 s of TT-UTC is 0.01 deg of lunar and 0.28 deg of Martian
    rotation)."""
    d = utc_mjd2000_to_tdb_seconds(t_mjd2000) / SECONDS_PER_DAY
    t = d / 36525.0
    if body == "moon":
        e = [math.radians(e0 + rate * d) for e0, rate in _MOON_E]
        ra = _MOON_POLE_RA[0] + _MOON_POLE_RA[1] * t + sum(
            a * math.sin(x) for a, x in zip(_MOON_RA_SIN, e))
        dec = _MOON_POLE_DEC[0] + _MOON_POLE_DEC[1] * t + sum(
            a * math.cos(x) for a, x in zip(_MOON_DEC_COS, e))
        w = _MOON_W[0] + _MOON_W[1] * d + _MOON_W[2] * d * d + sum(
            a * math.sin(x) for a, x in zip(_MOON_W_SIN, e))
        return ra, dec, w
    if body == "mars":
        return (_MARS_POLE_RA[0] + _MARS_POLE_RA[1] * t, _MARS_POLE_DEC[0] + _MARS_POLE_DEC[1] * t,
                _MARS_W[0] + _MARS_W[1] * d)
    if body == "venus":
        return (_VENUS_POLE_RA[0] + _VENUS_POLE_RA[1] * t, _VENUS_POLE_DEC[0] + _VENUS_POLE_DEC[1] * t,
                _VENUS_W[0] + _VENUS_W[1] * d)
    if body == "mercury":
        return (_MERCURY_POLE_RA[0] + _MERCURY_POLE_RA[1] * t, _MERCURY_POLE_DEC[0] + _MERCURY_POLE_DEC[1] * t,
                _MERCURY_W[0] + _MERCURY_W[1] * d)
    raise ContractRegistrationError(f"no orientation model for body {body!r}")


def prime_meridian_rad(body: str, t_mjd2000: float) -> float:
    """Prime-meridian angle of the body-fixed x axis [rad], in [0, 2 pi).

    Earth: IAU-82 linear GMST (identical to
    :func:`orbitopt.launch.launch_windows.gmst_deg`), measured from the mean
    equinox of date.
    Moon/Mars: the IAU angle ``W``, measured along the body's equator from
    its ascending node on the GCRS equator (see :func:`body_fixed_rotation`
    for the pole that equator belongs to).
    """
    if body == "earth":
        d = float(t_mjd2000) - 0.5
        return math.radians((_GMST0_DEG + _GMST_RATE_DEG_DAY * d) % 360.0)
    return math.radians(_iau_orientation_deg(body, t_mjd2000)[2] % 360.0)


def _r1(a: float) -> tuple:
    c, s = math.cos(a), math.sin(a)
    return ((1.0, 0.0, 0.0), (0.0, c, s), (0.0, -s, c))


def _r2(a: float) -> tuple:
    c, s = math.cos(a), math.sin(a)
    return ((c, 0.0, -s), (0.0, 1.0, 0.0), (s, 0.0, c))


def _r3(a: float) -> tuple:
    c, s = math.cos(a), math.sin(a)
    return ((c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0))


def _matmul(a: tuple, b: tuple) -> tuple:
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3))
                 for i in range(3))


def precession_iau1976(t_mjd2000: float) -> tuple:
    """IAU 1976 precession matrix, J2000 mean equator/equinox (GCRS up to
    the 23 mas frame bias) -> mean equator and equinox of date:
    ``R3(-z) R2(theta) R3(-zeta)`` with Lieske et al. (1977) angles. The UTC
    label stands in for TT (69 s is 1e-9 rad of precession)."""
    t = (float(t_mjd2000) - 0.5) / 36525.0
    arcsec = math.pi / (180.0 * 3600.0)
    zeta = (2306.2181 + (0.30188 + 0.017998 * t) * t) * t * arcsec
    z = (2306.2181 + (1.09468 + 0.018203 * t) * t) * t * arcsec
    theta = (2004.3109 - (0.42665 + 0.041833 * t) * t) * t * arcsec
    return _matmul(_r3(-z), _matmul(_r2(theta), _r3(-zeta)))


def body_fixed_rotation(body: str, t_mjd2000: float) -> tuple:
    """The 3x3 matrix ``M`` taking a GCRS vector to the body-fixed frame
    (rows are the body-fixed axes in GCRS).

    Earth: ``R3(GMST) P`` with ``P`` the IAU 1976 precession to the mean
    equator and equinox of date (:func:`precession_iau1976`). Moon/Mars: the
    IAU frame ``R3(W) R1(90 deg - dec0) R3(90 deg + ra0)`` of their published
    pole ``(ra0, dec0)`` and prime meridian ``W``.
    """
    if body == "earth":
        return _matmul(_r3(prime_meridian_rad("earth", t_mjd2000)), precession_iau1976(t_mjd2000))
    ra, dec, w = (math.radians(a) for a in _iau_orientation_deg(body, t_mjd2000))
    return _matmul(_r3(w), _matmul(_r1(0.5 * math.pi - dec), _r3(0.5 * math.pi + ra)))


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
        meridian = {"earth": "IAU 1976 precession + IAU-82 linear GMST; nutation and polar motion "
                             "ignored (<= 2e-6 m/s^2 at 400 km)",
                    "moon": "IAU 2009 pole and meridian with physical libration terms, "
                            "mean-Earth/polar-axis frame (~0.03 deg from the field's principal axes)",
                    "mars": "IAU 2009 pole and linear meridian"}[self.field.body]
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
            accuracy=f"complete to degree/order ({self.n_max}, {self.m_max}) of {self.field.name}, "
                     f"evaluated to 1e-12 relative of that truncated series; the omitted tail is "
                     f"the model error (EGM2008 at 400 km against d/o 70: ~1e-4 m/s^2 at d/o "
                     f"10-20, ~2e-5 at d/o 40); orientation: {meridian}",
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

    def _to_body(self, t_mjd2000: float, r):
        """``(M, M r)``: the orientation matrix and the body-fixed position;
        ``r`` may hold floats or duals."""
        m = body_fixed_rotation(self.field.body, t_mjd2000)
        return m, tuple(r[0] * row[0] + r[1] * row[1] + r[2] * row[2] for row in m)

    def acceleration(self, sample) -> tuple:
        m, rb = self._to_body(sample.t_mjd2000, sample.r_m)
        _, ax, ay, az = self._field(*rb)
        return tuple(m[0][i] * ax + m[1][i] * ay + m[2][i] * az for i in range(3))

    def potential(self, sample) -> float:
        """The field's potential U [m^2/s^2] at the sample position --
        energy-conservation and cross-check support, not contract-scope."""
        _, rb = self._to_body(sample.t_mjd2000, sample.r_m)
        return self._field(*rb)[0]

    def partials(self, sample) -> tuple:
        """Analytical ``(J_r, J_v)``: ``J_v`` identically zero, ``J_r`` the
        forward-mode exact Jacobian of ``acceleration`` in GCRS with
        ``J_r[i][j] = d a_i / d x_j``."""
        x, y, z = sample.r_m
        m, rb = self._to_body(sample.t_mjd2000, (_Dual(x, (1.0, 0.0, 0.0)),
                                                 _Dual(y, (0.0, 1.0, 0.0)),
                                                 _Dual(z, (0.0, 0.0, 1.0))))
        _, ax, ay, az = self._field(*rb)
        # each .g is the gradient of a body-frame component wrt the GCRS
        # input, so J = M^T G mixes them exactly as acceleration() does
        g = (ax.g, ay.g, az.g)
        j_r = tuple(tuple(m[0][i] * g[0][j] + m[1][i] * g[1][j] + m[2][i] * g[2][j]
                          for j in range(3)) for i in range(3))
        return j_r, _ZERO_J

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
