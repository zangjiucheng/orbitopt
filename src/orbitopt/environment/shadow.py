"""Eclipse and shadow geometry: conical umbra/penumbra with exact disk
overlap, cylindrical baseline, multi-occulter support and shadow-boundary
events (E20-06, epic #504).

This is the illumination seam the E20-05 SRP family consumes: an
:class:`EclipseIllumination` provider turns a state sample into an
illumination fraction ``nu in [0, 1]`` -- 1 full sun, 0 umbra, the exact
disk-overlap fraction in between -- and the same geometry exposes
continuous boundary event functions whose roots are the penumbra/umbra
entry and exit epochs, so an SRP-propagating integrator can terminate at
the discontinuity instead of stepping over it.

The models, in one place:

* **cylindrical** (fast baseline): an infinite cylinder of the occulter's
  silhouette radius along the sun line. Two states only (umbra / full
  sun), no penumbra -- the classical central-eclipse approximation.
* **conical** (high accuracy): every point is classified by the apparent
  angular radii of source and occulter as seen from the point and their
  centre separation -- equivalently by the dual cone (umbra cone of
  internal tangents, penumbra cone of external tangents) that the two
  spheres define:

  - outside the penumbra cone (separation >= rho_o + rho_s): full sun,
    ``nu = 1``;
  - inside the umbra cone (rho_o > rho_s, separation <= rho_o - rho_s):
    ``nu = 0``;
  - beyond the umbral vertex the umbra cone inverts and the occulter is
    a dark disk inside the solar annulus -- **antumbra** (annular
    eclipse), with the exact     annulus transmission
    ``nu = 1 - (rho_o/rho_s)^2`` (this is why cislunar geometry needs the
    conical model: the Moon's umbral vertex, ~3.7e5 km at mean distance,
    lies inside the lunar distance, and Earth's umbra still has a ~4,600
    km radius at 384,400 km);
  - in the penumbra band the illumination is the unobscured fraction of
    the apparent solar disk, ``nu = 1 - A_overlap / (pi rho_s^2)``, with
    ``A_overlap`` the **exact** circle-circle lens area
    (:func:`circle_overlap_area`) of the two apparent disks.

The overlap is computed in the flat tangent-plane metric of the sky
(angles as planar coordinates). The limiting error is second order in
(the lens size / occulter angular radius): the lens never exceeds the
solar disk (radius ~4.65 mrad), so at LEO (occulter ~1.15 rad) the
penumbra fraction carries a relative error of order 1.6e-5, degrading to
~0.2% only where the apparent Earth shrinks toward the sun's size (deep
cislunar) -- always far below the penumbra modelling error of treating
the Sun as a uniformly bright disk, which dominates at tens of percent
near the boundary in reality (limb darkening).

Oblate occulters are supported through an area-equivalent silhouette:
an oblate spheroid projected along a direction shows an ellipse of
semi-axes ``a`` and ``sqrt(a^2 sin^2 + c^2 cos^2)`` (a = equatorial,
c = polar radius, angles from the pole), whose equivalent-disk radius
:func:`ShadowBody.silhouette_radius_m` returns -- exact for projected
*area*, the quantity the overlap fraction integrates, and reducing to
the sphere when ``polar_radius_m == equatorial_radius_m``.

Multi-occulter checks (Earth + Moon for cislunar trajectories) combine
independently occulted fractions multiplicatively,
``nu = prod(nu_i)``: the disjoint-blockage approximation every
operational multi-body shadow model uses, exact for occulters whose
apparent disks cannot both cover the same sunspot -- which, for Earth
and Moon as seen from a cislunar spacecraft, they effectively are.

Stdlib only, frozen dataclasses, like the rest of
:mod:`orbitopt.environment`. The event functions take positions as
callables of time in the caller's own time variable (seconds or days --
the tolerance is in the same unit), so the module plugs into any
propagator's event mechanism; :class:`EclipseIllumination` satisfies the
E20-05 ``IlluminationProvider`` protocol structurally (``provider_id``
plus ``illumination(sample)``) and never clamps: geometry that cannot be
evaluated (an observer inside the occulter) raises
:class:`~orbitopt.environment.errors.SpaceEnvironmentError` instead of
returning a lie.

References: Vallado & McClain, Fundamentals of Astrodynamics and
Applications, 4th ed., Sec. 8.7.2 (conical shadow); Montenbruck & Gill,
Satellite Orbit, revised ed., Sec. 3.7.4 (umbra/penumbra cones); Meeus,
Astronomical Algorithms, 2nd ed., ch. 27 (obscured fraction of a source
disk by an occulter disk via angular radii); the lens area is the
classical two-circle intersection (Heron-form discriminant).
"""
from __future__ import annotations

import enum
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .constants import EARTH_EQUATORIAL_RADIUS_M
from .errors import ContractRegistrationError, SpaceEnvironmentError

#: IAU 2015 Resolution B3 nominal solar radius [m], the photosphere
#: radius the apparent-disk geometry is built on (27.5 solar radii of
#: uncertainty is 0, the nominal value is defined).
SUN_RADIUS_M = 6.957e8

#: IAU mean lunar radius [m] (Riaud & Archinal, IAU Working Group on
#: Cartography coordinates, mean radius of the Moon).
MOON_MEAN_RADIUS_M = 1.7374e6

#: WGS84 Earth polar radius [m] (semi-minor axis, exact by definition
#: 6356752.3142 m of the WGS84 ellipsoid).
EARTH_POLAR_RADIUS_M = 6356752.3142


class ShadowState(enum.Enum):
    """Where the evaluation point sits relative to the shadow cones."""

    FULL_SUN = "full-sun"
    PENUMBRA = "penumbra"
    UMBRA = "umbra"
    ANTUMBRA = "antumbra"


@dataclass(frozen=True)
class ShadowBody:
    """An occulting body: name, radii, and its inertial pole direction.

    ``polar_radius_m=None`` (the default) means sphere; an oblate body
    passes the polar radius. ``pole_axis`` is the body's symmetry axis
    expressed in the same inertial frame as every position handed to the
    geometry functions -- ``(0, 0, 1)`` is right for Earth's pole to
    ~0.01 rad in GCRS over decades, and any fixed or time-tagged axis
    can be supplied per call.
    """

    name: str
    equatorial_radius_m: float
    polar_radius_m: float | None = None
    pole_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name.strip():
            raise ContractRegistrationError("shadow body name must be a non-blank string")
        a = float(self.equatorial_radius_m)
        if not math.isfinite(a) or a <= 0.0:
            raise ContractRegistrationError(
                f"shadow body {self.name}: equatorial_radius_m={a!r} must be finite and positive")
        c = a if self.polar_radius_m is None else float(self.polar_radius_m)
        if not math.isfinite(c) or c <= 0.0:
            raise ContractRegistrationError(
                f"shadow body {self.name}: polar_radius_m={self.polar_radius_m!r} must be finite and positive")
        pole = tuple(float(x) for x in self.pole_axis)
        if len(pole) != 3 or not all(math.isfinite(x) for x in pole) or _norm3(pole) <= 0.0:
            raise ContractRegistrationError(
                f"shadow body {self.name}: pole_axis must be 3 finite components, non-zero")
        object.__setattr__(self, "equatorial_radius_m", a)
        object.__setattr__(self, "polar_radius_m", c)
        object.__setattr__(self, "pole_axis", tuple(x / _norm3(pole) for x in pole))

    @property
    def is_oblate(self) -> bool:
        return self.polar_radius_m != self.equatorial_radius_m

    def silhouette_radius_m(self, direction_from_center) -> float:
        """Radius [m] of the area-equivalent disk of the body's silhouette
        as projected along ``direction_from_center`` (the line of sight
        from the body centre to the observer). Exact for a sphere; for
        the oblate spheroid it is the geometric mean of the silhouette
        ellipse's semi-axes -- projected-area equivalent, which is what
        the overlap fraction integrates."""
        u = _unit(direction_from_center, f"shadow body {self.name} silhouette direction")
        a = self.equatorial_radius_m
        c = self.polar_radius_m
        mu2 = _dot3(u, self.pole_axis) ** 2
        return math.sqrt(a * math.sqrt(a * a * mu2 + c * c * (1.0 - mu2)))

    @classmethod
    def earth(cls, oblate: bool = False) -> "ShadowBody":
        """Earth, spherical (equatorial radius, matching the E20-01
        constants) or WGS84-oblate."""
        return cls("earth", EARTH_EQUATORIAL_RADIUS_M,
                   EARTH_POLAR_RADIUS_M if oblate else None)

    @classmethod
    def moon(cls) -> "ShadowBody":
        return cls("moon", MOON_MEAN_RADIUS_M)


@dataclass(frozen=True)
class ShadowResult:
    """One shadow evaluation: classification, illumination fraction and
    the apparent geometry it was computed from."""

    state: ShadowState
    illumination_fraction: float
    separation_rad: float
    occulter_angular_radius_rad: float
    source_angular_radius_rad: float


def _norm3(v: tuple) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _dot3(a: tuple, b: tuple) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _unit(v, what: str) -> tuple:
    vec = tuple(float(x) for x in v)
    if len(vec) != 3 or not all(math.isfinite(x) for x in vec):
        raise SpaceEnvironmentError(f"{what}: expected 3 finite components, got {v!r}")
    n = _norm3(vec)
    if n <= 0.0:
        raise SpaceEnvironmentError(f"{what}: vector is zero")
    return (vec[0] / n, vec[1] / n, vec[2] / n)


def _checked(v, what: str) -> tuple:
    vec = tuple(float(x) for x in v)
    if len(vec) != 3 or not all(math.isfinite(x) for x in vec):
        raise SpaceEnvironmentError(f"{what}: expected 3 finite components, got {v!r}")
    return vec


def apparent_angular_radius(radius_m: float, distance_m: float) -> float:
    """Angular radius [rad] of a sphere of ``radius_m`` seen from
    ``distance_m`` (centre-to-centre): ``asin(R/d)``. Raises when the
    observer is at or inside the limb -- there is no shadow geometry to
    speak of there."""
    r = float(radius_m)
    d = float(distance_m)
    if not math.isfinite(r) or r <= 0.0:
        raise SpaceEnvironmentError(f"angular radius: R={radius_m!r} must be finite and positive")
    if not math.isfinite(d) or d <= 0.0:
        raise SpaceEnvironmentError(f"angular radius: distance={distance_m!r} must be finite and positive")
    if d <= r:
        raise SpaceEnvironmentError(
            f"apparent angular radius: observer at distance {d!r} is inside the body of radius {r!r}")
    return math.asin(min(1.0, r / d))


def angular_separation(direction_a, direction_b) -> float:
    """Angle [rad] between two directions, from the dot/cross pair via
    ``atan2`` (well-conditioned at both small and antipodal angles)."""
    a = _unit(direction_a, "angular separation direction a")
    b = _unit(direction_b, "angular separation direction b")
    cross = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    return math.atan2(_norm3(cross), _dot3(a, b))


def circle_overlap_area(radius_a: float, radius_b: float, centre_distance: float) -> float:
    """Exact intersection area of two planar disks, used for the lens the
    two apparent disks form on the sky. Handles the disjoint, contained
    and partial cases; ``radius_a``/``radius_b`` > 0, distance >= 0."""
    r = float(radius_a)
    rr = float(radius_b)
    d = float(centre_distance)
    for name, value in (("radius_a", r), ("radius_b", rr), ("centre_distance", d)):
        if not math.isfinite(value) or value < 0.0 or (name != "centre_distance" and value <= 0.0):
            raise SpaceEnvironmentError(f"circle_overlap_area: {name}={value!r} invalid")
    if d >= r + rr:
        return 0.0
    m, big = (r, rr) if r <= rr else (rr, r)
    if d <= big - m:
        return math.pi * m * m
    # partial lens: alpha_m is the half-angle the chord subtends at the
    # small circle's centre; the discriminant is Heron's, clamped for fp.
    cos_m = (d * d + m * m - big * big) / (2.0 * d * m)
    cos_big = (d * d + big * big - m * m) / (2.0 * d * big)
    alpha_m = math.acos(min(1.0, max(-1.0, cos_m)))
    alpha_big = math.acos(min(1.0, max(-1.0, cos_big)))
    disc = (-d + m + big) * (d + m - big) * (d - m + big) * (d + m + big)
    return m * m * alpha_m + big * big * alpha_big - 0.5 * math.sqrt(max(disc, 0.0))


def conical_shadow_fraction(spacecraft_m, source_m, occulter_m,
                            occulter: ShadowBody | float,
                            source_radius_m: float = SUN_RADIUS_M) -> ShadowResult:
    """Dual-cone shadow evaluation at one point.

    ``occulter`` is a :class:`ShadowBody` (oblateness-aware) or a bare
    sphere radius in metres; ``source_m``/``occulter_m`` are the body
    centre positions in the same inertial frame as ``spacecraft_m``.
    Returns the state and the exact illumination fraction (full sun 1,
    umbra 0, the disk-overlap fraction in the penumbra band, the annulus
    transmission in antumbra).
    """
    body = occulter if isinstance(occulter, ShadowBody) else ShadowBody("occulter", float(occulter))
    sc = _checked(spacecraft_m, "spacecraft position")
    sun = _checked(source_m, "source position")
    occ = _checked(occulter_m, "occulter position")
    r_sun = float(source_radius_m)
    to_sun = (sun[0] - sc[0], sun[1] - sc[1], sun[2] - sc[2])
    to_occ = (occ[0] - sc[0], occ[1] - sc[1], occ[2] - sc[2])
    d_sun = _norm3(to_sun)
    d_occ = _norm3(to_occ)
    rho_sun = apparent_angular_radius(r_sun, d_sun)
    rho_occ = apparent_angular_radius(
        body.silhouette_radius_m((-to_occ[0], -to_occ[1], -to_occ[2])), d_occ)
    sep = angular_separation(to_sun, to_occ)
    if sep >= rho_occ + rho_sun:
        return ShadowResult(ShadowState.FULL_SUN, 1.0, sep, rho_occ, rho_sun)
    if rho_occ >= rho_sun and sep <= rho_occ - rho_sun:
        return ShadowResult(ShadowState.UMBRA, 0.0, sep, rho_occ, rho_sun)
    if rho_occ < rho_sun and sep <= rho_sun - rho_occ:
        nu = 1.0 - (rho_occ / rho_sun) ** 2
        return ShadowResult(ShadowState.ANTUMBRA, min(1.0, max(0.0, nu)), sep, rho_occ, rho_sun)
    overlap = circle_overlap_area(rho_sun, rho_occ, sep)
    nu = 1.0 - overlap / (math.pi * rho_sun * rho_sun)
    return ShadowResult(ShadowState.PENUMBRA, min(1.0, max(0.0, nu)), sep, rho_occ, rho_sun)


def cylindrical_shadow_fraction(spacecraft_m, source_m, occulter_m,
                                occulter: ShadowBody | float,
                                source_radius_m: float = SUN_RADIUS_M) -> ShadowResult:
    """Cylindrical (fast baseline) eclipse: the occulter's silhouette
    projected along the sun line sweeps an infinite cylinder; inside it
    the point is umbral (``nu = 0``), outside it full sun. No penumbra,
    no annular case -- that is the whole point of keeping both models."""
    body = occulter if isinstance(occulter, ShadowBody) else ShadowBody("occulter", float(occulter))
    sc = _checked(spacecraft_m, "spacecraft position")
    sun = _checked(source_m, "source position")
    occ = _checked(occulter_m, "occulter position")
    sun_hat = _unit((sun[0] - occ[0], sun[1] - occ[1], sun[2] - occ[2]), "sun->occulter axis")
    # perpendicular distance of the point from the cylinder axis (the sun
    # line through the occulter centre) and which side of the body it is:
    rel = (sc[0] - occ[0], sc[1] - occ[1], sc[2] - occ[2])
    along = _dot3(rel, sun_hat)  # > 0: sunward of the occulter -> lit
    perp = _norm3((rel[0] - along * sun_hat[0], rel[1] - along * sun_hat[1],
                   rel[2] - along * sun_hat[2]))
    radius = body.silhouette_radius_m(sun_hat)
    in_shadow = along <= 0.0 and perp <= radius
    sep = angular_separation((sun[0] - sc[0], sun[1] - sc[1], sun[2] - sc[2]),
                             (occ[0] - sc[0], occ[1] - sc[1], occ[2] - sc[2]))
    rho_occ = apparent_angular_radius(radius, _norm3((sc[0] - occ[0], sc[1] - occ[1], sc[2] - occ[2])))
    rho_sun = apparent_angular_radius(float(source_radius_m), _norm3((sun[0] - sc[0], sun[1] - sc[1],
                                                                      sun[2] - sc[2])))
    state = ShadowState.UMBRA if in_shadow else ShadowState.FULL_SUN
    return ShadowResult(state, 0.0 if in_shadow else 1.0, sep, rho_occ, rho_sun)


@dataclass(frozen=True)
class CombinedShadow:
    """Multi-occulter evaluation: the product of the per-occulter
    fractions and the per-occulter results, in input order."""

    illumination_fraction: float
    per_occulter: tuple[ShadowResult, ...]

    @property
    def any_umbral(self) -> bool:
        return any(r.state is ShadowState.UMBRA for r in self.per_occulter)


def combined_illumination_fraction(spacecraft_m, source_m,
                                   occulters: Sequence[tuple[ShadowBody, Sequence[float]]],
                                   model: str = "conical",
                                   source_radius_m: float = SUN_RADIUS_M) -> CombinedShadow:
    """Earth + Moon (or N-body) shadow check at one point: each occulter's
    own fraction is evaluated independently and the total transmitted
    fraction is the product. ``occulters`` is a sequence of
    ``(ShadowBody, position)`` pairs; ``model`` selects the per-occulter
    geometry (``"conical"`` or ``"cylindrical"``)."""
    if not isinstance(occulters, Sequence) or len(occulters) == 0:
        raise ContractRegistrationError(
            "combined shadow: occulters must be a non-empty sequence of (body, position) pairs")
    results = []
    for entry in occulters:
        body, position = entry
        if not isinstance(body, ShadowBody):
            raise ContractRegistrationError(
                f"combined shadow: occulter entries must be ShadowBody, got {type(body).__name__}")
        if model == "conical":
            results.append(conical_shadow_fraction(spacecraft_m, source_m, position, body,
                                                   source_radius_m=source_radius_m))
        elif model == "cylindrical":
            results.append(cylindrical_shadow_fraction(spacecraft_m, source_m, position, body,
                                                       source_radius_m=source_radius_m))
        else:
            raise ContractRegistrationError(f"combined shadow: unknown model {model!r}")
    nu = 1.0
    for result in results:
        nu *= result.illumination_fraction
    return CombinedShadow(nu, tuple(results))


# ---------------------------------------------------------------------------
# IlluminationProvider seam (E20-05 plugs this into SRP)
# ---------------------------------------------------------------------------

PositionFn = Callable[[float], Sequence[float]]


@dataclass(frozen=True)
class EclipseIllumination:
    """Shadow-based ``IlluminationProvider``: illumination fraction from
    real geometry instead of an assumption.

    The sun (or any source) and every occulter get their centre position
    from a time-indexed callable ``position_m(t) -> (x, y, z)`` -- the
    same seam shape as the E20-03 ephemeris providers, so a DE440/SPICE
    adapter or :class:`AnalyticalKeplerianEphemeris` plugs straight in;
    positions and the sample must share one inertial frame (GCRS by
    package convention). ``model`` selects the per-occulter geometry.

    Satisfies the E20-05 ``IlluminationProvider`` protocol structurally
    (``provider_id`` + ``illumination(sample)``, answer always finite in
    [0, 1] or raise -- never clamped) without importing it, so this
    module stays independent of the SRP layer.
    """

    source_position_m: PositionFn
    occulters: tuple[tuple[ShadowBody, PositionFn], ...]
    source_radius_m: float = SUN_RADIUS_M
    model: str = "conical"
    provider_id: str = ""

    def __post_init__(self):
        if not callable(self.source_position_m):
            raise ContractRegistrationError("EclipseIllumination: source_position_m must be callable")
        pairs = tuple((body, fn) for body, fn in self.occulters)
        if not pairs:
            raise ContractRegistrationError("EclipseIllumination: at least one occulter is required")
        for body, fn in pairs:
            if not isinstance(body, ShadowBody):
                raise ContractRegistrationError(
                    f"EclipseIllumination: occulter entries must be ShadowBody, got {type(body).__name__}")
            if not callable(fn):
                raise ContractRegistrationError(
                    f"EclipseIllumination: occulter {body.name} position must be callable")
        if self.model not in ("conical", "cylindrical"):
            raise ContractRegistrationError(
                f"EclipseIllumination: model {self.model!r} must be 'conical' or 'cylindrical'")
        r_sun = float(self.source_radius_m)
        if not math.isfinite(r_sun) or r_sun <= 0.0:
            raise ContractRegistrationError(
                f"EclipseIllumination: source_radius_m={r_sun!r} must be finite and positive")
        object.__setattr__(self, "occulters", pairs)
        object.__setattr__(self, "source_radius_m", r_sun)
        if not self.provider_id:
            names = "+".join(body.name for body, _ in pairs)
            object.__setattr__(self, "provider_id", f"eclipse-illumination[{self.model}]:{names}")

    def fraction(self, spacecraft_m, t_mjd2000: float) -> float:
        """Total illumination fraction at one position and epoch (the
        time is forwarded to the position callables; its unit is theirs
        too -- MJD2000 when they are ephemeris-backed)."""
        sun = _checked(self.source_position_m(t_mjd2000), "shadow source position")
        pairs = tuple((body, _checked(fn(t_mjd2000), f"shadow occulter {body.name} position"))
                      for body, fn in self.occulters)
        return combined_illumination_fraction(spacecraft_m, sun, pairs, model=self.model,
                                              source_radius_m=self.source_radius_m).illumination_fraction

    def illumination(self, sample) -> float:
        """The E20-05 seam: the fraction of direct solar flux reaching
        ``sample``'s position at ``sample.t_mjd2000``."""
        return self.fraction(sample.r_m, sample.t_mjd2000)


# ---------------------------------------------------------------------------
# exact shadow-boundary events (root-finding for SRP propagation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ShadowEvent:
    """A located shadow-boundary crossing."""

    t: float
    direction: str  # "entry" (into the shadow of that boundary) or "exit"


def penumbra_boundary_event(spacecraft_position_m: PositionFn, source_position_m: PositionFn,
                            occulter: ShadowBody, occulter_position_m: PositionFn,
                            source_radius_m: float = SUN_RADIUS_M) -> Callable[[float], float]:
    """Continuous event function for the penumbra boundary:
    ``g(t) = sep(t) - (rho_o(t) + rho_s(t))``. Positive means the point
    is outside the penumbra cone (sunlit), negative inside it, so
    ``g`` crosses zero downward at entry and upward at exit -- and, being
    a separation of angles rather than the fraction itself, it stays
    continuous through the boundary an ``nu`` event terminates on."""
    return _boundary_event(+1.0, spacecraft_position_m, source_position_m, occulter,
                           occulter_position_m, source_radius_m)


def umbra_boundary_event(spacecraft_position_m: PositionFn, source_position_m: PositionFn,
                         occulter: ShadowBody, occulter_position_m: PositionFn,
                         source_radius_m: float = SUN_RADIUS_M) -> Callable[[float], float]:
    """Continuous event function for the umbra boundary:
    ``g(t) = sep(t) - (rho_o(t) - rho_s(t))``, positive outside the
    umbral cone. Beyond the umbral vertex ``rho_o < rho_s`` makes ``g``
    positive again (antumbra -- there is no umbra to enter), which is
    exactly the cylindrical model getting it wrong there."""
    return _boundary_event(-1.0, spacecraft_position_m, source_position_m, occulter,
                           occulter_position_m, source_radius_m)


def _boundary_event(sign: float, spacecraft_position_m: PositionFn, source_position_m: PositionFn,
                    occulter: ShadowBody, occulter_position_m: PositionFn,
                    source_radius_m: float) -> Callable[[float], float]:
    if not isinstance(occulter, ShadowBody):
        raise ContractRegistrationError("shadow event: occulter must be a ShadowBody")
    for name, fn in (("spacecraft", spacecraft_position_m), ("source", source_position_m),
                     ("occulter", occulter_position_m)):
        if not callable(fn):
            raise ContractRegistrationError(f"shadow event: {name} position function must be callable")

    def g(t: float) -> float:
        sc = _checked(spacecraft_position_m(t), "spacecraft position")
        sun = _checked(source_position_m(t), "source position")
        occ = _checked(occulter_position_m(t), "occulter position")
        to_sun = (sun[0] - sc[0], sun[1] - sc[1], sun[2] - sc[2])
        to_occ = (occ[0] - sc[0], occ[1] - sc[1], occ[2] - sc[2])
        rho_sun = apparent_angular_radius(float(source_radius_m), _norm3(to_sun))
        rho_occ = apparent_angular_radius(
            occulter.silhouette_radius_m((to_occ[0], to_occ[1], to_occ[2])), _norm3(to_occ))
        return angular_separation(to_sun, to_occ) - (rho_occ + sign * rho_sun)

    return g


def locate_shadow_events(event: Callable[[float], float], t_start: float, t_end: float,
                         scan_step: float, tolerance: float = 1e-6) -> tuple[ShadowEvent, ...]:
    """Scan ``event`` over ``[t_start, t_end]`` on a ``scan_step`` grid,
    bisect every sign change to ``tolerance``, and return the located
    crossings in time order.

    All time quantities share the caller's unit (pass seconds for a
    ``1e-3 s`` acceptance claim). The scan step must resolve the
    narrowest eclipse intended: it is the caller's job to pick one that
    cannot step over a full entry-exit pair (no sign change left to
    find), and tangent crossings (touch without sign change) are not
    roots of a continuous indicator by definition. Bisection needs no
    derivative and no scipy: the indicator is continuous between
    bracketed endpoints, so 200 halvings converge to any tolerance the
    unit interval can express."""
    t0 = float(t_start)
    t1 = float(t_end)
    step = float(scan_step)
    tol = float(tolerance)
    if not t0 < t1:
        raise ValueError("locate_shadow_events: t_end must exceed t_start")
    if not math.isfinite(step) or step <= 0.0:
        raise ValueError("locate_shadow_events: scan_step must be finite and positive")
    if not math.isfinite(tol) or tol <= 0.0:
        raise ValueError("locate_shadow_events: tolerance must be finite and positive")
    n_steps = math.ceil((t1 - t0) / step)
    events: list[ShadowEvent] = []
    t_prev = t0
    g_prev = event(t_prev)
    for i in range(1, n_steps + 1):
        t_cur = min(t0 + i * step, t1)
        g_cur = event(t_cur)
        if g_prev == 0.0:
            direction = "entry" if g_cur < 0.0 else "exit"
            events.append(ShadowEvent(t_prev, direction))
        elif g_prev * g_cur < 0.0:
            root = _bisect(event, t_prev, g_prev, t_cur, g_cur, tol)
            events.append(ShadowEvent(root, "entry" if g_prev > 0.0 > g_cur else "exit"))
        t_prev, g_prev = t_cur, g_cur
    return tuple(events)


def _bisect(event: Callable[[float], float], a: float, g_a: float, b: float, g_b: float,
            tol: float) -> float:
    for _ in range(200):
        if b - a <= tol:
            break
        m = 0.5 * (a + b)
        g_m = event(m)
        if g_m == 0.0:
            return m
        if (g_m > 0.0) == (g_a > 0.0):
            a, g_a = m, g_m
        else:
            b, g_b = m, g_m
    return 0.5 * (a + b)
