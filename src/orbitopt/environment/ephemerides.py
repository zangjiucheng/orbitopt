"""Ephemeris providers: where a third-body force finds the body's position (E20-03).

A third-body acceleration is only as trustworthy as the position it is
pointed at, so the position source is a *declared, pluggable* object rather
than an import: :class:`EphemerisProvider` is the eight-member protocol a
provider must satisfy (identity, frame, body list, fidelity, epoch range,
accuracy claim, ``position_m`` and ``provenance``), and
:class:`~orbitopt.environment.third_body.ThirdBodyGravityModel` copies the
provider's fidelity, accuracy sentence, epoch validity range and per-number
provenance straight into its own metadata. A model can therefore never
advertise a fidelity its ephemeris does not deliver, and a run can say which
ephemeris produced an acceleration without knowing what produced it.

Three providers ship here:

* :class:`AnalyticalKeplerianEphemeris` -- the low-precision fallback, pure
  stdlib: the eight major planets (and the Sun, as the negated Earth-Moon
  barycentre) from the JPL Keplerian fit for 1800-2050, and the Moon from a
  precessing mean orbit. Its claimed accuracy is the published fit error
  (0.003 deg for Earth, up to 0.17 deg for Saturn) plus an explicit note that
  the Moon carries no periodic terms at all;
* :class:`CallableEphemeris` -- the high-precision seam for E18/E19: wrap a
  SPICE ``spkpos``/DE-4xx call and hand orbitopt a GCRS metre vector. It
  declares ``fidelity="high-fidelity"`` so the metadata ladder follows the
  real ephemeris, and its epoch range is whatever the kernel covers;
* :class:`FixedPositionEphemeris` -- frozen snapshot positions, for tests,
  sensitivity studies and callers who already read an ephemeris elsewhere.

All three deliver positions in **metres in GCRS** (equivalently ICRF to
milliarcsecond level): a third-body force is a direction-and-range statement
about a *specific* frame, and mixing an ITRF body vector into a GCRS state
would be a ~465 m/s-sized error in the wrong direction, so the frame is part
of the protocol and checked at model construction, not documented and hoped
for.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from .errors import EphemerisContractError, ValidityViolationError
from .frames import require_inertial_frame
from orbitopt.data_provenance import PROVENANCES, DataSource

#: Astronomical unit [m] (IAU 2012 resolution B2, exact by definition).
AU_M = 1.495978707e11

#: Obliquity of the J2000 mean ecliptic [deg], used to rotate the published
#: ecliptic-plane elements into the J2000 mean equator (= GCRS).
J2000_OBLIQUITY_DEG = 23.43928

#: The epoch span [MJD2000, MJD2000] of the JPL Keplerian fit implemented
#: below: the JPL validity interval 1800-2050, i.e. 1800-01-01T00:00 to
#: 2051-01-01T00:00 (MJD2000 counts days from 2000-01-01T00:00, see
#: :mod:`orbitopt.timescales`). The elements are a best fit over exactly this
#: window and are meaningless outside it, so the provider reports it and the
#: third-body model turns it into a fail-closed validity domain.
JPL_TABLE1_EPOCH_RANGE_MJD2000 = (-73048.0, 18628.0)

#: MJD2000 of J2000.0 (2000-01-01T12:00): the element rates are per Julian
#: century from this instant, not from the MJD2000 origin at midnight.
_J2000_MJD2000 = 0.5

#: The central body of every geocentric third-body model: perturbing a body by
#: itself is not a perturbation, so this name is refused.
CENTRAL_BODY = "earth"


@dataclass(frozen=True)
class PerturbingBody:
    """One third body: its name, its gravitational parameter and where that
    number came from.

    The catalogue entries are the *model's* numbers, so the provenance travels
    with them: :class:`~orbitopt.environment.third_body.ThirdBodyGravityModel`
    builds a :class:`~orbitopt.data_provenance.DataSource` for the GM it uses
    out of these fields rather than inventing one."""

    name: str
    gm_m3_s2: float
    provenance: str
    source: str
    accuracy: str = ""

    def gm_data_source(self) -> DataSource:
        return DataSource(item=f"gm_{self.name}", provenance=self.provenance,
                          source=self.source, accuracy=self.accuracy)


_IAU_GM_SOURCE = ("IAU 2010 'Constants for Solar System and Polar Motion' (Will et al. 2010), "
                  "Table 1; GM values as reproduced by JPL Solar System Dynamics")
_DE440_GM_SOURCE = "JPL Solar System Dynamics planetary/DE440 gravitational parameters"

#: Every body a third-body model may perturb with, keyed by lower-case name.
#: The Earth is absent on purpose (it is the central body); the Moon's GM is
#: the lunar laser ranging value and carries a visibly larger uncertainty than
#: the planetary ones.
PERTURBING_BODIES: Mapping[str, PerturbingBody] = {
    body.name: body for body in (
        PerturbingBody("sun", 1.327124400419e20, "official", _DE440_GM_SOURCE,
                       "1e-9 relative"),
        PerturbingBody("moon", 4.9028000661e12, "official", _DE440_GM_SOURCE,
                       "1.5e-4 relative (lunar GM from lunar laser ranging)"),
        PerturbingBody("mercury", 2.2032e13, "official", _IAU_GM_SOURCE, "1e-5 relative"),
        PerturbingBody("venus", 3.24859e14, "official", _IAU_GM_SOURCE, "1e-6 relative"),
        PerturbingBody("mars", 4.282837e13, "official", _IAU_GM_SOURCE, "1e-7 relative"),
        PerturbingBody("jupiter", 1.26686534e17, "official", _IAU_GM_SOURCE, "1e-8 relative"),
        PerturbingBody("saturn", 3.7931187e16, "official", _IAU_GM_SOURCE,
                       "1.5e-4 relative (GM depends on ring-mass partition)"),
        PerturbingBody("uranus", 5.793939e15, "official", _IAU_GM_SOURCE, "1e-6 relative"),
        PerturbingBody("neptune", 6.836529e15, "official", _IAU_GM_SOURCE, "1e-4 relative"),
    )
}

#: The two bodies that dominate every geocentric third-body budget.
LUNISOLAR_BODIES = ("sun", "moon")

#: The planets, in outward order -- the tail of the third-body budget, worth
#: 1e-9 m/s^2 at LEO but free once the machinery exists.
PLANET_BODIES = ("mercury", "venus", "mars", "jupiter", "saturn", "uranus", "neptune")


def known_bodies() -> tuple[str, ...]:
    """Every body a third-body model may be built for, sorted."""
    return tuple(sorted(PERTURBING_BODIES))


def require_perturbing_body(body: object, where: str) -> PerturbingBody:
    """The catalogue entry for ``body``, lower-cased and stripped.

    Fails closed: an unknown name and the central body both raise
    :class:`~orbitopt.environment.errors.EphemerisContractError` naming the
    known set, because a silent typo ('earth', 'earht') would otherwise be
    evaluated as a real acceleration."""
    name = str(body).strip().lower()
    if name == CENTRAL_BODY:
        raise EphemerisContractError(
            f"{where}: 'earth' is the central body of a geocentric third-body model, not a perturber")
    if name not in PERTURBING_BODIES:
        raise EphemerisContractError(
            f"{where}: unknown third body {body!r}; known bodies are {known_bodies()}")
    return PERTURBING_BODIES[name]


@runtime_checkable
class EphemerisProvider(Protocol):
    """What a third-body model needs from a position source.

    ``position_m(body, epoch_mjd2000)`` returns the body's geocentric position
    in metres in ``frame`` (GCRS in practice) and must itself fail closed on an
    epoch outside the provider's range or an undeliverable body.
    ``epoch_range_mjd2000`` is ``None`` only for a provider that genuinely
    claims no bound (a live SPICE feed, say); the model then declares an
    unbounded epoch domain *and says so in its note*, so an undeclared range
    never reads as a silent pass. ``accuracy_note`` is one honest sentence on
    the position error -- the model quotes it verbatim in its own accuracy
    claim, because the force cannot be better than the position driving it."""

    provider_id: str
    frame: str
    bodies: tuple[str, ...]
    fidelity: str
    epoch_range_mjd2000: tuple[float, float] | None
    accuracy_note: str

    def position_m(self, body: str, epoch_mjd2000: float) -> tuple[float, float, float]: ...

    def provenance(self) -> tuple[DataSource, ...]: ...


def require_ephemeris_provider(provider: object, where: str) -> EphemerisProvider:
    """Check a provider's declared metadata and return it.

    ``isinstance`` against the runtime-checkable protocol only proves the
    methods exist, so the declared metadata is checked too: the frame must be
    inertial and GCRS (the one frame third-body models here state themselves
    in) and the bodies must be catalogue members."""
    if not isinstance(provider, EphemerisProvider):
        raise EphemerisContractError(
            f"{where}: {type(provider).__name__} is not an EphemerisProvider (needs provider_id, "
            "frame, bodies, fidelity, epoch_range_mjd2000, accuracy_note, position_m, provenance)")
    require_inertial_frame(provider.frame, f"{where} ({provider.provider_id})")
    if provider.frame != "GCRS":
        raise EphemerisContractError(
            f"{where}: ephemeris {provider.provider_id} delivers {provider.frame}; third-body models "
            "state themselves in GCRS, so convert the provider (orbitopt.flightlab.frames) or wrap it")
    if provider.fidelity not in ("analytic", "high-fidelity"):
        raise EphemerisContractError(
            f"{where}: ephemeris {provider.provider_id} declares fidelity {provider.fidelity!r}; a "
            "position source is either an analytic fit or a numerical ephemeris")
    for name in provider.bodies:
        require_perturbing_body(name, f"{where} ({provider.provider_id})")
    rng = provider.epoch_range_mjd2000
    if rng is not None:
        lo, hi = (float(b) for b in rng)
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
            raise EphemerisContractError(
                f"{where}: ephemeris {provider.provider_id} epoch range {rng!r} is not an ordered, "
                "finite pair")
    return provider


def _clean_position(position: Sequence[float], body: str, provider_id: str) -> tuple[float, float, float]:
    """Validate what a provider handed back: three finite metres."""
    components = tuple(position)
    if len(components) != 3:
        raise EphemerisContractError(
            f"ephemeris {provider_id}: position of {body} must have 3 components, got {len(components)}")
    try:
        values = tuple(float(c) for c in components)
    except (TypeError, ValueError) as exc:
        raise EphemerisContractError(
            f"ephemeris {provider_id}: position of {body} is not numeric: {components!r}"
        ) from exc
    if not all(math.isfinite(c) for c in values):
        raise EphemerisContractError(f"ephemeris {provider_id}: position of {body} is not finite: {values}")
    return values


def _require_deliverable(provider: EphemerisProvider, body: str) -> str:
    name = require_perturbing_body(body, f"ephemeris {provider.provider_id}").name
    if name not in provider.bodies:
        raise EphemerisContractError(
            f"ephemeris {provider.provider_id} does not deliver body {name!r}; it covers "
            f"{tuple(provider.bodies)}")
    return name


def _require_in_range(provider: EphemerisProvider, epoch_mjd2000: float) -> float:
    t = float(epoch_mjd2000)
    if not math.isfinite(t):
        raise EphemerisContractError(
            f"ephemeris {provider.provider_id}: epoch_mjd2000 must be finite, got {epoch_mjd2000!r}")
    rng = provider.epoch_range_mjd2000
    if rng is not None and not (rng[0] <= t <= rng[1]):
        raise ValidityViolationError(
            f"ephemeris {provider.provider_id}: epoch {t:.6f} (MJD2000) is outside the fitted range "
            f"[{rng[0]:.6f}, {rng[1]:.6f}]; the elements of this fit mean nothing outside it")
    return t


# ---------------------------------------------------------------------------
# the shared Keplerian machinery
# ---------------------------------------------------------------------------

_DEG = math.pi / 180.0
_OBLIQUITY_RAD = J2000_OBLIQUITY_DEG * _DEG


def _solve_kepler(mean_anomaly_rad: float, e: float) -> float:
    """Eccentric anomaly from the classical Newton iteration of Kepler's
    equation, converged to 1e-13 rad (the published fit's own tolerance is
    1e-6 deg, four orders coarser, so this is never the limiting step)."""
    m = math.fmod(mean_anomaly_rad, 2.0 * math.pi)
    if m > math.pi:
        m -= 2.0 * math.pi
    elif m < -math.pi:
        m += 2.0 * math.pi
    energy = m + e * math.sin(m)
    for _ in range(50):
        delta = (m - (energy - e * math.sin(energy))) / (1.0 - e * math.cos(energy))
        energy += delta
        if abs(delta) < 1e-13:
            break
    return energy


def _orbital_position_m(a_m: float, e: float, incl_rad: float, argument_of_periapsis_rad: float,
                        longitude_of_ascending_node_rad: float, mean_anomaly_rad: float) -> tuple:
    """Keplerian orbit, focus at the origin: the position in metres in the
    J2000 mean equator (= GCRS).

    The rotation is the one published with the elements (``Rz(-node)
    Rx(-incl) Rz(-argperi)`` applied to the orbital-plane vector), followed by
    the J2000 obliquity rotation to the equatorial frame. Both are element
    conventions, not our choice -- the elements are fitted in the ecliptic."""
    eccentric = _solve_kepler(mean_anomaly_rad, e)
    x_orb = a_m * (math.cos(eccentric) - e)
    y_orb = a_m * math.sqrt(1.0 - e * e) * math.sin(eccentric)
    cw, sw = math.cos(argument_of_periapsis_rad), math.sin(argument_of_periapsis_rad)
    cn, sn = math.cos(longitude_of_ascending_node_rad), math.sin(longitude_of_ascending_node_rad)
    ci, si = math.cos(incl_rad), math.sin(incl_rad)
    x_ecl = ((cw * cn - sw * sn * ci) * x_orb + (-sw * cn - cw * sn * ci) * y_orb)
    y_ecl = ((cw * sn + sw * cn * ci) * x_orb + (-sw * sn + cw * cn * ci) * y_orb)
    z_ecl = (sw * si) * x_orb + (cw * si) * y_orb
    return (x_ecl,
            math.cos(_OBLIQUITY_RAD) * y_ecl - math.sin(_OBLIQUITY_RAD) * z_ecl,
            math.sin(_OBLIQUITY_RAD) * y_ecl + math.cos(_OBLIQUITY_RAD) * z_ecl)


def _wrap_degrees(angle_deg: float) -> float:
    """The same angle in [-180, 180] deg, the range the published Kepler
    solution is specified for."""
    return math.fmod(angle_deg + 180.0, 360.0) - 180.0


#: JPL Solar System Dynamics Table 1: Keplerian elements and their rates, mean
#: ecliptic and equinox of J2000, fitted over 1800 AD - 2050 AD. Order:
#: ``a [au, au/cy], e [-, /cy], I [deg, deg/cy], L [deg, deg/cy],
#: longitude of perihelion [deg, deg/cy], longitude of the node [deg, deg/cy]``.
#: The table carries the Earth-*Moon barycentre* rather than the Earth, and the
#: Sun has no row of its own: both come out of the barycentre row (see
#: :meth:`AnalyticalKeplerianEphemeris.position_m`).
JPL_KEPLERIAN_ELEMENTS: Mapping[str, tuple[float, ...]] = {
    "mercury": (0.38709927, 0.00000037, 0.20563593, 0.00001906, 7.00497902, -0.00594749,
                252.25032350, 149472.67411175, 77.45779628, 0.16047689, 48.33076593, -0.12534081),
    "venus": (0.72333566, 0.00000390, 0.00677672, -0.00004107, 3.39467605, -0.00078890,
              181.97909950, 58517.81538729, 131.60246718, 0.00268329, 76.67984255, -0.27769418),
    "earth_moon_barycentre": (1.00000261, 0.00000562, 0.01671123, -0.00004392, -0.00001531,
                              -0.01294668, 100.46457166, 35999.37244981, 102.93768193, 0.32327364,
                              0.0, 0.0),
    "mars": (1.52371034, 0.00001847, 0.09339410, 0.00007882, 1.84969142, -0.00813131,
             -4.55343205, 19140.30268499, -23.94362959, 0.44441088, 49.55953891, -0.29257343),
    "jupiter": (5.20288700, -0.00011607, 0.04838624, -0.00013253, 1.30439695, -0.00183714,
                34.39644051, 3034.74612775, 14.72847983, 0.21252668, 100.47390909, 0.20469106),
    "saturn": (9.53667594, -0.00125060, 0.05386179, -0.00050991, 2.48599187, 0.00193609,
               49.95424423, 1222.49362201, 92.59887831, -0.41897216, 113.66242448, -0.28867794),
    "uranus": (19.18916464, -0.00196176, 0.04725744, -0.00004397, 0.77263783, -0.00242939,
               313.23810451, 428.48202785, 170.95427630, 0.40805281, 74.01692503, 0.04240589),
    "neptune": (30.06992276, 0.00026291, 0.00859048, 0.00005105, 1.77004347, 0.00035372,
                -55.12002969, 218.45945325, 44.96476227, -0.32241464, 131.78422574, -0.00508664),
}

#: Mean orbital elements of the Moon about the Earth, in the *same* layout as
#: the planetary rows above (mean ecliptic and equinox of J2000), with the
#: semi-major axis already in metres and no secular trend claimed for ``a``,
#: ``e`` or ``I``. The four rates are the canonical lunar mean rates (Meeus,
#: Astronomical Algorithms, 2nd ed., eqs. 47.1-47.7; the perigee is
#: ``varpi = L' - M'``: 218.3164477 - 134.9633964 deg at J2000, rate
#: 481267.8812342 - 477198.8675055 = 4069.0137287 deg/cy), and they reproduce
#: the two published rates this set does not store: mean argument of latitude
#: ``F = L - node`` -> 483202.0176 deg/cy against Meeus's 483202.0175, and mean
#: anomaly ``l = L - varpi`` -> 477198.8676 against Meeus's 477198.8675 -- the
#: test suite asserts both, which is what makes these mean elements rather than
#: a guess. They imply the canonical periods to 1e-5: draconitic month
#: 27.21222 d, anomalistic month 27.55455 d, mean-longitude (tropical) month
#: 27.32158 d, 18.61-yr regression of the nodes.
LUNAR_MEAN_ELEMENTS = (384399.0e3, 0.0, 0.0549, 0.0, 5.145, 0.0,
                       218.3162, 481267.8813, 83.3530513, 4069.0137287, 125.0445, -1934.1363)


class AnalyticalKeplerianEphemeris:
    """Stdlib Keplerian fallback ephemeris, JPL Table 1 (1800-2050).

    The Sun and the planets come from the published Keplerian fit, with its
    published accuracy: 0.003 deg in longitude for the Earth, 0.013 deg for
    Neptune, up to 0.17 deg and 1.5e6 km for Saturn. The Moon is a precessing
    *mean* orbit (no evection, no variation, no annual equation), so it is the
    weakest entry here by an order of magnitude -- up to ~2 deg, ~13,000 km:
    an acceleration accurate to a few percent, which is what a fallback is for.
    Anything better is :class:`CallableEphemeris` over DE4xx/SPICE, which the
    metadata ladder rewards with ``fidelity='high-fidelity'``.

    Two documented simplifications beyond the fit's own error: geocentric
    positions are reduced through the Earth-*Moon* barycentre the published
    table carries, ignoring the ~4700 km offset of the Earth from it (6 arcsec
    of direction, well inside the fit's own 20 arcsec), and the lunar elements
    are held against the J2000 ecliptic, so precession of the equinox between
    date and J2000 (up to 0.4 deg over the fitted window) is left out.

    The wide-range JPL table (3000 BC - 3000 AD) is deliberately *not*
    implemented: it needs the extra periodic terms of its Table 2b, and a
    provider whose claimed range exceeds its implemented terms would be the
    kind of metadata that lies.
    """

    def __init__(self, bodies: Sequence[str] = LUNISOLAR_BODIES,
                 provider_id: str = "analytic-keplerian-jpl-1800-2050"):
        self.provider_id = str(provider_id)
        self.frame = "GCRS"
        self.fidelity = "analytic"
        self.epoch_range_mjd2000 = JPL_TABLE1_EPOCH_RANGE_MJD2000
        wanted = tuple(dict.fromkeys(str(b).strip().lower() for b in bodies)) or LUNISOLAR_BODIES
        for name in wanted:
            require_perturbing_body(name, f"ephemeris {self.provider_id}")
            if _element_row(name) not in JPL_KEPLERIAN_ELEMENTS and name != "moon":
                raise EphemerisContractError(
                    f"ephemeris {self.provider_id}: no Keplerian elements implemented for {name!r}")
        self.bodies = wanted
        self.accuracy_note = ("planets and Sun to 0.003-0.17 deg (published JPL Table 1 fit errors, "
                              "1800-2050); Moon is a mean orbit without periodic terms, ~2 deg / 13,000 km")

    # -- protocol ----------------------------------------------------------
    def position_m(self, body: str, epoch_mjd2000: float) -> tuple[float, float, float]:
        """Geocentric position of ``body`` at ``epoch_mjd2000``, in metres.

        The Sun is the negated Earth-Moon-barycentre heliocentric vector, and a
        planet is its own heliocentric vector minus that same barycentre vector:
        the published table carries the barycentre, and the ~4700 km offset of
        the Earth from it is 1e-7 rad of direction against a fit good to at best
        1e-4 rad, so the shortcut is invisible next to the elements' own error.
        """
        name = _require_deliverable(self, body)
        t = _require_in_range(self, epoch_mjd2000)
        # UTC label used as the fit's TDB argument: the <= 69 s TT-UTC offset
        # moves the Moon by < 0.01 deg, far inside the fit's own error
        centuries = (t - _J2000_MJD2000) / 36525.0
        if name == "moon":
            return _row_position_m(LUNAR_MEAN_ELEMENTS, centuries, 1.0)
        barycentre = _row_position_m(JPL_KEPLERIAN_ELEMENTS[_BARYCENTRE_ROW], centuries, AU_M)
        if name == "sun":
            return tuple(-c for c in barycentre)
        heliocentric = _row_position_m(JPL_KEPLERIAN_ELEMENTS[name], centuries, AU_M)
        return tuple(h - b for h, b in zip(heliocentric, barycentre))

    def provenance(self) -> tuple[DataSource, ...]:
        sources = [
            DataSource(item="keplerian_elements_1800_2050", provenance="official",
                       source="JPL Solar System Dynamics, 'Approximate Positions of the Planets' "
                              "(Standish & Williams, 1992), Table 1, mean ecliptic and equinox of J2000",
                       accuracy="lambda 10-600 arcsec, phi 1-25 arcsec, range 1000-1,500,000 km by body",
                       as_of="2050 (end of the fitted interval)"),
            DataSource(item="j2000_ecliptic_obliquity", provenance="official",
                       source=f"JPL Solar System Dynamics, same page: obliquity at J2000 = "
                              f"{J2000_OBLIQUITY_DEG} deg", accuracy="6 decimal places as published",
                       as_of="J2000.0"),
            DataSource(item="astronomical_unit", provenance="official",
                       source="IAU 2012 resolution B2: 149597870700 m, exact", as_of="2012"),
            DataSource(item="geocentric_reduction_via_em_barycentre", provenance="derived",
                       source="heliocentric positions of the published fit reduced to the Earth-Moon "
                              "barycentre (Sun = -(barycentre)); the ~4700 km offset of the Earth from "
                              "it is neglected",
                       accuracy="6 arcsec of direction"),
        ]
        if "moon" in self.bodies:
            sources.append(DataSource(
                item="lunar_mean_orbit", provenance="public_estimate",
                source="Canonical mean orbital elements of the Moon (a = 384399 km, e = 0.0549, "
                       "I = 5.145 deg; mean longitude 218.3162 deg at 481267.8813 deg/cy, node "
                       "125.0445 deg at -1934.1363 deg/cy, longitude of perigee 83.3530513 deg at "
                       "+4069.0137 deg/cy, Meeus L' - M'), mean ecliptic and equinox of J2000",
                accuracy="mean orbit only: evection 1.27 deg, variation 0.66 deg and annual equation "
                         "0.19 deg in longitude omitted, so up to ~2 deg (~13,000 km); precession of "
                         "the equinox neglected", as_of="J2000.0"))
        return tuple(sources)


class CallableEphemeris:
    """The high-precision seam: one callable over DE4xx / SPICE / any ephemeris.

    ``position`` is called as ``position(body, epoch_mjd2000)`` and must return
    the geocentric body position in metres in GCRS -- exactly what a
    ``spkpos(..., 'GCRS')`` call returns, so wrapping E18/E19's kernel is a
    one-liner. The provider forwards the frame/fidelity/accuracy declaration it
    is built with, which is the point: a run whose ephemeris is DE440 gets
    ``fidelity='high-fidelity'`` and the kernel's own epoch range and accuracy
    in its force-model metadata, while a fallback provider cannot borrow that
    ladder rung.

    ``epoch_range_mjd2000=None`` is legal and means "this source does not
    declare a range" (a live kernel that can be regenerated, say); the model
    then declares unbounded epochs with a note, never a silent pass.
    """

    def __init__(self, position: Callable[[str, float], Sequence[float]], *, provider_id: str,
                 bodies: Sequence[str] = LUNISOLAR_BODIES, epoch_range_mjd2000: tuple | None = None,
                 accuracy_note: str = "", source: str = "", as_of: str = "",
                 provenance_kind: str = "official", fidelity: str = "high-fidelity"):
        if not callable(position):
            raise EphemerisContractError(
                f"ephemeris {provider_id!r}: position must be callable(body, epoch_mjd2000)")
        self._position = position
        self.provider_id = str(provider_id)
        self.frame = "GCRS"
        if fidelity not in ("analytic", "high-fidelity"):
            raise EphemerisContractError(
                f"ephemeris {self.provider_id}: fidelity {fidelity!r} must be 'analytic' or "
                "'high-fidelity'")
        if provenance_kind not in PROVENANCES:
            raise EphemerisContractError(
                f"ephemeris {self.provider_id}: provenance_kind {provenance_kind!r} not in {PROVENANCES}")
        self.fidelity = fidelity
        wanted = tuple(dict.fromkeys(str(b).strip().lower() for b in bodies))
        if not wanted:
            raise EphemerisContractError(
                f"ephemeris {self.provider_id}: bodies must name at least one perturber")
        for name in wanted:
            require_perturbing_body(name, f"ephemeris {self.provider_id}")
        self.bodies = wanted
        if epoch_range_mjd2000 is not None:
            pair = tuple(epoch_range_mjd2000)
            if len(pair) != 2:
                raise EphemerisContractError(
                    f"ephemeris {self.provider_id}: epoch_range_mjd2000 must be a (min, max) pair")
            epoch_range_mjd2000 = (float(pair[0]), float(pair[1]))
        self.epoch_range_mjd2000 = epoch_range_mjd2000
        self.accuracy_note = str(accuracy_note)
        self._source = str(source) or f"callable ephemeris {self.provider_id}"
        self._as_of = str(as_of)
        self._provenance_kind = provenance_kind

    def position_m(self, body: str, epoch_mjd2000: float) -> tuple[float, float, float]:
        name = _require_deliverable(self, body)
        t = _require_in_range(self, epoch_mjd2000)
        return _clean_position(self._position(name, t), name, self.provider_id)

    def provenance(self) -> tuple[DataSource, ...]:
        return (DataSource(item=f"ephemeris_{self.provider_id}", provenance=self._provenance_kind,
                           source=self._source, accuracy=self.accuracy_note, as_of=self._as_of),)


class FixedPositionEphemeris:
    """Frozen snapshot positions: one position per body, epoch-independent.

    For tests, unit checks and sensitivity runs, and for a caller who has
    already read one ephemeris and wants to propagate against a fixed third
    body. It is honest about what it is: ``accuracy_note`` says the positions
    are frozen, the epoch range it declares defaults to unbounded (a snapshot
    is not a theory of the body's motion, so it cannot claim a fitted
    interval), and ``fidelity`` stays ``analytic`` -- a frozen position is the
    lowest-fidelity source there is, not a high-fidelity one.
    """

    def __init__(self, positions: Mapping[str, Sequence[float]], *, provider_id: str = "fixed-positions",
                 epoch_range_mjd2000: tuple | None = None, accuracy_note: str = "positions frozen at "
                 "construction; no time dependence", source: str = "caller-supplied snapshot"):
        self.provider_id = str(provider_id)
        self.frame = "GCRS"
        self.fidelity = "analytic"
        self.epoch_range_mjd2000 = epoch_range_mjd2000
        self.accuracy_note = str(accuracy_note)
        self._source = str(source)
        self._positions: dict[str, tuple[float, float, float]] = {}
        for name, position in positions.items():
            clean = require_perturbing_body(name, f"ephemeris {self.provider_id}")
            self._positions[clean.name] = _clean_position(position, clean.name, self.provider_id)
        if not self._positions:
            raise EphemerisContractError(f"ephemeris {self.provider_id}: no positions given")
        self.bodies = tuple(sorted(self._positions))

    def position_m(self, body: str, epoch_mjd2000: float) -> tuple[float, float, float]:
        name = _require_deliverable(self, body)
        _require_in_range(self, epoch_mjd2000)
        return self._positions[name]

    def provenance(self) -> tuple[DataSource, ...]:
        return (DataSource(item=f"positions_{self.provider_id}", provenance="illustrative",
                           source=self._source, accuracy=self.accuracy_note),)


# ---------------------------------------------------------------------------
# internals
# ---------------------------------------------------------------------------

_BARYCENTRE_ROW = "earth_moon_barycentre"


def _element_row(name: str) -> str:
    """Which row of the published element table carries a body's position."""
    return _BARYCENTRE_ROW if name == "sun" else name


def _row_position_m(row: Sequence[float], centuries: float, length_unit: float) -> tuple[float, ...]:
    """One Keplerian row, carried forward ``centuries`` Julian centuries from
    J2000, evaluated as the position in metres in the J2000 mean equator.

    ``length_unit`` is what the row's semi-major axis is measured in (``AU_M``
    for the published planetary fit, ``1.0`` for the lunar metre), which is the
    only unit difference between the two element sets this module carries.
    """
    a, a_dot, e, e_dot, incl, incl_dot, mean_longitude, mean_longitude_dot, longitude_of_periapsis, \
        periapsis_dot, node, node_dot = row
    varpi = longitude_of_periapsis + periapsis_dot * centuries
    node_deg = node + node_dot * centuries
    return _orbital_position_m((a + a_dot * centuries) * length_unit, e + e_dot * centuries,
                               (incl + incl_dot * centuries) * _DEG,
                               (varpi - node_deg) * _DEG, node_deg * _DEG,
                               _wrap_degrees(mean_longitude + mean_longitude_dot * centuries - varpi)
                               * _DEG)


__all__ = ["AU_M", "AnalyticalKeplerianEphemeris", "CENTRAL_BODY", "CallableEphemeris",
           "EphemerisProvider", "FixedPositionEphemeris", "JPL_KEPLERIAN_ELEMENTS",
           "JPL_TABLE1_EPOCH_RANGE_MJD2000", "J2000_OBLIQUITY_DEG", "LUNAR_MEAN_ELEMENTS",
           "LUNISOLAR_BODIES", "PERTURBING_BODIES", "PLANET_BODIES", "PerturbingBody",
           "known_bodies", "require_ephemeris_provider", "require_perturbing_body"]
