"""E20-12: qualification of the foundation reference adapters (E20-11, #589).

E20-11 qualified the adapters' *gate* -- every refusal they make before
dispatch. This module qualifies their *numbers*, against four things that are
not the adapters:

1. **analytic two-body cases.** The adapter's direct+indirect kernel against
   the exact closed form of the same definition on the body axis and in the
   transverse plane (evaluated in 60-digit decimal), and against the closed-form
   tidal field that is its ``|r|/|r_k| -> 0`` limit; the Kepler core behind
   :class:`NbodyKeplerPointMassBackend` against a classical-elements propagator
   written in this file, itself anchored on an exact circular state and on period
   return.
2. **independently calculated frame and time conversions.** The ECLIPJ2000
   rotation against a matrix assembled column by column from the physical
   definition of the two frames; ``utc_mjd2000_to_tdb_seconds`` against SPICE's
   own ephemeris time as recorded in
   ``tests/data/e20_12_adapter_qualification.json`` (see
   ``scripts/e20_12_freeze_reference.py``), and against a transcription of the
   published leap-second table at its boundaries.
3. **independently configured propagation and ephemeris observables.** The
   adapter model against the contract's own Battin-grouped model over E20-03's
   analytic ephemeris; a LEO orbit integrated twice by an RK4 written here --
   driven by the adapter models, by the contract models, and by no third body at
   all -- so the tidal signature is measured, not asserted; published almanac
   numbers (perihelion/aphelion distance, the Moon's perigee/apogee bounds, the
   lunisolar tide ratio) bounding what the adapters deliver.
4. **frozen tolerances, missing data, coverage boundaries.** Every comparison
   names an entry of :data:`TOLERANCES`, and a guard test enforces that the table
   and :data:`QUALIFICATION_CHECKS` agree, so a tolerance cannot be loosened by
   forgetting a check or added without one. Refusals are exercised at their exact
   edges: inclusive coverage endpoints, a window one nanosecond too wide, a probe
   state one metre under its plausibility floor, a data gap inside a covered
   window.

Live tudatpy checks -- the two concrete backends against the recorded SPICE truth
-- skip without the library, as everywhere else in the package.
"""
import json
import math
from datetime import datetime, timedelta, timezone
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np
import pytest

from orbitopt.data_provenance import DataSource
from orbitopt.dynamics.nbody_gpu import propagate_kepler_batch
from orbitopt.environment import (
    ContractRegistrationError, EnvironmentSample, ForceModelRegistry, ForceModelStack,
    POSITION_UNITS, ReferenceThirdBodyModel, UnitContractError,
    ValidityViolationError, ecliptic_to_equatorial, foundation_models,
    validate_backend)
from orbitopt.environment.adapters import third_body_direct_acceleration as adapter_direct
from orbitopt.environment.ephemerides import (J2000_OBLIQUITY_DEG,
                                             AnalyticalKeplerianEphemeris)
from orbitopt.environment.third_body import ThirdBodyGravityModel
from orbitopt.environment.third_body import third_body_direct_acceleration as contract_direct
from orbitopt.timescales import (TT_MINUS_TAI_S, tai_minus_utc, tdb_minus_tt,
                                 tdb_seconds_to_utc_mjd2000,
                                 utc_datetime_to_mjd2000,
                                 utc_mjd2000_to_tdb_seconds, utc_mjd2000_to_tt_seconds)

#: The frozen SPICE reference recorded by ``scripts/e20_12_freeze_reference.py``.
REFERENCE_FILE = Path(__file__).parent / "data" / "e20_12_adapter_qualification.json"

MU_EARTH = 3.986004418e14  # m^3/s^2, EGM96 normalisation constant
MU_MOON = 4.9028000661e12  # m^3/s^2, JPL DE440 (the adapters' catalogue value)
MU_SUN = 1.327124400419e20  # m^3/s^2, JPL DE440
AU = 1.495978707e11  # m, IAU 2012 nominal astronomical unit

#: Published almanac facts, transcribed by hand: NASA's Planetary Fact Sheet for
#: the Earth's perihelion/aphelion distances and Wikipedia/NASA lunar apsis
#: extremes, and the textbook ratio of lunar to solar tide at LEO.
PERIHELION_DISTANCE_M = 1.470984e11
APHELION_DISTANCE_M = 1.520982e11
LUNAR_PERIGEE_MIN_M = 3.564e8
LUNAR_APOGEE_MAX_M = 4.067e8
LUNISOLAR_TIDE_RATIO = 2.18

#: The obliquity that DEFINES the SPICE frame ECLIPJ2000: 84381.448 arcseconds,
#: the IAU 1976 value (NAIF frames required reading). The recorded SPICE states
#: carry it too: the angle between their ecliptic and equatorial y-z components.
OBLIQUITY_J2000_ARCSEC = 84381.448
#: Earth's mean obliquity at J2000 in the IAU 2006 precession model, 84381.406
#: arcseconds -- the value JPL's Keplerian-elements page rounds to 23.43928 deg
#: for its own mean ecliptic, which E20-03 discloses. It is NOT ECLIPJ2000's
#: constant: the two differ by 0.042 arcsec, 30 km at 1 au.
OBLIQUITY_IAU2006_ARCSEC = 84381.406

# ---------------------------------------------------------------------------
# frozen tolerances
# ---------------------------------------------------------------------------

#: Every numeric comparison in this module names one entry. Kinds:
#: ``"relative"`` (difference over reference magnitude), ``"absolute"`` (metres
#: or seconds), ``"band"`` (an inclusive interval, for a physical observable
#: rather than a difference), ``"minimum"`` (a separation at least this large).
#:
#: Each value is the limit this qualification was accepted at. Loosening one is
#: a deliberate act with a reason in its commit message, never a way to turn a
#: red test green; the test that uses a tolerance asserts the measured margin, so
#: a drift shows up as a number and not as a silent pass.
TOLERANCES = {
    "adapter_kernel_vs_decimal60": ("relative", 1e-10),
    "adapter_vs_contract_literal": ("relative", 1e-12),
    "adapter_vs_contract_battin": ("relative", 1e-8),
    "adapter_vs_tidal_analytic": ("relative", 5e-5),
    "ecliptic_rotation_vs_matrix": ("relative", 1e-14),
    "rotation_is_orthonormal": ("absolute", 1e-14),
    "obliquity_between_modules": ("absolute", 5e-6),
    "kepler_period_return": ("relative", 1e-10),
    "kepler_invariants": ("relative", 1e-12),
    "kepler_core_vs_independent": ("relative", 1e-8),
    "time_vs_spice_et": ("absolute", 2e-3),
    "time_vs_published_table": ("absolute", 1e-6),
    "time_round_trip": ("absolute", 1e-6),
    "time_tdb_minus_tt_bound": ("absolute", 1.658e-3),
    "frame_vs_recorded_rotated": ("absolute", 5e2),
    "frame_vs_recorded_same_frame": ("relative", 1e-9),
    "recorded_state_round_trip": ("relative", 1e-9),
    "almanac_sun_distance": ("relative", 5e-3),
    "tide_ratio_at_leo": ("band", (1.7, 2.9)),
    "propagation_force_paths": ("absolute", 1e-2),
    "tidal_signature": ("band", (1.0, 2.0e4)),
    "live_two_body_vs_independent_kepler": ("absolute", 1.0),
    "live_backend_vs_recorded": ("relative", 1e-8),
    "live_69s_guard": ("minimum", 5e4),
}

#: The checks this module runs, with the kind of limit each must name. The guard
#: test enforces that this registry and :data:`TOLERANCES` agree in both
#: directions, so the frozen table can neither grow a tolerance without a check
#: nor lose one that is still being used.
QUALIFICATION_CHECKS = (
    ("adapter_kernel_vs_decimal60", "relative"),
    ("adapter_vs_contract_literal", "relative"),
    ("adapter_vs_contract_battin", "relative"),
    ("adapter_vs_tidal_analytic", "relative"),
    ("ecliptic_rotation_vs_matrix", "relative"),
    ("rotation_is_orthonormal", "absolute"),
    ("obliquity_between_modules", "absolute"),
    ("kepler_period_return", "relative"),
    ("kepler_invariants", "relative"),
    ("kepler_core_vs_independent", "relative"),
    ("time_vs_spice_et", "absolute"),
    ("time_vs_published_table", "absolute"),
    ("time_round_trip", "absolute"),
    ("time_tdb_minus_tt_bound", "absolute"),
    ("frame_vs_recorded_rotated", "absolute"),
    ("frame_vs_recorded_same_frame", "relative"),
    ("recorded_state_round_trip", "relative"),
    ("almanac_sun_distance", "relative"),
    ("tide_ratio_at_leo", "band"),
    ("propagation_force_paths", "absolute"),
    ("tidal_signature", "band"),
    ("live_two_body_vs_independent_kepler", "absolute"),
    ("live_backend_vs_recorded", "relative"),
    ("live_69s_guard", "minimum"),
)


def _tolerance(check):
    """The frozen limit of one check, guarding that the check was given the kind
    of limit it is registered as."""
    kind, value = TOLERANCES[check]
    declared = dict(QUALIFICATION_CHECKS)[check]
    assert kind == declared, f"{check}: tolerance kind {kind!r} != registered {declared!r}"
    return value


def _band(check):
    kind, value = TOLERANCES[check]
    assert kind == "band" and dict(QUALIFICATION_CHECKS)[check] == "band", f"{check}: no band"
    return value


# ---------------------------------------------------------------------------
# independent helpers -- deliberately not orbitopt code
# ---------------------------------------------------------------------------

def _ecliptic_to_equatorial_matrix():
    """The ECLIPJ2000 -> mean-equatorial rotation, assembled column by column
    from the definition of the two frames rather than from a formula: they share
    x (the equinox), so column 1 is (1, 0, 0); ecliptic y is the summer solstice
    point, at right ascension 6 h and declination +eps, so column 2 is
    (0, cos eps, sin eps); the north ecliptic pole is eps from the north
    celestial pole at right ascension 18 h, so column 3 is (0, -sin eps,
    cos eps)."""
    eps = math.radians(OBLIQUITY_J2000_ARCSEC / 3600.0)
    c, s = math.cos(eps), math.sin(eps)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _rot1(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]])


def _rot3(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])


def _elements_to_state(a, e, incl, raan, argp, mean_anomaly, mu):
    """Classical elements to Cartesian state: perifocal basis rotated by
    R3(-RAAN) R1(-i) R3(-argp), Kepler's equation by Newton."""
    m = mean_anomaly % (2.0 * math.pi)
    ecc = m + e * math.sin(m)
    for _ in range(80):
        step = -(ecc - e * math.sin(ecc) - m) / (1.0 - e * math.cos(ecc))
        ecc += step
        if abs(step) < 1e-15:
            break
    b = math.sqrt(1.0 - e * e)
    nu = math.atan2(b * math.sin(ecc), math.cos(ecc) - e)
    r = a * (1.0 - e * math.cos(ecc))
    perifocal_r = np.array([r * math.cos(nu), r * math.sin(nu), 0.0])
    h_mag = math.sqrt(mu * a * (1.0 - e * e))
    perifocal_v = (mu / h_mag) * np.array([-math.sin(nu), e + math.cos(nu), 0.0])
    rot = _rot3(-raan) @ _rot1(-incl) @ _rot3(-argp)
    return rot @ perifocal_r, rot @ perifocal_v


def _kepler_propagate(r0, v0, dt, mu):
    """Propagate a two-body state by ``dt`` through the classical elements: the
    perifocal basis comes from the state itself, the mean anomaly advances
    linearly, Kepler's equation is solved by Newton. No universal anomaly and no
    Stumpff functions, which is the point -- the package's core does it the other
    way, and the two must agree."""
    r0 = np.asarray(r0, dtype=float)
    v0 = np.asarray(v0, dtype=float)
    r0n = float(np.linalg.norm(r0))
    v2 = float(v0 @ v0)
    energy = 0.5 * v2 - mu / r0n
    if energy >= 0.0:
        raise ValueError("the qualification seeds elliptic orbits only")
    a = -mu / (2.0 * energy)
    h = np.cross(r0, v0)
    h_mag = float(np.linalg.norm(h))
    eccentricity = ((v2 - mu / r0n) * r0 - float(r0 @ v0) * v0) / mu
    e = float(np.linalg.norm(eccentricity))
    if e < 1e-6:
        raise ValueError("the qualification seeds eccentric orbits only")
    p_hat = eccentricity / e
    q_hat = np.cross(h / h_mag, p_hat)
    nu0 = math.atan2(float(r0 @ q_hat), float(r0 @ p_hat))
    ecc0 = math.atan2(math.sqrt(1.0 - e * e) * math.sin(nu0), e + math.cos(nu0))
    mean = (ecc0 - e * math.sin(ecc0) + math.sqrt(mu / a ** 3) * dt) % (2.0 * math.pi)
    if mean > math.pi:
        mean -= 2.0 * math.pi
    ecc = mean + e * math.cos(mean)
    for _ in range(80):
        step = -(ecc - e * math.sin(ecc) - mean) / (1.0 - e * math.cos(ecc))
        ecc += step
        if abs(step) < 1e-15:
            break
    nu = math.atan2(math.sqrt(1.0 - e * e) * math.sin(ecc), math.cos(ecc) - e)
    r = a * (1.0 - e * math.cos(ecc))
    return (r * (math.cos(nu) * p_hat + math.sin(nu) * q_hat),
            (mu / h_mag) * (-math.sin(nu) * p_hat + (e + math.cos(nu)) * q_hat))


def _decimal_direct(body_r, mu, r):
    """The direct+indirect definition evaluated in 60-digit decimal, exactly as
    written: ``mu_k (rho/rho^3 - r_k/r_k^3)`` with ``rho = r_k - r``."""
    getcontext().prec = 60
    body = [Decimal(repr(float(c))) for c in body_r]
    probe = [Decimal(repr(float(c))) for c in r]
    rho = [body[i] - probe[i] for i in range(3)]
    rho_norm = sum(c * c for c in rho).sqrt()
    body_norm = sum(c * c for c in body).sqrt()
    mu_d = Decimal(repr(float(mu)))
    k_direct = mu_d / rho_norm ** 3
    k_indirect = -mu_d / body_norm ** 3
    return tuple(k_direct * rho[i] + k_indirect * body[i] for i in range(3))


def _tidal_field(body_r, mu, r):
    """The ``|r|/|r_k| -> 0`` limit of the third-body acceleration:
    ``mu_k/|r_k|^3 (3 (r . r_k_hat) r_k_hat - r)`` -- the quadrupole tidal field,
    exact to first order in ``|r|/|r_k|``."""
    body_r = np.asarray(body_r, dtype=float)
    r = np.asarray(r, dtype=float)
    body_n = float(np.linalg.norm(body_r))
    unit = body_r / body_n
    return (mu / body_n ** 3) * (3.0 * float(r @ unit) * unit - r)


def _reference_document():
    if not REFERENCE_FILE.exists():
        pytest.skip(f"{REFERENCE_FILE.name} is not committed; regenerate it with "
                    "`python scripts/e20_12_freeze_reference.py record`")
    return json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))


class _AnalyticBackend:
    """E20-03's published Keplerian fit declared as an ephemeris backend: the
    adapter's numbers driven by a source the adapters do not implement. The
    velocity is the published mean orbital speed perpendicular to the delivered
    position -- the gate checks its magnitude, and the third-body acceleration
    never uses it."""

    MEAN_SPEED_M_S = {"moon": 1022.0, "sun": 29780.0}

    def __init__(self, provider=None, *, bodies=("moon",)):
        self._provider = provider or AnalyticalKeplerianEphemeris(bodies=bodies)
        self.backend_id = self._provider.provider_id + "-as-backend"
        self.frame = "GCRS"
        self.center = "EARTH"
        self.length_unit = "m"
        self.coverage_mjd2000 = self._provider.epoch_range_mjd2000
        self.fidelity = "analytic"
        self.accuracy_note = ("JPL Table 1 Keplerian fit: 0.003 deg in Earth longitude, "
                              "up to ~2 deg for the mean Moon")
        self.provenance = tuple(self._provider.provenance())

    def state_at(self, body, t_mjd2000):
        key = str(body).strip().lower()
        position = np.asarray(self._provider.position_m(key, float(t_mjd2000)), dtype=float)
        speed = self.MEAN_SPEED_M_S[key]
        perpendicular = np.cross(np.array([0.0, 0.0, 1.0]), position)
        norm = float(np.linalg.norm(perpendicular))
        if norm < 1e-9:
            perpendicular = np.array([0.0, 1.0, 0.0])
            norm = 1.0
        return (tuple(float(c) for c in position),
                tuple(float(c) * speed / norm for c in perpendicular))


class _RecordedBackend:
    """The frozen SPICE states, served as a declared backend in any of the
    frame/unit combinations the adapters accept.

    It delivers a state only at a recorded epoch and refuses anywhere else: an
    ephemeris that knows four instants does not interpolate, and that refusal is
    the missing-data case this qualification wants to see propagate to the
    caller."""

    def __init__(self, doc, *, frame="ECLIPJ2000", length_unit="km", backend_id="recorded-spice"):
        if frame not in ("ECLIPJ2000", "J2000") or length_unit not in POSITION_UNITS:
            raise ValueError("test backend speaks the accepted frames and units only")
        self._epochs = {round(float(row["epoch_mjd2000"]), 6): row for row in doc["records"]}
        self._key = ("geocentric_ecliptic_j2000_m" if frame == "ECLIPJ2000"
                     else "geocentric_j2000_m")
        self._factor = POSITION_UNITS[length_unit]
        self.backend_id = backend_id
        self.frame = frame
        self.center = "EARTH"
        self.length_unit = length_unit
        self.coverage_mjd2000 = (min(self._epochs), max(self._epochs))
        self.fidelity = "high-fidelity"
        self.accuracy_note = "recorded DE440-pool SPICE states, full double precision"
        self.provenance = (DataSource(
            item="recorded_spice_states", provenance="official", source=doc["method"],
            accuracy=f"as recorded by tudatpy {doc['toolchain']['tudatpy']}",
            as_of=str(doc["generated_utc"])[:4]),)
        self.calls = []

    def state_at(self, body, t_mjd2000):
        self.calls.append((str(body), float(t_mjd2000)))
        row = self._epochs.get(round(float(t_mjd2000), 6))
        if row is None:
            raise ValidityViolationError(
                f"{self.backend_id}: epoch {t_mjd2000!r} is not one of the recorded epochs "
                f"{sorted(self._epochs)} -- this backend does not interpolate")
        state = row["bodies"][str(body).strip().lower()][self._key]
        return (tuple(float(c) / self._factor for c in state[:3]),
                tuple(float(c) / self._factor for c in state[3:]))


class _ProbeBackend:
    """One fixed state in a declared frame and unit, so a test can sit exactly on
    a plausibility boundary."""

    def __init__(self, position_m, speed_m_s, *, frame="J2000", length_unit="m",
                 backend_id="probe", coverage_mjd2000=(-100.0, 100.0), fidelity="high-fidelity",
                 accuracy_note="probe fixture", provenance=None):
        factor = POSITION_UNITS[length_unit]
        self._position = tuple(float(c) / factor for c in position_m)
        self._speed = tuple(float(c) / factor for c in speed_m_s)
        self.backend_id = backend_id
        self.frame = frame
        self.center = "EARTH"
        self.length_unit = length_unit
        self.coverage_mjd2000 = coverage_mjd2000
        self.fidelity = fidelity
        self.accuracy_note = accuracy_note
        self.provenance = provenance if provenance is not None else (DataSource(
            item="probe_fixture", provenance="illustrative", source="E20-12 test fixture",
            accuracy="exact by construction"),)

    def state_at(self, body, t_mjd2000):
        return self._position, self._speed


def _leap_second_table_independent():
    """The published leap-second table transcribed here from the IERS Bulletins as
    ``(first_utc_day_of_the_offset, delta_at_seconds)`` -- independent of
    ``orbitopt.timescales``' own table, and used to check it."""
    return (
        ("1972-01-01", 10.0), ("1972-07-01", 11.0), ("1973-01-01", 12.0), ("1974-01-01", 13.0),
        ("1975-01-01", 14.0), ("1976-01-01", 15.0), ("1977-01-01", 16.0), ("1978-01-01", 17.0),
        ("1979-01-01", 18.0), ("1980-01-01", 19.0), ("1981-07-01", 20.0), ("1982-07-01", 21.0),
        ("1983-07-01", 22.0), ("1985-07-01", 23.0), ("1988-01-01", 24.0), ("1990-01-01", 25.0),
        ("1991-01-01", 26.0), ("1992-07-01", 27.0), ("1993-07-01", 28.0), ("1994-07-01", 29.0),
        ("1996-01-01", 30.0), ("1997-07-01", 31.0), ("1999-01-01", 32.0), ("2006-01-01", 33.0),
        ("2009-01-01", 34.0), ("2012-07-01", 35.0), ("2015-07-01", 36.0), ("2017-01-01", 37.0),
    )


def _independent_tt_seconds(mjd2000_utc):
    """TT seconds past J2000 by ``datetime`` arithmetic over the transcribed table
    -- a different code path from the package's day-count formula."""
    epoch = datetime(2000, 1, 1, tzinfo=timezone.utc)
    instant = epoch + timedelta(days=float(mjd2000_utc))
    day = instant.date().isoformat()
    delta_at = [value for date, value in _leap_second_table_independent() if date <= day]
    if not delta_at:
        raise AssertionError(f"{day} precedes the published leap-second table")
    return ((instant - epoch).total_seconds() - 0.5 * 86400.0 + delta_at[-1] + TT_MINUS_TAI_S)


def _sample(t, r, frame="GCRS"):
    return EnvironmentSample(frame=frame, r_m=tuple(float(c) for c in r),
                             v_m_s=(0.0, 7.5e3, 0.0), t_mjd2000=float(t))


def _rk4_orbit(models, r0, v0, epoch0, step_s, steps):
    """An LEO orbit integrated by fourth-order Runge-Kutta with central
    two-body gravity plus an optional third-body stack, returning the state at
    every step. Independent of the package's propagators by construction."""
    def acceleration(t, r):
        r = np.asarray(r, dtype=float)
        a = -MU_EARTH * r / float(np.linalg.norm(r)) ** 3
        if models is not None:
            total = models.acceleration(_sample(t, r))
            a = a + np.asarray(total, dtype=float)
        return a

    r, v = np.array(r0, dtype=float), np.array(v0, dtype=float)
    states = [(float(epoch0), r.copy(), v.copy())]
    h = float(step_s)
    for k in range(steps):
        t = epoch0 + k * h / 86400.0
        k1r, k1v = v, acceleration(t, r)
        k2r, k2v = v + 0.5 * h * k1v, acceleration(t + 0.5 * h / 86400.0, r + 0.5 * h * k1r)
        k3r, k3v = v + 0.5 * h * k2v, acceleration(t + 0.5 * h / 86400.0, r + 0.5 * h * k2r)
        k4r, k4v = v + h * k3v, acceleration(t + h / 86400.0, r + h * k3r)
        r = r + h / 6.0 * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        v = v + h / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v)
        states.append((t + h / 86400.0, r.copy(), v.copy()))
    return states


# ---------------------------------------------------------------------------
# the frozen table is a contract on itself
# ---------------------------------------------------------------------------

def test_frozen_table_and_registry_agree():
    """No check without a frozen tolerance, no tolerance without a check, and
    each registered with the kind of limit it is frozen as: the table can be
    changed only on purpose, in one place."""
    registered = dict(QUALIFICATION_CHECKS)
    assert len(registered) == len(QUALIFICATION_CHECKS) == len(TOLERANCES)
    for name, kind in QUALIFICATION_CHECKS:
        assert name in TOLERANCES, f"{name}: check with no frozen tolerance"
        frozen_kind, frozen_value = TOLERANCES[name]
        assert frozen_kind == kind, f"{name}: registered {kind!r}, frozen {frozen_kind!r}"
        if kind == "band":
            assert frozen_value[0] < frozen_value[1], f"{name}: inverted band"
        else:
            assert frozen_value > 0.0, f"{name}: non-positive limit"


# ---------------------------------------------------------------------------
# the kernel against its own definition
# ---------------------------------------------------------------------------

_GEOMETRIES = (
    ((3.844e8, 0.0, 0.0), MU_MOON, (6.9e6, 0.0, 0.0)),
    ((3.844e8, 0.0, 0.0), MU_MOON, (0.0, 6.9e6, 0.0)),
    ((-1.471e11, 3.6e10, 0.0), MU_SUN, (6.9e6, 1.2e6, 4.4e6)),
    ((2.6e11, -8.1e10, 5.5e10), MU_SUN, (-4.1e6, -9.3e5, 2.2e6)),
    ((2.9e8, 1.4e8, -6.0e7), MU_MOON, (4.1e6, 4.1e6, 4.1e6)),
)


def _worst_relative(got, want):
    scale = max(abs(float(c)) for c in want)
    assert scale > 0.0, "degenerate reference acceleration"
    return max(abs(float(g) - float(w)) / scale for g, w in zip(got, want))


def test_adapter_kernel_is_the_decimal_definition():
    """The kernel the adapters evaluate against the same definition written in
    60-digit decimal -- the check that the double-precision rounding scheme of
    ``mu (rho/rho^3 - r_k/r_k^3)`` is a rounding scheme and not a different
    formula."""
    limit = _tolerance("adapter_kernel_vs_decimal60")
    for body, mu, r in _GEOMETRIES:
        rel = _worst_relative(adapter_direct(body, mu, r), _decimal_direct(body, mu, r))
        assert rel <= limit, f"adapter kernel vs 60-digit definition: {rel:.3g} > {limit:.0g}"


def test_adapter_kernel_matches_exact_closed_forms():
    """On the body axis and in the transverse plane the direct+indirect term
    collapses to algebra a reader can check by eye; the general geometries above
    cannot be eyeballed, these can."""
    limit = _tolerance("adapter_kernel_vs_decimal60")
    R, mu = 3.844e8, MU_MOON
    for x in (1.0e6, 6.9e6):
        got = np.array(adapter_direct((R, 0.0, 0.0), mu, (x, 0.0, 0.0)))
        want = mu * (1.0 / (R - x) ** 2 - 1.0 / R ** 2)
        assert got[1] == 0.0 and got[2] == 0.0, "axial probe must have no transverse component"
        assert abs(got[0] - want) <= limit * abs(want)
    for y in (1.0e6, 6.9e6):
        got = np.array(adapter_direct((R, 0.0, 0.0), mu, (0.0, y, 0.0)))
        rho3 = (R * R + y * y) ** 1.5
        want = np.array([mu * (R / rho3 - 1.0 / R ** 2), -mu * y / rho3, 0.0])
        assert got[2] == 0.0
        assert max(abs(g - w) for g, w in zip(got, want)) <= limit * max(abs(w) for w in want)


def test_adapter_reduces_to_the_closed_form_tidal_field():
    """The ``|r|/|r_k| -> 0`` limit of the kernel is the quadrupole tidal field,
    ``mu_k/|r_k|^3 (3 (r . r_k_hat) r_k_hat - r)``, and the leading error is
    first order in ``|r|/|r_k|``. A 5 km probe against the Moon's distance is a
    ratio of 1.3e-5, so agreement to the frozen ``5e-5`` is what the truncation
    predicts -- and the measured margin is asserted to be of that order, not
    merely under the limit."""
    limit = _tolerance("adapter_vs_tidal_analytic")
    mu = MU_MOON
    worst = 0.0
    for direction in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 1)):
        unit = np.asarray(direction, dtype=float)
        unit = unit / np.linalg.norm(unit)
        body_r = unit * 3.844e8
        r = unit * 5.0e3 * np.array([1.0, -0.4, 0.25])
        r = r / np.linalg.norm(r) * 5.0e3
        got = np.array(adapter_direct(tuple(body_r), mu, tuple(r)))
        want = _tidal_field(body_r, mu, r)
        worst = max(worst, float(np.linalg.norm(got - want)) / float(np.linalg.norm(want)))
    assert worst <= limit, f"tidal limit: {worst:.3g} > {limit:.0g}"
    assert worst > 1e-9, "a match to machine zero would mean the test cannot see the limit"


def test_adapter_kernel_matches_contract_literal_kernel():
    """The adapter's own kernel against the contract module's literal direct
    kernel -- same formula, different call convention and rounding order; the
    two must agree at the level of that reassociation."""
    limit = _tolerance("adapter_vs_contract_literal")
    for body, mu, r in _GEOMETRIES:
        rel = _worst_relative(adapter_direct(body, mu, r), contract_direct(mu, r, body))
        assert rel <= limit, f"adapter vs contract literal kernel: {rel:.3g} > {limit:.0g}"


def test_adapter_model_matches_contract_model():
    """The adapter model against the contract ``ThirdBodyGravityModel`` -- the
    Battin-grouped path against the literal one -- over E20-03's analytic
    ephemeris, so any disagreement is the model wiring, not the ephemeris."""
    limit = _tolerance("adapter_vs_contract_battin")
    provider = AnalyticalKeplerianEphemeris(bodies=("sun", "moon"))
    backend = _AnalyticBackend(provider, bodies=("sun", "moon"))
    probes = ((6771e3, 0.0, 0.0), (0.0, 7.2e6, 1.1e6), (-5.0e6, 5.0e6, -3.0e6))
    for body in ("moon", "sun"):
        adapter_model = ReferenceThirdBodyModel(body, backend, epoch_window_mjd2000=(0.0, 900.5))
        contract_model = ThirdBodyGravityModel(body, ephemeris=provider)
        assert adapter_model.metadata.frame == contract_model.metadata.frame == "GCRS"
        for t in (0.0, 300.25, 900.5):
            for r in probes:
                sample = _sample(t, r)
                rel = _worst_relative(adapter_model.acceleration(sample),
                                      contract_model.acceleration(sample))
                assert rel <= limit, f"{body} at t={t}: adapter vs contract {rel:.3g} > {limit:.0g}"


# ---------------------------------------------------------------------------
# the Kepler core against an independent propagator
# ---------------------------------------------------------------------------

def test_independent_kepler_propagator_is_anchored():
    """The propagator the qualification leans on is anchored three ways: at the
    circular limit it reproduces the closed-form circular state, its state at a
    later mean anomaly is the same state the element propagation delivers there,
    and energy and angular momentum are conserved by every step."""
    limit = _tolerance("kepler_invariants")
    mu = MU_EARTH
    a = 7.0e6
    n = math.sqrt(mu / a ** 3)
    closed_r = np.array([a * math.cos(1.0), a * math.sin(1.0), 0.0])
    closed_v = math.sqrt(mu / a) * np.array([-math.sin(1.0), math.cos(1.0), 0.0])
    r0, v0 = _elements_to_state(a, 0.0, 0.0, 0.0, 0.0, 1.0, mu)
    assert max(abs(r - c) / a for r, c in zip(r0, closed_r)) <= limit
    assert max(abs(v - c) / math.sqrt(mu / a) for v, c in zip(v0, closed_v)) <= limit
    r_e, v_e = _elements_to_state(a, 0.05, 0.9, 2.1, 4.0, 1.3, mu)
    r_p, v_p = _kepler_propagate(r_e, v_e, 0.7 / n, mu)
    r_q, v_q = _elements_to_state(a, 0.05, 0.9, 2.1, 4.0, 1.3 + 0.7, mu)
    assert _worst_relative(r_p, r_q) <= limit, "element propagation != anomaly propagation"
    assert _worst_relative(v_p, v_q) <= limit
    energy_a = 0.5 * float(v_e @ v_e) - mu / float(np.linalg.norm(r_e))
    energy_b = 0.5 * float(v_p @ v_p) - mu / float(np.linalg.norm(r_p))
    assert abs(energy_b - energy_a) / abs(energy_a) <= limit, "energy not conserved"
    h_a = float(np.linalg.norm(np.cross(r_e, v_e)))
    h_b = float(np.linalg.norm(np.cross(r_p, v_p)))
    assert abs(h_b - h_a) / h_a <= limit, "angular momentum not conserved"


def test_independent_kepler_propagator_returns_at_the_period():
    """One full mean period later the state must be where it started: the
    propagator's own phase bookkeeping, frozen at ``1e-10``."""
    limit = _tolerance("kepler_period_return")
    mu = MU_EARTH
    a, e = 2.66e7, 0.05  # a Moon-like period, eccentric
    period = 2.0 * math.pi * math.sqrt(a ** 3 / mu)
    r0, v0 = _elements_to_state(a, e, 0.089, 2.18, 4.67, 0.4, mu)
    r1, v1 = _kepler_propagate(r0, v0, period, mu)
    assert _worst_relative(r1, r0) <= limit, "position after one period"
    assert _worst_relative(v1, v0) <= limit, "velocity after one period"


def test_package_kepler_core_matches_the_independent_propagator():
    """``propagate_kepler_batch`` (universal variables, the core behind
    ``NbodyKeplerPointMassBackend``) against the classical-elements propagator
    written in this file, seeded from a real Moon-like geocentric state taken
    from E20-03's fit -- two formulations of the same two-body problem, neither
    calling the other."""
    limit = _tolerance("kepler_core_vs_independent")
    provider = AnalyticalKeplerianEphemeris(bodies=("moon",))
    position, velocity = _AnalyticBackend(provider, bodies=("moon",)).state_at("moon", 0.0)
    r0 = np.asarray(position) / 1000.0  # the core speaks km
    v0 = np.asarray(velocity) / 1000.0
    mu_km = 398600.4418
    days = np.array([0.0, 0.5, 1.0, 2.0, 5.0])
    r_pkg, v_pkg = propagate_kepler_batch(r0, v0, days * 86400.0, mu_km)
    worst = 0.0
    for k, d in enumerate(days):
        if d == 0.0:
            assert _worst_relative(r_pkg[k], r0) <= limit, "dt = 0 must return the seed"
            continue
        want_r, want_v = _kepler_propagate(r0, v0, float(d) * 86400.0, mu_km)
        worst = max(worst, _worst_relative(r_pkg[k], want_r), _worst_relative(v_pkg[k], want_v))
    assert worst <= limit, f"universal-variable core vs classical propagator: {worst:.3g}"


# ---------------------------------------------------------------------------
# frame and time conversions
# ---------------------------------------------------------------------------

def test_ecliptic_rotation_matches_the_definition_of_the_frames():
    """The adapter's ECLIPJ2000 rotation against a matrix assembled column by
    column from what the two frames are (shared x at the equinox; ecliptic y at
    solstice, RA 6 h, dec +eps; ecliptic pole eps from the celestial pole at
    RA 18 h), and against the algebra the definition forces: orthonormal,
    determinant +1."""
    limit = _tolerance("ecliptic_rotation_vs_matrix")
    matrix = _ecliptic_to_equatorial_matrix()
    for v in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0),
              (3.844e8, 1.0e7, -2.0e7), (-1.47e11, 4.0e10, 1.0e9)):
        got = ecliptic_to_equatorial(v)
        want = matrix @ np.asarray(v)
        assert _worst_relative(got, want) <= limit
    orthonormality = _tolerance("rotation_is_orthonormal")
    gram = matrix.T @ matrix
    assert float(np.max(np.abs(gram - np.eye(3)))) <= orthonormality
    assert abs(float(np.linalg.det(matrix)) - 1.0) <= orthonormality


def test_obliquity_agrees_between_the_modules_that_disclose_it():
    """The adapters disclose the ECLIPJ2000 rotation as
    ``ECLIPTIC_J2000_OBLIQUITY_RAD``, E20-03's ephemeris the JPL page's mean
    ecliptic as ``J2000_OBLIQUITY_DEG``: two different published constants
    (IAU 1976 and IAU 2006), each allowed to differ from its source by rounding
    of the disclosure only."""
    limit = _tolerance("obliquity_between_modules")
    from orbitopt.environment.adapters import ECLIPTIC_J2000_OBLIQUITY_RAD
    assert abs(OBLIQUITY_J2000_ARCSEC / 3600.0 - math.degrees(ECLIPTIC_J2000_OBLIQUITY_RAD)) <= limit
    assert abs(OBLIQUITY_IAU2006_ARCSEC / 3600.0 - J2000_OBLIQUITY_DEG) <= limit


def test_ecliptic_rotation_maps_recorded_spice_ecliptic_onto_recorded_j2000():
    """The recorded SPICE states, ECLIPJ2000 and J2000 of the same instant,
    pin the rotation from outside the package: the adapter's rotation of the
    recorded ecliptic position must land on the recorded J2000 position. An
    obliquity off by the IAU 1976 / IAU 2006 difference misses the Sun by
    ~30 km, a hundred times the frozen limit."""
    doc = _reference_document()
    limit = _tolerance("frame_vs_recorded_rotated")
    for row in doc["records"]:
        for body in ("moon", "sun"):
            recorded = row["bodies"][body]
            got = np.asarray(ecliptic_to_equatorial(recorded["geocentric_ecliptic_j2000_m"][:3]))
            want = np.asarray(recorded["geocentric_j2000_m"][:3])
            miss = float(np.linalg.norm(got - want))
            assert miss <= limit, (f"{row['utc_iso']} {body}: rotated ecliptic state misses "
                                   f"the recorded J2000 one by {miss:.4g} m")


def _utc_to_mjd2000(iso):
    date_part, time_part = iso.split("T")
    year, month, day = (int(p) for p in date_part.split("-"))
    hour = int(time_part.split(":")[0])
    return utc_datetime_to_mjd2000(datetime(year, month, day, hour))


def test_time_conversions_match_recorded_spice_et():
    """``utc_mjd2000_to_tdb_seconds`` against SPICE's own ephemeris time at the
    recorded instants -- the calendar label came from the script's civil-date
    arithmetic, the ET from SPICE, neither from ``orbitopt.timescales``."""
    doc = _reference_document()
    assert doc["schema"] == "orbitopt/e20-12-reference-adapter-qualification-1.0"
    limit = _tolerance("time_vs_spice_et")
    for row in doc["records"]:
        got = utc_mjd2000_to_tdb_seconds(row["epoch_mjd2000"])
        want = row["spice_et_seconds"]
        drift = abs(got - want)
        assert drift <= limit, f"{row['utc_iso']}: TDB {got:.6f} vs SPICE ET {want:.6f} " \
                               f"({drift * 1e3:.3f} ms)"


def test_time_conversions_match_the_published_leap_second_table():
    """The package's leap-second table against a transcription of the published
    table: one second after each boundary the transcribed offset holds, one
    second before it the previous offset still does (and before 1972 the module
    refuses), and the whole TT conversion agrees with a ``datetime``-arithmetic
    re-derivation to a microsecond -- the float resolution of a seconds-since
    J2000 number near 2e9, not the limit of the check itself, which is the
    integer second the boundary moves by."""
    limit = _tolerance("time_vs_published_table")
    rows = _leap_second_table_independent()
    for i, (date, expected) in enumerate(rows):
        boundary = _utc_to_mjd2000(f"{date}T00:00:00")
        after = boundary + 1.0 / 86400.0
        before = boundary - 1.0 / 86400.0
        assert tai_minus_utc(after) == expected, f"{date}+1s: {tai_minus_utc(after)} != {expected}"
        if i == 0:
            with pytest.raises(ValueError):
                tai_minus_utc(before)
        else:
            assert tai_minus_utc(before) == rows[i - 1][1], f"{date}-1s: not the previous offset"
        for t in ((after, before) if i else (after,)):
            drift = abs(utc_mjd2000_to_tt_seconds(t) - _independent_tt_seconds(t))
            assert drift <= limit, f"{date}{'+' if t > boundary else '-'}1s: TT drift {drift:.3g} s"


def test_time_conversions_round_trip():
    """``tdb_seconds_to_utc_mjd2000`` is the inverse of the forward conversion
    to a microsecond, across the whole supported span."""
    limit = _tolerance("time_round_trip")
    for t in (-10225.5, -10000.0, 0.0, 0.3, 4567.891, 9000.25, 18261.5):
        back = tdb_seconds_to_utc_mjd2000(utc_mjd2000_to_tdb_seconds(t))
        assert abs(back - t) * 86400.0 <= limit, f"round trip at t={t}: {abs(back - t) * 86400:.3g} s"


def test_tdb_minus_tt_stays_inside_the_published_envelope():
    """The periodic TDB - TT term (the Sun's equation of centre reflected in
    the time scale) never exceeds the published 1.658 ms envelope, sampled
    densely across the supported centuries -- a drift here means the
    time-scale model moved, which moves every recorded epoch label."""
    limit = _tolerance("time_tdb_minus_tt_bound")
    tt = np.linspace(-6.31e9, 1.58e9, 4001)
    worst = max(abs(tdb_minus_tt(s)) for s in tt)
    assert worst <= limit, f"|TDB - TT| reached {worst:.6g} s"


def test_recorded_states_survive_the_gate():
    """The frozen SPICE states, served through the gate in every frame/unit
    declaration the adapters accept, come out as the recorded metres: the
    rotation the gate applies is the one the recorded frame demands, the unit
    factor is the declared one, and nothing in between scales or rotates by
    accident."""
    doc = _reference_document()
    same_frame = _tolerance("frame_vs_recorded_same_frame")
    round_trip = _tolerance("recorded_state_round_trip")
    for row in doc["records"]:
        t = row["epoch_mjd2000"]
        for body in ("moon", "sun"):
            recorded = row["bodies"][body]
            for frame, key, rotates in (("ECLIPJ2000", "geocentric_ecliptic_j2000_m", True),
                                        ("J2000", "geocentric_j2000_m", False)):
                for unit in ("m", "km"):
                    backend = _RecordedBackend(doc, frame=frame, length_unit=unit)
                    gate = validate_backend(backend, bodies=(body,),
                                            epoch_window_mjd2000=(t, t))
                    assert gate.frame == "GCRS" and gate.length_unit == unit
                    position, velocity = gate.state_m(body, t)
                    want = np.asarray(recorded[key])
                    got = np.asarray(position + velocity)
                    want_all = np.concatenate([want[:3], want[3:]])
                    if rotates:
                        want_all = np.concatenate([
                            ecliptic_to_equatorial(want[:3]), ecliptic_to_equatorial(want[3:])])
                    assert _worst_relative(got, want_all) <= same_frame, \
                        f"{body} {frame} {unit}: gate output != recorded state"
                    assert abs(float(np.linalg.norm(position))
                               - recorded["distance_m"]) <= round_trip * recorded["distance_m"]


# ---------------------------------------------------------------------------
# published almanac bounds and the coverage / probe / gap boundaries
# ---------------------------------------------------------------------------

def test_recorded_distances_are_the_almanac_orbit_and_lunar_apsis():
    """The recorded states, bounded by almanac facts transcribed in this file:
    the two records near the Earth's perihelion and aphelion passages must sit
    within half a percent of the published distances, and every lunar distance
    inside the published perigee-minimum/apogee-maximum band -- a frame, unit
    or centre mistake in the recording or in the gate moves a distance out of a
    band no real ephemeris can leave."""
    doc = _reference_document()
    limit = _tolerance("almanac_sun_distance")
    round_trip = _tolerance("recorded_state_round_trip")
    sun_distances = [row["bodies"]["sun"]["distance_m"] for row in doc["records"]]
    closest, farthest = min(sun_distances), max(sun_distances)
    assert abs(closest - PERIHELION_DISTANCE_M) <= limit * PERIHELION_DISTANCE_M, \
        f"closest Sun distance {closest:.6g} m vs published perihelion {PERIHELION_DISTANCE_M:.6g}"
    assert abs(farthest - APHELION_DISTANCE_M) <= limit * APHELION_DISTANCE_M, \
        f"farthest Sun distance {farthest:.6g} m vs published aphelion {APHELION_DISTANCE_M:.6g}"
    for row in doc["records"]:
        for body, band in (("moon", (LUNAR_PERIGEE_MIN_M, LUNAR_APOGEE_MAX_M)), (None, None)):
            if body is None:
                continue
            claimed = row["bodies"][body]["distance_m"]
            assert band[0] <= claimed <= band[1], \
                f"{row['utc_iso']} {body} distance {claimed:.6g} m outside published apsis band"
            for key in ("geocentric_ecliptic_j2000_m", "geocentric_j2000_m"):
                norm = float(np.linalg.norm(np.asarray(row["bodies"][body][key][:3])))
                assert abs(norm - claimed) <= round_trip * claimed


def test_coverage_boundaries_are_inclusive_and_enforced():
    """The coverage check at its exact edges: a window matching the coverage is
    accepted, and the same window one nanosecond of a day too wide anywhere is
    refused; malformed declarations of every kind are refused with the refusal
    that says what a validity domain needs."""
    backend = _ProbeBackend((3.844e8, 0.0, 0.0), (0.0, 1022.0, 0.0),
                            coverage_mjd2000=(1000.0, 2000.0))
    gate = validate_backend(backend, bodies=("moon",), epoch_window_mjd2000=(1000.0, 2000.0))
    assert gate.coverage_mjd2000 == (1000.0, 2000.0)
    for window in ((999.999999999, 2000.0), (1000.0, 2000.000000001), (2000.0, 1000.0),
                   (3000.0, 4000.0)):
        with pytest.raises(ContractRegistrationError):
            validate_backend(backend, epoch_window_mjd2000=window)
    for coverage in (None, "1950-2050", (2000.0, 1000.0), (1000.0,), (float("nan"), 3000.0)):
        broken = _ProbeBackend((3.844e8, 0.0, 0.0), (0.0, 1022.0, 0.0))
        broken.coverage_mjd2000 = coverage
        with pytest.raises(ContractRegistrationError):
            validate_backend(broken)


def test_probe_plausibility_sits_on_its_windows():
    """The probe check at its boundaries: the exact window limits are inclusive,
    one metre under a floor is refused as unphysical, and a metre-scale state
    delivered in the wrong declared unit is refused with the diagnosis that
    names the unit it actually looks like -- the refusal a caller can act on."""
    on_the_moon_floor = _ProbeBackend((3.4e8, 0.0, 0.0), (0.0, 500.0, 0.0))
    assert validate_backend(on_the_moon_floor, bodies=("moon",)).unit_factor_m == 1.0
    on_the_moon_ceiling = _ProbeBackend((4.6e8, 0.0, 0.0), (0.0, 2000.0, 0.0))
    assert validate_backend(on_the_moon_ceiling, bodies=("moon",)) is not None
    under_the_floor = _ProbeBackend((3.4e8 - 1.0, 0.0, 0.0), (0.0, 1022.0, 0.0))
    with pytest.raises(UnitContractError, match="physical window"):
        validate_backend(under_the_floor, bodies=("moon",))
    speedless = _ProbeBackend((3.844e8, 0.0, 0.0), (0.0, 3000.0, 0.0))
    with pytest.raises(UnitContractError, match="physical window"):
        validate_backend(speedless, bodies=("moon",))
    under_sun_floor = _ProbeBackend((1.38e11 - 100.0, 0.0, 0.0), (0.0, 29780.0, 0.0))
    with pytest.raises(UnitContractError, match="physical window"):
        validate_backend(under_sun_floor, bodies=("sun",))
    metres_called_km = _ProbeBackend((3.844e11, 0.0, 0.0), (0.0, 1.022e6, 0.0),
                                     length_unit="km")
    with pytest.raises(UnitContractError, match="would be in 'm'"):
        validate_backend(metres_called_km, bodies=("moon",))


def test_missing_data_mid_window_refuses_rather_than_extrapolates():
    """An ephemeris that knows the five recorded instants does not know what is
    between them. The gate probes the middle of the requested window and must
    let the backend's refusal stand; a model gated on a single recorded epoch
    must keep refusing at an epoch it was not given -- fail-closed through the
    whole dispatch path, never a quiet interpolation."""
    doc = _reference_document()
    first = doc["records"][0]["epoch_mjd2000"]
    last = doc["records"][-1]["epoch_mjd2000"]
    backend = _RecordedBackend(doc)
    with pytest.raises(ValidityViolationError):
        validate_backend(backend, bodies=("moon",), epoch_window_mjd2000=(first, last))
    model = ReferenceThirdBodyModel("moon", _RecordedBackend(doc),
                                    epoch_window_mjd2000=(first, first))
    assert any(c != 0.0 for c in model.acceleration(_sample(first, (6.9e6, 0.0, 0.0))))
    with pytest.raises(ValidityViolationError):
        model.acceleration(_sample(first + 0.5, (6.9e6, 0.0, 0.0)))
    with pytest.raises(ValidityViolationError):
        model.acceleration(_sample(first - 1.0 / 86400.0, (6.9e6, 0.0, 0.0)))


def test_force_paths_agree_and_the_third_body_signature_is_almanac_sized():
    """One LEO orbit integrated three ways by the RK4 in this file: with no
    third body, with the adapter stack, and with the contract stack. The two
    force paths must be indistinguishable to a centimetre (they implement one
    definition), and the difference against free fall must land inside the band
    the almanac implies for lunisolar tides on a 6771 km orbit over half an
    hour -- a third-body model wired to a wrong distance or a wrong GM moves
    out of that band in one direction or the other."""
    path_limit = _tolerance("propagation_force_paths")
    band = _band("tidal_signature")
    provider = AnalyticalKeplerianEphemeris(bodies=("sun", "moon"))
    backend = _AnalyticBackend(provider, bodies=("sun", "moon"))
    t0 = 100.0
    adapter_registry = ForceModelRegistry()
    for model in foundation_models(backend, epoch_window_mjd2000=(t0 - 0.1, t0 + 0.1)):
        adapter_registry.register(model)
    adapter_stack = ForceModelStack.build(adapter_registry, "GCRS",
                                          ["reference-third-body-moon", "reference-third-body-sun"])
    contract_registry = ForceModelRegistry()
    for body in ("moon", "sun"):
        contract_registry.register(ThirdBodyGravityModel(body, ephemeris=provider))
    contract_stack = ForceModelStack.build(contract_registry, "GCRS",
                                           ["third-body-moon", "third-body-sun"])
    assert sorted(adapter_stack.enabled_ids()) == ["reference-third-body-moon",
                                                   "reference-third-body-sun"]
    assert sorted(contract_stack.enabled_ids()) == ["third-body-moon", "third-body-sun"]
    r0 = (6771.0e3, 0.0, 0.0)
    v0 = (0.0, math.sqrt(MU_EARTH / 6771.0e3), 0.0)
    free = _rk4_orbit(None, r0, v0, t0, 30.0, 60)[-1][1]
    with_adapter = _rk4_orbit(adapter_stack, r0, v0, t0, 30.0, 60)[-1][1]
    with_contract = _rk4_orbit(contract_stack, r0, v0, t0, 30.0, 60)[-1][1]
    drift = float(np.linalg.norm(with_adapter - with_contract))
    assert drift <= path_limit, f"adapter and contract force paths diverged by {drift:.3g} m"
    signature = float(np.linalg.norm(with_adapter - free))
    assert band[0] <= signature <= band[1], \
        f"lunisolar tide signature {signature:.4g} m over 30 min outside band {band}"


def test_lunisolar_tide_ratio_at_leo_is_the_textbook_number():
    """The ratio of lunar to solar tidal acceleration at LEO, from the closed-form
    tidal field evaluated on the radius toward each body -- the differential tide
    the textbook ``2.18`` counts. The interval it must stay in is not tuned to the
    ephemeris: it is what the published lunar apsis extremes and the Earth's
    published perihelion/aphelion distances force, and that interval in turn sits
    inside the frozen band. The positions come from JPL's published Keplerian fit
    and the ratio is evaluated here."""
    lo, hi = _band("tide_ratio_at_leo")
    derived_lo = (MU_MOON / LUNAR_APOGEE_MAX_M ** 3) / (MU_SUN / PERIHELION_DISTANCE_M ** 3)
    derived_hi = (MU_MOON / LUNAR_PERIGEE_MIN_M ** 3) / (MU_SUN / APHELION_DISTANCE_M ** 3)
    assert lo <= derived_lo < derived_hi <= hi, \
        f"published bounds ({derived_lo:.3g}, {derived_hi:.3g}) outside frozen band ({lo}, {hi})"
    provider = AnalyticalKeplerianEphemeris(bodies=("sun", "moon"))
    r_leo = 6771.0e3
    for t in (0.0, 45.7, 123.4, 456.7, 900.0):
        tidal = {}
        for body, mu in (("moon", MU_MOON), ("sun", MU_SUN)):
            body_r = np.asarray(provider.position_m(body, t), dtype=float)
            radial = body_r / float(np.linalg.norm(body_r)) * r_leo
            tidal[body] = float(np.linalg.norm(_tidal_field(body_r, mu, radial)))
        ratio = tidal["moon"] / tidal["sun"]
        assert derived_lo <= ratio <= derived_hi, \
            f"t={t}: tide ratio {ratio:.3g} outside the published-bounds interval " \
            f"({derived_lo:.3g}, {derived_hi:.3g}) around {LUNISOLAR_TIDE_RATIO}"


# ---------------------------------------------------------------------------
# the two concrete live backends (tudatpy only; everything above runs without)
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_live_spice_backend_matches_the_recorded_states():
    """The live ``TudatSpiceBackend`` against the frozen reference: the same
    kernel pool, queried in both frames through the gate, reproducing the
    recorded states to the recorded numbers plus the two effects this
    qualification is about -- the package's own UTC-to-ET conversion (frozen at
    ``time_vs_spice_et`` milliseconds, which at lunar and solar orbital speeds
    is metres of position) and the obliquity convention of the rotation."""
    pytest.importorskip("tudatpy")
    doc = _reference_document()
    rel = _tolerance("live_backend_vs_recorded")
    cross_frame = _tolerance("frame_vs_recorded_rotated")
    from orbitopt.environment import TudatSpiceBackend
    for row in doc["records"]:
        t = row["epoch_mjd2000"]
        for frame in ("J2000", "ECLIPJ2000"):
            gate = validate_backend(TudatSpiceBackend(frame=frame), bodies=("moon", "sun"),
                                    epoch_window_mjd2000=(t, t))
            for body in ("moon", "sun"):
                recorded = row["bodies"][body]
                # the backend answers in its own frame; the gate always hands
                # the contract J2000/GCRS, rotating an ECLIPJ2000 backend
                raw = np.asarray(gate.backend.state_at(body, t)[0])
                same_frame = np.asarray(recorded["geocentric_ecliptic_j2000_m"
                                     if frame == "ECLIPJ2000" else "geocentric_j2000_m"][:3])
                assert _worst_relative(raw, same_frame) <= rel, \
                    f"{row['utc_iso']} {body} {frame}: live state left the recorded one"
                position, _velocity = gate.state_m(body, t)
                j2000 = np.asarray(recorded["geocentric_j2000_m"][:3])
                if frame == "J2000":
                    assert _worst_relative(position, j2000) <= rel
                else:
                    assert float(np.linalg.norm(np.asarray(position) - j2000)) <= cross_frame


@pytest.mark.slow
def test_live_backend_moves_when_the_clock_moves_a_leap_second():
    """The guard against the one error a state-vs-state comparison cannot see:
    a backend that ignored the time conversion. Two live queries 69.184 seconds
    apart -- exactly the TT-minus-UTC constant, the shift that a UTC-as-TAI bug
    makes invisible -- must be separated by the body's orbital motion over a
    minute: about 70 km for the Moon (~1.0 km/s geocentric) and about 2000 km
    for the Sun, against zero for a backend that ignored the shift."""
    pytest.importorskip("tudatpy")
    from orbitopt.environment import TudatSpiceBackend
    minimum = _tolerance("live_69s_guard")
    t0 = 100.0
    shift = (37.0 + TT_MINUS_TAI_S) / 86400.0
    gate = validate_backend(TudatSpiceBackend(), bodies=("moon", "sun"),
                            epoch_window_mjd2000=(t0, t0 + shift))
    for body in ("moon", "sun"):
        r_a = np.asarray(gate.state_m(body, t0)[0])
        r_b = np.asarray(gate.state_m(body, t0 + shift)[0])
        separation = float(np.linalg.norm(r_b - r_a))
        assert separation >= minimum, \
            f"{body} moved {separation:.3g} m in 69.184 s: the time conversion is inert"


@pytest.mark.slow
def test_live_seeded_backend_matches_the_independent_kepler_propagator():
    """``NbodyKeplerPointMassBackend`` against the propagator written in this
    file: same SPICE seed, same centre, same gravitational parameter as the
    module's ``moon_state_batch`` documents (mu_earth + mu_moon), a day later,
    through the gate in both cases. The universal-variable core and the
    classical-elements propagator must agree on the metre scale, or one of them
    is not solving the two-body problem it claims."""
    pytest.importorskip("tudatpy")
    from orbitopt.environment import NbodyKeplerPointMassBackend
    limit = _tolerance("live_two_body_vs_independent_kepler")
    # nbody_gpu refuses a seed whose TDB seconds look like a day count, i.e.
    # within about a day of J2000 noon, so seed away from that epoch
    t_seed = 100.0
    gate = validate_backend(NbodyKeplerPointMassBackend("moon", seed_epoch_mjd2000=t_seed,
                                                        span_days=2.0),
                            bodies=("moon",), epoch_window_mjd2000=(t_seed - 2.0, t_seed + 2.0))
    seed_r, seed_v = gate.state_m("moon", t_seed)
    mu = MU_EARTH + MU_MOON
    got = np.asarray(gate.state_m("moon", t_seed + 1.0)[0])
    want_r, _want_v = _kepler_propagate(np.asarray(seed_r), np.asarray(seed_v), 86400.0, mu)
    drift = float(np.linalg.norm(got - want_r))
    assert drift <= limit, f"seeded point-mass path vs classical propagator after 1 day: " \
                           f"{drift:.3g} m"
