"""Trusted scorer for one family of gravity-assist problems.

A :class:`GravityAssist` names the planets to visit, a launch window, bounds on each leg, a lowest pericentre for each
flyby, and the orbit to enter at the last planet. Its decision vector is ``[t0, T1, ..., Tn]``: launch in MJD2000 days,
then one duration in days per leg. Impulses happen only at the planets.

The model is the one ESA published for Cassini1 (see ``cassini1.py``), for every member:

* Planets follow the mean-element polynomials in ``_ELEMENTS``. The polynomials count centuries from JD 2415020.0 but
  the definition feeds them ``mjd2000 + 36525``, half a day more than the true difference of 36524.5, so every planet
  is where the polynomials put it 12 hours later. ESA's published values depend on it.
* The whole launch v-infinity is paid for.
* A flyby burns once, along the track, at the pericentre shared by the incoming and outgoing hyperbolas. The burn
  and the pericentre radius both follow from the two v-infinity vectors.
* A pericentre below the limit does not change the burn. It is reported as a violation in kilometres.

No third-party package is needed for a score.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Sequence

from orbitopt.evolve.problem import Problem, Score

Vector = tuple[float, float, float]

# Kilometres and seconds inside this module, as in ESA's definition; results are in m/s and km.
AU_KM = 149597870.66
DAY_S = 86400.0
MU_SUN = 1.32712428e11
MU_PLANET = {"mercury": 22031.868551, "venus": 324860.0, "earth": 398601.19, "mars": 42828.375816,
             "jupiter": 126.7e6, "saturn": 37.9e6, "uranus": 5793951.322, "neptune": 6835099.502}
"""ESA's Cassini1 values for Venus, Earth, Jupiter and Saturn; JPL DE440 values from
https://ssd.jpl.nasa.gov/astro_par.html for Mercury, Mars, Uranus and Neptune."""

_LAST_STEP = 1e-10
"""Newton stops after a step this small. The error left is of the order of its square, below rounding."""

# Polynomials in centuries since 1900, lowest power first: semi-major axis (au), eccentricity, then inclination,
# ascending node, argument of perihelion and mean anomaly (deg), on the mean ecliptic and equinox of date.
#
# Mercury and Mars are Table 13 of Melbourne et al., "Constants and Related Information for Astrodynamic Calculations,
# 1968", JPL Technical Report 32-1306, https://ntrs.nasa.gov/citations/19690001472, whose errata do not touch the rows
# used here. They are kept in the degrees, arcminutes and arcseconds printed there. The table gives the longitude of
# perihelion, so the node is subtracted. The other planets have ESA's Cassini1 coefficients; for Venus and Earth they
# are the same theory as the table.
_ELEMENTS: dict[str, tuple[tuple[float, ...], ...]] = {
    "mercury": (
        (0.3870986,),
        (0.20561421, 2.046e-5, -3.0e-8),
        (7 + 0 / 60 + 10.37 / 3600, 6.699 / 3600, -0.066 / 3600),
        (47 + 8 / 60 + 45.40 / 3600, 4266.75 / 3600, 0.626 / 3600),
        (28 + 45 / 60 + 13.51 / 3600, (5599.76 - 4266.75) / 3600, (1.061 - 0.626) / 3600),
        (102 + 16 / 60 + 45.77 / 3600, 415 * 360 + 261055.04 / 3600, 0.024 / 3600),
    ),
    "venus": (
        (0.7233316,),
        (0.00682069, -4.774e-5, 9.1e-8),
        (3.39363055555555556, 1.00583333333333333e-3, -9.72222222222222222e-7),
        (75.7796472222222222, 0.89985, 4.1e-4),
        (54.3841861111111111, 0.508186111111111111, -1.38638888888888889e-3),
        (212.603219444444444, 58517.803875, 1.28605555555555556e-3),
    ),
    "earth": (
        (1.00000023,),
        (0.01675104, -4.18e-5, -1.26e-7),
        (0.0,),
        (0.0,),
        (101.220833333333333, 1.719175, 4.52777777777777778e-4, 3.33333333333333333e-6),
        (358.475844444444444, 35999.04975, -1.50277777777777778e-4, -3.33333333333333333e-6),
    ),
    "mars": (
        (1.5236915,),
        (0.09331290, 9.2064e-5, -7.7e-8),
        (1 + 51 / 60 + 1.20 / 3600, -2.430 / 3600, 0.0454 / 3600),
        (48 + 47 / 60 + 11.19 / 3600, 2775.57 / 3600, -0.005 / 3600, -0.0192 / 3600),
        (285 + 25 / 60 + 54.34 / 3600, (6626.73 - 2775.57) / 3600, (0.4675 + 0.005) / 3600, (0.0192 - 0.0043) / 3600),
        (319 + 31 / 60 + 45.93 / 3600, 53 * 360 + 215490.60 / 3600, 0.6509 / 3600, 0.0043 / 3600),
    ),
    "jupiter": (
        (5.202561,),
        (0.04833475, 1.6418e-4, -4.676e-7, -1.7e-9),
        (1.30873611111111111, -5.69611111111111111e-3, 3.88888888888888889e-6),
        (99.4433861111111111, 1.01053, 3.52222222222222222e-4, -8.51111111111111111e-6),
        (273.277541666666667, 0.599431666666666667, 7.0405e-4, 5.07777777777777778e-6),
        (225.328327777777778, 3034.69202388888889, -7.21588888888888889e-4, 1.78444444444444444e-6),
    ),
    "saturn": (
        (9.554747,),
        (0.05589232, -3.455e-4, -7.28e-7, 7.4e-10),
        (2.49251944444444444, -3.91888888888888889e-3, -1.54888888888888889e-5, 4.44444444444444444e-8),
        (112.790388888888889, 0.873195138888888889, -1.52180555555555556e-4, -5.30555555555555556e-6),
        (338.307772222222222, 1.08522069444444444, 9.78541666666666667e-4, 9.91666666666666667e-6),
        (175.466216666666667, 1221.55146777777778, -5.01819444444444444e-4, -5.19444444444444444e-6),
    ),
    # Uranus and Neptune: Standish (1992) Table 1 (1800-2050, JPL approximate planetary positions), shifted from J2000
    # to centuries since 1900.0 (JD 2415020.0) with IAU 1976 ecliptic precession (5029.0966"/cy) on the ascending node.
    "uranus": (
        (19.19112640, -0.00196176),
        (0.04730141, -4.397e-5),
        (0.77506722, -0.00242939),
        (72.57754786222222, 1.4393771677777776),
        (96.57170435, 0.36564692),
        (74.20985317, 428.07397504),
    ),
    "neptune": (
        (30.06965985, 0.00026291),
        (0.00853943, 5.105e-5),
        (1.76968975, 0.00035372),
        (130.39234110222225, 1.3918846377777776),
        (273.49786453, -0.317328),
        (41.13334015, 218.78186789),
    ),
}


@dataclass(frozen=True)
class Leg:
    """A ballistic heliocentric arc between two planet centres; velocities in km/s."""

    departure_velocity: Vector
    arrival_velocity: Vector


@dataclass(frozen=True)
class GravityAssist:
    """One problem of the family. Flyby tuples have one entry per planet between the first and the last."""

    id: str
    sequence: tuple[str, ...]
    launch_window: tuple[float, float]
    """MJD2000 days."""
    leg_days: tuple[tuple[float, float], ...]
    """Shortest and longest duration of each leg."""
    flyby_min_radius_km: tuple[float, ...]
    flyby_penalty_km_s_per_km: tuple[float, ...]
    arrival_pericentre_km: float
    arrival_eccentricity: float

    def __post_init__(self):
        legs = len(self.sequence) - 1
        if legs < 1 or not set(self.sequence) <= set(_ELEMENTS):
            raise ValueError(f"{self.id}: a sequence is two or more of {', '.join(_ELEMENTS)}")
        if len(self.leg_days) != legs or min(low for low, _ in self.leg_days) <= 0.0:
            raise ValueError(f"{self.id}: {legs} legs need as many positive duration ranges")
        if not len(self.flyby_min_radius_km) == len(self.flyby_penalty_km_s_per_km) == legs - 1:
            raise ValueError(f"{self.id}: {legs - 1} flybys need as many radius limits and penalties")
        if not (self.arrival_pericentre_km > 0.0 and 0.0 <= self.arrival_eccentricity < 1.0):
            raise ValueError(f"{self.id}: the arrival orbit must be closed")

    @property
    def bounds(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        """Lower and upper decision vector."""
        lower, upper = zip(self.launch_window, *self.leg_days)
        return lower, upper

    def evaluate(self, x: Sequence[float]) -> Trajectory:
        """Fly one decision vector. Raises ``ValueError`` unless it is finite, inside ``bounds`` and of their length."""
        values = [float(value) for value in x]
        if len(values) != len(self.sequence):
            raise ValueError(f"expected {len(self.sequence)} values, got {len(values)}")
        for i, (value, low, high) in enumerate(zip(values, *self.bounds)):
            if not low <= value <= high:  # also catches NaN
                raise ValueError(f"x[{i}] = {value} is outside [{low}, {high}]")

        epoch = 0.0
        states = []
        for planet, days in zip(self.sequence, values):
            epoch += days
            states.append(planet_state(planet, epoch))
        legs = tuple(_lambert(start[0], end[0], days * DAY_S)
                     for start, end, days in zip(states, states[1:], values[1:]))
        flybys = [
            _powered_flyby(_sub(before.arrival_velocity, planet_v), _sub(after.departure_velocity, planet_v),
                           MU_PLANET[planet])
            for planet, (_, planet_v), before, after in zip(self.sequence[1:], states[1:], legs, legs[1:])]
        arrival_speed = _norm(_sub(legs[-1].arrival_velocity, states[-1][1]))
        return Trajectory(
            definition=self,
            launch_dv_m_s=1000.0 * _norm(_sub(legs[0].departure_velocity, states[0][1])),
            flyby_dv_m_s=tuple(1000.0 * burn for _, burn in flybys),
            insertion_dv_m_s=1000.0 * self._insertion_burn(arrival_speed),
            flyby_radius_km=tuple(radius for radius, _ in flybys),
            legs=legs,
        )

    def _insertion_burn(self, speed: float) -> float:
        """Burn (km/s) at the arrival orbit's pericentre, from an arrival v-infinity of ``speed``."""
        escape = 2.0 * MU_PLANET[self.sequence[-1]] / self.arrival_pericentre_km
        return abs(math.sqrt(speed * speed + escape) - math.sqrt(0.5 * escape * (1.0 + self.arrival_eccentricity)))

    def score(self, x: Sequence[float]) -> Score:
        """The objective a search minimises. It is valid only without a flyby radius violation."""
        result = self.evaluate(x)
        violations = {f"flyby_{i}_{planet}_radius_m": 1000.0 * violation for i, (planet, violation)
                      in enumerate(zip(self.sequence[1:], result.flyby_radius_violation_km), start=1)}
        return Score(result.gtop_objective_m_s, valid=result.feasible, violations=violations,
                     reason="" if result.feasible else "flyby below the minimum radius")

    def problem(self, budget: int) -> Problem:
        """This problem for ``run_candidate``, with ``budget`` objective evaluations per run."""
        return Problem(self.id, *self.bounds, budget, self.score)


@dataclass(frozen=True)
class Trajectory:
    """What a decision vector costs. ``definition`` is the problem it was flown for."""

    definition: GravityAssist
    launch_dv_m_s: float
    flyby_dv_m_s: tuple[float, ...]
    insertion_dv_m_s: float
    flyby_radius_km: tuple[float, ...]
    legs: tuple[Leg, ...]

    @property
    def total_dv_m_s(self) -> float:
        """Launch, flyby and insertion burns. Says nothing about whether the flyby radii are allowed."""
        return self.launch_dv_m_s + sum(self.flyby_dv_m_s) + self.insertion_dv_m_s

    @property
    def flyby_radius_violation_km(self) -> tuple[float, ...]:
        """How far each flyby pericentre is below its limit; zero when it is allowed."""
        return tuple(max(0.0, limit - radius)
                     for limit, radius in zip(self.definition.flyby_min_radius_km, self.flyby_radius_km))

    @property
    def feasible(self) -> bool:
        return not any(self.flyby_radius_violation_km)

    @property
    def gtop_objective_m_s(self) -> float:
        """Total delta-v plus a linear penalty on the violations. For Cassini1 it is the number ESA publishes."""
        return self.total_dv_m_s + 1000.0 * sum(
            rate * violation for rate, violation
            in zip(self.definition.flyby_penalty_km_s_per_km, self.flyby_radius_violation_km))


def _dot(a: Vector, b: Vector) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vector, b: Vector) -> Vector:
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def _sub(a: Vector, b: Vector) -> Vector:
    return a[0] - b[0], a[1] - b[1], a[2] - b[2]


def _norm(a: Vector) -> float:
    return math.sqrt(_dot(a, a))


def _combine(p: float, a: Vector, q: float, b: Vector) -> Vector:
    return p * a[0] + q * b[0], p * a[1] + q * b[1], p * a[2] + q * b[2]


def _polynomial(coefficients: tuple[float, ...], t: float) -> float:
    value = 0.0
    for c in reversed(coefficients):
        value = value * t + c
    return value


def planet_state(planet: str, mjd2000: float) -> tuple[Vector, Vector]:
    """Heliocentric position (km) and velocity (km/s) of ``planet`` in the definition's ephemeris."""
    century = (mjd2000 + 36525.0) / 36525.0
    a, e, inclination, node, perihelion, anomaly = (_polynomial(poly, century) for poly in _ELEMENTS[planet])
    a *= AU_KM
    mean = math.radians(math.fmod(anomaly, 360.0))
    eccentric = mean + e * math.sin(mean)
    for _ in range(20):
        step = (eccentric - e * math.sin(eccentric) - mean) / (1.0 - e * math.cos(eccentric))
        eccentric -= step
        if abs(step) < _LAST_STEP:
            break

    cos_i, sin_i = math.cos(math.radians(inclination)), math.sin(math.radians(inclination))
    cos_n, sin_n = math.cos(math.radians(node)), math.sin(math.radians(node))
    cos_w, sin_w = math.cos(math.radians(perihelion)), math.sin(math.radians(perihelion))
    to_perihelion = (cos_n * cos_w - sin_n * sin_w * cos_i, sin_n * cos_w + cos_n * sin_w * cos_i, sin_w * sin_i)
    along_motion = (-cos_n * sin_w - sin_n * cos_w * cos_i, -sin_n * sin_w + cos_n * cos_w * cos_i, cos_w * sin_i)

    cos_e, sin_e = math.cos(eccentric), math.sin(eccentric)
    minor = math.sqrt(1.0 - e * e)
    speed = math.sqrt(MU_SUN / a) / (1.0 - e * cos_e)
    return (_combine(a * (cos_e - e), to_perihelion, a * minor * sin_e, along_motion),
            _combine(-speed * sin_e, to_perihelion, speed * minor * cos_e, along_motion))


def _decreasing_root(function: Callable[[float], tuple[float, float]], guess: float, low: float, high: float) -> float:
    """Root of a decreasing ``function`` returning value and slope: Newton, bisecting when a step leaves the bracket.

    Newton can also cycle between two points inside the bracket, at a flyby with one v-infinity far below the other.
    After 200 steps every other step bisects, which ends any cycle. Starting earlier would change the last digits of
    scores that Newton alone reaches slowly.
    """
    for i in range(400):
        value, slope = function(guess)
        step = -value / slope
        if abs(step) < _LAST_STEP:
            return guess + step
        if value > 0.0:
            low = guess
        else:
            high = guess
        guess += step
        if not low < guess < high or (i >= 200 and i % 2):
            guess = 0.5 * (low + high)
    raise ArithmeticError("root search did not converge")


def _time_of_flight(x: float, lam: float) -> tuple[float, float]:
    """Lancaster-Blanchard time of flight for a transfer of under one revolution, and its derivative in ``x``.

    ``x`` runs from -1 (longest ellipse) through 1 (parabola) to infinity. Both forms are from D. Izzo, "Revisiting
    Lambert's problem" (2015); the closed form cancels near the parabola, where Battin's series takes over.
    """
    y = math.sqrt(1.0 - lam * lam * (1.0 - x * x))
    if abs(x - 1.0) < 0.05:
        eta = y - lam * x
        s1 = 0.5 * (1.0 - lam - x * eta)
        term = series = 1.0
        n = 0
        while abs(term) > 1e-17 * abs(series):
            term *= (3.0 + n) / (2.5 + n) * s1
            series += term
            n += 1
        time = 2.0 / 3.0 * eta**3 * series + 2.0 * lam * eta
        if abs(x - 1.0) < 1e-5:
            return time, 0.4 * (lam**5 - 1.0)  # limit of the last line, which is 0/0 at the parabola
    else:
        w = 1.0 - x * x
        root = math.sqrt(abs(w))
        if w > 0.0:
            psi = math.atan2((y - x * lam) * root, x * y + lam * w)
        else:
            psi = math.asinh((y - x * lam) * root)
        time = (psi / root - x + lam * y) / w
    return time, (3.0 * time * x - 2.0 + 2.0 * lam**3 * x / y) / (1.0 - x * x)


def _lambert(r1: Vector, r2: Vector, seconds: float) -> Leg:
    """The counter-clockwise (seen from +z) arc from ``r1`` to ``r2`` that takes less than one revolution."""
    d1, d2 = _norm(r1), _norm(r2)
    chord = _norm(_sub(r2, r1))
    s = 0.5 * (d1 + d2 + chord)
    normal = _cross(r1, r2)
    size = math.copysign(_norm(normal), normal[2])
    normal = (normal[0] / size, normal[1] / size, normal[2] / size)
    angle = math.atan2(size, _dot(r1, r2)) % (2.0 * math.pi)
    # Equal to sqrt(1 - chord / s), which would lose half its digits when the planets are nearly opposite.
    lam = math.sqrt(d1 * d2) * math.cos(0.5 * angle) / s

    target = seconds * math.sqrt(2.0 * MU_SUN / s**3)

    def log_time_excess(log_x1: float) -> tuple[float, float]:
        x = math.expm1(log_x1)
        time, slope = _time_of_flight(x, lam)
        return math.log(time / target), slope * (1.0 + x) / time

    # log(time) is nearly linear in log(1 + x), so this takes a few steps from anywhere.
    x = math.expm1(_decreasing_root(log_time_excess, 0.0, -30.0, 30.0))
    y = math.sqrt(1.0 - lam * lam * (1.0 - x * x))
    gamma = math.sqrt(0.5 * MU_SUN * s)
    rho = (d1 - d2) / chord
    sigma = math.sqrt(max(0.0, 1.0 - rho * rho))
    radial1 = gamma * ((lam * y - x) - rho * (lam * y + x)) / d1
    radial2 = -gamma * ((lam * y - x) + rho * (lam * y + x)) / d2
    transverse = gamma * sigma * (y + lam * x)
    return Leg(_combine(radial1 / d1, r1, transverse / d1**2, _cross(normal, r1)),
               _combine(radial2 / d2, r2, transverse / d2**2, _cross(normal, r2)))


def _powered_flyby(v_in: Vector, v_out: Vector, mu: float) -> tuple[float, float]:
    """Pericentre radius (km) that turns ``v_in`` into the direction of ``v_out``, and the burn there (km/s)."""
    speed_in, speed_out = _norm(v_in), _norm(v_out)
    cross, dot = _norm(_cross(v_in, v_out)), _dot(v_in, v_out)
    turn = math.atan2(cross, dot)
    if turn < 1e-12:
        return math.inf, abs(speed_out - speed_in)
    # A full reversal needs a pericentre at the planet's centre; the floor keeps its logarithm finite.
    short_of_reversal = max(1e-12, math.atan2(cross, -dot))
    # pi/2 times 0, 1 and 2, minus the turn, without subtracting nearly equal numbers.
    offsets = (-turn, math.atan2(dot, cross), short_of_reversal)

    def turn_excess(log_radius: float) -> tuple[float, float]:
        excess = slope = 0.0
        near_right_angle = 0
        for speed in (speed_in, speed_out):
            p = math.exp(log_radius) * speed**2 / mu
            # Each half of the flyby turns by asin(1 / (1 + p)). Close to pi/2 only the complement keeps its digits.
            if p > 1.0:
                excess += math.asin(1.0 / (1.0 + p))
            else:
                excess -= 2.0 * math.asin(math.sqrt(0.5 * p / (1.0 + p)))
                near_right_angle += 1
            slope -= p / ((1.0 + p) * math.sqrt(p * (p + 2.0)))
        return excess + offsets[near_right_angle], slope

    equal_speeds = mu / (speed_in * speed_out) * 2.0 * math.sin(0.25 * short_of_reversal)**2 / math.sin(0.5 * turn)
    radius = math.exp(_decreasing_root(turn_excess, math.log(equal_speeds), -100.0, 100.0))
    escape = 2.0 * mu / radius
    at_pericentre = math.sqrt(speed_out**2 + escape) + math.sqrt(speed_in**2 + escape)
    return radius, abs(speed_out - speed_in) * (speed_out + speed_in) / at_pericentre
