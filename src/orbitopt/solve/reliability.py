"""How often a route still works when the launch, the burns and the navigation are a little off. No files here; see
``reliability_commands``.

**One flight.** The rocket leaves the spacecraft with a wrong speed and direction. On every leg five corrections aim
it at the next planet again, at the planned time. Each burn is itself a little off, and the last correction of a leg
aims beside the target by what navigation did not know. What is left moves the flyby, the flyby turns that into a wrong
departure, and the next leg corrects it. At the target a last burn gives the orbit its planned highest point.

**The verdict.** A flight fails when it enters an atmosphere or hits a planet, or when its corrections cost more than
the reserve. Everything else is the patched-conic model of the route, so a flight without errors is the route.

**The errors** are normal, independent and one sigma each. ``SOURCES`` says where they come from.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields, replace
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom, binomtest

from orbitopt.evolve.problems.gravity_assist import (
    DAY_S, MU_PLANET, MU_SUN, GravityAssist, Trajectory, _lambert, planet_state)

from .tour import RADIUS_KM, QuestionError

ATMOSPHERE_KM = {"mercury": 0.0, "venus": 200.0, "earth": 125.0, "mars": 125.0, "jupiter": 450.0, "saturn": 1000.0,
                 "uranus": 1000.0, "neptune": 1000.0}
"""A pass below this altitude loses the spacecraft. About where entry probes begin to count their entry; Saturn's is an
assumption."""
CORRECTIONS = ((15.0, 0.15), (60.0, 0.3), (math.inf, 0.5), (-30.0, -0.3), (-10.0, -0.15))
"""When each correction of a leg is made: days after its start, or before its end when negative, and the most as a part
of the leg. Mars Reconnaissance Orbiter made its first one 15 days after launch, and Lucy plans some 30 and 10 days
before its second Earth flyby. The two between are a choice. Without them the small error of the first one grows for
years on a long leg."""
DEFAULT_RESERVE_M_S = 100.0
"""An assumption."""
CONFIDENCE = 0.95
QUANTILES = (0.5, 0.9, 0.99)
SAMPLES_LIMITS = (100, 100_000)
MOST_RESERVE_M_S = 10_000.0


@dataclass(frozen=True)
class Errors:
    """One sigma of each error."""

    c3_km2_s2: float = 0.1415
    direction_deg: float = 0.12
    """Of the departure, in each of the two directions across it."""
    burn_part: float = 0.002
    """Size of a burn, as a part of it."""
    burn_fixed_m_s: float = 0.010
    pointing_rad: float = 0.0035
    """Direction of a burn, in each of the two directions across it."""
    pointing_fixed_m_s: float = 0.0175
    position_km: float = 10.0
    """What navigation does not know at the last correction of a leg, along each axis."""


NO_ERRORS = Errors(*[0.0] * len(fields(Errors)))
KINDS = {"launch": ("c3_km2_s2", "direction_deg"),
         "burns": ("burn_part", "burn_fixed_m_s", "pointing_rad", "pointing_fixed_m_s"),
         "navigation": ("position_km",)}

SOURCES = (
    "Launch: a third of the 3-sigma values for New Horizons, C3 0.4245 km²/s², declination 0.33° and right ascension "
    "0.36° (Guo and Farquhar, New Horizons Mission Design, table 7). They are for an Atlas V with a solid third "
    "stage, and are used for every rocket. Lucy came within 0.003 km²/s² and 0.003°.",
    "Burns: the main engine of Cassini, 0.2% and 10 mm/s in size, 3.5 mrad and 17.5 mm/s in direction (the 2000 model "
    "in JPL's DESCANSO summary 17; the last figure is from the model before launch).",
    "Navigation: 10 km, as for Cassini's second Venus flyby (DESCANSO summary 17). Cassini passed Earth 9 km and Lucy "
    "13 km from the point they aimed at.",
)
NOT_MODELLED = (
    "Failures of the rocket, the engine or anything else. This is the chance to stay on course with a spacecraft that "
    "works, not the chance that the mission succeeds.",
    "The errors of a real rocket and spacecraft. These are published values of other missions, taken as normal and "
    "independent.",
    "Forces that the route leaves out, such as other planets and sunlight. Real corrections also pay for those.",
    "Moving an aim point away from a planet until late, which real missions do to avoid an impact.",
    "A new choice of dates. Every encounter keeps its planned time, although another arrival day could save up to a "
    "third of a leg's first correction.",
)


@dataclass(frozen=True)
class ReliabilityRequest:
    """An object that exists is valid; ``QuestionError`` names bad fields."""

    reserve_m_s: float = DEFAULT_RESERVE_M_S
    """What the spacecraft can spend on corrections, besides the burns of the route."""
    samples: int = 1000
    seed: int = 1

    def __post_init__(self):
        problems, (low, high) = {}, SAMPLES_LIMITS
        if type(self.reserve_m_s) not in (int, float) or not 0.0 <= self.reserve_m_s <= MOST_RESERVE_M_S:
            problems["reserve_m_s"] = f"must be from 0 to {MOST_RESERVE_M_S:,.0f} m/s"
        else:
            object.__setattr__(self, "reserve_m_s", float(self.reserve_m_s))
        if type(self.samples) is not int or not low <= self.samples <= high:
            problems["samples"] = f"must be a whole number from {low:,} to {high:,}"
        if type(self.seed) is not int or self.seed < 0:
            problems["seed"] = "must be a whole number from 0"
        if problems:
            raise QuestionError(problems)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReliabilityRequest:
        names = {field.name for field in fields(cls)}
        if unknown := {str(key): f"is not part of this request; it has {', '.join(sorted(names))}"
                       for key in data if key not in names}:
            raise QuestionError(unknown)
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Flight:
    corrections_m_s: tuple[float, ...]
    """All corrections of each leg, then the one in the final orbit. Shorter when the spacecraft was lost."""
    altitudes_km: tuple[float, ...]
    """At each flyby and at the arrival, as far as it came."""
    lost: str = ""
    """Where and how it was lost."""

    @property
    def total_m_s(self) -> float:
        return math.inf if self.lost else math.fsum(self.corrections_m_s)


# -------------------------------------------------------------------------------------------------------- one flight
def fly(definition: GravityAssist, x: Sequence[float], route: Trajectory, errors: Errors,
        random: np.random.Generator) -> Flight:
    """Fly the route ``x`` once. ``route`` is what ``definition.evaluate(x)`` gives. The random numbers are drawn in
    an order that depends on the route only, so flights with the same generator can be compared."""
    names, times = definition.sequence, np.cumsum(np.asarray(x, dtype=float))
    planets = [tuple(map(np.array, planet_state(name, time))) for name, time in zip(names, times)]
    spent, altitudes = [], []

    excess = np.array(route.legs[0].departure_velocity) - planets[0][1]
    speed = float(np.linalg.norm(excess))
    across = _across(excess / speed)
    draw = random.standard_normal(3)
    wrong = math.sqrt(max(0.0, speed**2 + errors.c3_km2_s2 * draw[0]))
    aim = excess / speed + math.radians(errors.direction_deg) * (draw[1:] @ across)
    velocity = planets[0][1] + wrong * aim / np.linalg.norm(aim)

    for i, planned in enumerate(route.legs):
        planet, (target, moving) = names[i + 1], planets[i + 1]
        try:
            cost, miss, arrival = _leg(planets[i][0], velocity, times[i], times[i + 1], target, errors, random)
        except (ArithmeticError, ValueError):
            return Flight(tuple(spent), tuple(altitudes), f"no course to {planet.capitalize()} was found")
        spent.append(cost)
        last = i == len(route.legs) - 1
        meant, incoming, mu = np.array(planned.arrival_velocity) - moving, arrival - moving, MU_PLANET[planet]
        draw = random.standard_normal(3)
        if not last and math.isinf(route.flyby_radius_km[i]):  # it only passes by
            velocity = np.array(route.legs[i + 1].departure_velocity) + incoming - meant
            altitudes.append(math.inf)
            continue
        if last:
            wanted, away = definition.arrival_pericentre_km, _across(incoming / np.linalg.norm(incoming))[0]
        else:
            leaving = np.array(route.legs[i + 1].departure_velocity) - moving
            burn = _planned_burn(meant, leaving, route.flyby_radius_km[i], mu)
            wanted, away = _aim(incoming, leaving, burn, definition.flyby_min_radius_km[i],
                                route.flyby_radius_km[i], mu)
        radius, side = _pericentre(incoming, _offset(incoming, wanted, mu) * away + miss, mu)
        altitudes.append(radius - RADIUS_KM[planet])
        if altitudes[-1] < ATMOSPHERE_KM[planet]:
            how = "hit" if altitudes[-1] <= 0.0 else "entered the atmosphere of"
            return Flight(tuple(spent), tuple(altitudes), f"{how} {planet.capitalize()}")
        if last:
            spent.append(_arrival_cost(definition, meant, incoming, radius, mu, errors, draw))
        else:
            velocity = moving + _turned(incoming, burn, radius, side, mu, errors, draw)
    return Flight(tuple(spent), tuple(altitudes))


def _leg(position, velocity, start: float, end: float, target, errors: Errors, random):
    """Cost of the corrections (m/s), how far from ``target`` it arrives (km) and the velocity there."""
    days, now, cost = end - start, start, 0.0
    for number, (when, most) in enumerate(CORRECTIONS, start=1):
        time = start + min(when, most * days) if when > 0.0 else end + max(when, most * days)
        position, velocity = _coast(position, velocity, (time - now) * DAY_S)
        unknown = errors.position_km * random.standard_normal(3) if number == len(CORRECTIONS) else 0.0
        needed = np.array(_lambert(tuple(position), tuple(target + unknown), (end - time) * DAY_S).departure_velocity)
        burn = needed - velocity
        cost += 1000.0 * float(np.linalg.norm(burn))
        velocity, now = velocity + _executed(burn, errors, random.standard_normal(3)), time
    position, velocity = _coast(position, velocity, (end - now) * DAY_S)
    return cost, position - target, velocity


def _executed(burn: np.ndarray, errors: Errors, draw: np.ndarray) -> np.ndarray:
    size = float(np.linalg.norm(burn))
    if size == 0.0:
        return burn
    along = burn / size
    in_size = math.hypot(errors.burn_part * size, 0.001 * errors.burn_fixed_m_s)
    in_direction = math.hypot(errors.pointing_rad * size, 0.001 * errors.pointing_fixed_m_s)
    return burn + in_size * draw[0] * along + in_direction * (draw[1:] @ _across(along))


# --------------------------------------------------------------------------------------------------------- at a planet
def _at(speed: float, radius: float, mu: float) -> float:
    """Speed at the lowest point of a flyby that has ``speed`` far away."""
    return math.sqrt(speed**2 + 2.0 * mu / radius)


def _planned_burn(meant: np.ndarray, leaving: np.ndarray, radius: float, mu: float) -> float:
    """Of a flyby, along the track. The search leaves crumbs below 1 cm/s, for which nobody starts an engine."""
    burn = _at(float(np.linalg.norm(leaving)), radius, mu) - _at(float(np.linalg.norm(meant)), radius, mu)
    return burn if abs(burn) > 1e-5 else 0.0


def _turn(speed: float, burn: float, radius: float, mu: float) -> tuple[float, float]:
    """The angle by which a flyby with this burn turns, and the speed far away after it."""
    after = math.sqrt(max(1e-12, (_at(speed, radius, mu) + burn)**2 - 2.0 * mu / radius))
    return sum(math.asin(1.0 / (1.0 + radius * v**2 / mu)) for v in (speed, after)), after


def _aim(incoming: np.ndarray, leaving: np.ndarray, burn: float, lowest: float, planned: float,
         mu: float) -> tuple[float, np.ndarray]:
    """The radius, not below ``lowest``, that turns ``incoming`` into the direction of ``leaving``, and the side to
    pass on. The planet turns the path towards itself, so that is the side away from ``leaving``."""
    speed = float(np.linalg.norm(incoming))
    along = incoming / speed
    square = leaving - (leaving @ along) * along
    angle = math.atan2(float(np.linalg.norm(square)), float(leaving @ along))
    low, high = lowest, max(lowest, 2.0 * planned)
    while _turn(speed, burn, high, mu)[0] > angle and high < 1e4 * planned:
        high *= 2.0
    if _turn(speed, burn, low, mu)[0] > angle:
        low = brentq(lambda radius: _turn(speed, burn, radius, mu)[0] - angle, low, high, xtol=1e-6, rtol=1e-14)
    return low, -square / np.linalg.norm(square)


def _offset(incoming: np.ndarray, radius: float, mu: float) -> float:
    """How far from the planet the straight approach passes, for a flyby with this lowest radius."""
    return radius * _at(1.0, radius, mu / float(incoming @ incoming))


def _pericentre(incoming: np.ndarray, offset: np.ndarray, mu: float) -> tuple[float, np.ndarray]:
    speed = float(np.linalg.norm(incoming))
    along = incoming / speed
    offset = offset - (offset @ along) * along
    size, bend = float(np.linalg.norm(offset)), mu / speed**2
    return size**2 / (bend + math.hypot(bend, size)), offset / size


def _turned(incoming: np.ndarray, burn: float, radius: float, side: np.ndarray, mu: float, errors: Errors,
            draw: np.ndarray) -> np.ndarray:
    """Velocity relative to the planet after the flyby and its planned burn."""
    speed, off = float(np.linalg.norm(incoming)), np.zeros(2)
    if burn:
        size = abs(burn)
        off = (math.hypot(errors.pointing_rad * size, 0.001 * errors.pointing_fixed_m_s)
               / _at(speed, radius, mu) * draw[1:])
        burn += math.hypot(errors.burn_part * size, 0.001 * errors.burn_fixed_m_s) * draw[0]
    along, (turn, after) = incoming / speed, _turn(speed, burn, radius, mu)
    turn += off[0]
    return after * (math.cos(turn) * along - math.sin(turn) * side + off[1] * np.cross(along, side))


def _arrival_cost(definition: GravityAssist, meant: np.ndarray, incoming: np.ndarray, radius: float, mu: float,
                  errors: Errors, draw: np.ndarray) -> float:
    """What the arrival costs more than planned (m/s): a larger insertion burn for a faster approach, and a burn at the
    lowest point that then gives the orbit its planned highest point."""
    low, eccentricity = definition.arrival_pericentre_km, definition.arrival_eccentricity
    high = low * (1.0 + eccentricity) / (1.0 - eccentricity)

    def burn_at(velocity: np.ndarray, r: float) -> float:
        return _at(float(np.linalg.norm(velocity)), r, mu) - math.sqrt(2.0 * mu * high / (r * (high + r)))

    burn = burn_at(incoming, low)
    done = burn + math.hypot(errors.burn_part * burn, 0.001 * errors.burn_fixed_m_s) * draw[0]
    more = abs(burn) - abs(burn_at(meant, low))
    return 1000.0 * (max(0.0, more) + abs(burn_at(incoming, radius) - done))


def _across(along: np.ndarray) -> np.ndarray:
    """Two unit vectors square to ``along`` and to each other, as rows."""
    first = np.cross(along, np.eye(3)[int(np.argmin(np.abs(along)))])
    first = first / np.linalg.norm(first)
    return np.array([first, np.cross(along, first)])


def _coast(position: np.ndarray, velocity: np.ndarray, seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """Two-body motion around the Sun, in universal variables (Vallado, Fundamentals of Astrodynamics, algorithm 8)."""
    r0, root = float(np.linalg.norm(position)), math.sqrt(MU_SUN)
    radial, inverse_axis = float(position @ velocity) / root, 2.0 / r0 - float(velocity @ velocity) / MU_SUN
    target = root * seconds

    def at(s: float) -> tuple[float, float, float, float]:
        z = inverse_axis * s * s
        if z > 1e-6:
            angle = math.sqrt(z)
            c2, c3 = (1.0 - math.cos(angle)) / z, (angle - math.sin(angle)) / angle**3
        elif z < -1e-6:
            angle = math.sqrt(-z)
            c2, c3 = (math.cosh(angle) - 1.0) / -z, (math.sinh(angle) - angle) / angle**3
        else:
            c2, c3 = 0.5 - z / 24.0, 1.0 / 6.0 - z / 120.0
        time = s**3 * c3 + radial * s * s * c2 + r0 * s * (1.0 - z * c3)
        return time, s * s * c2 + radial * s * (1.0 - z * c3) + r0 * (1.0 - z * c2), c2, c3

    # Time grows with s at a rate that is the distance from the Sun, so the root is bracketed and unique.
    low, high = 0.0, target / r0
    while at(high)[0] < target:
        low, high = high, 2.0 * high
    s = 0.5 * (low + high)
    for _ in range(100):
        time, distance, c2, c3 = at(s)
        low, high = (s, high) if time < target else (low, s)
        step = (target - time) / distance
        s = s + step if low <= s + step <= high else 0.5 * (low + high)
        if abs(step) <= 1e-14 * s:
            break
    time, distance, c2, c3 = at(s)
    z = inverse_axis * s * s
    f, g = 1.0 - s * s * c2 / r0, seconds - s**3 * c3 / root
    there = f * position + g * velocity
    return there, (root / (r0 * distance) * s * (z * c3 - 1.0)) * position + (1.0 - s * s * c2 / distance) * velocity


# ------------------------------------------------------------------------------------------------------ many flights
def fly_many(definition: GravityAssist, x: Sequence[float], errors: Errors, samples: int, seed: int,
             progress: Callable[[int], None] = lambda done: None) -> list[Flight]:
    route, flights = definition.evaluate(x), []
    for number in range(samples):
        flights.append(fly(definition, x, route, errors, np.random.default_rng([seed, number])))
        if number % 50 == 49:
            progress(number + 1)
    return flights


def assess(definition: GravityAssist, x: Sequence[float], request: ReliabilityRequest, errors: Errors = Errors(),
           progress: Callable[[int, int], None] = lambda done, total: None) -> dict:
    """The success rate with its interval, the reserve that flights need, and which error costs most."""
    runs, total = {"all": errors}, (1 + len(KINDS)) * request.samples
    runs |= {kind: replace(NO_ERRORS, **{name: getattr(errors, name) for name in names})
             for kind, names in KINDS.items()}
    flown = {}
    for number, (kind, only) in enumerate(runs.items()):
        flown[kind] = fly_many(definition, x, only, request.samples, request.seed,
                               lambda done, before=number * request.samples: progress(before + done, total))
    flights = flown["all"]
    good = sum(flight.total_m_s <= request.reserve_m_s for flight in flights)
    lost: dict[str, int] = {}
    for flight in flights:
        if flight.lost:
            lost[flight.lost] = lost.get(flight.lost, 0) + 1
    stops = [f"to {planet.capitalize()}" for planet in definition.sequence[1:]] + ["into the final orbit"]
    whole = [flight for flight in flights if not flight.lost]
    route = definition.evaluate(x)
    planned = [*(radius - RADIUS_KM[planet] for planet, radius in zip(definition.sequence[1:], route.flyby_radius_km)),
               definition.arrival_pericentre_km - RADIUS_KM[definition.sequence[-1]]]
    passes = []
    for i, (planet, altitude) in enumerate(zip(definition.sequence[1:], planned)):
        seen = [flight.altitudes_km[i] for flight in flights if len(flight.altitudes_km) > i]
        if math.isinf(altitude) or not seen:
            continue
        low, high = np.quantile(seen, (0.005, 0.995))
        allowed = (definition.flyby_min_radius_km[i] - RADIUS_KM[planet] if i < len(definition.flyby_min_radius_km)
                   else None)
        passes.append({"planet": planet, "planned_km": altitude, "low_km": float(low), "high_km": float(high),
                       "atmosphere_km": ATMOSPHERE_KM[planet],
                       "allowed_km": allowed,
                       "below_allowed": 0 if allowed is None else sum(value < allowed for value in seen) / len(seen)})
    return {
        "success": {**share(good, request.samples), "good": good, "samples": request.samples},
        "lost": [{"why": why, "flights": count} for why, count in sorted(lost.items(), key=lambda item: -item[1])],
        "too_costly": request.samples - good - sum(lost.values()),
        "needed_m_s": [needed([flight.total_m_s for flight in flights], part) for part in QUANTILES],
        "steps": [{"what": what, **{name: float(np.quantile([flight.corrections_m_s[i] for flight in whole], part))
                                    for name, part in (("median_m_s", 0.5), ("p99_m_s", 0.99))}}
                  for i, what in enumerate(stops)] if whole else [],
        "alone": [{"error": kind, **needed([flight.total_m_s for flight in flown[kind]], 0.99)} for kind in KINDS],
        "passes": passes}


def share(good: int, samples: int) -> dict:
    """A share with its exact (Clopper-Pearson) interval."""
    interval = binomtest(good, samples).proportion_ci(CONFIDENCE, method="exact")
    return {"rate": good / samples, "low": float(interval.low), "high": float(interval.high),
            "confidence": CONFIDENCE}


def needed(costs: Sequence[float], part: float) -> dict:
    """The reserve that this part of the flights stays within, with an interval from the order of the samples. A value
    is None when so many are lost, or so few were flown, that there is no such reserve."""
    ordered, count = sorted(costs), len(costs)
    low, high = (int(binom.ppf(q, count, part)) for q in ((1 - CONFIDENCE) / 2, (1 + CONFIDENCE) / 2))

    def value(rank: int) -> float | None:
        return ordered[rank - 1] if 1 <= rank <= count and math.isfinite(ordered[rank - 1]) else None

    return {"part": part, "m_s": value(math.ceil(part * count)), "low_m_s": value(low), "high_m_s": value(high + 1)}


# ------------------------------------------------------------------------------------------------- in plain words
ERROR_NAMES = {"launch": "Launch", "burns": "Burns", "navigation": "Navigation"}
FLOWN = {"route": "the route as it was found. No launch that works is planned",
         "launch": "the route that the planned launch begins", "ascent": "the route that the flown ascent begins"}


def success_text(record: Mapping) -> str:
    """The verdict of a record of ``reliability_commands``."""
    result = record["result"]
    success, reserve = result["success"], record["request"]["reserve_m_s"]
    lines = [f"{success['good']:,} of {success['samples']:,} flights stay on course with {reserve:,.0f} m/s for "
             f"corrections: {success['rate']:.1%}, between {success['low']:.1%} and {success['high']:.1%} with "
             f"{success['confidence']:.0%} confidence."]
    if result["too_costly"]:
        lines.append(f"{result['too_costly']:,} need more than the reserve.")
    return " ".join([*lines, *(f"{row['flights']:,}: {row['why']}." for row in result["lost"])])


def limits_text(record: Mapping) -> str:
    """Which flybys go lower than the question allows, which is not counted as a failure. Empty when none does."""
    low = [f"{row['below_allowed']:.0%} of flights pass {row['planet'].capitalize()} lower than the "
           f"{row['allowed_km']:,.0f} km that the question allows." for row in record["result"]["passes"]
           if row["below_allowed"] >= 0.005]
    return " ".join([*low, "They count as on course while they stay above the atmosphere. Ask for a higher flyby to "
                           "keep a margin."]) if low else ""


def reserve_text(row: Mapping) -> str:
    if row["m_s"] is None:
        return "no reserve is enough"
    low, high = ("?" if value is None else f"{value:,.0f}" for value in (row["low_m_s"], row["high_m_s"]))
    return f"{row['m_s']:,.0f} m/s ({low} to {high})"
