"""From the route's last leg into the orbit at the target, with an engine that needs time. No files here; see
``arrival_commands``.

**What the route says.** It ends at the centre of the target, which has no size and no pull there, and one instant burn
enters the orbit. Here the spacecraft leaves that route some days before, with a correction that aims it beside the
planet. The planet pulls it in, the engine brakes against the direction of flight around the lowest point, and the
orbit that results is flown on.

**The aim.** The correction and the approach follow from the speed with which the planet is approached far away, so
that speed is what the search changes: from the lowest point the path is flown back to the moment of the correction,
until it meets the route there. The planet's pull brings the spacecraft in earlier than the route says, by weeks at
Jupiter, so the time of the lowest point is the one that costs least and not the route's.

**The burn.** A long burn also lowers or raises the lowest point. The height of the approach, the start and the length
of the burn are chosen together, for the asked orbit with the least propellant.

**Forces.** The planet and the Sun, both as points. The planet is where the route has it at the arrival, and falls
around the Sun from there. The route's own planet positions also turn slowly with their frame, by some thousand
kilometres in a month, which no force explains (see ``home``).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, minimize_scalar, root

from orbitopt.evolve.problems.gravity_assist import DAY_S, MU_PLANET, MU_SUN, GravityAssist, planet_state

from .launch import DEFAULT_ISP_S, G0_M_S2, ISP_LIMITS_S, MOST_PAYLOAD_KG
from .reliability import ATMOSPHERE_KM, _coast
from .tour import RADIUS_KM, QuestionError, TourQuestion, sphere_of_influence_km
from .verify import _ecliptic_of

CORRECTION_DAYS, CORRECTION_SPHERES, CORRECTION_PART = 30.0, 3.0, 0.5
"""The approach is corrected 30 days before the arrival, or this many radii of the planet's sphere of influence away
when that is earlier, but at most this part of the last leg before it. The route knows nothing of the planet's pull, so
a correction inside the sphere would pay for all of it at once."""
DEFAULT_THRUST_N = 1000.0
"""An assumption, close to the six engines of 170 N with which Mars Reconnaissance Orbiter braked."""
THRUST_LIMITS_N = (1.0, 1e7)
TOLERANCE_KM, TOLERANCE_PART = 10.0, 1e-4
"""How far the lowest and the highest altitude may be from the asked ones, and the second calculation from the first.
For the highest one it may also be this part of its radius, because on a very long orbit 1 mm/s moves it by
kilometres."""
REVOLUTIONS = 2
OBLIQUITY_DEG = 23.4392911
POLES_DEG = {"mercury": (281.0103, 61.4155), "venus": (272.76, 67.16), "earth": (0.0, 90.0),
             "mars": (317.681, 52.887), "jupiter": (268.057, 64.495), "saturn": (40.589, 83.537),
             "uranus": (257.311, -15.175), "neptune": (299.36, 43.46)}
"""Right ascension and declination of the north pole at J2000 (IAU Working Group on Cartographic Coordinates). They
only give the inclination its meaning."""

NOT_MODELLED = (
    "The planet as anything but a point: no flattening, no atmosphere drag, and no moons or rings, which the approach "
    "may cross.",
    "An engine that fails, starts late or pushes unevenly. Thrust and direction are exact.",
    "Turning the spacecraft before and during the burn, and a loss of contact behind the planet.",
    "The positions of the planets are those of the route, so its error is here too.",
)


class NoArrival(ValueError):
    """Nothing could be flown for this route and spacecraft."""


@dataclass(frozen=True)
class ArrivalRequest:
    """The spacecraft as it arrives. An object that exists is valid; ``QuestionError`` names bad fields."""

    mass_kg: float
    """Before the correction of the approach."""
    thrust_n: float = DEFAULT_THRUST_N
    isp_s: float = DEFAULT_ISP_S
    inclination_deg: float | None = None
    """Against the planet's equator. None takes the smallest that the approach allows."""

    def __post_init__(self):
        problems = {}
        for name, low, high, unit in (("mass_kg", 1.0, MOST_PAYLOAD_KG, "kg"), ("thrust_n", *THRUST_LIMITS_N, "N"),
                                      ("isp_s", *ISP_LIMITS_S, "s"), ("inclination_deg", 0.0, 180.0, "degrees")):
            value = getattr(self, name)
            if value is None and name == "inclination_deg":
                continue
            if type(value) not in (int, float) or not low <= value <= high:
                problems[name] = f"must be from {low:,.0f} to {high:,.0f} {unit}"
            else:
                object.__setattr__(self, name, float(value))
        if problems:
            raise QuestionError(problems)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ArrivalRequest:
        names = {field.name for field in fields(cls)}
        problems = {str(key): f"is not part of an arrival; it has {', '.join(sorted(names))}"
                    for key in data if key not in names}
        if "mass_kg" not in data:
            problems["mass_kg"] = "is missing. Give it, or plan a launch, which knows the mass"
        if problems:
            raise QuestionError(problems)
        return cls(**data)

    @classmethod
    def from_engine(cls, engine_key: str, mass_kg: float, *, count: int = 1,
                    inclination_deg: float | None = None) -> ArrivalRequest:
        """Build an ``ArrivalRequest`` from ``count`` engines in ``orbitopt.launch.spacecraft_engines``."""
        from orbitopt.launch.spacecraft_engines import get_spacecraft_engine

        engine = get_spacecraft_engine(engine_key)
        return cls(mass_kg=mass_kg, inclination_deg=inclination_deg, **engine.to_arrival_kwargs(count=count))

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Path:
    """Motion relative to the planet: route time (days), km and km/s in the route's frame, and mass (kg)."""

    times: np.ndarray
    positions: np.ndarray
    velocities: np.ndarray
    masses: np.ndarray


@dataclass(frozen=True)
class Arrival:
    planet: str
    home: Home
    passing: float
    """When the lowest point is passed, in the route's time."""
    late_days: float
    """When the lowest point is passed after the route's arrival. Negative when before."""
    correction_m_s: float
    correction: np.ndarray
    """Its direction and size, km/s."""
    approach: Path
    """From the correction to the start of the burn."""
    burn: Path
    orbit: Path
    """``REVOLUTIONS`` times around, without the engine."""
    excess_km_s: float
    planned_dv_m_s: float
    """The instant burn of the route."""
    instant_dv_m_s: float
    """An instant burn from this approach."""
    burn_dv_m_s: float
    low_km: float
    high_km: float
    """Lowest and highest altitude of the orbit when the engine stops."""
    pole: np.ndarray
    period_days: float
    inclination_deg: float
    inclination_limits_deg: tuple[float, float]
    lowest_km: tuple[float, ...]
    """Altitude at the approach's lowest point and at each later one, as flown."""
    reflight_km: tuple[float, float]
    """How far the lowest and the highest altitude are off in the second calculation."""


# ------------------------------------------------------------------------------------------------------ the arrival
def arrive(question: TourQuestion, x: Sequence[float], request: ArrivalRequest) -> Arrival:
    """Fly the end of the route ``x``. Raises ``NoArrival``."""
    definition = question.definition
    planet, mu, route = definition.sequence[-1], MU_PLANET[definition.sequence[-1]], definition.evaluate(x)
    end = math.fsum(x)
    excess = np.array(route.legs[-1].arrival_velocity) - np.array(planet_state(planet, end)[1])
    crossing = CORRECTION_SPHERES * sphere_of_influence_km(planet) / float(np.linalg.norm(excess)) / DAY_S
    begin = end - min(max(CORRECTION_DAYS, crossing), CORRECTION_PART * x[-1])
    home = Home.of(planet, end)
    leaves = np.array(planet_state(definition.sequence[-2], end - x[-1])[0])
    there, moving = _coast(leaves, np.array(route.legs[-1].departure_velocity), (begin - end + x[-1]) * DAY_S)
    position, velocity = (mine - its for mine, its in zip((there, moving), home.at(begin)))
    low, high = _radii(definition)
    pole = pole_of(planet, x[0])

    tilt = request.inclination_deg

    def meet(passing: float, radius: float, guess: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The approach that passes its lowest point then, and the correction for it."""
        found = _meet(home, position, begin, guess, passing, radius, pole, tilt)
        return found, _back(home, found, passing, radius, pole, tilt, begin)[1] - velocity

    passing, excess = _best_time(lambda time, guess: meet(time, low, guess), begin, end, excess, low, high, home.mu)
    radius, plan = low, None
    for _ in range(4):  # the height of the approach hardly changes its speed, so this settles at once
        excess, correction = meet(passing, radius, excess)
        mass = request.mass_kg * math.exp(-1000.0 * np.linalg.norm(correction) / (request.isp_s * G0_M_S2))
        plan = planned, lead, seconds = _plan_burn(home, excess, passing, pole, request, mass, low, high, plan)
        settled, radius = abs(planned - radius) < 1e-4, planned
        if settled:
            break
    excess, correction = meet(passing, radius, excess)

    start = np.concatenate((position, velocity + correction, [mass]))
    ignition = passing - lead / DAY_S
    approach = _fly(home, start, begin, ignition, 0.0, 1.0, 600)
    burn = _fly(home, _last(approach), ignition, ignition + seconds / DAY_S, request.thrust_n, request.isp_s, 200)
    after = _last(burn)
    bottom, top = _apsides(after, mu)
    if not math.isfinite(top):
        raise NoArrival("The spacecraft is not captured")
    period = 2.0 * math.pi * math.sqrt((0.5 * (bottom + top))**3 / mu) / DAY_S
    orbit = _fly(home, after, burn.times[-1], burn.times[-1] + REVOLUTIONS * period, 0.0, 1.0, 400 * REVOLUTIONS)
    speed, size = float(np.linalg.norm(excess)), RADIUS_KM[planet]
    normal = np.cross(after[:3], after[3:6])
    least = math.degrees(math.asin(abs(float(excess @ pole)) / speed))
    again = _refly(home, there, moving + correction, begin, mass, ignition, seconds, request)
    return Arrival(
        planet=planet, home=home, passing=passing, late_days=passing - end,
        correction_m_s=1000.0 * float(np.linalg.norm(correction)), correction=correction,
        approach=approach, burn=burn, orbit=orbit, excess_km_s=speed, planned_dv_m_s=route.insertion_dv_m_s,
        instant_dv_m_s=1000.0 * (math.sqrt(speed**2 + 2.0 * mu / low) - _speed_at(low, low, high, mu)),
        burn_dv_m_s=request.isp_s * G0_M_S2 * math.log(burn.masses[0] / burn.masses[-1]),
        low_km=bottom - size, high_km=top - size, pole=pole, period_days=period,
        inclination_deg=math.degrees(math.acos(float(normal @ pole) / float(np.linalg.norm(normal)))),
        inclination_limits_deg=(least, 180.0 - least),
        lowest_km=tuple(value - size for value in _lowest(approach, burn, orbit)),
        reflight_km=(abs(again[0] - bottom), abs(again[1] - top)))


def tolerances_km(planet: str, high_km: float) -> tuple[float, float]:
    """For the lowest and for the highest altitude."""
    return TOLERANCE_KM, max(TOLERANCE_KM, TOLERANCE_PART * (high_km + RADIUS_KM[planet]))


def problems_of(question: TourQuestion, found: Arrival) -> list[str]:
    """Why this arrival does not work. Empty when it does."""
    low, high = question.arrival_orbit_km
    floor, problems = ATMOSPHERE_KM[found.planet], []
    near, far = tolerances_km(found.planet, high)
    if abs(found.low_km - low) > near or abs(found.high_km - high) > far:
        problems.append(f"The burn ends in an orbit of {found.low_km:,.0f} by {found.high_km:,.0f} km instead of "
                        f"{low:,.0f} by {high:,.0f} km")
    if min(found.lowest_km) < floor:
        problems.append(f"The spacecraft comes down to {min(found.lowest_km):,.0f} km, and the atmosphere of "
                        f"{found.planet.capitalize()} begins at about {floor:,.0f} km")
    if found.reflight_km[0] > near or found.reflight_km[1] > far:
        problems.append("The second calculation ends in another orbit. Its lowest and highest altitude are {:,.1f} and "
                        "{:,.1f} km off".format(*found.reflight_km))
    return problems


# ---------------------------------------------------------------------------------------------------- the approach
def _radii(definition: GravityAssist) -> tuple[float, float]:
    low, eccentricity = definition.arrival_pericentre_km, definition.arrival_eccentricity
    return low, low * (1.0 + eccentricity) / (1.0 - eccentricity)


def pole_of(planet: str, launch: float) -> np.ndarray:
    """Unit vector to its north pole in the frame of a route that starts then."""
    right, up = map(math.radians, POLES_DEG[planet])
    x, y, z = math.cos(up) * math.cos(right), math.cos(up) * math.sin(right), math.sin(up)
    tilt = math.radians(OBLIQUITY_DEG)
    return _ecliptic_of(launch) @ np.array(
        [x, math.cos(tilt) * y + math.sin(tilt) * z, math.cos(tilt) * z - math.sin(tilt) * y])


def _lowest_state(excess: np.ndarray, radius: float, pole: np.ndarray, inclination: float | None,
                  mu: float) -> tuple[np.ndarray, np.ndarray]:
    """Position and velocity at the lowest point of the hyperbola that is approached with ``excess``."""
    speed = float(np.linalg.norm(excess))
    along = excess / speed
    level = pole - (pole @ along) * along
    reach = float(np.linalg.norm(level))
    normal = level / reach
    if inclination is not None:
        part = math.cos(math.radians(inclination)) / reach
        if abs(part) > 1.0:
            least = math.degrees(math.acos(min(1.0, reach)))
            raise NoArrival(f"This approach can enter orbits with an inclination from {least:.1f} to "
                            f"{180.0 - least:.1f} degrees, not {inclination:g}")
        normal = part * normal + math.sqrt(1.0 - part**2) * np.cross(along, normal)
    beside, inverse = np.cross(along, normal), 1.0 / (1.0 + radius * speed**2 / mu)
    rest = math.sqrt(1.0 - inverse**2)
    return (radius * (inverse * along + rest * beside),
            math.sqrt(speed**2 + 2.0 * mu / radius) * (rest * along - inverse * beside))


def _back(home: Home, excess, passing: float, radius: float, pole, inclination, begin: float):
    """The path to that lowest point, flown back to ``begin``: position and velocity there."""
    position, velocity = _lowest_state(excess, radius, pole, inclination, home.mu)
    state = _fly(home, np.concatenate((position, velocity, [1.0])), passing, begin, 0.0, 1.0, 2)
    return state.positions[-1], state.velocities[-1]


def _best_time(meet, begin: float, end: float, excess, low: float, high: float,
               mu: float) -> tuple[float, np.ndarray]:
    """When to pass the lowest point so that the correction and an instant burn cost least, and the speed then."""
    known = [(end, excess)]

    def cost(time: float) -> float:
        guess = min(known, key=lambda entry: abs(entry[0] - time))
        # The same way in another time. The nearest answer so far is close enough to start from.
        found, correction = meet(time, np.asarray(guess[1]) * (guess[0] - begin) / (time - begin))
        known.append((time, found))
        return float(np.linalg.norm(correction)) + math.sqrt(found @ found + 2.0 * mu / low) - _speed_at(
            low, low, high, mu)

    whole = end - begin
    best = minimize_scalar(cost, bounds=(end - 0.4 * whole, end + 0.1 * whole), method="bounded",
                           options={"xatol": 1e-4 * whole}).x
    return float(best), min(known, key=lambda entry: abs(entry[0] - best))[1]


def _meet(home: Home, position, begin: float, excess, passing: float, radius: float, pole, inclination) -> np.ndarray:
    seconds = (passing - begin) * DAY_S
    found = root(lambda v: (_back(home, v, passing, radius, pole, inclination, begin)[0] - position) / seconds, excess,
                 tol=1e-12)
    if float(np.linalg.norm(found.fun)) * seconds > 1.0:
        raise NoArrival("No course from the route to the planet was found")
    return found.x


# -------------------------------------------------------------------------------------------------------- the burn
def _plan_burn(home: Home, excess, passing: float, pole, request: ArrivalRequest, mass: float, low: float, high: float,
               known: tuple[float, float, float] | None) -> tuple[float, float, float]:
    """Lowest radius of the approach, seconds from the start of the burn to that point, and length of the burn.
    ``known`` is the plan for nearly the same approach; it says already which part of the burn comes first."""
    mu, flow = home.mu, request.thrust_n / (request.isp_s * G0_M_S2)
    speed = float(np.linalg.norm(excess))
    instant = 1000.0 * (math.sqrt(speed**2 + 2.0 * mu / low) - _speed_at(low, low, high, mu))
    guess = mass * (1.0 - math.exp(-instant / (request.isp_s * G0_M_S2))) / flow
    longest = 0.98 * mass / flow

    def fly(radius: float, seconds: float, part: float) -> tuple[float, float]:
        state = np.concatenate((*_lowest_state(excess, radius, pole, request.inclination_deg, mu), [mass]))
        before = passing - part * seconds / DAY_S
        there = _last(_fly(home, state, passing, before, 0.0, 1.0, 2))
        return _apsides(_last(_fly(home, there, before, before + seconds / DAY_S, request.thrust_n, request.isp_s,
                                   2)), mu)

    best: dict[float, tuple[float, float, float]] = {}
    last = np.array([1.0, 1.0])

    def cost(part: float) -> float:
        nonlocal last

        def off(z: np.ndarray) -> list[float]:
            bottom, top = fly(z[0] * low, z[1] * guess, part)
            # In 1/r an orbit that is still open is only a little further away than a very high one.
            return [bottom / low - 1.0, low / top - low / high]

        found = least_squares(off, last, bounds=([0.3, 0.5], [3.0, max(1.01, min(6.0, longest / guess))]),
                              x_scale=[0.1, 0.1], xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=60)
        best[part] = (found.x[0] * low, found.x[1] * guess, float(np.linalg.norm(found.fun)))
        if best[part][2] < 1e-3:
            last = found.x
        return found.x[1] + 1e3 * best[part][2]

    weak = (f"An engine of {request.thrust_n:,.0f} N is too weak to brake {mass:,.0f} kg into this orbit in one burn. "
            f"An instant burn would need {instant:,.0f} m/s, which takes it {guess / 60:,.0f} min")
    if guess >= longest:
        raise NoArrival("The spacecraft has not enough mass for the propellant of this burn")
    if guess > 2.0 * sphere_of_influence_km(home.planet) / speed:
        raise NoArrival(f"{weak}, longer than the whole way past the planet")
    if known:
        last = np.array([known[0] / low, known[2] / guess])
        cost(known[1] / known[2])
    else:
        minimize_scalar(cost, bounds=(0.3, 0.7), method="bounded", options={"xatol": 1e-2})
    part = min(best, key=lambda k: best[k][1] / guess + 1e3 * best[k][2])
    radius, seconds, miss = best[part]
    if miss > 1e-2:
        raise NoArrival(weak)
    return radius, part * seconds, seconds


# ---------------------------------------------------------------------------------------------------------- motion
@dataclass(frozen=True)
class Home:
    """The target, which falls around the Sun from where the route has it at the arrival, ``time``."""

    planet: str
    time: float
    position: np.ndarray
    velocity: np.ndarray

    @classmethod
    def of(cls, planet: str, time: float) -> Home:
        return cls(planet, time, *map(np.array, planet_state(planet, time)))

    @property
    def mu(self) -> float:
        return MU_PLANET[self.planet]

    def at(self, time: float) -> tuple[np.ndarray, np.ndarray]:
        """Position and velocity around the Sun."""
        seconds = (time - self.time) * DAY_S
        if seconds >= 0.0:
            return _coast(self.position, self.velocity, seconds)
        position, velocity = _coast(self.position, -self.velocity, -seconds)
        return position, -velocity


def _fly(home: Home, state: np.ndarray, start: float, stop: float, thrust_n: float, isp_s: float,
         samples: int) -> Path:
    """Relative to the planet, which falls around the Sun itself, so only the difference of the Sun's pull counts."""
    mu, flow = home.mu, thrust_n / (isp_s * G0_M_S2)

    def slope(t: float, s: np.ndarray) -> np.ndarray:
        r, v = s[:3], s[3:6]
        sun = home.at(start + t / DAY_S)[0]
        whole = sun + r
        pull = -mu * r / math.sqrt(r @ r)**3 + MU_SUN * (sun / math.sqrt(sun @ sun)**3
                                                          - whole / math.sqrt(whole @ whole)**3)
        if thrust_n:
            pull = pull - 0.001 * thrust_n / s[6] * v / math.sqrt(v @ v)
        return np.concatenate((v, pull, [-flow]))

    seconds = (stop - start) * DAY_S
    marks = np.linspace(0.0, seconds, samples)
    dense = solve_ivp(slope, (0.0, seconds), state, method="DOP853", rtol=1e-11,
                      atol=[1e-6] * 3 + [1e-10] * 3 + [1e-9], dense_output=samples > 2)
    if samples > 2:  # as close together as the path bends, which equal steps would miss near the planet
        steps = np.interp(np.linspace(0.0, 1.0, samples), np.linspace(0.0, 1.0, len(dense.t)), dense.t)
        marks = np.unique(np.concatenate((marks[:: max(1, samples // 100)], steps, [0.0, seconds])))
        y = dense.sol(marks)
        y[:, 0], y[:, -1] = dense.y[:, 0], dense.y[:, -1]
    else:
        marks, y = dense.t[[0, -1]], dense.y[:, [0, -1]]
    return Path(start + marks / DAY_S, y[:3].T, y[3:6].T, y[6])


def _refly(home: Home, position, velocity, begin: float, mass: float, ignition: float, seconds: float,
           request: ArrivalRequest) -> tuple[float, float]:
    """The same correction and burn flown again around the Sun, not relative to the planet, and with another method."""
    mu = home.mu

    def slope(t: float, s: np.ndarray, burning: bool) -> np.ndarray:
        there, moving = home.at(begin + t / DAY_S)
        away, against = s[:3] - there, s[3:6] - moving
        pull = -MU_SUN * s[:3] / np.linalg.norm(s[:3])**3 - mu * away / np.linalg.norm(away)**3
        if burning:
            pull -= 0.001 * request.thrust_n / s[6] * against / np.linalg.norm(against)
        return np.concatenate((s[3:6], pull, [-request.thrust_n / (request.isp_s * G0_M_S2) if burning else 0.0]))

    state, now = np.concatenate((position, velocity, [mass])), 0.0
    for length, burning in (((ignition - begin) * DAY_S, False), (seconds, True)):
        flown = solve_ivp(slope, (now, now + length), state, method="LSODA", args=(burning,), rtol=1e-12,
                          atol=[1e-5] * 3 + [1e-11] * 3 + [1e-9])
        state, now = flown.y[:, -1], now + length
    there, moving = home.at(begin + now / DAY_S)
    return _apsides(np.concatenate((state[:3] - there, state[3:6] - moving)), mu)


def _last(path: Path) -> np.ndarray:
    return np.concatenate((path.positions[-1], path.velocities[-1], [path.masses[-1]]))


def _speed_at(radius: float, low: float, high: float, mu: float) -> float:
    return math.sqrt(mu * (2.0 / radius - 2.0 / (low + high)))


def _apsides(state: np.ndarray, mu: float) -> tuple[float, float]:
    """Lowest and highest radius of the orbit around the planet alone. The highest is negative when it is open."""
    r, v = state[:3], state[3:6]
    inverse_axis = 2.0 / float(np.linalg.norm(r)) - float(v @ v) / mu
    momentum = np.cross(r, v)
    part = float(momentum @ momentum) / mu
    eccentricity = math.sqrt(max(0.0, 1.0 - part * inverse_axis))
    opening = 1.0 - eccentricity
    return part / (1.0 + eccentricity), part / opening if opening else math.inf


def _lowest(approach: Path, burn: Path, orbit: Path) -> list[float]:
    first = np.linalg.norm(np.concatenate((approach.positions, burn.positions)), axis=1).min()
    heights = np.linalg.norm(orbit.positions, axis=1)
    dips = [heights[i] for i in range(1, len(heights) - 1) if heights[i - 1] > heights[i] <= heights[i + 1]]
    return [float(value) for value in (first, *dips, heights.min())]
