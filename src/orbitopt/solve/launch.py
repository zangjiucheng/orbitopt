"""From a tour that starts at Earth to a rocket launch that really begins it. No files here; see ``launch_commands``.

**What the route's departure means.** The route departs at the escape burn, the moment the rocket leaves its parking
orbit. Patched conics give Earth's pull no size and no duration, so at that moment the route is at Earth's centre and
already has the speed it keeps after escaping. The spacecraft is then in the parking orbit instead. It leaves Earth's
sphere of influence two or three days later, and ``Edge`` measures how far it is from the route there.

**Time.** The route counts days of TDB since 2000-01-01 12:00 TDB. Launch windows are in UTC. ``orbitopt.timescales``
converts between them, about 69 seconds, and assumes no leap second after its table ends.

**Agreement.** A launch window fixes the time of the escape burn, and the route's departure fixes the direction that
the window has to serve. ``openings`` therefore takes the windows within a day of the route's departure and, for each,
solves the route again for a departure at the burn, asks for the window again, and repeats until the two times differ
by less than ``TOLERANCE_S``.

**Frame.** The route's ecliptic is that of the launch date, and the launch code measures Earth's rotation from the
equinox of date, so directions pass between them with the tilt of the equator alone.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from functools import lru_cache, partial
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize, root

from orbitopt.evolve.problems.gravity_assist import (
    AU_KM, DAY_S, MU_PLANET, MU_SUN, GravityAssist, Trajectory, planet_state)
from orbitopt.launch.injection import (
    InjectionPlan, InjectionTarget, LaunchToOrbit, equatorial_to_ecliptic, plan_departure)
from orbitopt.launch.launch_injection import (
    DEFAULT_ASCENT_DOWNRANGE_DEG,
    DEFAULT_ASCENT_TIME_S,
    DEFAULT_MIN_COAST_S,
    DEFAULT_PARKING_ALTITUDE_KM,
    LaunchInjection,
    LaunchSpec,
    launch_to_injection,
)
from orbitopt.launch.launch_sites import default_launch_sites, get_launch_site
from orbitopt.launch.launch_vehicles import get_launch_vehicle, known_vehicles
from orbitopt.launch.launch_windows import (
    MU_EARTH_KM3_S2, R_EARTH_KM, asymptote_from_v_inf, asymptote_launch_windows, geocentric_latitude_deg)
from orbitopt.timescales import tdb_seconds_to_utc_mjd2000, utc_mjd2000_to_tdb_seconds

from .search import CLOSE
from .tour import QuestionError, TourQuestion
from .verify import compare_planets, refly

TOLERANCE_S = 1.0
"""Largest difference between the escape burn and the route's departure. On the steepest route tried, one second changes
the total by 0.01 m/s, and the numerical check of the escape burn allows 0.5 m/s. Times are printed to the second."""
MAX_ROUNDS = 8
"""A window moves by about four minutes a day, so each round leaves less than a hundredth of the last difference."""
DEFAULT_ISP_S = 320.0
"""An assumption, typical of a storable two-propellant engine in vacuum."""
MOST_MISS_KM = 10.0
"""The limit that the re-flight of the route has for the same thing."""
ISP_LIMITS_S = (150.0, 500.0)
"""Chemical engines. The route's burns are instant, which a weak electric engine cannot fly."""
MOST_PAYLOAD_KG = 200_000.0
G0_M_S2 = 9.80665
RESTARTS_NEEDED = 1
"""The upper stage burns into the parking orbit, waits, and burns once more to escape."""

NOT_MODELLED = (
    "The ascent is a simple arc of fixed length and duration into the parking orbit, not a flown one. Ten minutes and "
    "20 degrees are the same for every rocket and site.",
    "The payload table is taken to hold due east from the site where the rocket mostly flies. For another site or "
    "direction only the change in speed from Earth's rotation is counted. Turns, drop zones and a rocket's own parking "
    "orbit are not, and a rocket may never have flown from the chosen site.",
    "The mass is that of the whole spacecraft at separation. Adapters, margins, and propellant for corrections and "
    "attitude are not taken off.",
    "Every burn is instant, and the escape is flown with Earth's pull alone.",
)


class LaunchError(ValueError):
    """This answer has no launch step."""


class NoLaunch(LaunchError):
    """There is no launch that begins this route from this site."""


@dataclass(frozen=True)
class LaunchRequest:
    """Which rocket lifts how much from where. An object that exists is valid; ``QuestionError`` names bad fields."""

    site: str
    vehicle: str
    payload_kg: float
    isp_s: float = DEFAULT_ISP_S
    """Specific impulse of the spacecraft's own engine, which flies every burn after the escape."""

    def __post_init__(self):
        problems = {}
        try:
            object.__setattr__(self, "site", get_launch_site(self.site).id)
        except (KeyError, AttributeError):
            problems["site"] = f"must be one of {', '.join(default_launch_sites().names())}"
        if self.vehicle not in known_vehicles():
            problems["vehicle"] = f"must be one of {', '.join(known_vehicles())}"
        for name, low, high, unit in (("payload_kg", 1.0, MOST_PAYLOAD_KG, "kg"), ("isp_s", *ISP_LIMITS_S, "s")):
            value = getattr(self, name)
            if type(value) not in (int, float) or not low <= value <= high:
                problems[name] = f"must be from {low:,.0f} to {high:,.0f} {unit}"
            else:
                object.__setattr__(self, name, float(value))
        if problems:
            raise QuestionError(problems)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LaunchRequest:
        names = {field.name for field in fields(cls)}
        problems = {str(key): f"is not part of a launch; it has {', '.join(sorted(names))}"
                    for key in data if key not in names}
        problems |= {name: "is missing" for name in ("site", "vehicle", "payload_kg") if name not in data}
        if problems:
            raise QuestionError(problems)
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Opening:
    """One launch window and the route solved again to depart at its escape burn."""

    x: tuple[float, ...]
    flown: Trajectory
    plan: InjectionPlan
    mismatch_s: float
    """The escape burn minus the route's departure."""
    rounds: int
    settled: bool


@dataclass(frozen=True)
class Edge:
    """Where the spacecraft leaves Earth's sphere of influence and the drawn first leg begins."""

    time: float
    """In the route's time."""
    from_route_km: float
    """Distance from the point where the route has the spacecraft at that moment."""
    correction_m_s: float
    """Change of velocity that sends it from here to the next planet on time, with the Sun and Earth pulling. The route
    leaves it out, so it is in no total."""
    miss_km: float
    """How far the corrected leg still ends from that planet. Far off means that none was found."""
    leg: tuple[np.ndarray, np.ndarray, np.ndarray]
    """The first leg from here: times, positions (km) and velocities (km/s)."""


@dataclass(frozen=True)
class Launch:
    request: LaunchRequest
    opening: Opening
    injection: LaunchInjection
    edge: Edge
    rocket: dict
    check: dict
    escape_checks: dict[str, bool]
    """The numerical checks of the escape, by name."""
    problems: tuple[str, ...]
    """Why this launch does not work. Empty when it does."""


# --------------------------------------------------------------------------------------------------- the two steps
def plan_launch(question: TourQuestion, x: Sequence[float], request: LaunchRequest, *,
                max_rounds: int = MAX_ROUNDS, tolerance_s: float = TOLERANCE_S) -> Launch:
    """The launch that begins the route ``x``: of the windows near its departure, the cheapest one without a problem,
    or else the one with the fewest. Raises ``NoLaunch`` when the site has none."""
    found = openings(question, x, request.site, max_rounds=max_rounds, tolerance_s=tolerance_s)
    before = question.definition.evaluate(x).total_dv_m_s
    chosen = None
    for opening in _by_preference(found, request.vehicle):
        launch = _assess(question, before, request, opening)
        if chosen is None or len(launch.problems) < len(chosen.problems):
            chosen = launch
        if not launch.problems:
            break
    return chosen


def compare_launches(question: TourQuestion, x: Sequence[float]) -> list[dict]:
    """Every site with every rocket: when it lifts off and the most it can carry. The route agrees with each launch,
    but the escapes are not flown numerically; ``plan_launch`` does that for the one that is chosen."""
    before, rows = question.definition.evaluate(x).total_dv_m_s, []
    for site in default_launch_sites():
        row = {"site": site.id, "name": site.name, "problem": "", "vehicles": []}
        rows.append(row)
        try:
            found = openings(question, x, site.id)
        except NoLaunch as problem:
            row["problem"] = str(problem)
            continue
        for vehicle in known_vehicles():
            opening = _by_preference(found, vehicle)[0]
            rocket = rocket_limits(vehicle, _c3(opening), opening.plan.burn.coast_s, opening.plan.launch)
            row["vehicles"].append({
                "vehicle": vehicle, "max_payload_kg": rocket["max_payload_kg"], "c3_km2_s2": rocket["c3_km2_s2"],
                "rotation_loss_m_s": rocket["rotation_loss_m_s"], "reference_site": rocket["reference_site"],
                "liftoff": opening.plan.launch.liftoff_mjd2000, "total_dv_m_s": opening.flown.total_dv_m_s,
                "problems": [*_route_problems(opening, before), *rocket["problems"]]})
    return rows


# ------------------------------------------------------------------------------------------- launch and route agree
def require_earth(question: TourQuestion) -> None:
    if question.planets[0] != "earth":
        raise LaunchError(f"This route starts at {question.planets[0].capitalize()}. The launch sites and rockets are "
                          "on Earth, so there is no launch step for it")


def openings(question: TourQuestion, x: Sequence[float], site: str, *, max_rounds: int = MAX_ROUNDS,
             tolerance_s: float = TOLERANCE_S) -> list[Opening]:
    """Every launch window of ``site`` within a day of the route's departure, each with a route that departs from it."""
    require_earth(question)
    definition, x = question.definition, tuple(map(float, x))
    departure = _utc(x[0])
    rla, dla, _ = asymptote_from_v_inf(excess_velocity(definition.evaluate(x), x[0]))
    windows = asymptote_launch_windows(site, rla, dla, departure - 1.0, 2.0)
    if not windows:
        raise NoLaunch(f"{site} has no launch window for this route. The departure points {dla:+.1f} degrees from the "
                       "equator, and no launch direction that the site allows reaches that")
    found, closed = [], ""
    for window in windows:
        try:
            opening = settle(question, x, partial(plan_near, site), window.optimal_mjd2000, max_rounds=max_rounds,
                             tolerance_s=tolerance_s)
        except Closed as reason:
            closed = str(reason)
            continue
        # A window cut off by the search span ends up at its true optimum, where another may be already.
        if all(abs(opening.x[0] - other.x[0]) > 60.0 / DAY_S for other in found):
            found.append(opening)
    if not found:
        raise NoLaunch(f"{site} has launch windows near this route's departure, but {closed}")
    return found


class Closed(Exception):
    """This window cannot begin the route."""


def settle(question: TourQuestion, x: tuple[float, ...], plan_for: Callable[[np.ndarray, float], InjectionPlan],
           liftoff: float, *, max_rounds: int = MAX_ROUNDS, tolerance_s: float = TOLERANCE_S) -> Opening:
    """The route near ``x`` that departs at the escape burn of its own launch. ``plan_for`` gives the launch for an
    excess velocity (ecliptic, km/s) near a liftoff. Raises ``Closed``."""
    definition = question.definition
    first, last = definition.launch_window
    for number in range(1, max_rounds + 1):
        flown = definition.evaluate(x)
        plan = plan_for(excess_velocity(flown, x[0]), liftoff)
        liftoff, burn = plan.launch.liftoff_mjd2000, burn_time(plan)
        mismatch = (burn - x[0]) * DAY_S
        if abs(mismatch) <= tolerance_s:
            return Opening(x, flown, plan, mismatch, number, True)
        if not first <= burn <= last:
            raise Closed("none begins inside the launch days of the question. Allow more launch days")
        if number < max_rounds:
            x = depart_at(question, burn, x[1:])
            if x is None:
                raise Closed("no route that departs then keeps the limits of the question")
    return Opening(x, flown, plan, mismatch, max_rounds, False)


def plan_near(site: str, v_inf: np.ndarray, near: float) -> InjectionPlan:
    """The window whose best moment is closest to ``near``. ``launch_to_injection`` finds the same one."""
    rla, dla, c3 = asymptote_from_v_inf(v_inf)
    windows = asymptote_launch_windows(site, rla, dla, near - 0.75, 1.5)
    if not windows:
        raise Closed("the route that departs then has none")
    window = min(windows, key=lambda w: abs(w.optimal_mjd2000 - near))
    return plan_departure(site, InjectionTarget.from_c3_rla_dla(c3, rla, dla), liftoff=window.optimal_mjd2000,
                          altitude_km=DEFAULT_PARKING_ALTITUDE_KM, ascent_time_s=DEFAULT_ASCENT_TIME_S,
                          ascent_downrange_deg=DEFAULT_ASCENT_DOWNRANGE_DEG, min_coast_s=DEFAULT_MIN_COAST_S)


def depart_at(question: TourQuestion, departure: float, legs: Sequence[float]) -> tuple[float, ...] | None:
    """The cheapest route near ``legs`` that departs at ``departure``, or None when none keeps the limits.

    A flyby that needs no burn is a kink in the cost, where a smooth minimiser stalls. Each flyby burn is therefore
    replaced by a variable of its own that may not be smaller than the burn in either direction.
    """
    definition, count, flybys = question.definition, len(legs), len(legs) - 1
    low, high = map(np.array, zip(*definition.leg_days))

    @lru_cache(maxsize=None)
    def fly(*days: float) -> tuple[float, np.ndarray, np.ndarray]:
        flown = definition.evaluate((departure, *days))
        burns, time = [], departure
        for i, burn in enumerate(flown.flyby_dv_m_s):
            time += days[i]
            velocity = planet_state(definition.sequence[i + 1], time)[1]
            faster = (math.dist(flown.legs[i + 1].departure_velocity, velocity)
                      - math.dist(flown.legs[i].arrival_velocity, velocity))
            burns.append(math.copysign(0.001 * burn, faster))
        height = [math.log(min(radius, 1e12) / limit)
                  for radius, limit in zip(flown.flyby_radius_km, definition.flyby_min_radius_km)]
        return 0.001 * (flown.launch_dv_m_s + flown.insertion_dv_m_s), np.array(burns), np.array(height)

    def at(z: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        return fly(*np.clip(z[:count], low, high).tolist())

    # Both limits are kept with a hair to spare, because the score allows no violation at all.
    limits = [{"type": "ineq", "fun": lambda z: np.concatenate((z[count:] - at(z)[1], z[count:] + at(z)[1],
                                                                at(z)[2] - 1e-9))}] if flybys else []
    if question.max_total_days is not None:
        limits.append({"type": "ineq", "fun": lambda z: 0.01 * (question.max_total_days - z[:count].sum()) - 1e-9})
    start = np.clip(np.asarray(legs, dtype=float), low, high)
    try:
        end = minimize(lambda z: at(z)[0] + z[count:].sum(), np.concatenate((start, np.abs(at(start)[1]))),
                       method="SLSQP", bounds=[*zip(low, high), *[(0.0, None)] * flybys], constraints=limits,
                       options={"ftol": 1e-10, "maxiter": 200})
        x = (departure, *np.clip(end.x[:count], low, high).tolist())
        return x if question.problem().score(x).valid else None
    except (ArithmeticError, ValueError):  # a date on which the model has no arc
        return None


# ------------------------------------------------------------------------------------------------- times and speeds
def _utc(time: float) -> float:
    try:
        return tdb_seconds_to_utc_mjd2000(time * DAY_S)
    except ValueError as error:
        raise LaunchError(f"A launch time needs UTC, which this app has only after 1972: {error}") from None


def burn_time(plan: InjectionPlan) -> float:
    """The escape burn in the route's time."""
    return (utc_mjd2000_to_tdb_seconds(plan.launch.liftoff_mjd2000) + plan.launch.ascent_time_s
            + plan.burn.coast_s) / DAY_S


def excess_velocity(flown: Trajectory, departure: float) -> np.ndarray:
    """What is left of the speed after escaping the first planet, in km/s."""
    return np.array(flown.legs[0].departure_velocity) - planet_state(flown.definition.sequence[0], departure)[1]


def _c3(opening: Opening) -> float:
    return (0.001 * opening.flown.launch_dv_m_s) ** 2


# ------------------------------------------------------------------------------------------------ rocket and masses
def rotation_loss_m_s(site: str, inclination_deg: float, reference_site: str, orbit_speed_m_s: float) -> float:
    """How much more speed the rocket itself has to give than on a launch due east from ``reference_site``. Negative
    when Earth's rotation helps more here."""
    pad = get_launch_site(site)
    latitude = geocentric_latitude_deg(pad.latitude_deg)
    east = min(1.0, math.cos(math.radians(inclination_deg)) / math.cos(math.radians(latitude)))
    ground, home = pad.rotation_speed_gain_m_s, get_launch_site(reference_site).rotation_speed_gain_m_s
    return math.sqrt(orbit_speed_m_s**2 - 2 * orbit_speed_m_s * ground * east + ground**2) - (orbit_speed_m_s - home)


def c3_with_loss(c3: float, loss_m_s: float, radius_km: float) -> float:
    """The C3 at which the table has the same payload: the one that takes ``loss_m_s`` more at the escape burn."""
    escape = 2 * MU_EARTH_KM3_S2 / radius_km
    return (math.sqrt(c3 + escape) + 0.001 * loss_m_s) ** 2 - escape


def rocket_limits(vehicle: str, c3: float, coast_s: float, launch: LaunchToOrbit,
                  payload_kg: float | None = None) -> dict:
    """What the public tables say about this rocket at this C3, from this site in this direction. Outside the table
    there is no number."""
    rocket, stage = get_launch_vehicle(vehicle), get_launch_vehicle(vehicle).upper_stage
    low, high = rocket.c3_range
    loss, as_c3 = 0.0, c3
    if rocket.reference_site:
        radius = R_EARTH_KM + launch.orbit.altitude_km
        loss = rotation_loss_m_s(launch.site_id, launch.orbit.inclination_deg, rocket.reference_site,
                                 1000 * math.sqrt(MU_EARTH_KM3_S2 / radius))
        as_c3 = c3_with_loss(c3, loss, radius)
        if low <= c3:
            as_c3 = max(low, as_c3)  # a better site than the table's never takes the figure away
    most, problems = rocket.query_max_payload(as_c3), []
    if low <= c3 <= high < as_c3:
        problems.append(f"This launch gets {loss:,.0f} m/s less from Earth's rotation than the table of "
                        f"{rocket.name} assumes. That is like a C3 of {as_c3:.1f} km²/s², and the table ends at "
                        f"{high:g}. There is no payload figure for it")
    elif not most.in_range:
        problems.append(f"C3 is {c3:.1f} km²/s², and the table of {rocket.name} covers {low:g} to {high:g}. There is "
                        "no payload figure for this route")
    elif payload_kg is not None and payload_kg > most.value:
        problems.append(f"{payload_kg:,.0f} kg is too heavy. {rocket.name} lifts at most {most.value:,.0f} kg to this "
                        "C3 with this launch")
    if coast_s > stage.max_coast_s:
        problems.append(f"The upper stage has to wait {coast_s / 60:.0f} min in the parking orbit, and it can wait "
                        f"{stage.max_coast_s / 60:.0f} min")
    if stage.max_restarts < RESTARTS_NEEDED:
        problems.append("The upper stage cannot start again in the parking orbit")
    return {"vehicle": rocket.key, "name": rocket.name, "c3_km2_s2": c3, "c3_range_km2_s2": list(rocket.c3_range),
            "max_payload_kg": most.value, "rotation_loss_m_s": loss, "reference_site": rocket.reference_site,
            "coast_s": coast_s, "max_coast_s": stage.max_coast_s,
            "restarts_needed": RESTARTS_NEEDED, "max_restarts": stage.max_restarts, "problems": problems,
            "sources": [source.to_dict() for source in rocket.data_sources(["c3_curve", "upper_stage"])]}


def option_mark(option: Mapping[str, Any], payload_kg: float | None = None) -> str:
    """One option of ``compare_launches`` in a table: the most it carries, with a star when it does not work."""
    most = option["max_payload_kg"]
    if most is None:
        return "no figure"
    return f"{most:,.0f}" + "*" * bool(option["problems"] or (payload_kg is not None and payload_kg > most))


def masses(flown: Trajectory, payload_kg: float, isp_s: float) -> list[dict]:
    """The spacecraft after each burn of its own. The escape burn is the rocket's and takes nothing from it."""
    rows, mass = [], payload_kg
    planets = flown.definition.sequence[1:]
    for planet, burn in zip(planets, (*flown.flyby_dv_m_s, flown.insertion_dv_m_s)):
        mass *= math.exp(-burn / (isp_s * G0_M_S2))
        rows.append({"planet": planet, "burn_m_s": burn, "mass_after_kg": mass})
    return rows


# ------------------------------------------------------------------------------------------------- choice and checks
def _by_preference(found: list[Opening], vehicle: str) -> list[Opening]:
    wait = get_launch_vehicle(vehicle).upper_stage.max_coast_s
    return sorted(found, key=lambda o: (not o.settled, o.plan.burn.coast_s > wait, o.flown.total_dv_m_s, o.x[0]))


def _route_problems(opening: Opening, before: float) -> list[str]:
    problems, after = [], opening.flown.total_dv_m_s
    if not opening.settled:
        problems.append(f"The launch and the route do not agree. After {opening.rounds} rounds they are "
                        f"{abs(opening.mismatch_s):,.0f} s apart")
    if after - before > CLOSE * before:
        problems.append(f"The route costs {after - before:,.0f} m/s more when it departs with this launch, "
                        f"{after:,.0f} instead of {before:,.0f} m/s")
    return problems


def _assess(question: TourQuestion, before: float, request: LaunchRequest, opening: Opening) -> Launch:
    liftoff = opening.plan.launch.liftoff_mjd2000
    # Without the vehicle, whose limits are in ``rocket_limits``: the constraint refuses a payload that is lighter than
    # the last row of the table.
    injection = launch_to_injection(
        LaunchSpec(request.site, vehicle=None, payload_kg=request.payload_kg, preferred_liftoff_mjd2000=liftoff),
        1000.0 * excess_velocity(opening.flown, opening.x[0]), liftoff)
    return assess(question, before, request, opening, injection, injection.report["status"]["checks"])


def assess(question: TourQuestion, before: float, request: LaunchRequest, opening: Opening,
           injection: LaunchInjection, escape_checks: Mapping[str, bool]) -> Launch:
    """The launch with everything that is wrong with it. ``before`` is what the route cost without a launch."""
    definition, x, flown = question.definition, opening.x, opening.flown
    rocket = rocket_limits(request.vehicle, _c3(opening), injection.plan.burn.coast_s, injection.plan.launch,
                           request.payload_kg)
    check = {"reflight": refly(definition, x, flown), "planets": compare_planets(definition, x)}
    problems = _route_problems(opening, before)
    if failed := [name for name, passed in escape_checks.items() if not passed]:
        problems.append(f"The numerical check of the escape failed: {', '.join(failed)}")
    problems += [f"The {what} failed" for key, what in (("reflight", "numerical re-flight of the route"),
                                                        ("planets", "check of the planet positions"))
                 if check[key]["result"] == "failed"]
    edge = _edge(definition, x, flown, injection)
    if edge.miss_km > MOST_MISS_KM:
        problems.append("No course from the edge of Earth's pull to the next planet was found. The best one misses it "
                        f"by {edge.miss_km:,.0f} km")
    return Launch(request, opening, injection, edge, rocket, check, dict(escape_checks),
                  (*problems, *rocket["problems"]))


def _edge(definition: GravityAssist, x: Sequence[float], flown: Trajectory, injection: LaunchInjection) -> Edge:
    escaped = injection.verification.propagation
    since_burn = float(escaped.epochs[-1]) - injection.plan.burn.coast_s
    time, arrival = burn_time(injection.plan) + since_burn / DAY_S, x[0] + x[1]
    earth, earth_velocity = map(np.array, planet_state("earth", time))
    state = 0.001 * equatorial_to_ecliptic(escaped.final_state)
    position, velocity = earth + state[:3], earth_velocity + state[3:]
    seconds, target = (arrival - time) * DAY_S, np.array(planet_state(definition.sequence[1], arrival)[0])
    if seconds <= 0.0:
        raise NoLaunch("the first leg ends before the spacecraft has left Earth's sphere of influence")
    route, _ = _coast(np.array(planet_state("earth", x[0])[0]), np.array(flown.legs[0].departure_velocity), x[0],
                      (time - x[0]) * DAY_S)
    aimed = root(lambda v: (_coast(position, v, time, seconds, earth=True)[0][-1] - target) / AU_KM, velocity,
                 tol=1e-13).x
    path, velocities = _coast(position, aimed, time, seconds, 400, earth=True)
    return Edge(time, float(np.linalg.norm(position - route[-1])), 1000.0 * float(np.linalg.norm(aimed - velocity)),
                float(np.linalg.norm(path[-1] - target)), (np.linspace(time, arrival, len(path)), path, velocities))


def _coast(position: np.ndarray, velocity: np.ndarray, start: float, seconds: float, samples: int = 2, *,
           earth: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Motion under the Sun's pull, and Earth's if asked: ``samples`` positions (km) and velocities (km/s), equally
    spaced in time."""
    def slope(t: float, s: np.ndarray) -> np.ndarray:
        pull = -MU_SUN * s[:3] / np.linalg.norm(s[:3]) ** 3
        if earth:
            away = s[:3] - np.array(planet_state("earth", start + t / DAY_S)[0])
            pull = pull - MU_PLANET["earth"] * away / np.linalg.norm(away) ** 3
        return np.concatenate((s[3:], pull))

    end = solve_ivp(slope, (0.0, seconds), np.concatenate((position, velocity)), method="DOP853", rtol=1e-12,
                    atol=[1e-4] * 3 + [1e-11] * 3, t_eval=np.linspace(0.0, seconds, samples))
    return end.y[:3].T, end.y[3:].T
