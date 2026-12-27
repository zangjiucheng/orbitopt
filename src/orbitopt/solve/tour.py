"""A gravity-assist tour as one plain question.

``TourQuestion`` is the only way to ask for a tour: the command line, the card in the app and a chat all make one, and
``from_dict`` reads it from JSON. An object that exists is valid and complete, because a limit that was left out has
been filled in. ``QuestionError.problems`` names each bad field and what to change.

Where the defaults come from:

* Leg times follow the Hohmann transfer between the two mean orbits: 0.3 to 2.5 times its duration. A leg back to the
  same planet may take 0.4 to 2.2 of its years. The model has no legs of more than one revolution, so longer ones find
  nothing new.
* Lowest flyby altitudes of Venus, Earth and Jupiter are those of ESA's Cassini1 problem. Mercury and Mars get 200 km,
  as in ``evolve.problems.suite``. Saturn gets 90,000 km, which stays outside the F ring.
* Arrival orbits resemble the first orbit of a real mission, except Saturn's, which is ESA's Cassini1 orbit. See
  ``ARRIVAL_ORBIT_KM``.
"""
from __future__ import annotations

import math
from dataclasses import MISSING, asdict, dataclass, fields
from datetime import date, datetime, timedelta
from typing import Any, Mapping

from orbitopt.evolve.problem import Problem, Score
from orbitopt.evolve.problems.gravity_assist import AU_KM, DAY_S, MU_PLANET, MU_SUN, GravityAssist

RADIUS_KM = {"mercury": 2440.5, "venus": 6051.8, "earth": 6378.1, "mars": 3396.2, "jupiter": 71492.0,
             "saturn": 60268.0, "uranus": 25559.0, "neptune": 24764.0}
"""Equatorial radii, https://ssd.jpl.nasa.gov/planets/phys_par.html."""
MEAN_DISTANCE_AU = {"mercury": 0.387, "venus": 0.723, "earth": 1.0, "mars": 1.524, "jupiter": 5.203, "saturn": 9.55,
                    "uranus": 19.19, "neptune": 30.07}
PLANETS = tuple(RADIUS_KM)

FLYBY_ALTITUDE_KM = {"mercury": 200.0, "venus": 300.0, "earth": 400.0, "mars": 200.0, "jupiter": 600_000.0,
                     "saturn": 90_000.0, "uranus": 30_000.0, "neptune": 40_000.0}
ARRIVAL_ORBIT_KM = {
    "mercury": (200.0, 15_200.0),  # MESSENGER
    "venus": (250.0, 66_000.0),  # Venus Express
    "earth": (400.0, 35_786.0),  # an orbit up to geostationary height
    "mars": (400.0, 44_500.0),  # Mars Reconnaissance Orbiter, before aerobraking
    "jupiter": (4_200.0, 8_100_000.0),  # Juno, 53 days
    "saturn": (48_682.0, 10_725_782.0),  # ESA's Cassini1: pericentre 108950 km from the centre, eccentricity 0.98
    "uranus": (25_000.0, 2_000_000.0),  # Uranus Orbiter and Probe (Decadal Survey) class capture orbit
    "neptune": (25_000.0, 2_500_000.0),  # Neptune Odyssey class capture orbit
}
"""Lowest and highest altitude."""

FIRST_DAY, LAST_DAY = date(1950, 1, 1), date(2100, 1, 1)
"""Between these days every planet stays within 0.3 of its sphere of influence from INPOP19a, which ends in 2102.
``tests/test_solve_tour.py`` measures it."""
MAX_PLANETS = 8

EFFORTS = {"quick": (8, 20_000), "normal": (32, 20_000), "thorough": (192, 40_000)}
"""Seeds, and evaluations for each. The built-in solver settles within 20,000 evaluations and then stays where it is,
so more effort mostly means more seeds. On Cassini1 about one seed in 100 comes near the best known route."""

_PENALTY_M_S_PER_DAY = 100.0


class QuestionError(ValueError):
    """``problems`` maps each bad field to what is wrong with it."""

    def __init__(self, problems: Mapping[str, str]):
        super().__init__("; ".join(f"{name}: {text}" for name, text in problems.items()))
        self.problems = dict(problems)


def sphere_of_influence_km(planet: str) -> float:
    """Laplace's radius, inside which a patched-conic model treats the planet as the only attraction."""
    return MEAN_DISTANCE_AU[planet] * AU_KM * (MU_PLANET[planet] / MU_SUN) ** 0.4


def default_leg_days(start: str, end: str) -> tuple[float, float]:
    def period_days(axis_au: float) -> float:
        return 2.0 * math.pi * math.sqrt((axis_au * AU_KM) ** 3 / MU_SUN) / DAY_S

    if start == end:
        year = period_days(MEAN_DISTANCE_AU[start])
        low, high = 0.4 * year, 2.2 * year
    else:
        hohmann = 0.5 * period_days(0.5 * (MEAN_DISTANCE_AU[start] + MEAN_DISTANCE_AU[end]))
        low, high = 0.3 * hohmann, 2.5 * hohmann
    return float(round(low)), float(round(high))


@dataclass(frozen=True)
class TourQuestion:
    """Which way through ``planets``, in this order, costs the least delta-v?

    Days are calendar days, and the whole of ``launch_to`` counts. ``leg_days`` has a shortest and a longest time for
    each leg, ``flyby_altitude_km`` one lowest altitude for each planet between the first and the last, and
    ``arrival_orbit_km`` the lowest and highest altitude of the orbit to enter. In all three ``None`` asks for the
    default, for the whole field or for one entry.
    """

    planets: tuple[str, ...]
    launch_from: str
    launch_to: str
    leg_days: tuple[tuple[float, float] | None, ...] | None = None
    max_total_days: float | None = None
    flyby_altitude_km: tuple[float | None, ...] | None = None
    arrival_orbit_km: tuple[float, float] | None = None
    effort: str = "normal"

    def __post_init__(self):
        problems: dict[str, str] = {}
        planets = self._planets(problems)
        window = self._window(problems)
        if self.effort not in EFFORTS:
            problems["effort"] = f"must be one of {', '.join(EFFORTS)}"
        if planets:
            legs = self._legs(planets, problems)
            altitudes = self._flybys(planets, problems)
            orbit = self._arrival(planets[-1], problems)
            if window and legs:
                self._check_total(window, legs, problems)
        if problems:
            raise QuestionError(problems)
        cap = None if self.max_total_days is None else float(self.max_total_days)
        for name, value in (("planets", planets), ("launch_from", window[0].isoformat()),
                            ("launch_to", window[1].isoformat()), ("leg_days", legs), ("max_total_days", cap),
                            ("flyby_altitude_km", altitudes), ("arrival_orbit_km", orbit)):
            object.__setattr__(self, name, value)

    # ---------------------------------------------------------------------------------------------- the checks
    def _planets(self, problems: dict) -> tuple[str, ...]:
        given = self.planets
        if not isinstance(given, (list, tuple)) or not all(isinstance(name, str) for name in given):
            problems["planets"] = "must be a list of planet names, such as earth, venus, jupiter"
            return ()
        planets = tuple(name.strip().lower() for name in given)
        if unknown := [name for name in planets if name not in PLANETS]:
            problems["planets"] = f"{', '.join(unknown)} cannot be used; the model has {', '.join(PLANETS)}"
        elif not 2 <= len(planets) <= MAX_PLANETS:
            problems["planets"] = f"needs 2 to {MAX_PLANETS} planets, the launch planet and the target included"
        else:
            return planets
        return ()

    def _window(self, problems: dict) -> tuple[date, date] | None:
        days = []
        for name in ("launch_from", "launch_to"):
            try:
                day = date.fromisoformat(getattr(self, name))
            except (TypeError, ValueError):
                problems[name] = "must be a calendar date like 2031-05-20"
                continue
            if not FIRST_DAY <= day < LAST_DAY:
                problems[name] = (f"{day} is outside the planet positions this model can be trusted for, "
                                  f"{FIRST_DAY} to {LAST_DAY}")
            days.append(day)
        if len(days) == 2 and days[1] < days[0]:
            problems["launch_to"] = f"{days[1]} is before the first launch day {days[0]}"
        return None if {"launch_from", "launch_to"} & set(problems) else (days[0], days[1])

    def _legs(self, planets: tuple[str, ...], problems: dict) -> tuple[tuple[float, float], ...]:
        pairs = list(zip(planets, planets[1:]))
        given = (None,) * len(pairs) if self.leg_days is None else self.leg_days
        if not isinstance(given, (list, tuple)) or len(given) != len(pairs):
            problems["leg_days"] = f"needs one [shortest, longest] pair or null for each of the {len(pairs)} legs"
            return ()
        legs = []
        for number, (entry, (start, end)) in enumerate(zip(given, pairs), start=1):
            if entry is None:
                legs.append(default_leg_days(start, end))
            elif _numbers(entry, 2) and 1.0 <= entry[0] <= entry[1]:
                legs.append((float(entry[0]), float(entry[1])))
            else:
                problems["leg_days"] = (f"leg {number} ({start} to {end}) needs a shortest and a longest time in days, "
                                        "at least 1 and in that order")
                return ()
        return tuple(legs)

    def _flybys(self, planets: tuple[str, ...], problems: dict) -> tuple[float, ...]:
        middle = planets[1:-1]
        given = (None,) * len(middle) if self.flyby_altitude_km is None else self.flyby_altitude_km
        if not isinstance(given, (list, tuple)) or len(given) != len(middle):
            problems["flyby_altitude_km"] = f"needs one altitude or null for each of the {len(middle)} flybys"
            return ()
        altitudes = []
        for planet, value in zip(middle, given):
            highest = sphere_of_influence_km(planet) - RADIUS_KM[planet]
            if value is None:
                value = FLYBY_ALTITUDE_KM[planet]
            elif not _numbers([value], 1) or not 0.0 <= value <= highest:
                problems["flyby_altitude_km"] = (f"the lowest flyby altitude of {planet} must be from 0 to "
                                                 f"{highest:,.0f} km, where the planet's pull ends in this model")
                return ()
            altitudes.append(float(value))
        return tuple(altitudes)

    def _arrival(self, planet: str, problems: dict) -> tuple[float, float]:
        orbit = ARRIVAL_ORBIT_KM[planet] if self.arrival_orbit_km is None else self.arrival_orbit_km
        highest = sphere_of_influence_km(planet) - RADIUS_KM[planet]
        if not _numbers(orbit, 2) or not 0.0 <= orbit[0] <= orbit[1] <= highest:
            problems["arrival_orbit_km"] = (f"needs the lowest and the highest altitude of an orbit around {planet}, "
                                            f"in that order and from 0 to {highest:,.0f} km. A flyby without entering "
                                            "an orbit is not modelled")
            return (0.0, 0.0)
        return float(orbit[0]), float(orbit[1])

    def _check_total(self, window: tuple[date, date], legs: tuple[tuple[float, float], ...], problems: dict) -> None:
        shortest, longest = (sum(times) for times in zip(*legs))
        cap = self.max_total_days
        if cap is not None:
            if not _numbers([cap], 1) or cap < shortest:
                problems["max_total_days"] = (f"must be at least {shortest:,.0f} days, the sum of the shortest leg "
                                              "times. Allow more time or shorten the legs")
                return
            longest = min(longest, cap)
        if (LAST_DAY - window[1]).days <= longest:
            problems["launch_to"] = (f"with legs of up to {longest:,.0f} days the arrival could be after {LAST_DAY}, "
                                     "where the planet positions end. Launch earlier or limit the flight time")

    # ------------------------------------------------------------------------------------------- JSON and model
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TourQuestion:
        if not isinstance(data, Mapping):
            raise QuestionError({"question": "must be a JSON object"})
        names = {field.name for field in fields(cls)}
        problems = {str(key): f"is not part of a tour question; it has {', '.join(sorted(names))}"
                    for key in data if key not in names}
        problems |= {field.name: "is missing" for field in fields(cls)
                     if field.default is MISSING and field.name not in data}
        if problems:
            raise QuestionError(problems)
        return cls(**data)

    def to_dict(self) -> dict:
        data = asdict(self)
        return {**data, "planets": list(self.planets), "leg_days": [list(leg) for leg in self.leg_days],
                "flyby_altitude_km": list(self.flyby_altitude_km), "arrival_orbit_km": list(self.arrival_orbit_km)}

    @property
    def title(self) -> str:
        return " → ".join(planet.capitalize() for planet in self.planets)

    @property
    def seeds(self) -> int:
        return EFFORTS[self.effort][0]

    @property
    def evaluations(self) -> int:
        """Per seed."""
        return EFFORTS[self.effort][1]

    @property
    def definition(self) -> GravityAssist:
        """The problem the trusted scorer knows. The limit on the total time is not in it; see ``problem``."""
        legs = self.leg_days
        if self.max_total_days is not None:
            spare = self.max_total_days - sum(low for low, _ in legs)
            legs = tuple((low, min(high, low + spare)) for low, high in legs)
        middle, target = self.planets[1:-1], self.planets[-1]
        low, high = (RADIUS_KM[target] + altitude for altitude in self.arrival_orbit_km)
        return GravityAssist(
            id="tour-" + "-".join(self.planets), sequence=self.planets,
            launch_window=(epoch(date.fromisoformat(self.launch_from)),
                           epoch(date.fromisoformat(self.launch_to)) + 1.0),
            leg_days=legs,
            flyby_min_radius_km=tuple(RADIUS_KM[planet] + altitude
                                      for planet, altitude in zip(middle, self.flyby_altitude_km)),
            # ESA's Cassini1 rates. They only guide the search; a flyby that is too low is never an answer.
            flyby_penalty_km_s_per_km=tuple(0.001 if planet in ("jupiter", "saturn", "uranus", "neptune") else 0.01
                                            for planet in middle),
            arrival_pericentre_km=low, arrival_eccentricity=(high - low) / (high + low))

    def problem(self) -> Problem:
        """What a solver gets: ``definition`` plus the limit on the total time."""
        definition, cap = self.definition, self.max_total_days

        def score(x) -> Score:
            found = definition.score(x)
            late = 0.0 if cap is None else math.fsum(x[1:]) - cap
            if late <= 0.0:
                return found
            return Score(found.objective + _PENALTY_M_S_PER_DAY * late, valid=False,
                         reason="; ".join(filter(None, (found.reason, "the flight takes too long"))),
                         violations={**found.violations, "flight_time_s": DAY_S * late})

        return Problem(definition.id, *definition.bounds, self.evaluations, score)


# The scorer reads its time as MJD2000 but puts each planet where its elements have it 12 hours later (see
# gravity_assist.py). Its zero is therefore 2000-01-01 12:00, and counting from there makes the calendar right.
_EPOCH = datetime(2000, 1, 1, 12)


def epoch(day: date) -> float:
    """The scorer's time at the start of ``day``."""
    return (datetime(day.year, day.month, day.day) - _EPOCH) / timedelta(days=1)


def moment(time: float) -> datetime:
    """The calendar date and time (TDB) of the scorer's ``time``."""
    return _EPOCH + timedelta(days=time)


def _numbers(values: Any, count: int) -> bool:
    return (isinstance(values, (list, tuple)) and len(values) == count
            and all(type(value) in (int, float) and math.isfinite(value) for value in values))
