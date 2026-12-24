"""The 3D scene of one gravity-assist tour: the Sun, the planets, each leg in its own colour and the burns.

The legs are the ones that ``gravity_assist_check`` flew numerically, not the solver's arcs. Positions are heliocentric
kilometres in the solver's frame and the timeline counts days from launch.
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Mapping, Sequence

import numpy as np

from orbitopt.evolve.problems.gravity_assist import DAY_S, MU_PLANET, MU_SUN, GravityAssist, Trajectory, planet_state
from orbitopt.evolve.problems.gravity_assist_check import flown_legs
from orbitopt.viz.scene import COLOR, RADIUS_DISPLAY, body_entry, scene_document

LEG_COLORS = ("#ff6fb5", "#3fe0ff", "#c6f24e", "#b79bff", "#ffb454", "#5cf2b0", "#ff8a7a")
LEG_SAMPLES = 400
ORBIT_SAMPLES = 240
SAMPLES_PER_YEAR = 72
"""Of a planet's own year, along its trail. Velocities go with them, so the renderer's cubic stays on the orbit."""


def tour_scene(scene_id: str, definition: GravityAssist, x: Sequence[float], result: Trajectory, *,
               subtitle: str = "", verification: Mapping | None = None) -> dict:
    """A validated scene document. ``x`` is the decision vector that ``result`` was flown for."""
    planets, days = definition.sequence, np.concatenate(([0.0], np.cumsum(np.asarray(x[1:], dtype=float))))
    times = float(x[0]) + days
    states = [tuple(map(np.array, planet_state(planet, float(time)))) for planet, time in zip(planets, times)]
    paths = flown_legs(definition, x, result, LEG_SAMPLES)
    burns = [("Launch", result.launch_dv_m_s), *(("Flyby", burn) for burn in result.flyby_dv_m_s),
             ("Arrival", result.insertion_dv_m_s)]

    bodies = [body_entry("sun", "Sun", COLOR["sun"], "sun", RADIUS_DISPLAY["sun"], position=[0.0, 0.0, 0.0])]
    bodies += [planet_body(planet, float(times[0]), days) for planet in dict.fromkeys(planets)]
    bodies.append(body_entry(
        "spacecraft", "Spacecraft", COLOR["spacecraft"], "spacecraft", RADIUS_DISPLAY["spacecraft"],
        trail=trail_of(np.concatenate([_leg_days(days, i) for i in range(len(paths))]),
                     np.concatenate([r for r, _ in paths]), np.concatenate([v for _, v in paths])),
        info=[{"label": "Total delta-v", "value": f"{result.total_dv_m_s:,.0f} m/s"},
              {"label": "Flight time", "value": f"{days[-1]:,.0f} days"}]))
    bodies[-1]["hideTrail"] = True  # the legs below draw it in colour
    phases, events = [], []
    for i, (positions, velocities) in enumerate(paths):
        name = f"Leg {i + 1}: {planets[i].capitalize()} to {planets[i + 1].capitalize()}"
        bodies.append(body_entry(f"leg-{i + 1}", name, LEG_COLORS[i % len(LEG_COLORS)], "leg", 0.5,
                                 trail=trail_of(_leg_days(days, i), positions, velocities),
                                 info=[{"label": "Duration", "value": f"{x[i + 1]:,.0f} days"}]))
        phases.append({"label": name, "start": float(days[i]), "end": float(days[i + 1])})
    for i, (what, size) in enumerate(burns):
        number = f" {i}" if what == "Flyby" else ""
        name, date = f"{what}{number}: {planets[i].capitalize()}", _date(times[i])
        bodies.append(body_entry(f"event-{i}", name, "#ffffff", "event", 1.0, position=states[i][0].round(3).tolist(),
                                 info=[{"label": "Date", "value": date},
                                       {"label": "Burn", "value": f"{size:,.0f} m/s"}]))
        bodies[-1]["label"] = str(i) if what == "Flyby" else what  # in the view, where the inner planets are close
        note = f"{date}, {size:,.1f} m/s"
        if what == "Flyby" and math.isfinite(result.flyby_radius_km[i - 1]):
            note += f", closest approach {result.flyby_radius_km[i - 1]:,.0f} km from the centre"
        event = {"label": name, "time": float(days[i]), "note": note, "bodyId": "spacecraft"}
        vector = _burn_vector(definition, result, states, i)
        if size >= 0.05:  # a smaller one would be an arrow for rounding noise
            event["vector"] = {"position": states[i][0].round(3).tolist(), "deltaV": vector.tolist()}
        events.append(event)
    scene = scene_document(
        scene_id, _title(planets, times[0]), bodies, "km", subtitle, "sun",
        {"unitLabel": "days", "min": 0.0, "max": float(days[-1]), "referenceEpochEt": float(x[0]) * DAY_S,
         "phases": phases, "events": events})
    scene["viewElevationDeg"] = 65.0
    if verification is not None:
        scene["verification"] = dict(verification)
    return scene


def _title(planets: Sequence[str], launch: float) -> str:
    """Short, because the app's header cannot shrink below it. The timeline names every planet."""
    flybys = len(planets) - 2
    return (f"{planets[0].capitalize()} to {planets[-1].capitalize()} {_date(launch)[:4]}, "
            + (f"{flybys} flyby{'s' * (flybys > 1)}" if flybys else "direct"))


def _date(time: float) -> str:
    return f"{datetime(2000, 1, 1, 12) + timedelta(days=float(time)):%Y-%m-%d}"


def _leg_days(days: np.ndarray, leg: int) -> np.ndarray:
    return np.linspace(days[leg], days[leg + 1], LEG_SAMPLES)


def trail_of(days: np.ndarray, positions: np.ndarray, velocities: np.ndarray) -> dict:
    return {"times": days.tolist(), "positions": positions.round(3).tolist(),
            "velocities": (velocities * DAY_S).round(3).tolist()}


def planet_body(planet: str, launch: float, days: np.ndarray) -> dict:
    """One year of its orbit as a closed line, and its motion during the flight without a line of its own."""
    position, velocity = map(np.array, planet_state(planet, launch))
    axis = 1.0 / (2.0 / np.linalg.norm(position) - velocity @ velocity / MU_SUN)
    year = 2.0 * math.pi * math.sqrt(axis**3 / MU_SUN) / DAY_S
    orbit = [planet_state(planet, launch + year * i / ORBIT_SAMPLES)[0] for i in range(ORBIT_SAMPLES)]
    steps = max(2, math.ceil(SAMPLES_PER_YEAR * days[-1] / year) + 1)
    times = np.unique(np.concatenate((np.linspace(0.0, days[-1], steps), days)))
    states = [planet_state(planet, launch + float(time)) for time in times]
    entry = body_entry(planet, planet.capitalize(), COLOR[planet], "planet", RADIUS_DISPLAY[planet],
                       orbit=np.round(orbit, 0).tolist(),
                       trail=trail_of(times, np.array([r for r, _ in states]), np.array([v for _, v in states])))
    entry["hideTrail"] = True
    return entry


def _burn_vector(definition: GravityAssist, result: Trajectory, states: list, i: int) -> np.ndarray:
    """The burn at encounter ``i`` in m/s."""
    planet_velocity = states[i][1]
    if i == 0:
        return 1000.0 * (np.array(result.legs[0].departure_velocity) - planet_velocity)
    v_in = np.array(result.legs[i - 1].arrival_velocity) - planet_velocity
    speed_in = np.linalg.norm(v_in)
    if i == len(states) - 1:  # against the arrival direction; the plane of the arrival orbit is not chosen
        return -result.insertion_dv_m_s * v_in / speed_in
    v_out = np.array(result.legs[i].departure_velocity) - planet_velocity
    speed_out, mu, radius = np.linalg.norm(v_out), MU_PLANET[definition.sequence[i]], result.flyby_radius_km[i - 1]
    # Along the track at pericentre, which the incoming half of the flyby reaches after turning by asin(1 / e).
    half_turn = 0.0 if math.isinf(radius) else math.asin(1.0 / (1.0 + radius * speed_in**2 / mu))
    along = v_in / speed_in
    across = v_out - (v_out @ along) * along
    if size := np.linalg.norm(across):
        along = math.cos(half_turn) * along + math.sin(half_turn) * across / size
    return math.copysign(result.flyby_dv_m_s[i - 1], speed_out - speed_in) * along
