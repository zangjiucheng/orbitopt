"""The 3D scene of a mission whose arrival was flown: a finished scene of ``tour`` or ``tour_launch`` with its end
replaced by the approach, the braking burn and the orbit around the target.

The target gets its true size when the spacecraft comes near, as Earth has at a launch. Positions stay heliocentric,
so the orbit is only readable with the view centred on the target.
"""
from __future__ import annotations

import copy
import math
from datetime import datetime, timedelta
from typing import Mapping

import numpy as np

from orbitopt.evolve.problems.gravity_assist import DAY_S, planet_state
from orbitopt.scenes.scene_format import validate_scene
from orbitopt.viz.scene import COLOR, RADIUS_DISPLAY, ROTATION_PERIOD_HOURS, TEXTURE, body_entry

from .tour import SAMPLES_PER_YEAR, trail_of

APPROACH, BRAKING, ORBIT = "approach", "braking", "final-orbit"
ARRIVAL_COLORS = {APPROACH: "#ffe08a", BRAKING: "#ff6b4a", ORBIT: "#5cf2b0"}


def arrival_scene(scene: Mapping, scene_id: str, found, *, radius_km: float, near_km: float, subtitle: str = "",
                  verification: Mapping | None = None) -> dict:
    """A validated scene document. ``scene`` shows the same mission up to the centre of the target. It stays as it is.

    ``found`` is an ``orbitopt.solve.arrival.Arrival``, which this package does not import. The target has
    ``radius_km``, and is a dot until the spacecraft is within ``near_km``."""
    scene = copy.deepcopy(dict(scene))
    scene["id"] = scene_id
    timeline, bodies = scene["timeline"], {body["id"]: body for body in scene["bodies"]}
    start = timeline["referenceEpochEt"] / DAY_S  # the route's time of day 0
    parts = {APPROACH: found.approach, BRAKING: found.burn, ORBIT: found.orbit}
    days = {name: path.times - start for name, path in parts.items()}
    begin, stop = float(days[APPROACH][0]), float(days[ORBIT][-1])
    passing = found.passing - start
    near = np.linalg.norm(found.approach.positions, axis=1) <= near_km
    edge = float(days[APPROACH][int(np.argmax(near))])

    whole = {name: _around(found, path) for name, path in parts.items()}
    craft = bodies["spacecraft"]
    craft["trail"] = _joined(_until(craft["trail"], begin),
                             *(trail_of(days[name], *whole[name]) for name in parts))
    legs = [name for name in bodies if name.startswith("leg-")]
    bodies[legs[-1]]["trail"] = _until(bodies[legs[-1]]["trail"], begin)
    last = max((name for name in bodies if name.startswith("event-")), key=lambda name: int(name.split("-")[1]))
    del bodies[last]  # the arrival at the centre
    for name, body in bodies.items():
        if body["kind"] == "planet":
            _go_on(body, name, start, stop)

    # The path around the planet is also drawn at rest before and after its time, or the planet would leave it behind.
    marks = np.unique(np.concatenate((np.linspace(edge, stop, 400), *(days[name] for name in parts))))
    marks = marks[marks >= edge]
    places = [found.home.at(start + float(day)) for day in marks]
    lines = []
    for name, label in ((APPROACH, "Approach"), (BRAKING, "Braking burn"), (ORBIT, "Orbit at the target")):
        path, after = parts[name], np.linspace(float(days[name][-1]), stop, 60)[1:]
        waiting = _rest(found, path, -1, start + after) if after[-1] > days[name][-1] else None
        trail = trail_of(days[name], *whole[name])
        if waiting:
            trail = _joined(trail, trail_of(after, *waiting))
        lines.append(body_entry(name, label, ARRIVAL_COLORS[name], "leg", 0.5, trail=trail))
        lines[-1]["tStart"] = float(days[name][0])
    target, name = bodies[found.planet], found.planet.capitalize()
    target["trail"] = _joined(_until(target["trail"], edge), trail_of(
        marks, np.array([r for r, _ in places]), np.array([v for _, v in places])))
    if "orientationBasis" not in target:  # the axis is the real one, the longitude is not
        x = _along(np.cross([0.0, 1.0, 0.0], found.pole))
        target |= {"rotationPeriodHours": ROTATION_PERIOD_HOURS[found.planet],
                   "orientationBasis": np.column_stack((x, np.cross(found.pole, x), found.pole)).tolist()}
    target |= {"texture": TEXTURE[found.planet], "radius": radius_km, "info": [
        {"label": "Final orbit", "value": f"{found.low_km:,.0f} by {found.high_km:,.0f} km"},
        {"label": "Its inclination", "value": f"{found.inclination_deg:.1f}°"}]}
    dot = bodies.setdefault(f"{found.planet}-dot", body_entry(
        f"{found.planet}-dot", f"{name}, as a dot", COLOR[found.planet], "event", RADIUS_DISPLAY[found.planet])
        | {"hideTrail": True, "label": name})
    dot["tEnd"] = edge
    for body in ("earth", found.planet):
        if f"{body}-dot" in bodies:
            bodies[f"{body}-dot"]["trail"] = bodies[body]["trail"]
    scene["bodies"] = [*bodies.values(), *lines]

    low_date = datetime(2000, 1, 1) + timedelta(days=found.passing)
    kept = [event for event in timeline["events"] if event["time"] < begin]
    minutes = 1440.0 * (days[BRAKING][-1] - days[BRAKING][0])
    timeline["events"] = kept + [
        _event("Correction of the approach", begin, whole[APPROACH][0][0], 1000.0 * found.correction,
               f"{found.correction_m_s:,.1f} m/s, aims beside {found.planet.capitalize()}"),
        _event("Braking burn", float(days[BRAKING][0]), whole[BRAKING][0][0],
               -found.burn_dv_m_s * _along(found.burn.velocities[0]),
               f"{found.burn_dv_m_s:,.0f} m/s in {minutes:,.0f} minutes"),
        {"label": f"Lowest point over {found.planet.capitalize()}", "time": passing, "bodyId": "spacecraft",
         "note": f"{low_date:%Y-%m-%d %H:%M} TDB, {found.lowest_km[0]:,.0f} km altitude"},
        {"label": "In the final orbit", "time": float(days[ORBIT][0]), "bodyId": "spacecraft",
         "note": f"{found.low_km:,.0f} by {found.high_km:,.0f} km, once around in {found.period_days:,.2f} days"}]
    timeline["events"].sort(key=lambda event: event["time"])
    phases = timeline["phases"]
    phases[-1]["end"] = begin
    phases += [{"label": label, "start": float(days[name][0]), "end": float(days[name][-1])}
               for name, label in ((APPROACH, "Approach"), (BRAKING, "Braking burn"), (ORBIT, "Orbit at the target"))]
    timeline["max"] = stop
    if subtitle:
        scene["subtitle"] = subtitle
    if verification is not None:
        scene["verification"] = dict(verification)
    validate_scene(scene)
    return scene


def _event(label: str, time: float, position: np.ndarray, burn_m_s: np.ndarray, note: str) -> dict:
    return {"label": label, "time": time, "bodyId": "spacecraft", "note": note,
            "vector": {"position": position.round(3).tolist(), "deltaV": burn_m_s.tolist()}}


def _along(vector: np.ndarray) -> np.ndarray:
    return vector / np.linalg.norm(vector)


def _around(found, path) -> tuple[np.ndarray, np.ndarray]:
    homes = [found.home.at(float(time)) for time in path.times]
    return path.positions + [r for r, _ in homes], path.velocities + [v for _, v in homes]


def _rest(found, path, i: int, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    homes = [found.home.at(float(time)) for time in times]
    return path.positions[i] + np.array([r for r, _ in homes]), np.array([v for _, v in homes])


def _until(trail: Mapping, day: float) -> dict:
    count = sum(time < day for time in trail["times"])
    return {key: trail[key][:count] for key in ("times", "positions", "velocities")}


def _joined(*trails: Mapping) -> dict:
    return {key: sum((list(trail[key]) for trail in trails), []) for key in ("times", "positions", "velocities")}


def _go_on(body: dict, name: str, start: float, stop: float) -> None:
    """Move a planet on to the end of the longer scene."""
    begun = body["trail"]["times"][-1]
    if stop > begun:
        times = np.linspace(begun, stop, max(2, math.ceil((stop - begun) * SAMPLES_PER_YEAR / 88.0) + 1))[1:]
        states = [planet_state(name, start + float(time)) for time in times]
        body["trail"] = _joined(body["trail"], trail_of(times, np.array([r for r, _ in states]),
                                                        np.array([v for _, v in states])))
