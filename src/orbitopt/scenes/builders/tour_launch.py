"""The 3D scene of a tour that begins on a launch pad: ascent, parking orbit, escape, and then the scene of ``tour``.

The timeline counts days from liftoff. Positions stay heliocentric, so near Earth the lines are only readable with
the view centred on Earth. Earth has its true size, because the launch happens on it.

The ascent is the one that Flight Lab flew, when there is one. Otherwise it is **not flown**: a smooth arc from the site
to the place where the launch model enters the parking orbit, with the model's fixed duration. Everything after it is
integrated numerically.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from orbitopt.evolve.problems.gravity_assist import DAY_S, GravityAssist, Trajectory, planet_state
from orbitopt.launch.ground_track import (
    GMST_SIDEREAL_PERIOD_HOURS,
    WGS84_A_M,
    ecef_to_eci,
    geodetic_to_ecef,
    gmst_earth_basis_ecliptic,
)
from orbitopt.launch.injection import equatorial_to_ecliptic
from orbitopt.launch.launch_injection import LaunchInjection
from orbitopt.launch.launch_sites import get_launch_site
from orbitopt.scenes.scene_format import validate_scene
from orbitopt.timescales import mjd2000_to_utc_datetime, utc_mjd2000_to_tdb_seconds
from orbitopt.viz.scene import COLOR, RADIUS_DISPLAY, TEXTURE, body_entry

from .tour import LEG_SAMPLES, planet_body, tour_scene, trail_of

ASCENT, PARKING, ESCAPE = "ascent", "parking", "escape"
LAUNCH_COLORS = {ASCENT: "#ffb454", PARKING: "#9fb4c8", ESCAPE: "#ffe08a"}
SITE_COLOR = "#ffb454"
EARTH_ROTATION_RAD_S = 2.0 * math.pi / (GMST_SIDEREAL_PERIOD_HOURS * 3600.0)
CAMERA_KM = 20_000.0

Path = tuple[np.ndarray, np.ndarray, np.ndarray]
"""Unless said otherwise, times (days), positions (km) and velocities (km/s)."""


def launch_scene(scene_id: str, definition: GravityAssist, x: Sequence[float], result: Trajectory,
                 injection: LaunchInjection, outbound: Path, *, flown: Path | None = None, subtitle: str = "",
                 verification: Mapping | None = None) -> dict:
    """A validated scene document. ``outbound`` is the first leg from the end of the escape, in the route's time.
    ``flown`` is the ascent as ``orbitopt.solve.ascent.ascent_path`` gives it: seconds, metres and metres a second."""
    launch, burn = injection.plan.launch, injection.plan.burn
    site = get_launch_site(launch.site_id)
    liftoff = utc_mjd2000_to_tdb_seconds(launch.liftoff_mjd2000) / DAY_S
    escaped = injection.verification.propagation
    clock = (launch.ascent_time_s + np.asarray(escaped.epochs)) / DAY_S
    states = 0.001 * np.array([equatorial_to_ecliptic(state) for state in escaped.states])
    (_, burn_index), _ = escaped.segments
    ascent, how, info = (
        (_ascent(site, launch, escaped.states[0]), "Ascent, a simple arc", ("Not flown", "fixed length and duration"))
        if flown is None else
        ((flown[0] / DAY_S, *(0.001 * equatorial_to_ecliptic(vectors) for vectors in flown[1:])), "Ascent, flown",
         ("Flown", "by a simulated rocket")))
    said = "a simple arc, not a flown one" if flown is None else "one that a simulated rocket flew"
    parts = {ASCENT: ascent,
             PARKING: (clock[:burn_index], states[:burn_index, :3], states[:burn_index, 3:]),
             ESCAPE: (clock[burn_index:], states[burn_index:, :3], states[burn_index:, 3:])}
    paths = {name: _with_earth(liftoff, *path) for name, path in parts.items()}
    paths["leg-1"] = (outbound[0] - liftoff, *outbound[1:])

    scene = tour_scene(scene_id, definition, x, result, subtitle=subtitle, verification=verification)
    shift, bodies, timeline = x[0] - liftoff, {body["id"]: body for body in scene["bodies"]}, scene["timeline"]
    days = np.concatenate(([0.0], shift + np.concatenate(([0.0], np.cumsum(x[1:])))))
    for planet in dict.fromkeys(definition.sequence):
        bodies[planet] = planet_body(planet, liftoff, days)
    edge = float(paths[ESCAPE][0][-1])
    _draw_earth(bodies["earth"], liftoff, launch.liftoff_mjd2000, edge)
    for i in range(1, len(x)):
        leg = bodies[f"leg-{i}"]
        if i == 1:
            leg["trail"] = trail_of(*_after_waiting(liftoff, *paths["leg-1"]))
        else:
            leg["trail"]["times"] = [shift + time for time in leg["trail"]["times"]]
    names = {ASCENT: how, PARKING: "Parking orbit", ESCAPE: "Escape from Earth"}
    lines = [body_entry(name, label, LAUNCH_COLORS[name], "leg", 0.5,
                        trail=trail_of(*_with_earth(liftoff, *_waiting(*parts[name], edge))))
             for name, label in names.items()]
    lines[0]["info"] = [dict(zip(("label", "value"), info))]
    for line in lines[:2]:  # around Earth, which moves on without them
        line["tEnd"] = edge
    route = bodies["spacecraft"]["trail"]
    joined = [*(trail_of(*path) for path in paths.values()),
              {"times": [shift + time for time in route["times"][LEG_SAMPLES:]],
               **{key: route[key][LEG_SAMPLES:] for key in ("positions", "velocities")}}]
    bodies["spacecraft"]["trail"] = {key: sum((trail[key] for trail in joined), [])
                                     for key in ("times", "positions", "velocities")}
    # An event and not a site, because the app would chart the distance to a site for the whole flight.
    pad = body_entry("launch-site", site.name, SITE_COLOR, "event", 2.6, trail=trail_of(*_site_path(
        site, 0.0 if flown is None else site.altitude_m, launch.liftoff_mjd2000, liftoff, edge)))
    # Among the planets a globe of true size is too small to see, so a dot takes over when the spacecraft has left.
    dot = body_entry("earth-dot", "Earth, as a dot", COLOR["earth"], "event", RADIUS_DISPLAY["earth"],
                     trail=bodies["earth"]["trail"])
    pad |= {"hideTrail": True, "tEnd": edge}
    dot |= {"hideTrail": True, "tStart": edge, "label": "Earth"}
    scene["bodies"] = [*bodies.values(), *lines, pad, dot]

    burn_day, orbit_day = float(paths[ESCAPE][0][0]), float(paths[PARKING][0][0])
    when = mjd2000_to_utc_datetime(launch.liftoff_mjd2000)
    delta_v = 0.001 * equatorial_to_ecliptic(np.asarray(injection.verification.delta_v_m_s))
    events = [
        {"label": "Liftoff", "time": 0.0, "bodyId": "spacecraft",
         "note": f"{site.name}, {when:%Y-%m-%d %H:%M} UTC, heading {launch.azimuth_deg:.0f} degrees. "
                 f"The ascent is {said}"},
        {"label": "In the parking orbit", "time": orbit_day, "bodyId": "spacecraft",
         "note": f"{launch.orbit.altitude_km:.0f} km altitude, {burn.coast_s / 60:.0f} minutes until the escape burn"},
        {"label": "Escape burn", "time": burn_day, "bodyId": "spacecraft",
         "note": f"{1000 * np.linalg.norm(delta_v):,.0f} m/s by the rocket's upper stage. "
                 f"{result.launch_dv_m_s:,.0f} m/s of speed is left after escaping",
         "vector": {"position": paths[ESCAPE][1][0].tolist(), "deltaV": (1000.0 * delta_v).tolist()}}]
    timeline["events"] = events + [{**event, "time": shift + event["time"]} for event in timeline["events"][1:]]
    phases = [{"label": names[name], "start": float(paths[name][0][0]), "end": float(paths[name][0][-1])}
              for name in names]
    timeline["phases"] = phases + [{**phase, "start": edge if i == 0 else shift + phase["start"],
                                    "end": shift + phase["end"]} for i, phase in enumerate(timeline["phases"])]
    timeline |= {"max": float(days[-1]), "referenceEpochEt": liftoff * DAY_S}
    bodies["event-0"]["info"][1] = {"label": "Speed left after escape", "value": f"{result.launch_dv_m_s:,.0f} m/s"}
    scene["initialView"] = {"focusBodyId": "spacecraft", "faceLockBodyId": "earth", "distance": CAMERA_KM}
    validate_scene(scene)
    return scene


def joins(scene: Mapping) -> list[dict]:
    """What jumps where one phase of the flight becomes the next, measured on the spacecraft of the finished document:
    time, position, and velocity. A burn is a jump of velocity, and so is a flyby."""
    bodies = {body["id"]: body for body in scene["bodies"]}
    path, pad, phases = bodies["spacecraft"]["trail"], bodies["launch-site"], scene["timeline"]["phases"]
    times = np.array(path["times"])

    def row(before: str, after: str, start: Mapping, i: int, end: Mapping, k: int) -> dict:
        return {"from": before, "to": after, "time_s": DAY_S * (end["times"][k] - start["times"][i]),
                "position_km": math.dist(start["positions"][i], end["positions"][k]),
                "velocity_m_s": 1000.0 / DAY_S * math.dist(start["velocities"][i], end["velocities"][k])}

    rows = [row(pad["name"], phases[0]["label"], pad["trail"], 0, path, 0)]
    for before, after in zip(phases, phases[1:]):
        # The two samples around the moment at which the phase changes. Where nothing jumps they are the same.
        i = int(np.argmin(np.abs(times[:-1] - after["start"]) + np.abs(times[1:] - after["start"])))
        rows.append(row(before["label"], after["label"], path, i, path, i + 1))
    return rows


# ------------------------------------------------------------------------------------------------------- near Earth
def _with_earth(liftoff: float, days: np.ndarray, positions: np.ndarray, velocities: np.ndarray) -> Path:
    earth = [planet_state("earth", liftoff + float(day)) for day in days]
    return days, positions + [r for r, _ in earth], velocities + [v for _, v in earth]


def _ascent(site, launch, insertion: np.ndarray) -> Path:
    """From the pad, at rest on the turning Earth, to the first state in the parking orbit. Along the great circle
    between them, angle and height are the cubics that fit the speeds at both ends."""
    start = ecef_to_eci(geodetic_to_ecef(site.latitude_deg, site.longitude_deg), launch.liftoff_mjd2000)[0]
    end, end_velocity = np.asarray(insertion[:3]), np.asarray(insertion[3:])
    axis = np.cross(start, end) / np.linalg.norm(np.cross(start, end))
    up, along = start / np.linalg.norm(start), np.cross(axis, start) / np.linalg.norm(start)
    angle = math.atan2(end @ along, end @ up)
    spin = np.cross([0.0, 0.0, EARTH_ROTATION_RAD_S], start)
    seconds = launch.ascent_time_s
    turn = CubicHermiteSpline([0.0, seconds], [0.0, angle], [
        spin @ along / np.linalg.norm(start), end_velocity @ np.cross(axis, end) / (end @ end)])
    height = CubicHermiteSpline([0.0, seconds], [np.linalg.norm(start), np.linalg.norm(end)], [0.0, 0.0])
    t = np.linspace(0.0, seconds, 61)
    outward = np.outer(np.cos(turn(t)), up) + np.outer(np.sin(turn(t)), along)
    forward = np.outer(np.cos(turn(t)), along) - np.outer(np.sin(turn(t)), up)
    positions = height(t)[:, None] * outward
    velocities = height(t, 1)[:, None] * outward + (height(t) * turn(t, 1))[:, None] * forward
    return t / DAY_S, *(0.001 * np.array([equatorial_to_ecliptic(v) for v in vectors])
                        for vectors in (positions, velocities))


def _waiting(days: np.ndarray, positions: np.ndarray, velocities: np.ndarray, until: float) -> Path:
    """The same path around Earth, at rest at its first point from liftoff on and at its last point up to ``until``.
    The viewer holds a line's end still in space otherwise, and Earth would leave it behind."""
    before, after = np.linspace(0.0, days[0], 2), np.linspace(days[-1], until, 12)
    still = np.zeros((len(before), 3)), np.zeros((len(after), 3))
    return (np.concatenate((before, days, after)),
            np.concatenate((still[0] + positions[0], positions, still[1] + positions[-1])),
            np.concatenate((still[0], velocities, still[1])))


def _after_waiting(liftoff: float, days: np.ndarray, positions: np.ndarray, velocities: np.ndarray) -> Path:
    """A path that leaves Earth, with its first point carried along by Earth from liftoff on, for the same reason."""
    waiting = np.linspace(0.0, days[0], 12)
    offset = positions[0] - planet_state("earth", liftoff + float(days[0]))[0]
    return tuple(map(np.concatenate, zip(
        _with_earth(liftoff, waiting, np.tile(offset, (len(waiting), 1)), np.zeros((len(waiting), 3))),
        (days, positions, velocities))))


def _site_path(site, height_m: float, liftoff_utc: float, liftoff: float, until: float) -> Path:
    days = np.linspace(0.0, until, math.ceil(until * 144) + 1)
    pad = geodetic_to_ecef(site.latitude_deg, site.longitude_deg, height_m)
    positions = ecef_to_eci(np.tile(pad, (len(days), 1)), liftoff_utc + days)
    velocities = np.cross([0.0, 0.0, EARTH_ROTATION_RAD_S], positions)
    return _with_earth(liftoff, days, *(0.001 * np.array([equatorial_to_ecliptic(v) for v in vectors])
                                        for vectors in (positions, velocities)))


def _draw_earth(earth: dict, liftoff: float, liftoff_utc: float, edge: float) -> None:
    """True size, turned as it really is, and sampled closely while the spacecraft is near."""
    earth |= {"texture": TEXTURE["earth"], "radius": 0.001 * WGS84_A_M,
              "rotationPeriodHours": GMST_SIDEREAL_PERIOD_HOURS,
              "orientationBasis": [list(map(float, row)) for row in gmst_earth_basis_ecliptic(liftoff_utc)]}
    times = np.unique(np.concatenate((np.linspace(0.0, edge, math.ceil(edge * 24) + 1), earth["trail"]["times"])))
    states = [planet_state("earth", liftoff + float(time)) for time in times]
    earth["trail"] = trail_of(times, np.array([r for r, _ in states]), np.array([v for _, v in states]))
