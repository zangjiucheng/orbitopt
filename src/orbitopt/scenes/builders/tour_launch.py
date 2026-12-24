"""The 3D scene of a tour that begins on a launch pad: ascent, parking orbit, escape, and then the scene of ``tour``.

The timeline counts days from liftoff. Positions stay heliocentric, so near Earth the lines are only readable with
the view centred on Earth. Earth has its true size, because the launch happens on it.

The ascent is **not flown**. It is a smooth arc from the site to the place where the launch model enters the parking
orbit, with the model's fixed duration. Everything after it is integrated numerically.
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
from orbitopt.viz.scene import TEXTURE, body_entry

from .tour import LEG_SAMPLES, planet_body, tour_scene, trail_of

ASCENT, PARKING, ESCAPE = "ascent", "parking", "escape"
LAUNCH_COLORS = {ASCENT: "#ffb454", PARKING: "#9fb4c8", ESCAPE: "#ffe08a"}
SITE_COLOR = "#ffb454"
EARTH_ROTATION_RAD_S = 2.0 * math.pi / (GMST_SIDEREAL_PERIOD_HOURS * 3600.0)
CAMERA_KM = 30_000.0

Path = tuple[np.ndarray, np.ndarray, np.ndarray]
"""Times (days), positions (km) and velocities (km/s)."""


def launch_scene(scene_id: str, definition: GravityAssist, x: Sequence[float], result: Trajectory,
                 injection: LaunchInjection, outbound: Path, *, subtitle: str = "",
                 verification: Mapping | None = None) -> dict:
    """A validated scene document. ``outbound`` is the first leg from the end of the escape, in the route's time."""
    launch, burn = injection.plan.launch, injection.plan.burn
    site = get_launch_site(launch.site_id)
    liftoff = utc_mjd2000_to_tdb_seconds(launch.liftoff_mjd2000) / DAY_S
    escaped = injection.verification.propagation
    clock = (launch.ascent_time_s + np.asarray(escaped.epochs)) / DAY_S
    states = 0.001 * np.array([equatorial_to_ecliptic(state) for state in escaped.states])
    (_, burn_index), _ = escaped.segments
    parts = {ASCENT: _ascent(site, launch, escaped.states[0]),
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
            leg["trail"] = trail_of(*paths["leg-1"])
        else:
            leg["trail"]["times"] = [shift + time for time in leg["trail"]["times"]]
    names = {ASCENT: "Ascent, a simple arc", PARKING: "Parking orbit", ESCAPE: "Escape from Earth"}
    lines = [body_entry(name, label, LAUNCH_COLORS[name], "leg", 0.5, trail=trail_of(*paths[name]))
             for name, label in names.items()]
    lines[0]["info"] = [{"label": "Not flown", "value": "fixed length and duration"}]
    route = bodies["spacecraft"]["trail"]
    joined = [*(line["trail"] for line in lines), bodies["leg-1"]["trail"],
              {"times": [shift + time for time in route["times"][LEG_SAMPLES:]],
               **{key: route[key][LEG_SAMPLES:] for key in ("positions", "velocities")}}]
    bodies["spacecraft"]["trail"] = {key: sum((trail[key] for trail in joined), [])
                                     for key in ("times", "positions", "velocities")}
    pad = body_entry("launch-site", site.name, SITE_COLOR, "site", 2.6, trail=trail_of(*_site_path(
        site, launch.liftoff_mjd2000, liftoff, edge)))
    pad["hideTrail"] = True
    scene["bodies"] = [*bodies.values(), *lines, pad]

    burn_day, orbit_day = float(paths[ESCAPE][0][0]), float(paths[PARKING][0][0])
    when = mjd2000_to_utc_datetime(launch.liftoff_mjd2000)
    delta_v = 0.001 * equatorial_to_ecliptic(np.asarray(injection.verification.delta_v_m_s))
    events = [
        {"label": f"Liftoff: {site.name}", "time": 0.0, "bodyId": "spacecraft",
         "note": f"{when:%Y-%m-%d %H:%M} UTC, heading {launch.azimuth_deg:.0f} degrees. The ascent is a simple arc, "
                 "not a flown one"},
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
    scene["initialView"] = {"focusBodyId": "earth", "distance": CAMERA_KM}
    validate_scene(scene)
    return scene


def joins(scene: Mapping) -> list[dict]:
    """What jumps where one part of the flight becomes the next, measured on the finished document: time, position,
    and velocity. A burn is a jump of velocity, and so is a flyby."""
    bodies = {body["id"]: body for body in scene["bodies"]}
    legs = sorted((name for name in bodies if name.startswith("leg-")), key=lambda name: int(name[4:]))
    order = ["launch-site", ASCENT, PARKING, ESCAPE, *legs]
    rows = []
    for before, after in zip(order, order[1:]):
        end, start = bodies[before]["trail"], bodies[after]["trail"]
        last = 0 if before == "launch-site" else -1  # the spacecraft leaves the site at once, and the site goes on
        rows.append({"from": bodies[before]["name"], "to": bodies[after]["name"],
                     "time_s": DAY_S * (start["times"][0] - end["times"][last]),
                     "position_km": math.dist(start["positions"][0], end["positions"][last]),
                     "velocity_m_s": 1000.0 / DAY_S * math.dist(start["velocities"][0], end["velocities"][last])})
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


def _site_path(site, liftoff_utc: float, liftoff: float, until: float) -> Path:
    days = np.linspace(0.0, until, math.ceil(until * 144) + 1)
    positions = ecef_to_eci(np.tile(geodetic_to_ecef(site.latitude_deg, site.longitude_deg), (len(days), 1)),
                            liftoff_utc + days)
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
