"""Qt-free read models: turn a stored study view into the series panels draw.

The one piece of real physics here is the frame switch. The study stores
the synodic (rotating) states -- the natural coordinates of the CR3BP
and of the Jacobi integral -- and the inertial picture is a pure read
model of them: at canonical time ``t`` the synodic frame has turned
through angle ``t``, so inertial planar positions are the synodic ones
rotated by ``+t`` about the barycentre (and the primaries ride that same
rotation). Storing one frame and deriving the other is what makes the
toggle instant and keeps the stored bytes frame-agnostic.
"""

from __future__ import annotations

import math

SYNODIC = "synodic"
INERTIAL = "inertial"
FRAMES = (SYNODIC, INERTIAL)


def to_inertial(times_tu, xy):
    """Rotate planar pairs ``(x, y)`` at canonical times by their own angle."""
    out = []
    for t, (x, y) in zip(times_tu, xy):
        c, s = math.cos(t), math.sin(t)
        out.append([x * c - y * s, x * s + y * c])
    return out


def primaries(frame: str, mu: float, t_tu: float = 0.0) -> list:
    if frame == INERTIAL:
        c, s = math.cos(t_tu), math.sin(t_tu)
        fixed = [(-mu, 0.0), (1.0 - mu, 0.0)]
        return [[x * c - y * s, x * s + y * c] for x, y in fixed]
    return [[-mu, 0.0], [1.0 - mu, 0.0]]


def libration_series(view: dict) -> list:
    """``[(label, x, y), ...]`` of the five libration points (synodic)."""
    coords = view["analysis"]["critical"]["coordinates_canonical"]
    return [(point, coords[point][0], coords[point][1]) for point in
            ("L1", "L2", "L3", "L4", "L5")]


def trajectory_series(view: dict, frame: str) -> dict:
    traj = view["analysis"]["trajectory"]
    times = traj["times_tu"]
    xy = [[s[0], s[1]] for s in traj["states"]]
    path = to_inertial(times, xy) if frame == INERTIAL else xy
    return {"times_tu": times, "path": path,
            "primaries": primaries(frame, view["analysis"]["system"]["mu"])}


def orbit_series(view: dict, index: int, frame: str) -> dict:
    entry = view["artifacts"]["families"][index]
    times = entry["orbit"]["times_tu"]
    xy = [[s[0], s[1]] for s in entry["orbit"]["states"]]
    path = to_inertial(times, xy) if frame == INERTIAL else xy
    return {"times_tu": times, "path": path,
            "primaries": primaries(frame, view["analysis"]["system"]["mu"])}


def section_series(view: dict, branch: str = "both") -> list:
    section = view["analysis"].get("poincare")
    if not section:
        return []
    return [[c["state"][0], c["state"][1]] for c in section["crossings"]
            if branch == "both" or c["branch"] == branch]


def zvc_series(view: dict, key: str) -> list:
    entry = view["analysis"]["zvc"].get(key)
    return [] if entry is None else [[list(pt) for pt in loop]
                                     for loop in entry["loops"]]


def family_curve(view: dict) -> list:
    """Rows the family panel plots: amplitude vs the two stability indices."""
    fam = view["analysis"].get("family")
    if not fam:
        return []
    return [[row["amplitude_vy"], row["planar_index"], row["vertical_index"],
             row["period_tu"], row["excursion_du"]] for row in fam["members"]]
