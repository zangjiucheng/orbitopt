"""Launch a finished answer and keep the result beside it. The answer itself is only read.

::

    launches/options.json        every site with every rocket for this answer
    launches/<name>.json         one launch: the route that begins it, the escape, the masses and what is wrong
    launches/<name>.scene.json   liftoff to arrival in 3D. Only a launch that works has one.
"""
from __future__ import annotations

from functools import lru_cache
from hashlib import sha256
from importlib import resources
from pathlib import Path

import numpy as np

from orbitopt.launch.launch_sites import get_launch_site
from orbitopt.launch.launch_vehicles import get_launch_vehicle
from orbitopt.runtime.execution import atomic_write_json
from orbitopt.timescales import mjd2000_to_utc_datetime

from .commands import code_version, read, read_json, route_record, scene_verification
from .launch import (
    NOT_MODELLED, TOLERANCE_S, Launch, LaunchError, LaunchRequest, NoLaunch, burn_time, compare_launches, masses,
    plan_launch, require_earth)
from .tour import TourQuestion, moment

FORMAT = "orbitopt.tour-launch/1"
FOLDER, OPTIONS = "launches", "options.json"


def launch_tour(directory: str | Path, request: LaunchRequest) -> dict:
    """Launch the answer in ``directory`` as ``request`` says. Asking again gives the same record. A launch that does
    not work is recorded with its problems; ``LaunchError`` means that the answer has no launch step at all."""
    question, x = finished_route(directory)
    folder, name = Path(directory) / FOLDER, launch_name(request)
    scene = folder / f"{name}.scene.json"
    before = question.definition.evaluate(x)
    record = {"format": FORMAT, "name": name, "request": request.to_dict(),
              "site_name": get_launch_site(request.site).name, "vehicle_name": get_launch_vehicle(request.vehicle).name,
              "works": False, "problems": [], "before": {
                  "departure": tdb(x[0]), "total_dv_m_s": before.total_dv_m_s, "c3_km2_s2": _c3(before)},
              "launch": None, "route": None, "scene": None, "not_modelled": list(NOT_MODELLED), "code": code_version()}
    try:
        launch = plan_launch(question, x, request)
    except NoLaunch as problem:
        record["problems"] = [str(problem)]
    else:
        record |= describe(question, launch)
        if launch.problems:
            record["problems"] = list(launch.problems)
        else:
            from orbitopt.scenes.builders.tour_launch import joins, launch_scene

            opening = launch.opening
            document = launch_scene(f"{Path(directory).name}-{name}", question.definition, opening.x, opening.flown,
                                    launch.injection, launch.edge.leg,
                                    subtitle=subtitle(record, "a simple arc, not a flown one"),
                                    verification=verification(record))
            atomic_write_json(scene, document)
            record |= {"works": True, "scene": scene.name, "joins": joins(document)}
    if not record["works"]:
        scene.unlink(missing_ok=True)
    atomic_write_json(folder / f"{name}.json", record, indent=1)
    return _located(folder, record)


def compare_tour(directory: str | Path) -> dict:
    """What every site and rocket would do with the answer in ``directory``."""
    question, x = finished_route(directory)
    sites = compare_launches(question, x)
    for site in sites:
        for option in site["vehicles"]:
            option |= {"name": get_launch_vehicle(option["vehicle"]).name, "liftoff": utc(option["liftoff"])}
    record = {"format": FORMAT, "tables": tables_digest(), "sites": sites, "code": code_version()}
    atomic_write_json(Path(directory) / FOLDER / OPTIONS, record, indent=1)
    return record


def read_launches(directory: str | Path) -> dict:
    """What is kept: ``launches`` with the newest first, and ``options`` or None. A comparison made with other site or
    rocket tables, or by other rules, counts as none."""
    folder, found = Path(directory) / FOLDER, []
    for path in folder.glob("*.json"):
        if path.name != OPTIONS and not path.name.endswith(".scene.json"):
            record = read_json(path)
            if record and record.get("format") == FORMAT:
                found.append((path.stat().st_mtime, path.name, _located(folder, record)))
    options = read_json(folder / OPTIONS)
    if options and options.get("tables") != tables_digest():
        options = None
    return {"launches": [record for *_, record in sorted(found, key=lambda entry: entry[:2], reverse=True)],
            "options": options}


@lru_cache(maxsize=1)
def tables_digest() -> str:
    """Changes with the sites, the rockets and what ``NOT_MODELLED`` says about how the payload is found."""
    data = resources.files("orbitopt").joinpath("data")
    parts = [data.joinpath(name).read_bytes() for name in ("launch_sites.yaml", "launch_vehicles.yaml")]
    return sha256(b"".join([*parts, "\n".join(NOT_MODELLED).encode()])).hexdigest()


def launch_name(request: LaunchRequest) -> str:
    return f"{request.site}-{request.vehicle}-{request.payload_kg!r}kg-{request.isp_s!r}s".replace(".0", "")


# ---------------------------------------------------------------------------------------------------------- parts
def finished_route(directory: str | Path) -> tuple[TourQuestion, list[float]]:
    found = read(directory)
    question = TourQuestion.from_dict(found["question"])
    require_earth(question)
    if not found["finished"]:
        raise LaunchError(f"{directory} is not finished. A launch needs the finished route")
    if not found["answer"]["found"]:
        raise LaunchError(f"{directory} has no route to launch, because the search found none")
    return question, found["answer"]["route"]["x"]


def _located(folder: Path, record: dict) -> dict:
    """The scene as an absolute path. The file keeps only its name, so that the directory can move."""
    return {**record, "scene": str((folder / record["scene"]).absolute()) if record["scene"] else None}


def describe(question: TourQuestion, launch: Launch) -> dict:
    opening, injection, request = launch.opening, launch.injection, launch.request
    plan = injection.plan
    _, dla = plan.target.rla_dla_deg
    burn, flown = burn_time(plan), opening.flown
    return {
        "launch": {
            "liftoff_utc": utc(plan.launch.liftoff_mjd2000),
            "azimuth_deg": plan.launch.azimuth_deg, "parking_altitude_km": plan.launch.orbit.altitude_km,
            "ascent_time_s": plan.launch.ascent_time_s, "coast_s": plan.burn.coast_s,
            "escape_burn_utc": utc(plan.burn.epoch_mjd2000), "escape_burn_tdb": tdb(burn),
            "route_departure_tdb": tdb(opening.x[0]), "mismatch_s": opening.mismatch_s, "tolerance_s": TOLERANCE_S,
            "rounds": opening.rounds, "agrees": opening.settled,
            "escape_burn_m_s": float(np.linalg.norm(injection.verification.delta_v_m_s)),
            "excess_speed_m_s": flown.launch_dv_m_s, "c3_km2_s2": _c3(flown), "dla_deg": dla,
            "checks": launch.escape_checks},
        "edge": {"days_after_burn": launch.edge.time - burn, "from_route_km": launch.edge.from_route_km,
                 "correction_m_s": launch.edge.correction_m_s},
        "route": route_record(question, opening.x, flown), "check": launch.check, "rocket": launch.rocket,
        "masses": masses(flown, request.payload_kg, request.isp_s)}


def _c3(flown) -> float:
    return (0.001 * flown.launch_dv_m_s) ** 2


def utc(mjd2000: float) -> str:
    return mjd2000_to_utc_datetime(mjd2000).replace(tzinfo=None).isoformat(timespec="seconds")


def tdb(time: float) -> str:
    return moment(time).isoformat(timespec="seconds")


def subtitle(record: dict, ascent: str) -> str:
    """``ascent`` says what kind of ascent the scene shows."""
    launch, route = record["launch"], record["route"]
    return (f"{record['vehicle_name']} from {record['site_name']}, {launch['liftoff_utc'][:16].replace('T', ' ')} UTC, "
            f"arrival {route['events'][-1]['date'][:10]}. The ascent is {ascent}.\n"
            "Center on Earth to follow the launch and on the Sun to see the route. Only Earth has its true size.")


def verification(record: dict) -> dict:
    launch, checked = record["launch"], scene_verification(record["check"])
    names = {name: name.split(".")[-1].replace("_", " ").capitalize() for name in launch["checks"]}
    checked["scope"] = "Escape, two-body re-flight and planet positions"
    checked["reports"].insert(0, {
        "kind": "launch_injection", "label": "Escape from the parking orbit integrated around Earth",
        "status": {"result": "passed" if all(launch["checks"].values()) else "failed"},
        "targets": {"metrics": [
            {"name": "Escape burn and route departure", "ok": launch["agrees"],
             "value": f"{abs(launch['mismatch_s']):.2g} s apart", "limit": f"{launch['tolerance_s']:g} s"},
            *({"name": names[name], "ok": ok, "value": "yes" if ok else "no", "limit": "yes"}
              for name, ok in launch["checks"].items())]}})
    return checked
