"""Fly the ascent of a planned launch and keep it beside that launch. The answer and the launch are only read.

::

    launches/<launch>.ascent/ascent.json     what was planned, what was flown, and the route that follows. Written last
    launches/<launch>.ascent/ascent/         the flight, a run that Flight Lab opens. A failed one is kept too
    launches/<launch>.ascent/target.yaml     the orbit it was flown for
    launches/<launch>.ascent/vehicle.yaml    the simulated rocket with this payload
    launches/<launch>.ascent/scene.json      liftoff to arrival in 3D, with the flown ascent
    launches/<launch>.ascent/progress.json   how far the search is, while it runs
"""
from __future__ import annotations

import hashlib
import shutil
import time
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

from orbitopt.launch.launch_windows import as_mjd2000
from orbitopt.runtime.execution import atomic_write_json

from .ascent import (
    GENERATIONS, POPULATION, SEED, Ascent, NotFlown, ascent_path, fly_ascent, require_model, require_tools)
from .commands import code_version, is_locked, locked, read_json
from .launch import NOT_MODELLED, LaunchError, LaunchRequest, excess_velocity, plan_near
from .launch_commands import FOLDER, describe, finished_route, read_launches, subtitle, utc, verification

FORMAT = "orbitopt.tour-ascent/1"
ASCENT, FLIGHT, SCENE, PROGRESS = "ascent.json", "ascent", "scene.json", "progress.json"


def fly_launch(directory: str | Path, launch: str | None = None, *, generations: int = GENERATIONS, workers: int = 1,
               progress: Callable[[str, int, int], None] = lambda step, done, total: None) -> dict:
    """Fly the launch with this name, or the one that was planned last. A flight that was accepted is not flown again,
    and the same launch always gives the same flight. ``LaunchError`` means that nothing could be flown; an ascent that
    was tried and failed is a record that says why."""
    question, x = finished_route(directory)
    launched = _launch(directory, launch)
    model, folder = require_model(launched["request"]["vehicle"]), ascent_folder(directory, launched["name"])
    settings = {"generations": generations, "population": POPULATION, "seed": SEED}
    require_tools()
    folder.mkdir(exist_ok=True)
    with locked(folder, "flown"):
        kept = _kept(folder, launched)
        if kept["state"] == "flown" and kept["record"]["settings"] == settings:
            return kept["record"]
        _clear(folder)
        started = time.time()

        def report(step: str, done: int, total: int) -> None:
            atomic_write_json(folder / PROGRESS, {"step": step, "done": done, "total": total, "started": started})
            progress(step, done, total)

        record = {"format": FORMAT, "name": launched["name"], "planned": _planned(launched), "settings": settings,
                  "vehicle_name": launched["vehicle_name"], "site_name": launched["site_name"],
                  "model": {"vehicle_file": model.vehicle_file, "name": model.name, "match": list(model.match)},
                  "flown": False, "works": False, "problems": [], "scene": None, "code": code_version()}
        try:
            try:
                ascent = fly_ascent(
                    question, launched["route"]["x"], launched["before"]["total_dv_m_s"],
                    LaunchRequest.from_dict(launched["request"]), as_mjd2000(launched["launch"]["liftoff_utc"]), folder,
                    generations=generations, workers=workers, progress=report)
            except NotFlown as problem:
                record["problems"] = [str(problem)]
            else:
                record |= {"flown": True, "works": not ascent.problems, "problems": list(ascent.problems),
                           **_describe(question, launched, ascent)}
                if record["works"]:
                    record |= {"scene": SCENE, "joins": _write_scene(folder, question, record, ascent)}
            record["run"] = FLIGHT if (folder / FLIGHT / "manifest.json").is_file() else None
            record["files"] = _digests(folder)
            atomic_write_json(folder / ASCENT, record, indent=1)
        except BaseException:  # an interrupt too: half a flight is of no use to anyone
            _clear(folder)
            raise
        (folder / PROGRESS).unlink(missing_ok=True)
    return _located(folder, record)


def read_ascent(directory: str | Path, launched: Mapping) -> dict:
    """What there is of the ascent of ``launched``, a record of ``read_launches``.

    ``state`` is ``none``, ``flying``, ``stopped`` (it ended without a result), ``flown``, ``failed``, ``outdated`` (the
    launch was planned differently since) or ``changed`` (its files are not the ones that were checked). ``record`` is
    None unless it is flown or failed, so nothing unchecked is ever shown as a flight."""
    folder = ascent_folder(directory, launched["name"])
    if is_locked(folder):
        return {"state": "flying", "record": None, "progress": read_json(folder / PROGRESS)}
    return _kept(folder, launched)


def read_flown_launches(directory: str | Path) -> dict:
    """``read_launches`` with the ``ascent`` of each launch as ``read_ascent`` gives it."""
    found = read_launches(directory)
    return {**found, "launches": [{**launched, "ascent": read_ascent(directory, launched)}
                                  for launched in found["launches"]]}


def ascent_folder(directory: str | Path, launch: str) -> Path:
    return Path(directory) / FOLDER / f"{launch}.ascent"


def change_text(row: Mapping, which: str) -> str:
    """``planned`` or ``flown`` of one row of ``changes``."""
    value = row[which]
    return value.replace("T", " ") if isinstance(value, str) else f"{value:,.1f} {row['unit']}"


# ---------------------------------------------------------------------------------------------------------- parts
def _launch(directory: str | Path, name: str | None) -> dict:
    launches = read_launches(directory)["launches"]
    if not launches:
        raise LaunchError(f"{directory} has no planned launch. Plan one first: orbitopt solve launch {directory} "
                          "--site SITE --vehicle ROCKET --payload-kg KG")
    found = next((launched for launched in launches if name in (None, launched["name"])), None)
    if found is None:
        raise LaunchError(f"{directory} has no launch {name}. It has "
                          + ", ".join(launched["name"] for launched in launches))
    if not found["works"]:
        raise LaunchError(f"The launch {found['name']} does not work, so its ascent is not flown. "
                          + ". ".join(found["problems"]))
    return found


def _kept(folder: Path, launched: Mapping) -> dict:
    """What ``read_ascent`` gives when nobody is flying."""
    record, found = read_json(folder / ASCENT), None
    if record is None or record.get("format") != FORMAT:
        state = "stopped" if (folder / PROGRESS).exists() else "none"
    elif record["planned"] != _planned(launched):
        state = "outdated"
    elif record["files"] != _digests(folder):
        state = "changed"
    else:
        state, found = "flown" if record["flown"] else "failed", _located(folder, record)
    return {"state": state, "record": found, "progress": None}


def _planned(launched: Mapping) -> dict:
    """What an ascent depends on. Another liftoff or route needs another flight."""
    return {"request": launched["request"], "liftoff_utc": (launched["launch"] or {}).get("liftoff_utc"),
            "route_x": (launched["route"] or {}).get("x")}


def _clear(folder: Path) -> None:
    """Remove the files of an earlier attempt. Only names that this module or ``ascent`` writes."""
    for name in (ASCENT, SCENE, PROGRESS, "target.yaml", "vehicle.yaml"):
        (folder / name).unlink(missing_ok=True)
    for name in (FLIGHT, "search"):
        shutil.rmtree(folder / name, ignore_errors=True)


def _digests(folder: Path) -> dict[str, str]:
    paths = [path for name in (SCENE, "target.yaml", "vehicle.yaml") if (path := folder / name).is_file()]
    paths += [path for path in (folder / FLIGHT).rglob("*") if path.is_file()]
    return {path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(paths)}


def _located(folder: Path, record: dict) -> dict:
    """The run and the scene as absolute paths. The file keeps only names, so that the directory can move."""
    return {**record, **{key: str((folder / record[key]).absolute()) if record.get(key) else None
                         for key in ("run", "scene")}}


def _describe(question, launched: Mapping, ascent: Ascent) -> dict:
    from orbitopt.flightlab.checks import EARTH_RADIUS_M

    found, plan = describe(question, ascent.launch), ascent.launch.injection.plan
    x = launched["route"]["x"]
    arc = plan_near(launched["request"]["site"], excess_velocity(question.definition.evaluate(x), x[0]),
                    as_mjd2000(launched["launch"]["liftoff_utc"])).launch
    state = np.array(plan.orbit.inserted)
    low, high = _altitudes(state, EARTH_RADIUS_M)
    insertion = {
        "utc": utc(plan.orbit.epoch_mjd2000), "after_liftoff_s": plan.launch.ascent_time_s, "lowest_km": low,
        "highest_km": high, "inclination_deg": plan.orbit.inclination_deg,
        "speed_m_s": float(np.linalg.norm(state[3:])),
        "downrange_deg": plan.launch.ascent_downrange_deg,
        "coast_residual_km": 0.001 * ascent.launch.injection.verification.coast_residual_m}
    before, now = launched["launch"], found["launch"]
    changes = [
        {"what": "Liftoff, UTC", "unit": "", "planned": before["liftoff_utc"], "flown": now["liftoff_utc"]},
        {"what": "Launch direction", "unit": "deg", "planned": before["azimuth_deg"], "flown": now["azimuth_deg"]},
        {"what": "Time to orbit", "unit": "s", "planned": before["ascent_time_s"], "flown": now["ascent_time_s"]},
        {"what": "Distance to orbit", "unit": "deg", "planned": arc.ascent_downrange_deg,
         "flown": insertion["downrange_deg"]},
        {"what": "Lowest altitude", "unit": "km", "planned": before["parking_altitude_km"], "flown": low},
        {"what": "Highest altitude", "unit": "km", "planned": before["parking_altitude_km"], "flown": high},
        {"what": "Inclination", "unit": "deg", "planned": arc.orbit.inclination_deg,
         "flown": insertion["inclination_deg"]},
        {"what": "Wait in orbit", "unit": "min", "planned": before["coast_s"] / 60, "flown": now["coast_s"] / 60},
        {"what": "Escape burn, UTC", "unit": "", "planned": before["escape_burn_utc"],
         "flown": now["escape_burn_utc"]},
        {"what": "Escape burn", "unit": "m/s", "planned": before["escape_burn_m_s"], "flown": now["escape_burn_m_s"]},
        {"what": "C3", "unit": "km²/s²", "planned": before["c3_km2_s2"], "flown": now["c3_km2_s2"]},
        {"what": "Route total", "unit": "m/s", "planned": launched["route"]["total_dv_m_s"],
         "flown": found["route"]["total_dv_m_s"]}]
    return {**found, "insertion": insertion, "gates": list(ascent.gates), "books": ascent.books, "changes": changes,
            "not_modelled": [*ascent.model.match, *NOT_MODELLED[1:]]}


def _altitudes(state: np.ndarray, radius_m: float) -> tuple[float, float]:
    from orbitopt.flightlab.checks import orbital_elements

    elements = orbital_elements(state[:3], state[3:])
    return 0.001 * elements["periapsis_altitude_m"], 0.001 * elements["apoapsis_altitude_m"]


def _write_scene(folder: Path, question, record: dict, ascent: Ascent) -> list[dict]:
    from orbitopt.scenes.builders.tour_launch import joins, launch_scene

    launch = ascent.launch
    opening, injection = launch.opening, launch.injection
    document = launch_scene(
        f"{folder.parents[1].name}-{folder.stem}-flown", question.definition, opening.x, opening.flown, injection,
        launch.edge.leg, flown=ascent_path(ascent.run, injection.plan.launch.liftoff_mjd2000),
        subtitle=subtitle(record, "one that a simulated rocket flew"), verification=verification(record))
    atomic_write_json(folder / SCENE, document)
    return joins(document)
