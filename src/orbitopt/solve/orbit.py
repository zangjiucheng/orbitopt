"""Launch into an orbit around Earth: the ascent is searched for, flown, graded and shown in 3D.

``launch`` and ``ascent`` do this for an interplanetary route, whose departure fixes the orbit and the moment. Here the
caller names the orbit and the day, and any plane will do. The gates are the same.

::

    target.yaml                 the orbit it was flown for
    ascent/                     the flight, a run that Flight Lab opens. A failed one is kept too
    launch.verification.json    the sealed report
    scene.json                  the flight in 3D, when it works
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from orbitopt.runtime.execution import atomic_write_json

from .ascent import ASCENT_MODELS, GENERATIONS, POPULATION, SEED, Progress, grade, require_tools
from .launch import LaunchError

SCENE = "scene.json"


def default_folder(site: str, vehicle: str, orbit: str, date: str, payload_kg: float | None = None) -> Path:
    words = [site, Path(vehicle).stem, orbit, date, "most" if payload_kg is None else f"{payload_kg:g}kg"]
    return Path("runs") / ("orbit-" + re.sub(r"[^A-Za-z0-9._-]+", "-", "-".join(words)).lower())


def launch_to_orbit(site: str, vehicle: str, orbit: str, date: str, folder: str | Path, *,
                    payload_kg: float | None = None, generations: int = GENERATIONS, workers: int = 1,
                    progress: Progress = lambda step, done, total: None) -> dict:
    """Fly ``vehicle`` from ``site`` into ``orbit`` (``"400x400@51.6"``: lowest and highest altitude in km, inclination
    in degrees) at ``date``. ``vehicle`` is a rocket with an ascent model, such as ``falcon-9``, the name of a packaged
    Flight Lab vehicle, or a vehicle file. With ``payload_kg`` the search leaves the most propellant, and without it
    the search lifts the most payload.

    ``LaunchError`` means that the request is wrong or that nothing can be flown here. A launch that was tried and does
    not work is returned with its ``problems``. The same request always gives the same flight."""
    import jsonschema

    from orbitopt.flightlab.contract import load_target, read_run
    from orbitopt.flightlab.replay_context import replay_mission_scenario
    from orbitopt.flightlab.scene_export import run_to_scene
    from orbitopt.mission.launch_pipeline import run_launch_pipeline

    require_tools()
    folder, model, total = Path(folder), ASCENT_MODELS.get(vehicle), (generations + 1) * POPULATION
    (folder / SCENE).unlink(missing_ok=True)  # an earlier flight must not stand beside this one's report
    if (folder / "ascent" / "manifest.json").exists():
        shutil.rmtree(folder / "ascent")
    progress("searching", 0, total)
    try:
        result = run_launch_pipeline(
            site=site, vehicle=model.vehicle_file if model else vehicle, orbit=orbit, date_utc=date, out_dir=folder,
            objective="payload" if payload_kg is None else "reserve", payload_kg=payload_kg or 0.0, seed=SEED,
            generations=generations, population=POPULATION, workers=workers,
            progress=lambda flights: progress(*(("searching", flights, total) if flights < total else
                                                ("refining", total, total))))
    except KeyError as error:
        raise LaunchError(str(error.args[0] if error.args else error)) from None
    except jsonschema.ValidationError as error:
        raise LaunchError(error.message) from None
    found = {"works": False, "problems": [result.message], "site": site, "vehicle": vehicle, "orbit": orbit,
             "liftoff_utc": (result.window or {}).get("liftoff_epoch_utc"), "payload_kg": payload_kg, "gates": [],
             "model": model and {"name": model.name, "notes": list(model.match)}, "directory": str(folder),
             "run": None, "report": str(result.report_path), "scene": None}
    if result.ascent_run_dir is None:
        return found
    run = read_run(result.ascent_run_dir)
    gates = grade(run, load_target(result.target_path))
    problems = [gate["problem"] for gate in gates if not gate["passed"]]
    if not result.ok and not problems:
        problems = [result.message]
    found |= {"works": not problems, "problems": problems, "gates": gates, "run": str(result.ascent_run_dir),
              "payload_kg": result.optimization["payload_kg"]}
    if found["works"]:
        atomic_write_json(folder / SCENE, run_to_scene(run, mission_scenario=replay_mission_scenario(run)))
        found["scene"] = str(folder / SCENE)
    return found
