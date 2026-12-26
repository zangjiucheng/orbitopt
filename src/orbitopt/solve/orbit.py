"""Launch into an orbit around Earth: the ascent is searched for, flown, graded and shown in 3D.

``launch`` and ``ascent`` do this for an interplanetary route, whose departure fixes the orbit and the moment. Here the
caller names the orbit and the day, and any plane will do. The gates are the same.

::

    orbit.json                  what was asked
    result.json                 what was found. Written last
    progress.json               how far the search is, while it runs
    target.yaml                 the orbit it was flown for
    ascent/                     the flight, a run that Flight Lab opens. A failed one is kept too
    launch.verification.json    the sealed report
    scene.json                  the flight in 3D, when it works
"""
from __future__ import annotations

import re
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Mapping

from orbitopt.runtime.execution import atomic_write_json

from .ascent import ASCENT_MODELS, GENERATIONS, POPULATION, SEED, AscentModel, Progress, grade, require_tools
from .commands import AnswerError, is_locked, locked, read_json
from .launch import LaunchError

FORMAT = "orbitopt.launch-to-orbit/1"
REQUEST, RESULT, PROGRESS, SCENE = "orbit.json", "result.json", "progress.json", "scene.json"

RESULT_KEYS = {"works", "problems", "payload_kg", "liftoff_utc", "gates", "model", "run", "report", "scene"}

SEARCHES_FOR_MOST = 3
FIRST_STEP, MARGIN, LEAST_FALL = 0.6, 0.97, 0.3
"""The second search carries this part of the propellant that the empty rocket has left. The third stops this close to
where the propellant runs out. The last one keeps a flat start from asking for an absurd payload."""

ORBIT_MODELS = {**ASCENT_MODELS, "starship": AscentModel(
    "starship_class_public_estimate", "Starship class, public estimate", (
        "The ascent is flown by a model of a rocket like the first Starship, built from public estimates. It is not "
        "SpaceX data, and its stage masses are uncertain by up to 10 percent.",
        "The booster shuts down with propellant left for its way back. The way back and the landing are not flown.",
        "The upper stage lights when the stages part. The real one lights a moment earlier.",
        "The steering is a simple program with one burn of the upper stage. No limit on air pressure or acceleration "
        "was set."))}
"""The rockets that can be named here. Starship has no payload table, so an interplanetary launch cannot name it."""


@dataclass(frozen=True)
class OrbitRequest:
    site: str
    vehicle: str
    """A key of ``ORBIT_MODELS``, the name of a packaged Flight Lab vehicle, or a vehicle file."""
    orbit: str
    """``"200x200@51.6"``: lowest and highest altitude in km, inclination in degrees."""
    date: str
    """Liftoff, UTC."""
    payload_kg: float | None = None
    """None searches for the most payload."""

    def check(self) -> None:
        """Raises ``LaunchError`` when it is wrong or the site cannot reach the orbit. Nothing is flown."""
        from orbitopt.flightlab.target_export import build_target, parse_orbit_spec

        try:
            self.resolve()
            build_target(self.site, *parse_orbit_spec(self.orbit), date_utc=self.date)
        except (ValueError, FileNotFoundError) as error:
            raise LaunchError(str(error)) from None

    def resolve(self) -> None:
        """Raises ``LaunchError`` or ``FileNotFoundError`` when something that it names does not exist."""
        from orbitopt.flightlab.target_export import parse_orbit_spec
        from orbitopt.launch.launch_sites import get_launch_site
        from orbitopt.mission.launch_pipeline import resolve_vehicle

        if self.payload_kg is not None and not 0 <= self.payload_kg < float("inf"):
            raise LaunchError("The payload cannot be less than 0 kg")
        try:
            get_launch_site(self.site)
            parse_orbit_spec(self.orbit)
        except (KeyError, ValueError) as error:
            raise LaunchError(str(error.args[0])) from None
        resolve_vehicle(self.vehicle_file)

    @property
    def vehicle_file(self) -> str:
        return ORBIT_MODELS[self.vehicle].vehicle_file if self.vehicle in ORBIT_MODELS else self.vehicle

    @property
    def folder_name(self) -> str:
        return default_folder(self.site, self.vehicle, self.orbit, self.date, self.payload_kg).name

    @property
    def title(self) -> str:
        rocket = self.vehicle.replace("-", " ").title() if self.vehicle in ORBIT_MODELS else Path(self.vehicle).stem
        return f"{rocket} from {self.site.replace('-', ' ').title()} into {self.orbit.replace('@', ' km, ')}°"


def searches(payload_kg: float | None) -> int:
    """How many searches a launch takes."""
    return SEARCHES_FOR_MOST if payload_kg is None else 1


def prepare(request: OrbitRequest, folder: Path) -> None:
    """Make ``folder`` say what is asked, before anything flies. A result of another request is removed."""
    folder.mkdir(parents=True, exist_ok=True)
    asked = {"format": FORMAT, "request": asdict(request)}
    try:
        same = read_json(folder / REQUEST) == asked
    except AnswerError:
        same = False
    if not same:
        (folder / RESULT).unlink(missing_ok=True)
        atomic_write_json(folder / REQUEST, asked)


def read_orbit(folder: str | Path) -> dict:
    """``request``, an ``OrbitRequest``; ``state``, which is ``finished``, ``flying`` or ``stopped``; ``result`` as
    ``launch_to_orbit`` returned it, or None; and ``progress`` while it is flying. ``AnswerError`` when damaged."""
    folder = Path(folder)
    asked = read_json(folder / REQUEST)
    try:
        if asked["format"] != FORMAT:
            raise ValueError("its format is not known")
        request = OrbitRequest(**asked["request"])
    except (KeyError, TypeError, ValueError) as error:
        raise AnswerError(f"{folder / REQUEST} is damaged: {error}") from None
    if is_locked(folder):
        return {"request": request, "state": "flying", "result": None, "progress": read_json(folder / PROGRESS)}
    if (result := read_json(folder / RESULT)) is None:
        return {"request": request, "state": "stopped", "result": None, "progress": None}
    if not isinstance(result, dict) or (missing := RESULT_KEYS - result.keys()):
        raise AnswerError(f"{folder / RESULT} is damaged: it lacks "
                          + (", ".join(sorted(missing)) if isinstance(result, dict) else "everything"))
    return {"request": request, "state": "finished", "result": _located(folder, result), "progress": None}


def _located(folder: Path, result: Mapping) -> dict:
    """The file keeps only names inside the folder, so that the folder can move."""
    return {**result, "directory": str(folder),
            **{key: str(folder / result[key]) if result[key] else None for key in ("run", "report", "scene")}}


def default_folder(site: str, vehicle: str, orbit: str, date: str, payload_kg: float | None = None) -> Path:
    words = [site, Path(vehicle).stem, orbit, date, "most" if payload_kg is None else f"{payload_kg:g}kg"]
    return Path("runs") / ("orbit-" + re.sub(r"[^A-Za-z0-9._-]+", "-", "-".join(words)).lower())


def launch_to_orbit(site: str, vehicle: str, orbit: str, date: str, folder: str | Path, *,
                    payload_kg: float | None = None, generations: int = GENERATIONS, workers: int = 1,
                    progress: Progress = lambda step, done, total: None) -> dict:
    """Fly ``vehicle`` from ``site`` into ``orbit`` (``"400x400@51.6"``: lowest and highest altitude in km, inclination
    in degrees) at ``date``. ``vehicle`` is ``falcon-9``, ``starship``, the name of a packaged
    Flight Lab vehicle, or a vehicle file. With ``payload_kg`` the search leaves the most propellant. Without it
    three searches look for the most payload.

    ``LaunchError`` means that the request is wrong or that nothing can be flown here. A launch that was tried and does
    not work is returned with its ``problems``. The same request always gives the same flight."""
    folder, request = Path(folder), OrbitRequest(site, vehicle, orbit, date, payload_kg)
    request.resolve()
    require_tools()
    prepare(request, folder)
    with locked(folder, "flown"):
        started = time.time()
        (folder / RESULT).unlink(missing_ok=True)  # an earlier flight must not stand beside this one's report
        (folder / SCENE).unlink(missing_ok=True)

        def report(step: str, done: int, total: int) -> None:
            atomic_write_json(folder / PROGRESS, {"step": step, "done": done, "total": total, "started": started})
            progress(step, done, total)

        try:
            result = _fly(request, folder, generations, workers, report)
        finally:
            (folder / PROGRESS).unlink(missing_ok=True)
        atomic_write_json(folder / RESULT, result)
    return _located(folder, result)


def _fly(request: OrbitRequest, folder: Path, generations: int, workers: int, progress: Progress) -> dict:
    """The result of ``request``. Without a payload it looks for the most by itself: the propellant that is left falls
    almost evenly as the payload grows, so two searches show where it runs out and a third flies just below that. One
    search over the steering and the payload together finds much less."""
    each = (generations + 1) * POPULATION
    total = each * searches(request.payload_kg)
    done = 0

    def search(payload_kg: float) -> tuple[dict, float]:
        def report(flights: int) -> None:
            now = done + min(flights, each)
            progress(*(("searching", now, total) if now < total else ("refining", total, total)))

        progress("searching", min(done, total), total)
        return _search(request, payload_kg, folder, generations, workers, report)

    if request.payload_kg is not None:
        return search(request.payload_kg)[0]
    found, first = search(0.0)
    done += each
    if not found["works"]:
        return found
    best, payload_kg = found, FIRST_STEP * first
    for step in range(1, SEARCHES_FOR_MOST):
        tried, left = search(payload_kg)
        done += each
        found = tried
        if not tried["works"]:
            break
        best = tried
        if step == 1:
            fall = (first - left) / payload_kg if payload_kg else 0.0
            payload_kg += MARGIN * left / max(fall, LEAST_FALL)
    return best if found is best else search(best["payload_kg"])[0]  # the folder keeps the flight that is reported


def _search(request: OrbitRequest, payload_kg: float, folder: Path, generations: int, workers: int,
            progress: Callable[[int], None]) -> tuple[dict, float]:
    """The flight with this payload that leaves the most propellant, and that propellant in kg."""
    import jsonschema

    from orbitopt.flightlab.contract import load_target, read_run
    from orbitopt.flightlab.replay_context import replay_mission_scenario
    from orbitopt.flightlab.scene_export import run_to_scene
    from orbitopt.mission.launch_pipeline import run_launch_pipeline

    (folder / SCENE).unlink(missing_ok=True)
    if (folder / "ascent" / "manifest.json").exists():
        shutil.rmtree(folder / "ascent")
    model = ORBIT_MODELS.get(request.vehicle)
    try:
        result = run_launch_pipeline(
            site=request.site, vehicle=request.vehicle_file, orbit=request.orbit, date_utc=request.date,
            out_dir=folder, objective="reserve", payload_kg=payload_kg, seed=SEED, generations=generations,
            population=POPULATION, workers=workers, progress=progress)
    except jsonschema.ValidationError as error:
        raise LaunchError(error.message) from None
    found = {"works": False, "problems": [result.message], **asdict(request), "payload_kg": payload_kg,
             "liftoff_utc": (result.window or {}).get("liftoff_epoch_utc"), "gates": [],
             "model": model and {"name": model.name, "notes": list(model.match)},
             "run": None, "report": Path(result.report_path).name, "scene": None}
    if result.ascent_run_dir is None:
        return found, 0.0
    run = read_run(result.ascent_run_dir)
    gates = grade(run, load_target(result.target_path))
    problems = [gate["problem"] for gate in gates if not gate["passed"]]
    if not result.ok and not problems:
        problems = [result.message]
    found |= {"works": not problems, "problems": problems, "gates": gates, "run": Path(result.ascent_run_dir).name}
    if found["works"]:
        atomic_write_json(folder / SCENE, run_to_scene(run, mission_scenario=replay_mission_scenario(run)))
        found["scene"] = SCENE
    return found, -result.optimization["best_fitness"]["objective"]
