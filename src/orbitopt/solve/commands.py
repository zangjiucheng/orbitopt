"""Answer a tour question and keep everything about it in one directory.

::

    question.json   the question with every default filled in, and which solver answers it. Written first.
    solver.py       the solver's source
    seeds/<n>.json  where each seed ended. An interrupted answer keeps these and goes on with the rest.
    check.json      the numerical re-flight and the comparison of the planet positions
    scene.json      the route in 3D, for ``orbitopt view`` and the app
    answer.json     the route, how far the seeds agree and the code version. Written last; it closes the answer.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Sequence

from orbitopt.evolve.problems.gravity_assist import Trajectory
from orbitopt.runtime.execution import atomic_write_json, atomic_write_text

from .search import BUILT_IN_SOLVER, SeedResult, agreement, best, search
from .tour import RADIUS_KM, TourQuestion, moment
from .verify import NOT_MODELLED, compare_planets, refly

FORMAT = "orbitopt.tour/1"
QUESTION, SOLVER, SEEDS, CHECK, SCENE, ANSWER, LOCK = (
    "question.json", "solver.py", "seeds", "check.json", "scene.json", "answer.json", ".lock")


class AnswerError(ValueError):
    """The directory cannot be used as asked."""


def default_name(question: TourQuestion, solver: str = BUILT_IN_SOLVER) -> str:
    """The same question and solver always get the same name, so asking again finds the answer."""
    record = json.dumps(_request(question, solver), sort_keys=True)
    route = "".join("y" if planet == "mercury" else planet[0] for planet in question.planets)
    return f"tour-{route}-{question.launch_from[:4]}-{hashlib.sha256(record.encode()).hexdigest()[:8]}"


def solve_tour(question: TourQuestion, directory: str | Path, *, solver: str = BUILT_IN_SOLVER,
               workers: int | None = None, progress: Callable[[int, int], None] = lambda done, total: None) -> dict:
    """Answer ``question`` in ``directory`` and return what ``read`` returns. A finished answer is only read, and an
    interrupted one goes on. ``solver`` is the source of a program with ``solve(problem)``; it runs in the sandbox."""
    directory = Path(directory)
    prepare(question, directory, solver)
    if not (directory / ANSWER).exists():
        with locked(directory):
            _conclude(question, directory, _run_seeds(question, directory, solver, workers, progress))
    return read(directory)


def prepare(question: TourQuestion, directory: Path, solver: str = BUILT_IN_SOLVER) -> None:
    """Write the question down, or confirm that ``directory`` already holds it."""
    request = _request(question, solver)
    there = read_json(directory / QUESTION)
    if there is not None:
        if there != json.loads(json.dumps(request)):
            raise AnswerError(f"{directory} holds the answer to another question; choose another directory")
        return
    if directory.exists():
        if not directory.is_dir():
            raise AnswerError(f"{directory} is a file; choose another directory")
        if any(path.name != SOLVER for path in directory.iterdir()):  # an interrupted start may have left the solver
            raise AnswerError(f"{directory} holds something else; choose another directory")
    atomic_write_text(directory / SOLVER, solver)
    atomic_write_json(directory / QUESTION, request, indent=1)


def read(directory: str | Path) -> dict:
    """Everything the directory says. ``answer`` and ``check`` are None until there is one."""
    directory = Path(directory)
    request = read_json(directory / QUESTION)
    if request is None or request.get("format") != FORMAT:
        raise AnswerError(f"{directory} holds no answer to a tour question")
    question = TourQuestion.from_dict(request["question"])
    answer = read_json(directory / ANSWER)
    scene = directory / SCENE
    return {"directory": str(directory), "question": request["question"], "title": question.title,
            "solver": request["solver"], "seeds": [result.to_dict() for result in _finished_seeds(directory, None)],
            "seeds_wanted": question.seeds, "finished": answer is not None, "running": is_locked(directory),
            "answer": answer,
            "check": read_json(directory / CHECK), "scene": str(scene) if answer and scene.exists() else None}


# ---------------------------------------------------------------------------------------------------- the steps
def _run_seeds(question, directory, solver, workers, progress) -> list[SeedResult]:
    code = _source_fingerprint()
    done = {result.seed: result for result in _finished_seeds(directory, code) if result.seed < question.seeds}
    progress(len(done), question.seeds)
    for result in search(question, solver, [seed for seed in range(question.seeds) if seed not in done], workers):
        atomic_write_json(directory / SEEDS / f"{result.seed:04d}.json", {**result.to_dict(), "code": code})
        done[result.seed] = result
        progress(len(done), question.seeds)
    return [done[seed] for seed in sorted(done)]


def _finished_seeds(directory: Path, code: str | None) -> list[SeedResult]:
    """Results on disk; with ``code``, only those that this version of the source made."""
    results = []
    for path in sorted((directory / SEEDS).glob("*.json")):
        record = read_json(path)
        made_by = record.pop("code")
        if code in (None, made_by):
            results.append(SeedResult.from_dict(record))
    return results


def _conclude(question: TourQuestion, directory: Path, results: list[SeedResult]) -> None:
    chosen = best(results)
    answer = {"found": chosen is not None, "agreement": agreement(results), "not_modelled": list(NOT_MODELLED),
              "code": code_version()}
    if chosen is not None:
        from orbitopt.scenes.builders.tour import tour_scene

        definition = question.definition
        trajectory = definition.evaluate(chosen.x)
        check = {"reflight": refly(definition, chosen.x, trajectory),
                 "planets": compare_planets(definition, chosen.x)}
        route = {"seed": chosen.seed, **route_record(question, chosen.x, trajectory)}
        atomic_write_json(directory / CHECK, check, indent=1)
        atomic_write_json(directory / SCENE, tour_scene(
            directory.name, definition, chosen.x, trajectory, subtitle=_subtitle(route),
            verification=scene_verification(check)))
        answer["route"] = route
    atomic_write_json(directory / ANSWER, answer, indent=1)


def route_record(question: TourQuestion, x: Sequence[float], flown: Trajectory) -> dict:
    burns = (flown.launch_dv_m_s, *flown.flyby_dv_m_s, flown.insertion_dv_m_s)
    events, time = [], 0.0
    for i, (planet, step, burn) in enumerate(zip(question.planets, x, burns)):
        time += step
        kind = "launch" if i == 0 else "arrival" if i == len(burns) - 1 else "flyby"
        event = {"kind": kind, "planet": planet, "date": moment(time).isoformat(timespec="seconds"), "burn_m_s": burn}
        if kind == "flyby":
            radius = flown.flyby_radius_km[i - 1]
            event |= {"altitude_km": radius - RADIUS_KM[planet] if math.isfinite(radius) else None,
                      "lowest_allowed_km": question.flyby_altitude_km[i - 1]}
        elif kind == "arrival":
            event["orbit_km"] = list(question.arrival_orbit_km)
        events.append(event)
    return {"x": list(x), "total_dv_m_s": flown.total_dv_m_s, "flight_days": math.fsum(x[1:]), "events": events}


def _subtitle(route: dict) -> str:
    launch, arrival = route["events"][0]["date"][:10], route["events"][-1]["date"][:10]
    return (f"{launch} to {arrival}, {route['flight_days']:,.0f} days, {route['total_dv_m_s']:,.0f} m/s in total\n"
            "Patched conics with instant burns, flown again numerically. Planet sizes are not to scale.")


def scene_verification(check: dict) -> dict:
    """The two checks as the reports that the app's Verification tab shows."""
    flight, planets = check["reflight"], check["planets"]
    outcomes = {flight["result"], planets["result"]}
    result = next((state for state in ("failed", "not_checked") if state in outcomes), "passed")
    return {"result": result, "scope": "Two-body re-flight and planet positions", "reports": [
        {"kind": "two_body_reflight", "label": "Every leg integrated around the Sun, every burn and flyby rebuilt",
         "status": {"result": flight["result"]},
         "targets": {"metrics": [{"name": row["name"], "ok": row["worst"] <= row["limit"],
                                  "value": f"off by {row['worst']:.2g} {row['unit']}",
                                  "limit": f"{row['limit']:g} {row['unit']}"} for row in flight["measures"]]}},
        {"kind": "planet_positions", "label": f"Compared with {planets['source']}" if planets["source"]
         else planets["reason"], "status": {"result": planets["result"]},
         "targets": {"metrics": [{"name": f"{entry['planet'].capitalize()}, {entry['date'][:10]}",
                                  "ok": entry["difference_km"] <= entry["limit_km"],
                                  "value": f"{entry['difference_km']:,.0f} km apart",
                                  "limit": f"{entry['limit_km']:,.0f} km"} for entry in planets["encounters"]]}},
    ]}


# --------------------------------------------------------------------------------------------------- the directory
def _request(question: TourQuestion, solver: str) -> dict:
    name = "built-in differential evolution" if solver == BUILT_IN_SOLVER else "given program"
    return {"format": FORMAT, "question": question.to_dict(),
            "solver": {"name": name, "sha256": hashlib.sha256(solver.encode()).hexdigest()}}


@contextmanager
def locked(directory: Path, doing: str = "answered") -> Iterator[None]:
    with (directory / LOCK).open("w") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise AnswerError(f"{directory} is being {doing} by another process") from None
        yield


def is_locked(directory: Path) -> bool:
    """Whether a process is answering now. It is asked for a shared lock, which is dropped at once."""
    try:
        with (directory / LOCK).open("rb") as handle:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:  # no lock file yet, or one that cannot be read
        return False
    return False


def read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except ValueError as error:
        raise AnswerError(f"{path} is damaged: {error}") from None


def code_version() -> dict:
    return {"source": _source_fingerprint(), "git": _git_revision()}


def _source_fingerprint() -> str:
    from orbitopt.scenes.scene_cache import source_fingerprint

    return source_fingerprint()


def _git_revision() -> str | None:
    """The commit of the checkout this code runs from, if it is one. Uncommitted edits show in ``source`` only."""
    try:
        done = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None
