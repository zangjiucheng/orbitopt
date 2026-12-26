"""Every finished or running piece of work on disk, whichever part of OrbitOpt made it, as one kind of entry.

There is no index file. The directories are the only truth, so ``Index.find`` looks at them each time, only reads, and
remembers what has not changed. A tour with its launches is one entry, and so is a launch to orbit with
its flight, or a flight with its trajectories: the search does not go into a directory that is an entry itself.
"""
from __future__ import annotations

import json
import os
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

TOUR, ORBIT, EVOLVE, FLIGHT, OPTIMIZATION, ROBUST, MULTIBODY, ENVIRONMENT = (
    "tour", "orbit", "evolve", "flight", "optimization", "robust", "multibody", "environment")
LABELS = {TOUR: "Tour", ORBIT: "Launch to orbit", EVOLVE: "Run to improve the method", FLIGHT: "Flight",
          OPTIMIZATION: "Optimization", ROBUST: "Robust pair", MULTIBODY: "Multi-body study",
          ENVIRONMENT: "Environment comparison"}

DEPTH = 4
MOST_FOLDERS = 1000
"""A search looks into at most this many directories, the nearest first, so a wrong choice such as a home directory
does not keep the disk busy."""
SKIPPED = {"__pycache__", "node_modules", "venv", "trajectories"}
FLIGHT_FOLDERS, OPTIMIZATION_FOLDER = "ORBITOPT_FLIGHT_RUNS", "ORBITOPT_OPTIMIZATION_RUNS"

_AGENT_RUN, _SEALED_RUN = "orbitopt.agent.run/1", "orbitopt.optimization.run/2"
_OWN_FILE = {"orbit.json": (ORBIT, "format", "orbitopt.launch-to-orbit/1"),
             "studio.json": (OPTIMIZATION, "format", "orbitopt.studio.experiment/1"),
             "robust.json": (ROBUST, "format", "orbitopt.studio.robust/1"),
             "study.json": (MULTIBODY, "format", "orbitopt.studio.multibody/1"),
             "comparison.json": (ENVIRONMENT, "kind", "environment-comparison")}
"""The file that only this kind has, and what it must say."""
_FILES = {
    TOUR: ("question.json", "answer.json"),
    ORBIT: ("orbit.json", "result.json"),
    EVOLVE: ("config.json", "programs.jsonl", "holdout.json", "launch.json"),
    FLIGHT: ("manifest.json", "verification.json"),
    OPTIMIZATION: ("studio.json", "manifest.json", "problem.json", "trace.json", "result.json", "run/problem.json",
                   "run/trace.json"),
    ROBUST: ("robust.json", "validation.json", "deterministic/result.json", "robust/result.json"),
    MULTIBODY: ("study.json", "verification.json"),
    ENVIRONMENT: ("comparison.json",),
}
"""What an entry is read from, the first file that exists giving its time."""


@dataclass(frozen=True)
class Record:
    directory: Path
    kind: str
    name: str
    started: float
    """Seconds since 1970, when its first file was written."""
    passed: bool | None = None
    """What its own check says. None when it has none, or not yet."""
    outcome: str = ""
    """That check or the main number in a few words."""
    facts: tuple[tuple[str, str], ...] = ()
    error: str = ""
    """Why it cannot be read."""
    identity: str = ""
    """Two directories with the same one hold copies of one flight."""

    def to_dict(self) -> dict:
        return {"directory": str(self.directory), "kind": self.kind, "name": self.name, "started": self.started,
                "passed": self.passed, "outcome": self.outcome, "facts": dict(self.facts), "error": self.error}


@dataclass(frozen=True)
class Found:
    records: tuple[Record, ...]
    """The newest first."""
    complete: bool
    """False when there were more directories than ``MOST_FOLDERS``."""


def other_folders() -> list[Path]:
    """Where work goes that is not told a directory, besides ``./runs``."""
    named = os.environ.get(FLIGHT_FOLDERS, "").split(os.pathsep) + [os.environ.get(OPTIMIZATION_FOLDER, "")]
    return [*(Path(name.strip()).expanduser() for name in named if name.strip()), Path.home() / "orbitopt"]


class Index:
    """Remembers what it has read. One thread at a time may use it."""

    def __init__(self) -> None:
        self._known: dict[Path, tuple[tuple, Record]] = {}

    def find(self, folders: Iterable[str | Path]) -> Found:
        """The entries in ``folders`` and up to ``DEPTH`` levels below. A folder may be an entry itself."""
        waiting = deque((Path(folder).expanduser().resolve(), 0) for folder in folders)
        seen, records = set(), []
        while waiting and len(seen) < MOST_FOLDERS:
            directory, depth = waiting.popleft()
            if directory in seen:
                continue
            seen.add(directory)
            try:
                with os.scandir(directory) as entries:
                    inside = sorted((entry.name, entry.is_dir(follow_symlinks=False)) for entry in entries)
            except OSError:
                continue
            files = {name for name, is_folder in inside if not is_folder}
            if kind := _kind(directory, files):
                records.append(self._record(directory, kind))
            elif depth < DEPTH:
                waiting.extend((directory / name, depth + 1) for name, is_folder in inside
                               if is_folder and not name.startswith(".") and name not in SKIPPED)
        self._known = {record.directory: self._known[record.directory] for record in records}
        records.sort(key=lambda record: (-record.started, str(record.directory)))
        return Found(tuple(_without_copies(records)), complete=not waiting)

    def _record(self, directory: Path, kind: str) -> Record:
        stats = [_stat(directory / name) for name in _FILES[kind]]
        version = kind, *((stat.st_mtime_ns, stat.st_size) if stat else None for stat in stats)
        known = self._known.get(directory)
        if known and known[0] == version:
            return known[1]
        started = next((stat.st_mtime for stat in stats if stat), 0.0)
        record = Record(directory, kind, directory.name, started)
        try:
            record = replace(record, **_READERS[kind](directory))
        except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as error:
            record = replace(record, error=f"{type(error).__name__}: {error}")
        self._known[directory] = version, record
        return record


def _without_copies(records: list[Record]) -> list[Record]:
    kept: dict[Any, Record] = {}
    copies: dict[Any, int] = {}
    for record in records:
        key = (record.kind, record.identity) if record.identity else record.directory
        copies[key] = copies.get(key, -1) + 1
        kept.setdefault(key, record)
    return [replace(record, facts=(*record.facts, ("Older copies", str(copies[key])))) if copies[key] else record
            for key, record in kept.items()]


# ---------------------------------------------------------------------------------------------------- recognising
def _kind(directory: Path, files: set[str]) -> str | None:
    if {"question.json", "solver.py"} <= files:
        return TOUR
    for name, (kind, key, value) in _OWN_FILE.items():
        if name in files:
            try:
                if _json(directory / name).get(key) == value:
                    return kind
            except (OSError, ValueError, AttributeError):
                return kind  # its name says what it was, and the entry says that it is damaged
    if "manifest.json" in files:
        try:
            manifest = _json(directory / "manifest.json")
        except (OSError, ValueError):
            manifest = None
        if isinstance(manifest, dict):
            if "run_id" in manifest and "bodies" in manifest:
                return None if "_designer-in-progress" in files else FLIGHT
            if manifest.get("format") in (_AGENT_RUN, _SEALED_RUN):
                return OPTIMIZATION
    if "programs.jsonl" in files or "launch.json" in files:
        return EVOLVE
    if "config.json" in files:
        try:
            return EVOLVE if b"orbitopt.evolve-run/" in (directory / "config.json").read_bytes() else None
        except OSError:
            return None
    return None


# -------------------------------------------------------------------------------------------------------- reading
def _tour(directory: Path) -> dict:
    planets = _json(directory / "question.json")["question"]["planets"]
    found = {"name": " → ".join(planet.capitalize() for planet in planets)}
    if not (directory / "answer.json").exists():
        return {**found, "outcome": "not finished"}
    route = _json(directory / "answer.json").get("route")
    return {**found, "passed": bool(route), "outcome": f"{route['total_dv_m_s']:,.0f} m/s" if route else "no route"}


def _orbit(directory: Path) -> dict:
    from orbitopt.solve.orbit import OrbitRequest

    found = {"name": OrbitRequest(**_json(directory / "orbit.json")["request"]).title}
    if not (directory / "result.json").exists():
        return {**found, "outcome": "not finished"}
    works = _json(directory / "result.json")["works"]
    return {**found, "passed": works, "outcome": "works" if works else "does not work"}


def _evolve(directory: Path) -> dict:
    if not (directory / "config.json").exists():
        return {"outcome": "not finished"}
    suite = _json(directory / "config.json")["launched_with"]["suite"]
    return {"outcome": "finished" if (directory / "holdout.json").exists() else "not finished",
            "facts": (("Suite", str(suite)),)}


def _flight(directory: Path) -> dict:
    from orbitopt.flightlab.run_index import run_label

    manifest, checks = _json(directory / "manifest.json"), {}
    if (directory / "verification.json").exists():
        checks = _json(directory / "verification.json")
    verdict = checks.get("mission_constraints_passed")
    said = {True: "passed", False: "failed", None: "not checked"}
    return {"name": run_label(directory), "identity": str(manifest["run_id"]),
            "passed": verdict, "outcome": f"mission {said[verdict]}",
            "facts": (("Run id", str(manifest["run_id"])), ("Simulator", str(manifest.get("backend") or "not named")),
                      ("Bodies", str(len(manifest["bodies"]))), ("Mission constraints", said[verdict]),
                      ("Physics check", said[checks.get("physics_verified")]))}


def _optimization(directory: Path) -> dict:
    run, facts = directory, ()
    if (directory / "studio.json").exists():
        meta = _json(directory / "studio.json")
        run = directory / str(meta.get("run", "run"))
        facts = (("Asked", str(meta["prompt"])),) if meta.get("prompt") else ()
    name = _json(run / "problem.json")
    name = name.get("title") or name.get("problem", {}).get("title") or directory.name
    if (run / "trace.json").exists():
        trace = _json(run / "trace.json")
        status = str(trace["outcome"]["status"])
        facts += ("Planner", str(trace.get("planner"))), ("Evaluations", f"{trace['usage']['evaluations']:,}")
        return {"name": name, "passed": status == "verified", "outcome": status.replace("_", " "), "facts": facts}
    verified = _json(run / "result.json").get("independently_verified")
    return {"name": name, "passed": bool(verified), "outcome": "verified" if verified else "not verified",
            "facts": facts}


def _robust(directory: Path) -> dict:
    meta, facts, met = _json(directory / "robust.json"), [], []
    designs = _json(directory / "validation.json")["designs"] if (directory / "validation.json").exists() else {}
    for side in ("deterministic", "robust"):
        if (directory / side / "result.json").exists():
            met.append(_json(directory / side / "result.json").get("constraints_satisfied") is True)
        if side in designs:
            facts.append((f"Mean, {side} design", f"{designs[side]['mean']:,.4g}"))
            facts.append((f"Mean of the worst 5%, {side} design", f"{designs[side]['cvar95']:,.4g}"))
    return {"name": meta["name"], "passed": all(met) if met else None, "facts": tuple(facts),
            "outcome": "" if not met else "constraints met" if all(met) else "constraints not met"}


def _multibody(directory: Path) -> dict:
    study = _json(directory / "study.json")
    system = study["system"]
    found = {"name": f"{study['name']}, {system['system_id']}",
             "facts": (("System", str(system["system_id"])), ("Distance", f"{system['distance_km']:,.0f} km"))}
    if not (directory / "verification.json").exists():
        return {**found, "outcome": "not checked"}
    verdict = _json(directory / "verification.json")["verdict"]
    return {**found, "passed": verdict == "passed", "outcome": f"checks {verdict}"}


def _environment(directory: Path) -> dict:
    record = _json(directory / "comparison.json")
    orbit = record["orbit"]
    return {"name": record["name"], "outcome": " against ".join(stack["label"] for stack in record["stacks"]),
            "facts": (("Orbit", f"{orbit['altitude_km']:,.0f} km, {orbit['inclination_deg']:.1f}°"),
                      ("Duration", f"{record['propagation']['duration_s'] / 3600.0:,.1f} hours"))}


_READERS = {TOUR: _tour, ORBIT: _orbit, EVOLVE: _evolve, FLIGHT: _flight, OPTIMIZATION: _optimization, ROBUST: _robust,
            MULTIBODY: _multibody, ENVIRONMENT: _environment}


def _json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _stat(path: Path) -> os.stat_result | None:
    try:
        return path.stat()
    except OSError:
        return None
