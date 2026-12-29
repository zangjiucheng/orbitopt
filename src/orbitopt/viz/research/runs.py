"""Evolution runs, answered questions and other work on disk: what each one says, and the process that works on it.
No Qt here.

Work started here is ``python -m orbitopt evolve run``, ``solve tour`` or ``solve orbit`` in a session of its own, so
it goes on when the window closes. Two files in its directory belong to this module: ``launch.json`` with the process
id and ``launch.log`` with what the process printed. An ascent has its own pair in its own folder. Everything else
belongs to ``orbitopt.evolve`` and ``orbitopt.solve``.
"""
from __future__ import annotations

import difflib
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from orbitopt.evolve.commands import report as read_report
from orbitopt.evolve.database import Database, RunError
from orbitopt.records import EVOLVE, ORBIT, TOUR, Index, Record
from orbitopt.solve import (
    arrival_commands,
    ascent,
    ascent_commands,
    orbit,
    reliability_commands,
)
from orbitopt.solve import commands as solving
from orbitopt.solve import launch_commands as launching
from orbitopt.solve.arrival import ArrivalRequest
from orbitopt.solve.launch import LaunchRequest
from orbitopt.solve.reliability import ReliabilityRequest
from orbitopt.solve.tour import TourQuestion

from .config import RunConfig

LAUNCH, LOG = "launch.json", "launch.log"
STOP_PATIENCE = ((signal.SIGINT, 10.0), (signal.SIGTERM, 5.0))
"""An interrupt lets the run kill its sandboxed program first. The second signal is for a process that ignores it."""


class State(str, Enum):
    RUNNING = "running"
    FINISHED = "finished"
    INTERRUPTED = "interrupted"
    NOT_STARTED = "did not start"
    DAMAGED = "damaged"


@dataclass(frozen=True)
class Attempt:
    """One program on the score chart. ``training`` is None for a program that was not graded in full."""

    index: int
    training: float | None


@dataclass(frozen=True)
class Run:
    """``report`` is what ``orbitopt evolve report`` returns; it is empty when there is nothing to read yet, and any
    key may be absent. ``error`` says why a run is damaged or stopped by itself."""

    directory: Path
    state: State
    started: float
    active: float
    report: dict = field(default_factory=dict)
    error: str = ""
    can_stop: bool = False

    @property
    def name(self) -> str:
        return self.directory.name

    @property
    def best(self) -> dict:
        return self.report.get("best") or {}

    @property
    def baseline(self) -> dict:
        return self.report.get("baseline") or {}

    @property
    def model(self) -> str | None:
        """The model that writes the programs, or None when no model is asked."""
        made_by = self.report.get("proposer") or {}
        return f"{made_by.get('provider')} · {made_by.get('model')}" if made_by.get("by") == "llm" else None

    def uses_environment(self) -> bool:
        """Explicit CLI providers keep their original arguments when resumed."""
        config = json.loads((self.directory / "config.json").read_text(encoding="utf-8"))
        return config["launched_with"]["provider"]["kind"] == "env"


@dataclass(frozen=True)
class Answer:
    """One tour question. ``record`` is what ``orbitopt.solve.commands.read`` returns, and empty when it is damaged.
    ``launches`` is what ``orbitopt.solve.ascent_commands.read_flown_launches`` returns. The ``ascent`` of each launch
    also has ``can_stop`` and ``error`` here. ``reliability`` and ``arrival`` are what
    ``read_reliability`` and ``read_arrival`` return."""

    directory: Path
    state: State
    started: float
    active: float
    record: dict = field(default_factory=dict)
    error: str = ""
    can_stop: bool = False
    launches: dict = field(default_factory=lambda: {"launches": [], "options": None})
    reliability: dict = field(default_factory=lambda: {"state": "none", "record": None})
    arrival: dict = field(default_factory=lambda: {"state": "none", "record": None, "spacecraft": {}})

    @property
    def name(self) -> str:
        """Short enough for the list, where the whole route is not. The 3D scene has the same title."""
        if not self.record:
            return self.directory.name
        planets = [planet.capitalize() for planet in self.record["question"]["planets"]]
        flybys = len(planets) - 2
        launch = self.route["events"][0]["date"] if self.route else self.record["question"]["launch_from"]
        return (f"{planets[0]} to {planets[-1]} {launch[:4]}, "
                + (f"{flybys} flyby{'s' * (flybys > 1)}" if flybys else "direct"))

    @property
    def route(self) -> dict | None:
        return (self.record.get("answer") or {}).get("route")

    @property
    def flying(self) -> bool:
        return any(launched["ascent"]["state"] == "flying" for launched in self.launches["launches"])

    @property
    def lowest(self) -> float | None:
        """The lowest cost in m/s so far."""
        return min((seed["objective_m_s"] for seed in self.record.get("seeds", ()) if seed["valid"]), default=None)


@dataclass(frozen=True)
class OrbitLaunch:
    """One launch into an orbit around Earth. ``request`` is None when it is damaged. ``result`` is what
    ``orbitopt.solve.orbit.launch_to_orbit`` returns."""

    directory: Path
    state: State
    started: float
    active: float
    request: orbit.OrbitRequest | None = None
    result: dict | None = None
    progress: dict | None = None
    error: str = ""
    can_stop: bool = False

    @property
    def name(self) -> str:
        return self.request.title if self.request else self.directory.name


Entry = Run | Answer | OrbitLaunch | Record


def is_running(entry: Entry) -> bool:
    return not isinstance(entry, Record) and (
        entry.state is State.RUNNING or isinstance(entry, Answer) and entry.flying)


@dataclass(frozen=True)
class Detail:
    """What only the selected run needs, read from its programs."""

    attempts: tuple[Attempt, ...] = ()
    diff: str = ""


@dataclass(frozen=True)
class Snapshot:
    """``runs`` also has the work of other parts of OrbitOpt, which this page shows but does not control."""

    folder: Path
    runs: tuple[Entry, ...]
    selected: Entry | None
    detail: Detail
    complete: bool = True
    """False when the folder is too large to search."""


class Runs:
    """Reads runs and controls their processes. One thread at a time may use it."""

    def __init__(self) -> None:
        self._finished: dict[Path, tuple[tuple, Run | Answer | OrbitLaunch]] = {}
        self._children: dict[Path, subprocess.Popen] = {}
        self._index = Index()

    # ------------------------------------------------------------------------------------------------- reading
    def snapshot(self, folder: Path, selected: Path | None, others: Sequence[Path] = ()) -> Snapshot:
        """What is in ``folder`` and in ``others``."""
        found = self._index.find([folder, *others])
        runs = sorted((self.read(record.directory) if record.kind in (TOUR, ORBIT, EVOLVE) else record
                       for record in found.records), key=lambda run: run.started, reverse=True)
        chosen = next((run for run in runs if run.directory == selected), None)
        return Snapshot(folder, tuple(runs), chosen, _detail(chosen) if isinstance(chosen, Run) else Detail(),
                        found.complete)

    def read(self, directory: Path) -> Run | Answer | OrbitLaunch:
        if (directory / orbit.REQUEST).exists():
            return self._read_orbit(directory)
        asked = (directory / solving.QUESTION).exists()
        names = (solving.QUESTION, solving.ANSWER, solving.CHECK, launching.FOLDER,
                 reliability_commands.RELIABILITY, arrival_commands.ARRIVAL) if asked else (
            "config.json", "programs.jsonl", "holdout.json")
        paths = [directory / name for name in names]
        if asked:
            paths += sorted((directory / launching.FOLDER).glob("*.ascent/**/*"))
        files = tuple((path, stat.st_mtime_ns, stat.st_size) if (stat := _stat(path)) else None for path in paths)
        known = self._finished.get(directory)
        if known and known[0] == files:
            return known[1]
        run = self._read_answer(directory) if asked else self._read(directory)
        if run.state is State.FINISHED and not (asked and run.flying):  # an answer's launches still change
            self._finished[directory] = files, run
        return run

    def _read(self, directory: Path) -> Run:
        pid = self._pid(directory)
        begun = _stat(directory / "config.json") or _stat(directory / LAUNCH) or _stat(directory)
        written = _stat(directory / "programs.jsonl") or begun
        times = {"started": begun.st_mtime if begun else 0.0, "active": written.st_mtime if written else 0.0,
                 "can_stop": pid is not None}
        if not (directory / "config.json").exists() and (directory / LAUNCH).exists():
            return Run(directory, State.RUNNING if pid else State.NOT_STARTED, **times,
                       error="" if pid else _logged_error(directory))
        try:
            report = read_report(directory)
        except Exception as error:  # noqa: BLE001 -- damaged files can fail anywhere in the reader
            return Run(directory, State.DAMAGED, **times, error=f"{type(error).__name__}: {error}")
        if report.get("finished"):
            return Run(directory, State.FINISHED, **times, report=report)
        running = pid is not None or report.get("running", False)
        return Run(directory, State.RUNNING if running else State.INTERRUPTED, **times, report=report,
                   error="" if running else _logged_error(directory))

    def _read_answer(self, directory: Path) -> Answer:
        pid = self._pid(directory)
        begun = _stat(directory / solving.QUESTION)
        written = _stat(directory / solving.ANSWER) or _stat(directory / solving.SEEDS) or begun
        times = {"started": begun.st_mtime if begun else 0.0, "active": written.st_mtime if written else 0.0,
                 "can_stop": pid is not None}
        try:
            record = solving.read(directory)
        except Exception as error:  # noqa: BLE001 -- damaged files can fail anywhere in the reader
            return Answer(directory, State.DAMAGED, **times, error=f"{type(error).__name__}: {error}")
        if record["finished"]:
            try:
                launches = self._launches(directory)
                reliability = reliability_commands.read_reliability(record, launches["launches"])
                arrival = arrival_commands.read_arrival(record, launches["launches"])
            except solving.AnswerError as error:  # the answer itself is fine
                return Answer(directory, State.FINISHED, **times, record=record, error=str(error))
            return Answer(directory, State.FINISHED, **times, record=record, launches=launches,
                          reliability=reliability, arrival=arrival)
        if pid is not None or record["running"]:
            return Answer(directory, State.RUNNING, **times, record=record)
        return Answer(directory, State.INTERRUPTED, **times, record=record, error=_logged_error(directory))

    def _read_orbit(self, directory: Path) -> OrbitLaunch:
        pid = self._pid(directory)
        begun = _stat(directory / orbit.REQUEST)
        written = _stat(directory / orbit.RESULT) or _stat(directory / orbit.PROGRESS) or begun
        times = {"started": begun.st_mtime if begun else 0.0, "active": written.st_mtime if written else 0.0,
                 "can_stop": pid is not None}
        try:
            found = orbit.read_orbit(directory)
        except (ValueError, OSError) as error:
            return OrbitLaunch(directory, State.DAMAGED, **times, error=str(error))
        # A process that has just begun takes the lock in a moment.
        flying = pid is not None and found["state"] == "stopped" or found["state"] == "flying"
        state = State.RUNNING if flying else State.FINISHED if found["result"] else State.INTERRUPTED
        return OrbitLaunch(directory, state, **times, request=found["request"], result=found["result"],
                           progress=found["progress"],
                           error=_logged_error(directory) if state is State.INTERRUPTED else "")

    def _launches(self, directory: Path) -> dict:
        found = ascent_commands.read_flown_launches(directory)
        for launched in found["launches"]:
            state, folder = launched["ascent"], ascent_commands.ascent_folder(directory, launched["name"])
            working = self._pid(folder) is not None
            if working and state["state"] != "flying":  # it has just begun, and takes the lock in a moment
                state |= {"state": "flying", "record": None}
            state |= {"can_stop": working,
                      "error": _logged_error(folder) if state["state"] in ("none", "stopped") else ""}
        return found

    # ----------------------------------------------------------------------------------------------- processes
    def start(self, folder: Path, config: RunConfig, overrides: dict[str, str] | None = None) -> Path:
        directory = folder.resolve() / config.name
        try:
            directory.mkdir(parents=True)
        except FileExistsError:
            raise RunError(f"{folder} already has {config.name}") from None
        self._launch(directory, config.arguments(directory), overrides)
        return directory

    def solve(self, folder: Path, question: TourQuestion) -> Path:
        """The directory that answers ``question``. Work starts only if it is not finished or under way."""
        directory = folder.resolve() / solving.default_name(question)
        solving.prepare(question, directory)
        if self.read(directory).state is State.INTERRUPTED:
            self._launch(directory, ["solve", "tour", str(directory)])
        return directory

    def launch_to_orbit(self, folder: Path, request: orbit.OrbitRequest) -> Path:
        """The directory of this launch. It is flown only if it was not flown yet and is not being flown."""
        request.check()
        ascent.require_tools()
        directory = folder.resolve() / request.folder_name
        orbit.prepare(request, directory)
        if self.read(directory).state is State.INTERRUPTED:
            self._launch(directory, _orbit_arguments(request, directory))
        return directory

    @staticmethod
    def launch(directory: Path, request: LaunchRequest) -> None:
        """Takes a second or two, so it runs here and not in a process of its own."""
        launching.launch_tour(directory, request)

    @staticmethod
    def compare(directory: Path) -> None:
        launching.compare_tour(directory)

    def assess(self, directory: Path, request: ReliabilityRequest) -> None:
        self._compute("reliability", directory, "--reserve", request.reserve_m_s, "--samples", request.samples,
                      "--seed", request.seed)

    def arrive(self, directory: Path, request: ArrivalRequest) -> None:
        tilt = () if request.inclination_deg is None else ("--inclination", request.inclination_deg)
        self._compute("arrival", directory, "--mass-kg", request.mass_kg, "--thrust", request.thrust_n, "--isp",
                      request.isp_s, *tilt)

    @staticmethod
    def _compute(step: str, directory: Path, *arguments: object) -> None:
        """Some seconds of arithmetic, which would hold up the window from a thread of this process. Exit code 1 is a
        result: it does not work."""
        done = subprocess.run([sys.executable, "-m", "orbitopt", "solve", step, str(directory), *map(str, arguments)],
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
        if done.returncode not in (0, 1) or done.returncode and "Traceback" in done.stderr:
            raise RunError((done.stderr.strip() or "It ended without a message").splitlines()[-1])

    def fly(self, directory: Path, launch: str) -> None:
        """Fly the ascent of the launch with this name. It takes minutes, so it has a process of its own."""
        folder = ascent_commands.ascent_folder(directory, launch)
        launched = next(found for found in launching.read_launches(directory)["launches"] if found["name"] == launch)
        ascent.require_model(launched["request"]["vehicle"])
        ascent.require_tools()
        if self._pid(folder) is not None:
            raise RunError("This ascent is being flown already")
        folder.mkdir(exist_ok=True)
        self._launch(folder, ["solve", "ascent", str(directory), "--launch", launch])

    def stop_flying(self, directory: Path, launch: str) -> None:
        self._stop_all(ascent_commands.ascent_folder(directory, launch))

    def _stop_all(self, folder: Path) -> None:
        """End the search that works on ``folder`` and every simulation of it."""
        pid = self._pid(folder)
        try:
            self._stop(folder)
        except RunError:
            if pid is None:
                raise
        try:
            os.killpg(pid, signal.SIGKILL)  # its session is only its own processes; normally none is left
        except (ProcessLookupError, PermissionError):
            pass

    def resume(self, directory: Path, overrides: dict[str, str] | None = None) -> None:
        run = self.read(directory)
        if run.state is not State.INTERRUPTED:
            raise RunError(f"{directory.name} is not interrupted")
        self._launch(directory, ["solve", "tour", str(directory)] if isinstance(run, Answer)
                     else _orbit_arguments(run.request, directory) if isinstance(run, OrbitLaunch)
                     else ["evolve", "resume", str(directory)], overrides)

    def _launch(self, directory: Path, arguments: list[str], overrides: dict[str, str] | None = None) -> None:
        with (directory / LOG).open("wb") as log:
            child = subprocess.Popen([sys.executable, "-m", "orbitopt", *arguments], stdin=subprocess.DEVNULL,
                                     env={**os.environ, **overrides} if overrides else None,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self._children[directory] = child
        (directory / LAUNCH).write_text(json.dumps({"pid": child.pid}), encoding="utf-8")

    def stop(self, directory: Path) -> None:
        if (directory / orbit.REQUEST).exists():
            self._stop_all(directory)
        else:
            self._stop(directory)

    def _stop(self, directory: Path) -> None:
        """End the process that works on ``directory``. What it finished stays, so the run can be resumed."""
        pid = self._pid(directory)
        if pid is None:
            raise RunError(f"{directory.name} has no process that this app started")
        for number, patience in STOP_PATIENCE:
            try:
                os.kill(pid, number)
            except ProcessLookupError:
                return
            deadline = time.monotonic() + patience
            while time.monotonic() < deadline:
                if self._ended(directory, pid):
                    return
                time.sleep(0.1)
        raise RunError(f"{directory.name} did not stop; its process id is {pid}")

    def _ended(self, directory: Path, pid: int) -> bool:
        """Whether this process is over. Its command line is no sign: Linux clears it while the process still exits."""
        child = self._children.get(directory)
        if child is not None:
            return child.poll() is not None
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True,
                               check=False).stdout.strip()
        return not state or state.startswith("Z")

    def _pid(self, directory: Path) -> int | None:
        """The live process that this app, now or in an earlier session, started for ``directory``."""
        child = self._children.get(directory)
        if child is not None:
            if child.poll() is None:
                return child.pid
            del self._children[directory]  # it has ended, and poll() reaped it
            return None
        try:
            pid = json.loads((directory / LAUNCH).read_text(encoding="utf-8"))["pid"]
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if type(pid) is not int:
            return None
        # The number may belong to another program by now, so its command line must name this run.
        command = subprocess.run(["ps", "-ww", "-o", "command=", "-p", str(pid)], capture_output=True, text=True,
                                 check=False).stdout
        ours = " evolve " in command or " solve " in command
        named = (str(directory),) if directory.suffix != ".ascent" else (str(directory.parents[1]), directory.stem)
        return pid if ours and all(name in command for name in named) else None


def _orbit_arguments(request: orbit.OrbitRequest, directory: Path) -> list[str]:
    payload = [] if request.payload_kg is None else ["--payload-kg", repr(request.payload_kg)]
    return ["solve", "orbit", "--site", request.site, "--vehicle", request.vehicle, "--orbit", request.orbit,
            "--date", request.date, *payload, "-o", str(directory)]


def _stat(path: Path) -> os.stat_result | None:
    try:
        return path.stat()
    except OSError:
        return None


def _logged_error(directory: Path) -> str:
    try:
        lines = (directory / LOG).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return next((line[len("error: "):] for line in reversed(lines) if line.startswith("error: ")), "")


def _detail(run: Run) -> Detail:
    if not run.report:
        return Detail()
    try:
        programs = Database(run.directory).programs
        attempts = tuple(Attempt(program.index, program.fitness) for program in programs)
        lineage = run.report.get("lineage") or []
        if len(lineage) < 2:
            return Detail(attempts)
        parent, best = (programs[step["program"]] for step in lineage[-2:])
    except Exception:  # noqa: BLE001 -- the run was damaged between the two reads; the next one says so
        return Detail()
    diff = difflib.unified_diff(parent.source.splitlines(), best.source.splitlines(),
                                f"program {parent.index}", f"program {best.index}", lineterm="")
    return Detail(attempts, "\n".join(diff))
