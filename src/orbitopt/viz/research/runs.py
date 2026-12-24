"""Evolution runs in a folder: what each one says, and the process that works on it. No Qt here.

A run started here is ``python -m orbitopt evolve run`` in a session of its own, so it goes on when the window closes.
Two files in its directory belong to this module: ``launch.json`` with the process id and ``launch.log`` with what the
process printed. Everything else is read through ``orbitopt.evolve`` and never written.
"""
from __future__ import annotations

import difflib
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from orbitopt.evolve.commands import report as read_report
from orbitopt.evolve.database import FORMAT, Database, RunError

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


@dataclass(frozen=True)
class Detail:
    """What only the selected run needs, read from its programs."""

    attempts: tuple[Attempt, ...] = ()
    diff: str = ""


@dataclass(frozen=True)
class Snapshot:
    folder: Path
    runs: tuple[Run, ...]
    selected: Run | None
    detail: Detail


class Runs:
    """Reads runs and controls their processes. One thread at a time may use it."""

    def __init__(self) -> None:
        self._finished: dict[Path, tuple[tuple, Run]] = {}
        self._children: dict[Path, subprocess.Popen] = {}

    # ------------------------------------------------------------------------------------------------- reading
    def snapshot(self, folder: Path, selected: Path | None) -> Snapshot:
        runs = sorted(map(self.read, _run_directories(folder)), key=lambda run: run.started, reverse=True)
        chosen = next((run for run in runs if run.directory == selected), None)
        return Snapshot(folder, tuple(runs), chosen, _detail(chosen) if chosen else Detail())

    def read(self, directory: Path) -> Run:
        files = tuple((stat.st_mtime_ns, stat.st_size) if (stat := _stat(directory / name)) else None
                      for name in ("config.json", "programs.jsonl", "holdout.json"))
        known = self._finished.get(directory)
        if known and known[0] == files:
            return known[1]
        run = self._read(directory)
        if run.state is State.FINISHED:  # a finished run is never written again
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
        running = pid is not None or report.get("running")
        if running is None:  # a report without that key
            running = _locked(directory)
        return Run(directory, State.RUNNING if running else State.INTERRUPTED, **times, report=report,
                   error="" if running else _logged_error(directory))

    # ----------------------------------------------------------------------------------------------- processes
    def start(self, folder: Path, config: RunConfig) -> Path:
        directory = folder.resolve() / config.name
        try:
            directory.mkdir(parents=True)
        except FileExistsError:
            raise RunError(f"{folder} already has {config.name}") from None
        self._launch(directory, config.arguments(directory))
        return directory

    def resume(self, directory: Path) -> None:
        if self.read(directory).state is not State.INTERRUPTED:
            raise RunError(f"{directory.name} is not an interrupted run")
        self._launch(directory, ["evolve", "resume", str(directory)])

    def _launch(self, directory: Path, arguments: list[str]) -> None:
        with (directory / LOG).open("wb") as log:
            child = subprocess.Popen([sys.executable, "-m", "orbitopt", *arguments], stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        self._children[directory] = child
        (directory / LAUNCH).write_text(json.dumps({"pid": child.pid}), encoding="utf-8")

    def stop(self, directory: Path) -> None:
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
                if self._pid(directory) is None:
                    return
                time.sleep(0.1)
        raise RunError(f"{directory.name} did not stop; its process id is {pid}")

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
        return pid if " evolve " in command and str(directory) in command else None


def _stat(path: Path) -> os.stat_result | None:
    try:
        return path.stat()
    except OSError:
        return None


def _run_directories(folder: Path) -> list[Path]:
    """Directories in ``folder`` that hold an evolution run, damaged ones included, and no other kind of run."""
    def holds_one(directory: Path) -> bool:
        if (directory / LAUNCH).exists() or (directory / "programs.jsonl").exists():
            return True
        try:
            return FORMAT.encode() in (directory / "config.json").read_bytes()
        except OSError:
            return False

    try:
        return [entry for entry in folder.resolve().iterdir() if entry.is_dir() and holds_one(entry)]
    except OSError:
        return []


def _locked(directory: Path) -> bool:
    """Whether a process holds the run's lock. It is asked for a shared lock, which is dropped at once."""
    import fcntl

    try:
        with (directory / ".lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return False
    return False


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
