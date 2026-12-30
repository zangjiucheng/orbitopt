"""One run on disk: every program tried, in order, and nothing is ever rewritten.

::

    config.json      what the run is: suites, settings, proposer. Written once.
    programs.jsonl   one line per program, in the order tried. Append only.
    retests.jsonl    one line per extra grade of a leading program, on fresh seeds. Append only.
    store/           sources and grades as content-addressed JSON (``ArtifactStore``)
    cassette.jsonl   every model reply (LLM proposer only, see ``calls.py``)
    calls.jsonl      every model call about to be sent (LLM proposer only)
    holdout.json     the final grading on held-out problems. Written once; it closes the run.

Blobs are stored before the line that names them, and a line counts only with its newline. A process killed at any
point therefore leaves complete programs plus at most one torn line, which the next writer cuts off.
"""
from __future__ import annotations

import json
import os
import tempfile
import time
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any

from orbitopt.agent.experiments.store import ArtifactStore

from .coverage import Trace
from .fitness import Grade, Run

FORMAT = "orbitopt.evolve-run/2"
"""Runs of format 1 can still be read. They have no retests, traces or curves, and no run of theirs can go on, because
the present loop would choose differently."""
WAIT_FOR_LOCK_S = 1.0


class RunError(ValueError):
    """The run directory cannot be used as asked."""


class Outcome(str, Enum):
    """What became of one proposal. Only a ``GRADED`` program has a fitness and can be a parent. A ``DUPLICATE`` has the
    source of an earlier program, or gave the same result in every run of the full grade."""

    GRADED = "graded"
    SCREENED_OUT = "screened_out"
    REJECTED = "rejected"
    DUPLICATE = "duplicate"
    UNUSABLE = "unusable"


@dataclass(frozen=True)
class Program:
    """``failure`` is a short code for ``REJECTED`` and ``UNUSABLE``. ``proposal`` is the proposer's own record.
    ``observed`` holds what may differ between two identical runs: times and program output.

    ``screen`` is the part of ``full`` that decided whether the rest was worth running, ``retest`` the runs on fresh
    seeds that a leading program got later. In a run of format 1 the screen had runs of its own. ``finish`` holds the
    runs on the problems that a program only has to finish. They do not count for the fitness.
    """

    index: int
    island: int | None
    parents: tuple[int, ...]
    generation: int
    outcome: Outcome
    proposal: dict
    source: str | None = None
    failure: str = ""
    detail: str = ""
    duplicate_of: int | None = None
    screen: Grade | None = None
    full: Grade | None = None
    trace: Trace | None = None
    retest: Grade | None = None
    finish: Grade | None = None
    observed: dict = field(default_factory=dict, compare=False)

    @property
    def pooled(self) -> Grade | None:
        """Every run that counts for the fitness."""
        return self.full + self.retest if self.full and self.retest else self.full

    @property
    def fitness(self) -> float | None:
        return self.pooled.fitness if self.outcome is Outcome.GRADED else None

    @property
    def scorer_calls(self) -> int:
        grades = filter(None, (self.screen, self.pooled, self.finish))
        runs = {(run.problem, run.seed): run for grade in grades for run in grade.runs}
        return sum(run.scorer_calls for run in runs.values()) + (self.trace.scorer_calls if self.trace else 0)


def read_lines(path: Path) -> list[Any]:
    """The complete lines of a JSON Lines file. A torn last line is not one of them."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return []
    lines = data[:data.rfind(b"\n") + 1].splitlines()
    try:
        return [json.loads(line) for line in lines]
    except ValueError as error:
        raise RunError(f"{path} is damaged: {error}") from None


def drop_torn_line(path: Path) -> None:
    if path.exists():
        with path.open("rb+") as handle:
            handle.truncate(handle.read().rfind(b"\n") + 1)


def append_line(path: Path, record: Any) -> None:
    with path.open("ab") as handle:
        handle.write(json.dumps(record, allow_nan=False).encode() + b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_once(path: Path, value: Any) -> None:
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=1, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


class Database:
    """Reads a run. Inside ``with`` it holds the run's lock and may also write."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        self._store = ArtifactStore(self.directory / "store")
        self._lock = None
        self._load()

    def _load(self) -> None:
        self.config: dict | None = _read_json(self.directory / "config.json")
        self.holdout: dict | None = _read_json(self.directory / "holdout.json")
        # A reader can overtake the writer. Read in this order, every retest finds its program.
        retests = read_lines(self.directory / "retests.jsonl")
        self.programs = [self._program(line) for line in read_lines(self.directory / "programs.jsonl")]
        self.retests: list[dict] = []
        for line in retests:
            self._add_retest(line, self._grade(line["grade"]))

    def __enter__(self) -> Database:
        import fcntl

        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = (self.directory / ".lock").open("w")
        deadline = time.monotonic() + WAIT_FOR_LOCK_S  # ``is_running`` holds the lock for an instant
        while True:
            try:
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() > deadline:
                    self._lock.close()
                    raise RunError(f"{self.directory} is in use by another process") from None
                time.sleep(0.02)
        for name in ("programs.jsonl", "retests.jsonl"):
            drop_torn_line(self.directory / name)
        self._load()
        return self

    def __exit__(self, *exc) -> None:
        self._lock.close()

    def require_current_format(self) -> None:
        if self.config and self.config["format"] != FORMAT:
            raise RunError(f"{self.directory} was made by an older version ({self.config['format']}). It can be "
                           "reported, but not resumed or replayed")

    def claim(self, config: dict) -> None:
        """Make this directory the run that ``config`` describes, or confirm that it already is."""
        config = json.loads(json.dumps({"format": FORMAT, **config}, allow_nan=False))
        if self.config is None:
            _write_once(self.directory / "config.json", config)
            self.config = config
            return
        self.require_current_format()
        if different := sorted(key for key in {*config, *self.config} if config.get(key) != self.config.get(key)):
            raise RunError(f"{self.directory} holds a different run; these differ: {', '.join(different)}")

    def is_running(self) -> bool:
        """Whether a process holds the run's lock now."""
        import fcntl

        try:
            with (self.directory / ".lock").open() as lock:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        except OSError:  # no lock file yet, or one that cannot be read
            return False
        return False

    def _put(self, value: Any) -> str | None:
        return None if value is None else self._store.put(json.dumps(value, allow_nan=False).encode())

    def _put_grade(self, grade: Grade | None) -> str | None:
        return self._put(grade and {"runs": [run.to_dict() for run in grade.runs]})

    def _grade(self, digest: str | None) -> Grade | None:
        return digest and Grade(tuple(map(Run.from_dict, self._store.get_json(digest)["runs"])))

    def append(self, program: Program) -> None:
        append_line(self.directory / "programs.jsonl", {
            "index": program.index, "island": program.island, "parents": list(program.parents),
            "generation": program.generation, "outcome": program.outcome.value, "failure": program.failure,
            "detail": program.detail, "duplicate_of": program.duplicate_of, "proposal": program.proposal,
            "source": self._put(program.source and {"source": program.source}),
            "screen": self._put_grade(program.screen), "full": self._put_grade(program.full),
            "finish": self._put_grade(program.finish), "trace": program.trace and program.trace.to_dict(),
            "observed": program.observed})
        self.programs.append(program)

    def append_retest(self, index: int, grade: Grade, observed: dict) -> None:
        """Pool ``grade`` with what program ``index`` already has."""
        line = {"program": index, "grade": self._put_grade(grade), "observed": observed}
        append_line(self.directory / "retests.jsonl", line)
        self._add_retest(line, grade)

    def _add_retest(self, line: dict, grade: Grade) -> None:
        program = self.programs[line["program"]]
        self.programs[program.index] = replace(program, retest=program.retest + grade if program.retest else grade)
        self.retests.append(line)

    def _program(self, line: dict) -> Program:
        return Program(**{**line, "parents": tuple(line["parents"]), "outcome": Outcome(line["outcome"]),
                          "source": line["source"] and self._store.get_json(line["source"])["source"],
                          "screen": self._grade(line["screen"]), "full": self._grade(line["full"]),
                          "finish": self._grade(line.get("finish")),
                          "trace": Trace.from_dict(line["trace"]) if line.get("trace") else None})

    def close_run(self, stopped_by: str, grades: dict[int, Grade], elapsed_s: float) -> None:
        self.holdout = {"stopped_by": stopped_by, "elapsed_s": elapsed_s, "programs": [
            {"index": index, "runs": [run.to_dict() for run in grade.runs]} for index, grade in grades.items()]}
        _write_once(self.directory / "holdout.json", self.holdout)

    @property
    def holdout_grades(self) -> dict[int, Grade]:
        return {entry["index"]: Grade(tuple(map(Run.from_dict, entry["runs"])))
                for entry in (self.holdout or {"programs": []})["programs"]}
