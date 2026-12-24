"""One run on disk: every program tried, in order, and nothing is ever rewritten.

::

    config.json      what the run is: suites, settings, proposer. Written once.
    programs.jsonl   one line per program, in the order tried. Append only.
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
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from orbitopt.agent.experiments.store import ArtifactStore

from .fitness import Grade, Run

FORMAT = "orbitopt.evolve-run/1"


class RunError(ValueError):
    """The run directory cannot be used as asked."""


class Outcome(str, Enum):
    """What became of one proposal. Only a ``GRADED`` program has a fitness and can be a parent."""

    GRADED = "graded"
    SCREENED_OUT = "screened_out"
    REJECTED = "rejected"
    DUPLICATE = "duplicate"
    UNUSABLE = "unusable"


@dataclass(frozen=True)
class Program:
    """``failure`` is a short code for ``REJECTED`` and ``UNUSABLE``. ``proposal`` is the proposer's own record.
    ``observed`` holds what may differ between two identical runs: times and program output."""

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
    observed: dict = field(default_factory=dict, compare=False)

    @property
    def fitness(self) -> float | None:
        return self.full.fitness if self.full else None

    @property
    def scorer_calls(self) -> int:
        return sum(grade.scorer_calls for grade in (self.screen, self.full) if grade)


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
        self.programs = [self._program(line) for line in read_lines(self.directory / "programs.jsonl")]

    def __enter__(self) -> Database:
        import fcntl

        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = (self.directory / ".lock").open("w")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._lock.close()
            raise RunError(f"{self.directory} is in use by another process") from None
        drop_torn_line(self.directory / "programs.jsonl")
        self._load()
        return self

    def __exit__(self, *exc) -> None:
        self._lock.close()

    def claim(self, config: dict) -> None:
        """Make this directory the run that ``config`` describes, or confirm that it already is."""
        config = json.loads(json.dumps({"format": FORMAT, **config}, allow_nan=False))
        if self.config is None:
            _write_once(self.directory / "config.json", config)
            self.config = config
        elif different := sorted(key for key in {*config, *self.config} if config.get(key) != self.config.get(key)):
            raise RunError(f"{self.directory} holds a different run; these differ: {', '.join(different)}")

    def append(self, program: Program) -> None:
        def put(value):
            return None if value is None else self._store.put(json.dumps(value, allow_nan=False).encode())

        def put_grade(grade):
            return put(grade and {"runs": [run.to_dict() for run in grade.runs]})

        append_line(self.directory / "programs.jsonl", {
            "index": program.index, "island": program.island, "parents": list(program.parents),
            "generation": program.generation, "outcome": program.outcome.value, "failure": program.failure,
            "detail": program.detail, "duplicate_of": program.duplicate_of, "proposal": program.proposal,
            "source": put(program.source and {"source": program.source}), "screen": put_grade(program.screen),
            "full": put_grade(program.full), "observed": program.observed})
        self.programs.append(program)

    def _program(self, line: dict) -> Program:
        def grade(digest):
            return digest and Grade(tuple(map(Run.from_dict, self._store.get_json(digest)["runs"])))

        return Program(**{**line, "parents": tuple(line["parents"]), "outcome": Outcome(line["outcome"]),
                          "source": line["source"] and self._store.get_json(line["source"])["source"],
                          "screen": grade(line["screen"]), "full": grade(line["full"])})

    def close_run(self, stopped_by: str, grades: dict[int, Grade], elapsed_s: float) -> None:
        self.holdout = {"stopped_by": stopped_by, "elapsed_s": elapsed_s, "programs": [
            {"index": index, "runs": [run.to_dict() for run in grade.runs]} for index, grade in grades.items()]}
        _write_once(self.directory / "holdout.json", self.holdout)

    @property
    def holdout_grades(self) -> dict[int, Grade]:
        return {entry["index"]: Grade(tuple(map(Run.from_dict, entry["runs"])))
                for entry in (self.holdout or {"programs": []})["programs"]}
