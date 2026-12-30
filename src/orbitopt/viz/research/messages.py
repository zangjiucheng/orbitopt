"""What happened to the work on the Research page, as one list of messages. No widgets here.

Nothing writes these messages down. Everything on disk has a few facts, such as its state or the result of one step,
and a message is a fact that is new since the last look. So work that finished while the window was closed still shows.
"""
from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from orbitopt.records import Record
from orbitopt.solve import launch_commands as launching
from orbitopt.solve.arrival_commands import ARRIVAL as ARRIVAL_FILE
from orbitopt.solve.ascent_commands import ASCENT as ASCENT_FILE
from orbitopt.solve.ascent_commands import ascent_folder
from orbitopt.solve.reliability_commands import RELIABILITY as RELIABILITY_FILE

from .detail import score, verdict
from .mission import ARRIVAL, ASCENT, LAUNCH, RELIABILITY, ascent_of, mission_steps
from .runs import Answer, Entry, OrbitLaunch, Run, State

HISTORY_S = 86_400
"""Work that the page sees for the first time is reported when it is younger than this."""
MOST_MESSAGES = 300


class Level(Enum):
    INFO = "info"
    DONE = "done"
    PROBLEM = "problem"


@dataclass(frozen=True)
class Message:
    time: float
    level: Level
    text: str
    work: str = ""
    directory: Path | None = None
    step: str | None = None
    """The step of a mission that it is about, or None for the work as a whole."""


@dataclass(frozen=True)
class Fact:
    subject: str
    """What it is about. A later fact about the same subject replaces this one."""
    level: Level
    text: str
    time: float
    step: str | None = None
    version: object = None
    """Tells two results apart that read the same."""


class Log:
    """One thread at a time may use it."""

    def __init__(self) -> None:
        self._messages: list[Message] = []
        self._known: dict[Path, dict[str, tuple]] = {}

    def update(self, entries: Sequence[Entry]) -> tuple[Message, ...]:
        """Report what is new, and return the messages about ``entries`` with the newest first."""
        now = time.time()
        for entry in entries:
            if isinstance(entry, Record):
                continue
            first = entry.directory not in self._known
            known = self._known.setdefault(entry.directory, {})
            for fact in _readable_facts(entry):
                said = fact.level, fact.text, fact.version
                if known.get(fact.subject) == said:
                    continue
                known[fact.subject] = said
                if not first or now - fact.time < HISTORY_S:
                    self._add(Message(fact.time if first else now, fact.level, fact.text, entry.name,
                                      entry.directory, fact.step))
        shown = {None, *(entry.directory for entry in entries)}
        return tuple(message for message in reversed(self._messages) if message.directory in shown)

    def problem(self, text: str, entry: Entry | None = None) -> None:
        """Report an action that could not be done."""
        self._add(Message(time.time(), Level.PROBLEM, text, *((entry.name, entry.directory) if entry else ())))

    def _add(self, message: Message) -> None:
        self._messages.append(message)
        self._messages.sort(key=lambda message: message.time)
        del self._messages[:-MOST_MESSAGES]


def _readable_facts(entry: Run | Answer | OrbitLaunch) -> list[Fact]:
    try:
        return list(_facts(entry))
    except (KeyError, TypeError, ValueError, AttributeError) as error:  # a result file without all its parts
        return [Fact("state", Level.PROBLEM, f"Its files cannot be read. {type(error).__name__}: {error}",
                     entry.active)]


def _facts(entry: Run | Answer | OrbitLaunch) -> Iterator[Fact]:
    when = entry.started if entry.state is State.RUNNING else entry.active
    yield Fact("state", *_state(entry), when)
    if isinstance(entry, Run) and entry.state is State.RUNNING and entry.best.get("program"):  # 0 is the baseline
        yield Fact("best", Level.INFO, f"New best program, #{entry.best['program']}. It scores "
                                       f"{score(entry.best.get('training'))} in training.", entry.active)
    elif isinstance(entry, Answer) and entry.state is State.FINISHED and entry.route:
        yield from _steps(entry)


def _state(entry: Run | Answer | OrbitLaunch) -> tuple[Level, str]:
    if entry.state is State.RUNNING:
        return Level.INFO, "Started."
    if entry.state is State.DAMAGED:
        return Level.PROBLEM, f"Its files cannot be read. {entry.error}".strip()
    if entry.state is State.NOT_STARTED:
        return Level.PROBLEM, f"Ended before its first program. {entry.error or 'See launch.log in its directory.'}"
    if entry.state is State.INTERRUPTED:
        return (Level.PROBLEM, f"Stopped by an error. {entry.error}") if entry.error else (
            Level.INFO, "Stopped before it was finished.")
    if isinstance(entry, Run):
        return Level.DONE, f"Finished. {verdict(entry)[1]}"
    if isinstance(entry, Answer):
        return (Level.DONE, f"Route found, {entry.route['total_dv_m_s']:,.0f} m/s.") if entry.route else (
            Level.PROBLEM, "Finished without a route.")
    if entry.result["works"]:
        return Level.DONE, f"Reached the orbit with {entry.result['payload_kg']:,.0f} kg."
    return Level.PROBLEM, " ".join(["This launch does not work.", *entry.result["problems"]])


def _steps(answer: Answer) -> Iterator[Fact]:
    """The steps after the route that something was done for."""
    launches = answer.launches["launches"]
    now = launches[0] if launches else None
    folder = ascent_folder(answer.directory, now["name"]) if now else None
    results = {
        LAUNCH: (now, answer.directory / launching.FOLDER / f"{now['name']}.json" if now else None),
        ASCENT: (now and ascent_of(now)["record"], folder and folder / ASCENT_FILE),
        RELIABILITY: (answer.reliability["record"], answer.directory / RELIABILITY_FILE),
        ARRIVAL: (answer.arrival["record"], answer.directory / ARRIVAL_FILE)}
    for step in mission_steps(answer.record, launches, answer.reliability, answer.arrival):
        record, path = results.get(step.name, (None, None))
        if record is None:
            continue
        why = record.get("problems") if step.problem else None
        yield Fact(step.name, Level.PROBLEM if step.problem else Level.DONE,
                   f"{step.name}: {'. '.join([step.state, *(why or ())])}.", _modified(path, answer.active), step.name,
                   (now and now["name"], repr(record.get("request"))))
    if now is None:
        return
    ascent = ascent_of(now)
    if ascent["state"] == "flying":
        started = (ascent["progress"] or {}).get("started") or _modified(folder, answer.active)
        yield Fact(ASCENT, Level.INFO, f"{ASCENT}: started.", started, ASCENT, now["name"])
    elif ascent["state"] == "stopped":
        error = ascent.get("error")
        yield Fact(ASCENT, Level.PROBLEM if error else Level.INFO,
                   f"{ASCENT}: stopped by an error. {error}" if error else f"{ASCENT}: stopped before it had a result.",
                   _modified(folder, answer.active), ASCENT, now["name"])


def _modified(path: Path, otherwise: float) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return otherwise
