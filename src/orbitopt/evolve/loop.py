"""The search loop: propose a program, screen it cheaply, grade the promising ones, keep the best, repeat.

``evolve`` is safe to call again on the same directory. It continues an interrupted run from the last complete
program and returns a finished one untouched. Everything random follows from ``Settings.seed`` and the program number,
so the interrupted run ends with the same programs as an uninterrupted one.

Held-out problems stay out of the search by construction: ``_search`` and the proposer never receive them. They are
graded once, after the search has stopped, on the baseline and the best few programs, and that closes the run.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from statistics import median_low

from orbitopt.agent.providers import BudgetExceededError, ReplayMismatchError, ReplayProvider

from .calls import CASSETTE
from .database import Database, Outcome, Program, RunError
from .fitness import Suite, derive_seed, grade
from .islands import Islands, distinct
from .proposer import LLMProposer, MutationProposer, Proposer, feedback
from .sandbox import Limits

BASELINE = Path(__file__).with_name("_baseline.py")
SCREEN, FULL, HOLDOUT = "screen", "full", "holdout"


class Stop(str, Enum):
    """Why a search ended."""

    PROGRAMS = "programs"
    SCORER_CALLS = "scorer_calls"
    WALL_TIME = "wall_time"
    LLM_CALLS = "llm_calls"
    LLM_TOKENS = "llm_tokens"


@dataclass(frozen=True)
class Caps:
    """Hard limits for a whole run, held-out grading included.

    No work starts that could pass one: the worst case of the next program and of the held-out grading must still fit.
    There are two gaps. One model call can overrun ``wall_s``, by at most the provider's own timeouts, because its
    length is not known beforehand. And a crash loses the count of time and scorer calls for the one program it
    interrupted; model calls stay counted.
    """

    programs: int
    scorer_calls: int
    wall_s: float
    llm_calls: int = 0
    llm_tokens: int = 0


@dataclass(frozen=True)
class Settings:
    """``runs`` seeds per problem for the full grade and for the held-out one. The screen is one run per problem with
    ``screen_share`` of the evaluation budget."""

    caps: Caps
    seed: int = 0
    runs: int = 3
    screen_share: float = 0.1
    finalists: int = 3
    islands: Islands = field(default_factory=Islands)
    limits: Limits = field(default_factory=Limits)

    def __post_init__(self):
        if self.runs < 1 or self.finalists < 1 or not 0 < self.screen_share <= 1:
            raise ValueError("runs and finalists must be positive and screen_share in (0, 1]")

    @classmethod
    def from_dict(cls, data: dict) -> Settings:
        return cls(**{**data, "caps": Caps(**data["caps"]), "islands": Islands(**data["islands"]),
                      "limits": Limits(**data["limits"])})

    def seeds(self, stage: str, suite: Suite) -> dict[str, list[int]]:
        """The same for every program of the run, and different between stages."""
        count = 1 if stage == SCREEN else self.runs
        return {problem.id: [derive_seed(self.seed, stage, problem.id, k) for k in range(count)]
                for problem in suite.problems}


def evolve(directory: str | Path, train: Suite, holdout: Suite, proposer: Proposer, baseline: str,
           settings: Settings, launched_with: dict | None = None) -> Database:
    """Run the search in ``directory``, or continue it, and grade the final programs on ``holdout``.

    ``launched_with`` is the caller's own JSON record of how to build the arguments again; it is kept in the config.
    """
    return _run(directory, train, holdout, proposer, baseline, settings, launched_with, None)


def replay(source: str | Path, directory: str | Path, train: Suite, holdout: Suite) -> list[str]:
    """Repeat the finished run ``source`` in the new ``directory`` without any model call: replies come from its
    cassette. Returns what differs, which is nothing when the run was reproduced."""
    original = Database(source)
    if original.holdout is None:
        raise RunError(f"{source} is not a finished run")
    if [train.describe(), holdout.describe()] != [original.config["train"], original.config["holdout"]]:
        raise RunError(f"{source} was made with other suites")
    made_by = original.config["proposer"]
    if made_by["by"] == "llm":
        proposer = LLMProposer(ReplayProvider(original.directory / CASSETTE), made_by["temperature"],
                               made_by["reply_tokens"])
    else:
        proposer = MutationProposer()
    if (Path(directory) / "config.json").exists():
        raise RunError(f"{directory} already holds a run")
    try:
        repeated = _run(directory, train, holdout, proposer, original.programs[0].source,
                        Settings.from_dict(original.config["settings"]), original.config["launched_with"], original)
    except ReplayMismatchError:
        return [f"program {len(Database(directory).programs)}, whose prompt is not in the recording"]
    differences = [f"program {ours.index}" for ours, theirs in zip(repeated.programs, original.programs)
                   if ours != theirs]
    if repeated.holdout_grades != original.holdout_grades:
        differences.append("held-out grades")
    return differences


def _run(directory, train: Suite, holdout: Suite, proposer: Proposer, baseline: str, settings: Settings,
         launched_with: dict | None, original: Database | None) -> Database:
    shared = {p.id for p in train.problems} & {p.id for p in holdout.problems}
    if shared:
        raise ValueError(f"held-out problems must not be training problems: {sorted(shared)}")
    with Database(directory) as database:
        if original is None and database.config and database.config["replay_of"]:
            raise RunError(f"{directory} is a replay; start it again in a new directory")
        database.claim({"train": train.describe(), "holdout": holdout.describe(), "settings": asdict(settings),
                        "proposer": proposer.describe(), "baseline": baseline,
                        "launched_with": launched_with, "replay_of": original and str(original.directory)})
        if database.holdout is None:
            search = _Search(database, train, proposer, settings,
                             reserved_calls=holdout.scorer_calls(settings.runs) * (settings.finalists + 1),
                             reserved_runs=len(holdout.problems) * settings.runs * (settings.finalists + 1))
            if original is None:
                stopped_by = search.run().value
            else:
                search.repeat(len(original.programs))
                stopped_by = original.holdout["stopped_by"]
            started, seeds = time.monotonic(), settings.seeds(HOLDOUT, holdout)
            others = [program for program in distinct(database.programs) if program.index]
            finalists = database.programs[0], *others[:settings.finalists]
            grades = {program.index: grade(program.source, holdout, seeds, settings.limits)[0] for program in finalists}
            database.close_run(stopped_by, grades, time.monotonic() - started)
    return database


class _Search:
    def __init__(self, database: Database, train: Suite, proposer: Proposer, settings: Settings,
                 reserved_calls: int, reserved_runs: int):
        self.database, self.train, self.proposer, self.settings = database, train, proposer, settings
        self._cheap = train.with_budget_share(settings.screen_share)
        self._calls_ahead = reserved_calls + self._cheap.scorer_calls(1) + train.scorer_calls(settings.runs)
        runs_ahead = reserved_runs + len(train.problems) * (1 + settings.runs)
        self._seconds_ahead = runs_ahead * settings.limits.wall_s
        self._earlier_s = sum(program.observed["elapsed_s"] for program in database.programs)
        self._started = time.monotonic()
        caps = settings.caps
        proposer.start(database.directory, caps.llm_calls, caps.llm_tokens)

    def run(self) -> Stop:
        programs, caps = self.database.programs, self.settings.caps
        if not programs:
            if self._out_of_room():
                raise ValueError(f"the caps leave no room for the baseline and the held-out grading, which can take "
                                 f"{self._calls_ahead} scorer calls and {self._seconds_ahead:g} s")
            self._baseline()
        while True:
            if len(programs) > caps.programs:
                return Stop.PROGRAMS
            if stop := self._out_of_room():
                return stop
            try:
                program = self._next()
            except BudgetExceededError as error:
                return Stop.LLM_CALLS if error.kind == "calls" else Stop.LLM_TOKENS
            if isinstance(program, Stop):
                return program
            self.database.append(program)

    def repeat(self, count: int) -> None:
        """Make ``count`` programs, whatever the caps say: the original run already kept to them."""
        self._baseline()
        while len(self.database.programs) < count:
            self.database.append(self._next(check_room=False))

    def _out_of_room(self) -> Stop | None:
        caps = self.settings.caps
        if sum(program.scorer_calls for program in self.database.programs) + self._calls_ahead > caps.scorer_calls:
            return Stop.SCORER_CALLS
        elapsed = self._earlier_s + time.monotonic() - self._started
        return Stop.WALL_TIME if elapsed + self._seconds_ahead > caps.wall_s else None

    def _baseline(self) -> None:
        source = self.database.config["baseline"]
        place = {"index": 0, "island": None, "parents": (), "generation": 0, "proposal": {"by": "baseline"}}
        program = self._judge(source, place, time.monotonic())
        if program.fitness is None:
            raise ValueError(f"the baseline program does not run: {program.failure} ({program.detail})")
        self.database.append(program)

    def _next(self, check_room: bool = True) -> Program | Stop:
        started, programs, settings = time.monotonic(), self.database.programs, self.settings
        index = len(programs)
        parent = settings.islands.parent(programs, derive_seed(settings.seed, "parent", index))
        proposal = self.proposer.propose(parent.source, feedback(parent.full, self.train), settings.limits,
                                         derive_seed(settings.seed, "propose", index))
        # A slow model call may have used the time. Its reply stays on the cassette, ungraded.
        if check_room and (stop := self._out_of_room()):
            return stop
        place = {"index": index, "island": settings.islands.turn(index), "parents": (parent.index,),
                 "generation": parent.generation + 1, "proposal": proposal.record}
        if proposal.source is None:
            return Program(**place, outcome=Outcome.UNUSABLE, failure=proposal.failure,
                           observed={"elapsed_s": time.monotonic() - started, "log": ""})
        return self._judge(proposal.source, place, started)

    def _judge(self, source: str, place: dict, started: float) -> Program:
        settings = self.settings

        def program(outcome: Outcome, log: str = "", **results) -> Program:
            return Program(**place, outcome=outcome, source=source, **results,
                           observed={"elapsed_s": time.monotonic() - started, "log": log})

        for earlier in self.database.programs:
            if earlier.source == source:
                return program(Outcome.DUPLICATE, duplicate_of=earlier.index)
        screen, log = grade(source, self._cheap, settings.seeds(SCREEN, self.train), settings.limits,
                            stop_at_rejection=True)
        if screen.rejection:
            return program(Outcome.REJECTED, log, screen=screen, failure=screen.rejection.reason,
                           detail=screen.rejection.detail)
        if not self._promising(screen.fitness):
            return program(Outcome.SCREENED_OUT, screen=screen)
        full, log = grade(source, self.train, settings.seeds(FULL, self.train), settings.limits)
        return program(Outcome.GRADED, log, screen=screen, full=full)

    def _promising(self, fitness: float) -> bool:
        """At least as good on the screen as the median program that got through it."""
        earlier = [program.screen.fitness for program in self.database.programs
                   if program.screen and not program.screen.rejection]
        return not earlier or fitness >= median_low(earlier)
