"""The search loop: propose a program, grade it as far as it looks promising, test the leader again, repeat.

``evolve`` is safe to call again on the same directory. It continues an interrupted run from the last complete
program and returns a finished one untouched. Everything random follows from ``Settings.seed`` and the program number,
so the interrupted run ends with the same programs as an uninterrupted one.

A program first gets ``Settings.screen_runs`` seeds per problem with the full evaluation budget. It is dropped there
when that part of its score is behind most earlier programs, and otherwise gets the rest of its ``runs``. There is no
screen with a smaller budget. On 51 programs of a real run, each graded on 120 seeds, the rank correlation with that
grade was -0.1 to -0.3 for runs at 10% of the budget, however many seeds they had, and 0.7 for 3 full runs: a program
that explores longer is behind early and ahead at the end.

A program that passes the screen must then finish on the suite's ``must_finish`` problems, or it is rejected. In the
first long run with a model, the winner never ended on most searches of a tour with two variables, because it did not
count repeated points. The training problems could not show that: there it used as much time as any other program.

The best program of a run is partly the luckiest one. So whoever leads is tested on fresh seeds until it has had
``Settings.retests`` more grades or has lost the lead, and the pooled score counts from then on.

Held-out problems stay out of the search by construction: ``_search`` and the proposer never receive them. They are
graded once, after the search has stopped, on the baseline and the best few programs, and that closes the run.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from random import Random
from typing import Callable, Iterable

from orbitopt.agent.providers import BudgetExceededError, ReplayMismatchError, ReplayProvider

from . import brief
from .calls import CASSETTE
from .database import Database, Outcome, Program, RunError
from .fitness import Grade, Suite, derive_seed, grade, trace
from .islands import Islands, kinds, ranked
from .proposer import LLMProposer, MutationProposer, Proposer, Task
from .sandbox import Limits
from .workers import Workers

BASELINE = Path(__file__).with_name("_baseline.py")
FULL, FINISH, RETEST, HOLDOUT = "full", "finish", "retest", "holdout"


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
    There are three gaps. One model call can overrun ``wall_s``, by at most the provider's own timeouts, because its
    length is not known beforehand. And a crash loses the count of time and scorer calls for the one program it
    interrupted; model calls stay counted. A run that meets a time limit beside other runs is repeated alone, and the
    scorer calls of its first attempt are only known afterwards.
    """

    programs: int
    scorer_calls: int
    wall_s: float
    llm_calls: int = 0
    llm_tokens: int = 0


@dataclass(frozen=True)
class Settings:
    """``runs`` seeds per problem for the full grade, for each retest and for the held-out grade.

    ``screen_runs`` of the full grade's seeds are run first, and the rest only for a program that is at least as good
    on them as the ``screen_quantile`` of the earlier programs. ``fresh_share`` of the proposals start from scratch
    instead of from a parent, if the proposer can do that.
    """

    caps: Caps
    seed: int = 0
    runs: int = 3
    screen_runs: int = 3
    screen_quantile: float = 0.5
    retests: int = 2
    fresh_share: float = 0.25
    finalists: int = 3
    islands: Islands = field(default_factory=Islands)
    limits: Limits = field(default_factory=Limits)

    def __post_init__(self):
        if min(self.runs, self.finalists, self.screen_runs) < 1 or self.retests < 0:
            raise ValueError("runs, screen_runs and finalists must be positive and retests not negative")
        if not (0 <= self.screen_quantile <= 1 and 0 <= self.fresh_share <= 1):
            raise ValueError("screen_quantile and fresh_share must be in [0, 1]")

    @classmethod
    def from_dict(cls, data: dict) -> Settings:
        return cls(**{**data, "caps": Caps(**data["caps"]), "islands": Islands(**data["islands"]),
                      "limits": Limits(**data["limits"])})

    def seeds(self, stage: str, suite: Suite, batch: int = 0) -> dict[str, list[int]]:
        """``runs`` seeds per problem. The same for every program of the run, and different between stages and batches.
        """
        return {problem.id: [derive_seed(self.seed, stage, problem.id, k)
                             for k in range(batch * self.runs, (batch + 1) * self.runs)] for problem in suite.problems}


def room_needed(train: Suite, holdout: Suite, settings: Settings) -> tuple[int, float]:
    """Scorer calls and seconds that must be free under the caps before a program starts: the worst case of a full
    grade, the finish check, a traced run, one retest, and the held-out grading of the baseline and the finalists."""
    most_runs, graded_at_the_end = 2 * settings.runs + 1, settings.finalists + 1
    sandboxed_runs = (len(train.problems) * most_runs + len(train.must_finish) * settings.runs
                      + len(holdout.problems) * settings.runs * graded_at_the_end)
    scorer_calls = train.scorer_calls(most_runs) + holdout.scorer_calls(settings.runs) * graded_at_the_end
    return scorer_calls + train.finish_calls(settings.runs), sandboxed_runs * settings.limits.wall_s


def evolve(directory: str | Path, train: Suite, holdout: Suite, proposer: Proposer, baseline: str,
           settings: Settings, launched_with: dict | None = None, workers: int = 1) -> Database:
    """Run the search in ``directory``, or continue it, and grade the final programs on ``holdout``.

    ``launched_with`` is the caller's own JSON record of how to build the arguments again; it is kept in the config.
    ``workers`` is the number of runs graded at a time. It changes how long the search takes and nothing else, so it may
    differ when a run is resumed. With more than one, the problems must be picklable.
    """
    return _run(directory, train, holdout, proposer, baseline, settings, launched_with, None, workers)


def replay(source: str | Path, directory: str | Path, train: Suite, holdout: Suite, workers: int = 1) -> list[str]:
    """Repeat the finished run ``source`` in the new ``directory`` without any model call: replies come from its
    cassette. Returns what differs, which is nothing when the run was reproduced."""
    original = Database(source)
    original.require_current_format()
    if original.holdout is None:
        raise RunError(f"{source} is not a finished run")
    require_same_suites(original, train, holdout)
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
                        Settings.from_dict(original.config["settings"]), original.config["launched_with"], original,
                        workers)
    except ReplayMismatchError:
        return [f"program {len(Database(directory).programs)}, whose prompt is not in the recording"]
    differences = [f"program {ours.index}" for ours, theirs in zip(repeated.programs, original.programs)
                   if ours != theirs]
    if repeated.holdout_grades != original.holdout_grades:
        differences.append("held-out grades")
    return differences


def require_same_suites(database: Database, train: Suite, holdout: Suite) -> None:
    """A suite keeps its name when its problems change, so an older run can carry the name with other problems."""
    if [train.describe(), holdout.describe()] != [database.config["train"], database.config["holdout"]]:
        raise RunError(f"{database.directory} was made with other suites: the problems have changed since. It can be "
                       "reported, but not resumed or replayed")


def _run(directory, train: Suite, holdout: Suite, proposer: Proposer, baseline: str, settings: Settings,
         launched_with: dict | None, original: Database | None, worker_count: int) -> Database:
    shared = {p.id for p in train.problems} & {p.id for p in holdout.problems}
    if shared:
        raise ValueError(f"held-out problems must not be training problems: {sorted(shared)}")
    with Workers(worker_count) as workers, Database(directory) as database:
        if original is None and database.config and database.config["replay_of"]:
            raise RunError(f"{directory} is a replay; start it again in a new directory")
        database.claim({"train": train.describe(), "holdout": holdout.describe(), "settings": asdict(settings),
                        "proposer": proposer.describe(), "baseline": baseline,
                        "launched_with": launched_with, "replay_of": original and str(original.directory)})
        if database.holdout is None:
            search = _Search(database, train, proposer, settings, workers, room_needed(train, holdout, settings))
            if original is None:
                stopped_by = search.run().value
            else:
                search.repeat(len(original.programs), len(original.retests))
                stopped_by = original.holdout["stopped_by"]
            started, seeds = time.monotonic(), settings.seeds(HOLDOUT, holdout)
            others = [program for program in kinds(database.programs) if program.index]
            finalists = database.programs[0], *others[:settings.finalists]
            grades = {program.index: grade(program.source, holdout, seeds, settings.limits, workers.run_all)[0]
                      for program in finalists}
            database.close_run(stopped_by, grades, time.monotonic() - started)
    return database


class _Search:
    def __init__(self, database: Database, train: Suite, proposer: Proposer, settings: Settings, workers: Workers,
                 room_needed: tuple[int, float]):
        self.database, self.train, self.proposer, self.settings = database, train, proposer, settings
        self.workers = workers
        self._calls_ahead, self._seconds_ahead = room_needed
        self._earlier_s = sum(record["elapsed_s"] for record in self._observed())
        self._started = time.monotonic()
        self._retests_allowed: int | None = None
        caps = settings.caps
        proposer.start(database.directory, caps.llm_calls, caps.llm_tokens)

    def _observed(self) -> list[dict]:
        return [program.observed for program in self.database.programs] + [
            line["observed"] for line in self.database.retests]

    def run(self) -> Stop:
        if not self.database.programs:
            if self._out_of_room():
                raise ValueError(f"the caps leave no room for the baseline and the held-out grading, which can take "
                                 f"{self._calls_ahead} scorer calls and {self._seconds_ahead:g} s")
            self._baseline()
        stop = self._search()
        self._retest_finalists()
        return stop

    def _search(self) -> Stop:
        programs = self.database.programs
        while True:
            if stop := self._retest(lambda: ranked(programs)[:1]):
                return stop
            if len(programs) > self.settings.caps.programs:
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

    def repeat(self, programs: int, retests: int) -> None:
        """Make as many programs and retests, whatever the caps say: the original run already kept to them."""
        self._retests_allowed = retests
        self._baseline()
        while True:
            self._retest(lambda: ranked(self.database.programs)[:1])
            if len(self.database.programs) >= programs:
                break
            self.database.append(self._next(check_room=False))
        self._retest_finalists()

    def _out_of_room(self) -> Stop | None:
        caps = self.settings.caps
        calls = sum(program.scorer_calls for program in self.database.programs) + sum(
            record.get("repeated_scorer_calls", 0) for record in self._observed())
        if calls + self._calls_ahead > caps.scorer_calls:
            return Stop.SCORER_CALLS
        elapsed = self._earlier_s + time.monotonic() - self._started
        return Stop.WALL_TIME if elapsed + self._seconds_ahead > caps.wall_s else None

    def _spent(self, started: float, repeated_before: int, **more) -> dict:
        repeated = self.workers.repeated_scorer_calls - repeated_before
        return {"elapsed_s": time.monotonic() - started, **more,
                **({"repeated_scorer_calls": repeated} if repeated else {})}

    def _retest(self, leaders: Callable[[], Iterable[Program]]) -> Stop | None:
        """Give each of the ``leaders`` its retests. A retest can change who leads, so they are asked for each time."""
        settings, one_retest = self.settings, self.settings.runs * len(self.train.problems)
        while True:
            for program in leaders():
                done = len(program.retest.runs) // one_retest if program.retest else 0
                if done < settings.retests:
                    break
            else:
                return None
            if self._retests_allowed is not None:
                if len(self.database.retests) >= self._retests_allowed:
                    return None
            elif stop := self._out_of_room():
                return stop
            started, repeated = time.monotonic(), self.workers.repeated_scorer_calls
            result, _ = grade(program.source, self.train, settings.seeds(RETEST, self.train, done), settings.limits,
                              self.workers.run_all)
            self.database.append_retest(program.index, result, self._spent(started, repeated))

    def _retest_finalists(self) -> None:
        """The held-out grading compares these with each other, so they all get their retests while there is room."""
        def finalists() -> list[Program]:
            programs = self.database.programs
            others = [program for program in kinds(programs) if program.index]
            return [*others[:self.settings.finalists], programs[0]]

        self._retest(finalists)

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
        dice = Random(derive_seed(settings.seed, "task", index))
        if index > 1 and self.proposer.can_start_fresh and dice.random() < settings.fresh_share:
            parent, task = None, Task(None, brief.fresh(programs, self.train))
        else:
            parent = settings.islands.parent(programs, derive_seed(settings.seed, "parent", index))
            task = Task(parent.source, brief.edit(parent, programs, self.train))
        proposal = self.proposer.propose(task, settings.limits, derive_seed(settings.seed, "propose", index))
        # A slow model call may have used the time. Its reply stays on the cassette, ungraded.
        if check_room and (stop := self._out_of_room()):
            return stop
        place = {"index": index, "island": settings.islands.turn(index), "parents": (parent.index,) if parent else (),
                 "generation": parent.generation + 1 if parent else 0,
                 "proposal": {**proposal.record, "task": "edit" if parent else "fresh"}}
        if proposal.source is None:
            return Program(**place, outcome=Outcome.UNUSABLE, failure=proposal.failure,
                           observed={"elapsed_s": time.monotonic() - started, "log": ""})
        return self._judge(proposal.source, place, started)

    def _judge(self, source: str, place: dict, started: float) -> Program:
        settings, train, repeated = self.settings, self.train, self.workers.repeated_scorer_calls

        def program(outcome: Outcome, log: str = "", **results) -> Program:
            return Program(**place, outcome=outcome, source=source, **results,
                           observed=self._spent(started, repeated, log=log))

        for earlier in self.database.programs:
            if earlier.source == source:
                return program(Outcome.DUPLICATE, duplicate_of=earlier.index)
        seeds = settings.seeds(FULL, train)
        # Most broken programs fail every run. One run on the first problem finds them out.
        done = {id_: int(id_ == train.problems[0].id) for id_ in seeds}
        first, log = grade(source, train, {id_: values[:done[id_]] for id_, values in seeds.items()}, settings.limits)
        if first.rejection:
            return program(Outcome.REJECTED, log, screen=first, failure=first.rejection.reason,
                           detail=first.rejection.detail)
        more, log = grade(source, train, {id_: values[done[id_]:settings.screen_runs] for id_, values in seeds.items()},
                          settings.limits, self.workers.run_all)
        screen = first + more
        if place["index"] and not self._promising(screen):
            if failed := screen.rejection:
                return program(Outcome.REJECTED, log, screen=screen, failure=failed.reason, detail=failed.detail)
            return program(Outcome.SCREENED_OUT, screen=screen)
        finish = None
        if check := train.finish_check:
            finish, log = grade(source, check, settings.seeds(FINISH, check), settings.limits, self.workers.run_all)
            if failed := finish.rejection:
                size = brief.size(next(problem for problem in check.problems if problem.id == failed.problem))
                return program(Outcome.REJECTED, log, screen=screen, finish=finish, failure=failed.reason,
                               detail=f"{failed.detail}, on a small problem ({size})")
        rest, late_log = grade(source, train, {id_: values[settings.screen_runs:] for id_, values in seeds.items()},
                               settings.limits, self.workers.run_all)
        full = screen + rest
        for earlier in self.database.programs:
            if earlier.full == full:
                return program(Outcome.DUPLICATE, screen=screen, full=full, duplicate_of=earlier.index, finish=finish)
        ran = trace(source, train, {id_: values[:1] for id_, values in seeds.items()}, settings.limits,
                    self.workers.run_all)
        return program(Outcome.GRADED, log or late_log, screen=screen, full=full, finish=finish, trace=ran)

    def _promising(self, screen: Grade) -> bool:
        """Whether earlier programs were mostly no better on the same seeds."""
        earlier = sorted(program.screen.fitness for program in self.database.programs
                         if program.outcome in (Outcome.GRADED, Outcome.SCREENED_OUT))
        return not earlier or screen.fitness >= earlier[int(self.settings.screen_quantile * (len(earlier) - 1))]
