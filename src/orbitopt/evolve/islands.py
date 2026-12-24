"""Which programs survive and which one is the next parent.

A few islands evolve side by side and take turns. An island keeps its best programs of different kinds. Every
``migrate_every`` programs the best of each island also joins the next one.

Two programs are of one kind, and only the better one is kept on any island, when they are near-copies:

* ``SAME_LINES`` of their code lines are the same. This also catches an edit that only shifts the random numbers,
  after which no single run is the same but the program is.
* Or ``RELATED_LINES`` are, and ``SAME_RUNS`` of the runs on common seeds end within ``SAME_QUALITY`` of each other.
  Behaviour alone does not count: on easy problems two good programs of different kinds agree everywhere.

The limits come from the first 41 programs of the first run with a model. Programs written separately shared at most
21% of their lines. Pairs that agreed on 53% of runs or more shared at least 85%, all other pairs agreed on 37% at most.

Nothing here is stored. The islands follow from the list of programs, and each choice from the run's seed and the
program number, so a resumed run chooses as the interrupted one would have.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

from .database import Program
from .outline import similarity

SAME_LINES, RELATED_LINES, SAME_RUNS, SAME_QUALITY = 0.85, 0.5, 0.45, 0.01


@dataclass(frozen=True)
class Islands:
    count: int = 3
    size: int = 6
    migrate_every: int = 12

    def __post_init__(self):
        if min(self.count, self.size, self.migrate_every) < 1:
            raise ValueError("island settings must be positive")

    def turn(self, index: int) -> int:
        """The island that program ``index`` belongs to."""
        return (index - 1) % self.count

    def populate(self, programs: Sequence[Program]) -> list[list[Program]]:
        """The members of each island, best first. The baseline, whose island is None, starts on all of them."""
        kept = {program.index for program in kinds(programs)}
        islands: list[list[Program]] = [[] for _ in range(self.count)]

        def join(number: int, program: Program) -> None:
            islands[number] = ranked({p.index: p for p in (*islands[number], program)}.values())[:self.size]

        for program in programs:
            if program.index in kept or program.fitness is not None and program.island is None:
                for number in range(self.count) if program.island is None else (program.island,):
                    join(number, program)
            if program.index and program.index % self.migrate_every == 0:
                for number, leader in enumerate([members[0] for members in islands]):
                    join((number + 1) % self.count, leader)
        return islands

    def parent(self, programs: Sequence[Program], seed: int) -> Program:
        """A member of the island whose turn it is. The better placed are likelier, and those that were edited often
        without being replaced by a better edit are less likely."""
        members = self.populate(programs)[self.turn(len(programs))]
        edits = [sum(member.index in program.parents for program in programs) for member in members]
        weights = [1.0 / ((1 + place) * (1 + edited / 3)) for place, edited in enumerate(edits)]
        return random.Random(seed).choices(members, weights)[0]


def ranked(programs: Sequence[Program]) -> list[Program]:
    """The graded programs, best training fitness first and the older one first on a tie."""
    return sorted((p for p in programs if p.fitness is not None), key=lambda p: (-p.fitness, p.index))


def near_copies(a: Program, b: Program) -> bool:
    lines = similarity(a.source, b.source)
    if lines >= SAME_LINES or lines < RELATED_LINES:
        return lines >= SAME_LINES
    theirs = {(run.problem, run.seed): run.quality for run in b.pooled.runs}
    pairs = [(run.quality, theirs[run.problem, run.seed]) for run in a.pooled.runs if (run.problem, run.seed) in theirs]
    same = sum(abs(ours - other) <= SAME_QUALITY for ours, other in pairs)
    return bool(pairs) and same >= SAME_RUNS * len(pairs)


def kinds(programs: Sequence[Program]) -> list[Program]:
    """``ranked`` without the near-copies of a better placed program."""
    kept: list[Program] = []
    for program in ranked(programs):
        if not any(near_copies(program, better) for better in kept):
            kept.append(program)
    return kept
