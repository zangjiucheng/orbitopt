"""Which programs survive and which one is the next parent.

A few islands evolve side by side and take turns. An island keeps its best programs, one per behaviour: of two that
score the same on every problem only the older stays, so copies with a renamed variable do not fill it. Every
``migrate_every`` programs the best of each island also joins the next one.

Nothing here is stored. The islands follow from the list of programs, and each choice from the run's seed and the
program number, so a resumed run chooses as the interrupted one would have.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Sequence

from .database import Program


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
        islands: list[list[Program]] = [[] for _ in range(self.count)]
        for program in programs:
            if program.fitness is not None:
                for number in range(self.count) if program.island is None else (program.island,):
                    islands[number] = distinct([*islands[number], program])[:self.size]
            if program.index and program.index % self.migrate_every == 0:
                leaders = [members[0] for members in islands]
                islands = [distinct([*members, leaders[number - 1]])[:self.size]
                           for number, members in enumerate(islands)]
        return islands

    def parent(self, programs: Sequence[Program], seed: int) -> Program:
        """The better of two random members of the island whose turn it is."""
        members = self.populate(programs)[self.turn(len(programs))]
        rng = random.Random(seed)
        return members[min(rng.randrange(len(members)), rng.randrange(len(members)))]


def ranked(programs: Sequence[Program]) -> list[Program]:
    """The graded programs, best training fitness first and the older one first on a tie."""
    return sorted((p for p in programs if p.fitness is not None), key=lambda p: (-p.fitness, p.index))


def distinct(programs: Sequence[Program]) -> list[Program]:
    """``ranked`` without programs that score the same as a better placed one on every problem."""
    kept: dict[tuple, Program] = {}
    for program in ranked(programs):
        kept.setdefault(tuple(round(value, 9) for value in program.full.by_problem.values()), program)
    return list(kept.values())
