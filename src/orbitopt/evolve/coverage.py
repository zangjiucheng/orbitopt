"""Which blocks of a program never ran, as far as the program can be believed.

In a traced run the sandboxed process says which blocks were not reached. It shares that process with the program, so
the report is a claim by the program: it is parsed here into line ranges of the source, or dropped as a whole. It
never touches a score, and a program that lies only misleads the model that is asked to improve it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .outline import functions, owners

MAX_BLOCKS = 1000
"""A report with more blocks is dropped. A program of the largest usable size can exceed it, but not a sane one."""
SMALLEST_SHOWN = 3
"""Lines. Shorter blocks are mostly guards that are right not to run."""

Block = tuple[int, int]
"""First and last line, counted from 1."""


@dataclass(frozen=True)
class Trace:
    """``idle`` holds the outermost blocks that no traced run reached, ``runs`` how many runs reported."""

    runs: int
    idle: tuple[Block, ...]
    scorer_calls: int

    def to_dict(self) -> dict:
        return {"runs": self.runs, "idle": [list(block) for block in self.idle], "scorer_calls": self.scorer_calls}

    @classmethod
    def from_dict(cls, data: dict) -> Trace:
        return cls(data["runs"], tuple((first, last) for first, last in data["idle"]), data["scorer_calls"])


def parse_report(value: Any, source: str) -> frozenset[Block] | None:
    """The untrusted ``value`` as blocks of ``source``, or None when anything about it is wrong."""
    lines = source.count("\n") + 1
    if type(value) is not list or len(value) > MAX_BLOCKS:
        return None
    for block in value:
        if type(block) is not list or len(block) != 2 or not all(type(line) is int for line in block):
            return None
        if not 1 <= block[0] <= block[1] <= lines:
            return None
    return frozenset((first, last) for first, last in value)


def never_ran(reports: Iterable[frozenset[Block]]) -> tuple[Block, ...]:
    """The blocks in every report that do not lie inside another such block, in the order of the source."""
    reports = list(reports)
    outermost: list[Block] = []
    for first, last in sorted(frozenset.intersection(*reports) if reports else (), key=lambda b: (b[0], -b[1])):
        if not outermost or last > outermost[-1][1]:
            outermost.append((first, last))
    return tuple(outermost)


def describe(trace: Trace, source: str, most: int = 6) -> str:
    """The idle blocks in one sentence of our own words, line numbers and function names of ``source``."""
    if not trace.runs:
        return "It is not known which lines ran."
    names, inside = functions(source), owners(source)

    def place(block: Block) -> str:
        first, last = block
        if first in names:
            return f"function {names[first]} (lines {first}-{last})"
        return f"lines {first}-{last}" + (f" in {inside[first - 1]}" if inside[first - 1] else "")

    large = [block for block in trace.idle if block[1] - block[0] + 1 >= SMALLEST_SHOWN or block[0] in names]
    if not large:
        return "Every larger block of the program ran."
    shown = sorted(sorted(large, key=lambda block: block[0] - block[1])[:most])
    return "Never ran in any run: " + "; ".join(map(place, shown)) + (
        f"; {len(large) - len(shown)} smaller blocks" if len(large) > len(shown) else "") + "."

