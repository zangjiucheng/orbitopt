"""What can be said about a program without running or parsing it.

The source is untrusted and can be built to crash or stall a parser, so it is read line by line, in time that grows
with its length and no faster. Everything returned is a line number, a count, a number or a plain identifier.
"""
from __future__ import annotations

import re
from collections import Counter

_FUNCTION = re.compile(r"(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]{0,39})\s*\(")
_CONSTANT = re.compile(r"([A-Z][A-Z0-9_]{0,39})\s*=\s*([-+]?[0-9][0-9_.eE+-]{0,19})\s*(?:#.*)?")


def functions(source: str) -> dict[int, str]:
    """The name in each line, counted from 1, that starts a ``def``."""
    found = ((number, _FUNCTION.match(line.lstrip())) for number, line in enumerate(source.split("\n"), start=1))
    return {number: match[1] for number, match in found if match}


def owners(source: str) -> list[str]:
    """The name of the innermost function that each line is in, by indentation. Empty outside of one."""
    starts, result = functions(source), []
    open_: list[tuple[int, str]] = []
    for number, line in enumerate(source.split("\n"), start=1):
        text = line.lstrip()
        if text:
            indent = len(line) - len(text)
            while open_ and open_[-1][0] >= indent:
                open_.pop()
            if number in starts:
                open_.append((indent, starts[number]))
        result.append(open_[-1][1] if open_ else "")
    return result


def constants(source: str) -> dict[str, str]:
    """The upper-case names that a line without indentation sets to a number."""
    return {match[1]: match[2] for match in map(_CONSTANT.fullmatch, source.split("\n")) if match}


def _code(source: str) -> list[str]:
    """Each line without comment and spacing, and "" for a line that holds nothing else."""
    return [" ".join(line.partition("#")[0].split()) for line in source.split("\n")]


def similarity(a: str, b: str) -> float:
    """The share of code lines that two programs have in common, wherever they stand: 0 for none, 1 for all."""
    ours, theirs = (Counter(line for line in _code(source) if line) for source in (a, b))
    total = ours.total() + theirs.total()
    return 2 * (ours & theirs).total() / total if total else 1.0


def changes(before: str, after: str, most: int = 4) -> str:
    """What an edit did: how many lines are new or gone, in which functions, and which constants moved."""
    def unmatched(one: str, other: str) -> Counter:
        spare = Counter(_code(other))
        touched: Counter = Counter()
        for line, owner in zip(_code(one), owners(one)):
            if spare[line] > 0:
                spare[line] -= 1
            elif line:
                touched[owner] += 1
        return touched

    def listed(names: list[str]) -> str:
        return ", ".join(names[:most]) + (f" and {len(names) - most} more" if len(names) > most else "")

    gone, new = unmatched(before, after), unmatched(after, before)
    old_names, new_names = (dict.fromkeys(functions(source).values()) for source in (before, after))
    old_constants, new_constants = constants(before), constants(after)
    parts = [f"{new.total()} lines new, {gone.total()} gone"]
    for label, names in (("added", [name for name in new_names if name not in old_names]),
                         ("removed", [name for name in old_names if name not in new_names]),
                         ("changed", [name for name, _ in (gone + new).most_common()
                                      if name in old_names and name in new_names])):
        if names:
            parts.append(f"{label} {listed(names)}")
    moved = [f"{name} {value} to {new_constants[name]}" for name, value in old_constants.items()
             if new_constants.get(name, value) != value]
    if moved:
        parts.append(listed(moved))
    return "; ".join(parts)
