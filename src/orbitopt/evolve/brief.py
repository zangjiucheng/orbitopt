"""What a model is told about the programs tried so far, in words that name no problem, seed or path.

All of it comes from the training grades and from ``outline`` and ``coverage``, which let only line numbers, counts,
numbers and identifiers of a program through. Program output and the held-out problems are not available here. Every
list has a fixed longest length, because a prompt is paid for by the token.
"""
from __future__ import annotations

from collections import Counter
from statistics import median_low
from typing import Sequence

from . import coverage, outline
from .database import Outcome, Program
from .fitness import CURVE_SHARES, Grade, Run, Suite
from .islands import RELATED_LINES, ranked
from .problem import Problem

SAME_PLACE = 0.03
"""Two answers are in one place when every variable agrees to this share of its range."""
PLACES_SHOWN = 4
ATTEMPTS_SHOWN = 6
NAMES_SHOWN = 10


def edit(parent: Program, programs: Sequence[Program], suite: Suite) -> str:
    """The results of ``parent``, what was already tried from it, and other programs that may do something better."""
    parts = [_results(parent, suite)]
    attempts = [program for program in programs if parent.index in program.parents]
    if attempts:
        parts.append(_attempts(parent, attempts))
    if others := _strongest(programs, 2, unlike=[parent]):
        parts.append("Other strong programs that work differently:\n" + "\n".join(
            f"- {_kind(other)}{_strengths(other, parent)}" for other in others))
    parts += _must_finish(suite)
    return "\n\n".join(parts)


def fresh(programs: Sequence[Program], suite: Suite) -> str:
    """For a program from scratch: the problems, and what the best programs of different kinds reach on them."""
    grades = [program.pooled for program in programs if program.pooled]
    lines = ["The problems:"]
    for number, problem in enumerate(suite.problems, start=1):
        top = max(grade.by_problem[problem.id] for grade in grades)
        lines.append(f"- problem {number}: {size(problem)}, best score so far {top:.2f}")
    lines += [SCALE, "The strongest programs so far that work differently from each other:"]
    lines += [f"- {_kind(program)}" for program in _strongest(programs, 3)]
    lines += _must_finish(suite)
    return "\n".join(lines)


SCALE = "A score of 0 is the worst, 1 matches the best known objective, more beats it."
LEGEND = f"""\
For each problem: the score of the median run, and the lowest and highest run. Places: how many runs ended close to \
each other (within {SAME_PLACE:.0%} of the box in every variable) and their best score. Progress: the best score so \
far after {"/".join(f"{share * 100:.0f}" for share in CURVE_SHARES)}% of the budget, and when it stopped rising, both for \
the median run."""


def _strongest(programs: Sequence[Program], count: int, unlike: Sequence[Program] = ()) -> list[Program]:
    """The best programs that share few lines with each other and with ``unlike``."""
    chosen: list[Program] = []
    for program in ranked(programs):
        if len(chosen) == count:
            break
        if all(outline.similarity(program.source, other.source) < RELATED_LINES for other in (*unlike, *chosen)):
            chosen.append(program)
    return chosen


def _results(program: Program, suite: Suite) -> str:
    grade = program.pooled
    lines = [f"Score {grade.fitness:.4f}, the mean over the problems. {SCALE}", LEGEND]
    for number, problem in enumerate(suite.problems, start=1):
        lines.append(f"Problem {number} ({size(problem)}): " + _problem(grade, problem))
    if program.trace:
        lines.append(coverage.describe(program.trace, program.source))
    return "\n".join(lines)


def _must_finish(suite: Suite) -> list[str]:
    if not suite.must_finish:
        return []
    small = "; ".join(map(size, suite.must_finish))
    return [f"The program must also end in time on small problems ({small}), or it is rejected. There all points can "
            "meet in one place long before the budget is used, so a loop that waits for new points never ends."]


def size(problem: Problem) -> str:
    return f"{problem.dimension} variables, budget {problem.budget}"


def _problem(grade: Grade, problem: Problem) -> str:
    runs = [run for run in grade.runs if run.problem == problem.id]
    answered = [run for run in runs if not run.rejected]
    values = sorted(run.quality for run in runs)
    parts = [f"{median_low(values):.4f}, {len(runs)} runs {values[0]:.2f} to {values[-1]:.2f}"]
    if len(answered) > 1:
        parts.append(f"places {_places(answered, problem)}")
    if searched := [run for run in answered if run.settled_at is not None]:
        curve = " ".join(f"{median_low(values):.2f}" for values in zip(*(run.curve for run in searched)))
        settled = median_low(run.settled_at for run in searched) / problem.budget
        parts.append(f"progress {curve}, stopped at {settled:.0%}")
        unused = 1 - median_low(run.scorer_calls - 1 for run in searched) / problem.budget
        if unused > 0.02:
            parts.append(f"{unused:.0%} of the budget not used")
        lost = sum(run.quality < run.curve[-1] - 1e-9 for run in searched)
        if lost:
            parts.append(f"{lost} runs did not return the best point they evaluated")
    invalid = Counter(run.detail for run in answered if not run.valid)
    parts += [f"{count} answers break a constraint ({detail})" for detail, count in invalid.most_common(2)]
    rejected = Counter(f"{run.reason}: {run.detail}" for run in runs if run.rejected)
    parts += [f"{count} runs rejected with score 0, {why}" for why, count in rejected.most_common(2)]
    return "; ".join(parts) + "."


def _places(runs: Sequence[Run], problem: Problem) -> str:
    """How many runs ended in each place and its best score, the most visited first."""
    reach = [SAME_PLACE * (high - low) for low, high in zip(problem.lower, problem.upper)]
    places: list[list[Run]] = []
    for run in sorted(runs, key=lambda run: -run.quality):
        near = (place for place in places if all(abs(a - b) <= r for a, b, r in zip(run.x, place[0].x, reach)))
        place = next(near, None)
        if place is None:
            places.append([run])
        else:
            place.append(run)
    places.sort(key=lambda place: (-len(place), -place[0].quality))
    shown = ", ".join(f"{len(place)} at {place[0].quality:.2f}" for place in places[:PLACES_SHOWN])
    rest = len(places) - PLACES_SHOWN
    return shown + (f", others in {rest} more" if rest > 0 else "")


def _attempts(parent: Program, attempts: Sequence[Program]) -> str:
    """The most telling edits of ``parent``: the best and the latest."""
    copies = sum(attempt.outcome is Outcome.DUPLICATE for attempt in attempts)
    tried = [attempt for attempt in attempts if attempt.source and attempt.outcome is not Outcome.DUPLICATE]
    scored = sorted((attempt for attempt in tried if attempt.fitness is not None), key=lambda a: -a.fitness)
    latest = [attempt for attempt in reversed(tried) if attempt not in scored[:ATTEMPTS_SHOWN // 2]]
    shown = [*scored[:ATTEMPTS_SHOWN // 2], *latest][:ATTEMPTS_SHOWN]
    lines = ["Edits of this program already tried, with the score they reached:"]
    for attempt in sorted(shown, key=lambda attempt: attempt.index):
        if attempt.fitness is not None:
            result = f"{attempt.fitness:.3f} ({attempt.fitness - parent.fitness:+.3f})"
        elif attempt.outcome is Outcome.SCREENED_OUT:
            result = f"dropped early, about {attempt.screen.fitness:.2f}"
        else:
            result = f"failed, {attempt.failure}: {attempt.detail}"
        lines.append(f"- {result}: {outline.changes(parent.source, attempt.source)}")
    if len(tried) > len(shown):
        lines.append(f"- {len(tried) - len(shown)} more, none of them better than the best above")
    if copies:
        lines.append(f"- without any effect on the results, or returned unchanged: {copies}")
    return "\n".join(lines)


def _kind(program: Program) -> str:
    names = list(dict.fromkeys(name for name in outline.functions(program.source).values() if name != "solve"))
    by_problem = " ".join(f"{value:.2f}" for value in program.pooled.by_problem.values())
    return (f"score {program.fitness:.3f}, by problem {by_problem}, {len(program.source.splitlines())} lines"
            + (f", functions {', '.join(names[:NAMES_SHOWN])}" if names else ""))


def _strengths(other: Program, parent: Program) -> str:
    ours, theirs = parent.pooled.by_problem, other.pooled.by_problem
    better = [str(number) for number, id_ in enumerate(ours, start=1) if theirs[id_] > ours[id_] + 0.03]
    return f"; better than the current one on problem {', '.join(better)}" if better else ""
