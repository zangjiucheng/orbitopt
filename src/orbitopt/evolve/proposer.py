"""Where new programs come from: a model that rewrites the parent, or random changes to its numbers.

A proposer sees strings only: the parent's source and the text that ``brief`` builds from the training grades. The
held-out suite is not an argument anywhere in this module, and no path or seed is put into the text.
"""
from __future__ import annotations

import ast
import io
import math
import random
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from orbitopt.agent.providers import (
    BudgetExceededError,
    ChatProvider,
    Message,
    ProviderError,
    ReplayProvider,
    classify_provider_error,
)

from .calls import CountedCalls
from .sandbox import Limits

MAX_SOURCE_BYTES = 64 << 10


class Unusable(ValueError):
    """A reply that holds no program. ``reason`` is a short code."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Proposal:
    """A new program, or ``source=None`` and the reason there is none. ``record`` says how it was made."""

    source: str | None
    record: dict
    failure: str = ""


@dataclass(frozen=True)
class Task:
    """What to propose from: ``parent`` is a program to change, or None to ask for one from scratch."""

    parent: str | None
    brief: str


class Proposer(Protocol):
    can_start_fresh: bool
    """Whether it can work without a parent."""

    def describe(self) -> dict:
        """What must be the same for two runs to be the same run."""

    def start(self, directory: Path, max_calls: int, max_tokens: int) -> None:
        """Called once before the first proposal, with the run directory locked."""

    def propose(self, task: Task, limits: Limits, seed: int) -> Proposal:
        """Raise ``BudgetExceededError`` when a cap leaves no room for another call."""


# --- random changes to numbers ----------------------------------------------------------------------------------

class MutationProposer:
    """The control without a model: scale one or two numbers of the parent by a random factor."""

    can_start_fresh = False

    def describe(self) -> dict:
        return {"by": "mutate"}

    def start(self, directory: Path, max_calls: int, max_tokens: int) -> None:
        pass

    def propose(self, task: Task, limits: Limits, seed: int) -> Proposal:
        parent = task.parent
        rng = random.Random(seed)
        numbers = [token for token in tokenize.generate_tokens(io.StringIO(parent).readline)
                   if token.type == tokenize.NUMBER and type(ast.literal_eval(token.string)) in (int, float)
                   and ast.literal_eval(token.string) != 0]  # a zero has no scale to change
        if not numbers:
            return Proposal(None, self.describe(), "no_number_to_change")
        lines, changes = parent.splitlines(keepends=True), []
        chosen = rng.sample(numbers, min(len(numbers), rng.choice((1, 1, 2))))
        for token in sorted(chosen, key=lambda token: token.start, reverse=True):  # last first keeps columns valid
            new = repr(_changed(ast.literal_eval(token.string), rng))
            (row, start), (_, end) = token.start, token.end
            lines[row - 1] = lines[row - 1][:start] + new + lines[row - 1][end:]
            changes.append([row, token.string, new])
        return Proposal("".join(lines), {**self.describe(), "changes": changes})


def _changed(value: int | float, rng: random.Random) -> int | float:
    scaled = value * math.exp(rng.gauss(0.0, 0.7))
    if type(value) is float:
        return float(f"{scaled:.6g}")
    return round(scaled) if round(scaled) != value else value + rng.choice((-1, 1))


# --- a model ----------------------------------------------------------------------------------------------------

INSTRUCTIONS = """\
You improve a Python program that searches for the lowest objective of an unknown black-box problem.

The program defines solve(problem) and returns its best decision vector, a list of problem.dimension floats.
- problem.dimension, problem.lower and problem.upper give the box. A value outside it ends the run with score 0.
- problem.evaluate(x) returns a dict with "objective" (lower is better, or None), "valid", "reason" and "violations"
  (constraint name to size). Only a valid answer can score well.
- problem.budget is the number of evaluate calls allowed. One more ends the run with score 0.
- problem.seed is the only allowed source of randomness: use random.Random(problem.seed). Do not use the clock.
- Only the Python standard library exists. There is no network, no other process and no file worth reading.
- Return an answer in time. A program that is stopped scores 0.

The program is graded on several problems and seeds. It is graded again later on problems that are not described
here, so do not store answers or special-case a problem. Improve the search method.

Reply with the complete new program in exactly one fenced block that starts with ```python and ends with ```.
Text outside the block is ignored."""

EDIT = """\
Current program:

```python
{parent}```

Improve it. Use its results below to find what holds it back: many runs that end in one poor place need a better
global search, and a score that still rises at the end of the budget needs faster progress. Fix code that never runs.
Do not repeat an edit that was already tried, and do not return the program unchanged."""

FRESH = """\
Write a new program from scratch. Its search method must differ in kind from the ones listed below. A new variant of
the same method with other settings is not wanted."""


class LLMProposer:
    """Asks ``provider`` for a complete replacement program. A ``ReplayProvider`` is asked as it is, without cassette,
    call log or caps, because it calls nobody."""

    can_start_fresh = True

    def __init__(self, provider: ChatProvider, temperature: float = 0.8, reply_tokens: int = 8000):
        self.provider, self.temperature, self.reply_tokens = provider, temperature, reply_tokens
        self._ask: ChatProvider | None = None

    def describe(self) -> dict:
        return {"by": "llm", "provider": self.provider.name, "model": getattr(self.provider, "model", None),
                "temperature": self.temperature, "reply_tokens": self.reply_tokens}

    def start(self, directory: Path, max_calls: int, max_tokens: int) -> None:
        replaying = isinstance(self.provider, ReplayProvider)
        self._ask = self.provider if replaying else CountedCalls(self.provider, directory, max_calls, max_tokens)

    def propose(self, task: Task, limits: Limits, seed: int) -> Proposal:
        question = (f"{FRESH if task.parent is None else EDIT.format(parent=task.parent)}\n\n{task.brief}\n\n"
                    f"Each run may use {limits.cpu_s} s of CPU time and {limits.memory_bytes >> 20} MiB of memory.")
        messages = (Message("system", INSTRUCTIONS), Message("user", question))
        try:
            reply = self._ask.generate(messages, max_tokens=self.reply_tokens, temperature=self.temperature, seed=seed)
        except BudgetExceededError:
            raise
        except ProviderError as error:
            return Proposal(None, {"by": "llm"}, f"provider_{classify_provider_error(error).value}")
        record = {"by": "llm", "model": reply.model, "tokens": reply.usage.total, "finish_reason": reply.finish_reason}
        try:
            return Proposal(extract_program(reply.text), record)
        except Unusable as problem:
            cut = reply.finish_reason == "length"
            return Proposal(None, record, "reply_cut_off" if cut else problem.reason)


def extract_program(reply: str | None) -> str:
    """The one fenced Python block of ``reply``, or :class:`Unusable`.

    The text is not parsed here. A deeply nested program can crash the parser, and this process must survive it; the
    sandbox finds syntax errors.
    """
    lines = (reply or "").replace("\r\n", "\n").split("\n")
    fences = [number for number, line in enumerate(lines) if line.startswith("```")]
    if not fences:
        raise Unusable("no_code_block")
    if len(fences) > 2:
        raise Unusable("several_code_blocks")
    if len(fences) < 2 or lines[fences[1]].rstrip() != "```":
        raise Unusable("unclosed_code_block")
    if lines[fences[0]].rstrip() not in ("```python", "```py"):
        raise Unusable("not_a_python_block")
    source = "\n".join(lines[fences[0] + 1:fences[1]]).rstrip() + "\n"
    if len(source.encode("utf-8", "replace")) > MAX_SOURCE_BYTES:
        raise Unusable("program_too_long")
    if not re.search(r"^def solve\s*\(", source, re.MULTILINE):
        raise Unusable("no_solve_function")
    return source
