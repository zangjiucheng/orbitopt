#!/usr/bin/env python3
"""Print what every ``orbitopt`` command writes for ``--help`` and for an unknown option.

    git archive main src | tar -x -C /tmp/base
    PYTHONPATH=/tmp/base/src python scripts/cli_snapshot.py > /tmp/before.txt
    PYTHONPATH=src           python scripts/cli_snapshot.py > /tmp/after.txt
    cmp /tmp/before.txt /tmp/after.txt

A refactor of the command line must leave the output byte-identical. The commands are found by walking the parser, so
the same script covers both trees. It covers the parsers only: no command runs.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import os
import sys
from typing import Callable, Iterator

from orbitopt.cli import build_parser, main
from orbitopt.crossenv.__main__ import main as crossenv_main


def commands(parser: argparse.ArgumentParser, path: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    yield path
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, child in action.choices.items():
                yield from commands(child, (*path, name))


def capture(entry: Callable[[list[str]], object], argv: list[str]) -> str:
    out, err, code = io.StringIO(), io.StringIO(), None
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            entry(argv)
        except SystemExit as exc:
            code = exc.code
    return f"[exit {code}]\n[stdout]\n{out.getvalue()}[stderr]\n{err.getvalue()}"


def snapshot() -> str:
    parts = []
    for path in commands(build_parser()):
        entries = [("orbitopt", main, path)]
        if path[:1] == ("crossenv",):
            entries.append(("python -m orbitopt.crossenv", crossenv_main, path[1:]))
        for prog, entry, args in entries:
            for flag in ("--help", "--no-such-option"):
                parts.append(f"$ {' '.join((prog, *args, flag))}\n{capture(entry, [*args, flag])}")
    return "\n".join(parts)


if __name__ == "__main__":
    os.environ["COLUMNS"] = "100"  # argparse wraps at the terminal width
    sys.stdout.write(snapshot())
