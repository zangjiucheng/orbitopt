"""Destinations shared by the task list and global search. No disk reads on the UI thread."""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

from orbitopt.records import LABELS, Record
from orbitopt.viz.workspace_nav import PaletteItem

from .mission import ascent_progress
from .runs import Answer, Entry, OrbitLaunch, Run, State, is_running


def _progress(entry: Entry) -> str:
    if isinstance(entry, Run):
        programs = (entry.report.get("spend") or {}).get("programs")
        if programs:
            return f"{programs[0]}/{programs[1]} programs"
    elif isinstance(entry, OrbitLaunch):
        done, total, _ = ascent_progress(entry.progress, time.time())
        if total:
            return f"{done}/{total}"
    elif isinstance(entry, Answer):
        return "Ascent" if entry.flying else f"{len(entry.record.get('seeds', ()))} seeds"
    return ""


def destinations(entries: Sequence[Entry], visit: Callable[[Path], None]) -> tuple[int, list[PaletteItem]]:
    """Keep newest-first ordering within each group. A finished tour may still have a live ascent."""
    active, attention, history = [], [], []
    for entry in entries:
        if isinstance(entry, Record):
            kind = LABELS[entry.kind]
            status = "Unreadable" if entry.error else "Check failed" if entry.passed is False else "Saved"
            group = attention if entry.error or entry.passed is False else history
        else:
            kind = "Method" if isinstance(entry, Run) else "Tour" if isinstance(entry, Answer) else "Orbit"
            status = entry.state.value.capitalize()
            group = history if entry.state is State.FINISHED else attention
            if is_running(entry):
                group, status = active, "Running"
                if progress := _progress(entry):
                    kind += f" · {progress}"
        group.append(PaletteItem(status, entry.name, kind, partial(visit, entry.directory), str(entry.directory)))
    return len(active), active + attention + history
