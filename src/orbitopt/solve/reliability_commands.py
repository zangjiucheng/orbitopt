"""Fly a finished answer many times with errors and keep the result in it, as ``reliability.json``. The answer, its
launches and their ascents are only read."""
from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Mapping

from orbitopt.runtime.execution import atomic_write_json

from .ascent_commands import read_flown_launches
from .commands import AnswerError, code_version, read, read_json
from .launch import G0_M_S2
from .reliability import NOT_MODELLED, SOURCES, Errors, ReliabilityRequest, assess
from .tour import TourQuestion

FORMAT = "orbitopt.tour-reliability/1"
RELIABILITY = "reliability.json"


def assess_tour(directory: str | Path, request: ReliabilityRequest = ReliabilityRequest(), *,
                progress: Callable[[int, int], None] = lambda done, total: None) -> dict:
    """How reliable the mission in ``directory`` is: its route with the newest launch, as flown if it was flown. Asking
    again gives the same numbers."""
    found = read(directory)
    if not (found["answer"] or {}).get("found"):
        raise AnswerError(f"{directory} has no finished route, so there is nothing to fly")
    question = TourQuestion.from_dict(found["question"])
    mission = current_mission(found, read_flown_launches(directory)["launches"])
    result = assess(question.definition, mission["x"], request, progress=progress)
    record = {"format": FORMAT, "mission": mission, "request": request.to_dict(), "errors": asdict(Errors()),
              "result": result, "propellant": _propellant(mission, request.reserve_m_s), "sources": list(SOURCES),
              "not_modelled": [*NOT_MODELLED, *_near_earth(mission)], "code": code_version()}
    atomic_write_json(Path(directory) / RELIABILITY, record, indent=1)
    return record


def read_reliability(found: Mapping, launches: list[Mapping]) -> dict:
    """``state`` is ``none``, ``done`` or ``outdated``: the mission has another route or launch since. ``record`` is
    None unless it is done. ``found`` is what ``commands.read`` gives and
    ``launches`` those of ``read_flown_launches``."""
    record = read_json(Path(found["directory"]) / RELIABILITY)
    if record is None or record.get("format") != FORMAT:
        return {"state": "none", "record": None}
    if record["mission"] != current_mission(found, launches):
        return {"state": "outdated", "record": None}
    return {"state": "done", "record": record}


# ---------------------------------------------------------------------------------------------------------- parts
def current_mission(found: Mapping, launches: list[Mapping]) -> dict:
    """The route that the mission flies now. A launch that does not work leaves the route as it was found."""
    launched = launches[0] if launches and launches[0]["works"] else None
    if launched is None:
        return {"from": "route", "launch": None, "x": found["answer"]["route"]["x"], "spacecraft": None,
                "correction_near_earth_m_s": None}
    flight = launched["ascent"]["record"]
    flown = bool(flight and flight["works"])
    source = flight if flown else launched
    return {"from": "ascent" if flown else "launch", "launch": launched["name"], "x": source["route"]["x"],
            "spacecraft": {"isp_s": launched["request"]["isp_s"],
                           "mass_at_target_kg": source["masses"][-1]["mass_after_kg"]},
            "correction_near_earth_m_s": source["edge"]["correction_m_s"]}


def _propellant(mission: Mapping, reserve_m_s: float) -> dict | None:
    """What spending the whole reserve leaves of the mass at the target. None without a launch, which has the mass."""
    if (craft := mission["spacecraft"]) is None:
        return None
    before = craft["mass_at_target_kg"]
    after = before * math.exp(-reserve_m_s / (craft["isp_s"] * G0_M_S2))
    return {"mass_at_target_kg": before, "with_reserve_spent_kg": after}


def _near_earth(mission: Mapping) -> list[str]:
    if (correction := mission["correction_near_earth_m_s"]) is None:
        return []
    return [f"The {correction:,.0f} m/s that puts this launch on course where Earth's pull ends. The route has no size "
            "for that pull, so this comes on top of the reserve."]
