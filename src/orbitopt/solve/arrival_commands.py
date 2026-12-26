"""Fly the arrival of a finished answer and keep it in it, as ``arrival.json`` and ``arrival.scene.json``. The answer,
its launches and their ascents are only read."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from orbitopt.runtime.execution import atomic_write_json

from .arrival import NOT_MODELLED, Arrival, ArrivalRequest, NoArrival, arrive, problems_of, tolerances_km
from .ascent_commands import read_flown_launches
from .commands import AnswerError, code_version, read, read_json
from .launch import G0_M_S2
from .launch_commands import tdb
from .reliability import ATMOSPHERE_KM
from .reliability_commands import current_mission
from .tour import RADIUS_KM, TourQuestion, sphere_of_influence_km

FORMAT = "orbitopt.tour-arrival/1"
ARRIVAL, SCENE = "arrival.json", "arrival.scene.json"


def arrive_tour(directory: str | Path, given: Mapping[str, Any]) -> dict:
    """Fly the arrival of the mission in ``directory``: its route with the newest launch, as flown if it was flown.
    ``given`` has fields of an ``ArrivalRequest``; mass and engine come from the launch when they are left out. One that
    does not work is recorded with its problems."""
    directory = Path(directory)
    found = read(directory)
    if not (found["answer"] or {}).get("found"):
        raise AnswerError(f"{directory} has no finished route, so there is no arrival")
    question, launches = TourQuestion.from_dict(found["question"]), read_flown_launches(directory)["launches"]
    mission = current_mission(found, launches)
    request = ArrivalRequest.from_dict({**spacecraft(question, mission), **given})
    record = {"format": FORMAT, "mission": mission, "request": request.to_dict(), "planet": question.planets[-1],
              "asked_km": list(question.arrival_orbit_km), "works": False, "problems": [], "arrival": None,
              "checks": [], "scene": None, "not_modelled": list(NOT_MODELLED), "code": code_version()}
    try:
        flown = arrive(question, mission["x"], request)
    except NoArrival as problem:
        record["problems"] = [str(problem)]
    else:
        record |= {"problems": problems_of(question, flown), "arrival": _describe(question, mission, flown),
                   "checks": _checks(question, flown)}
        record["works"] = not record["problems"]
    if record["works"]:
        from orbitopt.scenes.builders.tour_arrival import arrival_scene

        before = read_json(Path(_scene_before(found, launches)))
        atomic_write_json(directory / SCENE, arrival_scene(
            before, f"{directory.name}-arrival", flown, radius_km=RADIUS_KM[flown.planet],
            near_km=sphere_of_influence_km(flown.planet), subtitle=_subtitle(before, record),
            verification=_verification(before.get("verification"), record["checks"])))
        record["scene"] = SCENE
    else:
        (directory / SCENE).unlink(missing_ok=True)
    atomic_write_json(directory / ARRIVAL, record, indent=1)
    return _located(directory, record)


def read_arrival(found: Mapping, launches: list[Mapping]) -> dict:
    """``state`` is ``none``, ``done`` or ``outdated``, as in ``read_reliability``. ``record`` is None unless it is
    done, and ``spacecraft`` is what the launch knows of an ``ArrivalRequest``."""
    if not found["answer"]["found"]:
        return {"state": "none", "record": None, "spacecraft": {}}
    mission = current_mission(found, launches)
    known = spacecraft(TourQuestion.from_dict(found["question"]), mission)
    record = read_json(Path(found["directory"]) / ARRIVAL)
    if record is None or record.get("format") != FORMAT:
        return {"state": "none", "record": None, "spacecraft": known}
    if record["mission"] != mission:
        return {"state": "outdated", "record": None, "spacecraft": known}
    return {"state": "done", "record": _located(Path(found["directory"]), record), "spacecraft": known}


def spacecraft(question: TourQuestion, mission: Mapping) -> dict:
    """Mass before the arrival and the engine, from the launch. Empty without one."""
    if (craft := mission["spacecraft"]) is None:
        return {}
    burn = question.definition.evaluate(mission["x"]).insertion_dv_m_s
    return {"mass_kg": craft["mass_at_target_kg"] * math.exp(burn / (craft["isp_s"] * G0_M_S2)),
            "isp_s": craft["isp_s"]}


# ---------------------------------------------------------------------------------------------------------- parts
def _located(directory: Path, record: dict) -> dict:
    return {**record, "scene": str((directory / record["scene"]).absolute()) if record["scene"] else None}


def _scene_before(found: Mapping, launches: list[Mapping]) -> str:
    """The scene of the mission without its arrival, for the same route as ``current_mission``."""
    if launches and launches[0]["works"]:
        flight = launches[0]["ascent"]["record"]
        return flight["scene"] if flight and flight["works"] else launches[0]["scene"]
    return found["scene"]


def _describe(question: TourQuestion, mission: Mapping, flown: Arrival) -> dict:
    burn = flown.burn
    return {
        "correction": {"date": tdb(flown.approach.times[0]), "m_s": flown.correction_m_s,
                       "days_before": flown.passing - flown.approach.times[0]},
        "burn": {"start": tdb(burn.times[0]), "minutes": 1440.0 * (burn.times[-1] - burn.times[0]),
                 "m_s": flown.burn_dv_m_s, "instant_m_s": flown.instant_dv_m_s, "route_m_s": flown.planned_dv_m_s,
                 "propellant_kg": burn.masses[0] - burn.masses[-1]},
        "lowest_point": {"date": tdb(flown.passing), "late_days": flown.late_days, "altitude_km": flown.lowest_km[0]},
        "orbit": {"low_km": flown.low_km, "high_km": flown.high_km, "period_days": flown.period_days,
                  "inclination_deg": flown.inclination_deg, "inclination_limits_deg": flown.inclination_limits_deg,
                  "later_low_km": list(flown.lowest_km[1:])},
        "mass_after_kg": float(burn.masses[-1]),
        "excess_speed_m_s": 1000.0 * flown.excess_km_s}


def _checks(question: TourQuestion, flown: Arrival) -> list[dict]:
    (low, high), floor, lowest = question.arrival_orbit_km, ATMOSPHERE_KM[flown.planet], min(flown.lowest_km)
    near, far = tolerances_km(flown.planet, high)
    return [
        {"name": "Lowest altitude of the orbit", "found": f"{flown.low_km:,.1f} km",
         "allowed": f"{low:,.0f} km, {near:,.0f} km either way", "passed": abs(flown.low_km - low) <= near},
        {"name": "Highest altitude of the orbit", "found": f"{flown.high_km:,.1f} km",
         "allowed": f"{high:,.0f} km, {far:,.0f} km either way", "passed": abs(flown.high_km - high) <= far},
        {"name": "Stays above the atmosphere, two times around", "found": f"{lowest:,.0f} km",
         "allowed": f"at least {floor:,.0f} km", "passed": lowest >= floor},
        {"name": "Flown again around the Sun by another method",
         "found": "{:,.1f} and {:,.1f} km off".format(*flown.reflight_km),
         "allowed": f"at most {near:,.0f} and {far:,.0f} km",
         "passed": flown.reflight_km[0] <= near and flown.reflight_km[1] <= far}]


def _subtitle(before: Mapping, record: Mapping) -> str:
    first = before.get("subtitle", "").split("\n")[0]
    return (f"{first}\nCenter on {record['planet'].capitalize()} to see the arrival, and on the Sun to "
            "see the route.")


def _verification(before: Mapping | None, checks: list[dict]) -> dict:
    result = "passed" if all(check["passed"] for check in checks) else "failed"
    report = {"kind": "arrival", "label": "Approach, braking burn and orbit at the target",
              "status": {"result": result},
              "targets": {"metrics": [{"name": check["name"], "ok": check["passed"], "value": check["found"],
                                       "limit": check["allowed"]} for check in checks]}}
    before = dict(before or {"result": "passed", "reports": []})
    return {**before, "result": before["result"] if result == "passed" else "failed",
            "scope": "Route, planet positions and arrival", "reports": [*before["reports"], report]}


# ------------------------------------------------------------------------------------------------- in plain words
def verdict_text(record: Mapping) -> str:
    planet, found = record["planet"].capitalize(), record["arrival"]
    if not record["works"]:
        return "\n".join([f"The spacecraft does not reach the orbit at {planet}.",
                          *(f"{problem}." for problem in record["problems"])])
    orbit = found["orbit"]
    return (f"The spacecraft reaches its orbit at {planet}: {orbit['low_km']:,.0f} by {orbit['high_km']:,.0f} km, "
            f"inclination {orbit['inclination_deg']:.1f} degrees, once around in {period_text(orbit['period_days'])}.")


def period_text(days: float) -> str:
    return f"{days:,.1f} days" if days >= 2.0 else f"{24.0 * days:,.1f} hours"


def facts(record: Mapping) -> list[tuple[str, str]]:
    """The numbers of an arrival as labels and values. Empty when nothing was flown."""
    if (found := record["arrival"]) is None:
        return []
    burn, orbit, lowest, late = found["burn"], found["orbit"], found["lowest_point"], found["lowest_point"]["late_days"]
    correction = found["correction"]
    more = burn["m_s"] + correction["m_s"] - burn["route_m_s"]
    when = f"{abs(late):,.1f} days" if abs(late) >= 1.0 else f"{24.0 * abs(late):,.1f} hours"
    return [
        ("Correction of the approach", f"{correction['m_s']:,.1f} m/s, {correction['days_before']:,.0f} days before"),
        ("Lowest point of the approach",
         f"{lowest['altitude_km']:,.0f} km, {lowest['date'][:16].replace('T', ' ')} TDB"),
        ("Against the route's arrival", f"{when} {'later' if late > 0 else 'earlier'}"),
        ("Braking burn", f"{burn['m_s']:,.0f} m/s in {burn['minutes']:,.0f} min"),
        ("The same burn in an instant", f"{burn['instant_m_s']:,.0f} m/s"),
        ("More than the route counts", f"{more:,.0f} m/s with the correction"),
        ("Mass in the final orbit", f"{found['mass_after_kg']:,.0f} kg, {burn['propellant_kg']:,.0f} kg burned"),
        ("Inclinations it can reach", "{:.1f} to {:.1f} degrees".format(*orbit["inclination_limits_deg"]))]
