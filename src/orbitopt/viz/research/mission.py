"""What the mission card says about one answer and its launches, as plain data. No Qt here."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Mapping, Sequence

from orbitopt.launch.launch_vehicles import get_launch_vehicle

ROUTE, LAUNCH, ASCENT, VIEW, RELIABILITY, ARRIVAL = "Route", "Launch", "Ascent", "3D view", "Reliability", "Arrival"
NOT_CONNECTED = "not connected yet"
ONLY_EARTH = ("The launch sites and rockets are on Earth, and this route starts at {planet}. It has no launch step. "
              "Its route and 3D view work as before.")


@dataclass(frozen=True)
class Step:
    name: str
    state: str
    works: bool = True
    """Whether the app can do this step for this answer. One that it cannot do is only text."""
    problem: bool = False


def mission_steps(record: Mapping, launches: Sequence[Mapping]) -> tuple[Step, ...]:
    """The steps of a mission with what is done. ``record`` is a finished answer with a route, ``launches`` are its
    launches with the newest first. The newest one is the mission's launch."""
    now = launches[0] if launches else None
    if not starts_at_earth(record):
        launch = Step(LAUNCH, "only from Earth")
    elif now is None:
        launch = Step(LAUNCH, "not planned yet")
    elif now["works"]:
        launch = Step(LAUNCH, f"{short_name(now['request']['vehicle'])}, {site_label(now['request']['site'])}")
    else:
        launch = Step(LAUNCH, "does not work", problem=True)
    flown = now is not None and now["scene"]
    return (Step(ROUTE, f"{record['answer']['route']['total_dv_m_s']:,.0f} m/s"), launch,
            Step(ASCENT, NOT_CONNECTED, works=False),
            Step(VIEW, "liftoff to arrival" if flown else "route only"),
            Step(RELIABILITY, NOT_CONNECTED, works=False), Step(ARRIVAL, NOT_CONNECTED, works=False))


def mission_scene(record: Mapping, launches: Sequence[Mapping]) -> str | None:
    """The scene file that shows most of the mission."""
    return (launches[0]["scene"] if launches else None) or record.get("scene")


def starts_at_earth(record: Mapping) -> bool:
    return record["question"]["planets"][0] == "earth"


def launch_facts(launched: Mapping) -> list[tuple[str, str]]:
    """The numbers of one launch as labels and values. Empty when the site has no window at all."""
    launch, route, rocket = launched["launch"], launched["route"], launched["rocket"]
    if launch is None:
        return []
    before, most = launched["before"], rocket["max_payload_kg"]
    hours = (datetime.fromisoformat(launch["route_departure_tdb"])
             - datetime.fromisoformat(before["departure"])).total_seconds() / 3600
    moved = "as before"
    if abs(hours) >= 0.05:
        moved = f"{abs(hours):.1f} h {'later' if hours > 0 else 'earlier'} than before"
    low, high = rocket["c3_range_km2_s2"]
    return [
        ("Liftoff", f"{launch['liftoff_utc'][:16].replace('T', ' ')} UTC"),
        ("Wait in the parking orbit", f"{launch['coast_s'] / 60:.0f} min, at most {rocket['max_coast_s'] / 60:.0f}"),
        ("Escape burn, by the rocket", f"{launch['escape_burn_m_s']:,.0f} m/s at "
                                       f"{launch['escape_burn_utc'][11:16]} UTC"),
        ("Speed left after escaping", f"{launch['excess_speed_m_s']:,.0f} m/s, C3 {launch['c3_km2_s2']:.1f} km²/s²"),
        ("Route departs", moved),
        ("Route total, before and now", f"{before['total_dv_m_s']:,.1f} and {route['total_dv_m_s']:,.1f} m/s"),
        ("Most the rocket lifts to this C3", f"{most:,.0f} kg, public estimate" if most is not None else
         f"no figure outside C3 {low:g} to {high:g}"),
        ("Left after the last burn", f"{launched['masses'][-1]['mass_after_kg']:,.0f} kg of "
                                     f"{launched['request']['payload_kg']:,.0f} kg, "
                                     f"Isp {launched['request']['isp_s']:g} s"),
    ]


def launch_notes(launched: Mapping) -> str:
    """How far the launch and the route agree, and what the numbers leave out."""
    launch, edge = launched["launch"], launched["edge"]
    agreed = (f"The route departs {abs(launch['mismatch_s']):.2g} s from the escape burn. The limit is "
              f"{launch['tolerance_s']:g} s." if launch["agrees"] else "")
    return "\n".join(filter(None, [
        agreed,
        "The route's total counts the speed left after escaping, not the escape burn, so the two do not add up.",
        f"The route has no size for Earth's pull. {edge['days_after_burn']:.1f} days after the burn the spacecraft is "
        f"{edge['from_route_km']:,.0f} km from it, and {edge['correction_m_s']:.0f} m/s would put it on course. "
        "No total includes this.", *launched["not_modelled"]]))


def short_name(vehicle: str) -> str:
    """Without the variant in brackets, which a table has no room for."""
    return get_launch_vehicle(vehicle).name.split(" (")[0].replace(" Block 5", "")


def site_label(site: str) -> str:
    return site.replace("-", " ").title()
