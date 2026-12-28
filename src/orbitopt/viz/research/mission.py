"""What the mission card says about one answer, its launches and their ascents, as plain data. No Qt here."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Mapping, Sequence

from orbitopt.launch.launch_vehicles import get_launch_vehicle, known_vehicles
from orbitopt.solve.ascent import REFINE_S, ascent_model, default_workers, expected_seconds
from orbitopt.solve.ascent_commands import change_text

ROUTE, LAUNCH, ASCENT, VIEW, RELIABILITY, ARRIVAL = "Route", "Launch", "Ascent", "3D view", "Reliability", "Arrival"
ONLY_EARTH = ("The launch sites and rockets are on Earth, and this route starts at {planet}. It has no launch step. "
              "Its route and 3D view work as before.")


@dataclass(frozen=True)
class Step:
    name: str
    state: str
    works: bool = True
    """Whether the app can do this step for this answer. One that it cannot do is only text."""
    problem: bool = False


def mission_steps(record: Mapping, launches: Sequence[Mapping],
                  reliability: Mapping | None = None, arrival: Mapping | None = None) -> tuple[Step, ...]:
    """The steps of a mission with what is done. ``record`` is a finished answer with a route, ``launches`` are its
    launches with the newest first, as ``read_flown_launches`` gives them. The newest one is the mission's launch.
    ``reliability`` and ``arrival`` are what ``read_reliability`` and ``read_arrival`` give."""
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
    view = "liftoff to arrival" if flown else "route only"
    if arrival_scene_of(arrival):
        view = "liftoff to orbit" if flown else "route and orbit"
    return (Step(ROUTE, f"{record['answer']['route']['total_dv_m_s']:,.0f} m/s"), launch,
            _ascent_step(record, now), Step(VIEW, view),
            _reliability_step(reliability), _arrival_step(arrival))


def _reliability_step(found: Mapping | None) -> Step:
    if not found or found["record"] is None:
        outdated = found and found["state"] == "outdated"
        return Step(RELIABILITY, "mission changed since" if outdated else "not assessed yet")
    success = found["record"]["result"]["success"]
    return Step(RELIABILITY, f"{success['rate']:.1%} on course")


def _arrival_step(found: Mapping | None) -> Step:
    if not found or found["record"] is None:
        outdated = found and found["state"] == "outdated"
        return Step(ARRIVAL, "mission changed since" if outdated else "not flown yet")
    record = found["record"]
    if not record["works"]:
        return Step(ARRIVAL, "does not work", problem=True)
    return Step(ARRIVAL, "in orbit, {low_km:,.0f} × {high_km:,.0f} km".format(**record["arrival"]["orbit"]))


def arrival_scene_of(found: Mapping | None) -> str | None:
    return found["record"]["scene"] if found and found["record"] else None


def _ascent_step(record: Mapping, now: Mapping | None) -> Step:
    if not starts_at_earth(record):
        return Step(ASCENT, "only from Earth", works=False)
    if now is None or not now["works"]:
        return Step(ASCENT, "needs a launch", works=False)
    ascent = ascent_of(now)
    if ascent["state"] in ("flown", "failed"):
        flight = ascent["record"]
        if not flight["flown"]:
            return Step(ASCENT, "failed", problem=True)
        if not flight["works"]:
            return Step(ASCENT, "flown, mission fails", problem=True)
        return Step(ASCENT, "flown, {lowest_km:,.0f} × {highest_km:,.0f} km".format(**flight["insertion"]))
    if ascent["state"] == "flying":
        return Step(ASCENT, "flying now")
    if ascent_model(now["request"]["vehicle"]) is None:
        return Step(ASCENT, f"no model of {short_name(now['request']['vehicle'])}", works=False)
    return Step(ASCENT, "not flown yet")


def ascent_of(launched: Mapping) -> Mapping:
    """The ``ascent`` of a launch, or that there is none for a record that was read without it."""
    return launched.get("ascent") or {"state": "none", "record": None, "progress": None}


def mission_scene(record: Mapping, launches: Sequence[Mapping], arrival: Mapping | None = None) -> str | None:
    """The scene file that shows most of the mission, with the flown ascent and arrival if there are any."""
    if scene := arrival_scene_of(arrival):
        return scene
    if not launches:
        return record.get("scene")
    flight = ascent_of(launches[0])["record"]
    return (flight or {}).get("scene") or launches[0]["scene"] or record.get("scene")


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
         f"no figure in the table, C3 {low:g} to {high:g}"),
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
        "No total includes this.", rotation_note(launched["rocket"]), *launched["not_modelled"]]))


def rotation_note(rocket: Mapping) -> str:
    """What the site and direction change about the payload. Empty for a launch planned before that was counted."""
    loss, home = rocket.get("rotation_loss_m_s", 0.0), rocket.get("reference_site")
    if not home or abs(loss) < 0.5:
        return ""
    return (f"Earth's rotation gives this launch {abs(loss):,.0f} m/s {'less' if loss > 0 else 'more'} than one due "
            f"east from {site_label(home)}, which the payload table is taken for. The payload figure counts this.")


FLY = ("Flight Lab flies about 3,000 simulated ascents to find the steering, flies the best one again at the right "
       "second, checks it, and solves the route again from the orbit it reached.")
WAITING = {
    "none": "",
    "stopped": "The last attempt ended before it had a result.",
    "outdated": "The launch was planned again since it was flown, so that flight no longer fits.",
    "changed": "The files of the flight are not the ones that were checked, so it is not shown.",
    "failed": ("The same launch gives the same flight again, unless something on this computer went wrong. Another "
               "payload, site or launch day gives another one."),
}


def ascent_offer(record: Mapping, launches: Sequence[Mapping]) -> tuple[str, bool]:
    """What to say before an ascent, and whether one can be flown."""
    if not starts_at_earth(record):
        return ONLY_EARTH.format(planet=record["question"]["planets"][0].capitalize()), False
    if not launches:
        return "Plan a launch first. The ascent is flown for its site, rocket, payload and time.", False
    now = launches[0]
    if not now["works"]:
        return "The planned launch does not work, so there is nothing to fly. Plan one that works.", False
    name, site = short_name(now["request"]["vehicle"]), site_label(now["request"]["site"])
    if (model := ascent_model(now["request"]["vehicle"])) is None:
        return (f"There is no ascent model of {name}, and no other rocket is flown under its name. The launch keeps "
                "its simple arc.", False)
    return "\n".join(filter(None, [
        WAITING.get(ascent_of(now)["state"], ""),
        f"{name} from {site} with {now['request']['payload_kg']:,.0f} kg. {FLY}", *model.match])), True


def time_note(searches: int = 1) -> str:
    workers = default_workers()
    minutes = max(1, round(searches * expected_seconds(workers) / 60))
    return (f"About {minutes} minutes with {workers} processes. That is an estimate from another computer. You can go "
            "on working.")


def ascent_progress(progress: Mapping | None, now: float) -> tuple[int, int, str]:
    """Done, total and a sentence. The time left comes from the speed of this search."""
    if not progress:
        return 0, 0, "Starting."
    done, total, step = progress["done"], progress["total"], progress["step"]
    if step == "checking":
        return total, total, "Flying the best one again and solving the route from its orbit."
    if step == "refining":
        return total, total, "Refining the best one. This takes about a minute."
    if not done:
        return 0, total, "Flying the first simulated ascents."
    left = (now - progress["started"]) * (total - done) / done + REFINE_S
    return done, total, f"{done:,} of {total:,} simulated ascents. About {max(1, round(left / 60))} min left."


def ascent_verdict(flight: Mapping) -> str:
    if flight["works"]:
        return "The ascent was flown and passed every check. The route now starts from the orbit it reached."
    first = "The ascent was flown, but the mission does not work with it." if flight["flown"] else \
        "The ascent failed. The mission keeps the simple arc."
    return "\n".join([first, *(f"{text}." for text in flight["problems"])])


def ascent_changes(flight: Mapping) -> list[list[str]]:
    return [[row["what"], change_text(row, "planned"), change_text(row, "flown")] for row in flight["changes"]]


def ascent_gates(flight: Mapping) -> list[list[str]]:
    return [[gate["name"], gate["found"], gate["allowed"]] for gate in flight["gates"]]


def ascent_books(flight: Mapping) -> list[tuple[str, str]]:
    books = flight["books"]
    table = books["table_payload_kg"]
    return [
        ("Mass in the parking orbit",
         f"{books['mass_in_orbit_kg']:,.0f} kg with {books['payload_kg']:,.0f} kg payload"),
        ("Propellant left there", f"{books['propellant_left_kg']:,.0f} kg"),
        ("Propellant for the escape burn", f"{books['escape_propellant_kg']:,.0f} kg"),
        ("Most payload to this C3", f"{max(0.0, books['most_payload_kg']):,.0f} kg by this model, "
         + (f"{table:,.0f} kg by the table" if table is not None else "no figure in the table"))]


def short_name(vehicle: str) -> str:
    """Without the variant in brackets, which a table has no room for, unless two rockets differ only in that."""
    def split(key: str) -> tuple[str, str]:
        name, _, variant = get_launch_vehicle(key).name.replace(" Block 5", "").partition(" (")
        return name, variant.rstrip(")")

    name, variant = split(vehicle)
    shared = any(split(other)[0] == name for other in known_vehicles() if other != vehicle)
    return f"{name} {variant}" if shared else name


def site_label(site: str) -> str:
    return site.replace("-", " ").title()
