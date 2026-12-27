"""From a planned launch to an ascent that Flight Lab flew, and the route that follows it. ``ascent_commands`` keeps the
files.

**What stands still.** An ascent is the same on every day: the Earth turns under it. The search therefore looks for the
altitude, the inclination and the launch direction, and not for the plane in space. ``Insertion`` keeps where the
rocket ends relative to the ground, and the moment of liftoff puts that into the plane that the route needs, as a real
countdown does. The winner is then flown again at that moment and graded against that plane.

**Frames.** Flight Lab measures from the axes of 2000 (GCRS). The launch code measures from the equator and equinox of
the launch date, which are about half a degree away in 2034. Both agree on the turning Earth, so a state passes from
one to the other through the axes that the ground had at liftoff.

**Agreement.** The route is solved again with the orbit that was reached, by the rule and the tolerance of ``launch``.

``orbitopt.flightlab`` is imported inside the functions, because its windows import ``viz`` and ``viz`` imports this
package.
"""
from __future__ import annotations

import csv
import math
import os
import re
import shutil
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from orbitopt.launch.ground_track import GMST_SIDEREAL_PERIOD_HOURS, ecef_to_eci, eci_to_ecef, geodetic_to_ecef
from orbitopt.launch.injection import (
    MU_EARTH_M3_S2, R_EARTH_M, InjectionPlan, InjectionTarget, LaunchToOrbit, ParkingOrbit, parking_orbit_from_launch,
    plan_injection, verify_injection)
from orbitopt.launch.launch_injection import DEFAULT_MIN_COAST_S, LaunchInjection, LaunchSpec
from orbitopt.launch.launch_sites import get_launch_site
from orbitopt.launch.launch_vehicles import get_launch_vehicle
from orbitopt.launch.launch_windows import asymptote_from_v_inf
from orbitopt.timescales import mjd2000_to_utc_datetime

from .launch import (
    DAY_S, G0_M_S2, Closed, Launch, LaunchError, LaunchRequest, NoLaunch, Opening, assess, excess_velocity, plan_near,
    settle)
from .tour import TourQuestion

GENERATIONS, POPULATION, SEED = 60, 48, 42
"""The search effort. A quarter of the generations does not reach a 185 km circle."""
FLIGHT_S, REFINE_S = 0.25, 60.0
"""One simulated ascent and the refinement of the best one, measured on one core of a server. Only for the estimate
before a search starts; afterwards its own speed counts."""
AZIMUTH_REACH_DEG = 25.0
"""How far the search may turn from the planned launch direction. It never crosses due east, because the same
inclination is reached on both sides of it and only one side meets the plane at the planned time."""


class NoAscent(LaunchError):
    """This launch cannot be flown: there is no model of the rocket, or something that flies it is not installed."""


class NotFlown(Exception):
    """The ascent was tried and did not reach the orbit. The message says why."""


# ------------------------------------------------------------------------------------------------------ the rockets
@dataclass(frozen=True)
class AscentModel:
    """A Flight Lab vehicle that stands for a rocket of the payload tables."""

    vehicle_file: str
    name: str
    match: tuple[str, ...]
    """How well it stands for the rocket."""


ASCENT_MODELS = {
    "falcon-9": AscentModel("f9_class_public_estimate", "Falcon 9 class, public estimate", (
        "The ascent is flown by a model of a rocket like Falcon 9, built from public estimates. It is not SpaceX data, "
        "and its stage masses are uncertain by up to 15 percent.",
        "The model's first stage shuts down with propellant left, as a booster that comes back does. The payload table "
        "is for a booster that is thrown away, so the model lifts less than the table says.",
        "The model's upper stage already carries another payload that its file does not weigh separately. Yours comes "
        "on top of it, so the simulated rocket is heavier than the real one would be.",
        "The steering is a simple program with one burn of the upper stage. No limit on air pressure or acceleration "
        "was set.")),
    "falcon-9-reusable": AscentModel("f9_class_public_estimate", "Falcon 9 class (ASDS), public estimate", (
        "The ascent is flown by a model of a rocket like Falcon 9, built from public estimates. It is not SpaceX data, "
        "and its stage masses are uncertain by up to 15 percent.",
        "The model's first stage shuts down with propellant left, matching a booster recovery profile.",
        "The steering is a simple program with one burn of the upper stage. No limit on air pressure or acceleration "
        "was set.")),
    "starship": AscentModel("starship_class_public_estimate", "Starship class (Block 1), public estimate", (
        "The ascent is flown by a public-estimate reconstruction of a Starship Block 1 stack. It is not SpaceX data, "
        "and its stage masses and nose length are uncertain by 5 to 30 percent.",
        "The booster retains propellant at cutoff for return and landing; orbital refueling is not modelled.",
        "The steering is a simple program with one continuous ship burn.")),
    "ariane-64": AscentModel("ariane64_class_public_estimate", "Ariane 6 A64 class, public estimate", (
        "The ascent is flown by a public-estimate reconstruction of Ariane 6 A64. It is not official Arianespace data.",
        "The four P120C solid boosters and Vulcain 2.1 core are approximated as a thrust-stepped Stage 1 with casing "
        "jettison at T+135 s.",
        "The steering is a simple program with one burn of the Vinci upper stage.")),
    "vulcan-vc6": AscentModel("vulcan_vc6_class_public_estimate", "Vulcan Centaur VC6 class, public estimate", (
        "The ascent is flown by a public-estimate reconstruction of Vulcan Centaur VC6. It is not official ULA data.",
        "The six GEM-63XL solid boosters and BE-4 core are approximated as a thrust-stepped Stage 1 with casing "
        "jettison at T+92 s.",
        "The steering is a simple program with one burn of the Centaur V upper stage.")),
    "new-glenn": AscentModel("new_glenn_class_public_estimate", "New Glenn class, public estimate", (
        "The ascent is flown by a public-estimate reconstruction of Blue Origin New Glenn. It is not official Blue "
        "Origin data, and stage dry/propellant masses are uncertain by 8 to 15 percent.",
        "The steering is a simple program with one burn of the BE-3U upper stage.")),
    "electron": AscentModel("electron_class_public_estimate", "Electron class, public estimate", (
        "The ascent is flown by a public-estimate reconstruction of Rocket Lab Electron. It is not official Rocket Lab "
        "data.",
        "Models the two-stage Rutherford stack without the optional Curie kick stage.",
        "The steering is a simple program with one burn of the second stage.")),
}
"""Rocket of the payload tables: the vehicle that flies for it. A rocket that is not here has no ascent, because no
other one may fly under its name."""


def ascent_model(vehicle: str) -> AscentModel | None:
    return ASCENT_MODELS.get(vehicle)


def require_model(vehicle: str) -> AscentModel:
    if (model := ascent_model(vehicle)) is None:
        flown = " and ".join(get_launch_vehicle(key).name for key in ASCENT_MODELS)
        raise NoAscent(f"There is no ascent model of {get_launch_vehicle(vehicle).name}. Only {flown} can be flown. "
                       "The launch keeps its simple arc")
    return model


def require_tools() -> None:
    """Raises ``NoAscent`` when something that flies or checks an ascent is not here. The search itself would only say
    that no flight worked."""
    from importlib.util import find_spec

    from orbitopt.flightlab.adapters.opentsiolkovsky import OTBinaryMissingError, find_binary, probe_version

    problems = []
    try:
        probe_version(find_binary())
    except OTBinaryMissingError as error:
        problems.append(f"The flight solver OpenTsiolkovsky is missing: {error}")
    for package, what in (("pygmo", "searches the steering"), ("astropy", "turns the axes"),
                          ("tudatpy", "checks the orbit independently")):
        if find_spec(package) is None:
            problems.append(f"The package {package}, which {what}, is not installed")
    if problems:
        raise NoAscent("An ascent cannot be flown on this computer. " + ". ".join(problems))


def default_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 2) - 1))


def expected_seconds(workers: int, generations: int = GENERATIONS) -> float:
    return (generations + 1) * POPULATION * FLIGHT_S / workers + REFINE_S


# --------------------------------------------------------------------------------------------------------- the orbit
@dataclass(frozen=True)
class FlownOrbit(ParkingOrbit):
    """The circle that the plans use, which gives the state that was really reached at its own epoch. Whatever starts
    there and integrates, as ``verify_injection`` does, starts from the flight and not from the circle."""

    inserted: tuple[float, ...] = ()

    def state_at(self, mjd2000: float) -> np.ndarray:
        return np.array(self.inserted) if mjd2000 == self.epoch_mjd2000 else super().state_at(mjd2000)


@dataclass(frozen=True)
class Insertion:
    """Where an ascent ends, on axes that the ground has at liftoff and that stand still afterwards."""

    seconds: float
    state: tuple[float, ...]
    azimuth_deg: float
    mass_kg: float

    @classmethod
    def of(cls, run: Any, azimuth_deg: float) -> Insertion:
        from orbitopt.flightlab.checks import insertion_state

        end = insertion_state(run)
        r, v = _to_ground_axes(end["epoch_utc"], [end["position_m"]], [end["velocity_m_s"]], [end["t_s"]])
        return cls(end["t_s"], (*r[0].tolist(), *v[0].tolist()), azimuth_deg, end["mass_kg"])

    def launch(self, site: str, liftoff: float) -> LaunchToOrbit:
        """This ascent, begun at ``liftoff``, in the launch code's frame."""
        r, v = _turned(np.array([self.state[:3]]), liftoff)[0], _turned(np.array([self.state[3:]]), liftoff)[0]
        place = get_launch_site(site)
        pad = _turned(geodetic_to_ecef(place.latitude_deg, place.longitude_deg, place.altitude_m), liftoff)[0]
        up, h = r / np.linalg.norm(r), np.cross(r, v)
        h /= np.linalg.norm(h)
        node = np.array([-h[1], h[0], 0.0]) / math.hypot(h[0], h[1])
        orbit = FlownOrbit(
            altitude_km=0.001 * (1.0 / (2.0 / np.linalg.norm(r) - v @ v / MU_EARTH_M3_S2) - R_EARTH_M),
            inclination_deg=math.degrees(math.acos(h[2])),
            raan_deg=math.degrees(math.atan2(node[1], node[0])) % 360.0, epoch_mjd2000=liftoff + self.seconds / DAY_S,
            arg_latitude_deg=math.degrees(math.atan2(up @ np.cross(h, node), up @ node)) % 360.0,
            inserted=(*r.tolist(), *v.tolist()))
        pad /= np.linalg.norm(pad)
        return replace(
            parking_orbit_from_launch(site, liftoff, self.azimuth_deg), orbit=orbit, ascent_time_s=self.seconds,
            ascent_downrange_deg=math.degrees(math.acos(min(1.0, pad @ up))),
            site_offplane_deg=math.degrees(math.asin(pad @ h)))

    def plan(self, site: str, v_inf: np.ndarray, liftoff: float) -> InjectionPlan:
        """The escape burn that follows this ascent, begun at ``liftoff``."""
        rla, dla, c3 = asymptote_from_v_inf(v_inf)
        launch, target = self.launch(site, liftoff), InjectionTarget.from_c3_rla_dla(c3, rla, dla)
        return InjectionPlan(launch, target, plan_injection(launch.orbit, target, DEFAULT_MIN_COAST_S))

    def plan_in_plane(self, site: str, v_inf: np.ndarray, near: float) -> InjectionPlan:
        """The same with the liftoff, on a whole second, that brings the ascent into the plane that the simple arc has
        in the launch window closest to ``near``."""
        arc = plan_near(site, v_inf, near).launch
        off = arc.orbit.raan_deg - self.launch(site, arc.liftoff_mjd2000).orbit.raan_deg
        liftoff = arc.liftoff_mjd2000 + ((off + 180.0) % 360.0 - 180.0) * GMST_SIDEREAL_PERIOD_HOURS / 24.0 / 360.0
        return self.plan(site, v_inf, round(liftoff * DAY_S) / DAY_S)


def _to_ground_axes(epoch_utc: str, r, v, t) -> tuple[np.ndarray, np.ndarray]:
    from orbitopt.flightlab.frames import from_gcrs

    return from_gcrs(r, v, "LAUNCH_ECI", _moment(epoch_utc), t)


def _turned(vectors: np.ndarray, liftoff: float) -> np.ndarray:
    """From the axes of the ground at ``liftoff`` to the launch code's frame."""
    return ecef_to_eci(vectors, liftoff)


def _moment(epoch_utc: str):
    from datetime import datetime

    return datetime.fromisoformat(epoch_utc.replace("Z", "+00:00"))


def ascent_path(run: Any, liftoff: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The flown path from liftoff to the insertion in the launch code's frame: seconds, metres and metres a second."""
    from orbitopt.flightlab.checks import insertion_state

    end = insertion_state(run)
    stages = sorted((track for track in run.tracks if re.fullmatch(r"stage\d+", track.body_id)),
                    key=lambda track: track.t_s[0])
    rows: list[tuple] = []
    for track in stages:  # each stage takes over from the one below it
        rows = [row for row in rows if row[0] < track.t_s[0]]
        rows += zip(track.t_s, track.position_m, track.velocity_m_s)
    t, r, v = zip(*(row for row in rows if row[0] <= end["t_s"]))
    r, v = _to_ground_axes(end["epoch_utc"], r, v, t)
    return np.array(t), _turned(r, liftoff), _turned(v, liftoff)


# -------------------------------------------------------------------------------------------------------- the flight
@dataclass(frozen=True)
class Ascent:
    """A flown and accepted ascent, and the launch and route that begin with it."""

    model: AscentModel
    launch: Launch
    run: Any
    insertion: Insertion
    gates: tuple[dict, ...]
    books: dict
    problems: tuple[str, ...]
    """Why the mission does not work although the ascent does. Empty when it works."""


Progress = Callable[[str, int, int], None]
"""The step (``searching``, ``refining`` or ``checking``), and how many of how many flights the search has done."""


def fly_ascent(question: TourQuestion, x: Sequence[float], before: float, request: LaunchRequest, liftoff: float,
               folder: Path, *, generations: int = GENERATIONS, workers: int = 1,
               progress: Progress = lambda step, done, total: None) -> Ascent:
    """Fly the launch that ``launch_tour`` planned for the route ``x`` at ``liftoff`` (UTC, MJD2000) and settle the
    route again from the orbit that was reached. ``before`` is the route's cost without a launch.

    The accepted flight is left in ``folder / "ascent"``, a run that Flight Lab can open, and so is the best attempt
    when none is accepted. Raises ``NoAscent`` before anything flies, or ``NotFlown``."""
    model = require_model(request.vehicle)
    require_tools()
    site, x = request.site, tuple(map(float, x))
    planned = plan_near(site, excess_velocity(question.definition.evaluate(x), x[0]), liftoff).launch
    program, vehicle, insertion = _search(model, request, planned, folder, generations, workers, progress)
    progress("checking", 0, 0)
    try:
        opening = settle(question, x, lambda v_inf, near: insertion.plan_in_plane(site, v_inf, near), liftoff)
        liftoff = opening.plan.launch.liftoff_mjd2000
        plane = plan_near(site, excess_velocity(opening.flown, opening.x[0]), liftoff).launch
        run, target = _fly(plane, liftoff, program, vehicle, folder / "ascent")
        gates = grade(run, target)
        if failed := [gate["problem"] for gate in gates if not gate["passed"]]:
            raise NotFlown("The ascent flew but was not accepted. " + ". ".join(failed))
        insertion = Insertion.of(run, insertion.azimuth_deg)
        opening = settle(question, opening.x, lambda v_inf, _near: insertion.plan(site, v_inf, liftoff), liftoff)
    except (Closed, NoLaunch) as problem:
        raise NotFlown(f"The ascent flew, but no route follows it: {problem}") from None
    launch = _launch(question, before, request, opening)
    books = stage_books(vehicle, run, insertion.mass_kg, request.payload_kg,
                        float(np.linalg.norm(launch.injection.verification.delta_v_m_s)), launch.rocket)
    return Ascent(model, launch, run, insertion, tuple(gates), books, (*launch.problems, *books["problems"]))


def _launch(question: TourQuestion, before: float, request: LaunchRequest, opening: Opening) -> Launch:
    plan = opening.plan
    verified = verify_injection(plan)
    rla, dla = plan.target.rla_dla_deg
    injection = LaunchInjection(LaunchSpec(request.site, None, request.payload_kg), plan.burn.c3_km2_s2, rla, dla,
                                [], None, plan, verified)
    # The plane of a flown ascent need not contain the pad, and ``grade`` has judged it.
    checks = {name: passed for name, passed in verified.report["status"]["checks"].items()
              if name != "launch.site_in_plane"}
    return assess(question, before, request, opening, injection, checks)


def _search(model: AscentModel, request: LaunchRequest, planned: LaunchToOrbit, folder: Path, generations: int,
            workers: int, progress: Progress) -> tuple[list, Path, Insertion]:
    """The steering that reaches the planned altitude and inclination with the most propellant left."""
    from orbitopt.flightlab.adapters.opentsiolkovsky import AttitudePoint
    from orbitopt.flightlab.guidance.ascent_param import GuidanceError
    from orbitopt.flightlab.optimize.run import OptimizeAbort, optimize_ascent
    from orbitopt.flightlab.vehicle_source import data_root

    heading, total, place = planned.azimuth_deg, (generations + 1) * POPULATION, folder / "search"
    azimuth = ((heading - AZIMUTH_REACH_DEG, min(90.0, heading + AZIMUTH_REACH_DEG)) if heading <= 90.0 else
               (max(90.0, heading - AZIMUTH_REACH_DEG), heading + AZIMUTH_REACH_DEG))
    for old in (place, folder / "ascent"):
        shutil.rmtree(old, ignore_errors=True)
    progress("searching", 0, total)
    try:
        found = optimize_ascent(
            _target(planned, planned.liftoff_mjd2000, in_plane=False),
            data_root() / "vehicles" / f"{model.vehicle_file}.yaml", place, objective="reserve",
            payload_kg=request.payload_kg, seed=SEED, generations=generations, population=POPULATION, workers=workers,
            refly=False, run_recovery=False, derive_window=False, sensitivity_offsets_s=None, azimuth_deg=azimuth,
            progress=lambda flights: progress(*(("searching", flights, total) if flights < total else
                                                ("refining", total, total))))
    except (OptimizeAbort, GuidanceError) as error:
        raise NotFlown(f"No ascent reached an orbit: {error}") from None
    run = found["run"]
    if not found["optimizer_converged"]:
        place.rename(folder / "ascent")
        missed = [gate["problem"] for gate in grade(run, None) if not gate["passed"]]
        raise NotFlown(f"The best of {found['evaluations']:,} simulated ascents does not reach the orbit. "
                       + ". ".join(missed))
    with (place / "attitude_program.csv").open(encoding="utf-8", newline="") as file:
        program = [AttitudePoint(**{name: float(value) for name, value in row.items()}) for row in csv.DictReader(file)]
    vehicle = folder / "vehicle.yaml"
    shutil.copyfile(place / "vehicle" / "vehicle.yaml", vehicle)
    shutil.rmtree(place)
    return program, vehicle, Insertion.of(run, found["decision_vector"]["launch_azimuth_deg"])


def _fly(plane: LaunchToOrbit, liftoff: float, program: list, vehicle: Path, directory: Path) -> tuple[Any, Any]:
    from orbitopt.flightlab.contract import write_run
    from orbitopt.flightlab.simulate import simulate
    from orbitopt.flightlab.target_export import save_target

    target = _target(plane, liftoff, in_plane=True)
    run = simulate(target, vehicle, directory, attitude_program=program, run_recovery=False)
    run = replace(run, verification=replace(run.verification, optimizer_converged=True))
    write_run(directory, run)
    save_target(target, directory.parent / "target.yaml")  # where Flight Lab looks for the target of a run
    return run, target


def _target(planned: LaunchToOrbit, liftoff: float, *, in_plane: bool) -> Any:
    """The planned parking orbit as a Flight Lab target at ``liftoff``. Without ``in_plane`` any plane will do."""
    from orbitopt.flightlab.frames import itrs_to_gcrs_matrix
    from orbitopt.flightlab.target_export import build_target

    orbit, moment = planned.orbit, mjd2000_to_utc_datetime(liftoff)
    normal = np.array(itrs_to_gcrs_matrix(moment)) @ eci_to_ecef(orbit.normal_at(orbit.epoch_mjd2000), liftoff)[0]
    altitude, inclination = 1000.0 * orbit.altitude_km, math.degrees(math.acos(normal[2]))
    try:
        target = build_target(planned.site_id, altitude, altitude, inclination, date_utc=liftoff)
    except ValueError as error:
        raise NotFlown(f"The planned orbit cannot be a target for the ascent: {error}") from None
    if not in_plane:
        return target
    return replace(target, target_orbit=replace(
        target.target_orbit, raan_deg=math.degrees(math.atan2(normal[0], -normal[1])) % 360.0,
        epoch_utc=target.mission.epoch_utc), assumptions=(
            *(text for text in target.assumptions if "target plane unconstrained" not in text),
            "The plane is the one that the departure of an interplanetary route needs. The liftoff is timed for it"))


GATES = {
    "insertion-above-atmosphere": ("Lowest point above the atmosphere", 0.001, "km"),
    "insertion-periapsis-within-tolerance": ("Lowest altitude", 0.001, "km"),
    "insertion-apoapsis-within-tolerance": ("Highest altitude", 0.001, "km"),
    "insertion-inclination-within-tolerance": ("Inclination, axes of 2000", 1.0, "deg"),
    "insertion-raan-within-tolerance": ("Ascending node, axes of 2000", 1.0, "deg"),
    "liftoff-thrust-to-weight": ("Thrust over weight at liftoff", 1.0, ""),
}


def grade(run: Any, target: Any) -> list[dict]:
    """Flight Lab's own gates for ``run``, unchanged: every mission constraint, the injection check of ``mission.
    launch_pipeline`` and the independent re-flight. Without ``target``, for a search that failed, only the constraints."""
    from orbitopt.flightlab import checks
    from orbitopt.mission.launch_pipeline import injection_verification

    band = {"insertion-periapsis-within-tolerance": 0.001 * checks.DEFAULT_ORBIT_ALTITUDE_TOLERANCE_M,
            "insertion-apoapsis-within-tolerance": 0.001 * checks.DEFAULT_ORBIT_ALTITUDE_TOLERANCE_M,
            "insertion-inclination-within-tolerance": checks.DEFAULT_INCLINATION_TOLERANCE_DEG,
            "insertion-raan-within-tolerance": checks.RAAN_TOLERANCE_DEG}
    rows, verdict = [], run.verification
    for check in verdict.checks:
        if check.id in checks.CONSTRAINT_CHECK_IDS:
            name, scale, unit = GATES.get(check.id, (check.id.replace("-", " ").capitalize(), 1.0, check.unit))
            value, limit = (None if number is None else scale * float(number) for number in (check.value, check.limit))
            found = "nothing" if value is None else f"{value:,.2f} {unit}".strip()
            allowed = (f"{limit:,.2f} ± {band[check.id]:g} {unit}" if check.id in band else
                       f"at least {limit:,.0f} {unit}")
            rows.append({"name": name, "passed": check.passed, "found": found, "allowed": allowed.strip(),
                         "problem": f"{name} is {found} and should be {allowed.strip()}"})
    if target is None:
        return rows
    if verdict.mission_constraints_passed is not True and all(row["passed"] for row in rows):
        rows.append(_verdict_row("All mission constraints", False, "Flight Lab did not pass the mission constraints"))
    injection = injection_verification(run, target)
    rows.append(_verdict_row("Orbit elements against the target", injection["passed"],
                             f"The orbit elements miss the target: {', '.join(injection['reason_codes'])}"))
    rows.append(_verdict_row(
        "Orbit flown again by another program", verdict.physics_verified is True,
        "The independent program did not check the orbit" if verdict.physics_verified is None else
        "The orbit drifts when an independent program flies it"))
    return rows


def _verdict_row(name: str, passed: bool, problem: str) -> dict:
    return {"name": name, "passed": passed, "found": "yes" if passed else "no", "allowed": "yes", "problem": problem}


# -------------------------------------------------------------------------------------------------------- the masses
def stage_books(vehicle: Path, run: Any, mass_kg: float, payload_kg: float, escape_m_s: float,
                rocket: Mapping[str, Any]) -> dict:
    """What the model has in the parking orbit against what the escape burn takes, and the public table beside it.

    ``most_payload_kg`` keeps the whole mass in the parking orbit and trades propellant for payload. Two searches whose
    payloads were 5,500 kg apart reached masses 0.6 percent apart, so that is a fair first estimate. It is not a limit
    of the model: 150 generations instead of 60 left 1,200 kg more on the way to Venus and Mars."""
    import yaml

    from orbitopt.flightlab.checks import insertion_state

    stage = yaml.safe_load(vehicle.read_text(encoding="utf-8"))["stages"][-1]
    isp, end = float(stage["engine"]["isp_vac_s"]), insertion_state(run)["t_s"]
    shed = {event.body_id for event in run.events if event.data.get("ot_event") == "jettison" and event.t_s <= end}
    dropped = sum(track.mass_kg[0] for track in run.tracks if track.body_id in shed)
    empty = float(stage["mass_dry_kg"]) - payload_kg - dropped  # the flown file has the payload in its empty mass
    propellant = mass_kg - empty - payload_kg
    after = mass_kg * math.exp(-escape_m_s / (isp * G0_M_S2))
    most, table = after - empty, rocket["max_payload_kg"]
    problems = []
    if payload_kg > most:
        problems.append(
            f"The simulated rocket cannot do the escape burn with {payload_kg:,.0f} kg. It has {propellant:,.0f} kg of "
            f"propellant left in the parking orbit, and the burn of {escape_m_s:,.0f} m/s takes "
            f"{mass_kg - after:,.0f} kg. After this ascent about {max(0.0, most):,.0f} kg would work"
            + (f", and the public table says {table:,.0f} kg" if table is not None else "")
            + ". A longer search may find an ascent that leaves more")
    return {"mass_in_orbit_kg": mass_kg, "empty_stage_kg": empty, "payload_kg": payload_kg,
            "propellant_left_kg": propellant, "escape_propellant_kg": mass_kg - after, "isp_s": isp,
            "most_payload_kg": most, "table_payload_kg": table, "problems": problems}
