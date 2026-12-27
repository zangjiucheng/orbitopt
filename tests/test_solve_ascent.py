"""The ascent of a planned launch: flown, graded, and the route that starts from the orbit it reached.

The flights are recordings that ``stub_cli.py`` hands out whatever it is asked to fly. ``flown_out`` is a good one: the
real OpenTsiolkovsky 1.0.0 and the Falcon 9 class model with 1,500 kg, from Cape Canaveral to 185 km on the way to Venus
and Mars, with fewer rows. ``synthetic_out`` misses its orbit. The search therefore has nothing to find here; everything
after it is real."""
import json
import math
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

for package in ("pygmo", "astropy", "tudatpy"):
    pytest.importorskip(package)

from orbitopt.scenes.builders.tour_launch import joins  # noqa: E402
from orbitopt.scenes.scene_format import read_scene  # noqa: E402
from orbitopt.solve.ascent import NoAscent  # noqa: E402
from orbitopt.solve.ascent_commands import (  # noqa: E402
    ascent_folder, fly_launch, read_ascent, read_flown_launches)
from orbitopt.solve.commands import solve_tour  # noqa: E402
from orbitopt.solve.launch import LaunchError, LaunchRequest  # noqa: E402
from orbitopt.solve.launch_commands import launch_tour, read_launches  # noqa: E402
from orbitopt.solve.tour import TourQuestion  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="no sandbox on this platform")
REPO = Path(__file__).resolve().parents[1]
RECORDED = REPO / "tests" / "fixtures" / "flightlab" / "opentsiolkovsky"
VENUS_MARS = {"planets": ["earth", "venus", "mars"], "launch_from": "2034-06-01", "launch_to": "2034-09-30",
              "effort": "quick"}
ROUTE = [12628.61077197713, 133.63879405262463, 213.13868770226745]
CAPE = LaunchRequest("cape-canaveral", "falcon-9", 1500)
EARTH_MU = 398600.4418


@pytest.fixture(scope="module")
def solver(tmp_path_factory):
    """A way to choose the recording that the flight solver hands out."""
    program = tmp_path_factory.mktemp("solver") / "openTsiolkovsky-cli"
    shutil.copy(RECORDED / "stub_cli.py", program)
    program.chmod(0o755)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ORBITOPT_OPENTSIOLKOVSKY", str(program))
        patch.setenv("OT_STUB_SRC", str(REPO / "src" / "orbitopt"))

        def hand_out(recording):
            patch.setenv("OT_STUB_FIXTURE", str(RECORDED / recording))
            return program

        hand_out("flown_out")
        yield hand_out


@pytest.fixture(scope="module")
def answer(tmp_path_factory, solver):
    folder = tmp_path_factory.mktemp("ascent") / "evm"
    solve_tour(TourQuestion.from_dict(VENUS_MARS), folder, solver=f"def solve(problem):\n    return {ROUTE!r}\n")
    launch_tour(folder, CAPE)
    return folder


@pytest.fixture(scope="module")
def flown(answer):
    """The answer with a flown ascent. Tests only read it."""
    return fly_launch(answer, generations=1, workers=4)


@pytest.fixture
def copy(answer, flown, tmp_path):
    """The same, for tests that change files."""
    shutil.copytree(answer, tmp_path / "evm")
    return tmp_path / "evm"


@pytest.fixture
def planned(copy):
    """The answer with its launch, and no ascent yet."""
    shutil.rmtree(ascent_folder(copy, launch_of(copy)["name"]))
    return copy


def launch_of(directory):
    return read_launches(directory)["launches"][0]


def files(folder):
    return {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def after(text, seconds):
    return datetime.fromisoformat(text).timestamp() + seconds


# --- a flown ascent ---------------------------------------------------------------------------------------------

def test_a_flown_ascent_passes_the_gates_of_flight_lab(flown):
    assert flown["flown"] and flown["works"] and flown["problems"] == []
    assert len(flown["gates"]) == 8 and all(gate["passed"] for gate in flown["gates"])
    assert {"Ascending node, axes of 2000", "Orbit flown again by another program"} <= {
        gate["name"] for gate in flown["gates"]}
    assert "not SpaceX data" in flown["model"]["match"][0] and set(flown["model"]["match"]) < set(flown["not_modelled"])


def test_the_insertion_is_the_one_that_the_solver_reports(flown):
    summary = json.loads((RECORDED / "flown_out" / "summary.json").read_text())
    end = next(event for event in summary["events"] if event["kind"] == "burnout" and event["stage"] == 2)
    insertion = flown["insertion"]
    assert 0 <= insertion["after_liftoff_s"] - end["time_s"] <= 2  # the first row after the engine stops
    assert insertion["speed_m_s"] == pytest.approx(end["speed_inertial_mps"], abs=0.2)
    assert insertion["lowest_km"] == pytest.approx(0.001 * end["orbit"]["perigee_altitude_m"], abs=0.05)
    assert insertion["highest_km"] == pytest.approx(0.001 * end["orbit"]["apogee_altitude_m"], abs=0.05)
    assert flown["books"]["mass_in_orbit_kg"] == pytest.approx(end["mass_kg"], abs=0.01)


def test_the_route_departs_when_the_flown_rocket_leaves_its_orbit(flown):
    launch, insertion = flown["launch"], flown["insertion"]
    assert launch["agrees"] and abs(launch["mismatch_s"]) <= launch["tolerance_s"] == 1.0
    assert launch["ascent_time_s"] == insertion["after_liftoff_s"]
    burn = after(launch["liftoff_utc"], launch["ascent_time_s"] + launch["coast_s"])
    assert burn == pytest.approx(after(launch["escape_burn_utc"], 0), abs=1.5)
    assert after(flown["route"]["events"][0]["date"], -69.184) == pytest.approx(burn, abs=2.5)
    assert flown["check"]["reflight"]["result"] == flown["check"]["planets"]["result"] == "passed"
    assert all(launch["checks"].values())


def test_the_changes_compare_the_simple_arc_with_the_flight(answer, flown):
    launched, rows = launch_of(answer), {row["what"]: row for row in flown["changes"]}
    assert rows["Time to orbit"]["planned"] == 600 and rows["Time to orbit"]["flown"] == 498
    assert rows["Distance to orbit"]["planned"] == 20
    assert rows["Route total"] == {"what": "Route total", "unit": "m/s", "flown": flown["route"]["total_dv_m_s"],
                                   "planned": launched["route"]["total_dv_m_s"]}
    assert abs(rows["Route total"]["flown"] - rows["Route total"]["planned"]) < 5
    assert abs(rows["Escape burn"]["flown"] - rows["Escape burn"]["planned"]) < 30


def test_the_same_launch_gives_the_same_flight_and_nothing_else_changes(answer, flown, planned):
    assert files(answer / "launches").keys() > {answer / "launches" / f"{flown['name']}.json"}
    before = files(planned)
    again = fly_launch(planned, flown["name"], generations=1, workers=1)
    kept = files(planned)
    assert {path: kept[path] for path in before} == before
    assert {**again, "run": None, "scene": None} == {**flown, "run": None, "scene": None}  # the folder has moved
    asked = []
    assert fly_launch(planned, generations=1, progress=lambda *step: asked.append(step)) == again and asked == []


# --- the masses -------------------------------------------------------------------------------------------------

def test_the_books_say_what_the_model_can_do_beside_the_table(flown):
    books = flown["books"]
    after_burn = books["mass_in_orbit_kg"] * math.exp(-flown["launch"]["escape_burn_m_s"] / (348 * 9.80665))
    assert books["escape_propellant_kg"] == pytest.approx(books["mass_in_orbit_kg"] - after_burn)
    assert books["mass_in_orbit_kg"] == pytest.approx(
        books["empty_stage_kg"] + books["payload_kg"] + books["propellant_left_kg"])
    assert books["empty_stage_kg"] == pytest.approx(5700)  # 7,700 kg in the vehicle file with the 2,000 kg fairing
    assert books["escape_propellant_kg"] < books["propellant_left_kg"]
    assert 1500 < books["most_payload_kg"] < 0.6 * books["table_payload_kg"]


def test_a_payload_that_the_model_cannot_push_away_is_said_with_both_figures(planned):
    heavy = launch_tour(planned, LaunchRequest("cape-canaveral", "falcon-9", 3000))
    record = fly_launch(planned, heavy["name"], generations=1, workers=4)
    # The recording flew 1,500 kg, so the books miss half of this payload. It is too much even so.
    assert heavy["works"] and record["flown"] and not record["works"] and record["scene"] is None
    assert "cannot do the escape burn with 3,000 kg" in record["problems"][0]
    assert "the public table says 3,5" in record["problems"][0]
    assert read_ascent(planned, heavy)["state"] == "flown"


# --- ascents that are not flown ---------------------------------------------------------------------------------

def test_a_failed_ascent_says_why_and_can_be_looked_at(planned, solver):
    solver("synthetic_out")
    try:
        record = fly_launch(planned, generations=1, workers=4)
    finally:
        solver("flown_out")
    assert not record["flown"] and not record["works"] and record["scene"] is None and "launch" not in record
    assert "does not reach the orbit" in record["problems"][0] and "Highest altitude is" in record["problems"][0]
    assert (Path(record["run"]) / "manifest.json").exists()
    assert read_ascent(planned, launch_of(planned))["state"] == "failed"


def test_a_rocket_without_a_model_is_not_flown_as_another(planned):
    for vehicle in ("falcon-heavy", "long-march-5"):
        launched = launch_tour(planned, LaunchRequest("cape-canaveral", vehicle, 1500))
        with pytest.raises(NoAscent, match="There is no ascent model .*Only .*can be flown"):
            fly_launch(planned, launched["name"])
        assert not ascent_folder(planned, launched["name"]).exists()


def test_a_missing_solver_is_said_before_anything_is_removed(copy, flown, monkeypatch, tmp_path):
    kept = files(copy)
    monkeypatch.setenv("ORBITOPT_OPENTSIOLKOVSKY", str(tmp_path / "nowhere"))
    with pytest.raises(NoAscent, match="OpenTsiolkovsky is missing"):
        fly_launch(copy, generations=2)
    assert files(copy) == kept


def test_only_a_launch_that_works_is_flown(planned):
    with pytest.raises(LaunchError, match="has no launch atlantis"):
        fly_launch(planned, "atlantis")
    launch_tour(planned, LaunchRequest("cape-canaveral", "falcon-9", 9000))
    with pytest.raises(LaunchError, match="does not work, so its ascent is not flown"):
        fly_launch(planned)


# --- reading it again -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["ascent/verification.json", "ascent/trajectories/stage2.csv", "scene.json",
                                  "target.yaml"])
def test_a_changed_flight_is_not_shown_as_flown(copy, name):
    launched = launch_of(copy)
    assert read_ascent(copy, launched)["state"] == "flown"
    with (ascent_folder(copy, launched["name"]) / name).open("a") as file:
        file.write("\n")
    assert read_ascent(copy, launched) == {"state": "changed", "record": None, "progress": None}


def test_a_flight_without_its_record_is_not_shown_as_flown(copy):
    launched = launch_of(copy)
    (ascent_folder(copy, launched["name"]) / "ascent.json").unlink()
    assert read_ascent(copy, launched)["state"] == "none"


def test_a_launch_that_was_planned_differently_since_needs_another_flight(copy):
    path = copy / "launches" / f"{launch_of(copy)['name']}.json"
    record = json.loads(path.read_text())
    record["launch"]["liftoff_utc"] = "2034-07-31T01:40:00"
    path.write_text(json.dumps(record))
    assert read_ascent(copy, launch_of(copy))["state"] == "outdated"


def test_launches_from_before_still_open(planned):
    before = read_launches(planned)
    (launched,), options = read_flown_launches(planned)["launches"], before["options"]
    assert launched.pop("ascent") == {"state": "none", "record": None, "progress": None}
    assert before == {"launches": [launched], "options": options}


# --- the scene --------------------------------------------------------------------------------------------------

def test_the_scene_is_continuous_with_the_flown_ascent(flown):
    scene = read_scene(flown["scene"])
    rows = joins(scene)
    assert rows == flown["joins"] and [row["to"] for row in rows] == [
        "Ascent, flown", "Parking orbit", "Escape from Earth", "Leg 1: Earth to Venus", "Leg 2: Venus to Mars"]
    assert max(abs(row["time_s"]) for row in rows) < 1e-3 and max(row["position_km"] for row in rows) < 0.05
    speeds = {row["to"]: row["velocity_m_s"] for row in rows}
    assert speeds["Parking orbit"] < 0.1
    assert speeds["Escape from Earth"] == pytest.approx(flown["launch"]["escape_burn_m_s"], abs=0.1)
    note = scene["timeline"]["events"][0]["note"]
    assert "a simulated rocket flew" in note and "simple arc" not in json.dumps(scene)


def test_the_flown_ascent_in_the_scene_rises_from_the_pad(flown):
    scene = read_scene(flown["scene"])
    bodies = {body["id"]: body for body in scene["bodies"]}
    trail, end = bodies["spacecraft"]["trail"], scene["timeline"]["phases"][0]["end"]
    assert end * 86400 == pytest.approx(flown["insertion"]["after_liftoff_s"], abs=1e-3)
    count = trail["times"].index(end) + 1
    earth, times = bodies["earth"]["trail"], np.array(trail["times"][:count])
    centre = np.array([np.interp(times, earth["times"], np.array(earth["positions"])[:, i]) for i in range(3)]).T
    height = np.linalg.norm(np.array(trail["positions"][:count]) - centre, axis=1)
    assert 6350 < height[0] < 6385 and 6378 + 170 < height[-1] < 6378 + 200
    steps = np.linalg.norm(np.diff(np.array(trail["positions"][:count]) - centre, axis=0), axis=1)
    assert np.all(steps <= 8.0 * 86400 * np.diff(times) + 0.1)


# --- the command ------------------------------------------------------------------------------------------------

def command(directory, *words):
    return [sys.executable, "-m", "orbitopt", "solve", "ascent", str(directory), *words]


def environment():
    return {**os.environ, "PYTHONPATH": str(REPO / "src")}


def test_the_command_exits_with_what_happened(copy, flown, planned):
    def run(*words, **changes):
        return subprocess.run(command(planned, *words), capture_output=True, text=True, check=False, timeout=240,
                              env={**environment(), **changes})

    done = run("--generations", "1", "--workers", "2")
    assert done.returncode == 0 and "WORKS" in done.stdout and "Route total" in done.stdout
    assert "dubious" not in done.stderr
    done = run("--generations", "1", "--json")
    assert done.returncode == 0 and json.loads(done.stdout)["works"]
    missing = run("--generations", "2", ORBITOPT_OPENTSIOLKOVSKY="/nowhere")
    assert missing.returncode == 2 and missing.stderr.splitlines()[-1].startswith("error: An ascent cannot be flown")


@pytest.mark.parametrize("ending", ["SIGINT", "SIGTERM"])
def test_a_stopped_ascent_leaves_no_process_and_no_half_flight(planned, solver, tmp_path, ending):
    import signal

    slow = tmp_path / "slow"
    slow.write_text(f"#!{sys.executable}\nimport os, sys, time\nif 'run' in sys.argv: time.sleep(0.5)\n"
                    f"os.execv({str(solver('flown_out'))!r}, sys.argv)\n")
    slow.chmod(0o755)
    folder = ascent_folder(planned, launch_of(planned)["name"])
    child = subprocess.Popen(command(planned, "--workers", "3"), start_new_session=True, stderr=subprocess.PIPE,
                             text=True, env={**environment(), "ORBITOPT_OPENTSIOLKOVSKY": str(slow)})

    def group():
        listed = subprocess.run(["ps", "-A", "-o", "pid=,pgid=,stat="], capture_output=True, text=True, check=True)
        return [row for row in map(str.split, listed.stdout.splitlines())
                if row[1] == str(child.pid) and not row[2].startswith("Z")]

    try:
        deadline = time.monotonic() + 60
        while len(group()) < 5:  # the search, its workers and their simulations
            assert child.poll() is None and time.monotonic() < deadline
            time.sleep(0.2)
        time.sleep(1.0)
        assert read_ascent(planned, launch_of(planned))["state"] == "flying"
        os.kill(child.pid, getattr(signal, ending))
        _, said = child.communicate(timeout=40)
        time.sleep(0.5)
        assert child.returncode == 130 and "interrupted" in said, said[-2000:]
        assert group() == []
        assert {path.name for path in folder.iterdir()} == {".lock"}
        assert read_ascent(planned, launch_of(planned))["state"] == "none"
    finally:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
