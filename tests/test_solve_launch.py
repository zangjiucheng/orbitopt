"""A finished tour launched from a real site: times that agree, masses, and one scene from liftoff to arrival."""
import json
import math
import shutil
import sys
from datetime import datetime, timedelta

import numpy as np
import pytest

from orbitopt.launch.injection import parking_orbit_from_launch
from orbitopt.launch.launch_sites import default_launch_sites
from orbitopt.launch.launch_vehicles import get_launch_vehicle, known_vehicles
from orbitopt.scenes.builders.tour_launch import joins
from orbitopt.scenes.scene_format import read_scene
from orbitopt.solve.commands import read, solve_tour
from orbitopt.solve.launch import (
    LaunchError, LaunchRequest, NoLaunch, depart_at, openings, plan_launch, rocket_limits)
from orbitopt.solve.launch_commands import compare_tour, launch_tour, read_launches
from orbitopt.solve.tour import QuestionError, TourQuestion

pytestmark = pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="no sandbox on this platform")

VENUS_MARS = ({"planets": ["earth", "venus", "mars"], "launch_from": "2034-06-01", "launch_to": "2034-09-30"},
              [12628.61077197713, 133.63879405262463, 213.13868770226745])
MARS = ({"planets": ["earth", "mars"], "launch_from": "2028-10-01", "launch_to": "2029-03-01"},
        [10555.726793458245, 301.93559919809223])
JUPITER = ({"planets": ["earth", "venus", "earth", "earth", "jupiter"], "launch_from": "2027-01-01",
            "launch_to": "2029-12-31"},
           [10094.234512988107, 245.8538734038001, 60.19763244578895, 619.8751229843535, 1813.4556094231466])
STEEP = (MARS[0], [10622.1, 305.6])
"""It leaves 62 degrees from the equator, too steep for Cape Canaveral."""
EARTH_MU, PARKING_RADIUS_KM, TDB_AHEAD_S = 398600.4418, 6378.137 + 185.0, 69.184


def make(folder, route, **changes):
    """A finished answer whose solver already knows the route."""
    data, x = route
    question = TourQuestion.from_dict({**data, "effort": "quick", **changes})
    solve_tour(question, folder, solver=f"def solve(problem):\n    return {list(x)!r}\n")
    return folder


@pytest.fixture(scope="module")
def venus_mars(tmp_path_factory):
    return make(tmp_path_factory.mktemp("launch") / "evm", VENUS_MARS)


@pytest.fixture(scope="module")
def launched(venus_mars):
    return launch_tour(venus_mars, LaunchRequest("wenchang", "long-march-5", 3000))


def question_of(route, **changes):
    return TourQuestion.from_dict({**route[0], **changes}), route[1]


# --- the launch and the route agree -----------------------------------------------------------------------------

def test_the_route_departs_when_the_rocket_leaves_its_parking_orbit(launched):
    launch = launched["launch"]
    assert launched["works"] and abs(launch["mismatch_s"]) <= launch["tolerance_s"] == 1.0
    liftoff, burn = map(datetime.fromisoformat, (launch["liftoff_utc"], launch["escape_burn_utc"]))
    departure = datetime.fromisoformat(launched["route"]["events"][0]["date"])
    assert (burn - liftoff).total_seconds() == pytest.approx(launch["ascent_time_s"] + launch["coast_s"], abs=1.5)
    assert abs((departure - burn).total_seconds() - TDB_AHEAD_S) < 2.5  # both are printed to the second
    before = datetime.fromisoformat(launched["before"]["departure"])
    assert timedelta(hours=9) < before - departure < timedelta(hours=13)  # the gap that the second solve closes


@pytest.mark.parametrize("route", [VENUS_MARS, MARS, JUPITER], ids=["venus-mars", "mars", "jupiter"])
def test_every_site_agrees_on_every_route(route):
    question, x = question_of(route)
    before = question.definition.evaluate(x).total_dv_m_s
    for site in default_launch_sites():
        for opening in openings(question, x, site.id):
            assert opening.settled and abs(opening.mismatch_s) <= 1.0
            score = question.problem().score(opening.x)
            assert score.valid and score.objective == pytest.approx(opening.flown.total_dv_m_s)
            assert before - 1.0 < score.objective


def test_solving_again_for_the_same_departure_loses_nothing():
    for route in (VENUS_MARS, MARS, JUPITER):
        question, x = question_of(route)
        again = depart_at(question, x[0], x[1:])
        assert question.definition.evaluate(again).total_dv_m_s < question.definition.evaluate(x).total_dv_m_s + 0.05


def test_the_new_route_passes_the_same_checks_and_the_answer_is_untouched(venus_mars, launched):
    assert launched["check"]["reflight"]["result"] == launched["check"]["planets"]["result"] == "passed"
    assert all(launched["launch"]["checks"].values())
    kept = {path: path.read_bytes() for path in venus_mars.rglob("*") if path.is_file()}
    launch_tour(venus_mars, LaunchRequest("wenchang", "long-march-5", 3000))
    assert {path: path.read_bytes() for path in venus_mars.rglob("*") if path.is_file()} == kept
    assert read(venus_mars)["answer"]["route"]["x"] == VENUS_MARS[1]


def test_the_escape_burn_has_the_energy_that_c3_asks_for(launched):
    launch = launched["launch"]
    circular = math.sqrt(EARTH_MU / PARKING_RADIUS_KM)
    burn = 1000 * (math.sqrt(launch["c3_km2_s2"] + 2 * circular**2) - circular)
    assert launch["escape_burn_m_s"] == pytest.approx(burn, abs=5.0)  # the flown burn also allows for the flat Earth
    assert launch["excess_speed_m_s"] == pytest.approx(1000 * math.sqrt(launch["c3_km2_s2"]))
    assert launched["route"]["total_dv_m_s"] == pytest.approx(
        launch["excess_speed_m_s"] + sum(event["burn_m_s"] for event in launched["route"]["events"][1:]))


# --- launches that do not work ----------------------------------------------------------------------------------

def test_rounds_that_run_out_are_not_called_agreement():
    question, x = question_of(VENUS_MARS)
    launch = plan_launch(question, x, LaunchRequest("wenchang", "long-march-5", 3000), max_rounds=1)
    assert not launch.opening.settled and abs(launch.opening.mismatch_s) > 3600
    assert "do not agree" in launch.problems[0]


def test_a_route_that_gets_much_dearer_is_not_called_agreement():
    legs = [[days - 0.001, days + 0.001] for days in JUPITER[1][1:]]  # the flybys cannot make up for the new departure
    question, x = question_of(JUPITER, leg_days=legs)
    launch = plan_launch(question, x, LaunchRequest("wenchang", "falcon-heavy", 1500))
    assert launch.opening.settled and "m/s more when it departs with this launch" in launch.problems[0]


@pytest.mark.parametrize("site, vehicle, payload, reason", [
    ("wenchang", "long-march-5", 9000, "9,000 kg is too heavy"),
    ("jiuquan", "long-march-3b", 1000, "it can wait 30 min"),
])
def test_what_the_rocket_cannot_do_is_a_problem_and_has_no_scene(venus_mars, site, vehicle, payload, reason):
    record = launch_tour(venus_mars, LaunchRequest(site, vehicle, payload))
    assert not record["works"] and record["scene"] is None and any(reason in text for text in record["problems"])


def test_a_c3_outside_the_table_has_no_payload_figure(tmp_path):
    record = launch_tour(make(tmp_path / "jupiter", JUPITER), LaunchRequest("kourou", "falcon-9", 500))
    assert not record["works"] and record["rocket"]["max_payload_kg"] is None
    assert "covers -2 to 60" in record["problems"][0]


def test_a_light_payload_below_the_table_is_fine(venus_mars):
    assert launch_tour(venus_mars, LaunchRequest("kourou", "falcon-heavy", 50))["works"]


def test_no_window_is_said_and_kept(tmp_path):
    steep = make(tmp_path / "steep", STEEP)
    record = launch_tour(steep, LaunchRequest("cape-canaveral", "falcon-heavy", 500))
    assert not record["works"] and record["launch"] is None and "no launch window" in record["problems"][0]
    assert read_launches(steep)["launches"][0]["problems"] == record["problems"]


def test_a_launch_outside_the_days_of_the_question_is_refused():
    question, x = question_of(MARS, launch_from="2028-11-25", launch_to="2028-11-25")
    for site in ("baikonur", "vandenberg", "kourou"):
        try:
            found = openings(question, x, site)
        except NoLaunch as problem:
            assert "Allow more launch days" in str(problem)
        else:
            assert all(question.definition.launch_window[0] <= o.x[0] <= question.definition.launch_window[1]
                       for o in found)


def test_an_answer_that_cannot_be_launched_says_why(tmp_path):
    away = {"planets": ["venus", "mars"], "launch_from": "2030-01-01", "launch_to": "2030-12-31"}
    question = TourQuestion.from_dict({**away, "effort": "quick"})
    solver = "def solve(problem):\n    return [(a + b) / 2 for a, b in zip(problem.lower, problem.upper)]\n"
    solve_tour(question, tmp_path / "away", solver=solver)
    with pytest.raises(LaunchError, match="starts at Venus"):
        launch_tour(tmp_path / "away", LaunchRequest("kourou", "falcon-heavy", 500))
    with pytest.raises(LaunchError, match="starts at Venus"):
        compare_tour(tmp_path / "away")
    old = TourQuestion.from_dict({"planets": ["earth", "mars"], "launch_from": "1964-11-01", "launch_to": "1965-01-01"})
    with pytest.raises(LaunchError, match="after 1972"):
        openings(old, [(low + high) / 2 for low, high in zip(old.problem().lower, old.problem().upper)], "kourou")


def test_a_bad_request_names_every_bad_field():
    with pytest.raises(QuestionError) as refused:
        LaunchRequest("atlantis", "saturn-v", -1, isp_s=math.nan)
    assert set(refused.value.problems) == {"site", "vehicle", "payload_kg", "isp_s"}
    with pytest.raises(QuestionError, match="payload_kg: is missing"):
        LaunchRequest.from_dict({"site": "kourou", "vehicle": "falcon-9"})
    assert LaunchRequest.from_dict({"site": "kourou", "vehicle": "falcon-9", "payload_kg": 5}).isp_s == 320.0


# --- masses and the comparison ----------------------------------------------------------------------------------

def test_the_masses_follow_the_burns_after_the_escape(launched):
    (venus, mars), burns = launched["masses"], [event["burn_m_s"] for event in launched["route"]["events"][1:]]
    assert venus["mass_after_kg"] == pytest.approx(3000 * math.exp(-burns[0] / (320 * 9.80665)))
    assert mars["mass_after_kg"] == pytest.approx(3000 * math.exp(-sum(burns) / (320 * 9.80665)))
    rocket, table = launched["rocket"], get_launch_vehicle("long-march-5").max_payload(launched["launch"]["c3_km2_s2"])
    assert 0 < rocket["rotation_loss_m_s"] < 60 and 0.95 * table < rocket["max_payload_kg"] < table  # nearly due east
    assert {source["provenance"] for source in launched["rocket"]["sources"]} == {"public_estimate"}


def test_the_payload_falls_with_the_help_of_earths_rotation():
    launch = parking_orbit_from_launch
    east, polar = launch("wenchang", 10000.0, 90.0), launch("wenchang", 10000.0, 180.0)
    table = get_launch_vehicle("long-march-5").max_payload(9.0)
    home = rocket_limits("long-march-5", 9.0, 600.0, east)
    assert home["rotation_loss_m_s"] == pytest.approx(0) and home["max_payload_kg"] == pytest.approx(table)
    # Due south the rocket gives the whole orbital speed, and also stops its own eastward motion.
    speed, ground = 1000 * math.sqrt(EARTH_MU / PARKING_RADIUS_KM), 438.3
    away = rocket_limits("long-march-5", 9.0, 600.0, polar)
    assert away["rotation_loss_m_s"] == pytest.approx(math.hypot(speed, ground) - (speed - ground), abs=0.1)
    escape = 2 * EARTH_MU / PARKING_RADIUS_KM
    same = (math.sqrt(9.0 + escape) + away["rotation_loss_m_s"] / 1000) ** 2 - escape
    assert away["max_payload_kg"] == pytest.approx(get_launch_vehicle("long-march-5").max_payload(same))
    assert rocket_limits("falcon-9", 9.0, 600.0, launch("kourou", 10000.0, 90.0))["rotation_loss_m_s"] < 0


def test_the_loss_never_reads_the_table_beyond_its_ends():
    polar = parking_orbit_from_launch("wenchang", 10000.0, 180.0)
    beyond = rocket_limits("long-march-5", 39.0, 600.0, polar)
    assert beyond["max_payload_kg"] is None and "less from Earth's rotation" in beyond["problems"][0]
    better = rocket_limits("falcon-9", -2.0, 600.0, parking_orbit_from_launch("kourou", 10000.0, 90.0))
    assert better["max_payload_kg"] == 5200 and not better["problems"]


def test_a_comparison_from_older_tables_is_made_again(venus_mars, tmp_path):
    folder = tmp_path / "copy"
    shutil.copytree(venus_mars, folder)
    compare_tour(folder)
    kept = folder / "launches" / "options.json"
    record = json.loads(kept.read_text())
    assert read_launches(folder)["options"] == record
    kept.write_text(json.dumps({**record, "tables": "older"}))
    assert read_launches(folder)["options"] is None


def test_every_payload_table_names_a_known_site():
    assert all(get_launch_vehicle(key).reference_site in default_launch_sites() for key in known_vehicles())


def test_the_comparison_covers_everything_and_matches_the_launch(venus_mars, launched):
    sites = {site["site"]: site for site in compare_tour(venus_mars)["sites"]}
    assert list(sites) == [site.id for site in default_launch_sites()]
    options = {option["vehicle"]: option for option in sites["wenchang"]["vehicles"]}
    assert list(options) == known_vehicles()
    chosen = options["long-march-5"]
    assert chosen["liftoff"] == launched["launch"]["liftoff_utc"] and chosen["problems"] == []
    assert chosen["max_payload_kg"] == pytest.approx(launched["rocket"]["max_payload_kg"], abs=0.5)
    assert read_launches(venus_mars)["options"]["sites"][0]["site"] == "cape-canaveral"


def test_an_answer_from_before_has_no_launches(tmp_path):
    (tmp_path / "old").mkdir()
    assert read_launches(tmp_path / "old") == {"launches": [], "options": None}


# --- the scene --------------------------------------------------------------------------------------------------

def test_the_scene_is_continuous_from_the_pad_to_the_target(launched):
    scene = read_scene(launched["scene"])
    rows = joins(scene)
    assert rows == launched["joins"] and [row["to"] for row in rows] == [
        "Ascent, a simple arc", "Parking orbit", "Escape from Earth", "Leg 1: Earth to Venus", "Leg 2: Venus to Mars"]
    assert max(abs(row["time_s"]) for row in rows) < 1e-3 and max(row["position_km"] for row in rows) < 0.01
    speeds = {row["to"]: row["velocity_m_s"] for row in rows}
    assert speeds["Parking orbit"] < 0.1
    assert speeds["Escape from Earth"] == pytest.approx(launched["launch"]["escape_burn_m_s"], abs=0.1)
    assert speeds["Leg 1: Earth to Venus"] == pytest.approx(launched["edge"]["correction_m_s"], abs=0.1)

    bodies = {body["id"]: body for body in scene["bodies"]}
    trail = bodies["spacecraft"]["trail"]
    times, places = np.array(trail["times"]), np.array(trail["positions"])
    assert times[0] == 0.0 and np.all(np.diff(times) > -1e-9)
    assert times[-1] == pytest.approx(scene["timeline"]["max"])
    moved, seconds = np.linalg.norm(np.diff(places, axis=0), axis=1), 86400 * np.diff(times)
    assert np.all(moved <= 60.0 * seconds + 0.01)  # never faster than any speed of this flight
    assert math.dist(bodies["mars"]["trail"]["positions"][-1], places[-1]) < 1.0


def test_a_broken_join_would_be_measured(launched):
    scene = read_scene(launched["scene"])
    trail = next(body for body in scene["bodies"] if body["id"] == "spacecraft")["trail"]
    first = next(i for i, time in enumerate(trail["times"]) if time > scene["timeline"]["phases"][2]["end"] - 1e-9)
    for place in trail["positions"][first + 1:]:
        place[0] += 500.0
    assert joins(scene)[3]["position_km"] == pytest.approx(500.0)


def test_the_ascent_is_between_the_ground_and_the_parking_orbit_and_called_simple(launched):
    scene = read_scene(launched["scene"])
    bodies = {body["id"]: body for body in scene["bodies"]}
    trail, end = bodies["spacecraft"]["trail"], scene["timeline"]["phases"][0]["end"]
    count = trail["times"].index(end) + 1
    earth, ascent = bodies["earth"]["trail"], {key: values[:count] for key, values in trail.items()}
    centre = np.array([np.interp(ascent["times"], earth["times"], np.array(earth["positions"])[:, i])
                       for i in range(3)]).T
    height = np.linalg.norm(np.array(ascent["positions"]) - centre, axis=1)
    assert 6350 < height[0] < 6385 and np.all(np.diff(height) > -5) and height[-1] == pytest.approx(6563.1, abs=5)
    assert "not a flown one" in scene["timeline"]["events"][0]["note"] and "not a flown one" in scene["subtitle"]
    assert bodies["earth"]["radius"] == pytest.approx(6378.137)
    assert scene["initialView"]["faceLockBodyId"] == "earth"
    assert scene["timeline"]["referenceEpochEt"] == pytest.approx(
        (datetime.fromisoformat(launched["launch"]["liftoff_utc"]) - datetime(2000, 1, 1, 12)).total_seconds()
        + TDB_AHEAD_S, abs=1.5)


# --- the command ------------------------------------------------------------------------------------------------

def test_the_command_exits_with_what_happened(venus_mars, capsys):
    from orbitopt.cli import build_parser

    def command(*words):
        args = build_parser().parse_args(["solve", "launch", str(venus_mars), *words])
        with pytest.raises(SystemExit) as ended:
            args.handler(args)
        return ended.value.code, capsys.readouterr()

    code, said = command("--site", "wenchang", "--vehicle", "long-march-5", "--payload-kg", "3000", "--json")
    assert code == 0 and json.loads(said.out)["works"]
    code, said = command("--site", "wenchang", "--vehicle", "long-march-5", "--payload-kg", "9000")
    assert code == 1 and "DOES NOT WORK" in said.out and "too heavy" in said.out
    code, said = command("--site", "wenchang")
    assert code == 2 and "vehicle: is missing" in said.err
    code, said = command("--payload-kg", "5000")
    assert code == 0 and "wenchang" in said.out and "public estimates" in said.out
