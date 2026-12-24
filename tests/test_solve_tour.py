"""A tour from its question to a checked route on disk, without a window."""
import json
import math
import signal
import subprocess
import sys
import time

import numpy as np
import pytest

from orbitopt.evolve.problems.cassini1 import CASSINI1
from orbitopt.evolve.problems.gravity_assist import planet_state
from orbitopt.solve import verify
from orbitopt.solve.commands import AnswerError, default_name, read, solve_tour
from orbitopt.solve.search import SeedResult, agreement, best
from orbitopt.solve.tour import FIRST_DAY, LAST_DAY, PLANETS, QuestionError, TourQuestion, epoch, moment
from orbitopt.solve.tour import sphere_of_influence_km

sandboxed = pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="no sandbox on this platform")
CASSINI = {"planets": ["earth", "venus", "venus", "earth", "jupiter", "saturn"],
           "launch_from": "1997-04-07", "launch_to": "1999-12-31"}
BEST_KNOWN_CASSINI1 = (-789.8117, 158.302027105278, 449.385873819743, 54.7489684339665, 1024.36205846918,
                       4552.30796805542)
MARS = {"planets": ["earth", "mars"], "launch_from": "2028-10-01", "launch_to": "2029-03-01", "effort": "quick"}
# Any program with the interface will do. This one answers at once.
MIDDLE = "def solve(problem):\n    return [(a + b) / 2 for a, b in zip(problem.lower, problem.upper)]\n"


# --- the question -----------------------------------------------------------------------------------------------

def test_a_short_question_is_completed_and_survives_json():
    question = TourQuestion.from_dict({**CASSINI, "planets": [" Earth", "VENUS", *CASSINI["planets"][2:]]})
    assert question.planets == CASSINI1.sequence and len(question.leg_days) == 5
    assert TourQuestion.from_dict(json.loads(json.dumps(question.to_dict()))) == question


def test_the_defaults_contain_esas_cassini1():
    definition = TourQuestion.from_dict(CASSINI).definition
    assert definition.flyby_min_radius_km == pytest.approx(CASSINI1.flyby_min_radius_km)
    assert definition.arrival_pericentre_km == CASSINI1.arrival_pericentre_km
    assert definition.arrival_eccentricity == pytest.approx(CASSINI1.arrival_eccentricity, abs=1e-12)
    assert definition.evaluate(BEST_KNOWN_CASSINI1).total_dv_m_s == pytest.approx(4930.7, abs=0.1)


@pytest.mark.parametrize("change, field, hint", [
    ({"planets": ["earth", "uranus"]}, "planets", "uranus cannot be used"),
    ({"planets": ["earth"]}, "planets", "2 to 8"),
    ({"planets": "earth"}, "planets", "list"),
    ({"launch_from": "2028-13-01"}, "launch_from", "calendar date"),
    ({"launch_from": "1890-01-01"}, "launch_from", "1950-01-01 to 2100-01-01"),
    ({"launch_to": "2028-01-01"}, "launch_to", "before the first"),
    ({"launch_from": "2099-01-01", "launch_to": "2099-02-01"}, "launch_to", "Launch earlier"),
    ({"leg_days": [[300, 100]]}, "leg_days", "leg 1 (earth to mars)"),
    ({"leg_days": [[100, math.nan]]}, "leg_days", "leg 1"),
    ({"leg_days": []}, "leg_days", "1 legs"),
    ({"max_total_days": 20}, "max_total_days", "at least 78 days"),
    ({"arrival_orbit_km": [400, 300]}, "arrival_orbit_km", "in that order"),
    ({"arrival_orbit_km": [400, 9e9]}, "arrival_orbit_km", "in that order"),
    ({"planets": ["earth", "venus", "mars"], "flyby_altitude_km": [-5]}, "flyby_altitude_km", "venus"),
    ({"effort": "heroic"}, "effort", "quick, normal, thorough"),
    ({"model": "gpt"}, "model", "not part of a tour question"),
])
def test_what_the_model_cannot_do_is_refused_with_a_way_out(change, field, hint):
    with pytest.raises(QuestionError) as refused:
        TourQuestion.from_dict({**MARS, **change})
    assert set(refused.value.problems) == {field} and hint in refused.value.problems[field]


def test_the_whole_last_day_can_be_used_and_dates_come_back():
    low, high = TourQuestion.from_dict({**MARS, "launch_to": MARS["launch_from"]}).definition.launch_window
    assert (moment(low).isoformat(), moment(high).isoformat()) == ("2028-10-01T00:00:00", "2028-10-02T00:00:00")


def test_a_flight_over_the_total_limit_is_not_valid():
    question = TourQuestion.from_dict({**CASSINI, "max_total_days": 6000})
    problem = question.problem()
    late = problem.score(BEST_KNOWN_CASSINI1)
    excess = sum(BEST_KNOWN_CASSINI1[1:]) - 6000
    assert not late.valid and late.violations["flight_time_s"] == pytest.approx(86400 * excess)
    assert problem.score((*BEST_KNOWN_CASSINI1[:-1], BEST_KNOWN_CASSINI1[-1] - excess - 1)).valid


# --- how far seeds agree ----------------------------------------------------------------------------------------

def test_only_valid_seeds_count_and_disagreement_is_said():
    results = [SeedResult(0, True, 5000.0, (0.0,), 1), SeedResult(1, False, 100.0, (0.0,), 1, "too low"),
               SeedResult(2, True, 5040.0, (0.0,), 1), SeedResult(3, False, None, None, 0, "cpu_limit"),
               SeedResult(4, True, 9000.0, (0.0,), 1), SeedResult(5, True, 9100.0, (0.0,), 1)]
    assert best(results).seed == 0
    found = agreement(results)
    assert (found["seeds"], found["valid"], found["close"]) == (6, 4, 2)
    assert "A cheaper route may exist" in found["text"]
    assert "Only 1 of 2" in agreement([results[0], results[4]])["text"]
    assert "not a proof" in agreement([results[0], results[2]])["text"]
    assert best(results[1:2]) is None and "None of the 1" in agreement(results[1:2])["text"]


# --- the planet positions ---------------------------------------------------------------------------------------

def test_every_planet_is_near_its_place_in_another_ephemeris():
    pytest.importorskip("tudatpy")
    position = verify._reference_positions()
    first, last = epoch(FIRST_DAY), epoch(LAST_DAY)
    for planet in PLANETS:
        for time_ in np.linspace(first, last, 400):
            there = verify._ecliptic_of(time_) @ position(planet, float(time_))
            miss = float(np.linalg.norm(there - planet_state(planet, float(time_))[0]))
            assert miss < 0.3 * sphere_of_influence_km(planet), (planet, moment(time_))


def test_a_wrong_ephemeris_and_a_missing_one_are_both_reported(monkeypatch):
    definition = TourQuestion.from_dict(CASSINI).definition
    monkeypatch.setattr(verify, "_reference_positions", lambda: lambda planet, time_: np.zeros(3))
    assert verify.compare_planets(definition, BEST_KNOWN_CASSINI1)["result"] == "failed"

    def missing():
        raise ImportError("no tudatpy")

    monkeypatch.setattr(verify, "_reference_positions", missing)
    unchecked = verify.compare_planets(definition, BEST_KNOWN_CASSINI1)
    assert unchecked["result"] == "not_checked" and "no tudatpy" in unchecked["reason"]


# --- from the question to the directory -------------------------------------------------------------------------

@pytest.fixture(scope="module")
def cassini(tmp_path_factory):
    """ESA's best known Cassini1 vector, sent through the whole pipeline as if a solver had found it."""
    solver = f"def solve(problem):\n    return {list(BEST_KNOWN_CASSINI1)}\n"
    question = TourQuestion.from_dict({**CASSINI, "effort": "quick"})
    return solve_tour(question, tmp_path_factory.mktemp("answers") / "cassini", solver=solver)


@sandboxed
def test_esas_best_route_comes_out_with_its_published_cost_and_passes(cassini):
    route, check = cassini["answer"]["route"], cassini["check"]
    assert route["total_dv_m_s"] == pytest.approx(4930.7, abs=0.1)
    assert sum(event["burn_m_s"] for event in route["events"]) == pytest.approx(route["total_dv_m_s"])
    assert route["events"][0]["date"].startswith("1997-11-02") and route["events"][-1]["kind"] == "arrival"
    assert check["reflight"]["result"] == "passed"
    assert all(row["worst"] <= row["limit"] for row in check["reflight"]["measures"])
    assert cassini["answer"]["code"]["source"] and cassini["answer"]["not_modelled"]


@sandboxed
def test_every_leg_in_the_scene_joins_its_two_planets(cassini):
    from orbitopt.scenes.scene_format import read_scene

    scene = read_scene(cassini["scene"])
    bodies = {body["id"]: body for body in scene["bodies"]}
    times = np.concatenate(([0.0], np.cumsum(cassini["answer"]["route"]["x"][1:])))
    assert (scene["timeline"]["min"], scene["timeline"]["max"]) == (0.0, pytest.approx(times[-1]))
    for i, (start, end) in enumerate(zip(CASSINI["planets"], CASSINI["planets"][1:]), start=1):
        leg = bodies[f"leg-{i}"]["trail"]
        for planet, time_, position in ((start, times[i - 1], leg["positions"][0]),
                                        (end, times[i], leg["positions"][-1])):
            trail = bodies[planet]["trail"]
            index = int(np.argmin(np.abs(np.array(trail["times"]) - time_)))
            assert abs(trail["times"][index] - time_) < 1e-9
            assert math.dist(trail["positions"][index], position) < 1.0  # km
    colours = [body["color"] for body in scene["bodies"] if body["kind"] == "leg"]
    assert len(set(colours)) == 5
    burns = [event for event in scene["timeline"]["events"] if "vector" in event]
    for event, stated in zip(burns, (e for e in cassini["answer"]["route"]["events"] if e["burn_m_s"] >= 0.05)):
        assert math.hypot(*event["vector"]["deltaV"]) == pytest.approx(stated["burn_m_s"])


@sandboxed
def test_the_same_question_gives_the_same_answer_and_asking_again_only_reads_it(tmp_path):
    question = TourQuestion.from_dict(MARS)
    first, second = (solve_tour(question, tmp_path / name, workers=4) for name in ("a", "b"))
    assert first["seeds"] == second["seeds"] and first["answer"] == second["answer"] and len(first["seeds"]) == 8
    assert first["answer"]["agreement"]["close"] == 8
    written = (tmp_path / "a" / "answer.json").stat().st_mtime_ns
    assert solve_tour(question, tmp_path / "a")["answer"] == first["answer"]
    assert (tmp_path / "a" / "answer.json").stat().st_mtime_ns == written
    with pytest.raises(AnswerError, match="another question"):
        solve_tour(TourQuestion.from_dict({**MARS, "launch_to": "2029-02-01"}), tmp_path / "a")
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "thesis.tex").write_text("")
    with pytest.raises(AnswerError, match="something else"):
        solve_tour(question, tmp_path / "other")


@sandboxed
def test_without_a_route_the_answer_says_so_and_has_no_scene(tmp_path):
    # Halfway through its limits this tour passes Venus below the surface.
    question = TourQuestion.from_dict({"planets": ["earth", "venus", "mars"], "launch_from": "2030-01-01",
                                       "launch_to": "2030-01-01", "effort": "quick"})
    found = solve_tour(question, tmp_path / "none", solver=MIDDLE)
    assert found["finished"] and not found["answer"]["found"] and found["check"] is None and found["scene"] is None
    assert "None of the 8 searches" in found["answer"]["agreement"]["text"]


@sandboxed
def test_an_interrupted_answer_goes_on_from_its_finished_seeds(tmp_path):
    question = TourQuestion.from_dict({**CASSINI, "effort": "normal"})
    command = [sys.executable, "-m", "orbitopt", "solve", "tour", json.dumps(question.to_dict()), "-o",
               str(tmp_path / "cut"), "--workers", "4", "--json"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    seeds = tmp_path / "cut" / "seeds"
    deadline = time.monotonic() + 60
    while not list(seeds.glob("*.json")):
        assert process.poll() is None and time.monotonic() < deadline
        time.sleep(0.05)
    process.send_signal(signal.SIGINT)
    _, said = process.communicate(timeout=30)
    assert process.returncode == 130 and "goes on from here" in said and "Traceback" not in said
    kept = {path.name: path.stat().st_mtime_ns for path in seeds.glob("*.json")}
    assert 0 < len(kept) < 32 and not read(tmp_path / "cut")["finished"]
    found = solve_tour(question, tmp_path / "cut")
    assert found["finished"] and len(found["seeds"]) == 32
    assert {name: (seeds / name).stat().st_mtime_ns for name in kept} == kept


@sandboxed
def test_the_command_line_takes_flags_json_and_an_earlier_directory(tmp_path, monkeypatch, capsys):
    from orbitopt.cli import main

    def run(*arguments):
        with pytest.raises(SystemExit) as stopped:
            main(["solve", "tour", *arguments])
        return stopped.value.code, capsys.readouterr()

    monkeypatch.chdir(tmp_path)
    (tmp_path / "middle.py").write_text(MIDDLE)
    code, said = run("--planets", "earth,mars", "--launch-from", "2028-10-01", "--launch-to", "2029-03-01", "--effort",
                     "quick", "--solver", "middle.py")
    question = TourQuestion.from_dict(MARS)
    directory = f"runs/{default_name(question, MIDDLE)}"
    assert code == 0 and "re-flight  PASSED" in said.out and f"orbitopt view {directory}/scene.json" in said.out
    code, said = run(directory, "--json")
    assert code == 0 and json.loads(said.out)["question"] == question.to_dict()
    (tmp_path / "question.json").write_text(json.dumps({**MARS, "planets": ["earth", "pluto"]}))
    code, said = run("question.json")
    assert code == 2 and "pluto cannot be used" in said.err
    code, said = run("question.json", "--planets", "earth-mars", "--solver", "middle.py", "--json")
    assert code == 0 and json.loads(said.out)["directory"] == directory
