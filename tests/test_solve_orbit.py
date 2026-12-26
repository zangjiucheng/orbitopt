"""``solve orbit``: launch into an orbit around Earth, checked by the gates of Flight Lab and shown in 3D.

The flights are the recordings of ``test_solve_ascent``: ``flown_out`` reaches 185 km at 31.9 degrees, whatever is
asked, and ``synthetic_out`` misses every orbit."""
import json
import shutil
import sys
from pathlib import Path

import pytest

for package in ("pygmo", "astropy", "tudatpy"):
    pytest.importorskip(package)

from orbitopt.cli import main  # noqa: E402
from orbitopt.hifi.report import read_report, validate_report  # noqa: E402
from orbitopt.scenes.scene_format import read_scene  # noqa: E402
from orbitopt.solve.ascent import NoAscent  # noqa: E402
from orbitopt.solve.launch import LaunchError  # noqa: E402
from orbitopt.solve.orbit import OrbitRequest, launch_to_orbit, read_orbit  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="the recorded solver is a script")
REPO = Path(__file__).resolve().parents[1]
RECORDED = REPO / "tests" / "fixtures" / "flightlab" / "opentsiolkovsky"
REACHED = ("cape-canaveral", "falcon-9", "185x185@31.9", "2034-07-29")


@pytest.fixture
def solver(tmp_path, monkeypatch):
    program = tmp_path / "openTsiolkovsky-cli"
    shutil.copy(RECORDED / "stub_cli.py", program)
    program.chmod(0o755)
    monkeypatch.setenv("ORBITOPT_OPENTSIOLKOVSKY", str(program))
    monkeypatch.setenv("OT_STUB_SRC", str(REPO / "src" / "orbitopt"))

    def hand_out(recording):
        monkeypatch.setenv("OT_STUB_FIXTURE", str(RECORDED / recording))
        return program

    hand_out("flown_out")
    return hand_out


def test_an_orbit_that_is_reached_passes_every_gate_and_opens_in_3d(solver, tmp_path):
    steps = []
    found = launch_to_orbit(*REACHED, tmp_path / "o", payload_kg=1500, generations=1,
                            progress=lambda *step: steps.append(step))
    assert found["works"] and found["problems"] == [] and found["payload_kg"] == 1500
    assert len(found["gates"]) == 7 and all(gate["passed"] for gate in found["gates"])
    assert "not SpaceX data" in found["model"]["notes"][0]
    assert read_scene(found["scene"])["flightRun"]["runId"]
    report = read_report(found["report"])
    validate_report(report)
    assert report["targets"]["pipeline_status"] == "OK"
    assert steps[0] == ("searching", 0, 96) and steps[-1][1] > 0


def test_the_folder_says_what_was_asked_and_found_and_can_move(solver, tmp_path):
    found = launch_to_orbit(*REACHED, tmp_path / "o", payload_kg=1500, generations=1)
    kept = read_orbit(tmp_path / "o")
    assert kept == {"request": OrbitRequest(*REACHED, 1500), "state": "finished", "result": found, "progress": None}
    (tmp_path / "o").rename(tmp_path / "moved")
    assert Path(read_orbit(tmp_path / "moved")["result"]["scene"]).exists()


def test_a_stopped_search_leaves_no_result_of_an_earlier_one(solver, tmp_path):
    def stop(step, done, total):
        raise KeyboardInterrupt

    launch_to_orbit(*REACHED, tmp_path / "o", payload_kg=1500, generations=1)
    with pytest.raises(KeyboardInterrupt):
        launch_to_orbit(*REACHED, tmp_path / "o", payload_kg=1500, generations=1, progress=stop)
    assert read_orbit(tmp_path / "o")["state"] == "stopped" and not (tmp_path / "o" / "scene.json").exists()


@pytest.mark.parametrize("change, said", [({"orbit": "200x200@5"}, "below the site latitude"), ({"site": "x"}, "x"),
                                          ({"orbit": "300x200@51.6"}, "swap"), ({"vehicle": "nothing"}, "nothing")])
def test_a_request_is_checked_before_it_flies(change, said):
    good = {"site": "cape-canaveral", "vehicle": "starship", "orbit": "200x200@51.6", "date": "2028-11-14"}
    OrbitRequest(**good).check()
    with pytest.raises(LaunchError, match=said):
        OrbitRequest(**{**good, **change}).check()


def test_a_missed_orbit_says_why_and_leaves_no_earlier_scene(solver, tmp_path):
    folder = tmp_path / "o"
    assert launch_to_orbit(*REACHED, folder, payload_kg=1500, generations=1)["scene"]
    solver("synthetic_out")
    found = launch_to_orbit(*REACHED, folder, payload_kg=1500, generations=1)
    assert not found["works"] and found["scene"] is None and not (folder / "scene.json").exists()
    assert any("Highest altitude is" in problem for problem in found["problems"])
    assert (Path(found["run"]) / "manifest.json").exists()


def test_an_orbit_that_the_site_cannot_reach_is_not_flown(solver, tmp_path):
    found = launch_to_orbit("kourou", "synthetic_two_stage", "400x400@3.0", "2026-11-10", tmp_path / "o")
    assert not found["works"] and found["run"] is None and found["gates"] == []
    assert "latitude" in found["problems"][0]
    assert read_report(found["report"])["targets"]["pipeline_status"] == "WINDOW_INFEASIBLE"


def test_a_wrong_request_is_said(solver, tmp_path):
    with pytest.raises(LaunchError, match="atlantis"):
        launch_to_orbit("atlantis", *REACHED[1:], tmp_path / "o")
    assert not (tmp_path / "o").exists()
    with pytest.raises(FileNotFoundError, match="long-march-5"):  # no other rocket flies under its name
        launch_to_orbit("wenchang", "long-march-5", *REACHED[2:], tmp_path / "o")


def test_a_missing_solver_is_said_before_an_earlier_flight_is_removed(solver, tmp_path, monkeypatch):
    found = launch_to_orbit(*REACHED, tmp_path / "o", payload_kg=1500, generations=1)
    monkeypatch.setenv("ORBITOPT_OPENTSIOLKOVSKY", str(tmp_path / "nowhere"))
    with pytest.raises(NoAscent, match="OpenTsiolkovsky is missing"):
        launch_to_orbit(*REACHED, tmp_path / "o")
    assert Path(found["scene"]).exists()


@pytest.mark.parametrize("recording, orbit, code, words", [
    ("flown_out", "185x185@31.9", 0, "WORKS: the ascent was flown and checked"),
    ("synthetic_out", "185x185@31.9", 1, "DOES NOT WORK"),
    ("flown_out", "nonsense", 2, "expected <peri_km>x<apo_km>@<inc_deg>")])
def test_the_command_ends_with_the_verdict(solver, tmp_path, monkeypatch, capsys, recording, orbit, code, words):
    monkeypatch.setenv("PYTHONWARNINGS", "")  # the command extends it
    monkeypatch.setattr("signal.signal", lambda *_: None)
    solver(recording)
    with pytest.raises(SystemExit) as end:
        main(["solve", "orbit", "--site", REACHED[0], "--vehicle", REACHED[1], "--orbit", orbit, "--date", REACHED[3],
              "--payload-kg", "1500", "--generations", "1", "--workers", "1", "-o", str(tmp_path / "o")])
    printed = capsys.readouterr()
    assert end.value.code == code and words in printed.out + printed.err


def test_the_result_is_named_after_the_request_and_printed_as_json(solver, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONWARNINGS", "")
    monkeypatch.setattr("signal.signal", lambda *_: None)
    with pytest.raises(SystemExit):
        main(["solve", "orbit", "--site", REACHED[0], "--vehicle", REACHED[1], "--orbit", REACHED[2], "--date",
              REACHED[3], "--payload-kg", "1500", "--generations", "1", "--workers", "1", "--json"])
    found = json.loads(capsys.readouterr().out)
    assert found["works"] and found["directory"] == "runs/orbit-cape-canaveral-falcon-9-185x185-31.9-2034-07-29-1500kg"


@pytest.mark.parametrize("old", [["launch"], ["flight", "optimize"]])
def test_the_commands_it_replaces_are_gone(old, capsys):
    with pytest.raises(SystemExit) as end:
        main([*old, "--help"])
    assert end.value.code == 2 and "invalid choice" in capsys.readouterr().err


@pytest.mark.parametrize("starts_with, fall, most", [(140_000, 0.9, 155_555), (12_000, 1.4, 8_571)])
def test_without_a_payload_it_comes_close_to_where_the_propellant_runs_out(monkeypatch, tmp_path, starts_with, fall,
                                                                           most):
    from orbitopt.solve import orbit

    flown = []

    def search(request, payload_kg, *rest):
        flown.append(payload_kg)
        left = starts_with - fall * payload_kg
        return {"works": left > 0, "payload_kg": payload_kg, "problems": []}, left

    monkeypatch.setattr(orbit, "_search", search)
    request = OrbitRequest("starbase", "starship", "200x200@26.5", "2028-11-14")
    found = orbit._fly(request, tmp_path, 1, 1, lambda *step: None)
    assert found["works"] and 0.95 * most < found["payload_kg"] < most and len(flown) == 3


def test_the_folder_keeps_the_heaviest_flight_that_works(monkeypatch, tmp_path):
    from orbitopt.solve import orbit

    flown = []

    def search(request, payload_kg, *rest):
        flown.append(payload_kg)
        return {"works": payload_kg < 7000, "payload_kg": payload_kg, "problems": []}, 10_000 - 0.5 * payload_kg

    monkeypatch.setattr(orbit, "_search", search)
    request = OrbitRequest("starbase", "starship", "200x200@26.5", "2028-11-14")
    found = orbit._fly(request, tmp_path, 1, 1, lambda *step: None)
    assert found["works"] and found["payload_kg"] == flown[-1] == 6000 and max(flown) > 7000
