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
from orbitopt.solve.orbit import launch_to_orbit  # noqa: E402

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
