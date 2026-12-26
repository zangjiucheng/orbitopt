"""M-04: the unified launch pipeline (window -> ascent optimization ->
injection verification). ``test_solve_orbit`` covers its command.

The window-infeasible and input-error paths need no compute stack and run
anywhere. The stages that fly use the recorded FL-004 stub (same fixture as
the FL-001/FL-201/FL-202 tests); because the recorded flight misses the
apoapsis band, the stub pipeline must come back NOT converged with a written
report -- the "no fake success" criterion. The end-to-end tests that need
pygmo (and would converge only with the real binary) are marked ``slow``."""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import pytest

from orbitopt.mission import launch_pipeline as lp
from orbitopt.hifi.report import read_report, validate_report

FIX = Path(__file__).parent / "fixtures" / "flightlab" / "opentsiolkovsky"
REPO = Path(__file__).resolve().parents[1]
VEHICLE = REPO / "src" / "orbitopt" / "data" / "flightlab" / "vehicles" / "synthetic_two_stage.yaml"
HAS_PYGENO = importlib.util.find_spec("pygmo") is not None


@pytest.fixture
def stub(monkeypatch, tmp_path):
    path = tmp_path / "otcli"
    shutil.copy(FIX / "stub_cli.py", path)
    path.chmod(0o755)
    monkeypatch.setenv("ORBITOPT_OPENTSIOLKOVSKY", str(path))
    monkeypatch.setenv("OT_STUB_FIXTURE", str(FIX / "synthetic_out"))
    monkeypatch.setenv("OT_STUB_SRC", str(REPO / "src" / "orbitopt"))
    return path


def _run(**kw):
    kw.setdefault("site", "kourou")
    kw.setdefault("vehicle", "synthetic_two_stage")
    kw.setdefault("orbit", "400x400@51.6")
    kw.setdefault("date_utc", "2026-11-10")
    return lp.run_launch_pipeline(**kw)


# --- inputs and window selection (no compute stack) ---------------------------

def test_unknown_site_is_an_input_error(tmp_path):
    with pytest.raises(KeyError):
        _run(out_dir=tmp_path / "o", site="nowhere-ville")


def test_missing_vehicle_file_is_an_input_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="not found"):
        _run(out_dir=tmp_path / "o", vehicle="/nope/two_stage.yaml")


def test_vehicle_name_resolves_against_the_packaged_catalog():
    assert lp.resolve_vehicle("synthetic_two_stage") == VEHICLE


def test_inclination_below_site_latitude_is_window_infeasible(tmp_path):
    result = _run(out_dir=tmp_path / "o", orbit="400x400@3.0")
    assert result.status == lp.STATUS_WINDOW_INFEASIBLE
    assert not result.ok
    assert result.reason_codes == ("WINDOW_INFEASIBLE",)
    assert "latitude" in result.message or "infeasible" in result.message
    report = json.loads((tmp_path / "o" / "launch.verification.json").read_text())
    validate_report(report)
    assert report["kind"] == "launch-pipeline"
    assert report["status"]["result"] == "failed"
    assert report["status"]["checks"]["window.selected"] is False
    assert report["targets"]["pipeline_status"] == lp.STATUS_WINDOW_INFEASIBLE
    assert report["targets"]["window"] is None and report["targets"]["injection"] is None


def test_target_orbit_elements_are_the_gate_b_altitude_checks_in_element_form():
    from orbitopt.flightlab.checks import EARTH_RADIUS_M
    from orbitopt.flightlab.target_export import build_target

    target = build_target("kourou", 400e3, 500e3, 51.6, date_utc="2026-11-10")
    el = lp.target_orbit_elements(target)
    assert el["semi_major_axis_m"] == pytest.approx(EARTH_RADIUS_M + 450e3)
    assert el["eccentricity"] == pytest.approx(100e3 / (2 * el["semi_major_axis_m"]))
    assert el["inclination_deg"] == pytest.approx(51.6)
    assert el["raan_deg"] is None


# --- pipeline with the recorded stub flight -----------------------------------

@pytest.mark.slow
@pytest.mark.skipif(not HAS_PYGENO, reason="ascent optimization needs pygmo (conda-forge)")
def test_stub_pipeline_is_honest_and_writes_the_full_record(tmp_path, stub):
    out = tmp_path / "o"
    result = _run(out_dir=out, generations=4, population=8, local=False,
                  refly=False, timeout_s=120.0)
    # the recorded flight misses the apoapsis band: a red verdict is required
    assert result.status in (lp.STATUS_OPTIMIZATION_NOT_CONVERGED,
                             lp.STATUS_INJECTION_OUT_OF_TOLERANCE)
    assert not result.ok and result.message
    assert (out / "target.yaml").is_file() and (out / "ascent" / "manifest.json").is_file()
    report = read_report(result.report_path)
    validate_report(report)
    assert report["status"]["result"] == "failed"
    targets = report["targets"]
    assert targets["pipeline_status"] == result.status
    assert targets["window"]["liftoff_epoch_utc"]
    inj = targets["injection"]
    # check ids are bare names; tolerances carry their unit, like the
    # error block (delta_semi_major_axis_m, ...) and the failure message
    for check, tol in (("semi_major_axis", "semi_major_axis_m"),
                       ("eccentricity", "eccentricity"),
                       ("inclination", "inclination_deg"),
                       ("raan", "raan_deg")):
        assert check in inj["checks"] and tol in inj["tolerance"]
    assert all(err is not None for err in (inj["error"]["delta_semi_major_axis_m"],
                                           inj["error"]["delta_eccentricity"],
                                           inj["error"]["delta_inclination_deg"]))
    assert report["status"]["checks"]["injection.semi_major_axis_within_tolerance"] \
        == inj["checks"]["semi_major_axis"]


@pytest.mark.parametrize("site, inclination, south", [
    ("vandenberg", 97.6, True), ("wenchang", 42.0, True), ("cape-canaveral", 51.6, False), ("kourou", 98.0, False)])
def test_a_site_that_launches_to_the_south_is_searched_there(site, inclination, south):
    from orbitopt.flightlab.target_export import build_target
    from orbitopt.launch.launch_sites import get_launch_site

    window = lp._southward(site, build_target(site, 2e5, 2e5, inclination, date_utc="2028-11-14"))
    assert (window is not None) == south
    if south:
        assert window[0] >= 90.0
        assert get_launch_site(site).inclination_for_azimuth(sum(window) / 2) == pytest.approx(inclination, abs=5.0)
