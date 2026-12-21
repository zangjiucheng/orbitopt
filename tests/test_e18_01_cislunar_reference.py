"""E18-01: the frozen cislunar reference case.

The frozen document must load, round-trip, and re-derive every stored
derived quantity from the pinned primary inputs; the shipped negative
fixtures (invalid frame, out of coverage) must be refused. No integrator
or ephemeris backend is needed -- the freeze is a contract, not a run.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import pytest

from orbitopt.astro.frames import Frame
from orbitopt.astro.multibody import system_from_preset
from orbitopt.cislunar.reference_case import (
    COVERAGE_MJD2000,
    REFERENCE_CASE_FILE,
    REFERENCE_CASE_ID,
    CislunarReferenceCase,
    CislunarReferenceError,
    InvalidFrameError,
    OutOfCoverageError,
    load_reference_case,
    reference_case,
)

FIXTURES = Path(__file__).parent / "data" / "cislunar"


def _reference_doc() -> dict:
    return json.loads((Path(__file__).resolve().parents[1]
                       / "src" / "orbitopt" / REFERENCE_CASE_FILE).read_text())


def test_reference_case_loads_and_matches_preset():
    case = reference_case()
    assert case.case_id == REFERENCE_CASE_ID
    assert case.fixture_kind == "reference"
    preset = system_from_preset("earth-moon")
    assert case.system.preset_id == "earth-moon"
    assert case.system.primary_1.name == "Earth"
    assert case.system.primary_1.gm_km3_s2 == pytest.approx(preset.primary_1.gm_km3_s2)
    assert case.system.primary_2.gm_km3_s2 == pytest.approx(preset.primary_2.gm_km3_s2)
    assert case.system.mu == pytest.approx(preset.mu)
    assert case.system.du_km == pytest.approx(preset.du_km)
    assert case.system.tu_s == pytest.approx(preset.tu_s)
    assert case.system.vu_km_s == pytest.approx(preset.vu_km_s)
    assert case.interval.epoch_mjd2000 == 9709.0  # 2026-08-01
    assert (case.interval.t_start_tu, case.interval.t_end_tu) == (0.0, 1.0)
    assert case.initial_state.frame == "CR3BP_SYNODIC"
    assert case.initial_state.jacobi_c == 3.0
    assert case.tolerances.integrator_method == "DOP853"
    assert case.tolerances.integrator_rtol == 1e-12
    assert case.tolerances.integrator_atol == 1e-14
    assert case.tolerances.jacobi_drift == 1e-12
    assert case.tolerances.frame_round_trip == 1e-14


def test_document_round_trips_and_validates_again():
    case = load_reference_case()
    assert case.to_document() == _reference_doc()
    assert CislunarReferenceCase.from_document(case.to_document()) == case


def test_initial_state_is_l4_and_jacobi_is_recomputed():
    case = reference_case()
    mu = case.system.mu
    x, y, z, vx, vy, vz = case.initial_state.state
    assert x == pytest.approx((1.0 - 2.0 * mu) / 2.0, abs=1e-12)
    assert y == pytest.approx(math.sqrt(3.0) / 2.0, abs=1e-12)
    assert (z, vx, vy, vz) == (0.0, 0.0, 0.0, 0.0)
    assert case.initial_state.jacobi_c == pytest.approx(3.0, abs=1e-12)
    case.validate()


def test_observables_are_closed_and_unique():
    case = reference_case()
    assert [o.name for o in case.observables] == [
        "final_state", "jacobi_constant", "perilune_altitude_km", "entry_fpa_deg"]
    assert case.observable("perilune_altitude_km").tolerance == 1.0
    assert case.observable("entry_fpa_deg").unit == "deg"
    with pytest.raises(CislunarReferenceError):
        case.observable("no_such_observable")


def test_invalid_frame_fixture_is_refused():
    with pytest.raises(CislunarReferenceError) as excinfo:
        load_reference_case(FIXTURES / "e18-01-invalid-frame.json")
    assert "frame" in str(excinfo.value).lower()


def test_out_of_coverage_fixture_is_refused():
    with pytest.raises(CislunarReferenceError) as excinfo:
        load_reference_case(FIXTURES / "e18-01-out-of-coverage.json")
    assert "coverage" in str(excinfo.value).lower()


def test_require_frame_and_epoch_guards():
    case = reference_case()
    assert case.require_frame(Frame.synodic()) == "CR3BP_SYNODIC"
    assert case.require_frame("CR3BP_SYNODIC") == "CR3BP_SYNODIC"
    with pytest.raises(InvalidFrameError):
        case.require_frame(Frame.barycentric_inertial())
    with pytest.raises(InvalidFrameError):
        case.require_frame("ECLIPJ2000")
    with pytest.raises(InvalidFrameError):
        case.require_frame("NOT_A_FRAME")
    assert case.require_epoch(COVERAGE_MJD2000[0]) == COVERAGE_MJD2000[0]
    assert case.require_epoch(COVERAGE_MJD2000[1]) == COVERAGE_MJD2000[1]
    with pytest.raises(OutOfCoverageError):
        case.require_epoch(COVERAGE_MJD2000[1] + 1.0)
    with pytest.raises(OutOfCoverageError):
        case.require_epoch(COVERAGE_MJD2000[0] - 1.0)


@pytest.mark.parametrize("mutate,match", [
    (lambda d: d["system"].__setitem__("mu", 0.012), "mu"),
    (lambda d: d["system"]["units"].__setitem__("tu_s", 375190.0), "tu_s"),
    (lambda d: d["initial_state"]["state"].__setitem__(0, 0.49), "L4"),
    (lambda d: d["initial_state"].__setitem__("jacobi_c", 3.1), "jacobi"),
    (lambda d: d["initial_state"].__setitem__("frame", "CR3BP_INERTIAL"), "frame"),
    (lambda d: d["interval"].__setitem__("epoch_mjd2000", 18264.0), "coverage"),
    (lambda d: d["interval"].__setitem__("duration_tu", 2.0), "duration"),
    (lambda d: d["tolerances"].__setitem__("integrator_method", "RK23"), "one of"),
    (lambda d: d["tolerances"].__setitem__("integrator_rtol", 1e-16), "floor"),
    (lambda d: d["observables"].append(copy.deepcopy(d["observables"][0])), "non-unique"),
])
def test_tampered_documents_are_refused(mutate, match):
    doc = _reference_doc()
    mutate(doc)
    with pytest.raises(CislunarReferenceError, match=match):
        CislunarReferenceCase.from_document(doc)


def test_fixture_kind_other_than_reference_is_refused():
    doc = _reference_doc()
    doc["fixture_kind"] = "invalid_frame"
    with pytest.raises(CislunarReferenceError, match="negative fixture"):
        CislunarReferenceCase.from_document(doc)


def test_load_rejects_missing_and_malformed_files(tmp_path):
    with pytest.raises(CislunarReferenceError):
        load_reference_case(tmp_path / "does-not-exist.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(CislunarReferenceError):
        load_reference_case(bad)


def test_case_must_preregister_every_observable():
    doc = _reference_doc()
    doc["observables"] = [o for o in doc["observables"] if o["name"] == "jacobi_constant"]
    with pytest.raises(CislunarReferenceError):
        CislunarReferenceCase.from_document(doc)
    doc = _reference_doc()
    doc["observables"][0]["name"] = "foo"
    with pytest.raises(CislunarReferenceError):
        CislunarReferenceCase.from_document(doc)
