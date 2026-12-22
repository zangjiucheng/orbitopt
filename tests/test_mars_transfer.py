"""Checks for the Earth->Mars transfer mission (scenes.builders.mars_transfer): fast,
compute-free schema-validation tests for the mars-transfer mission-config
kind, plus @pytest.mark.slow end-to-end tests that run the real
porkchop-screen + PSO-optimized Lambert transfer and the tudatpy TCM/MOI
targeting (verify.mars_insertion), matching test_geo_raising.py's split.

This mission ends at Mars orbit insertion, not a landing -- see
docs/mars_mission_plan.md and scenes/builders/mars_transfer.py's module docstring for why.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from orbitopt.pipeline.mission_config import (
    is_valid_mission_config,
    known_kinds,
    load_mission_config,
    validate_mission_config,
)
from orbitopt.scenes.scene_format import validate_scene

FIXTURE = Path(__file__).parent / "fixtures" / "mars_transfer_config.yaml"

MINIMAL_CONFIG = {
    "schemaVersion": "1.0",
    "mission": {"id": "mars-transfer", "title": "Mars probe", "kind": "mars-transfer"},
    "output": {"scene_file": "scenes/mars-transfer.json"},
}


def test_known_kinds_lists_mars_transfer():
    assert "mars-transfer" in known_kinds()


def test_minimal_config_validates():
    validate_mission_config(MINIMAL_CONFIG)  # must not raise
    assert is_valid_mission_config(MINIMAL_CONFIG)


def test_fixture_config_loads_and_validates():
    config = load_mission_config(FIXTURE)
    assert config["mission"]["kind"] == "mars-transfer"


def test_unknown_top_level_field_is_invalid():
    broken = copy.deepcopy(MINIMAL_CONFIG)
    broken["mision"] = {}  # typo
    assert not is_valid_mission_config(broken)


def test_missing_output_section_is_invalid():
    broken = copy.deepcopy(MINIMAL_CONFIG)
    del broken["output"]
    assert not is_valid_mission_config(broken)


def test_launch_window_dates_must_be_year_month_day_triples():
    broken = copy.deepcopy(MINIMAL_CONFIG)
    broken["launch_window"] = {"start_date": [2026, 9], "end_date": [2027, 2, 1]}  # too short
    assert not is_valid_mission_config(broken)


@pytest.mark.slow
def test_build_scene_from_config_produces_a_valid_scene():
    from orbitopt.pipeline.mission_config import build_scene_from_config

    config = load_mission_config(FIXTURE)
    scene = build_scene_from_config(config)
    validate_scene(scene)
    assert scene["id"] == config["mission"]["id"]
    assert [b["id"] for b in scene["bodies"]] == ["sun", "earth", "mars", "spacecraft"]


@pytest.mark.slow
def test_full_mission_pipeline_end_to_end():
    """Runs the real porkchop-screen + PSO-optimized transfer, the real
    tudatpy TCM targeter, and the real MOI capture-burn targeter -- checks
    the exported scene is physically sane (captured, not escaping; periapsis
    inside Mars's SOI; events present and ordered) and that the one
    continuous heliocentric trail is actually continuous at both phase
    boundaries (no double-back-in-time jump, the exact class of bug found
    and fixed during development -- see docs/mars_mission_plan.md)."""
    from orbitopt.verify.report import pop_from_scene
    from orbitopt.scenes.builders.mars_transfer import _build_mars_mission

    # _build_mars_mission is compute_and_export_mars_mission minus the step
    # that drops the attached verification reports, which are checked below.
    scene = _build_mars_mission(seed=1, pop_size=64, generations=40)
    reports = pop_from_scene(scene)
    validate_scene(scene)

    spacecraft = scene["bodies"][-1]
    assert spacecraft["id"] == "spacecraft"
    info = {row["label"]: row["value"] for row in spacecraft["info"]}

    # Captured orbit is a real, bound ellipse (e < 1), not an escape/miss.
    captured = info["Captured orbit"]
    e = float(captured.split("e=")[1])
    assert 0.0 <= e < 1.0

    events = scene["timeline"]["events"]
    labels = [e["label"] for e in events]
    assert labels == [
        "Liftoff",
        "Parking-orbit insertion",
        "TMI burn",
        "Earth-SOI exit",
        "Trajectory-correction maneuver",
        "Mars-SOI entry / approach",
        "Mars orbit insertion",
    ]
    times = [e["time"] for e in events]
    assert times == sorted(times)  # events are chronological

    moi_event = events[-1]
    assert "Mission ends here" in moi_event["note"]  # honest about not modeling landing

    # MOI's target periapsis is Mars radius + 500 km by default (see
    # MARS_TCM_TARGET_PERIAPSIS_KM); the TCM targeter isn't guaranteed to
    # fully converge, so allow generous slack, but the achieved periapsis
    # must still land comfortably inside Mars's sphere of influence
    # (~577,000 km) -- otherwise the whole premise of a "captured" orbit
    # would be physically meaningless.
    moi_dv = float(info["MOI delta-v"].split()[0])
    assert 0.0 < moi_dv < 5000.0

    # --- Trail continuity across the three propagated phases ---
    trail = spacecraft["trail"]
    positions = np.array(trail["positions"])
    times_days = np.array(trail["times"])
    assert np.all(np.diff(times_days) >= 0)  # never runs backward in time

    # The Earth-SOI-exit / Trajectory-correction-maneuver event marks the
    # phase1->cruise handoff; the spacecraft position there is the *same*
    # physical point in both phases (Earth-relative state + Earth's own
    # heliocentric position, vs. the cruise leg's own start state), so the
    # nearest trail sample to that event time should show ~zero position
    # jump to its neighbor once resolved to that instant.
    soi_exit_time = next(e["time"] for e in events if e["label"] == "Earth-SOI exit")
    idx = int(np.argmin(np.abs(times_days - soi_exit_time)))
    if 0 < idx < len(positions) - 1:
        # a genuine seam has (near-)zero gap; a coasting sample doesn't
        gap_before = np.linalg.norm(positions[idx] - positions[idx - 1])
        gap_after = np.linalg.norm(positions[idx + 1] - positions[idx])
        assert min(gap_before, gap_after) < 1000.0

    # No sample-to-sample jump anywhere in the trail should exceed what's
    # physically plausible for heliocentric cruise speed (Earth's own
    # orbital speed, ~30 km/s, is close to the fastest this mission ever
    # moves) times the largest gap between consecutive samples, with
    # generous headroom for the faster near-Mars hyperbolic segment.
    dt_s = np.diff(times_days) * 86400.0
    dist_km = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    implied_speed_km_s = np.divide(dist_km, dt_s, out=np.zeros_like(dist_km), where=dt_s > 0)
    assert np.all(implied_speed_km_s < 100.0)  # generous ceiling; a real bug measured >1000 km/s here

    # Velocities ride along (km/day) for Hermite playback, and every burn
    # (TMI, TCM, MOI) is a pre-/post-burn pair at one time: same position,
    # a velocity jump -- the interpolation-segment break.
    velocities = np.array(trail["velocities"])
    assert velocities.shape == positions.shape
    pairs = np.flatnonzero(np.diff(times_days) == 0.0)
    jumps = [k for k in pairs if np.linalg.norm(velocities[k + 1] - velocities[k]) > 1.0]
    assert len(jumps) >= 2  # TMI and MOI at least (a TCM can be near zero)
    for k in jumps:
        assert np.linalg.norm(positions[k + 1] - positions[k]) < 1.0
    # Hermite velocities agree with the sampled chords where samples are dense.
    mid = np.flatnonzero((dt_s > 0) & (dt_s < 3600.0))
    chord_v = (positions[mid + 1] - positions[mid]) / np.diff(times_days)[mid, None]
    mean_v = 0.5 * (velocities[mid] + velocities[mid + 1])
    assert np.median(np.linalg.norm(chord_v - mean_v, axis=1) / np.linalg.norm(mean_v, axis=1)) < 1e-2

    # The *flown* periapsis (located under full perturbed propagation) must
    # hit the TCM's periapsis target, not merely the fixed-time aim distance:
    # the old position-only targeter flew ~250 km low for this window, and
    # under Mars's surface for the 2020 window.
    from orbitopt.scenes.builders.mars_transfer import MARS_RADIUS_KM, MARS_TCM_TARGET_PERIAPSIS_KM

    altitude_km = float(moi_event["note"].split("(")[1].split(" km altitude")[0].replace(",", ""))
    assert abs(altitude_km - (MARS_TCM_TARGET_PERIAPSIS_KM - MARS_RADIUS_KM)) < 50.0

    # Every verification stage (TCM + MOI) passes.
    assert {r["kind"] for r in reports} == {"mars-tcm", "mars-orbit-insertion"}
    for r in reports:
        assert r["status"]["passed"], (r["kind"], r["status"]["checks"])


@pytest.mark.slow
def test_moi_conservation_check_uses_the_integrated_gm():
    """Regression: the MOI report's two-body conservation check used SPICE's
    Mars GM while tudat integrated with its own (~1.9e-8 relative apart),
    which on an eccentric capture orbit reads as ~1e-7 energy drift and
    failed the 1e-8 tolerance on every run."""
    from orbitopt.verify.mars_insertion import verify_mars_orbit_insertion
    from orbitopt.verify.tudat_propagate import body_gravitational_parameter

    mu = body_gravitational_parameter("Mars")
    rp_m = 3889.5e3
    v_p = np.sqrt(2600.0 ** 2 + 2.0 * mu / rp_m)  # v_inf = 2.6 km/s hyperbola at periapsis
    moi = verify_mars_orbit_insertion(
        np.array([rp_m, 0.0, 0.0]), np.array([0.0, v_p, 0.0]),
        periapsis_km=3889.5, apoapsis_km=3889.5 + 20000.0, arrival_epoch_et=666482578.0,
    )
    tb = moi.report["propagations"][0]["conservation"]["two_body_reference"]
    assert tb["energy_rel_drift_max"] < 1e-9
    assert moi.report["status"]["passed"], moi.report["status"]["checks"]


@pytest.mark.slow
def test_compute_and_export_mars_mission_zero_arg_call_matches_built_in():
    """The 'mars' built-in mission (missions.py) calls
    compute_and_export_mars_mission() with no arguments -- confirm that
    zero-arg call actually produces a valid, correctly-titled, correctly-
    scoped scene, since this is what `orbitopt view mars` runs."""
    from orbitopt.scenes.builders.mars_transfer import compute_and_export_mars_mission

    scene = compute_and_export_mars_mission()
    validate_scene(scene)
    assert scene["id"] == "mars-transfer"
    assert scene["title"] == "Mars — Earth to Orbit Insertion"
    assert "not a landing" in scene["subtitle"]
