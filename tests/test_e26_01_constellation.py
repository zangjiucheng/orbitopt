"""E26-01: constellation access and coverage stages.

Covers the contracts (Walker derivation, envelope fail-closed,
JSON/schema round-trips), Keplerian propagation (circular and polar
geometry, Kepler solver), refined access intervals (overhead pass,
bisection edges, window clipping), coverage (union/multiplicity and
the all-instants requirement), planner capability, and the Qt-free
Workbench model.
"""
from __future__ import annotations

import json
import math

import pytest

from orbitopt.constellation import (
    AccessStage, ConstellationContractError, ConstellationGeometry,
    ConstellationPlanner, CoverageGrid, CoverageStage, GroundPoint,
    ResourceEnvelope, Scale, access_intervals, capability_report,
    check_stage_supported, elevation_deg, satellite_position_km,
    validate_document)
from orbitopt.viz.workbench.constellation import (ConstellationWorkbench,
                                                   stage_from_controls,
                                                   summarise_artifact)


def equatorial_single() -> ConstellationGeometry:
    return ConstellationGeometry(num_planes=1, satellites_per_plane=1,
                                 inclination_deg=0.0, altitude_km=550.0)


# ------------------------------------------------------------------ contracts
def test_walker_derives_elements_and_phase():
    g = ConstellationGeometry(num_planes=3, satellites_per_plane=4,
                              inclination_deg=53.0, altitude_km=550.0,
                              phase_offset=1, raan0_deg=10.0)
    assert g.satellite_count == 12
    first = g.satellite_elements(0)
    assert first["raan_deg"] == 10.0 and first["mean_anomaly0_deg"] == 0.0
    plane1_first = g.satellite_elements(4)
    assert plane1_first["raan_deg"] == pytest.approx(10.0 + 120.0)
    assert plane1_first["mean_anomaly0_deg"] == pytest.approx(360.0 / 12.0)  # F=1, p=1
    assert g.satellite_elements(1)["mean_anomaly0_deg"] == pytest.approx(90.0)
    with pytest.raises(ConstellationContractError):
        ConstellationGeometry(num_planes=2, satellites_per_plane=2, phase_offset=4)  # >= P*S
    with pytest.raises(ConstellationContractError):
        ConstellationGeometry(pattern="walker_star")
    with pytest.raises(ConstellationContractError):
        ConstellationGeometry(eccentricity=1.0)
    with pytest.raises(ConstellationContractError):
        g.satellite_elements(12)


def test_envelope_is_fail_closed_at_construction():
    with pytest.raises(ConstellationContractError, match="max_satellites"):
        AccessStage(stage_id="x", geometry=ConstellationGeometry(num_planes=3, satellites_per_plane=4),
                    envelope=ResourceEnvelope(max_satellites=11))
    with pytest.raises(ConstellationContractError, match="max_duration"):
        AccessStage(stage_id="x", geometry=equatorial_single(),
                    scale=Scale(0.0, 100.0, 10.0), envelope=ResourceEnvelope(max_duration_s=99.0))
    # A huge grid blows the evaluation budget even when cell count fits.
    with pytest.raises(ConstellationContractError, match="max_evaluations"):
        CoverageStage(stage_id="x", geometry=equatorial_single(),
                      grid=CoverageGrid(-30, 30, -30, 30, 1.0, 1.0),
                      envelope=ResourceEnvelope(max_grid_cells=10000, max_evaluations=1000))
    with pytest.raises(ConstellationContractError, match="min_elevation"):
        AccessStage(stage_id="x", geometry=equatorial_single(), min_elevation_deg=90.0)
    with pytest.raises(ConstellationContractError, match="end_s"):
        Scale(10.0, 10.0, 30.0)


def test_stage_and_artifact_json_round_trip_through_schema():
    stage = AccessStage(stage_id="a1", geometry=ConstellationGeometry(num_planes=2, satellites_per_plane=3),
                        scale=Scale(0.0, 600.0, 30.0))
    validate_document(stage.to_dict())
    assert AccessStage.from_dict(json.loads(json.dumps(stage.to_dict()))).to_dict() == stage.to_dict()

    artifact = ConstellationPlanner().plan_access(stage, provenance="test")
    validate_document(artifact.to_dict())
    restored = type(artifact).from_dict(json.loads(json.dumps(artifact.to_dict())))
    assert restored.to_dict() == artifact.to_dict()

    cov_stage = CoverageStage(stage_id="c1", geometry=equatorial_single(),
                              scale=Scale(0.0, 600.0, 30.0),
                              grid=CoverageGrid(-10, 10, -10, 10, 10.0, 10.0))
    validate_document(cov_stage.to_dict())
    assert CoverageStage.from_dict(json.loads(json.dumps(cov_stage.to_dict()))).to_dict() == cov_stage.to_dict()
    cov_artifact = ConstellationPlanner().plan_coverage(cov_stage, provenance="test")
    validate_document(cov_artifact.to_dict())
    assert type(cov_artifact).from_dict(json.loads(json.dumps(cov_artifact.to_dict()))).to_dict() \
        == cov_artifact.to_dict()


# ------------------------------------------------------------------ propagation
def test_circular_equatorial_position_stays_in_equator_plane():
    g = equatorial_single()
    assert satellite_position_km(g, 0, 0.0) == pytest.approx((6371.0088 + 550.0, 0.0, 0.0))
    for t in (300.0, 900.0, 3600.0):
        assert satellite_position_km(g, 0, t)[2] == pytest.approx(0.0, abs=1e-9)
    # Mean motion: quarter period moves the satellite ~90 degrees along the orbit.
    period = 2.0 * math.pi * math.sqrt((6371.0088 + 550.0) ** 3 / 398600.4418)
    x, y, _ = satellite_position_km(g, 0, period / 4.0)
    assert x == pytest.approx(0.0, abs=1.0) and y == pytest.approx(6371.0088 + 550.0, abs=1.0)


def test_polar_orbit_reaches_pole_altitude():
    g = ConstellationGeometry(num_planes=1, satellites_per_plane=1,
                              inclination_deg=90.0, altitude_km=550.0)
    period = 2.0 * math.pi * math.sqrt((6371.0088 + 550.0) ** 3 / 398600.4418)
    assert satellite_position_km(g, 0, period / 4.0)[2] == pytest.approx(6371.0088 + 550.0, abs=1.0)


def test_elevation_overhead_and_below_horizon():
    g = equatorial_single()
    point = GroundPoint("site-1", 0.0, 0.0)
    assert elevation_deg(satellite_position_km(g, 0, 0.0), point, 0.0) == pytest.approx(90.0)
    assert elevation_deg(satellite_position_km(g, 0, 3000.0), point, 3000.0) < 0.0


# ------------------------------------------------------------------ access
def test_access_interval_overhead_pass_is_refined_and_clipped():
    g = equatorial_single()
    point = GroundPoint("site-1", 0.0, 0.0)
    intervals = access_intervals(g, 0, point, 0.0, 600.0, 30.0, 10.0)
    assert len(intervals) == 1
    # Overhead at t=0, so the pass is clipped at the window start.
    assert intervals[0].start_s == 0.0
    assert 200.0 < intervals[0].end_s < 280.0
    assert intervals[0].max_elevation_deg == pytest.approx(90.0, abs=0.1)


def test_access_interval_edge_independent_of_sample_phase():
    g = equatorial_single()
    point = GroundPoint("site-1", 0.0, 0.0)
    coarse = access_intervals(g, 0, point, 0.0, 600.0, 30.0, 10.0)
    fine = access_intervals(g, 0, point, 0.0, 600.0, 7.0, 10.0)
    assert coarse[0].end_s == pytest.approx(fine[0].end_s, abs=1.0)


# ------------------------------------------------------------------ coverage
def test_coverage_equatorial_single_satellite():
    stage = CoverageStage(stage_id="c1", geometry=equatorial_single(),
                          scale=Scale(0.0, 3600.0, 60.0),
                          grid=CoverageGrid(-30.0, 30.0, -30.0, 30.0, 30.0, 30.0))
    artifact = ConstellationPlanner().plan_coverage(stage, provenance="test")
    cells = {(c.lat_deg, c.lon_deg): c for c in artifact.cells}
    assert len(cells) == 9
    assert artifact.metrics.cells_total == 9
    # The equatorial satellite covers the equatorial cells, never the polar ones.
    assert cells[(0.0, 30.0)].covered_fraction > cells[(0.0, 0.0)].covered_fraction > 0.0
    assert cells[(30.0, 0.0)].covered_fraction == 0.0
    assert cells[(30.0, 0.0)].longest_uncovered_s == pytest.approx(3600.0)
    assert artifact.metrics.cells_meeting == 0  # one hour is not full coverage
    assert artifact.metrics.mean_covered_fraction == pytest.approx(
        sum(c.covered_fraction for c in artifact.cells) / 9)


def test_coverage_multiplicity_requires_every_instant():
    # Two satellites half an orbit apart: each cell is singly covered
    # often, but never doubly covered, so multiplicity 2 meets nowhere.
    g = ConstellationGeometry(num_planes=1, satellites_per_plane=2,
                              inclination_deg=0.0, altitude_km=550.0)
    stage = CoverageStage(stage_id="c2", geometry=g, scale=Scale(0.0, 3600.0, 30.0),
                          grid=CoverageGrid(0.0, 0.0, 0.0, 0.0, 10.0, 10.0),
                          required_multiplicity=2)
    artifact = ConstellationPlanner().plan_coverage(stage, provenance="test")
    assert artifact.cells[0].max_multiplicity == 1
    assert artifact.cells[0].meets_requirement is False


# ------------------------------------------------------------------ planner / workbench
def test_capability_report_matches_stage_vocabulary():
    report = capability_report()
    assert report["stage_kinds"] == ["access", "coverage"]
    assert report["geometry_patterns"] == ["walker_delta"]
    assert "j2_and_perturbations" in report["not_modelled"]
    stage = stage_from_controls({"kind": "access"})
    check_stage_supported(stage)
    with pytest.raises(ConstellationContractError):
        check_stage_supported("not a stage")


def test_workbench_model_runs_both_kinds_without_qt():
    wb = ConstellationWorkbench()
    controls = wb.controls()
    assert controls["defaults"]["kind"] == "access"
    assert controls["envelope"]["max_satellites"] == 256
    access = wb.run({"kind": "access", "num_planes": 1, "satellites_per_plane": 1,
                     "inclination_deg": 0.0, "end_s": 600.0})
    summary = summarise_artifact(access)
    assert summary["kind"] == "access-artifact" and summary["interval_count"] == 1
    coverage = wb.run({"kind": "coverage", "num_planes": 1, "satellites_per_plane": 1,
                       "inclination_deg": 0.0, "end_s": 3600.0, "sample_step_s": 60.0,
                       "lat_step_deg": 30.0, "lon_step_deg": 30.0})
    assert summarise_artifact(coverage)["cells_total"] == 9
    with pytest.raises(ValueError, match="unknown constellation stage kind"):
        stage_from_controls({"kind": "teleport"})


@pytest.mark.parametrize("step, count", [(30, 5), (120, 2), (25, 5)])
def test_window_endpoint_counts_against_budget(step, count):
    scale = Scale(5, 105, step)
    assert scale.sample_count == count
    with pytest.raises(ConstellationContractError, match="max_evaluations"):
        AccessStage(stage_id="endpoint", geometry=equatorial_single(), scale=scale,
                    envelope=ResourceEnvelope(max_evaluations=count - 1))


def test_grid_budget_precedes_coordinate_allocation(monkeypatch):
    monkeypatch.setattr(CoverageGrid, "_axis", lambda *args: pytest.fail("allocated grid"))
    with pytest.raises(ConstellationContractError, match="max_grid_cells"):
        CoverageStage(stage_id="dense", geometry=equatorial_single(),
                      grid=CoverageGrid(-90, 90, -180, 180, 1e-9, 1e-9))


def test_high_eccentricity_kepler_negative_anomaly():
    from orbitopt.constellation.propagation import _solve_kepler

    anomaly = _solve_kepler(-0.407, 0.95)
    assert anomaly - 0.95 * math.sin(anomaly) == pytest.approx(-0.407, abs=1e-12)
