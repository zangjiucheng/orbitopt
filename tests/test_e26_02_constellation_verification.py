"""E26-02: independent verification and scaling of E26-01 constellation stages.

The reference computations live in
``benchmarks/bench_e26_02_constellation_verification.py`` and deliberately
do not reuse ``orbitopt.constellation.propagation``: closed-form central
angle for access, a bisection-Kepler / rotation-matrix transcription for
positions, and fine-sample counting (no intervals) for coverage. The
committed record is ``benchmarks/results/e26-02/verification.json``.
"""
from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from orbitopt.constellation import (ConstellationGeometry, ConstellationPlanner,
                                    CoverageGrid, CoverageStage, GroundPoint, Scale,
                                    access_intervals)

REPO = Path(__file__).resolve().parents[1]
CAMPAIGN = REPO / "benchmarks" / "results" / "e26-02" / "verification.json"


@pytest.fixture(scope="module")
def bench():
    path = REPO / "benchmarks" / "bench_e26_02_constellation_verification.py"
    spec = importlib.util.spec_from_file_location("bench_e26_02", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO / "src"))
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------------------------ analytical
def test_analytical_psi_max_endpoints(bench):
    # Zenith threshold sees only the point itself; horizon threshold is acos(Re/r).
    assert bench.analytical_psi_max_deg(550.0, 90.0) == pytest.approx(0.0)
    assert bench.analytical_psi_max_deg(550.0, 0.0) == pytest.approx(
        math.degrees(math.acos(6371.0088 / 6921.0088)))


def test_access_edges_match_analytical_overhead_pass(bench):
    g = ConstellationGeometry(num_planes=1, satellites_per_plane=1,
                              inclination_deg=0.0, altitude_km=550.0)
    intervals = access_intervals(g, 0, GroundPoint("site-1", 0.0, 0.0),
                                 -600.0, 600.0, 30.0, 10.0)
    start, end = bench.analytical_overhead_edges(g, 10.0, -600.0, 600.0)
    assert len(intervals) == 1
    assert intervals[0].start_s == pytest.approx(start, abs=0.5)
    assert intervals[0].end_s == pytest.approx(end, abs=0.5)
    assert intervals[0].max_elevation_deg == pytest.approx(90.0, abs=0.1)


# ------------------------------------------------------------------ independent
def test_positions_match_independent_transcription(bench):
    from orbitopt.constellation import satellite_position_km
    g = ConstellationGeometry(num_planes=2, satellites_per_plane=3, inclination_deg=53.0,
                              altitude_km=550.0, eccentricity=0.05,
                              argument_of_perigee_deg=40.0, phase_offset=1, raan0_deg=10.0)
    for index in range(g.satellite_count):
        for t in (0.0, 123.4, 3600.0):
            lib = satellite_position_km(g, index, t)
            ref = bench.independent_position_km(g, index, t)
            assert math.sqrt(sum((a - b) ** 2 for a, b in zip(lib, ref))) < 1e-6


def test_coverage_matches_independent_fine_sampling(bench):
    stage = CoverageStage(stage_id="t-eq", geometry=ConstellationGeometry(
        num_planes=1, satellites_per_plane=1, inclination_deg=0.0),
        scale=Scale(0.0, 900.0, 30.0),
        grid=CoverageGrid(-30.0, 30.0, -30.0, 30.0, 30.0, 30.0))
    artifact = ConstellationPlanner().plan_coverage(stage, provenance="test")
    reference = {r["point_id"]: r for r in bench.independent_coverage(stage, 2.0)}
    for cell in artifact.cells:
        ref = reference[cell.point_id]
        assert abs(cell.covered_fraction - ref["covered_fraction"]) <= 0.01
        assert cell.max_multiplicity == ref["max_multiplicity"]
        assert cell.meets_requirement == ref["meets_requirement"]
    # Polar cells are beyond the 10-degree central-angle reach: never covered.
    assert next(c for c in artifact.cells if c.lat_deg == 30.0).covered_fraction == 0.0


def test_longest_below_required_spans_events_at_multiplicity_two():
    # Regression: _union_stats used to reset the below-required run at every
    # interval event, reporting 2558.75 s for a cell that is never doubly
    # covered over the whole 3600 s window.
    stage = CoverageStage(stage_id="t-mult", geometry=ConstellationGeometry(
        num_planes=1, satellites_per_plane=2, inclination_deg=0.0),
        scale=Scale(0.0, 3600.0, 30.0),
        grid=CoverageGrid(0.0, 0.0, 0.0, 0.0, 10.0, 10.0), required_multiplicity=2)
    cell = ConstellationPlanner().plan_coverage(stage, provenance="test").cells[0]
    assert cell.max_multiplicity == 1
    assert cell.meets_requirement is False
    assert cell.longest_uncovered_s == pytest.approx(3600.0, abs=1e-9)


# ------------------------------------------------------------------ scaling logic
def test_fit_exponent_recovers_linear_scaling(bench):
    rows = [{"sweep": "satellites", "x": x, "min_s": 0.1 * x} for x in (1.0, 2.0, 4.0, 8.0)]
    assert bench.fit_exponent(rows, "satellites") == pytest.approx(1.0)


def test_scaling_verdict_flags_superlinear_growth(bench):
    linear = [{"sweep": "cells", "x": float(x), "min_s": 0.1 * x, "median_s": 0.1 * x,
               "estimated_evaluations": 100 * x} for x in (1, 2, 4)]
    assert bench.scaling_verdict(linear)["distributed_recommended"] is False
    superlinear = [{"sweep": "cells", "x": float(x), "min_s": 0.1 * x * x,
                    "median_s": 0.1 * x * x, "estimated_evaluations": 100 * x}
                   for x in (1, 2, 4)]
    verdict = bench.scaling_verdict(superlinear)
    assert verdict["exponents"]["cells"] == pytest.approx(2.0)
    assert verdict["distributed_recommended"] is True


# ------------------------------------------------------------------ committed record / CLI
def test_committed_verification_record_passes():
    assert CAMPAIGN.is_file(), "run benchmarks/bench_e26_02_constellation_verification.py first"
    doc = json.loads(CAMPAIGN.read_text(encoding="utf-8"))
    assert doc["format"] == "orbitopt-e26-02-verification-1.0"
    assert doc["verdict"]["status"] == "PASS"
    assert doc["verification_passed"] == doc["verification_total"] > 0
    assert all(r["passed"] for r in doc["verification"])
    assert doc["scaling_verdict"]["distributed_recommended"] is False
    for exponent in doc["scaling_verdict"]["exponents"].values():
        assert 0.7 <= exponent <= 1.4


def test_quick_benchmark_cli_end_to_end(tmp_path):
    out = tmp_path / "quick.json"
    result = subprocess.run(
        [sys.executable, "benchmarks/bench_e26_02_constellation_verification.py",
         "--quick", "--out", str(out)],
        cwd=REPO, env={"PYTHONPATH": str(REPO / "src"), "PATH": "/usr/local/bin:/usr/bin:/bin"},
        capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["verdict"]["status"] == "PASS"
