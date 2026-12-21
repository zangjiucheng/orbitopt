"""E25-02: independent verification of E25-01 conjunction observables.

The reference computations live in
``benchmarks/bench_e25_02_conjunction_verification.py`` and deliberately
do not reuse ``orbitopt.ssa.screening``'s closest-approach projection or
Simpson quadrature: dense sampling plus a parabolic fit for miss
distance, polar midpoint quadrature on a Gram-Schmidt encounter-plane
basis, fixed-seed Monte Carlo, and the isotropic closed form for Pc.
The committed record is ``benchmarks/results/e25-02/verification.json``.
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest

from orbitopt.ssa import ScreeningConfig, collision_probability, screen_conjunctions

REPO = Path(__file__).resolve().parents[1]
RECORD = REPO / "benchmarks" / "results" / "e25-02" / "verification.json"


@pytest.fixture(scope="module")
def bench():
    path = REPO / "benchmarks" / "bench_e25_02_conjunction_verification.py"
    spec = importlib.util.spec_from_file_location("bench_e25_02", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO / "src"))
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _iso(bench, sigma):
    return bench._diag_covariance((sigma, sigma, sigma))


# ------------------------------------------------------------------ independent references
def test_sampled_closest_approach_recovers_known_misses(bench):
    fresh = bench._source()
    config = ScreeningConfig(start_s=0.0, end_s=10.0)
    primary = bench._primary((7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0), _iso(bench, 100.0))
    # Head-on (zero miss), pure y offset (100 m), radial x offset (300 m).
    for state, expected in (((7.0e6, 1000.0, 0.0, 0.0, -7500.0, 0.0), 0.0),
                            ((7.0e6, 1000.0, 100.0, 0.0, -7500.0, 0.0), 100.0),
                            ((7.0e6 + 300.0, 1000.0, 0.0, 0.0, -7500.0, 0.0), 300.0)):
        secondary = bench._secondary("s", state, fresh, _iso(bench, 100.0))
        _tca, _miss, distance = bench.sampled_closest_approach(primary, secondary, config)
        assert distance == pytest.approx(expected, abs=1e-6)


def test_polar_midpoint_matches_isotropic_closed_form(bench):
    iso = _iso(bench, 100.0)
    expected = bench.pc_analytic_isotropic(10.0, math.sqrt(20000.0))
    assert expected == pytest.approx(1.0 - math.exp(-100.0 / 40000.0), rel=1e-12)
    ref = bench.pc_polar_midpoint((0.0, 0.0, 0.0), (0.0, -15000.0, 0.0), iso, iso, 10.0,
                                  radial_steps=800, angular_steps=320)
    assert ref == pytest.approx(expected, abs=1e-7)
    # A miss component along the relative velocity projects out.
    along = bench.pc_polar_midpoint((0.0, 500.0, 0.0), (0.0, -15000.0, 0.0), iso, iso, 10.0,
                                    radial_steps=800, angular_steps=320)
    assert along == pytest.approx(expected, abs=1e-7)


def test_monte_carlo_is_seeded_and_within_gate(bench):
    iso = _iso(bench, 10.0)
    args = ((0.0, 0.0, 0.0), (0.0, -15000.0, 0.0), iso, iso, 10.0)
    first = bench.pc_monte_carlo(*args, n=20_000, seed=7)
    assert bench.pc_monte_carlo(*args, n=20_000, seed=7) == first
    estimate, se = first
    library = collision_probability(miss_vector=args[0], relative_velocity=args[1],
                                    primary_covariance=args[2], secondary_covariance=args[3],
                                    hard_body_radius_m=args[4])
    assert abs(library - estimate) <= 5.0 * se + 1e-4


def test_correlated_covariance_builder_is_spd(bench):
    cov = bench._covariance_from_lower_factor(
        ((80.0, 0.0, 0.0, 0.0, 0.0, 0.0), (30.0, 90.0, 0.0, 0.0, 0.0, 0.0),
         (-20.0, 25.0, 70.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.1, 0.0, 0.0),
         (0.0, 0.0, 0.0, 0.02, 0.1, 0.0), (0.0, 0.0, 0.0, 0.0, 0.01, 0.1)))
    assert len(cov) == 36
    assert all(cov[i * 6 + j] == cov[j * 6 + i] for i in range(6) for j in range(6))
    assert cov[0] == pytest.approx(80.0 ** 2)
    assert cov[0 * 6 + 1] == pytest.approx(80.0 * 30.0)


# ------------------------------------------------------------------ screening cases
def test_reference_screening_cases_match_independent_miss(bench):
    for request in bench.reference_screening_cases():
        (encounter,) = screen_conjunctions(request).encounters
        _tca, _miss, distance = bench.sampled_closest_approach(
            request.primary, request.catalog_entries[0], request.config)
        assert encounter.miss_distance_m == pytest.approx(distance, abs=1e-4)
        assert encounter.pc_applicable
        assert 0.0 <= encounter.collision_probability <= 1.0


def test_all_reference_cases_are_civil_and_bounded(bench):
    for request in bench.reference_screening_cases():
        assert request.config.start_s == 0.0 and request.config.end_s == 10.0
        for entry in request.catalog_entries:
            assert entry.source.is_civil is True
            assert entry.source.source_kind == "public_catalog"
            assert entry.covariance is not None and entry.covariance_validity_s == 60.0


def test_zero_relative_speed_with_applicable_covariances_withholds_pc(bench):
    # Regression: this used to crash -- the screening layer withheld Pc
    # for lack of an encounter plane while EncounterEvidence required
    # pc_applicable whenever both covariances were applicable.
    fresh = bench._source()
    request = bench._request("zero-speed", bench._primary((7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0), _iso(bench, 100.0)),
                             [bench._secondary("sec-still", (7.0e6, 0.0, 50.0, 0.0, 7500.0, 0.0),
                                               fresh, _iso(bench, 100.0))])
    (encounter,) = screen_conjunctions(request).encounters
    assert encounter.miss_distance_m == pytest.approx(50.0)
    assert not encounter.pc_applicable and encounter.collision_probability is None
    assert "zero relative speed" in encounter.pc_reason
    report = screen_conjunctions(request)
    assert len(report.encounters) <= report.n_in_window <= report.n_screened


def test_clamped_tca_encounter_counts_toward_n_in_window(bench):
    # Regression: a clamped encounter published at the window edge was
    # not counted in n_in_window, so ScreeningReport rejected its own run.
    fresh = bench._source()
    request = bench._request("clamped", bench._primary((7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0), _iso(bench, 100.0)),
                             [bench._secondary("sec-passed", (7.0e6, -1000.0, 0.0, 0.0, -7500.0, 0.0),
                                               fresh, _iso(bench, 100.0))])
    report = screen_conjunctions(request)
    assert len(report.encounters) == 1
    assert report.encounters[0].tca_s == 0.0
    assert report.encounters[0].miss_distance_m == pytest.approx(1000.0)
    assert len(report.encounters) <= report.n_in_window <= report.n_screened


def test_run_verification_quick_passes(bench):
    rows = bench.run_verification(quick=True)
    assert rows and all(r["passed"] for r in rows), [r for r in rows if not r["passed"]]


# ------------------------------------------------------------------ committed record / CLI
def test_committed_verification_record_passes():
    assert RECORD.is_file(), "run benchmarks/bench_e25_02_conjunction_verification.py first"
    doc = json.loads(RECORD.read_text(encoding="utf-8"))
    assert doc["format"] == "orbitopt-e25-02-verification-1.0"
    assert doc["verdict"]["status"] == "PASS"
    assert doc["verification_passed"] == doc["verification_total"] > 0
    assert all(r["passed"] for r in doc["verification"])
    assert doc["provenance"]["quick"] is False
    checks = {r["check"] for r in doc["verification"]}
    assert {"miss_distance_sampled_parabolic", "pc_polar_midpoint", "pc_monte_carlo",
            "pc_analytic_isotropic", "pc_withheld"} <= checks


def test_monte_carlo_matches_strongly_correlated_covariance(bench):
    # Regression: _mc_hit previously multiplied by L.T instead of L, yielding a
    # >25-sigma error when the encounter-plane covariance is strongly correlated.
    cov = bench._covariance_from_lower_factor(
        ((100.0, 0.0, 0.0, 0.0, 0.0, 0.0),
         (0.0, 100.0, 0.0, 0.0, 0.0, 0.0),
         (95.0, 0.0, math.sqrt(100.0 ** 2 - 95.0 ** 2), 0.0, 0.0, 0.0),
         (0.0, 0.0, 0.0, 0.1, 0.0, 0.0),
         (0.0, 0.0, 0.0, 0.0, 0.1, 0.0),
         (0.0, 0.0, 0.0, 0.0, 0.0, 0.1)))
    miss = (80.0, 0.0, -80.0)
    vel = (0.0, -15000.0, 0.0)
    lib_pc = collision_probability(miss_vector=miss, relative_velocity=vel,
                                   primary_covariance=cov, secondary_covariance=cov,
                                   hard_body_radius_m=50.0)
    mid_pc = bench.pc_polar_midpoint(miss, vel, cov, cov, 50.0,
                                     radial_steps=400, angular_steps=180)
    mc_pc, se = bench.pc_monte_carlo(miss, vel, cov, cov, 50.0, n=50_000, seed=11)
    assert abs(lib_pc - mid_pc) <= 1e-6
    assert abs(lib_pc - mc_pc) <= 5.0 * se + 1e-4


def test_quick_benchmark_cli_end_to_end(tmp_path):
    out = tmp_path / "quick.json"
    pypath = os.pathsep.join(p for p in (str(REPO / "src"), os.environ.get("PYTHONPATH", "")) if p)
    env = {"PYTHONPATH": pypath, "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")}
    result = subprocess.run(
        [sys.executable, "benchmarks/bench_e25_02_conjunction_verification.py",
         "--quick", "--out", str(out)],
        cwd=REPO, env=env,
        capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["verdict"]["status"] == "PASS"
