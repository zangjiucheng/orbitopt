"""E26-02: independent verification and scaling of the E26-01 constellation stages.

Two halves, neither of which reuses ``orbitopt.constellation.propagation``:

* Verification. Access edges are compared with a closed form for a
  circular equatorial overhead pass (maximum central angle for an
  elevation threshold, divided by the relative satellite/ground angular
  rate). Positions are compared with an independent transcription written
  here from the orbital elements -- bisection Kepler solver, perifocal
  position rotated by explicit RAAN/inclination/argument matrices.
  Coverage is compared with a fine-sample brute-force count using that
  independent position/elevation code and no intervals at all.

* Scaling. ``plan_coverage`` is timed (min of repeats, after a warmup
  run; the min guards against shared-host load spikes, every repeat does
  the same work) while one factor at a time varies: satellite count,
  grid cells, duration, and sample step. A log-log fit per sweep checks
  that wall time grows ~linearly with the envelope's estimated evaluation count
  (``satellites * targets * samples``), and records whether a
  distributed dependency is warranted. It is not, on the measured
  numbers: the decision rule is stated in :func:`scaling_verdict`.

    PYTHONPATH=src python3 benchmarks/bench_e26_02_constellation_verification.py
    ... --quick --out /tmp/e26-02-quick.json   # smaller sweeps, for tests

Exits non-zero if any gate fails. Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from orbitopt.constellation import (  # noqa: E402
    ConstellationGeometry, ConstellationPlanner, CoverageGrid, CoverageStage,
    GroundPoint, ResourceEnvelope, Scale, access_intervals, satellite_position_km,
)

EARTH_RADIUS_KM = 6371.0088
MU_EARTH_KM3_S2 = 398600.4418
SIDEREAL_DAY_S = 86164.0905
EARTH_RATE_RAD_S = 2.0 * math.pi / SIDEREAL_DAY_S

DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "e26-02" / "verification.json"
EXPONENT_GATE = (0.7, 1.4)
LARGEST_CASE_GATE_S = 30.0
ENVELOPE_EXTRAPOLATION_GATE_S = 600.0


# ------------------------------------------------------------------ independent reference
def _kepler_bisect(mean_anomaly_rad: float, eccentricity: float) -> float:
    """Eccentric anomaly by bisection (the library uses Newton iteration)."""
    if eccentricity == 0.0:
        return mean_anomaly_rad
    m = (mean_anomaly_rad + math.pi) % (2.0 * math.pi) - math.pi
    lo, hi = -math.pi, math.pi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mid - eccentricity * math.sin(mid) - m > 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def independent_position_km(geometry: ConstellationGeometry, index: int, t_s: float):
    """ECI position from the derived elements, via perifocal rotation matrices.

    Perifocal position ``(a(cos E - e), a sqrt(1-e^2) sin E, 0)`` rotated by
    ``Rz(RAAN) . Rx(inclination) . Rz(argument of perigee + true anomaly)``,
    written out as explicit matrix products rather than the library's
    ``(cos u, sin u)`` radius form.
    """
    el = geometry.satellite_elements(index)
    a = EARTH_RADIUS_KM + el["altitude_km"]
    ecc = el["eccentricity"]
    n = math.sqrt(MU_EARTH_KM3_S2 / a ** 3)
    e_anom = _kepler_bisect(math.radians(el["mean_anomaly0_deg"]) + n * t_s, ecc)
    cos_e, sin_e = math.cos(e_anom), math.sin(e_anom)
    true_anom = math.atan2(math.sqrt(1.0 - ecc * ecc) * sin_e, cos_e - ecc)
    p = a * (cos_e - ecc)
    q = a * math.sqrt(max(1.0 - ecc * ecc, 0.0)) * sin_e
    # Rz(argument of perigee) only: (p, q) already points at true anomaly
    # from the perigee axis, so rotating by perigee + true anomaly would
    # count the anomaly twice.
    w = math.radians(el["argument_of_perigee_deg"])
    x1, y1 = math.cos(w) * p - math.sin(w) * q, math.sin(w) * p + math.cos(w) * q
    # Rx(inclination)
    inc = math.radians(el["inclination_deg"])
    y2, z2 = math.cos(inc) * y1, math.sin(inc) * y1
    # Rz(RAAN)
    o = math.radians(el["raan_deg"])
    return (math.cos(o) * x1 - math.sin(o) * y2,
            math.sin(o) * x1 + math.cos(o) * y2, z2)


def independent_elevation_deg(sat_eci_km, point: GroundPoint, t_s: float) -> float:
    """Elevation as 90 deg minus the angle between the LOS and local up.

    The satellite is rotated ECI -> Earth-fixed by ``Rz(-omega_e t)`` and
    the ground point's up vector is built from lat/lon, independently of
    the library's east/north/up basis.
    """
    angle = EARTH_RATE_RAD_S * t_s
    c, s = math.cos(angle), math.sin(angle)
    sat = (c * sat_eci_km[0] + s * sat_eci_km[1], -s * sat_eci_km[0] + c * sat_eci_km[1],
           sat_eci_km[2])
    lat, lon = math.radians(point.lat_deg), math.radians(point.lon_deg)
    r = EARTH_RADIUS_KM + point.altitude_m / 1000.0
    ground = (r * math.cos(lat) * math.cos(lon), r * math.cos(lat) * math.sin(lon),
              r * math.sin(lat))
    los = tuple(sat[i] - ground[i] for i in range(3))
    up = (math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat))
    cos_angle = sum(los[i] * up[i] for i in range(3)) / math.sqrt(sum(v * v for v in los))
    return 90.0 - math.degrees(math.acos(max(-1.0, min(1.0, cos_angle))))


def analytical_psi_max_deg(altitude_km: float, min_elevation_deg: float) -> float:
    """Maximum Earth central angle visible at ``min_elevation_deg``.

    Closed form for a spherical Earth: ``acos((Re/r) cos e) - e``.
    Checks: e=90 deg gives 0, e=0 gives the horizon ``acos(Re/r)``.
    """
    e = math.radians(min_elevation_deg)
    return math.degrees(math.acos((EARTH_RADIUS_KM / (EARTH_RADIUS_KM + altitude_km))
                                  * math.cos(e)) - e)


def analytical_overhead_edges(geometry: ConstellationGeometry, min_elevation_deg: float,
                              start_s: float, end_s: float):
    """(start, end) of the overhead pass at t=0, clipped to the window.

    Equatorial circular orbit, ground point at lon 0: the satellite-ground
    central angle grows at the relative rate ``n - omega_e`` from 0 at
    t=0, so the pass spans ``+-psi_max / (n - omega_e)``.
    """
    if geometry.inclination_deg != 0.0 or geometry.eccentricity != 0.0:
        raise ValueError("analytical_overhead_edges needs a circular equatorial orbit")
    a = EARTH_RADIUS_KM + geometry.altitude_km
    half = math.radians(analytical_psi_max_deg(geometry.altitude_km, min_elevation_deg)) \
        / (math.sqrt(MU_EARTH_KM3_S2 / a ** 3) - EARTH_RATE_RAD_S)
    return max(start_s, -half), min(end_s, half)


def independent_coverage(stage: CoverageStage, fine_step_s: float):
    """Brute-force per-cell coverage by fine sampling; no intervals.

    Returns one dict per grid cell with the covered fraction, mean and
    max multiplicity, and the longest run below the required
    multiplicity (in seconds, quantised to ``fine_step_s``).
    """
    times = []
    t = stage.scale.start_s
    while t <= stage.scale.end_s + 1e-9:
        times.append(t)
        t += fine_step_s
    if times[-1] < stage.scale.end_s:
        times.append(stage.scale.end_s)
    results = []
    for point in stage.grid.cells():
        counts = []
        for t in times:
            counts.append(sum(
                independent_elevation_deg(independent_position_km(stage.geometry, i, t),
                                          point, t) >= stage.min_elevation_deg
                for i in range(stage.geometry.satellite_count)))
        covered = sum(1 for c in counts if c >= 1)
        longest_below, run = 0, 0
        for c in counts:
            run = run + 1 if c < stage.required_multiplicity else 0
            longest_below = max(longest_below, run)
        results.append({
            "point_id": point.point_id, "lat_deg": point.lat_deg, "lon_deg": point.lon_deg,
            "covered_fraction": covered / len(times),
            "mean_multiplicity": sum(counts) / len(times),
            "max_multiplicity": max(counts, default=0),
            "longest_below_required_s": longest_below * fine_step_s,
            "meets_requirement": all(c >= stage.required_multiplicity for c in counts),
        })
    return results


# ------------------------------------------------------------------ verification rows
def _row(check: str, subject: str, value: float, tolerance: float, passed: bool,
         reference: str, detail: str = "") -> dict:
    return {"check": check, "subject": subject, "value": value, "tolerance": tolerance,
            "passed": bool(passed), "reference": reference, "detail": detail}


def verify_analytical_access() -> list[dict]:
    rows = []
    for altitude, elev in ((550.0, 10.0), (550.0, 30.0), (800.0, 10.0), (400.0, 20.0)):
        g = ConstellationGeometry(num_planes=1, satellites_per_plane=1,
                                  inclination_deg=0.0, altitude_km=altitude)
        point = GroundPoint("site-1", 0.0, 0.0)
        for start, end in ((-600.0, 600.0), (0.0, 600.0)):
            intervals = access_intervals(g, 0, point, start, end, 30.0, elev)
            exp_start, exp_end = analytical_overhead_edges(g, elev, start, end)
            assert len(intervals) == 1, (altitude, elev, start, intervals)
            iv = intervals[0]
            rows.append(_row("access_edge_vs_analytic", f"h={altitude} e={elev} [{start},{end}]",
                             abs(iv.start_s - exp_start), 0.5,
                             abs(iv.start_s - exp_start) <= 0.5, "analytic",
                             f"start {iv.start_s:.6f} vs analytic {exp_start:.6f}"))
            rows.append(_row("access_edge_vs_analytic", f"h={altitude} e={elev} [{start},{end}]",
                             abs(iv.end_s - exp_end), 0.5,
                             abs(iv.end_s - exp_end) <= 0.5, "analytic",
                             f"end {iv.end_s:.6f} vs analytic {exp_end:.6f}"))
            rows.append(_row("access_peak_vs_analytic", f"h={altitude} e={elev}",
                             abs(iv.max_elevation_deg - 90.0), 0.1,
                             abs(iv.max_elevation_deg - 90.0) <= 0.1, "analytic",
                             "overhead pass peaks at zenith"))
    return rows


def verify_independent_positions() -> list[dict]:
    rows = []
    geometries = [
        ConstellationGeometry(num_planes=2, satellites_per_plane=3, inclination_deg=53.0,
                              altitude_km=550.0, eccentricity=0.05,
                              argument_of_perigee_deg=40.0, phase_offset=1, raan0_deg=10.0),
        ConstellationGeometry(num_planes=1, satellites_per_plane=1, inclination_deg=90.0,
                              altitude_km=1200.0),
    ]
    for g in geometries:
        for index in range(g.satellite_count):
            for t in (0.0, 123.4, 900.0, 3600.0, 10000.0):
                lib = satellite_position_km(g, index, t)
                ref = independent_position_km(g, index, t)
                err = math.sqrt(sum((a - b) ** 2 for a, b in zip(lib, ref)))
                rows.append(_row("position_vs_independent", f"sat {index} t={t}",
                                 err, 1e-6, err <= 1e-6, "independent"))
    return rows


def verify_independent_coverage_case(stage: CoverageStage, fine_step_s: float) -> list[dict]:
    artifact = ConstellationPlanner().plan_coverage(stage, provenance="bench-e26-02")
    reference = {r["point_id"]: r for r in independent_coverage(stage, fine_step_s)}
    duration = stage.scale.duration_s
    frac_tol = max(0.01, 3.0 * fine_step_s / duration)
    gap_tol = max(3.0 * fine_step_s, 1.0)
    rows = []
    for cell in artifact.cells:
        ref = reference[cell.point_id]
        label = f"cell {cell.point_id} ({cell.lat_deg},{cell.lon_deg}) req={stage.required_multiplicity}"
        rows.append(_row("coverage_fraction_vs_independent", label,
                         abs(cell.covered_fraction - ref["covered_fraction"]), frac_tol,
                         abs(cell.covered_fraction - ref["covered_fraction"]) <= frac_tol,
                         "independent", f"fine_step={fine_step_s}s"))
        rows.append(_row("coverage_mean_multiplicity_vs_independent", label,
                         abs(cell.mean_multiplicity - ref["mean_multiplicity"]), frac_tol,
                         abs(cell.mean_multiplicity - ref["mean_multiplicity"]) <= frac_tol,
                         "independent"))
        rows.append(_row("coverage_max_multiplicity_vs_independent", label,
                         float(abs(cell.max_multiplicity - ref["max_multiplicity"])), 0.0,
                         cell.max_multiplicity == ref["max_multiplicity"], "independent"))
        rows.append(_row("coverage_longest_below_vs_independent", label,
                         abs(cell.longest_uncovered_s - ref["longest_below_required_s"]),
                         gap_tol, abs(cell.longest_uncovered_s
                                      - ref["longest_below_required_s"]) <= gap_tol,
                         "independent"))
        rows.append(_row("coverage_meets_vs_independent", label,
                         0.0 if cell.meets_requirement == ref["meets_requirement"] else 1.0,
                         0.0, cell.meets_requirement == ref["meets_requirement"],
                         "independent"))
    return rows


def verify_sample_phase_independence() -> list[dict]:
    g = ConstellationGeometry(num_planes=1, satellites_per_plane=1, inclination_deg=0.0)
    point = GroundPoint("site-1", 0.0, 0.0)
    coarse = access_intervals(g, 0, point, 0.0, 600.0, 30.0, 10.0)[0]
    fine = access_intervals(g, 0, point, 0.0, 600.0, 7.0, 10.0)[0]
    return [_row("access_edge_sample_phase", "coarse 30s vs fine 7s",
                 abs(coarse.end_s - fine.end_s), 1.0, abs(coarse.end_s - fine.end_s) <= 1.0,
                 "criterion", "bisection edges must not move with sample placement")]


def run_verification(*, quick: bool = False) -> list[dict]:
    rows = verify_analytical_access()
    rows += verify_independent_positions()
    duration = 900.0 if quick else 1800.0
    rows += verify_independent_coverage_case(
        CoverageStage(stage_id="v-eq", geometry=ConstellationGeometry(
            num_planes=1, satellites_per_plane=1, inclination_deg=0.0),
            scale=Scale(0.0, duration, 30.0),
            grid=CoverageGrid(-30.0, 30.0, -30.0, 30.0, 30.0, 30.0)), 2.0)
    rows += verify_independent_coverage_case(
        CoverageStage(stage_id="v-walker", geometry=ConstellationGeometry(
            num_planes=3, satellites_per_plane=4, inclination_deg=53.0),
            scale=Scale(0.0, duration, 30.0),
            grid=CoverageGrid(-30.0, 30.0, -30.0, 30.0, 30.0, 30.0)), 2.0)
    rows += verify_independent_coverage_case(
        CoverageStage(stage_id="v-mult", geometry=ConstellationGeometry(
            num_planes=1, satellites_per_plane=2, inclination_deg=0.0),
            scale=Scale(0.0, 3600.0, 30.0),
            grid=CoverageGrid(0.0, 0.0, 0.0, 0.0, 10.0, 10.0),
            required_multiplicity=2), 2.0)
    rows += verify_sample_phase_independence()
    return rows


# ------------------------------------------------------------------ scaling
def _timed(stage: CoverageStage, repeats: int) -> tuple[float, float, float]:
    ConstellationPlanner().plan_coverage(stage, provenance="bench-e26-02")  # warmup
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        ConstellationPlanner().plan_coverage(stage, provenance="bench-e26-02")
        samples.append(time.perf_counter() - t0)
    return statistics.median(samples), min(samples), max(samples)


def _scaling_row(sweep: str, x_value: float, stage: CoverageStage, repeats: int) -> dict:
    median, lo, hi = _timed(stage, repeats)
    est = ResourceEnvelope.estimated_evaluations(stage.geometry, stage.scale,
                                                 target_count=stage.grid.cell_count)
    return {"sweep": sweep, "x": x_value, "satellites": stage.geometry.satellite_count,
            "cells": stage.grid.cell_count, "duration_s": stage.scale.duration_s,
            "sample_step_s": stage.scale.sample_step_s,
            "estimated_evaluations": est, "repeats": repeats,
            "median_s": median, "min_s": lo, "max_s": hi,
            "us_per_evaluation": median / est * 1e6}


def measure_scaling(*, quick: bool = False) -> list[dict]:
    rows = []
    grid25 = CoverageGrid(-30.0, 30.0, -30.0, 30.0, 15.0, 15.0)
    walker = ConstellationGeometry(num_planes=3, satellites_per_plane=4, inclination_deg=53.0)
    if quick:
        sat_configs, repeats = [(1, 1), (1, 4), (3, 4)], 3
        grids = [CoverageGrid(0.0, 0.0, 0.0, 0.0, 10.0, 10.0),
                 CoverageGrid(-30.0, 30.0, -30.0, 30.0, 30.0, 30.0), grid25]
        durations, steps = [900.0, 1800.0, 3600.0], [60.0, 30.0, 15.0]
    else:
        sat_configs, repeats = [(1, 1), (1, 4), (3, 4), (6, 4), (12, 4)], 5
        grids = [CoverageGrid(0.0, 0.0, 0.0, 0.0, 10.0, 10.0),
                 CoverageGrid(-30.0, 30.0, -30.0, 30.0, 30.0, 30.0), grid25,
                 CoverageGrid(-30.0, 30.0, -30.0, 30.0, 10.0, 10.0),
                 CoverageGrid(-30.0, 30.0, -30.0, 30.0, 5.0, 5.0)]
        durations, steps = [900.0, 1800.0, 3600.0, 7200.0], [60.0, 30.0, 15.0, 7.5]
    for planes, per_plane in sat_configs:
        rows.append(_scaling_row(
            "satellites", float(planes * per_plane),
            CoverageStage(stage_id="s-sat", geometry=ConstellationGeometry(
                num_planes=planes, satellites_per_plane=per_plane, inclination_deg=53.0),
                scale=Scale(0.0, 3600.0, 30.0), grid=grid25), repeats))
    for grid in grids:
        rows.append(_scaling_row(
            "cells", float(grid.cell_count),
            CoverageStage(stage_id="s-cells", geometry=walker,
                          scale=Scale(0.0, 3600.0, 30.0), grid=grid), repeats))
    for duration in durations:
        rows.append(_scaling_row(
            "duration", duration,
            CoverageStage(stage_id="s-dur", geometry=walker,
                          scale=Scale(0.0, duration, 30.0), grid=grid25), repeats))
    for step in steps:
        stage = CoverageStage(stage_id="s-step", geometry=walker,
                              scale=Scale(0.0, 3600.0, step), grid=grid25)
        rows.append(_scaling_row("sample_step", float(stage.scale.sample_count), stage, repeats))
    return rows


def fit_exponent(rows: list[dict], sweep: str) -> float | None:
    """Log-log least-squares exponent of min_s against x for one sweep."""
    pts = sorted((math.log(r["x"]), math.log(r["min_s"]))
                 for r in rows if r["sweep"] == sweep)
    if len(pts) < 2:
        return None
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    denom = sum((x - mx) ** 2 for x, _ in pts)
    return sum((x - mx) * (y - my) for x, y in pts) / denom if denom else None


def scaling_verdict(rows: list[dict]) -> dict:
    exponents = {sweep: fit_exponent(rows, sweep)
                 for sweep in sorted({r["sweep"] for r in rows})}
    largest = max(r["median_s"] for r in rows) if rows else float("inf")
    sat_rows = [r for r in rows if r["sweep"] == "satellites"]
    per_eval_us = statistics.median(r["min_s"] / r["estimated_evaluations"] * 1e6
                                    for r in sat_rows) if sat_rows else None
    extrapolated = (ResourceEnvelope().max_evaluations * per_eval_us / 1e6
                    if per_eval_us is not None else None)
    linear = all(exp is not None and EXPONENT_GATE[0] <= exp <= EXPONENT_GATE[1]
                 for exp in exponents.values())
    return {
        "exponents": exponents, "linear_scaling": linear,
        "largest_case_median_s": largest,
        "median_us_per_evaluation_satellites_sweep": per_eval_us,
        "default_envelope_extrapolated_s": extrapolated,
        "distributed_recommended": bool(
            not linear or largest >= LARGEST_CASE_GATE_S
            or (extrapolated is not None and extrapolated >= ENVELOPE_EXTRAPOLATION_GATE_S)),
        "gates": {
            "exponent_range": EXPONENT_GATE, "largest_case_max_s": LARGEST_CASE_GATE_S,
            "default_envelope_extrapolation_max_s": ENVELOPE_EXTRAPOLATION_GATE_S,
        },
    }


# ------------------------------------------------------------------ driver
def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def build_report(*, quick: bool = False) -> dict:
    rows = run_verification(quick=quick)
    scaling_rows = measure_scaling(quick=quick)
    verdict = scaling_verdict(scaling_rows)
    return {
        "format": "orbitopt-e26-02-verification-1.0",
        "provenance": {"script": "benchmarks/bench_e26_02_constellation_verification.py",
                       "git_commit": _git_commit(), "python": sys.version.split()[0],
                       "quick": quick},
        "verification": rows,
        "verification_passed": sum(1 for r in rows if r["passed"]),
        "verification_total": len(rows),
        "scaling": scaling_rows,
        "scaling_verdict": verdict,
        "verdict": {
            "status": "PASS" if all(r["passed"] for r in rows)
                      and verdict["linear_scaling"]
                      and not verdict["distributed_recommended"] else "FAIL",
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    report = build_report(quick=args.quick)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"verification: {report['verification_passed']}/{report['verification_total']} rows passed")
    for sweep, exp in report["scaling_verdict"]["exponents"].items():
        print(f"  scaling {sweep}: exponent {exp:.3f}")
    print(f"  largest case median {report['scaling_verdict']['largest_case_median_s']:.2f} s; "
          f"default envelope extrapolated "
          f"{report['scaling_verdict']['default_envelope_extrapolated_s']:.0f} s; "
          f"distributed_recommended="
          f"{report['scaling_verdict']['distributed_recommended']}")
    print(f"verdict: {report['verdict']['status']} -> {out}")
    return 0 if report["verdict"]["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
