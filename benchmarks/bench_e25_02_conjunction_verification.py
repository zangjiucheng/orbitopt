"""E25-02: independent verification of E25-01 conjunction observables.

The reference computations in this file deliberately do not reuse
``orbitopt.ssa.screening``'s closest-approach projection or its Simpson
quadrature:

* Miss distance is found by dense sampling of the squared relative
  distance and a parabolic fit through the three samples around the
  discrete minimum (``d**2(t)`` is exactly quadratic for straight-line
  motion, so the fit recovers the continuous minimum without the
  dot-product projection formula the library uses). Special geometries
  also carry hand-computable expected misses (head-on zero, pure
  cross-track and radial offsets).
* Collision probability is recomputed with polar *midpoint* quadrature
  on an encounter-plane basis built by Gram-Schmidt (not the library's
  cross-product basis), a fixed-seed Monte Carlo estimate from a 2x2
  Cholesky factor of the projected covariance, and -- when the
  projected covariance is isotropic and the projected mean is zero --
  the closed form ``1 - exp(-R**2 / (2*sigma**2))``.

Reference cases are bounded and civil only: one public catalog source,
a 10 s window, declared finite covariances and hard-body radii, and
covariance validity windows that cover the TCA (except the withholding
cases, which verify that no Pc is published). The committed record is
``benchmarks/results/e25-02/verification.json``.

    PYTHONPATH=src python3 benchmarks/bench_e25_02_conjunction_verification.py
    ... --quick --out /tmp/e25-02-quick.json   # coarser quadrature / fewer MC samples

Exits non-zero if any gate fails. Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import random
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from orbitopt.ssa import (CatalogObject, CatalogSource, PrimaryState, ScreeningConfig,  # noqa: E402
                          ScreeningRequest, collision_probability, reference_case,
                          screen_conjunctions)

DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "e25-02" / "verification.json"

# Gates. Midpoint quadrature is checked at two resolutions: the fine
# value must agree with the coarse one (convergence) and with the
# library value. Monte Carlo is a coarse, bounded check: 5 binomial
# standard errors plus a small absolute allowance.
MISS_TOL_M = 1e-4
MIDPOINT_CONVERGENCE_TOL = 1e-5
MIDPOINT_ABS_TOL = 1e-6
MIDPOINT_REL_TOL = 1e-5
MC_SIGMA_GATE = 5.0
MC_ABS_ALLOWANCE = 1e-4
# Simpson quadrature in the library is accurate to ~1e-8 relative on
# the small-covariance case; the analytic gate must sit above that, but
# far below any wrong-formula error.
ANALYTIC_REL_TOL = 1e-6
SIGMA_TOL_M = 1e-9


# ------------------------------------------------------------------ independent reference

def _position(state, epoch_s: float, t_s: float) -> tuple[float, float, float]:
    return tuple(state[i] + state[3 + i] * (t_s - epoch_s) for i in range(3))


def _rel_position(primary: PrimaryState, secondary: CatalogObject, t_s: float):
    return tuple(b - a for a, b in zip(
        _position(primary.state, primary.epoch_s, t_s),
        _position(secondary.state, secondary.epoch_s, t_s)))


def sampled_closest_approach(primary: PrimaryState, secondary: CatalogObject,
                             config: ScreeningConfig, samples: int = 20001):
    """``(tca_s, miss_vector, miss_distance)`` by sampling + parabolic fit.

    Evaluates the squared secondary-minus-primary distance on a uniform
    grid over the window and fits a parabola through the three squared
    distances bracketing the discrete minimum; the vertex is the TCA
    (clamped to the window when the minimum sits on an edge). No
    dot-product projection formula is used.
    """
    times = [config.start_s + (config.end_s - config.start_s) * i / (samples - 1)
             for i in range(samples)]
    d2 = [sum(c * c for c in _rel_position(primary, secondary, t)) for t in times]
    k = min(range(samples), key=lambda i: d2[i])
    if 0 < k < samples - 1:
        dt = times[1] - times[0]
        denom = d2[k - 1] - 2.0 * d2[k] + d2[k + 1]
        shift = 0.5 * (d2[k - 1] - d2[k + 1]) / denom if denom > 0.0 else 0.0
        tca = min(max(times[k] + shift * dt, config.start_s), config.end_s)
    else:
        tca = times[k]
    miss = _rel_position(primary, secondary, tca)
    return tca, miss, math.sqrt(sum(c * c for c in miss))


def _encounter_basis(relative_velocity) -> tuple[tuple, tuple]:
    """Orthonormal encounter-plane basis by Gram-Schmidt against a reference."""
    speed = math.sqrt(sum(c * c for c in relative_velocity))
    if speed <= 0.0:
        raise ValueError("zero relative speed: no encounter plane")
    v = tuple(c / speed for c in relative_velocity)
    ref = (1.0, 0.0, 0.0) if abs(v[0]) < 0.9 else (0.0, 1.0, 0.0)
    e_u = tuple(ref[i] - sum(ref[j] * v[j] for j in range(3)) * v[i] for i in range(3))
    n = math.sqrt(sum(c * c for c in e_u))
    e_u = tuple(c / n for c in e_u)
    e_w = (v[1] * e_u[2] - v[2] * e_u[1], v[2] * e_u[0] - v[0] * e_u[2],
           v[0] * e_u[1] - v[1] * e_u[0])
    return e_u, e_w


def _projected_covariance(primary_covariance, secondary_covariance, basis):
    """2x2 combined position covariance in the encounter-plane basis."""
    combined = [[primary_covariance[i * 6 + j] + secondary_covariance[i * 6 + j]
                 for j in range(3)] for i in range(3)]

    def bilinear(a, b):
        return sum(a[i] * combined[i][j] * b[j] for i in range(3) for j in range(3))

    e_u, e_w = basis
    return ((bilinear(e_u, e_u), bilinear(e_u, e_w)), (bilinear(e_u, e_w), bilinear(e_w, e_w)))


def pc_polar_midpoint(miss_vector, relative_velocity, primary_covariance,
                      secondary_covariance, hard_body_radius_m: float,
                      radial_steps: int = 1200, angular_steps: int = 480) -> float:
    """2-D Gaussian disc mass by polar midpoint quadrature (not Simpson)."""
    e_u, e_w = _encounter_basis(relative_velocity)
    (c_uu, c_uw), (_, c_ww) = _projected_covariance(
        primary_covariance, secondary_covariance, (e_u, e_w))
    det = c_uu * c_ww - c_uw * c_uw
    if det <= 0.0:
        raise ValueError("encounter-plane covariance is not positive definite")
    mean = (sum(miss_vector[i] * e_u[i] for i in range(3)),
            sum(miss_vector[i] * e_w[i] for i in range(3)))
    total = 0.0
    dr = hard_body_radius_m / radial_steps
    dth = 2.0 * math.pi / angular_steps
    for ir in range(radial_steps):
        r = (ir + 0.5) * dr
        for it in range(angular_steps):
            th = (it + 0.5) * dth
            x, y = r * math.cos(th) - mean[0], r * math.sin(th) - mean[1]
            total += r * math.exp(-0.5 * (c_ww * x * x - 2.0 * c_uw * x * y + c_uu * y * y) / det)
    return min(1.0, max(0.0, total * dr * dth / (2.0 * math.pi * math.sqrt(det))))


def pc_analytic_isotropic(hard_body_radius_m: float, combined_sigma_m: float) -> float:
    """Closed-form Pc for zero projected mean and isotropic covariance."""
    return 1.0 - math.exp(-hard_body_radius_m ** 2 / (2.0 * combined_sigma_m ** 2))


def _cholesky_2x2(cov):
    (a, b), (_, d) = cov
    if a <= 0.0 or a * d - b * b <= 0.0:
        raise ValueError("covariance is not positive definite")
    return ((math.sqrt(a), 0.0), (b / math.sqrt(a), math.sqrt(d - b * b / a)))


def pc_monte_carlo(miss_vector, relative_velocity, primary_covariance,
                   secondary_covariance, hard_body_radius_m: float,
                   n: int = 200_000, seed: int = 20251221):
    """Fixed-seed Monte Carlo Pc; returns ``(estimate, binomial_std_error)``."""
    e_u, e_w = _encounter_basis(relative_velocity)
    cov = _projected_covariance(primary_covariance, secondary_covariance, (e_u, e_w))
    (l_uu, _), (l_uw, l_ww) = _cholesky_2x2(cov)
    mean = (sum(miss_vector[i] * e_u[i] for i in range(3)),
            sum(miss_vector[i] * e_w[i] for i in range(3)))
    rng = random.Random(seed)
    hits = sum(1 for _ in range(n) if _mc_hit(rng, mean, l_uu, l_uw, l_ww, hard_body_radius_m))
    estimate = hits / n
    return estimate, math.sqrt(estimate * (1.0 - estimate) / n)


def _mc_hit(rng, mean, l_uu, l_uw, l_ww, radius):
    z1, z2 = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
    return (mean[0] + l_uu * z1) ** 2 + (mean[1] + l_uw * z1 + l_ww * z2) ** 2 <= radius ** 2


# ------------------------------------------------------------------ bounded civil cases

def _diag_covariance(position_sigmas, velocity_sigma: float = 0.1):
    sigmas = tuple(position_sigmas) + (velocity_sigma,) * 3
    return tuple(s * s if i == j else 0.0 for i, s in enumerate(sigmas) for j in range(6))


def _covariance_from_lower_factor(factors) -> tuple[float, ...]:
    """SPD 6x6 covariance ``L @ L.T`` from a lower-triangular factor (row-major)."""
    size = 6
    cov = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(size):
            # Row i of the lower-triangular factor dotted with row j.
            cov[i][j] = sum(factors[i][k] * factors[j][k] for k in range(min(i, j) + 1))
    return tuple(cov[i][j] for i in range(size) for j in range(size))


def _source(source_id: str = "civil-public-1", epoch_s: float = 0.0,
            max_age_s: float = 3600.0) -> CatalogSource:
    return CatalogSource(source_id=source_id, provider="Public civil catalog",
                         source_kind="public_catalog", quality="high", completeness=0.95,
                         epoch_s=epoch_s, max_age_s=max_age_s,
                         terms="public civil catalog; illustrative")


def _primary(state, covariance=None, validity_s=60.0) -> PrimaryState:
    return PrimaryState(primary_id="primary-1", label="Primary spacecraft", state=state,
                        epoch_s=0.0, hard_body_radius_m=5.0, covariance=covariance,
                        covariance_validity_s=validity_s if covariance is not None else None)


def _secondary(object_id, state, source, covariance=None, kind="covariance",
               validity_s=60.0) -> CatalogObject:
    return CatalogObject(object_id=object_id, label=object_id, object_class="debris",
                         source=source, state=state, epoch_s=0.0, hard_body_radius_m=5.0,
                         covariance=covariance, covariance_kind=kind,
                         covariance_validity_s=validity_s if kind == "covariance" else None)


def _request(request_id, primary, entries, screening_radius_m=20000.0) -> ScreeningRequest:
    return ScreeningRequest(request_id=request_id, primary=primary,
                            catalog_entries=tuple(entries),
                            config=ScreeningConfig(start_s=0.0, end_s=10.0,
                                                   screening_radius_m=screening_radius_m,
                                                   pc_threshold=1e-4))


def reference_screening_cases() -> list[ScreeningRequest]:
    """Bounded civil requests; each carries exactly one applicable secondary."""
    fresh = _source()
    iso = _diag_covariance((100.0, 100.0, 100.0))
    return [
        _request("ref-head-on-zero",
                 _primary((7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0), iso),
                 [_secondary("sec-head-on", (7.0e6, 1000.0, 0.0, 0.0, -7500.0, 0.0), fresh, iso)]),
        _request("ref-cross-track-100",
                 _primary((7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0), iso),
                 [_secondary("sec-cross", (7.0e6, 1000.0, 100.0, 0.0, -7500.0, 0.0), fresh, iso)]),
        _request("ref-radial-300",
                 _primary((7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0), iso),
                 [_secondary("sec-radial", (7.0e6 + 300.0, 1000.0, 0.0, 0.0, -7500.0, 0.0), fresh, iso)]),
        _request("ref-diagonal-3d",
                 _primary((7.0e6, 0.0, 0.0, 1000.0, 7500.0, 2000.0), _diag_covariance((50.0, 120.0, 80.0))),
                 [_secondary("sec-diagonal", (7.0e6, 2000.0, 500.0, -3000.0, -2000.0, 1000.0),
                             fresh, _diag_covariance((150.0, 60.0, 110.0)))]),
        _request("ref-correlated",
                 _primary((7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0),
                          _covariance_from_lower_factor(
                              ((80.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                               (30.0, 90.0, 0.0, 0.0, 0.0, 0.0),
                               (-20.0, 25.0, 70.0, 0.0, 0.0, 0.0),
                               (0.0, 0.0, 0.0, 0.1, 0.0, 0.0),
                               (0.0, 0.0, 0.0, 0.02, 0.1, 0.0),
                               (0.0, 0.0, 0.0, 0.0, 0.01, 0.1)))),
                 [_secondary("sec-correlated", (7.0e6, 1200.0, 60.0, 0.0, -7500.0, 0.0), fresh,
                             _covariance_from_lower_factor(
                                 ((100.0, 0.0, 0.0, 0.0, 0.0, 0.0),
                                  (-40.0, 110.0, 0.0, 0.0, 0.0, 0.0),
                                  (15.0, -30.0, 90.0, 0.0, 0.0, 0.0),
                                  (0.0, 0.0, 0.0, 0.1, 0.0, 0.0),
                                  (0.0, 0.0, 0.0, -0.02, 0.1, 0.0),
                                  (0.0, 0.0, 0.0, 0.0, 0.0, 0.1))))]),
        _request("ref-small-covariance",
                 _primary((7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0), _diag_covariance((10.0, 10.0, 10.0), 0.01)),
                 [_secondary("sec-small", (7.0e6, 1000.0, 0.0, 0.0, -7500.0, 0.0), fresh,
                             _diag_covariance((10.0, 10.0, 10.0), 0.01))]),
    ]


def direct_pc_cases():
    """(name, miss_vector, relative_velocity, primary_cov, secondary_cov, radius)."""
    iso = _diag_covariance((100.0, 100.0, 100.0))
    strongly_correlated = _covariance_from_lower_factor(
        ((100.0, 0.0, 0.0, 0.0, 0.0, 0.0),
         (0.0, 100.0, 0.0, 0.0, 0.0, 0.0),
         (95.0, 0.0, math.sqrt(100.0 ** 2 - 95.0 ** 2), 0.0, 0.0, 0.0),
         (0.0, 0.0, 0.0, 0.1, 0.0, 0.0),
         (0.0, 0.0, 0.0, 0.0, 0.1, 0.0),
         (0.0, 0.0, 0.0, 0.0, 0.0, 0.1)))
    tight_iso = _diag_covariance((2.0 / math.sqrt(2.0),) * 3, 0.01)
    return [
        # A miss component along the relative velocity is projected out:
        # the encounter-plane mean is zero, so the isotropic closed form applies.
        ("pc-along-velocity-projection", (0.0, 500.0, 0.0), (0.0, -15000.0, 0.0), iso, iso, 10.0),
        ("pc-far-offset", (500.0, 0.0, 0.0), (0.0, -15000.0, 0.0), iso, iso, 10.0),
        # Strongly correlated encounter-plane covariance (rho = 0.95) verifies
        # off-diagonal covariance handling in both quadrature and Cholesky MC.
        ("pc-strongly-correlated", (80.0, 0.0, -80.0), (0.0, -15000.0, 0.0),
         strongly_correlated, strongly_correlated, 50.0),
        # Tight covariance inside a large hard-body disc (R = 25*sigma, off-center)
        # verifies quadrature does not undersample narrow Gaussian peaks.
        ("pc-small-sigma-offcenter", (25.0, 0.0, 0.0), (0.0, -15000.0, 0.0),
         tight_iso, tight_iso, 50.0),
    ]


def _analytic_pc_if_isotropic(miss_vector, relative_velocity, cp, cs, radius):
    """Closed-form Pc, or None when the projected covariance is not isotropic
    with zero projected mean (so the closed form does not apply)."""
    e_u, e_w = _encounter_basis(relative_velocity)
    (c_uu, c_uw), (_, c_ww) = _projected_covariance(cp, cs, (e_u, e_w))
    mean = (sum(miss_vector[i] * e_u[i] for i in range(3)),
            sum(miss_vector[i] * e_w[i] for i in range(3)))
    scale = max(c_uu, c_ww, abs(c_uw), 1.0)
    if abs(mean[0]) > 1e-9 or abs(mean[1]) > 1e-9 or abs(c_uw) > 1e-9 * scale \
            or abs(c_uu - c_ww) > 1e-9 * scale:
        return None
    return pc_analytic_isotropic(radius, math.sqrt(c_uu))


def _pc_checks(name, miss_vector, relative_velocity, cp, cs, radius, lib_pc,
               *, quick: bool) -> list[dict]:
    rows = []
    if not quick:
        coarse = pc_polar_midpoint(miss_vector, relative_velocity, cp, cs, radius,
                                   radial_steps=600, angular_steps=240)
        fine = pc_polar_midpoint(miss_vector, relative_velocity, cp, cs, radius,
                                 radial_steps=1200, angular_steps=480)
        rows.append({"case": name, "check": "pc_midpoint_convergence",
                     "coarse": coarse, "fine": fine,
                     "abs_diff": abs(fine - coarse),
                     "passed": abs(fine - coarse) <= MIDPOINT_CONVERGENCE_TOL})
    else:
        fine = pc_polar_midpoint(miss_vector, relative_velocity, cp, cs, radius,
                                 radial_steps=400, angular_steps=180)
    rows.append({"case": name, "check": "pc_polar_midpoint",
                 "library": lib_pc, "independent": fine, "abs_diff": abs(lib_pc - fine),
                 "passed": abs(lib_pc - fine) <= max(MIDPOINT_ABS_TOL, MIDPOINT_REL_TOL * fine)})
    analytic = _analytic_pc_if_isotropic(miss_vector, relative_velocity, cp, cs, radius)
    if analytic is not None:
        rows.append({"case": name, "check": "pc_analytic_isotropic",
                     "library": lib_pc, "independent": analytic,
                     "rel_diff": abs(lib_pc - analytic) / analytic if analytic else abs(lib_pc - analytic),
                     "passed": abs(lib_pc - analytic) <= ANALYTIC_REL_TOL * max(analytic, 1e-300)})
    estimate, se = pc_monte_carlo(miss_vector, relative_velocity, cp, cs, radius,
                                  n=20_000 if quick else 200_000)
    gate = MC_SIGMA_GATE * se + MC_ABS_ALLOWANCE
    rows.append({"case": name, "check": "pc_monte_carlo", "library": lib_pc,
                 "independent": estimate, "std_error": se, "gate": gate,
                 "abs_diff": abs(lib_pc - estimate),
                 "passed": abs(lib_pc - estimate) <= gate})
    rows.append({"case": name, "check": "pc_in_unit_interval",
                 "library": lib_pc, "passed": 0.0 <= lib_pc <= 1.0})
    return rows


def run_verification(*, quick: bool = False) -> list[dict]:
    rows: list[dict] = []
    for request in reference_screening_cases():
        report = screen_conjunctions(request, provenance="bench-e25-02")
        assert len(report.encounters) == 1 and not report.excluded, request.request_id
        encounter = report.encounters[0]
        secondary = request.catalog_entries[0]
        tca_ref, miss_ref, miss_distance_ref = sampled_closest_approach(
            request.primary, secondary, request.config)
        rel_vel = tuple(secondary.state[3 + i] - request.primary.state[3 + i] for i in range(3))
        rows.append({"case": request.request_id, "check": "miss_distance_sampled_parabolic",
                     "library": encounter.miss_distance_m, "independent": miss_distance_ref,
                     "tca_library": encounter.tca_s, "tca_independent": tca_ref,
                     "abs_diff": abs(encounter.miss_distance_m - miss_distance_ref),
                     "passed": abs(encounter.miss_distance_m - miss_distance_ref) <= MISS_TOL_M})
        rows.append({"case": request.request_id, "check": "miss_vector_sampled_parabolic",
                     "library": list(encounter.miss_vector_m), "independent": list(miss_ref),
                     "abs_diff": max(abs(a - b) for a, b in zip(encounter.miss_vector_m, miss_ref)),
                     "passed": max(abs(a - b) for a, b in zip(encounter.miss_vector_m, miss_ref)) <= MISS_TOL_M})
        rows.append({"case": request.request_id, "check": "miss_distance_nonnegative",
                     "library": encounter.miss_distance_m, "passed": encounter.miss_distance_m >= 0.0})
        assert encounter.pc_applicable and encounter.collision_probability is not None
        rows.append({"case": request.request_id, "check": "pc_applicable_when_both_covariances_applicable",
                     "passed": encounter.primary_covariance_applicability == "applicable"
                     and encounter.secondary_covariance_applicability == "applicable"})
        # Independent encounter-plane sigmas (marginal, from projected diagonal).
        (c_uu, _), (_, c_ww) = _projected_covariance(
            request.primary.covariance, secondary.covariance, _encounter_basis(rel_vel))
        # Sigma order follows each implementation's own basis choice
        # (u/w may swap); compare the pair as a set.
        rows.append({"case": request.request_id, "check": "encounter_plane_sigmas",
                     "library": list(encounter.encounter_plane_sigmas_m),
                     "independent": [math.sqrt(c_uu), math.sqrt(c_ww)],
                     "passed": all(abs(a - b) <= SIGMA_TOL_M
                                   for a, b in zip(sorted(encounter.encounter_plane_sigmas_m),
                                                   sorted((math.sqrt(c_uu), math.sqrt(c_ww)))))})
        rows.extend(_pc_checks(request.request_id, encounter.miss_vector_m, rel_vel,
                               request.primary.covariance, secondary.covariance,
                               encounter.hard_body_radius_m, encounter.collision_probability,
                               quick=quick))
        derived_flag = encounter.collision_probability >= encounter.pc_threshold \
            or encounter.miss_distance_m <= encounter.hard_body_radius_m
        rows.append({"case": request.request_id, "check": "flagged_derived_independently",
                     "library": encounter.flagged, "independent": derived_flag,
                     "passed": encounter.flagged == derived_flag})

    for name, miss, rel_vel, cp, cs, radius in direct_pc_cases():
        lib_pc = collision_probability(miss_vector=miss, relative_velocity=rel_vel,
                                       primary_covariance=cp, secondary_covariance=cs,
                                       hard_body_radius_m=radius)
        rows.extend(_pc_checks(name, miss, rel_vel, cp, cs, radius, lib_pc, quick=quick))

    rows.extend(_withholding_and_reference_checks(quick=quick))
    return rows


def _withholding_and_reference_checks(*, quick: bool) -> list[dict]:
    rows: list[dict] = []
    fresh = _source()
    iso = _diag_covariance((100.0, 100.0, 100.0))
    base_primary = (7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0)
    base_secondary = (7.0e6, 1000.0, 0.0, 0.0, -7500.0, 0.0)

    # Nominal, expired and missing covariances withhold Pc but keep geometry.
    variants = {
        "withhold-nominal": _secondary("sec-nom", base_secondary, fresh, iso, kind="nominal"),
        "withhold-expired": _secondary("sec-exp", base_secondary, fresh, iso, validity_s=0.01),
        "withhold-none": _secondary("sec-none", base_secondary, fresh, None, kind="none"),
    }
    for name, entry in variants.items():
        (encounter,) = screen_conjunctions(
            _request(name, _primary(base_primary, iso), [entry])).encounters
        rows.append({"case": name, "check": "pc_withheld", "passed": not encounter.pc_applicable
                     and encounter.collision_probability is None
                     and encounter.pc_reason != ""})
        rows.append({"case": name, "check": "geometry_still_verified",
                     "library": encounter.miss_distance_m, "independent": 0.0,
                     "passed": abs(encounter.miss_distance_m) <= MISS_TOL_M})

    # Zero relative speed: no encounter plane, TCA at window start, Pc withheld.
    still = _secondary("sec-still", (7.0e6, 0.0, 50.0, 0.0, 7500.0, 0.0), fresh, iso)
    (encounter,) = screen_conjunctions(
        _request("withhold-zero-speed", _primary(base_primary, iso), [still])).encounters
    rows.append({"case": "withhold-zero-speed", "check": "pc_withheld",
                 "passed": not encounter.pc_applicable
                 and encounter.collision_probability is None
                 and "zero relative speed" in encounter.pc_reason})
    rows.append({"case": "withhold-zero-speed", "check": "miss_at_window_start",
                 "library": encounter.miss_distance_m, "independent": 50.0,
                 "passed": abs(encounter.miss_distance_m - 50.0) <= MISS_TOL_M})

    # TCA before the window clamps to the window start (direct evaluation).
    passed = _secondary("sec-passed", (7.0e6, -1000.0, 0.0, 0.0, -7500.0, 0.0), fresh, iso)
    request = _request("clamped-tca", _primary(base_primary, iso), [passed])
    (encounter,) = screen_conjunctions(request).encounters
    rows.append({"case": "clamped-tca", "check": "tca_clamped_to_window_start",
                 "library": encounter.tca_s, "passed": encounter.tca_s == request.config.start_s})
    rows.append({"case": "clamped-tca", "check": "miss_is_window_start_distance",
                 "library": encounter.miss_distance_m, "independent": 1000.0,
                 "passed": abs(encounter.miss_distance_m - 1000.0) <= MISS_TOL_M})

    # The E25-01 reference case: close encounter verified independently,
    # nominal secondary withheld, far miss unpublished, stale entry excluded.
    request = reference_case()
    report = screen_conjunctions(request, provenance="bench-e25-02")
    by_id = {e.secondary_id: e for e in report.encounters}
    rows.append({"case": "reference-case", "check": "counts_and_exclusions",
                 "passed": report.n_catalog_entries == 4 and report.n_screened == 3
                 and len(report.encounters) == 2
                 and [x.object_id for x in report.excluded] == ["sec-stale"]
                 and report.excluded[0].reason == "stale_catalog"})
    close = by_id["sec-close"]
    rows.append({"case": "reference-case", "check": "close_miss_independent",
                 "library": close.miss_distance_m, "independent": 0.0,
                 "passed": abs(close.miss_distance_m) <= MISS_TOL_M})
    rows.extend(_pc_checks("reference-case:sec-close", close.miss_vector_m,
                           close.relative_velocity_m_s,
                           request.primary.covariance,
                           next(e for e in request.catalog_entries if e.object_id == "sec-close").covariance,
                           close.hard_body_radius_m, close.collision_probability, quick=quick))
    nominal = by_id["sec-nominal"]
    rows.append({"case": "reference-case", "check": "nominal_secondary_withholds_pc",
                 "passed": not nominal.pc_applicable and nominal.collision_probability is None
                 and nominal.secondary_covariance_applicability == "nominal_only"})
    return rows


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def build_report(*, quick: bool = False) -> dict:
    rows = run_verification(quick=quick)
    return {
        "format": "orbitopt-e25-02-verification-1.0",
        "provenance": {"script": "benchmarks/bench_e25_02_conjunction_verification.py",
                       "git_commit": _git_commit(), "python": sys.version.split()[0],
                       "platform": platform.platform(), "quick": quick,
                       "tolerances": {"miss_tol_m": MISS_TOL_M,
                                      "midpoint_convergence_tol": MIDPOINT_CONVERGENCE_TOL,
                                      "midpoint_abs_tol": MIDPOINT_ABS_TOL,
                                      "midpoint_rel_tol": MIDPOINT_REL_TOL,
                                      "mc_sigma_gate": MC_SIGMA_GATE,
                                      "analytic_rel_tol": ANALYTIC_REL_TOL}},
        "verification": rows,
        "verification_passed": sum(1 for r in rows if r["passed"]),
        "verification_total": len(rows),
        "verdict": {"status": "PASS" if rows and all(r["passed"] for r in rows) else "FAIL"},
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
    print(f"verification: {report['verification_passed']}/{report['verification_total']} checks passed")
    for row in report["verification"]:
        if not row["passed"]:
            print(f"  FAIL {row['case']} {row['check']}: {row}")
    print(f"verdict: {report['verdict']['status']} -> {out}")
    return 0 if report["verdict"]["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
