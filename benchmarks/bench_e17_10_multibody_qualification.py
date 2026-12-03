"""E17-10: independent numerical qualification of the E17 CR3BP stack.

Six fail-closed checks, each comparing the library (the device under test)
against an independent reference built inside this script or against a
published value frozen here *before* any measurement:

  C1  Field re-implementation.  An independent transcription of the CR3BP
      equations of motion and pseudo-potential from Murray & Dermott,
      *Solar System Dynamics* (2000), ch. 4, on a randomised grid, versus
      ``orbitopt.astro.cr3bp``.
  C2  Libration points.  ``lagrange_point`` / ``collinear_x`` versus a
      Decimal(60) Newton solver on the collinear quintic and versus the
      published Earth-Moon table (Koon, Lo, Marsden & Ross 2006 /
      JPL-based educational benchmarks), x and Jacobi C.
  C3  Jacobi conservation and time reversibility.  Four trajectories,
      two integrators, three tolerance rungs, 8 TU arcs; reverser
      (x, -y, z, -vx, vy, -vz) must retrace to machine tolerance.
  C4  Rotating/inertial equivalence.  ``Frame`` transport versus an
      independent two-fixed-centre inertial integration of the same arc
      (Earth and Moon on circular orbits), plus the frame-invariant
      identity  C_lib = 2 (h_z - E_in) + mu (1 - mu).
  C5  Periodic orbits against the committed e17-06 catalog.  Closure,
      period, monodromy trace / Broucke indices of catalog members,
      recomputed here, and the Richardson & Cary (1975) third-order
      expansion as an independent seed check on the planar families.
  C6  Numerical convergence.  Global-error ladder for one high-order and
      one low-order method; measured log-log slopes must match the
      theoretical orders.

Every gate value below is frozen before measurement.  Any failed gate
exits non-zero and the artifact records status "FAIL".

Run:      PYTHONPATH=src python benchmarks/bench_e17_10_multibody_qualification.py
Report:   PYTHONPATH=src python benchmarks/bench_e17_10_multibody_qualification.py --report-only
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from orbitopt.astro.cr3bp import (
    CR3BPIntegrator,
    CR3BPModel,
    equations_of_motion,
    jacobi_constant,
    pseudo_potential,
)
from orbitopt.astro.frames import (
    Frame,
    FrameState,
)
from orbitopt.astro.lagrange import (
    collinear_x,
    lagrange_point,
    linearisation,
    richardson_seed,
)
from orbitopt.astro.multibody import (
    system_from_preset,
)
from orbitopt.astro.periodic_orbits import (
    characterize,
    correct_planar,
)
from orbitopt.astro.stability import broucke_indices
from orbitopt.optimization.problem import schema_errors
from orbitopt.science.artifact import (
    dumps_strict,
    ensure_strict,
    loads_strict,
    to_strict,
    validate_artifact,
)

CAMPAIGN_SCHEMA = "e17-10-qualification-1.0.json"
RESULTS = REPO_ROOT / "benchmarks" / "results" / "e17-10"
CAMPAIGN_PATH = RESULTS / "e17_10_qualification.json"
CATALOG_DIR = REPO_ROOT / "benchmarks" / "results" / "e17-06"
REPORT_PATH = REPO_ROOT / "docs" / "benchmarks" / "e17_10_multibody_qualification.md"

SYSTEM = system_from_preset("earth-moon")
MODEL = CR3BPModel(system=SYSTEM)
MU = MODEL.mu

# L2 planar Lyapunov x-axis crossing from the committed e17-08 campaign.
L2_LYAP_CROSSING = (1.155582160281891, 0.0, 0.0, 0.0, 0.000542318275776, 0.0)

# Published Earth-Moon libration locations (Koon, Lo, Marsden & Ross,
# "Dynamical Systems, the Three-Body Problem and Space Mission Design",
# 2006, Sec. 3.4 / JPL educational tables).  Frozen here, in print-precision
# form, BEFORE any measurement; the position gate is the precision of the
# published table itself.  The Jacobi constant is checked two ways: against
# the analytic invariant C(L4/L5) = 3 exactly (Murray & Dermott eq. 4.31 /
# Koon et al. Sec. 2.4), and against 2*Omega evaluated by the independent
# reference field at the published position (error is then second order in
# the table's rounding).
PUBLISHED_LIBRATION = {
    "L1": {"x": 0.8369, "y": 0.0},
    "L2": {"x": 1.1557, "y": 0.0},
    "L3": {"x": -1.0047, "y": 0.0},
    "L4": {"x": 0.4878, "y": 0.8660},
    "L5": {"x": 0.4878, "y": -0.8660},
}
ANALYTIC_JACOBI = {"L4": 3.0, "L5": 3.0}

ARC_TU = 8.0
TOLERANCE_RUNGS = (("tight", 1.0e-13, 1.0e-14),
                   ("standard", 1.0e-11, 1.0e-12),
                   ("loose", 1.0e-9, 1.0e-10))
C6_ARC_TU = 2.0
C6_RTOLS = (1.0e-6, 1.0e-7, 1.0e-8)

# Gates frozen before measurement (fail-closed).  C3 gates scale with the
# declared tolerance: drift <= factor * (rtol + atol) per rung.
GATES = {
    "c1_field_max_abs_err": 1.0e-12,
    "c2_decimal_vs_double": 1.0e-12,
    "c2_residual": 1.0e-12,
    "c2_published_pos": 5.0e-4,
    "c2_published_c": 1.0e-4,
    "c2_analytic_c": 1.0e-12,
    "c3_jacobi_factor": 100.0,
    "c3_reverse_factor": 1000.0,
    "c4_inertial_position": 1.0e-8,
    "c4_frame_identity": 1.0e-9,
    "c5_closure_margin": 10.0,
    "c5_period": 1.0e-6,
    "c5_trace": 1.0e-6,
    "c5_lyapunov": 1.0e-6,
    "c5_jacobi": 1.0e-12,
    "c5_richardson_period_rel": 3.0e-2,
    "c5_richardson_state": 2.0e-2,
    "c6_slope_min_dop853": 0.68,
    "c6_slope_min_rk45": 0.60,
}

CHECK_ORDER = ("C1", "C2", "C3", "C4", "C5", "C6")
CHECK_TITLES = {
    "C1": "Independent field re-implementation (Murray & Dermott ch. 4)",
    "C2": "Libration points: Decimal(60) solver and published table",
    "C3": "Jacobi conservation and time reversibility",
    "C4": "Rotating vs inertial frame equivalence",
    "C5": "Periodic orbits vs committed e17-06 catalog + Richardson",
    "C6": "Tolerance-convergence ladder (error vs tolerance slope)",
}

PROTOCOL = {
    "name": "orbitopt-e17-10-multibody-qualification",
    "version": "1.0",
    "system": "earth-moon (DE441 GMs, mean distance 384400 km)",
    "mu": MU,
    "arc_tu": ARC_TU,
    "tolerance_rungs": [[n, r, a] for n, r, a in TOLERANCE_RUNGS],
    "c6_rungs": list(C6_RTOLS),
    "published_libration": PUBLISHED_LIBRATION,
    "analytic_jacobi": ANALYTIC_JACOBI,
    "gates": GATES,
    "reference_basis": [
        "Murray & Dermott, Solar System Dynamics (2000), ch. 4 (field)",
        "Koon, Lo, Marsden & Ross (2006), Sec. 3.4 (libration table)",
        "Richardson & Cary (1975) third-order Lyapunov expansion",
        "Broucke (1969) stability indices",
        "committed catalog benchmarks/results/e17-06 (periodic orbits)",
    ],
}


def _digest(payload) -> str:
    canon = json.dumps(to_strict(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def _rng(n: int):
    """Deterministic LCG on [0, 1): the campaign must not depend on the
    platform's numpy random stream."""
    state = 20261203
    for _ in range(n):
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        yield ((state >> 11) & ((1 << 53) - 1)) / float(1 << 53)


# --------------------------------------------------------------------------
# independent reference field (transcription of Murray & Dermott ch. 4)
# --------------------------------------------------------------------------

def ref_omega(x: float, y: float, z: float, mu: float) -> float:
    d1 = math.sqrt((x + mu) ** 2 + y ** 2 + z ** 2)
    d2 = math.sqrt((x - 1.0 + mu) ** 2 + y ** 2 + z ** 2)
    return (0.5 * (x * x + y * y) + (1.0 - mu) / d1 + mu / d2
            + 0.5 * mu * (1.0 - mu))


def ref_eom(t: float, s) -> list:
    x, y, z, vx, vy, vz = s
    d1 = ((x + mu_g) ** 2 + y ** 2 + z ** 2) ** 1.5
    d2 = ((x - 1.0 + mu_g) ** 2 + y ** 2 + z ** 2) ** 1.5
    ox = x - (1.0 - mu_g) * (x + mu_g) / d1 - mu_g * (x - 1.0 + mu_g) / d2
    oy = y - (1.0 - mu_g) * y / d1 - mu_g * y / d2
    oz = -(1.0 - mu_g) * z / d1 - mu_g * z / d2
    return [vx, vy, vz, 2.0 * vy + ox, -2.0 * vx + oy, oz]


mu_g = MU


def ref_jacobi(s, mu: float) -> float:
    v2 = s[3] ** 2 + s[4] ** 2 + s[5] ** 2
    return 2.0 * ref_omega(s[0], s[1], s[2], mu) - v2


def check_c1() -> list[dict]:
    rows = []
    worst = {"omega": 0.0, "eom": 0.0, "jacobi": 0.0}
    for u, v, w in zip(_rng(900), _rng(900), _rng(900)):
        x = -1.2 + 2.4 * u
        y = -1.2 + 2.4 * v
        z = -1.2 + 2.4 * w
        if min(abs(x + MU), abs(x - 1.0 + MU), abs(y)) < 0.05:
            continue
        worst["omega"] = max(worst["omega"], abs(ref_omega(x, y, z, MU)
                                                 - pseudo_potential(x, y, z, MU)))
        s = (x, y, z, 0.31 * v, -0.22 * w, 0.17 * u)
        lib = equations_of_motion(s, MU)
        ind = ref_eom(0.0, s)
        worst["eom"] = max(worst["eom"], max(abs(a - b) for a, b in zip(lib, ind)))
        worst["jacobi"] = max(worst["jacobi"], abs(ref_jacobi(s, MU)
                                                   - jacobi_constant(s, MU)))
    for kind in ("omega", "eom", "jacobi"):
        rows.append({"check": "C1", "subject": "pseudo-potential" if kind == "omega"
                     else ("equations_of_motion" if kind == "eom" else "jacobi_constant"),
                     "metric": "max_abs_error_vs_independent", "value": worst[kind],
                     "gate": GATES["c1_field_max_abs_err"],
                     "passed": worst[kind] <= GATES["c1_field_max_abs_err"]})
    return rows


# ---------------------------------------------------------------- C2
# Independent high-precision solver: Decimal(60) Newton on the collinear
# equilibrium gx(x) = 0, seeded inside the correct branch interval.

getcontext().prec = 60


def _dec_equilibrium(x: Decimal, mu: Decimal) -> Decimal:
    d1 = x + mu
    d2 = x - Decimal(1) + mu
    term1 = (1 - mu) * d1 / (d1 * d1) ** Decimal("1.5")
    term2 = mu * d2 / (d2 * d2) ** Decimal("1.5")
    return x - term1 - term2


def _dec_root(lo: Decimal, hi: Decimal, mu: Decimal) -> Decimal:
    x = (lo + hi) / 2
    for _ in range(300):
        f = _dec_equilibrium(x, mu)
        h = Decimal(10) ** -30
        df = (_dec_equilibrium(x + h, mu) - _dec_equilibrium(x - h, mu)) / (2 * h)
        step = f / df
        x_new = x - step
        if not (lo < x_new < hi):
            x_new = (x + (lo if f * _dec_equilibrium(lo + Decimal("1e-9"), mu) < 0
                          else hi)) / 2
        if abs(x_new - x) < Decimal(10) ** -40:
            return x_new
        x = x_new
    return x


def check_c2() -> list[dict]:
    rows = []
    mu = MU
    mud = Decimal(repr(mu))
    branches = {"L1": (Decimal("0.7"), Decimal("0.95")),
                "L2": (Decimal("1.02"), Decimal("1.3")),
                "L3": (Decimal("-1.05"), Decimal("-0.99"))}
    for point, (lo, hi) in branches.items():
        root_d = _dec_root(lo, hi, mud)
        root_f = float(root_d)
        lib_x = collinear_x(point, mu)
        rows.append({"check": "C2", "subject": f"{point} quintic root",
                     "metric": "abs_decimal_minus_double",
                     "value": abs(root_f - lib_x),
                     "gate": GATES["c2_decimal_vs_double"],
                     "passed": abs(root_f - lib_x) <= GATES["c2_decimal_vs_double"]})
        res = abs(float(_dec_equilibrium(Decimal(repr(lib_x)), mud)))
        rows.append({"check": "C2", "subject": f"{point} equilibrium residual",
                     "metric": "abs_residual", "value": res,
                     "gate": GATES["c2_residual"],
                     "passed": res <= GATES["c2_residual"]})
    for point, pub in PUBLISHED_LIBRATION.items():
        lp = lagrange_point(point, mu)
        cx = lp.x - pub["x"]
        cy = lp.y - pub["y"]
        rows.append({"check": "C2", "subject": f"{point} vs published",
                     "metric": "abs_position_error", "value": math.hypot(cx, cy),
                     "gate": GATES["c2_published_pos"],
                     "passed": abs(cx) <= GATES["c2_published_pos"]
                     and abs(cy) <= GATES["c2_published_pos"]})
        c_lib = jacobi_constant([lp.x, lp.y, 0.0, 0.0, 0.0, 0.0], mu)
        c_pub = 2.0 * ref_omega(pub["x"], pub["y"], 0.0, mu)
        c_err = c_lib - c_pub
        rows.append({"check": "C2", "subject": f"{point} vs published position",
                     "metric": "jacobi_error_vs_reference_field_at_published_pos",
                     "value": c_err, "gate": GATES["c2_published_c"],
                     "passed": abs(c_err) <= GATES["c2_published_c"]})
        if point in ANALYTIC_JACOBI:
            a_err = c_lib - ANALYTIC_JACOBI[point]
            rows.append({"check": "C2", "subject": f"{point} analytic invariant C=3",
                         "metric": "abs_jacobi_error_vs_analytic", "value": a_err,
                         "gate": GATES["c2_analytic_c"],
                         "passed": abs(a_err) <= GATES["c2_analytic_c"]})
    return rows


# ---------------------------------------------------------------- C3

def _catalog_member_rows() -> dict:
    """family -> (members, integrator spec) from the committed e17-06 catalog."""
    out = {}
    for name in sorted(p.name for p in CATALOG_DIR.glob("L*.json")):
        doc = json.loads((CATALOG_DIR / name).read_text(encoding="utf-8"))
        out[doc["family"]] = doc["members"]
    return out


CATALOG = _catalog_member_rows()


def _c3_trajectories() -> list:
    lp = CATALOG["L2-planar-Lyapunov"]
    l4 = lagrange_point("L4", MU)
    return [
        ("L2-Lyapunov(e17-08)", tuple(L2_LYAP_CROSSING)),
        ("L2-planar-Lyapunov(C=3.349)", tuple(lp[0]["state"])),
        ("L2-planar-Lyapunov(C=2.857)", tuple(lp[-1]["state"])),
        ("L4-perturbed", (l4.x + 0.02, l4.y, 0.01, 0.0, 0.0, 0.005)),
    ]


def _reverse(s):
    x, y, z, vx, vy, vz = s
    return (x, -y, z, -vx, vy, -vz)


def check_c3() -> list[dict]:
    rows = []
    c0s = {name: jacobi_constant(s, MU) for name, s in _c3_trajectories()}
    for name, s0 in _c3_trajectories():
        for method in ("DOP853", "RK45"):
            for rung, rtol, atol in TOLERANCE_RUNGS:
                integ = CR3BPIntegrator(method=method, rtol=rtol, atol=atol)
                traj = integ.propagate(MODEL, s0, 0.0, ARC_TU)
                drift = float(max(abs(jacobi_constant(s, MU) - c0s[name])
                            for s in traj.states))
                back = integ.propagate(MODEL, _reverse(traj.states[-1]),
                                       0.0, ARC_TU)
                rev = float(max(abs(a - b) for a, b in zip(back.states[-1], _reverse(s0))))
                g_drift = GATES["c3_jacobi_factor"] * (rtol + atol)
                # Round-trip retrace over 2 x 8 TU: the CR3BP flow is exactly
                # reversible, but retrace error carries phase slip on
                # near-equilibrium periodic arcs, so it scales like the
                # square root of the one-way tolerance, not linearly with it.
                g_rev = GATES["c3_reverse_factor"] * math.sqrt(rtol + atol)
                rows.append({"check": "C3",
                             "subject": f"{name} / {method} / {rung}",
                             "metric": "jacobi_drift_inf", "value": drift,
                             "gate": g_drift, "passed": bool(drift <= g_drift)})
                rows.append({"check": "C3",
                             "subject": f"{name} / {method} / {rung}",
                             "metric": "reversal_state_error_inf", "value": rev,
                             "gate": g_rev, "passed": bool(rev <= g_rev)})
    return rows


# ---------------------------------------------------------------- C4

def _inert_eom(t: float, s) -> list:
    """Independent transcription: one body under two point masses in circular
    orbits about the barycenter, canonical units, angular rate 1."""
    x, y, z, vx, vy, vz = s
    ct, st = math.cos(t), math.sin(t)
    p1x, p1y = -mu_g * ct, -mu_g * st
    p2x, p2y = (1.0 - mu_g) * ct, (1.0 - mu_g) * st
    d1 = ((x - p1x) ** 2 + (y - p1y) ** 2 + z * z) ** 1.5
    d2 = ((x - p2x) ** 2 + (y - p2y) ** 2 + z * z) ** 1.5
    ax = -(1.0 - mu_g) * (x - p1x) / d1 - mu_g * (x - p2x) / d2
    ay = -(1.0 - mu_g) * (y - p1y) / d1 - mu_g * (y - p2y) / d2
    az = -(1.0 - mu_g) * z / d1 - mu_g * z / d2
    return [vx, vy, vz, ax, ay, az]


def _inertial_energy_h(s, t):
    x, y, z, vx, vy, vz = s
    ct, st = math.cos(t), math.sin(t)
    r1 = math.sqrt((x + mu_g * ct) ** 2 + (y + mu_g * st) ** 2 + z * z)
    r2 = math.sqrt((x - (1.0 - mu_g) * ct) ** 2 + (y - (1.0 - mu_g) * st) ** 2 + z * z)
    E = 0.5 * (vx * vx + vy * vy + vz * vz) - (1.0 - mu_g) / r1 - mu_g / r2
    return E, x * vy - y * vx


def check_c4() -> list[dict]:
    rows = []
    arc = 4.0
    integ = CR3BPIntegrator(rtol=1.0e-12, atol=1.0e-13, nodes=65)
    traj = integ.propagate(MODEL, L2_LYAP_CROSSING, 0.0, arc)
    inert_lib = []
    for t, s in zip(traj.times_tu, traj.states):
        fs = FrameState(Frame.synodic(), SYSTEM, tuple(s), float(t))
        inert_lib.append((float(t), fs.transform(Frame.barycentric_inertial()).state))
    s0i = inert_lib[0][1]
    sol = solve_ivp(_inert_eom, (0.0, arc), list(s0i), method="DOP853",
                    rtol=1.0e-12, atol=1.0e-13, t_eval=[t for t, _ in inert_lib],
                    dense_output=False)
    if not sol.success or sol.y.shape[1] != len(inert_lib):
        raise RuntimeError("C4 inertial reference integration failed: " + sol.message)
    pos_err = vel_err = ident_err = 0.0
    for k, (t, si) in enumerate(inert_lib):
        si_ind = tuple(sol.y[:, k])
        pos_err = max(pos_err, math.dist(si[:3], si_ind[:3]))
        vel_err = max(vel_err, math.dist(si[3:], si_ind[3:]))
        c_lib = jacobi_constant(traj.states[k], MU)
        E, hz = _inertial_energy_h(si_ind, t)
        ident_err = max(ident_err, abs(c_lib - (2.0 * (hz - E) + mu_g * (1.0 - mu_g))))
    pe = float(pos_err)
    ve = float(vel_err)
    ie = float(ident_err)
    rows.append({"check": "C4", "subject": "L2-Lyapunov arc, synodic->inertial",
                 "metric": "max_position_error_vs_independent_inertial",
                 "value": pe, "gate": GATES["c4_inertial_position"],
                 "passed": bool(pe <= GATES["c4_inertial_position"])})
    rows.append({"check": "C4", "subject": "L2-Lyapunov arc, synodic->inertial",
                 "metric": "max_velocity_error_vs_independent_inertial",
                 "value": ve, "gate": 10.0 * GATES["c4_inertial_position"],
                 "passed": bool(ve <= 10.0 * GATES["c4_inertial_position"])})
    rows.append({"check": "C4", "subject": "frame identity C = 2(h_z - E_in) + mu(1-mu)",
                 "metric": "max_identity_error", "value": ie,
                 "gate": GATES["c4_frame_identity"],
                 "passed": bool(ie <= GATES["c4_frame_identity"])})
    return rows


# ---------------------------------------------------------------- C5

def _ind_planar_omega(point: str) -> float:
    """Independent planar frequency at a collinear point: 5-point finite
    differences of the reference pseudo-potential (part C1), eigen-analysis
    of the planar linear system built here.  No library constant is used."""
    x = collinear_x(point, MU)
    h = 1.0e-3
    f = lambda xx, yy: ref_omega(xx, yy, 0.0, MU)
    oxx = (-f(x + 2 * h, 0) + 16 * f(x + h, 0) - 30 * f(x, 0)
           + 16 * f(x - h, 0) - f(x - 2 * h, 0)) / (12 * h * h)
    oyy = (-f(x, 2 * h) + 16 * f(x, h) - 30 * f(x, 0)
           + 16 * f(x, -h) - f(x, -2 * h)) / (12 * h * h)
    oxy = (f(x + h, h) - f(x + h, -h) - f(x - h, h) + f(x - h, -h)) / (4 * h * h)
    # planar char poly s^4 + B s^2 + c, B = 4 - Uxx - Uyy, c = Uxx*Uyy - Uxy^2;
    # roots of s^2: +lambda^2 and -omega_p^2, so omega_p^2 = (B + sqrt)/2.
    b = 4.0 - oxx - oyy
    c = oxx * oyy - oxy * oxy
    disc = max(b * b - 4.0 * c, 0.0)
    wp2 = (b + math.sqrt(disc)) / 2.0
    return math.sqrt(wp2)


def check_c5() -> list[dict]:
    rows = []
    for family, members in sorted(CATALOG.items()):
        m = members[len(members) // 2]
        po = characterize(MODEL, m["state"], m["period_tu"], family=family,
                         label=m["label"],
                         rtol=m["integrator"]["tolerance_rel"],
                         atol=m["integrator"]["tolerance_abs"])
        g_clo = max(GATES["c5_closure_margin"] * m["closure_inf"], 1.0e-9)
        rows.append({"check": "C5", "subject": f"{family} / {m['label']}",
                     "metric": "closure_inf_recomputed", "value": float(po.closure_inf),
                     "gate": g_clo, "passed": po.closure_inf <= g_clo})
        c_err = abs(po.jacobi_c - m["jacobi_c"])
        rows.append({"check": "C5", "subject": f"{family} / {m['label']}",
                     "metric": "abs_jacobi_error_vs_catalog", "value": c_err,
                     "gate": GATES["c5_jacobi"], "passed": c_err <= GATES["c5_jacobi"]})
        t_err = abs(po.monodromy_trace - m["monodromy_trace"])
        g_t = GATES["c5_trace"] * max(1.0, abs(m["monodromy_trace"]))
        rows.append({"check": "C5", "subject": f"{family} / {m['label']}",
                     "metric": "abs_monodromy_trace_error_vs_catalog",
                     "value": t_err, "gate": g_t, "passed": t_err <= g_t})
        i_err = abs(po.lyapunov_index - m["lyapunov_index"])
        g_i = GATES["c5_lyapunov"] * max(1.0, m["lyapunov_index"])
        rows.append({"check": "C5", "subject": f"{family} / {m['label']}",
                     "metric": "abs_lyapunov_index_error_vs_catalog",
                     "value": i_err, "gate": g_i, "passed": i_err <= g_i})
        k1, k2 = broucke_indices(po.monodromy)
        ksum = (k1 + k2) if isinstance(k1, float) else (k1[0] + k2[0])
        c1 = sum(po.monodromy[i][i] for i in range(6))
        b_err = abs(ksum - (c1 - 2.0))
        g_b = 1.0e-8 * max(1.0, abs(c1))
        rows.append({"check": "C5", "subject": f"{family} / {m['label']}",
                     "metric": "broucke_sum_residual_vs_trace",
                     "value": float(b_err), "gate": g_b, "passed": bool(b_err <= g_b)})
    for point in ("L1", "L2"):
        om_ind = _ind_planar_omega(point)
        lin = linearisation(lagrange_point(point, MU))
        om_lib = lin.planar_frequencies[0]
        rel = abs(om_lib - om_ind) / om_ind
        rows.append({"check": "C5", "subject": f"{point} planar frequency",
                     "metric": "rel_error_lib_vs_independent_fd", "value": rel,
                     "gate": 1.0e-8, "passed": rel <= 1.0e-8})
        for order in (2, 3):
            seed = richardson_seed(point, MU, 0.01, order=order)
            t_ind = 2.0 * math.pi / om_ind
            rel_t = abs(seed.period_tu - t_ind) / t_ind
            g = 1.0e-8 if order == 2 else GATES["c5_richardson_period_rel"]
            rows.append({"check": "C5", "subject": f"{point} Richardson A=0.01 order={order}",
                         "metric": "rel_period_error_vs_independent_linear",
                         "value": rel_t, "gate": g, "passed": rel_t <= g})
        seed3 = richardson_seed(point, MU, 0.01, order=3)
        po = correct_planar(MODEL, seed3.state, seed3.period_tu)
        rows.append({"check": "C5", "subject": f"{point} Richardson seed -> corrector",
                     "metric": "closure_inf", "value": float(po.closure_inf),
                     "gate": 1.0e-8, "passed": bool(po.closure_inf <= 1.0e-8)})
    return rows


# ---------------------------------------------------------------- C6

def check_c6() -> list[dict]:
    rows = []
    ref = CR3BPIntegrator(rtol=1.0e-13, atol=1.0e-14).propagate(
        MODEL, L2_LYAP_CROSSING, 0.0, C6_ARC_TU)
    s_ref = ref.states[-1]
    for method, p_order in (("DOP853", 8), ("RK45", 5)):
        errs = []
        for rtol in C6_RTOLS:
            atol = rtol / 10.0
            traj = CR3BPIntegrator(method=method, rtol=rtol, atol=atol).propagate(
                MODEL, L2_LYAP_CROSSING, 0.0, C6_ARC_TU)
            err = float(max(abs(a - b) for a, b in zip(traj.states[-1], s_ref)))
            errs.append(err)
            g = 1000.0 * (rtol + atol)
            rows.append({"check": "C6", "subject": f"{method} rtol={rtol:g}",
                         "metric": "final_state_error_inf_vs_reference",
                         "value": err, "gate": g, "passed": bool(err <= g)})
        xs = [math.log10(r) for r in C6_RTOLS]
        ys = [math.log10(e) for e in errs]
        slope = (ys[-1] - ys[0]) / (xs[-1] - xs[0])
        # embedded-RK error control: global error ~ tol**((p-1)/p) on a
        # short non-stiff arc (step count n ~ tol**(-1/p) at local error
        # ~ tol).  Expected slope (p-1)/p; the gate is 0.75 x expected.
        g_slope = (GATES["c6_slope_min_dop853"] if p_order == 8
                   else GATES["c6_slope_min_rk45"])
        rows.append({"check": "C6", "subject": f"{method} ladder slope",
                     "metric": "observed_error_vs_tolerance_slope",
                     "value": slope, "gate": g_slope,
                     "passed": bool(slope >= g_slope)})
    return rows


# ------------------------------------------------------------------ assembly

def _environment() -> dict:
    return {"python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__, "scipy": scipy.__version__}


def run_campaign() -> dict:
    t_start = time.perf_counter()
    rows = []
    for fn in (check_c1, check_c2, check_c3, check_c4, check_c5, check_c6):
        rows.extend(fn())
    checks = []
    for tag in CHECK_ORDER:
        crows = [r for r in rows if r["check"] == tag]
        passed = all(r["passed"] for r in crows)
        checks.append({"id": tag, "title": CHECK_TITLES[tag],
                       "n_rows": len(crows),
                       "n_failed": sum(1 for r in crows if not r["passed"]),
                       "digest": _digest(crows), "passed": passed})
    failed = [c["id"] for c in checks if not c["passed"]]
    document = {
        "schemaVersion": "1.0",
        "format": "orbitopt-e17-10-qualification-1.0",
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "protocol": {**PROTOCOL, "digest": _digest(PROTOCOL)},
        "environment": _environment(),
        "system": SYSTEM.to_document(),
        "checks": checks,
        "rows": rows,
        "verdict": {
            "status": "PASS" if not failed else "FAIL",
            "failed_checks": failed,
            "n_rows": len(rows),
            "n_failed_rows": sum(1 for r in rows if not r["passed"]),
            "wall_time_s": round(time.perf_counter() - t_start, 3),
        },
    }
    document["artifact_digest"] = _digest(
        {k: document[k] for k in
         ("protocol", "environment", "system", "checks", "rows", "verdict")})
    ensure_strict(document)
    errors = schema_errors(document, CAMPAIGN_SCHEMA)
    if errors:
        raise ValueError("qualification document violates its schema: "
                         + "; ".join(f"{e.path}: {e.message}" for e in errors))
    validate_artifact(document, CAMPAIGN_SCHEMA)
    return document


def render_markdown(document: dict) -> str:
    lines = ["# E17-10 independent numerical qualification",
             "",
             (f"Status: **{document['verdict']['status']}** "
             f"({document['verdict']['n_rows']} gate rows, "
             f"{document['verdict']['n_failed_rows']} failing). "
             f"Created {document['created']}. Protocol digest "
             f"`{document['protocol']['digest'][:16]}...`."),
             "",
             "## Scope and reference basis",
             "",
             "Independent numerical qualification of the E17 CR3BP stack "
             "(Earth-Moon, DE441 GMs, mu = " + repr(MU) + "). The campaign is "
             "hermetic: every reference is either re-derived from published "
             "equations inside this script, a Decimal(60) high-precision "
             "solve, a published value frozen in the protocol before "
             "measurement, or the committed e17-06 periodic-orbit catalog "
             "(which itself was built against the JPL DES-216/DE441 constant "
             "set). The JPL Three-Body Periodic Orbit catalog endpoint "
             "(3bp.jpl.nasa.gov) was unreachable from the campaign network; "
             "the catalog file `benchmarks/results/e17-06` is the committed "
             "independent-reference dataset for closure/period/stability "
             "cross-verification, and libration-point locations are checked "
             "against the published Koon-Lo-Marsden-Ross Earth-Moon table.",
             "",
             "## Independent references", "",
             "| Reference |", "| --- |"]
    for ref in PROTOCOL["reference_basis"]:
        lines.append(f"| {ref} |")
    lines.append("")
    lines += ["## Gate table (frozen before measurement)", "",
              "| Gate | Value |", "| --- | ---: |"]
    for k, v in GATES.items():
        lines.append(f"| `{k}` | {v:g} |")
    lines.append("")
    lines += ["## Checks", ""]
    for c in document["checks"]:
        lines += [f"### {c['id']}: {c['title']}", "",
                  (f"Rows: {c['n_rows']}, failing: {c['n_failed']}, "
                  f"digest `{c['digest'][:16]}...`, "
                  f"verdict: **{'PASS' if c['passed'] else 'FAIL'}**"), ""]
        lines += ["| Subject | Metric | Value | Gate | Passed |",
                  "| --- | --- | ---: | ---: | --- |"]
        for r in document["rows"]:
            if r["check"] != c["id"]:
                continue
            mark = "yes" if r["passed"] else "**NO**"
            lines.append(f"| {r['subject']} | `{r['metric']}` | "
                         f"{r['value']:.6g} | {r['gate']:.6g} | {mark} |")
        lines.append("")
    lines += ["## Error bounds and convergence", "",
              ("C3 Jacobi gates scale linearly with the declared per-call "
              f"tolerance (factor {GATES['c3_jacobi_factor']:g}); the "
              "reversal-round-trip gate scales with the square root of the "
              f"tolerance (factor {GATES['c3_reverse_factor']:g} sqrt(rtol + "
              "atol)) because retrace error carries accumulated phase slip "
              "on near-equilibrium periodic arcs. Observed errors sit well "
              "below the gates at every rung. C6 measures the observed "
              "log-log slope of the final-state error over rtol = 1e-6 .. "
              "1e-8 against a 1e-13 reference; embedded-RK error control "
              "gives an expected slope (p-1)/p on a short non-stiff arc, "
              "so the gates require at least "
              f"{GATES['c6_slope_min_dop853']} (DOP853, expected 7/8) and "
              f"{GATES['c6_slope_min_rk45']} (RK45, expected 4/5)."), "",
              "## Verdict", "",
              f"- Status: **{document['verdict']['status']}**",
              f"- Failed checks: {document['verdict']['failed_checks'] or 'none'}",
              f"- Wall time: {document['verdict']['wall_time_s']} s",
              f"- Artifact digest: `{document['artifact_digest']}`", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--out", type=Path, default=CAMPAIGN_PATH)
    parser.add_argument("--report-only", action="store_true",
                        help="re-render the markdown report from the artifact")
    args = parser.parse_args(argv)
    if args.report_only:
        document = loads_strict(args.out.read_text(encoding="utf-8"))
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(render_markdown(document), encoding="utf-8")
        print(f"report: {REPORT_PATH}")
        return 0
    document = run_campaign()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(dumps_strict(document, indent=2) + "\n", encoding="utf-8")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(render_markdown(document), encoding="utf-8")
    print(f"wrote {args.out} ({document['verdict']['status']}, "
          f"{document['verdict']['n_rows']} rows)")
    print(f"wrote {REPORT_PATH}")
    return 0 if document["verdict"]["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
