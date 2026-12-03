#!/usr/bin/env python3
"""E13-07b (Q-12): which process model the cross-track per-axis ANEES needs,
decided on TRAIN draws before the holdout is flown.

The c4f-era qualification (``bench_e13_07b_navigation_consistency.py`` at
b795951) failed only the per-epoch half of the per-axis ANEES gate: the
cross-track rate ANEES ran ~2 from 800-1600 s and ~0.5 after 2400 s. This
study answers, with numbers, the three questions behind the fix:

1. ``ideal_filter`` -- is the 0.70 epoch-in-band floor reachable at all with
   N = 24 / 22 runs? A filter that is consistent by construction (truth
   drawn from its own CW + white-acceleration model, exact Kalman filter,
   the bench's cadence and sensor) is scored the bench's way over many
   ensembles.
2. ``residuals`` -- what is the cross-track model error? One-interval (20 s)
   prediction residuals of the campaign truth along each calibration draw's
   open-loop plan (``gnc_campaign.calibrate_q_accel``'s draws), for CW and
   for J2-aware models, with the cross-track profile along the flight.
3. ``replay`` -- which process model makes the filter consistent per axis?
   Open-loop flights of train draws (drift, executed gate burn, transfer,
   executed arrival burn, 60 s coast) with synthetic 2 m / 3 mm/s readings
   every 20 s into ``RelativeNavEKF``; per candidate the density is tuned
   on index 0 with the bench's own rule and scored on indices 3 and 1.
   No holdout draw is flown.

Usage: ``python benchmarks/bench_e13_07b_process_model_study.py --jobs 24``
(a few minutes at 24 jobs). Writes
``docs/benchmarks/e13_07b_process_model_study.json``.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from orbitopt.gnc.contracts import Observation  # noqa: E402
from orbitopt.gnc.ekf import (CwProcess, NonlinearRelativeProcess, RelativeNavEKF,  # noqa: E402
                              RelativePosition, RelativeVelocity, Stacked, _roll_block,
                              cw_dynamics, lvlh_relative_dynamics, lvlh_roll_rate,
                              rolling_lvlh_rate, white_noise_acceleration_q)
from orbitopt.gnc.nav_metrics import axis_anees, chi_square_interval  # noqa: E402
from orbitopt.mission.contract import Epoch  # noqa: E402
from orbitopt.mission.multispacecraft import RelativeState  # noqa: E402
from orbitopt.relative.cw import cw_state_transition  # noqa: E402
from orbitopt.relative.frames import eci_to_lvlh  # noqa: E402
from orbitopt.relative.propagation import EARTH_J2, _accel, propagate_pair  # noqa: E402
from orbitopt.rendezvous import canonical_plan, load_reference_config  # noqa: E402
from orbitopt.rendezvous import gnc_campaign as gc  # noqa: E402
from orbitopt.rendezvous import robustness as rb  # noqa: E402

KIND = "orbitopt.e13-07b.process-model-study.1.0"
OUT = REPO / "docs/benchmarks/e13_07b_process_model_study.json"
INTERVAL_S = 20.0          # sensor period: the interval the filter predicts across
CADENCE_S = 10.0
SIGMA = (2.0, 0.003)       # the campaign's RelNAV-class sensor
EPOCH_FLOOR = 0.70
TUNE_ROUNDS = 5            # the bench's rule, two rounds longer: some candidates start far off
TUNE_EXPONENT, TUNE_CLIP = 1.2, (0.1, 10.0)
B795951_Q = (3.27e-7, 3.17e-7, 2.20e-8)   # the constant per-axis q that failed at b795951
TIME_BINS = np.arange(0.0, 4401.0, 400.0)

CFG = load_reference_config()
CAMP = rb.load_reference_campaign()
TOF = float(canonical_plan(CFG).plan.tof_s)
MODEL = CAMP.disturbances
FRAME, MU = CFG.dynamics.frame, float(CFG.dynamics.mu)
R0C, V0C, R0D, V0D = gc.initial_states(CFG)
DT = float(CAMP.sample_dt_s)
REF = gc._reference(CFG, TOF + 3600.0)
NAV_ACCEL = gc._nav_chief_accel(CFG)
STACK = Stacked((RelativePosition(), RelativeVelocity()))


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
# 1. the ideal filter
# ---------------------------------------------------------------------------

def ideal_filter(q_axes, n_runs: int, n_ensembles: int, seed: int, n_epochs: int = 202) -> dict:
    """Epoch-in-band rate of the per-axis ANEES for an exactly consistent
    filter: e = x_true - x_est of n_runs x n_ensembles independent runs
    through the filter's own linear model; P is the same for every run."""
    rng = np.random.default_rng(seed)
    n = float(REF.mean_motion)
    phi, qd = cw_state_transition(n, CADENCE_S), white_noise_acceleration_q(tuple(q_axes), CADENCE_S)
    r = np.diag([SIGMA[0] ** 2] * 3 + [SIGMA[1] ** 2] * 3)
    p = np.diag([s * s for s in MODEL.initial_state.sigma_pos_lvlh_m]
                + [s * s for s in MODEL.initial_state.sigma_vel_lvlh_m_s])
    lq, lr = np.linalg.cholesky(qd), np.linalg.cholesky(r)
    b = n_runs * n_ensembles
    e = rng.standard_normal((b, 6)) @ np.linalg.cholesky(p).T
    ratios = np.empty((n_epochs, b, 6))
    lo, hi = (v / n_runs for v in chi_square_interval(n_runs, 0.95))
    for k in range(n_epochs + 10):                    # 10 warm-up updates, then score
        for _ in range(int(round(INTERVAL_S / CADENCE_S))):
            e = e @ phi.T + rng.standard_normal((b, 6)) @ lq.T
            p = phi @ p @ phi.T + qd
        gain = p @ np.linalg.inv(p + r)
        e = e - (e + rng.standard_normal((b, 6)) @ lr.T) @ gain.T
        ikh = np.eye(6) - gain
        p = ikh @ p @ ikh.T + gain @ r @ gain.T
        if k >= 10:
            ratios[k - 10] = e * e / np.diag(p)
    per_epoch = ratios.reshape(n_epochs, n_ensembles, n_runs, 6).mean(axis=2)
    inside = ((per_epoch >= lo) & (per_epoch <= hi)).mean(axis=0)       # (ensembles, 6)
    return {"n_runs": n_runs, "n_ensembles": n_ensembles, "n_epochs": n_epochs,
            "q_m2_s3": list(q_axes), "band": [lo, hi],
            "epoch_inside_rate_mean": inside.mean(axis=0).tolist(),
            "epoch_inside_rate_p05": np.percentile(inside, 5, axis=0).tolist(),
            "p_rate_below_floor": (inside < EPOCH_FLOOR).mean(axis=0).tolist(),
            "p_all_six_axes_at_or_above_floor": float(np.all(inside >= EPOCH_FLOOR,
                                                             axis=1).mean())}


# ---------------------------------------------------------------------------
# truth flights of train draws (open loop, the campaign's physics)
# ---------------------------------------------------------------------------

def _truth_flight(cluster: int, index: int):
    """States on the 5 s grid plus the burn epochs (post-impulse) of one
    train draw flown open loop: drift, executed gate burn, transfer,
    executed arrival burn, 60 s coast."""
    draws = rb.draw_sample(MODEL, int(CAMP.train.seed_base), cluster, index)
    sol = rb.plan_sample(CFG, TOF, draws)
    t1, tf = float(sol["t1"]), float(sol["t1"]) + float(sol["tof"])
    t_end = tf + 60.0
    dv1, dv2 = rb._executed_burns(sol, draws)
    j2_truth = EARTH_J2 * draws.j2_factor

    def deriv(y):
        return rb._truth_deriv(y, MU, j2_truth, MODEL.drag, draws.drag_factor)

    times = np.unique(np.concatenate((np.arange(0.0, t_end + 1e-9, DT), [t1, tf, t_end])))
    y = np.concatenate((R0C, R0D, V0C, V0D))
    states = {0.0: y.copy()}
    for a, b in zip(times[:-1], times[1:]):
        y = rb._integrate_pair(y, np.array([a, b]), deriv, sub_dt=DT, integrator="rk4")[-1]
        for t_burn, dv in ((t1, dv1), (tf, dv2)):
            if abs(b - t_burn) < 1e-9:
                y = y.copy()
                y[9:12] += dv
        states[round(float(b), 6)] = y.copy()
    return draws, t1, tf, t_end, (dv1, dv2), states


def _rolling(y: np.ndarray) -> np.ndarray:
    """Rows of (rho, d(rho)/dt) in the filter's rolling convention from pair states."""
    rho, rd = eci_to_lvlh(y[..., 0:3], y[..., 6:9], y[..., 3:6] - y[..., 0:3],
                          y[..., 9:12] - y[..., 6:9], FRAME, where="study")
    return np.concatenate((rho, rolling_lvlh_rate(rho, rd, y[..., 0:3], y[..., 6:9],
                                                  NAV_ACCEL(y[..., 0:3]))), axis=-1)


def _rk4_pairs(y: np.ndarray, j2: float, span: float, steps: int) -> np.ndarray:
    def f(z):
        return np.concatenate((z[:, 6:9], z[:, 9:12], _accel(z[:, 0:3], MU, j2),
                               _accel(z[:, 3:6], MU, j2)), axis=1)
    h = span / steps
    for _ in range(steps):
        k1 = f(y)
        k2 = f(y + 0.5 * h * k1)
        k3 = f(y + 0.5 * h * k2)
        k4 = f(y + h * k3)
        y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return y


# ---------------------------------------------------------------------------
# 2. one-interval residuals
# ---------------------------------------------------------------------------

def _residual_worker(job) -> dict:
    cluster, index = job
    draws, t1, tf, _, _, states = _truth_flight(cluster, index)
    lag = int(round(INTERVAL_S / DT))
    phi_cw = cw_state_transition(float(REF.mean_motion), INTERVAL_S)
    out: dict = {"t": []}
    full = np.arange(0.0, tf, DT)
    for grid in (full[full < t1 - 1e-9], full[full > t1 + 1e-9]):   # no interval spans a burn
        y = np.array([states[round(float(t), 6)] for t in grid])
        ya, yb = y[:-lag], y[lag:]
        xa, xb = _rolling(ya), _rolling(yb)
        res = {"cw": xb - xa @ phi_cw.T}
        a = lvlh_relative_dynamics(ya[:, 0:3], ya[:, 6:9], NAV_ACCEL)
        res["j2_linear"] = xb - np.einsum("kij,kj->ki", _expm_batch(a * INTERVAL_S), xa)
        p = _rk4_pairs(ya.copy(), EARTH_J2, INTERVAL_S, lag)
        res["j2_nonlinear_own_chief"] = xb - _rolling(p)
        truth_frame = yb.copy()
        truth_frame[:, 3:6] = yb[:, 0:3] + p[:, 3:6] - p[:, 0:3]
        truth_frame[:, 9:12] = yb[:, 6:9] + p[:, 9:12] - p[:, 6:9]
        res["j2_nonlinear_truth_frame"] = xb - _rolling(truth_frame)
        pj = _rk4_pairs(ya.copy(), EARTH_J2 * draws.j2_factor, INTERVAL_S, lag)
        res["j2_true_coefficient"] = xb - _rolling(pj)
        out["t"].append(grid[:-lag])
        for name, w in res.items():
            out.setdefault(name, []).append(w)
    return {k: np.concatenate(v) for k, v in out.items()}


def _expm_batch(m: np.ndarray, terms: int = 12) -> np.ndarray:
    """exp(m) by Taylor series for m = A T: past the unit kinematic block
    every power gains a factor ~ (n T)^2 ~ 5e-4, so 12 terms are exact to
    rounding."""
    out = np.broadcast_to(np.eye(m.shape[-1]), m.shape).copy()
    term = out.copy()
    for k in range(1, terms):
        term = term @ m / k
        out = out + term
    return out


def residuals(n_clusters: int, n_per_cluster: int, pool) -> dict:
    jobs = [(c, i) for c in range(n_clusters) for i in range(n_per_cluster)]
    parts = list(pool.map(_residual_worker, jobs))
    t = np.concatenate([p["t"] for p in parts])
    models = [k for k in parts[0] if k != "t"]
    out = {"n_draws": len(jobs), "n_residuals": int(t.size), "interval_s": INTERVAL_S,
           "time_bins_s": TIME_BINS.tolist(), "models": {}}
    cw_ms = None
    for name in models:
        w = np.concatenate([p[name] for p in parts])
        ms = np.mean(w * w, axis=0)
        cw_ms = ms if name == "cw" else cw_ms
        q = ms[3:] / INTERVAL_S
        prof = [float(np.sqrt(np.mean(w[(t >= lo) & (t < hi), 5] ** 2)))
                if np.any((t >= lo) & (t < hi)) else None
                for lo, hi in zip(TIME_BINS[:-1], TIME_BINS[1:])]
        out["models"][name] = {
            "rms_position_m": np.sqrt(ms[:3]).tolist(), "rms_velocity_m_s": np.sqrt(ms[3:]).tolist(),
            "per_axis_q_m2_s3": q.tolist(),
            "position_block_over_wna": (ms[:3] / (q * INTERVAL_S ** 3 / 3.0)).tolist(),
            "second_moment_removed_vs_cw": (1.0 - ms / cw_ms).tolist(),
            "cross_track_rate_rms_by_time_bin_m_s": prof}
    return out


# ---------------------------------------------------------------------------
# 3. filter replay
# ---------------------------------------------------------------------------

class _ChiefFrameJ2(NonlinearRelativeProcess):
    """Two-body + nominal J2 relative propagation whose frame at both ends of
    every interval is the TRUTH chief (the frame the readings use): the most
    a deterministic nominal-J2 model can do, given a chief ephemeris."""

    def __init__(self, chief, j2):
        super().__init__(chief(0.0)[:3], chief(0.0)[3:], frame=FRAME, mu=MU, j2=j2)
        self._truth_chief = chief

    def _propagate(self, xs, u, dt):
        c0, c1 = self._truth_chief(self.t_s), self._truth_chief(self.t_s + float(dt))
        self._chief = np.stack((c0[:3], c0[3:]))
        dep = self._deputy0(xs, u)
        k = len(xs)
        tr = propagate_pair(np.repeat(c0[None, :3], k, 0), np.repeat(c0[None, 3:], k, 0),
                            dep[:, :3], dep[:, 3:], [0.0, float(dt)], frame=FRAME, mu=MU,
                            j2=self.j2, sub_dt=self.sub_dt, where="study")
        rho, rd = eci_to_lvlh(np.repeat(c1[None, :3], k, 0), np.repeat(c1[None, 3:], k, 0),
                              tr.deputy_r[:, -1] - tr.chief_r[:, -1],
                              tr.deputy_v[:, -1] - tr.chief_v[:, -1], FRAME, where="study")
        return np.hstack((rho, rd)), c1[:3], c1[3:]


CANDIDATES = {
    "cw_constant": "CW on the rolling-rate state, one constant density per axis (b795951)",
    "j2_nonlinear": "NonlinearRelativeProcess: two-body + nominal J2, its own chief from t0",
    "j2_nonlinear_chief_frame": "two-body + nominal J2, frames of the truth chief at both ends",
    "j2_true_coefficient": "as j2_nonlinear_chief_frame with the draw's own J2 coefficient "
                           "(an oracle: navigation cannot know it)",
    "cw_shaped_cross": "CW on the rolling-rate state, cross-track density q_c + tau_c a_c^2 "
                       "(RelativeNavEKF q_shape_tau_s)",
}


def _start(calib: dict, name: str) -> tuple:
    """(q, tau) a candidate starts tuning from: its own one-interval densities."""
    m = calib["models"]
    if name == "cw_constant":
        return tuple(m["cw"]["per_axis_q_m2_s3"]), (0.0, 0.0, 0.0)
    if name == "cw_shaped_cross":
        q = m["cw"]["per_axis_q_m2_s3"][:2] + [m["j2_linear"]["per_axis_q_m2_s3"][2]]
        return tuple(q), (0.0, 0.0, INTERVAL_S)
    key = {"j2_nonlinear": "j2_nonlinear_own_chief",
           "j2_nonlinear_chief_frame": "j2_nonlinear_truth_frame",
           "j2_true_coefficient": "j2_true_coefficient"}[name]
    return tuple(max(v, 1e-13) for v in m[key]["per_axis_q_m2_s3"]), (0.0, 0.0, 0.0)


def _obs(t, s, rng, rec) -> Observation:
    dr = s[3:6] - s[0:3] + SIGMA[0] * rng.standard_normal(3)
    dv = s[9:12] - s[6:9] + SIGMA[1] * rng.standard_normal(3)
    rs = RelativeState(target_id="tgt", chaser_id="chaser", epoch=Epoch(9000.0 + t, "TDB"),
                       frame=FRAME, r_rel_m=tuple(float(v) for v in dr),
                       v_rel_m_s=tuple(float(v) for v in dv))
    return Observation(record_id=rec, sensor_id="relnav", t_sample_s=float(t),
                       t_available_s=float(t), latency_s=0.0, relative_state=rs,
                       covariance_position_m2=tuple((SIGMA[0] ** 2 * np.eye(3)).ravel()),
                       covariance_velocity_m2_s2=tuple((SIGMA[1] ** 2 * np.eye(3)).ravel()))


def _replay_worker(job) -> dict:
    cluster, index, name, q, tau = job
    draws, t1, tf, t_end, (dv1, dv2), states = _truth_flight(cluster, index)

    def chief(t):
        s = states[round(float(t), 6)]
        return np.concatenate((s[0:3], s[6:9]))

    roll = name.startswith("cw")
    r0c_b, v0c_b, r0d_b, v0d_b = rb._planning_view(CFG, draws)
    rho0, rd0 = eci_to_lvlh(r0c_b, v0c_b, r0d_b - r0c_b, v0d_b - v0c_b, FRAME, where="study x0")
    if roll:
        rd0 = rolling_lvlh_rate(rho0, rd0, r0c_b, v0c_b, NAV_ACCEL(r0c_b))
    p0 = np.diag([s * s for s in MODEL.initial_state.sigma_pos_lvlh_m]
                 + [s * s for s in MODEL.initial_state.sigma_vel_lvlh_m_s])
    if roll:
        process = CwProcess(REF.mean_motion)
    elif name == "j2_nonlinear":
        process = NonlinearRelativeProcess(R0C, V0C, frame=FRAME, mu=MU, j2=EARTH_J2)
    else:
        process = _ChiefFrameJ2(chief, EARTH_J2 if name == "j2_nonlinear_chief_frame"
                                else EARTH_J2 * draws.j2_factor)
    filt = RelativeNavEKF(process, np.concatenate((rho0, rd0)), p0, q_accel_m2_s3=tuple(q),
                          chief_accel=NAV_ACCEL if roll else None,
                          q_shape_tau_s=tuple(tau) if any(tau) else None)
    rng = np.random.default_rng([536, cluster, index])
    rows_t, rows_r = [], []
    for k, tick in enumerate(np.arange(CADENCE_S, t_end + 1e-9, CADENCE_S)):
        for t_burn, dv in ((t1, dv1), (tf, dv2)):
            if filt.t_s + 1e-9 < t_burn < tick - 1e-9:
                filt.predict(t_burn - filt.t_s)
                c = chief(t_burn)
                filt.predict(tick - t_burn, u=eci_to_lvlh(c[:3], c[3:], np.zeros(3), dv,
                                                         FRAME, where="study u")[1])
        if filt.t_s < tick - 1e-9:
            filt.predict(tick - filt.t_s)
        if abs(tick / INTERVAL_S - round(tick / INTERVAL_S)) > 1e-9:
            continue
        s = states[round(float(tick), 6)]
        o = _obs(tick, s, rng, f"obs-{k}")
        filt.update_from_observations({"RelativePosition": o, "RelativeVelocity": o}, STACK,
                                      s[0:3], s[6:9])
        x, p = filt.x, filt.P
        if roll:                                  # back to eci_to_lvlh's rate, as published
            back = np.eye(6)
            back[3:, :3] = -_roll_block(lvlh_roll_rate(s[0:3], s[6:9], NAV_ACCEL(s[0:3])))
            x, p = back @ x, back @ p @ back.T
        rho, rd = eci_to_lvlh(s[0:3], s[6:9], s[3:6] - s[0:3], s[9:12] - s[6:9], FRAME,
                              where="study truth")
        e = x - np.concatenate((rho, rd))
        rows_t.append(round(float(tick), 6))
        rows_r.append(e * e / np.diag(p))
    return {"t": rows_t, "r": np.asarray(rows_r)}


def _anees(runs: list) -> dict:
    common = sorted(set.intersection(*(set(r["t"]) for r in runs)))
    ratios = np.array([[r["r"][r["t"].index(t)] for t in common] for r in runs])
    a = axis_anees(ratios, 0.95)
    per_epoch, t = ratios.mean(axis=0), np.asarray(common)
    edges = np.linspace(t[0], t[-1] + 1.0, 11)
    a["cross_track_rate_anees_by_tenth"] = [float(per_epoch[(t >= lo) & (t < hi), 5].mean())
                                            for lo, hi in zip(edges[:-1], edges[1:])]
    a["passes_per_axis_gate"] = bool(
        all(a["band"][0] <= v <= a["band"][1] for v in a["anees_per_axis"])
        and all(v >= EPOCH_FLOOR for v in a["epoch_inside_rate_per_axis"]))
    return a


def replay(calib: dict, name: str, n_clusters: int, pool) -> dict:
    def fly(index, q, tau):
        return _anees(list(pool.map(_replay_worker, [(c, index, name, q, tau)
                                                     for c in range(n_clusters)])))
    q, tau = _start(calib, name)
    rounds = []
    for k in range(TUNE_ROUNDS):
        a = fly(0, q, tau)
        step = [float(np.clip(v ** TUNE_EXPONENT, *TUNE_CLIP)) for v in a["anees_per_axis"][3:]]
        rounds.append({"q_m2_s3": list(q), "q_shape_tau_s": list(tau),
                       "anees_per_axis": a["anees_per_axis"], "step": step})
        q = tuple(v * s for v, s in zip(q, step))
        tau = tuple(v * s for v, s in zip(tau, step))
    out = {"description": CANDIDATES[name], "tuning_rounds": rounds,
           "q_m2_s3": list(q), "q_shape_tau_s": list(tau)}
    for index in (0, 3, 1):
        out[f"train_index_{index}"] = fly(index, q, tau)
    print(f"{name}: " + ", ".join(
        f"idx{i} rates {np.round(out[f'train_index_{i}']['epoch_inside_rate_per_axis'], 2)}"
        for i in (0, 3, 1)), flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--clusters", type=int, default=22)
    ap.add_argument("--calib-per-cluster", type=int, default=3)
    ap.add_argument("--ensembles", type=int, default=1000)
    ap.add_argument("-o", "--out", default=str(OUT))
    args = ap.parse_args()
    t_start = time.time()
    ideal = {f"N{n}_{tag}": ideal_filter(q, n, args.ensembles, seed)
             for seed, (tag, q) in enumerate((("b795951_q", B795951_Q),
                                              ("small_q", (1e-10, 1e-10, 1e-11))))
             for n in (24, 22)}
    print("ideal filter, P(all six axes >= floor):",
          {k: round(v["p_all_six_axes_at_or_above_floor"], 4) for k, v in ideal.items()},
          flush=True)
    with ProcessPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        calib = residuals(args.clusters, args.calib_per_cluster, pool)
        print("residual cross-track rate rms (m/s):",
              {k: f"{v['rms_velocity_m_s'][2]:.2e}" for k, v in calib["models"].items()},
              flush=True)
        replays = {name: replay(calib, name, args.clusters, pool) for name in CANDIDATES}
    doc = {
        "kind": KIND, "schema_version": 1,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task": {"openproject": 536, "carry_over": "Q-12", "epic": 533},
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "numpy": np.__version__, "git_sha": _git_sha(), "jobs": int(args.jobs)},
        "train_only": {"seed_base": int(CAMP.train.seed_base), "clusters": args.clusters,
                       "residual_indices": list(range(args.calib_per_cluster)),
                       "replay_tuning_index": 0, "replay_scored_indices": [0, 3, 1]},
        "epoch_floor": EPOCH_FLOOR,
        "ideal_filter": ideal,
        "residuals": calib,
        "replay": {"method": "open-loop train flights, synthetic readings every "
                             f"{INTERVAL_S:.0f} s (no latency), {CADENCE_S:.0f} s predicts, "
                             f"{TUNE_ROUNDS} rounds of the bench's velocity-ANEES rule on index 0",
                   "candidates": replays},
        "runtime_s": round(time.time() - t_start, 1),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(f"wrote {out} [{doc['runtime_s']:.0f}s]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
