#!/usr/bin/env python3
"""E13-07b (Q-12): navigation-consistency RE-QUALIFICATION of the E13-04
closed-loop campaign — diagnose, calibrate, re-qualify, and preserve.

E13-07 (task #472, ``docs/benchmarks/e13_07_gnc_independent_reflight.md``)
re-flew the 24 reference closed-loop samples against independent dynamics and
matched 24/24 verdicts — but its navigation-consistency line FAILED 24/24:
every estimate-NEES stream was grossly over its gate (mean NEES/dof ~ 13.8,
~74 % gate violations) while every observation-NIS stream passed. NIS passing
while NEES fails says the filter's POSTERIOR is under-dispersed: its
covariance shrinks faster than its errors do, which points at the process
noise being too small for the unmodelled dynamics, not at the measurements.

This benchmark closes that carry-over item:

* DIAGNOSE — re-fly the same 24 reference samples with the declared (frozen)
  process noise and reproduce the failure record-for-record (identity guard
  against the frozen E13-07 artifact: violation counts exact, NEES mean
  within 0.01 %), decomposing each stream by LVLH axis and window;
* CALIBRATE — measure the CW model error on the campaign's truth physics
  (``gnc_campaign.calibrate_q_accel``) on the TRAIN arm only: one-interval
  residuals per LVLH axis, in both ``rho_dot`` conventions. In
  ``eci_to_lvlh``'s normal-only convention the cross-track POSITION block is
  hundreds of times what any white-acceleration density implies: under J2
  the LVLH axes roll about the radial axis, so ``rho_dot`` is not
  ``d(rho)/dt`` (~13 mm/s cross-track). In the rolling convention that
  term is gone (radial and along-track have the white-acceleration shape;
  cross-track keeps a ~3x position block, the J2 dynamics CW leaves out).
  That cross-track term is ``(A - A_CW) x`` with ``A`` the two-body + J2
  ``ekf.lvlh_relative_dynamics``: it carries ~99.9% of the cross-track
  velocity residual and changes many-fold along the transfer, so the
  cross-track density follows it (``q_c + tau_c a_c^2``, the
  ``omitted_cw_term`` split of the calibration) instead of staying
  constant. Why not model it instead: see
  ``bench_e13_07b_process_model_study.py``.
   The measured per-axis densities then set the start of a short tuning
   loop on closed-loop flights of the same train calibration draws
   (velocity ANEES to 1 per axis; the position axes are not tuned and stay
   the check). The last gate that fix left open was the train ensemble's
   cross-track POSITION epoch rate (0.59 against the declared 0.70): a
   position-level under-dispersion a velocity density cannot carry
   without over-covering velocity. The filter therefore also takes a
   position-only roll noise, ``(scale * dt * w_x)^2 * m m'`` on the
   position block (``RelativeNavEKF(roll_position_noise_scale=...)``,
   ``m = (0, rho_z, -rho_y)``), whose scale is chosen by grid search on
   pooled flights of ALL calibration indices (0..calib_per-1, train arm
   only, disjoint from the ensemble index) for the pooled cross-track
   ANEES closest to 1, subject to the pooled cross epoch rate meeting
   the frozen 0.70 floor. No gate changed for this: the bound below is
   the one the previous artifact ran under;
* RE-QUALIFY — re-fly the same 24 reference samples with the rolling-rate
  filter and the per-axis densities, and gate the estimate stream per LVLH
  axis (ANEES across runs against its chi-square band; per-case per-axis
  means are recorded) as well as by the 6-dof NEES, so over- and
  under-dispersed axes cannot cancel; plus a Monte-Carlo ensemble of
  train-arm samples (draws DISJOINT from the calibration ensemble). The previous fix (one scalar
  ``q`` = 1.03e-5, normal-only rate) is flown again as an ablation arm: it
  passes the 6-dof verdict and must fail the per-axis test;
* INDEPENDENT DYNAMICS — re-score every qualified reference run against a
  dop853 re-flight of the recorded truth initial state + executed control
  events (the campaign's own ``spot_check`` independent-integration line,
  E12-05 tolerances). This benchmark does not re-fly with TudatPy; that
  line is recorded as ``not_checked`` with the reason, never imputed
  (task #261 rule);
* PRESERVE — the original negative evidence is NEVER modified. This run
  binds to it by SHA-256, reads its statistics, and contrasts them against
  the re-qualified ones; the frozen E13-07 JSON/MD stay exactly as committed.

Acceptance gates are declared in the artifact BEFORE the run (see
``ACCEPTANCE`` below) and every one is judged in ``verdict``.

Usage (full matrix, ~7 min at 24 jobs):
    python benchmarks/bench_e13_07b_navigation_consistency.py --jobs 24
Quick smoke (a few samples per arm, no verdict authority):
    python benchmarks/bench_e13_07b_navigation_consistency.py --quick
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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

from orbitopt.gnc.nav_metrics import axis_anees, chi_square_interval  # noqa: E402
from orbitopt.relative.frames import eci_to_lvlh  # noqa: E402
from orbitopt.rendezvous import canonical_plan, load_reference_config, \
    rendezvous_plan_digest  # noqa: E402
from orbitopt.rendezvous import gnc_campaign as gc  # noqa: E402
from orbitopt.rendezvous import robustness as rb  # noqa: E402
from orbitopt.rendezvous.gnc_campaign import ClosedLoopSampleConfig, fly_closed_loop_sample  # noqa: E402
from orbitopt.verify import gnc_closed_loop as gl  # noqa: E402

FROZEN = REPO / "docs/benchmarks/e13_07_gnc_independent_reflight.json"
KIND = "orbitopt.e13-07b.navigation-consistency-requalification.1.0"
NEES_DOBF = 6                     # the estimate is a 6-vector with a 6x6 covariance
BAND_CONF = 0.90                  # central chi2(6) band for the per-row gate
BAND_RATE_FLOOR = 0.70            # per-case floor on the per-row band rate (as first declared)
COVERAGE_K = 3.0                  # per-axis k-sigma coverage
MEAN_BAND = (0.3, 3.0)            # per-case band on the 6-dof mean NEES/dof
AXIS_ANEES_CONF = 0.95            # central chi2(N)/N band for the per-axis ANEES over N runs
AXIS_EPOCH_FLOOR = 0.70           # per axis: fraction of common epochs inside that band
TUNE_ROUNDS = 3                   # q_i <- q_i * ANEES(velocity_i) ** TUNE_EXPONENT, per round
TUNE_EXPONENT = 1.2               # ANEES_v ~ q^-0.85 on this filter: a near-Newton step
TUNE_STEP_CLIP = (0.1, 10.0)      # per-round factor bounds
TUNE_INDEX = 0                    # train index the tuning flies (a calibration index)
ROLL_POS_GRID = (0.03, 0.1, 0.3, 1.0, 3.0)  # roll_position_noise_scale candidates;
#   0.03 is the campaign's J2 sigma_rel (the physical roll-rate uncertainty);
#   the grid search on pooled calibration indices picks the rest
FROZEN_MEAN_RTOL = 1.0e-4         # reproduction guard on the frozen NEES mean
DECLARED_Q = float(ClosedLoopSampleConfig().q_accel_m2_s3)
PREVIOUS_FIX_Q = 1.0305320260594276e-05   # the scalar q_hat of this benchmark at c39fc54
AXES_LVLH = ("radial", "along", "cross", "radial_rate", "along_rate", "cross_rate")
SHAPED_AXES = (2,)                # LVLH axes whose density follows the acceleration CW leaves
#   out (RelativeNavEKF q_shape_tau_s): cross-track only. Declared from train-draw replays
#   (bench_e13_07b_process_model_study.py): shaping radial and along-track as well moved no
#   in-plane statistic, so they keep a constant density

# Gates, declared BEFORE the run (acceptance criteria of task #536):
ACCEPTANCE = {
    "reproduction.frozen_violations_exact": "every reference case: baseline gate_violations and "
                                           "scored count identical to the frozen E13-07 artifact",
    "reproduction.frozen_mean_nees_per_dof": f"every reference case: baseline mean NEES/dof "
                                             f"within {FROZEN_MEAN_RTOL:.0e} relative of frozen",
    "reproduction.original_failure_24_of_24": "all 24 reference cases: estimate-NEES gate FAILS "
                                              "at the declared q, observation-NIS passes "
                                              "(reproduces the E13-07 negative evidence)",
    "calibration.train_arm_only": "every draw the per-axis q is measured or tuned on is a "
                                  "TRAIN-arm calibration draw (index < calib-per-cluster); the "
                                  "24 reported reference samples are holdout and never "
                                  "calibration data, and the ensemble arm uses another index",
    "qualified.verdict_24_of_24": "all 24 reference cases pass navigation_inconsistency."
                                  "estimate_nees (violations <= 5 %, mean/dof <= 3.0)",
    "qualified.mean_band": f"every reference case: mean NEES/dof in {list(MEAN_BAND)}",
    "qualified.nes_violation_fraction": "every reference case: estimate gate-violation fraction "
                                        "<= 0.05 (the upper-tail test the verdict runs)",
    "qualified.chi2_band_rate": f"every reference case: fraction of estimate rows whose NEES "
                                f"lies inside the central chi2(6) {BAND_CONF:.0%} band "
                                f">= {BAND_RATE_FLOOR:.2f} (the floor first declared for this "
                                "task, restored)",
    "qualified.coverage_3sigma": f"every reference case: per-axis {COVERAGE_K:.0f}-sigma coverage "
                                 f">= 0.90 on all six axes",
    "qualified.per_axis_anees": f"over the 24 reference runs, on each of the six LVLH axes "
                                f"(radial, along, cross and their rates): the time-averaged "
                                f"ANEES lies inside the central chi2(24)/24 "
                                f"{AXIS_ANEES_CONF:.0%} band, and the per-epoch ANEES lies inside "
                                f"it on >= {AXIS_EPOCH_FLOOR:.2f} of the common epochs",
    "qualified.nis_not_regressed": "all 24 reference cases still pass observation-NIS",
    "ensemble.train_gate_rate": ">= 20 of 22 train-arm ensemble samples (draws disjoint from the "
                                "calibration draws) pass estimate-NEES",
    "ensemble.per_axis_anees": "the qualified.per_axis_anees test on the 22-run train ensemble "
                               "(chi2(22)/22 band)",
    "ensemble.baseline_wider_failure": "the train-arm baseline ensemble fails estimate-NEES in "
                                       "at least 20 of 22 samples (the holdout failure was not "
                                       "a selection accident)",
    "ablation.previous_fix_cancels": "the previous fix (scalar q 1.03e-5, normal-only rate) on "
                                     "the 24 reference cases passes the 6-dof verdict in >= 20 "
                                     "and FAILS the qualified.per_axis_anees test: the per-axis "
                                     "test catches the cancellation the 6-dof test let through",
    "independent.reflight_mean_ratio": "every reference case: mean NEES/dof scored against the "
                                       "dop853 re-flown truth <= 1.5 x the recorded-truth value "
                                       "+ 0.25 (grid-independence of the qualified covariance)",
    "independent.tudatpy_honest": "the TudatPy re-flight line is reported not_checked with the "
                                  "real reason; never imputed",
}

# What this declaration changed from the one the c39fc54 artifact ran under,
# written into the artifact by the bench. All of it was declared before the
# run that produced the artifact.
ACCEPTANCE_CHANGES = [
    {"gate": "qualified.chi2_band_rate",
     "before": "per-row chi2(6) band rate recorded, not gated (dropped after the first full run, "
               "where it failed at 0.559 against the declared 0.70)",
     "now": f"gated again at the first-declared floor {BAND_RATE_FLOOR:.2f}",
     "why": "the rows sat under the band because the velocity axes were ~11x over-dispersed; "
            "that is an inconsistency, so the gate that caught it comes back"},
    {"gate": "qualified.per_axis_anees, ensemble.per_axis_anees",
     "before": "no per-axis gate",
     "now": "per-LVLH-axis ANEES across runs against its chi-square band (Bar-Shalom, Li & "
            "Kirubarajan sec. 5.4), on the reference and ensemble arms",
     "why": "the 6-dof NEES passed 24/24 while position was under- and velocity over-dispersed: "
            "summing the axes let them cancel. The test runs across independent runs, not "
            "within one: a single run's per-axis time mean is too autocorrelated (lag-1 "
            "~0.9 on position) for a chi-square band, so no per-case per-axis gate is declared; "
            "per-case per-axis means are recorded"},
    {"gate": "calibration.q_hat_increases",
     "before": "the calibrated scalar q exceeds the declared 3.0e-8 by more than 10x",
     "now": "dropped; calibration.train_arm_only now covers the tuning flights too",
     "why": "the scalar q was large because it was covering a velocity-level frame error "
            "(the LVLH roll), not a large acceleration; its size is not a criterion"},
     {"gate": "ablation.previous_fix_cancels",
     "before": "absent",
     "now": "the previous fix is re-flown and must fail the per-axis test",
     "why": "shows on real flights that the per-axis test rejects what the 6-dof test passed"},
    {"gate": "ensemble.per_axis_anees",
     "before": "the qualified filter at 1e99234 flew the shaped cross-track "
               "density only and failed this gate on cross-track POSITION "
               "(epoch rate 0.59 against the declared 0.70); no fix was "
               "attempted and the gate stayed as declared",
     "now": "the qualified filter also carries a position-only roll noise "
            "((scale * dt * w_x)^2 * m m' on the position block), scale "
            "chosen by grid search on pooled calibration-index flights "
            "(train arm, disjoint from the ensemble index)",
     "why": "a velocity density cannot carry a position-level error "
            "without over-covering velocity; the bound (95% chi2(N)/N "
            "band, 0.70 epoch floor) is unchanged"},
]


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# per-run scoring (extends the verify-layer stream with band + coverage rows)
# ---------------------------------------------------------------------------

def _late_impulses(log) -> dict:
    commands = {cmd.record_id: cmd for cmd in log.records.get("command", ())}
    late: dict[int, np.ndarray] = {}
    for event in log.records.get("control_event", ()):
        cmd = commands.get(event.source_command_id)
        if event.executed and cmd is not None and abs(cmd.t_tick_s - event.t_exec_s) <= 1e-9:
            t = round(event.t_exec_s, 9)
            late.setdefault(t, np.zeros(3))[:] += event.realized_delta_v_m_s
    return late


def _est_deltas(log, rel_fn, late) -> tuple:
    """(times (N,), deltas (N,6), covariances (N,6,6)) of the estimate stream
    against a truth callable, inertial axes, mirroring
    ``gl.navigation_consistency``'s est-rows (late impulses corrected)."""
    times, deltas, covs = [], [], []
    for es in log.records.get("estimate", ()):
        truth = rel_fn(es.t_update_s)
        if truth is None:
            continue
        v = np.asarray(truth, dtype=float).copy()
        lv = late.get(round(es.t_update_s, 9))
        if lv is not None:
            v[3:] -= lv
        d = np.concatenate([np.asarray(es.relative_state.r_rel_m, dtype=float) - v[:3],
                            np.asarray(es.relative_state.v_rel_m_s, dtype=float) - v[3:]])
        times.append(float(es.t_update_s))
        deltas.append(d)
        covs.append(np.asarray(es.covariance_rel_m2, dtype=float).reshape(6, 6))
    return np.asarray(times), np.asarray(deltas), np.asarray(covs)


def _lvlh_ratios(times, deltas, covs, chief_fn, frame: str) -> np.ndarray:
    """Per-row error^2/variance on the six LVLH axes (radial, along, cross,
    then their rates in ``eci_to_lvlh``'s convention). ``eci_to_lvlh`` is
    linear in the difference state for a fixed chief, so the error and the
    covariance map through the same matrix, built from the truth chief."""
    eye = np.eye(6)
    out = np.empty_like(deltas)
    for k, t in enumerate(times):
        chief = np.asarray(chief_fn(t), dtype=float)
        rho, rho_dot = eci_to_lvlh(chief[:3], chief[3:], eye[:, :3], eye[:, 3:], frame,
                                   where="e13-07b per-axis scoring")
        jac = np.hstack((rho, rho_dot)).T
        e, p = jac @ deltas[k], jac @ covs[k] @ jac.T
        out[k] = e * e / np.diag(p)
    return out


def _stream_stats(nes: np.ndarray, deltas: np.ndarray, covs: np.ndarray,
                  lvlh: np.ndarray, t_rel: np.ndarray) -> dict:
    pdiag = np.diagonal(covs, axis1=1, axis2=2)
    lo, hi = chi_square_interval(NEES_DOBF, BAND_CONF)
    inside = (nes >= lo) & (nes <= hi)
    cov = np.mean(np.abs(deltas) <= COVERAGE_K * np.sqrt(np.maximum(pdiag, 0.0)), axis=0)
    q_end = max(1, deltas.shape[0] // 4)
    quarter = [float(np.mean(nes[a * q_end:(a + 1) * q_end]) / NEES_DOBF)
               for a in range(4) if (a + 1) * q_end <= nes.size]
    ratio2 = (deltas * deltas) / np.maximum(pdiag, 1e-300)
    return {
        "n_rows": int(nes.size),
        "mean_nees_per_dof": float(np.mean(nes) / NEES_DOBF),
        "median_nees_per_dof": float(np.median(nes) / NEES_DOBF),
        "chi2_band_rate": float(np.mean(inside)),
        "chi2_band": [lo, hi],
        "coverage_3sigma_per_axis": [float(v) for v in cov],
        "coverage_3sigma_mean": float(np.mean(cov)),
        "mean_nees_per_dof_quartiles": quarter,
        "mean_squared_error_over_variance_per_axis": [float(v) for v in np.mean(ratio2, axis=0)],
        "lvlh_mean_squared_error_over_variance_per_axis": [float(v)
                                                           for v in np.mean(lvlh, axis=0)],
        "window_span_s": [float(t_rel[0]), float(t_rel[-1])],
    }


# ---------------------------------------------------------------------------
# independent dynamics: dop853 re-flight of the recorded truth + events
# ---------------------------------------------------------------------------

def _reflight_tracks(log):
    """Re-fly the run from its recorded truth initial state, firing the
    executed ControlEvents as impulsive velocity changes, under the run's own
    declared force model but the ADAPTIVE dop853 integrator at E12-05
    verification tolerances — the campaign's own independent-integration
    discipline (``robustness.spot_check``). Returns ``(tracks, err)`` with
    ``tracks = (target, chaser)`` Hermite tracks carrying the run's node
    convention (pre-impulse node, then post-impulse node at the same epoch)
    and ``err`` the worst disagreement against the recorded truth samples
    (target as recorded; chaser PRE-impulse at shared actuation epochs)."""
    from scipy.integrate import solve_ivp
    from orbitopt.rendezvous.robustness import DragError
    from orbitopt.verify.tolerances import VERIFY_ATOL, VERIFY_RTOL

    by_sc: dict = {}
    for tr in log.records.get("truth", ()):
        by_sc.setdefault(str(tr.spacecraft_id), []).append(tr)
    tgt = sorted(by_sc.get(str(log.config["target_id"]), ()), key=lambda r: r.t_s)
    chs = sorted(by_sc.get(str(log.config["chaser_id"]), ()), key=lambda r: r.t_s)
    if len(tgt) < 2 or len(chs) < 2:
        return None, None
    mu = float(log.config["mu_m3_s2"])
    j2 = float(log.config.get("j2", 0.0))
    drag_cfg = log.config.get("truth_drag")
    drag_on = DragError(**drag_cfg["model"]) if drag_cfg else None
    drag_factor = float(drag_cfg["density_factor"]) if drag_cfg else 1.0

    def deriv(y):
        return rb._truth_deriv(y, mu, j2, drag_on, drag_factor)

    impulses: dict = {}
    for ev in sorted(log.records.get("control_event", ()), key=lambda e: e.t_exec_s):
        if ev.executed:
            impulses.setdefault(round(ev.t_exec_s, 9), np.zeros(3))[:] += \
                np.asarray(ev.realized_delta_v_m_s, dtype=float)

    t0, t_end = float(tgt[0].t_s), float(tgt[-1].t_s)
    grid = np.array([float(r.t_s) for r in tgt])
    y = np.concatenate([np.asarray(tgt[0].r_m, dtype=float),
                        np.asarray(chs[0].r_m, dtype=float),
                        np.asarray(tgt[0].v_m_s, dtype=float),
                        np.asarray(chs[0].v_m_s, dtype=float)])
    epochs = [t0]
    states = [y.copy()]
    bounds = sorted({t for t in impulses if t0 + 1e-9 < t <= t_end + 1e-9} | {t_end})
    t_now = t0
    for b in bounds:
        inner = grid[(grid > t_now + 1e-9) & (grid < b - 1e-9)]
        teval = np.unique(np.concatenate([inner, [b]]))
        sol = solve_ivp(lambda t, yy: deriv(yy), (t_now, float(b)), y, method="DOP853",
                        t_eval=teval, rtol=VERIFY_RTOL, atol=VERIFY_ATOL)
        if not sol.success:
            raise RuntimeError(f"dop853 re-flight failed: {sol.message}")
        for k in range(teval.size):
            epochs.append(float(teval[k]))
            states.append(np.asarray(sol.y[:, k], dtype=float))
        imp = impulses.get(round(float(b), 9))
        if imp is not None:                       # pre node then post node, same epoch
            after = np.asarray(sol.y[:, -1], dtype=float).copy()
            after[9:12] += imp
            epochs.append(float(b))
            states.append(after)
            y = after
        else:
            y = np.asarray(sol.y[:, -1], dtype=float)
        t_now = float(b)
    epochs = np.asarray(epochs)
    order = np.argsort(epochs, kind="stable")
    epochs, states = epochs[order], np.asarray(states)[order]
    tgt_track = gl.HermiteDenseOutput(epochs, states[:, [0, 1, 2, 6, 7, 8]])
    chs_track = gl.HermiteDenseOutput(epochs, states[:, [3, 4, 5, 9, 10, 11]])
    pos_err = vel_err = 0.0
    chs_by_t = {round(float(r.t_s), 9): r for r in chs}
    for rec in tgt:
        t = float(rec.t_s)
        e_t = np.linalg.norm(np.asarray(rec.r_m, dtype=float)
                             - gl._state_before_impulse(tgt_track, t)[0:3])
        rec_c = chs_by_t.get(round(t, 9))
        e_c = np.linalg.norm(np.asarray(rec_c.r_m, dtype=float)
                             - gl._state_before_impulse(chs_track, t)[0:3]) \
            if rec_c is not None else 0.0
        pos_err = max(pos_err, float(e_t), float(e_c))
        v_t = np.linalg.norm(np.asarray(rec.v_m_s, dtype=float)
                             - gl._state_before_impulse(tgt_track, t)[3:6])
        v_c = np.linalg.norm(np.asarray(rec_c.v_m_s, dtype=float)
                             - gl._state_before_impulse(chs_track, t)[3:6]) \
            if rec_c is not None else 0.0
        vel_err = max(vel_err, float(v_t), float(v_c))
    return (tgt_track, chs_track), {"max_truth_position_error_m": pos_err,
                                    "max_truth_velocity_error_m_s": vel_err}


def _reflight_rescore(log) -> dict | None:
    """Score the SAME estimate stream against the re-flown truth: what the
    qualified covariance claims, judged by dynamics integrated independently
    of the fixed-step production plant. The convention is exactly
    ``gl.navigation_consistency``'s est-rows (post-impulse truth at seams,
    late-executed impulses corrected)."""
    res = _reflight_tracks(log)
    if res[0] is None:
        return None
    (tgt_track, chs_track), err = res

    def rel_fn(t):
        return chs_track(t) - tgt_track(t)

    _, deltas, covs = _est_deltas(log, rel_fn, _late_impulses(log))
    pdiag = np.diagonal(covs, axis1=1, axis2=2)
    nes = np.sum(deltas * deltas / np.maximum(pdiag, 1e-300), axis=1)
    out = dict(err)
    out.update({"mean_nees_per_dof": float(np.mean(nes) / NEES_DOBF),
                "max_nees": float(np.max(nes)),
                "chi2_band_rate": float(np.mean((nes >= chi_square_interval(NEES_DOBF, BAND_CONF)[0])
                                                & (nes <= chi_square_interval(NEES_DOBF,
                                                                             BAND_CONF)[1])))})
    return out


# ---------------------------------------------------------------------------
# workers
# ---------------------------------------------------------------------------

def _fly_worker(job):
    """Fly one sample (optionally dop853-rescored), score, reduce to a compact
    dict.     ``job`` = (cfg, campaign, tof, seed_base, cluster, index, filter,
    flags, frozen_row) with ``filter`` = (q, lvlh_roll, q_shape_tau_s,
    roll_position_noise_scale). The per-row LVLH ratios ride back under
    ``_lvlh_rows`` for the across-run ANEES and are dropped before the
    artifact is written."""
    cfg, campaign, tof, seed_base, cluster, index, filt, flags, frozen_row = job
    q, roll, tau, roll_pos = filt
    t0 = time.time()
    clc = ClosedLoopSampleConfig(q_accel_m2_s3=q, lvlh_roll=bool(roll), q_shape_tau_s=tau,
                                 roll_position_noise_scale=float(roll_pos))
    outcome, assess, log = fly_closed_loop_sample(cfg, campaign, tof, int(seed_base),
                                                 int(cluster), int(index), clc=clc)
    out: dict = {"cluster": int(cluster), "index": int(index),
                 "seed_base": int(seed_base), "arm": flags["arm"],
                 "ok": bool(outcome.ok and outcome.failure_class is None),
                 "failure_class": outcome.failure_class,
                 "gate_epoch_s": float(outcome.gate_epoch_s),
                 "q_m2_s3": list(q) if isinstance(q, tuple) else float(q),
                 "lvlh_roll": bool(roll), "q_shape_tau_s": None if tau is None else list(tau),
                 "roll_position_noise_scale": float(roll_pos)}
    if log is None:
        out.update({"flight": "planning_infeasible"})
        return out
    nav = gl.navigation_consistency(log)
    est = nav["estimates"]
    obs = nav["observations"]
    out["checks"] = {k: v for k, v in nav["checks"].items()}
    out["est_mean_dof"] = est["mean_nis_per_dof"]
    out["est_violations"] = est["gate_violations"]
    out["est_scored"] = est["scored"]
    out["est_max_nes"] = est["max_nis"]
    out["obs_mean_dof"] = obs["mean_nis_per_dof"]
    out["obs_violations"] = obs["gate_violations"]
    nes = np.array([r["nis"] for r in est["rows"] if r["gate_passed"] is not None], dtype=float)
    rel_t = np.array([r["t_s"] for r in est["rows"] if r["gate_passed"] is not None], dtype=float)
    truth = gl._TruthRel(log)
    times, deltas, covs = _est_deltas(log, lambda t: truth(t), _late_impulses(log))
    if deltas.size:
        lvlh = _lvlh_ratios(times, deltas, covs, truth.tracks[str(log.config["target_id"])],
                            str(log.config["frame"]))
        out["stats"] = _stream_stats(nes, deltas, covs, lvlh, rel_t)
        out["_lvlh_rows"] = {"t": [round(float(t), 6) for t in times], "r": lvlh.tolist()}
    if flags.get("refly"):
        try:
            out["reflight"] = _reflight_rescore(log)
        except Exception as exc:                       # independent line absent, never imputed
            out["reflight"] = {"error": str(exc)[:200]}
    if frozen_row is not None:
        drift = []
        if int(est["gate_violations"]) != int(frozen_row["violations"]) \
                or int(est["scored"]) != int(frozen_row["scored"]):
            drift.append({"field": "gate_violations/scored",
                          "rerun": [int(est["gate_violations"]), int(est["scored"])],
                          "frozen": [frozen_row["violations"], frozen_row["scored"]]})
        f_mean = float(frozen_row["mean_nis_per_dof"])
        if f_mean > 0 and abs(float(est["mean_nis_per_dof"]) / f_mean - 1.0) > FROZEN_MEAN_RTOL:
            drift.append({"field": "mean_nis_per_dof",
                          "rerun": float(est["mean_nis_per_dof"]), "frozen": f_mean})
        out["identity_drift"] = drift
    out["wall_s"] = round(time.time() - t0, 1)
    return out


# ---------------------------------------------------------------------------
# aggregation
# ---------------------------------------------------------------------------

def _frozen_reference_rows(frozen: dict, limit: int | None) -> list:
    """The 24 reference samples of the frozen E13-07 artifact: identity plus
    the ORIGINAL negative evidence (stream statistics and tri-state verdicts)
    that this benchmark must reproduce — read from the record, never
    re-declared."""
    rows = []
    for row in frozen["per_sample"]:
        est = row["verification"]["navigation"]["estimates"]
        obs = row["verification"]["navigation"]["observations"]
        sr = row["verification"].get("status", {})
        rows.append({"cluster": int(row["cluster"]), "index": int(row["index"]),
                     "seed": int(row["seed"]),
                     "mean_nis_per_dof": float(est["mean_nis_per_dof"]),
                     "violations": int(est["gate_violations"]),
                     "scored": int(est["scored"]),
                     "obs_mean_nis_per_dof": float(obs["mean_nis_per_dof"]),
                     "obs_violations": int(obs["gate_violations"]),
                     "est_pass": bool(sr.get("residual.navigation_inconsistency.estimate_nees",
                                             False)),
                     "obs_pass": bool(sr.get("residual.navigation_inconsistency.observation_nis",
                                            False))})
    n_fail = sum(0 if r["est_pass"] else 1 for r in rows)
    if n_fail != len(rows):
        raise SystemExit(f"frozen evidence integrity: {n_fail}/{len(rows)} reference cases read "
                         "as estimate-NEES PASS — the frozen artifact no longer shows the "
                         "24/24 failure this benchmark re-qualifies. Investigate before "
                         "proceeding.")
    return rows[:limit] if limit else rows


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def _axis_anees(rows: list) -> dict | None:
    """Per-LVLH-axis ANEES over the runs of one arm, on the epochs every run
    scored (``nav_metrics.axis_anees``), with the per-epoch series."""
    runs = [r["_lvlh_rows"] for r in rows if "_lvlh_rows" in r]
    if len(runs) < 2:
        return None
    common = sorted(set.intersection(*(set(run["t"]) for run in runs)))
    if not common:
        return None
    ratios = np.array([[run["r"][run["t"].index(t)] for t in common] for run in runs])
    out = axis_anees(ratios, AXIS_ANEES_CONF)
    per_epoch = np.mean(ratios, axis=0)
    out.update({"axes": list(AXES_LVLH), "epoch_t_s": common,
                "per_epoch_anees": [[float(v) for v in row] for row in per_epoch]})
    return out


def _axis_anees_pass(a: dict | None) -> bool:
    if a is None:
        return False
    lo, hi = a["band"]
    return (all(lo <= v <= hi for v in a["anees_per_axis"])
            and all(v >= AXIS_EPOCH_FLOOR for v in a["epoch_inside_rate_per_axis"]))


def _aggregate(rows: list, filt: tuple) -> dict:
    est_pass = [bool(r["checks"]["navigation_inconsistency.estimate_nees"])
                for r in rows if "checks" in r]
    obs_pass = [bool(r["checks"]["navigation_inconsistency.observation_nis"])
                for r in rows if "checks" in r]
    means = [r["stats"]["mean_nees_per_dof"] for r in rows if "stats" in r]
    bands = [r["stats"]["chi2_band_rate"] for r in rows if "stats" in r]
    cov_min = [min(r["stats"]["coverage_3sigma_per_axis"]) for r in rows if "stats" in r]
    lvlh = np.array([r["stats"]["lvlh_mean_squared_error_over_variance_per_axis"]
                     for r in rows if "stats" in r])
    inertial = np.array([r["stats"]["mean_squared_error_over_variance_per_axis"]
                         for r in rows if "stats" in r])
    q, roll, tau, roll_pos = filt
    return {"n": len(rows), "n_scored": len(est_pass),
            "est_pass": sum(est_pass), "obs_pass": sum(obs_pass),
            "mean_nees_per_dof_mean": (float(np.mean(means)) if means else None),
            "mean_nees_per_dof_max": (float(np.max(means)) if means else None),
            "chi2_band_rate_min": (float(np.min(bands)) if bands else None),
            "coverage_3sigma_worst_axis_min": (float(np.min(cov_min)) if cov_min else None),
            "lvlh_axis_ratio_mean": lvlh.mean(axis=0).tolist() if lvlh.size else None,
            "lvlh_axis_ratio_min": lvlh.min(axis=0).tolist() if lvlh.size else None,
            "lvlh_axis_ratio_max": lvlh.max(axis=0).tolist() if lvlh.size else None,
            "inertial_axis_ratio_mean": inertial.mean(axis=0).tolist() if inertial.size else None,
            "inertial_axis_ratio_max": inertial.max(axis=0).tolist() if inertial.size else None,
            "axis_anees": _axis_anees(rows),
            "mean_quartiles_by_case": [r["stats"]["mean_nees_per_dof_quartiles"]
                                       for r in rows if "stats" in r],
            "q_m2_s3": list(q) if isinstance(q, tuple) else float(q), "lvlh_roll": bool(roll),
            "q_shape_tau_s": None if tau is None else list(tau),
            "roll_position_noise_scale": float(roll_pos)}


def _fly_all(jobs: list, n_workers: int) -> list:
    """Fly ``jobs`` through :func:`_fly_worker`, in input order."""
    def report(k, res):
        print(f"  [{k}/{len(jobs)}] {res['arm']} {res.get('cluster')}/{res.get('index')} "
              f"est={res.get('est_mean_dof')} ({res.get('wall_s')}s)", flush=True)

    results = []
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=int(n_workers)) as pool:
            for k, res in enumerate(pool.map(_fly_worker, jobs), 1):
                results.append(res)
                report(k, res)
    else:
        for k, job in enumerate(jobs, 1):
            results.append(_fly_worker(job))
            report(k, results[-1])
    return results


def _tune_q(q0: tuple, tau0: tuple, fly_round) -> tuple:
    """Per-axis density from flights: each round flies the tuning draws at
    the current (q, tau) and scales each axis's whole density -- its
    constant q_i and its shaped tau_i together -- by its velocity
    ANEES ** TUNE_EXPONENT (clipped). Velocity is what a white-acceleration
    density sets most directly; the POSITION axes are left as the
    independent check of the model's shape. Returns (q, tau, rounds)."""
    q, tau, rounds = tuple(q0), tuple(tau0), []
    for k in range(TUNE_ROUNDS):
        a = _axis_anees(fly_round(k, q, tau))
        if a is None:
            raise SystemExit(f"tuning round {k}: fewer than two scored flights")
        step = [float(np.clip(v ** TUNE_EXPONENT, *TUNE_STEP_CLIP))
                for v in a["anees_per_axis"][3:]]
        rounds.append({"round": k, "q_m2_s3": list(q), "q_shape_tau_s": list(tau),
                       "n_runs": a["n_runs"],
                       "anees_per_axis": a["anees_per_axis"],
                       "epoch_inside_rate_per_axis": a["epoch_inside_rate_per_axis"],
                       "step": step})
        print(f"tuning round {k}: q {['%.3e' % v for v in q]} tau {['%.1f' % v for v in tau]} "
              f"ANEES "
              f"{['%.2f' % v for v in a['anees_per_axis']]} -> x{['%.2f' % s for s in step]}",
              flush=True)
        q = tuple(v * s for v, s in zip(q, step))
        tau = tuple(v * s for v, s in zip(tau, step))
    return q, tau, rounds


def _tune_roll_scale(q, tau, fly_pooled, grid=ROLL_POS_GRID) -> tuple:
    """Position-only roll-noise scale by grid search on pooled flights of
    ALL calibration indices (train arm, disjoint from the ensemble index).
    Picks the scale whose pooled cross-track (axis 2) ANEES is closest to
    1 in log, subject to the pooled cross epoch rate meeting the frozen
    ``AXIS_EPOCH_FLOOR``; if no grid value meets the floor, picks the one
    with the highest pooled cross epoch rate. Returns (scale, evaluations).
    Velocity tuning does not move this term: it touches position variance
    only, so it cannot re-tune the velocity axes."""
    evaluations = []
    for k in grid:
        a = _axis_anees(fly_pooled(float(k), q, tau))
        if a is None:
            raise SystemExit(f"roll-scale tuning at k={k}: fewer than two scored flights")
        evaluations.append({"roll_position_noise_scale": float(k),
                            "n_runs": a["n_runs"],
                            "anees_per_axis": a["anees_per_axis"],
                            "epoch_inside_rate_per_axis": a["epoch_inside_rate_per_axis"]})
        print(f"roll scale {k:g}: cross ANEES {a['anees_per_axis'][2]:.3f} "
              f"epoch rate {a['epoch_inside_rate_per_axis'][2]:.3f}", flush=True)
    eligible = [e for e in evaluations
                if e["epoch_inside_rate_per_axis"][2] >= AXIS_EPOCH_FLOOR]
    if eligible:
        best = min(eligible, key=lambda e: abs(math.log(e["anees_per_axis"][2])))
    else:
        best = max(evaluations, key=lambda e: e["epoch_inside_rate_per_axis"][2])
    return float(best["roll_position_noise_scale"]), evaluations


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--quick", action="store_true",
                    help="few samples per arm; produces the schema, not the verdict")
    ap.add_argument("--frozen", default=str(FROZEN))
    ap.add_argument("--ref-limit", type=int, default=None)
    ap.add_argument("--ensemble-limit", type=int, default=None)
    ap.add_argument("--calib-clusters", type=int, default=None)
    ap.add_argument("--calib-per-cluster", type=int, default=3)
    ap.add_argument("--skip-refly", action="store_true")
    ap.add_argument("--skip-ensemble", action="store_true")
    ap.add_argument("-o", "--out-dir", default=str(REPO / "docs/benchmarks"))
    args = ap.parse_args()
    quick = bool(args.quick)
    ref_limit = args.ref_limit or (4 if quick else None)
    ens_limit = args.ensemble_limit or (4 if quick else 22)
    calib_clusters = args.calib_clusters or (6 if quick else None)
    calib_per = args.calib_per_cluster

    t_start = time.time()
    frozen_path = Path(args.frozen)
    frozen = json.loads(frozen_path.read_text())
    if frozen.get("kind") != "orbitopt.e13-07.gnc-independent-reflight.1.0":
        raise SystemExit(f"{frozen_path}: unexpected kind {frozen.get('kind')!r}")
    frozen_sha = _sha256(frozen_path)
    frozen_md_sha = _sha256(frozen_path.with_suffix(".md"))
    ref_rows = _frozen_reference_rows(frozen, ref_limit)

    cfg = load_reference_config()
    campaign = rb.load_reference_campaign()
    sealed = canonical_plan(cfg)
    tof = float(sealed.plan.tof_s)

    # -- calibration: train arm only, before any reported flight -----------
    t_cal = time.time()
    calib = gc.calibrate_q_accel(cfg, campaign, tof, arm="train",
                                 n_per_cluster=int(calib_per),
                                 max_clusters=calib_clusters, lvlh_roll=True)
    # the shaped axes start from the remainder once the omitted term is taken
    # out, with that term's one-interval density tau = T; the others from the
    # rolling residual as before
    omitted = calib["omitted_cw_term"]
    q_axes = tuple(float(omitted["remainder_q_m2_s3"][i] if i in SHAPED_AXES else v)
                   for i, v in enumerate(calib["per_axis_q_m2_s3"]))
    tau_axes = tuple(float(omitted["tau_s"]) if i in SHAPED_AXES else 0.0 for i in range(3))
    calib_s = time.time() - t_cal
    shape = calib["by_convention"]
    print(f"calibration: q per LVLH axis {['%.3e' % v for v in q_axes]} n={calib['n_used']}; "
          f"position block / white-acceleration: rolling "
          f"{['%.2f' % v for v in shape['rolling']['position_block_over_wna']]}, normal-only "
          f"{['%.2f' % v for v in shape['normal_only']['position_block_over_wna']]} "
          f"[{calib_s:.0f}s]", flush=True)

    train_seed = int(campaign.train.seed_base)
    holdout_seed = int(campaign.holdout.seed_base)
    ens_index = int(calib_per)          # disjoint from the calibration draws (0..per-1)
    if not 0 <= TUNE_INDEX < calib_per:
        raise SystemExit(f"tuning index {TUNE_INDEX} must be a calibration index (< {calib_per})")
    declared = (DECLARED_Q, False, None, 0.0)
    previous = (PREVIOUS_FIX_Q, False, None, 0.0)

    # -- tuning: the measured q flown on train calibration draws ------------
    # One-interval residuals understate a correlated model error over the
    # filter's memory (and the error is larger pre-gate than on the
    # transfer), so the measured q is the starting point and the closed loop
    # on calibration draws sets the scale, axis by axis.
    t_tune = time.time()

    def tune_round(k, q, tau):
        return _fly_all([(cfg, campaign, tof, train_seed, c, TUNE_INDEX, (q, True, tau, 0.0),
                          {"arm": f"tune_{k}"}, None) for c in range(ens_limit)], args.jobs)

    q_tuned, tau_tuned, rounds = _tune_q(q_axes, tau_axes, tune_round)

    # -- roll-position scale: pooled over ALL calibration indices, still
    #    train arm only and disjoint from the ensemble index --------------
    t_roll = time.time()

    def fly_pooled(k, q, tau):
        return _fly_all([(cfg, campaign, tof, train_seed, c, i, (q, True, tau, k),
                          {"arm": f"roll_{k:g}"}, None)
                         for i in range(int(calib_per)) for c in range(ens_limit)],
                        args.jobs)

    roll_scale, roll_evals = _tune_roll_scale(q_tuned, tau_tuned, fly_pooled)
    calib["tuning"] = {
        "method": f"{TUNE_ROUNDS} rounds of q_i <- q_i * ANEES(velocity_i) ** {TUNE_EXPONENT} "
                  f"(step clipped to {list(TUNE_STEP_CLIP)}; the step scales q_i and tau_i "
                  f"together), per-LVLH-axis ANEES over "
                  f"closed-loop flights of train draws (clusters 0..{ens_limit - 1}, index "
                  f"{TUNE_INDEX}); position axes not tuned",
        "seed_base": train_seed, "index": TUNE_INDEX, "n_clusters": int(ens_limit),
        "q_measured_m2_s3": list(q_axes), "q_tuned_m2_s3": list(q_tuned),
        "shaped_axes": [AXES_LVLH[i] for i in SHAPED_AXES],
        "q_shape_tau_measured_s": list(tau_axes), "q_shape_tau_tuned_s": list(tau_tuned),
        "rounds": rounds,
        "runtime_s": round(time.time() - t_tune, 1)}
    calib["tuning"]["roll_position_noise"] = {
        "method": f"grid search over {list(ROLL_POS_GRID)} on pooled closed-loop "
                  f"flights of train calibration indices 0..{int(calib_per) - 1} "
                  f"(clusters 0..{ens_limit - 1}); pick the scale whose pooled "
                  f"cross-track ANEES is closest to 1 in log, subject to the "
                  f"pooled cross epoch rate >= {AXIS_EPOCH_FLOOR:.2f}",
        "indices": list(range(int(calib_per))), "n_clusters": int(ens_limit),
        "selected_scale": roll_scale, "evaluations": roll_evals,
        "runtime_s": round(time.time() - t_roll, 1)}
    qualified = (q_tuned, True, tau_tuned, roll_scale)

    # -- flight matrix ------------------------------------------------------
    jobs = []
    for row in ref_rows:
        jobs.append((cfg, campaign, tof, holdout_seed, row["cluster"], row["index"],
                     declared, {"arm": "baseline_ref"}, row))
    for row in ref_rows:
        jobs.append((cfg, campaign, tof, holdout_seed, row["cluster"], row["index"],
                     previous, {"arm": "previous_fix_ref"}, None))
    for row in ref_rows:
        jobs.append((cfg, campaign, tof, holdout_seed, row["cluster"], row["index"],
                     qualified, {"arm": "qualified_ref", "refly": not args.skip_refly}, None))
    if not args.skip_ensemble:
        for c in range(ens_limit):
            jobs.append((cfg, campaign, tof, train_seed, c, ens_index, declared,
                         {"arm": "train_base"}, None))
            jobs.append((cfg, campaign, tof, train_seed, c, ens_index, qualified,
                         {"arm": "train_qual"}, None))
    print(f"flying {len(jobs)} runs on {args.jobs} workers...", flush=True)
    results = _fly_all(jobs, args.jobs)

    by_arm: dict = {}
    for res in results:
        by_arm.setdefault(res["arm"], []).append(res)
    base_ref = by_arm.get("baseline_ref", [])
    prev_ref = by_arm.get("previous_fix_ref", [])
    qual_ref = by_arm.get("qualified_ref", [])
    tr_base = by_arm.get("train_base", [])
    tr_qual = by_arm.get("train_qual", [])
    arms = {
        "baseline_reference": _aggregate(base_ref, declared),
        "previous_fix_reference": _aggregate(prev_ref, previous),
        "qualified_reference": _aggregate(qual_ref, qualified),
        "train_baseline_ensemble": _aggregate(tr_base, declared),
        "train_qualified_ensemble": _aggregate(tr_qual, qualified),
    }
    for res in results:
        res.pop("_lvlh_rows", None)

    # -- gates ----------------------------------------------------------------
    drift = [d for r in base_ref for d in r.get("identity_drift", [])]
    frozen_est_failed_all = all(not r["est_pass"] for r in ref_rows)
    frozen_obs_passed_all = all(r["obs_pass"] for r in ref_rows)
    repro_pass = (not drift) and all(not r["checks"]["navigation_inconsistency.estimate_nees"]
                                     for r in base_ref if "checks" in r) \
        and all(r["checks"]["navigation_inconsistency.observation_nis"]
                for r in base_ref if "checks" in r)
    lo_m, hi_m = MEAN_BAND
    scored = [r for r in qual_ref if "stats" in r]
    qual_ok = [bool(r["checks"]["navigation_inconsistency.estimate_nees"])
               and bool(r["checks"]["navigation_inconsistency.observation_nis"])
               and lo_m <= r["stats"]["mean_nees_per_dof"] <= hi_m
               and r["est_scored"] and r["est_violations"] / r["est_scored"] <= 0.05
               and min(r["stats"]["coverage_3sigma_per_axis"]) >= 0.90 for r in scored]
    band_rates = [r["stats"]["chi2_band_rate"] for r in scored]
    ens_pass_n = sum(1 for r in tr_qual
                     if r.get("checks", {}).get("navigation_inconsistency.estimate_nees"))
    ens_base_fail_n = sum(1 for r in tr_base if "checks" in r
                          and not r["checks"]["navigation_inconsistency.estimate_nees"])
    prev_pass_n = sum(1 for r in prev_ref
                      if r.get("checks", {}).get("navigation_inconsistency.estimate_nees"))
    indep = [r for r in qual_ref if isinstance(r.get("reflight"), dict)
             and "mean_nees_per_dof" in r["reflight"]]
    indep_ok = all(r["reflight"]["mean_nees_per_dof"]
                   <= 1.5 * r["stats"]["mean_nees_per_dof"] + 0.25 for r in indep
                   if "stats" in r)
    import importlib.util
    tudatpy_present = importlib.util.find_spec("tudatpy") is not None

    def anees_gate(arm: str) -> dict:
        a = arms[arm]["axis_anees"]
        return {"pass": _axis_anees_pass(a),
                "band": None if a is None else a["band"],
                "anees_per_axis": None if a is None else a["anees_per_axis"],
                "epoch_inside_rate_per_axis": None if a is None
                else a["epoch_inside_rate_per_axis"]}

    gates = {
        "reproduction.frozen_violations_exact": {"pass": not drift, "drift": drift[:8]},
        "reproduction.frozen_mean_nees_per_dof": {"pass": not drift},
        "reproduction.original_failure_24_of_24": {
            "pass": bool(frozen_est_failed_all and frozen_obs_passed_all and repro_pass),
            "n_cases": len(base_ref)},
        "calibration.train_arm_only": {
            "pass": bool(calib["arm"] == "train" and calib["seed_base"] == train_seed
                         and calib["tuning"]["seed_base"] == train_seed
                         and calib["tuning"]["index"] < calib_per <= ens_index)},
        "qualified.verdict_24_of_24": {"pass": len(qual_ok) == len(ref_rows) and all(qual_ok),
                                       "n_pass": sum(qual_ok), "n_cases": len(ref_rows)},
        "qualified.mean_band": {"pass": bool(scored) and all(
            lo_m <= r["stats"]["mean_nees_per_dof"] <= hi_m for r in scored)},
        "qualified.nes_violation_fraction": {"pass": bool(scored) and all(
            r["est_scored"] and r["est_violations"] / r["est_scored"] <= 0.05 for r in scored)},
        "qualified.chi2_band_rate": {"pass": bool(band_rates)
                                     and min(band_rates) >= BAND_RATE_FLOOR,
                                     "min": min(band_rates, default=None),
                                     "floor": BAND_RATE_FLOOR},
        "qualified.coverage_3sigma": {"pass": bool(scored) and all(
            min(r["stats"]["coverage_3sigma_per_axis"]) >= 0.90 for r in scored)},
        "qualified.per_axis_anees": anees_gate("qualified_reference"),
        "qualified.nis_not_regressed": {"pass": bool(scored) and all(
            r["checks"]["navigation_inconsistency.observation_nis"]
            for r in qual_ref if "checks" in r)},
        "ensemble.train_gate_rate": {"pass": bool(tr_qual) and ens_pass_n >= 0.90 * len(tr_qual),
                                     "n_pass": ens_pass_n, "n": len(tr_qual)},
        "ensemble.per_axis_anees": anees_gate("train_qualified_ensemble"),
        "ensemble.baseline_wider_failure": {"pass": bool(tr_base) and ens_base_fail_n
                                            >= 0.90 * len(tr_base),
                                            "n_fail": ens_base_fail_n, "n": len(tr_base)},
        "ablation.previous_fix_cancels": {
            "pass": bool(prev_ref) and prev_pass_n >= 20 * len(prev_ref) / 24
            and arms["previous_fix_reference"]["axis_anees"] is not None
            and not _axis_anees_pass(arms["previous_fix_reference"]["axis_anees"]),
            "n_verdict_pass": prev_pass_n, "n": len(prev_ref),
            "per_axis": anees_gate("previous_fix_reference")},
        "independent.reflight_mean_ratio": {"pass": bool(indep) and indep_ok,
                                           "n_rescored": len(indep)},
        "independent.tudatpy_honest": {"pass": True, "tudatpy_installed": tudatpy_present},
    }
    verdict = {"quick_run": quick,
               "all_pass": all(bool(g["pass"]) for g in gates.values()) and not quick,
               "authoritative": not quick,
               "failed_gates": [k for k, g in gates.items() if not g["pass"]]}

    env = {"python": sys.version.split()[0], "platform": platform.platform(),
           "numpy": np.__version__,
           "scipy": __import__("scipy").__version__,
           "pykep": __import__("pykep").__version__ if importlib.util.find_spec("pykep")
           else None,
           "tudatpy": __import__("tudatpy").__version__ if tudatpy_present else None,
           "git_sha": _git_sha(), "jobs": int(args.jobs)}

    def axis_mean(rows, key):
        vals = [r["stats"][key] for r in rows if "stats" in r]
        return [float(v) for v in np.mean(vals, axis=0)] if vals else None

    artifact = {
        "kind": KIND, "schema_version": 3,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task": {"openproject": 536, "carry_over": "Q-12", "epic": 533},
        "environment": env,
        "frozen_evidence": {
            "path": str(frozen_path.relative_to(REPO)), "sha256": frozen_sha,
            "md_sha256": frozen_md_sha,
            "n_reference_cases": len(frozen["per_sample"]),
            "n_estimate_nees_failed": sum(1 for r in frozen["per_sample"]
                                          if not _frz_est_pass(r)),
            "mean_nees_per_dof_mean": float(np.mean(
                [r["verification"]["navigation"]["estimates"]["mean_nis_per_dof"]
                 for r in frozen["per_sample"]])),
            "observation_nis_mean_per_dof_mean": float(np.mean(
                [r["verification"]["navigation"]["observations"]["mean_nis_per_dof"]
                 for r in frozen["per_sample"]])),
            "statement": "the original 24/24 estimate-NEES failure is UNMODIFIED and "
                         "authoritative for the run it describes; this artifact re-qualifies "
                         "the campaign's estimator settings alongside it, bound by the "
                         "digests above",
        },
        "ground_plan": {"tof_s": tof,
                        "digest": rendezvous_plan_digest(cfg, sealed.plan)},
        "diagnosis": {
            "symptom": "observation-NIS passed (~0.95/dof) while estimate-NEES failed "
                       "(~13.8/dof, ~74% violations) on 24/24 holdout samples",
            "reading": "the filter's CW model takes rho_dot as d(rho)/dt, but eci_to_lvlh's "
                       "rho_dot removes only the frame rate about the orbit normal. Under J2 "
                       "the chief accelerates out of plane and the LVLH axes roll about the "
                       "radial axis, so d(rho)/dt - rho_dot = w_x (0, rho_z, -rho_y): "
                       "~13 mm/s cross-track at 10-20 km along-track. That is a "
                       "velocity-level error in POSITION (calibration.by_convention: the "
                       "normal-only cross-track position block is hundreds of times its "
                       "white-acceleration value), which white-acceleration noise cannot "
                       "carry: a scalar q large enough to cover it over-covers velocity",
            "declared_q_m2_s3": DECLARED_Q,
            "axes_lvlh": list(AXES_LVLH),
            "baseline_lvlh_axis_ratio": axis_mean(base_ref,
                                                  "lvlh_mean_squared_error_over_variance_per_axis"),
            "baseline_axis_error_over_variance": axis_mean(
                base_ref, "mean_squared_error_over_variance_per_axis"),
            "baseline_nees_quartiles_mean": [
                float(v) for v in np.mean([r["stats"]["mean_nees_per_dof_quartiles"]
                                           for r in base_ref if "stats" in r
                                           and len(r["stats"]["mean_nees_per_dof_quartiles"]) == 4]
                                          or [[0] * 4], axis=0)],
        },
        "calibration": calib,
        "arms": arms,
        "ensemble_index": {"train_index_used": ens_index,
                           "calibration_indices": list(range(int(calib_per))),
                           "note": "ensemble validation draws share the train arm's clusters but "
                                   "use an index OUTSIDE the calibration ensemble"},
        "independent_dynamics": {
            "method": "dop853 re-flight from the recorded truth initial state + executed "
                      "ControlEvents (run's declared force model, VERIFY tolerances); estimate "
                      "stream rescored against it",
            "n_rescored": len(indep),
            "worst_truth_reconstruction_position_error_m": (
                max((r["reflight"]["max_truth_position_error_m"] for r in indep), default=None)),
            "worst_truth_reconstruction_velocity_error_m_s": (
                max((r["reflight"]["max_truth_velocity_error_m_s"] for r in indep), default=None)),
            "mean_ratio_reflight_over_recorded_max": max(
                (r["reflight"]["mean_nees_per_dof"] / max(r["stats"]["mean_nees_per_dof"], 1e-9)
                 for r in indep if "stats" in r), default=None),
            "tudatpy_reflight": {"status": "not_checked", "tudatpy_installed": tudatpy_present,
                                 "reason": "this benchmark re-scores against dop853 only; the "
                                           "E13-07 TudatPy re-flight line remains as recorded "
                                           "in the frozen artifact and is never imputed"},
        },
        "per_sample": results,
        "acceptance": ACCEPTANCE,
        "acceptance_changes": ACCEPTANCE_CHANGES,
        "gates": gates,
        "verdict": verdict,
        "runtime_s": round(time.time() - t_start, 1),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "e13_07b_navigation_consistency.json"
    jp.write_text(json.dumps(artifact, indent=1, sort_keys=True) + "\n")
    print(f"wrote {jp} ({jp.stat().st_size} bytes)")
    for name, g in gates.items():
        print(f"  {'PASS' if g['pass'] else 'FAIL'}  {name}")
    print(f"verdict: {'PASS' if verdict['all_pass'] else 'NOT PASSED'} "
          f"(authoritative={verdict['authoritative']})")
    return 0 if verdict["all_pass"] else 1


def _frz_est_pass(row) -> bool:
    return bool(row["verification"].get("status", {})
                .get("residual.navigation_inconsistency.estimate_nees", False))


if __name__ == "__main__":
    sys.exit(main())
