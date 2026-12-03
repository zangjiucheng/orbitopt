"""E13C Q-12 (task #536): navigation-consistency re-qualification.

Unit layer: the LVLH roll is the part of ``d(rho)/dt`` that ``eci_to_lvlh``'s
``rho_dot`` leaves out, and a CW filter that carries it predicts cross-track
position where one that does not drifts off; the interval-residual estimator
recovers white-acceleration densities and flags a velocity-level error no
such density can carry; the per-axis ANEES rejects a covariance whose
over- and under-dispersed axes cancel in the 6-dof NEES; the campaign
calibration shows the structural split on two train draws.

Evidence layer (docs/benchmarks/e13_07b_navigation_consistency.json): see the
second half of this file. Regenerate with

    PYTHONPATH=src python benchmarks/bench_e13_07b_navigation_consistency.py --jobs 24

(~1 h 15 min at 24 jobs, CPU only; run it detached)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2

from orbitopt.gnc import (CwProcess, RelativeNavEKF, RelativePosition, RelativeVelocity,
                          Stacked, axis_anees, estimate_q_from_interval_residuals,
                          white_noise_acceleration_q)
from orbitopt.gnc.contracts import Observation
from orbitopt.gnc.ekf import rolling_lvlh_rate
from orbitopt.mission.contract import Epoch
from orbitopt.mission.multispacecraft import RelativeState
from orbitopt.relative.frames import eci_to_lvlh
from orbitopt.relative.propagation import EARTH_J2, _accel, propagate_pair
from orbitopt.rendezvous import canonical_plan, load_reference_config
from orbitopt.rendezvous import robustness as rb
from orbitopt.rendezvous.gnc_campaign import calibrate_q_accel
from orbitopt.rendezvous.planner import initial_states
from orbitopt.verify.gnc_closed_loop import NIS_GATE_PROB

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs/benchmarks/e13_07b_navigation_consistency.json"
FROZEN = REPO / "docs/benchmarks/e13_07_gnc_independent_reflight.json"


# ---------------------------------------------------------------------------
# unit layer: the LVLH roll
# ---------------------------------------------------------------------------


def _reference_pair_with_j2(times):
    """The reference mission's chief and chaser (10-20 km apart, inclined LEO)
    on two-body + J2, the physics in which the LVLH axes roll."""
    cfg = load_reference_config()
    r0c, v0c, r0d, v0d = initial_states(cfg)
    tr = propagate_pair(r0c, v0c, r0d, v0d, list(times), frame=cfg.dynamics.frame,
                        mu=cfg.dynamics.mu, j2=EARTH_J2, sub_dt=1.0)
    rc, vc = tr.chief_r[0], tr.chief_v[0]
    rho, rho_dot = eci_to_lvlh(rc, vc, tr.deputy_r[0] - rc, tr.deputy_v[0] - vc,
                               cfg.dynamics.frame)
    return cfg, rc, vc, tr.deputy_r[0], tr.deputy_v[0], rho, rho_dot


def test_rolling_rate_is_the_time_derivative_of_rho_and_eci_to_lvlh_rate_is_not():
    times = np.arange(0.0, 601.0, 1.0)
    cfg, rc, vc, _, _, rho, rho_dot = _reference_pair_with_j2(times)
    drho = np.gradient(rho, times, axis=0, edge_order=2)[5:-5]
    plain = rho_dot[5:-5]
    rolling = rolling_lvlh_rate(rho, rho_dot, rc, vc, _accel(rc, cfg.dynamics.mu, EARTH_J2))[5:-5]
    # the normal-only rate misses mm/s cross-track (the roll times ~10 km along-track) ...
    assert np.sqrt(np.mean((drho[:, 2] - plain[:, 2]) ** 2)) > 5.0e-3
    # ... and the rolling rate is d(rho)/dt to finite-difference precision on every axis
    assert np.max(np.abs(drho - rolling)) < 1.0e-5


def _obs(t, dr, dv, rec, frame):
    rs = RelativeState(target_id="tgt", chaser_id="chaser", epoch=Epoch(9000.0 + t, "TDB"),
                       frame=frame, r_rel_m=tuple(float(v) for v in dr),
                       v_rel_m_s=tuple(float(v) for v in dv))
    return Observation(record_id=rec, sensor_id="relnav", t_sample_s=float(t),
                       t_available_s=float(t), latency_s=0.0, relative_state=rs,
                       covariance_position_m2=tuple(float(v) for v in (1e-6 * np.eye(3)).ravel()),
                       covariance_velocity_m2_s2=tuple(float(v) for v in
                                                       (1e-12 * np.eye(3)).ravel()))


@pytest.mark.parametrize("roll", [False, True])
def test_cw_filter_predicts_cross_track_only_when_it_carries_the_roll(roll):
    """Fix the filter on the true state 2000 s in (where the roll times the
    along-track separation peaks, ~19 mm/s), predict 60 s with no measurement,
    publish: the published (inertial) estimate is judged against the J2 truth
    in its LVLH axes. CW misses centimetres cross-track over 60 s; the missing
    roll alone is ~1.2 m."""
    times = np.array([0.0, 2000.0, 2060.0])
    cfg, rc, vc, rd, vd, _, _ = _reference_pair_with_j2(times)
    frame = cfg.dynamics.frame
    accel = (lambda r: _accel(np.asarray(r, dtype=float), cfg.dynamics.mu, EARTH_J2)) \
        if roll else None
    n = float(np.sqrt(cfg.dynamics.mu / np.linalg.norm(rc[1]) ** 3))
    filt = RelativeNavEKF(CwProcess(n), np.zeros(6), np.diag([1e8] * 3 + [1e2] * 3),
                          q_accel_m2_s3=1e-12, chief_accel=accel)
    stack = Stacked((RelativePosition(), RelativeVelocity()))
    o = _obs(2000.0, rd[1] - rc[1], vd[1] - vc[1], "obs-0", frame)
    filt.update_from_observations({"RelativePosition": o, "RelativeVelocity": o}, stack,
                                  rc[1], vc[1])
    filt.predict(60.0)
    est = filt.make_estimate(record_id="est-1", estimator_id="ekf", epoch=Epoch(11060.0, "TDB"),
                             target_id="tgt", chaser_id="chaser", inertial_frame=frame,
                             chief_r=rc[2], chief_v=vc[2])
    err, _ = eci_to_lvlh(rc[2], vc[2], np.asarray(est.relative_state.r_rel_m) - (rd[2] - rc[2]),
                         np.zeros(3), frame)
    if roll:
        assert abs(err[2]) < 0.15
    else:
        assert abs(err[2]) > 0.6


def test_per_axis_density_is_the_scalar_one_when_axes_agree():
    q = white_noise_acceleration_q(2.0e-7, 10.0)
    assert np.array_equal(white_noise_acceleration_q((2.0e-7,) * 3, 10.0), q)
    qa = white_noise_acceleration_q((1.0e-7, 2.0e-7, 4.0e-7), 10.0)
    for i, s in enumerate((1.0e-7, 2.0e-7, 4.0e-7)):
        assert qa[i, i] == pytest.approx(s * 1000.0 / 3.0)
        assert qa[3 + i, 3 + i] == pytest.approx(s * 10.0)
        assert qa[i, 3 + i] == pytest.approx(s * 50.0)
    assert np.count_nonzero(qa - np.diag(np.diag(qa))) == 6


# ---------------------------------------------------------------------------
# unit layer: the interval-residual estimator
# ---------------------------------------------------------------------------


def _wna_residuals(q_axes, interval, n, seed):
    rng = np.random.default_rng(seed)
    q = white_noise_acceleration_q(tuple(q_axes), interval)
    return rng.multivariate_normal(np.zeros(6), q, size=n)


def test_interval_estimator_recovers_white_acceleration_and_its_shape():
    q_axes, interval = (3.0e-7, 4.0e-8, 1.0e-9), 20.0
    out = estimate_q_from_interval_residuals(_wna_residuals(q_axes, interval, 20000, 3),
                                             interval)
    assert out["per_axis_q_m2_s3"] == pytest.approx(q_axes, rel=0.05)
    assert out["position_block_over_wna"] == pytest.approx([1.0] * 3, rel=0.05)
    assert out["q_max_m2_s3"] == pytest.approx(3.0e-7, rel=0.05)


def test_interval_estimator_flags_a_velocity_level_error_in_position():
    # a position-rate error (the missing LVLH roll is one) enters position
    # directly: the velocity block cannot see it, the position block can
    q_axes, interval = (3.0e-7, 4.0e-8, 1.0e-9), 20.0
    w = _wna_residuals(q_axes, interval, 20000, 5)
    w[:, 2] += np.random.default_rng(6).normal(0.0, 5.0e-3, size=w.shape[0]) * interval
    out = estimate_q_from_interval_residuals(w, interval)
    assert out["per_axis_q_m2_s3"] == pytest.approx(q_axes, rel=0.05)
    ratio = out["position_block_over_wna"]
    assert ratio[2] > 100.0 and ratio[0] == pytest.approx(1.0, rel=0.05)


def test_interval_estimator_rejects_misshaped_inputs():
    with pytest.raises(ValueError):
        estimate_q_from_interval_residuals(np.zeros((10, 3)), 20.0)
    with pytest.raises(ValueError):
        estimate_q_from_interval_residuals(np.zeros((1, 6)), 20.0)
    with pytest.raises(ValueError):
        estimate_q_from_interval_residuals(np.zeros((10, 6)), 0.0)
    with pytest.raises(ValueError):
        estimate_q_from_interval_residuals(np.full((10, 6), np.nan), 20.0)


# ---------------------------------------------------------------------------
# unit layer: per-axis ANEES against the cancellation
# ---------------------------------------------------------------------------


def _ratios(scale, runs=24, epochs=200, seed=0):
    """(runs, epochs, 6) error^2/variance for a filter whose true error
    variance is ``scale`` times its claimed one, per axis."""
    rng = np.random.default_rng(seed)
    e = rng.standard_normal((runs, epochs, 6)) * np.sqrt(np.asarray(scale))
    return e * e


def test_axis_anees_accepts_a_consistent_filter():
    out = axis_anees(_ratios([1.0] * 6))
    lo, hi = out["band"]
    assert (lo, hi) == pytest.approx((chi2.ppf(0.025, 24) / 24, chi2.ppf(0.975, 24) / 24))
    assert all(lo <= v <= hi for v in out["anees_per_axis"])
    assert all(v >= 0.85 for v in out["epoch_inside_rate_per_axis"])


def test_axis_anees_rejects_what_the_6dof_nees_lets_cancel():
    # position under-dispersed 1.8x, velocity over-dispersed 5x: the 6-dof
    # statistics a NEES verdict reads all pass, the per-axis ANEES does not
    r = _ratios([1.8] * 3 + [0.2] * 3)
    nees_rows = r.sum(axis=2)
    assert 0.3 <= nees_rows.mean() / 6 <= 3.0
    assert np.mean(nees_rows > chi2.ppf(NIS_GATE_PROB, 6)) <= 0.05
    lo6, hi6 = chi2.ppf(0.05, 6), chi2.ppf(0.95, 6)
    assert np.mean((nees_rows >= lo6) & (nees_rows <= hi6)) >= 0.70
    out = axis_anees(r)
    lo, hi = out["band"]
    assert all(v > hi for v in out["anees_per_axis"][:3])
    assert all(v < lo for v in out["anees_per_axis"][3:])
    assert all(v < 0.70 for v in out["epoch_inside_rate_per_axis"])


def test_axis_anees_rejects_misshaped_inputs():
    with pytest.raises(ValueError):
        axis_anees(np.ones((1, 10, 6)))
    with pytest.raises(ValueError):
        axis_anees(np.ones((4, 10)))
    with pytest.raises(ValueError):
        axis_anees(-np.ones((4, 10, 6)))


# ---------------------------------------------------------------------------
# unit layer: the campaign calibration
# ---------------------------------------------------------------------------


def test_calibration_shows_the_roll_as_a_position_level_error_on_train_draws():
    cfg = load_reference_config()
    campaign = rb.load_reference_campaign()
    tof = float(canonical_plan(cfg).plan.tof_s)
    out = calibrate_q_accel(cfg, campaign, tof, arm="train", n_per_cluster=1, max_clusters=2)
    assert out["arm"] == "train" and out["n_used"] == 2 and out["lvlh_roll"]
    normal = out["by_convention"]["normal_only"]["position_block_over_wna"]
    rolling = out["by_convention"]["rolling"]["position_block_over_wna"]
    # in eci_to_lvlh's convention the cross-track position error is hundreds of
    # times what any acceleration density implies; carrying the roll removes it
    assert normal[2] > 100.0 and rolling[2] < 5.0
    assert all(0.5 < v < 1.5 for v in rolling[:2])
    assert out["per_axis_q_m2_s3"] == out["by_convention"]["rolling"]["per_axis_q_m2_s3"]
    assert all(1.0e-11 < q < 1.0e-5 for q in out["per_axis_q_m2_s3"])
