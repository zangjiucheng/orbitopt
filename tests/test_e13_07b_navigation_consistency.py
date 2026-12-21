"""E13C Q-12 (task #536): navigation-consistency re-qualification.

Unit layer: the LVLH roll is the part of ``d(rho)/dt`` that ``eci_to_lvlh``'s
``rho_dot`` leaves out, and a CW filter that carries it predicts cross-track
position where one that does not drifts off; the interval-residual estimator
recovers white-acceleration densities and flags a velocity-level error no
such density can carry; the per-axis ANEES rejects a covariance whose
over- and under-dispersed axes cancel in the 6-dof NEES; the campaign
calibration shows the structural split on two train draws.

Evidence layer (docs/benchmarks/e13_07b_navigation_consistency.json): the
artifact's verdict follows its gates, its acceptance record is the bench's
own, the per-axis ANEES rebuilds from its per-epoch series against a band
computed here, and the recorded outcome holds (all gates pass inside the
frozen bound, task #617). Regenerate with

    PYTHONPATH=src python benchmarks/bench_e13_07b_navigation_consistency.py --jobs 24

(~7 min at 24 jobs, CPU only)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import chi2

from orbitopt.gnc import (CwProcess, RelativeNavEKF, RelativePosition, RelativeVelocity,
                          Stacked, axis_anees, estimate_q_from_interval_residuals,
                          white_noise_acceleration_q)
from orbitopt.gnc.contracts import GNCContractError, Observation
from orbitopt.gnc.ekf import cw_dynamics, lvlh_relative_dynamics, rolling_lvlh_rate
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


# ---------------------------------------------------------------------------
# unit layer: the acceleration CW leaves out, and the density that follows it
# ---------------------------------------------------------------------------


def _accel_j2(mu, j2=EARTH_J2):
    return lambda r: _accel(np.asarray(r, dtype=float), mu, j2)


def test_relative_dynamics_is_cw_on_a_circular_two_body_orbit():
    cfg = load_reference_config()
    r0c, v0c, _, _ = initial_states(cfg)
    mu = cfg.dynamics.mu
    n = float(np.sqrt(mu / np.linalg.norm(r0c) ** 3))
    a = lvlh_relative_dynamics(r0c, v0c, _accel_j2(mu, 0.0))
    assert np.max(np.abs(a - cw_dynamics(n))) < 1.0e-12 * n * n * 1.0e3


def test_relative_dynamics_carries_the_j2_cross_track_acceleration_cw_leaves_out():
    """d/dt of the rolling-frame state of a two-body + J2 pair (10-20 km
    apart) against A x: cross-track, CW misses ~2e-5 m/s^2 and the J2
    linearisation leaves well under 1e-6 (in-plane both are limited by the
    quadratic terms at this range, which neither carries)."""
    times = np.arange(0.0, 3001.0, 1.0)
    cfg, rc, vc, _, _, rho, rho_dot = _reference_pair_with_j2(times)
    accel = _accel_j2(cfg.dynamics.mu)
    x = np.hstack((rho, rolling_lvlh_rate(rho, rho_dot, rc, vc, accel(rc))))
    x_dot = np.gradient(x, times, axis=0, edge_order=2)[5:-5]
    model = np.einsum("kij,kj->ki", lvlh_relative_dynamics(rc, vc, accel)[5:-5], x[5:-5])
    n = float(np.sqrt(cfg.dynamics.mu / np.linalg.norm(rc[0]) ** 3))
    cw = x[5:-5] @ cw_dynamics(n).T
    miss_model = np.sqrt(np.mean((x_dot[:, 5] - model[:, 5]) ** 2))
    miss_cw = np.sqrt(np.mean((x_dot[:, 5] - cw[:, 5]) ** 2))
    assert miss_cw > 1.0e-5 and miss_model < 1.0e-6 and miss_cw > 30.0 * miss_model


def _shaped_filter(tau, q=(1.0e-9, 1.0e-9, 1.0e-12)):
    """A rolling-rate CW filter on the J2 pair 2000 s in, where the
    cross-track term CW leaves out is near its largest."""
    cfg, rc, vc, rd, vd, _, _ = _reference_pair_with_j2([0.0, 2000.0])
    r0c, v0c, r0d, v0d = rc[1], vc[1], rd[1], vd[1]
    accel = _accel_j2(cfg.dynamics.mu)
    rho, rho_dot = eci_to_lvlh(r0c, v0c, r0d - r0c, v0d - v0c, cfg.dynamics.frame)
    x0 = np.concatenate((rho, rolling_lvlh_rate(rho, rho_dot, r0c, v0c, accel(r0c))))
    n = float(np.sqrt(cfg.dynamics.mu / np.linalg.norm(r0c) ** 3))
    filt = RelativeNavEKF(CwProcess(n), x0, np.diag([1.0] * 3 + [1e-4] * 3), q_accel_m2_s3=q,
                          chief_accel=accel, q_shape_tau_s=tau)
    return filt, (r0c, v0c, r0d, v0d), accel, n, cfg.dynamics.frame


def test_shaped_density_adds_tau_times_the_omitted_acceleration_squared():
    tau = (0.0, 0.0, 300.0)
    filt, (r0c, v0c, r0d, v0d), accel, n, frame = _shaped_filter(tau)
    # no chief state handed in yet: the base density alone
    assert filt.density() == filt.q
    o = _obs(0.0, r0d - r0c, v0d - v0c, "obs-0", frame)
    filt.update_from_observations({"RelativePosition": o, "RelativeVelocity": o},
                                  Stacked((RelativePosition(), RelativeVelocity())), r0c, v0c)
    a = ((lvlh_relative_dynamics(r0c, v0c, accel) - cw_dynamics(n)) @ filt.x)[3:]
    want = tuple(b + t * ai * ai for b, t, ai in zip(filt.q, tau, a))
    assert filt.density() == pytest.approx(want, rel=1e-12)
    assert want[2] > 100.0 * filt.q[2] and want[:2] == filt.q[:2]
    p0 = filt.P.copy()
    phi = CwProcess(n).jacobian(np.zeros(6), None, 10.0)
    filt.predict(10.0)
    assert filt.P == pytest.approx(phi @ p0 @ phi.T + white_noise_acceleration_q(want, 10.0),
                                   rel=1e-12, abs=1e-18)


def test_without_a_shape_the_filter_is_unchanged_bit_for_bit():
    base, (r0c, v0c, r0d, v0d), _, _, frame = _shaped_filter(None)
    plain = RelativeNavEKF(base.process, base.x, base.P, q_accel_m2_s3=base.q,
                           chief_accel=base.chief_accel)
    stack = Stacked((RelativePosition(), RelativeVelocity()))
    for f in (base, plain):
        o = _obs(0.0, r0d - r0c, v0d - v0c, "obs-0", frame)
        f.update_from_observations({"RelativePosition": o, "RelativeVelocity": o}, stack,
                                   r0c, v0c)
        f.predict(10.0)
    assert np.array_equal(base.P, plain.P) and np.array_equal(base.x, plain.x)


def test_roll_position_noise_adds_position_only_variance_shaped_by_the_roll_coupling():
    from orbitopt.gnc.ekf import lvlh_roll_rate
    cfg, rc, vc, rd, vd, _, _ = _reference_pair_with_j2([0.0, 2000.0])
    r0c, v0c, r0d, v0d = rc[1], vc[1], rd[1], vd[1]
    accel = _accel_j2(cfg.dynamics.mu)
    rho, rho_dot = eci_to_lvlh(r0c, v0c, r0d - r0c, v0d - v0c, cfg.dynamics.frame)
    x0 = np.concatenate((rho, rolling_lvlh_rate(rho, rho_dot, r0c, v0c, accel(r0c))))
    n = float(np.sqrt(cfg.dynamics.mu / np.linalg.norm(r0c) ** 3))
    scale = 3.0
    filt = RelativeNavEKF(CwProcess(n), x0, np.diag([1.0] * 3 + [1e-4] * 3),
                          q_accel_m2_s3=1.0e-9, chief_accel=accel,
                          roll_position_noise_scale=scale)
    # no chief state handed in yet: the term adds nothing
    p0 = filt.P.copy()
    phi = CwProcess(n).jacobian(np.zeros(6), None, 10.0)
    filt.predict(10.0)
    assert filt.P == pytest.approx(phi @ p0 @ phi.T + white_noise_acceleration_q(1.0e-9, 10.0),
                                    rel=1e-12, abs=1e-18)
    o = _obs(0.0, r0d - r0c, v0d - v0c, "obs-0", cfg.dynamics.frame)
    filt.update_from_observations({"RelativePosition": o, "RelativeVelocity": o},
                                  Stacked((RelativePosition(), RelativeVelocity())), r0c, v0c)
    p0, x_pre = filt.P.copy(), filt.x.copy()
    filt.predict(10.0)
    w_x = float(lvlh_roll_rate(r0c, v0c, accel(r0c)))
    m = np.array([0.0, x_pre[2], -x_pre[1]])
    want = phi @ p0 @ phi.T + white_noise_acceleration_q(1.0e-9, 10.0)
    want[:3, :3] += (scale * 10.0 * w_x) ** 2 * np.outer(m, m)
    assert filt.P == pytest.approx(want, rel=1e-12, abs=1e-18)
    assert want[3:, 3:] == pytest.approx(
        (phi @ p0 @ phi.T + white_noise_acceleration_q(1.0e-9, 10.0))[3:, 3:], rel=1e-12)


def test_roll_position_noise_is_off_by_default_and_validated():
    filt, _, accel, n, _ = _shaped_filter(None)
    plain = RelativeNavEKF(filt.process, filt.x, filt.P, q_accel_m2_s3=filt.q,
                           chief_accel=accel, roll_position_noise_scale=0.0)
    assert plain.roll_position_noise_scale == 0.0
    with pytest.raises(GNCContractError):
        RelativeNavEKF(CwProcess(n), filt.x, filt.P, q_accel_m2_s3=1e-9,
                       roll_position_noise_scale=1.0)  # no chief_accel
    with pytest.raises(GNCContractError):
        RelativeNavEKF(CwProcess(n), filt.x, filt.P, q_accel_m2_s3=1e-9,
                       chief_accel=accel, roll_position_noise_scale=-1.0)


def test_shaped_density_needs_cw_and_the_chief_force_model():
    filt, _, accel, n, _ = _shaped_filter(None)
    with pytest.raises(GNCContractError):
        RelativeNavEKF(CwProcess(n), filt.x, filt.P, q_accel_m2_s3=1e-9, q_shape_tau_s=10.0)
    with pytest.raises(GNCContractError):
        RelativeNavEKF(filt.process, filt.x, filt.P, q_accel_m2_s3=1e-9, chief_accel=accel,
                       q_shape_tau_s=(1.0, -1.0, 1.0))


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
    # the acceleration CW leaves out carries nearly all the cross-track
    # velocity residual; what remains is hundreds of times smaller
    omitted = out["omitted_cw_term"]
    assert omitted["tau_s"] == out["interval_s"] == 20.0
    assert omitted["velocity_second_moment_explained"][2] > 0.99
    assert omitted["remainder_q_m2_s3"][2] < 0.01 * out["per_axis_q_m2_s3"][2]


# ---------------------------------------------------------------------------
# evidence layer: the committed artifact
# ---------------------------------------------------------------------------

HOLDOUT_SEED = 20000000
REF_ARMS = ("baseline_ref", "previous_fix_ref", "qualified_ref")


@pytest.fixture(scope="module")
def doc():
    assert DOC.exists(), f"run the benchmark first: {DOC}"
    return json.loads(DOC.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def bench():
    spec = importlib.util.spec_from_file_location(
        "bench_e13_07b", REPO / "benchmarks/bench_e13_07b_navigation_consistency.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_evidence_is_authoritative_and_its_verdict_follows_its_gates(doc):
    assert doc["kind"] == "orbitopt.e13-07b.navigation-consistency-requalification.1.0"
    assert doc["schema_version"] == 3
    assert doc["verdict"]["authoritative"] and not doc["verdict"]["quick_run"]
    failed = sorted(k for k, g in doc["gates"].items() if not g["pass"])
    assert sorted(doc["verdict"]["failed_gates"]) == failed
    assert doc["verdict"]["all_pass"] == (not failed)
    assert len(doc["environment"]["git_sha"]) == 40


def test_evidence_declaration_and_its_changes_are_the_bench_s_own(doc, bench):
    # the acceptance record is written by the bench, not added by hand
    assert doc["acceptance"] == bench.ACCEPTANCE
    assert doc["acceptance_changes"] == bench.ACCEPTANCE_CHANGES
    assert "amendment" not in doc
    assert set(doc["gates"]) == set(bench.ACCEPTANCE)


def test_evidence_frozen_negative_evidence_is_intact_and_bound(doc):
    raw = FROZEN.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == doc["frozen_evidence"]["sha256"]
    assert hashlib.sha256(FROZEN.with_suffix(".md").read_bytes()).hexdigest() \
        == doc["frozen_evidence"]["md_sha256"]
    frozen = json.loads(raw)
    assert frozen["kind"] == "orbitopt.e13-07.gnc-independent-reflight.1.0"
    failed = sum(1 for r in frozen["per_sample"]
                 if not r["verification"]["status"]["residual"
                                         ".navigation_inconsistency.estimate_nees"])
    assert failed == 24 == doc["frozen_evidence"]["n_estimate_nees_failed"]
    assert doc["frozen_evidence"]["n_reference_cases"] == 24


def test_evidence_baseline_reproduces_and_its_cross_track_error_is_the_roll(doc):
    for name in ("reproduction.frozen_violations_exact",
                 "reproduction.frozen_mean_nees_per_dof",
                 "reproduction.original_failure_24_of_24"):
        assert doc["gates"][name]["pass"], name
    base = doc["arms"]["baseline_reference"]
    assert base["n"] == 24 and base["est_pass"] == 0 and base["obs_pass"] == 24
    # without the roll, cross-track position dominates every other LVLH axis
    lvlh = base["lvlh_axis_ratio_mean"]
    assert lvlh[2] > 10.0 * max(lvlh[:2] + lvlh[3:])
    shape = doc["calibration"]["by_convention"]
    assert shape["normal_only"]["position_block_over_wna"][2] > 100.0
    assert shape["rolling"]["position_block_over_wna"][2] < 5.0


def _recomputed_axis_gate(a, epoch_floor):
    """The per-axis ANEES gate rebuilt from the artifact's per-epoch series
    and a band computed here."""
    n = a["n_runs"]
    lo, hi = chi2.ppf(0.025, n) / n, chi2.ppf(0.975, n) / n
    assert a["confidence"] == 0.95
    assert a["band"] == pytest.approx([lo, hi])
    per_epoch = np.asarray(a["per_epoch_anees"])
    assert per_epoch.shape == (a["n_epochs"], 6) == (len(a["epoch_t_s"]), 6)
    anees = per_epoch.mean(axis=0)
    inside = ((per_epoch >= lo) & (per_epoch <= hi)).mean(axis=0)
    assert a["anees_per_axis"] == pytest.approx(anees.tolist(), rel=1e-9)
    assert a["epoch_inside_rate_per_axis"] == pytest.approx(inside.tolist(), rel=1e-9)
    in_band = (anees >= lo) & (anees <= hi)
    return in_band, inside >= epoch_floor


@pytest.mark.parametrize("arm, gate", [
    ("qualified_reference", "qualified.per_axis_anees"),
    ("train_qualified_ensemble", "ensemble.per_axis_anees"),
    ("previous_fix_reference", None),
])
def test_evidence_per_axis_anees_recomputes_from_its_epochs(doc, bench, arm, gate):
    a = doc["arms"][arm]["axis_anees"]
    assert a["n_runs"] == doc["arms"][arm]["n_scored"]
    in_band, epochs_ok = _recomputed_axis_gate(a, bench.AXIS_EPOCH_FLOOR)
    passed = bool(in_band.all() and epochs_ok.all())
    if gate is not None:
        assert doc["gates"][gate]["pass"] == passed
    else:
        assert doc["gates"]["ablation.previous_fix_cancels"]["per_axis"]["pass"] == passed


def test_evidence_previous_fix_passes_6dof_by_cancellation(doc):
    gate = doc["gates"]["ablation.previous_fix_cancels"]
    assert gate["pass"] and gate["n_verdict_pass"] >= 20 and gate["n"] == 24
    prev = doc["arms"]["previous_fix_reference"]
    assert prev["q_m2_s3"] == pytest.approx(1.0305320260594276e-05) and not prev["lvlh_roll"]
    lo, hi = prev["axis_anees"]["band"]
    anees = prev["axis_anees"]["anees_per_axis"]
    # cross-track position under-dispersed and every velocity axis
    # over-dispersed: the 6-dof sum hides both
    assert anees[2] > hi and all(v < lo for v in anees[3:])


def test_evidence_qualified_arm_six_dof_gates_and_restored_band_floor(doc):
    for name in ("qualified.verdict_24_of_24", "qualified.mean_band",
                 "qualified.nes_violation_fraction", "qualified.coverage_3sigma",
                 "qualified.nis_not_regressed", "qualified.chi2_band_rate"):
        assert doc["gates"][name]["pass"], name
    band = doc["gates"]["qualified.chi2_band_rate"]
    assert band["floor"] == 0.70 and band["min"] >= band["floor"]
    qual = doc["arms"]["qualified_reference"]
    assert qual["n"] == 24 and qual["est_pass"] == 24 and qual["obs_pass"] == 24
    assert qual["lvlh_roll"] and len(qual["q_m2_s3"]) == 3
    assert qual["chi2_band_rate_min"] == band["min"]


def test_evidence_all_gates_pass_within_the_frozen_bound(doc, bench):
    # task #617 closed the last gate of the 1e99234 artifact:
    # ensemble.per_axis_anees, on cross-track POSITION (epoch rate 0.59
    # against the declared 0.70). The position-only roll noise, scale
    # chosen on pooled calibration indices only, brings both per-axis
    # gates inside the same frozen bound (95% chi2(N)/N band, 0.70 epoch
    # floor) -- no gate or floor moved.
    assert doc["verdict"]["failed_gates"] == []
    assert doc["verdict"]["all_pass"]
    for arm, gate in (("qualified_reference", "qualified.per_axis_anees"),
                      ("train_qualified_ensemble", "ensemble.per_axis_anees")):
        a = doc["arms"][arm]["axis_anees"]
        assert doc["gates"][gate]["pass"], arm
        assert all(rate >= bench.AXIS_EPOCH_FLOOR
                   for rate in a["epoch_inside_rate_per_axis"]), arm
    rates = doc["arms"]["train_qualified_ensemble"]["axis_anees"]["epoch_inside_rate_per_axis"]
    assert rates[2] >= bench.AXIS_EPOCH_FLOOR


def test_evidence_calibration_and_tuning_are_train_only(doc, bench):
    cal = doc["calibration"]
    assert doc["gates"]["calibration.train_arm_only"]["pass"]
    assert cal["arm"] == "train" and cal["seed_base"] != HOLDOUT_SEED
    assert cal["tuning"]["seed_base"] == cal["seed_base"]
    calib_idx = doc["ensemble_index"]["calibration_indices"]
    assert all(d["index"] in calib_idx for d in cal["draws"])
    assert cal["tuning"]["index"] in calib_idx
    assert doc["ensemble_index"]["train_index_used"] not in calib_idx
    for r in doc["per_sample"]:
        assert (r["seed_base"] == HOLDOUT_SEED) == (r["arm"] in REF_ARMS), r["arm"]
        if r["arm"] == "train_qual":
            assert r["index"] == doc["ensemble_index"]["train_index_used"]
    assert cal["tuning"]["q_tuned_m2_s3"] == doc["arms"]["qualified_reference"]["q_m2_s3"]
    # cross-track alone follows the omitted J2 acceleration; it starts from the
    # calibration's own split (remainder density, tau = the sensor interval)
    assert cal["tuning"]["shaped_axes"] == ["cross"]
    tau = cal["tuning"]["q_shape_tau_tuned_s"]
    assert tau == doc["arms"]["qualified_reference"]["q_shape_tau_s"]
    assert tau[:2] == [0.0, 0.0] and tau[2] > 0.0
    assert cal["tuning"]["q_shape_tau_measured_s"] == [0.0, 0.0, cal["omitted_cw_term"]["tau_s"]]
    assert cal["tuning"]["q_measured_m2_s3"][2] == cal["omitted_cw_term"]["remainder_q_m2_s3"][2]
    for arm in ("baseline_reference", "previous_fix_reference", "train_baseline_ensemble"):
        assert doc["arms"][arm]["q_shape_tau_s"] is None, arm
        assert doc["arms"][arm]["roll_position_noise_scale"] == 0.0, arm
    # the roll-position scale is chosen on pooled calibration indices only
    # (train arm, disjoint from the ensemble index) and both qualified arms
    # fly the selected value
    roll = cal["tuning"]["roll_position_noise"]
    assert set(roll["indices"]) <= set(calib_idx)
    assert roll["selected_scale"] in bench.ROLL_POS_GRID
    assert {e["roll_position_noise_scale"] for e in roll["evaluations"]} == set(bench.ROLL_POS_GRID)
    for arm in ("qualified_reference", "train_qualified_ensemble"):
        assert doc["arms"][arm]["roll_position_noise_scale"] == roll["selected_scale"], arm


STUDY = REPO / "docs/benchmarks/e13_07b_process_model_study.json"


def test_study_says_the_floor_is_reachable_and_the_gap_is_the_j2_cross_track_term():
    """docs/benchmarks/e13_07b_process_model_study.json (train draws only):
    a filter consistent by construction clears the 0.70 epoch floor on every
    axis almost always; CW's cross-track residual is the J2 term; modelling
    nominal J2 leaves the cross-track rate failing (the J2 coefficient is
    uncertain, and that error has the same shape), and the shaped density
    clears it on every scored train index."""
    study = json.loads(STUDY.read_text(encoding="utf-8"))
    assert study["kind"] == "orbitopt.e13-07b.process-model-study.1.0"
    assert study["train_only"]["seed_base"] != HOLDOUT_SEED
    for name, ideal in study["ideal_filter"].items():
        assert ideal["p_all_six_axes_at_or_above_floor"] >= 0.95, name
        assert all(0.94 <= v <= 0.96 for v in ideal["epoch_inside_rate_mean"]), name
    models = study["residuals"]["models"]
    assert models["j2_linear"]["second_moment_removed_vs_cw"][5] > 0.99
    assert models["j2_true_coefficient"]["second_moment_removed_vs_cw"][2] > 0.99
    replay = study["replay"]["candidates"]
    scored = [f"train_index_{i}" for i in study["train_only"]["replay_scored_indices"]]
    floor = study["epoch_floor"]

    def cross_rate(name):
        return [replay[name][k]["epoch_inside_rate_per_axis"][5] for k in scored]
    for name in ("cw_constant", "j2_nonlinear", "j2_nonlinear_chief_frame"):
        assert min(cross_rate(name)) < floor, name
    assert min(cross_rate("j2_true_coefficient")) >= floor
    assert all(replay["cw_shaped_cross"][k]["passes_per_axis_gate"] for k in scored)


def test_evidence_ensemble_and_independent_lines_hold(doc):
    for name in ("ensemble.train_gate_rate", "ensemble.baseline_wider_failure",
                 "independent.reflight_mean_ratio", "independent.tudatpy_honest"):
        assert doc["gates"][name]["pass"], name
    ind = doc["independent_dynamics"]
    assert ind["n_rescored"] == 24
    assert ind["worst_truth_reconstruction_position_error_m"] < 1.0
    assert ind["tudatpy_reflight"]["status"] == "not_checked"
    assert ind["tudatpy_reflight"]["reason"]
