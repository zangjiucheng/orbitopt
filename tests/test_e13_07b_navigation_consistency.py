"""E13C Q-12 (task #536): navigation-consistency re-qualification.

Unit layer: the ensemble second-moment estimator recovers the injected white
process-noise intensity from synthetic random walks (linearity, through-origin
slope, axis-wise max), and the campaign calibration runs end to end on a two-
draw smoke slice and lands inside the physically sane decade.

Evidence layer (docs/benchmarks/e13_07b_navigation_consistency.json): every
declared gate passes; the frozen E13-07 artifact is byte-identical to the
digest the re-qualification binds, and still shows the original 24/24
estimate-NEES failure; the re-qualified arm passes 24/24 with mean NEES/dof
inside [0.3, 3.0], chi-square band and coverage rates above the declared
floors; the train-ensemble and independent re-flight lines hold. Regenerate
with

    PYTHONPATH=src python benchmarks/bench_e13_07b_navigation_consistency.py \
        --jobs 8 -o docs/benchmarks/e13_07b_navigation_consistency.json

(~1 h, CPU only; run it detached)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from orbitopt.gnc import estimate_q_from_residual_ensemble
from orbitopt.rendezvous import canonical_plan, load_reference_config
from orbitopt.rendezvous import robustness as rb
from orbitopt.rendezvous.gnc_campaign import calibrate_q_accel

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs/benchmarks/e13_07b_navigation_consistency.json"
FROZEN = REPO / "docs/benchmarks/e13_07_gnc_independent_reflight.json"


# ---------------------------------------------------------------------------
# unit layer: the estimator
# ---------------------------------------------------------------------------


def _random_walk_ensemble(q_true, n_draws, k, dt, seed):
    rng = np.random.default_rng(seed)
    t = np.arange(1, k + 1) * dt
    r = np.cumsum(rng.normal(0.0, np.sqrt(q_true * dt), size=(n_draws, k, 3)), axis=1)
    return t, r


def test_q_estimator_recovers_injected_white_noise():
    q_true, dt, k = 4.2e-7, 5.0, 160
    t, r = _random_walk_ensemble(q_true, 240, k, dt, seed=7)
    out = estimate_q_from_residual_ensemble(t, r, t_anchor_s=0.0)
    assert out["q_hat_m2_s3"] == pytest.approx(q_true, rel=0.30)
    assert out["per_axis_q_m2_s3"] == pytest.approx([q_true] * 3, rel=0.30)
    assert all(v > 0.97 for v in out["per_axis_fit_r2"])
    assert out["n_draws"] == 240 and out["residual_frame_dof"] == 3


def test_q_estimator_is_through_origin_not_about_the_mean():
    # a deterministic bias rides on the walk; the SECOND moment (not the
    # variance about the ensemble mean) must see it: slope >= pure-noise case
    q_true, dt, k = 4.2e-7, 5.0, 160
    t, r = _random_walk_ensemble(q_true, 200, k, dt, seed=11)
    t2, r2 = _random_walk_ensemble(q_true, 200, k, dt, seed=11)
    r2[:, :, 0] += 2.0e-2                      # constant per-axis drift
    a = estimate_q_from_residual_ensemble(t, r, t_anchor_s=0.0)["per_axis_q_m2_s3"]
    b = estimate_q_from_residual_ensemble(t2, r2, t_anchor_s=0.0)["per_axis_q_m2_s3"]
    assert b[0] > 2.0 * a[0] and abs(b[1] - a[1]) < 0.1 * a[1]


def test_q_estimator_rejects_misshaped_inputs():
    t = np.arange(1, 21) * 5.0
    with pytest.raises(ValueError):
        estimate_q_from_residual_ensemble(t, np.zeros((1, 20, 3)), t_anchor_s=0.0)
    with pytest.raises(ValueError):
        estimate_q_from_residual_ensemble(np.flip(t), np.zeros((2, 20, 3)), t_anchor_s=0.0)
    with pytest.raises(ValueError):
        estimate_q_from_residual_ensemble(t, np.zeros((2, 20, 3)), t_anchor_s=t[0] + 1.0)


def test_calibrate_q_accel_smoke_is_sane_and_train_only():
    cfg = load_reference_config()
    campaign = rb.load_reference_campaign()
    tof = float(canonical_plan(cfg).plan.tof_s)
    out = calibrate_q_accel(cfg, campaign, tof, arm="train", n_per_cluster=1,
                            max_clusters=2)
    assert out["arm"] == "train" and out["n_used"] == 2
    assert 1.0e-6 < out["q_hat_m2_s3"] < 1.0e-4
    assert len(out["per_axis_q_m2_s3"]) == 3


# ---------------------------------------------------------------------------
# evidence layer: the committed artifact
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def doc():
    assert DOC.exists(), f"run the benchmark first: {DOC}"
    return json.loads(DOC.read_text(encoding="utf-8"))


def test_evidence_every_gate_passes(doc):
    assert doc["kind"] == "orbitopt.e13-07b.navigation-consistency-requalification.1.0"
    assert doc["verdict"]["authoritative"] and not doc["verdict"]["quick_run"]
    assert all(g["pass"] for g in doc["gates"].values()), \
        [k for k, g in doc["gates"].items() if not g["pass"]]
    assert doc["verdict"]["all_pass"]


def test_evidence_frozen_negative_evidence_is_intact_and_bound(doc):
    raw = FROZEN.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == doc["frozen_evidence"]["sha256"]
    frozen = json.loads(raw)
    assert frozen["kind"] == "orbitopt.e13-07.gnc-independent-reflight.1.0"
    failed = sum(1 for r in frozen["per_sample"]
                 if not r["verification"]["status"]["residual"
                                         ".navigation_inconsistency.estimate_nees"])
    assert failed == 24 == doc["frozen_evidence"]["n_estimate_nees_failed"]
    assert doc["frozen_evidence"]["n_reference_cases"] == 24
    # the original mean sits in the same failure decade the requalification quotes
    assert 10.0 < doc["frozen_evidence"]["mean_nees_per_dof_mean"] < 30.0


def test_evidence_baseline_arm_reproduces_the_original_failure(doc):
    base = doc["arms"]["baseline_reference"]
    assert base["n"] == 24 and base["est_pass"] == 0 and base["obs_pass"] == 24
    assert base["mean_nees_per_dof_mean"] > 5.0
    for r in doc["per_sample"]:
        if r["q_m2_s3"] == doc["arms"]["baseline_reference"]["q_m2_s3"] \
                and r["seed_base"] == 20000000:
            assert r["est_violations"] / r["est_scored"] > 0.5
            assert not r["checks"]["navigation_inconsistency.estimate_nees"]


def test_evidence_qualified_arm_passes_with_explicit_bounds(doc):
    qual = doc["arms"]["qualified_reference"]
    assert qual["n"] == 24 and qual["est_pass"] == 24 and qual["obs_pass"] == 24
    assert 0.3 <= qual["mean_nees_per_dof_mean"] <= 3.0
    assert qual["coverage_3sigma_worst_axis_min"] >= 0.90
    assert qual["chi2_band_rate_min"] >= 0.40   # recorded, not gated: velocity over-, position under-dispersed
    for r in doc["per_sample"]:
        if r["seed_base"] == 20000000 and r["q_m2_s3"] > 1e-6:
            assert r["est_violations"] / r["est_scored"] <= 0.05
    assert doc["calibration"]["q_hat_m2_s3"] > 10.0 * doc["diagnosis"][
        "declared_q_m2_s3"]


def test_evidence_ensemble_and_independent_lines_hold(doc):
    tq = doc["arms"]["train_qualified_ensemble"]
    tb = doc["arms"]["train_baseline_ensemble"]
    assert tq["n"] >= 20 and tq["est_pass"] >= 0.90 * tq["n"]
    assert tb["n"] >= 20 and (tb["n"] - tb["est_pass"]) >= 0.90 * tb["n"]
    ind = doc["independent_dynamics"]
    assert ind["n_rescored"] == 24
    assert ind["worst_truth_reconstruction_position_error_m"] < 1.0
    # the bench gate is ratio <= 1.5 + 0.25/mean with mean >= 0.3 -> hard cap 2.4
    assert ind["mean_ratio_reflight_over_recorded_max"] <= 2.4
    assert ind["tudatpy_reflight"]["available"] is False     # honest: not imputed


def test_evidence_calibration_is_train_only(doc):
    cal = doc["calibration"]
    assert cal["arm"] == "train"
    assert cal["seed_base"] != 20000000
    assert doc["ensemble_index"]["train_index_used"] not in doc["ensemble_index"][
        "calibration_indices"]
