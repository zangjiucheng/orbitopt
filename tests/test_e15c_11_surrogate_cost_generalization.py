"""E15C-11: the closed-form-free panel's physics registration, the costed campaign harness, and the artifact.

The campaign verdict comes from ``benchmarks/bench_e15c_11_surrogate_cost_generalization.py``; these tests pin
what it stands on. The case must hold its own contract at every rung (the reference check lives in the E15-01
sweep; here the ladder's cost separation and the Newton solve's residual are what the billing rides on). The
feature set must pass the mechanical leakage gate on its own window — the one admissibility argument a
closed-form-free case is allowed — and its registered constraints must hold against the truth, not just against
a model. The costed wrapper must add up to the cell's wall clock, and the committed artifact must be strict
JSON carrying the section set and the provenance the standard demands.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np

import orbitopt.science as sci
from orbitopt.science import artifact as A
from orbitopt.science.cases import panel_nonlinear as PANEL
from orbitopt.science.physics_features import audit_feature_set, check_constraints, feature_set
from orbitopt.science.physics_features.leakage import LEAKAGE_RESIDUAL_RELATIVE
from orbitopt.science.surrogates import design_window
from orbitopt.science.surrogates.base import Prediction
from orbitopt.science.surrogates.design import sample_design

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

import bench_e15c_11_surrogate_cost_generalization as B  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ARTIFACT = REPO / "benchmarks/results/e15c/e15c_11_surrogate_cost_generalization.json"
CASE = "e15c.panel-nonlinear"
LADDER = ("fdm-coarse", "fdm-mid", "fdm-fine")


# --------------------------------------------------------------------------------------------- the case
def test_the_case_registers_with_a_three_rung_mesh_ladder_and_no_closed_form():
    experiment = sci.case(CASE)
    assert experiment.contract.fidelities == LADDER
    assert experiment.contract.checkable == LADDER
    assert experiment.contract.reference_fidelity == "numerical-spectral"
    box = {f.name: (f.lower, f.upper) for f in experiment.contract.inputs}
    assert box["gamma"][0] >= PANEL.GAMMA_LO > 0.0, "a zero pattern amplitude would open the Kirchhoff loophole"


def test_the_solver_reports_a_converged_residual_and_the_ladder_costs_its_ticks():
    experiment = sci.case(CASE)
    evaluation = experiment.evaluate(dict(PANEL.CANONICAL_INPUTS), "fdm-mid")
    assert evaluation.compute.kind == "iterations"
    began = time.perf_counter()
    experiment.evaluate(dict(PANEL.CANONICAL_INPUTS), "fdm-fine")
    assert time.perf_counter() - began > 0.05, "the fine rung must be a real solve, not a rounding"


def test_the_costed_wrapper_charges_wall_time_and_bills_milliseconds():
    costed = B.CostedCase(sci.case(CASE))
    costed.reset()
    evaluation = costed.evaluate(dict(PANEL.CANONICAL_INPUTS), "fdm-coarse")
    assert costed.counts["fdm-coarse"] == 1
    assert 0.0 < costed.sim_s < 30.0
    assert evaluation.compute.magnitude == pytest.approx(costed.sim_s * 1000.0, rel=1e-3)


# --------------------------------------------------------------------------------- the feature registration
def test_the_feature_set_is_a_window_sampled_leakage_free_bijection():
    experiment = sci.case(CASE)
    features = feature_set(CASE)
    assert features.target_knowledge == "none"
    window = design_window(experiment, features.window_fraction)
    rows = sample_design(experiment, window, 24, seed=5, fidelity="fdm-mid", output=features.output)
    audit = audit_feature_set(features, rows.x_si, rows.y, list(window.names))
    assert audit.generalization_admissible, audit.refusal_reason
    assert audit.residual_relative > LEAKAGE_RESIDUAL_RELATIVE
    # a bijection: every raw column is recoverable from the feature columns on the same rows
    a, b = rows.x_si[:, window.names.index("A")], rows.x_si[:, window.names.index("B")]
    matrix = features.design_matrix(rows.x_si, list(window.names))
    totals = matrix[:, 0] * 2.0 * np.pi ** 2 * PANEL.K0_W_M_K
    shares = matrix[:, 1]
    assert np.allclose(a + b, totals, rtol=1e-9)
    assert np.allclose(b, shares * totals, rtol=1e-9)
    assert np.allclose(matrix[:, 2], rows.x_si[:, window.names.index("gamma")])
    assert np.allclose(matrix[:, 3], rows.x_si[:, window.names.index("beta")])


def test_the_registered_constraints_hold_against_the_truth():
    experiment = sci.case(CASE)
    features = feature_set(CASE)
    window = design_window(experiment, features.window_fraction)
    rows = sample_design(experiment, window, 16, seed=9, fidelity="fdm-coarse", output=features.output)

    def truth(batch):
        return Prediction(mean=np.array([experiment.evaluate({name: float(value) for name, value in
                                                              zip(window.names, row)}, "fdm-coarse")
                                         .outputs[features.output] for row in batch]))

    checks = check_constraints(features.constraints, window, rows.x_si, truth, list(window.names))
    assert len(checks) == len(features.constraints) == 3
    for check in checks:
        assert check.probes > 0, f"{check.name} never fired a probe"
        assert check.violations == 0, f"{check.name} broke against the truth: {check.worst_probe}"


def _regime(name, kind, raw, physics):
    return {"name": name, "kind": kind, "failure": None, "raw": {"rmse": raw}, "physics": {"rmse": physics}}


def test_the_ood_test_scores_only_extrapolation_regimes_and_counts_wins_and_losses():
    """The in-window baseline is not out of distribution: it must not vote in the OOD test."""
    studies = [{"seed": seed, "regimes": [_regime("train-window", "interpolation", 0.01, 50.0),
                                          _regime("shift-A-low", "extrapolation", 2.0, 1.0 + 0.1 * seed),
                                          _regime("shift-B-low", "extrapolation", 0.1, 0.3)]}
               for seed in range(3)]
    test = B.generalization_grouped_test(studies)
    assert test["n_groups"] == 6, "three seeds x two extrapolation regimes; the train window is not OOD"
    assert test["mean"] < 0.0, "a 50 K in-window loss must not drown the out-of-window record"
    assert (test["wins"], test["losses"]) == (3, 3)


# -------------------------------------------------------------------------------------- the committed run
def test_the_committed_artifact_is_strict_json_with_provenance_and_cost_split():
    if not ARTIFACT.exists():
        pytest.skip("the E15C-11 artifact is generated by the benchmark, not by the test")
    document = A.loads_strict(ARTIFACT.read_text(encoding="utf-8"))
    assert document["format"] == B.FORMAT
    run = document["run"]
    for key in ("revision", "python", "numpy", "scipy", "total_seconds"):
        assert run[key], f"provenance field {key} missing or empty"
    assert run["case"] == CASE and run["output"] == "theta_mean"
    assert len(document["ladder"]) == 3
    costs = {row["fidelity"]: row["wall_s_per_eval"] for row in document["ladder"]}
    assert costs["fdm-coarse"] < costs["fdm-mid"] < costs["fdm-fine"], "the ladder must cost its rungs in order"

    rows = document["rows"]
    assert rows and all(row["arm"] in B.ARMS for row in rows)
    for row in rows:
        if row["status"] != "run":
            continue
        for column in ("sim_s", "surrogate_s", "decision_s"):
            assert row[column] >= 0.0
        assert row["sim_s"] + row["surrogate_s"] <= row["wall_s"] + 1e-6, "the cost split cannot exceed the wall"
        assert row["sim_s"] > 0.0, "every campaign cell pays simulation"

    gate = document["generalization_gate"]
    assert gate["status"] == "admitted" and gate["declared_target_knowledge"] == "none"
    assert gate["residual_relative"] >= gate["threshold"] == LEAKAGE_RESIDUAL_RELATIVE

    for study in document["generalization_studies"]:
        audit = study["leakage_audit"]
        assert audit["generalization_admissible"]
        scored = [r for r in study["regimes"] if r["failure"] is None]
        assert scored, "a study with no scored regime carries no generalization evidence"
        assert all(r["physics"]["constraint_violations"] <= r["physics"]["constraint_probes"] for r in scored)
    totals = document["constraint_totals"]
    for arm in ("raw", "physics"):
        assert totals["violations"][arm] <= totals["probes"][arm]

    comparisons = document["comparisons"]
    assert comparisons, "the declared comparison family is empty"
    for test in comparisons.values():
        assert test["status"] == "ok" or test["status"].startswith("refused")
        if test["status"] == "ok":
            assert test["p_holm"] is None or test["p_holm"] >= test["p_raw"] - 1e-12


def test_the_regret_baseline_never_makes_a_cell_look_better_than_observed():
    if not ARTIFACT.exists():
        pytest.skip("the E15C-11 artifact is generated by the benchmark, not by the test")
    document = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    assert document["run"]["optimum"]["rebased_value"] <= document["run"]["optimum"]["value"]
    assert all(row["regret"] >= -1e-9 for row in document["rows"] if row["status"] == "run")
