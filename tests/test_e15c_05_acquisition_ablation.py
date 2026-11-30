"""The E15C-05 acquisition ablation harness: arm specs, schedules, reproduction, statistics, driver.

What is checked here is what the harness claims: that an arm spec reaches the
solver as the knob it names, that the budget-only stop really only removes the two
early-stop criteria, that the reproduction control reproduces, that a verdict
needs both significance and magnitude, and that the driver's document and report
say the same thing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

import orbitopt.science as sci  # noqa: E402
from orbitopt.science.acquisition import ACQUISITIONS  # noqa: E402
from orbitopt.science.physics_features import feature_set  # noqa: E402
from orbitopt.science.surrogates import measure_ladder  # noqa: E402

import bench_e15c_05_acquisition_ablation as C  # noqa: E402


# --------------------------------------------------------------------------------------------- the arms
def test_every_arm_moves_one_factor_and_names_a_supported_objective():
    proto = C.load_protocol()
    horizon = 6
    for spec in C.ARMS:
        assert spec["kind"] in {"doe", "bo", "campaign"}
        assert spec["factor"]
        if spec["kind"] != "campaign":
            continue
        options = C._campaign_options(spec, proto, horizon)
        assert options["objective"] in ACQUISITIONS
        assert isinstance(options["objective_credit"], bool)
        weight = options["info_weight"]
        assert callable(weight) or isinstance(weight, float)
        assert callable(options.get("beta", 1.0)) or isinstance(options.get("beta", 1.0), float)
        expected = feature_set(C.CASE) if spec.get("featurizer") else None
        assert options["featurizer"] is expected or (expected is not None
                                                     and options["featurizer"].feature_names
                                                     == expected.feature_names)
    assert sum(1 for s in C.ARMS if s["name"] == C.BASELINE) == 1
    assert set(C.REPRODUCED) <= {s["name"] for s in C.ARMS}


def test_the_budget_only_stop_keeps_the_protocol_and_disables_the_other_two_criteria():
    proto = C.load_protocol()["shared_controls"]["stop_policy"]
    assert C.BUDGET_ONLY_STOP.tolerance == proto["tolerance"]
    assert C.BUDGET_ONLY_STOP.max_steps == proto["max_steps"]
    assert C.BUDGET_ONLY_STOP.patience > proto["patience"]
    assert C.BUDGET_ONLY_STOP.uncertainty_threshold < proto["uncertainty_threshold"]


def test_the_annealed_schedules_start_exploring_and_end_committing():
    horizon = 26
    beta = C._beta_schedule(horizon)
    assert beta(1) == pytest.approx(C.BETA_HIGH)
    assert beta(horizon) == pytest.approx(C.BETA_LOW)
    assert beta(horizon + 5) == pytest.approx(C.BETA_LOW)
    assert [beta(step) for step in range(1, horizon + 1)] == sorted(
        (beta(step) for step in range(1, horizon + 1)), reverse=True)
    weight = C._weight_schedule(horizon, 1.0)
    assert weight(1) == pytest.approx(1.0)
    assert weight(horizon) == pytest.approx(0.0)
    assert weight(1) > weight(horizon // 2) > weight(horizon)


# ----------------------------------------------------------------------------------------- the arm's knobs
def test_a_scheduled_beta_and_weight_reach_the_solver_as_callables():
    proto = C.load_protocol()
    anneal = C._campaign_options(next(a for a in C.ARMS if a["name"] == "ucb-anneal"), proto, 20)
    assert callable(anneal["beta"]) and anneal["beta"](1) == pytest.approx(C.BETA_HIGH)
    hybrid = C._campaign_options(next(a for a in C.ARMS if a["name"] == "hyb-anneal"), proto, 20)
    assert callable(hybrid["info_weight"]) and hybrid["info_weight"](20) == pytest.approx(0.0)
    plain = C._campaign_options(next(a for a in C.ARMS if a["name"] == "kg-raw"), proto, 20)
    assert plain["objective"] == "kg" and plain["info_weight"] == 0.0 and plain["objective_credit"] is True


def test_the_information_arms_switch_objective_credit_off_and_keep_the_weight():
    proto = C.load_protocol()
    for name in ("al", "al-physics"):
        options = C._campaign_options(next(a for a in C.ARMS if a["name"] == name), proto, 26)
        assert options["objective_credit"] is False
        assert options["info_weight"] == pytest.approx(proto["shared_controls"]["info_weight"])


# ------------------------------------------------------------------------------------- reproduction cell
@pytest.mark.parametrize("arm", ["al", "al-physics"])
def test_an_e15_10_arm_re_run_here_matches_the_frozen_campaign(arm):
    proto = C.load_protocol()
    case = sci.case(C.CASE)
    costs = {rung.fidelity: float(rung.compute_per_eval) for rung in
             measure_ladder(case, case.contract.fidelities, repeats=2)}
    row = C.run_cell((arm, 10, 3, proto, costs, C._truth(C.OPTIMUM_INPUTS)))
    assert row["status"] == "run", row.get("stop_reason")
    frozen = {(str(r["arm"]), int(r["budget"]), int(r["seed"])): r
              for r in json.loads(C.FROZEN_CAMPAIGN.read_text())["rows"] if r["status"] == "run"}
    old = frozen[(arm, 10, 3)]
    assert row["real_evaluations"] == int(old["real_evaluations"])
    assert row["regret"] == pytest.approx(float(old["regret"]), abs=1e-12)


# ------------------------------------------------------------------------------------------------ verdicts
def test_a_verdict_needs_significance_and_magnitude_together():
    margin = 0.05
    assert C._verdict(0.4, 0.4, 0.008, 0.05, margin) == "improves"
    assert C._verdict(-0.4, -0.4, 0.008, 0.05, margin) == "worse"
    assert C._verdict(0.001, 0.001, 0.008, 0.05, margin) == "equivalent"
    assert C._verdict(0.001, 0.001, 0.6, 0.05, margin) == "matches"
    assert C._verdict(0.4, 0.4, 0.6, 0.05, margin) == "drifts"


def test_holm_is_monotone_and_never_below_the_raw_p():
    raw = {"a": 0.001, "b": 0.02, "c": 0.03, "d": 0.5}
    adjusted = C._holm(raw)
    assert adjusted["a"] == pytest.approx(0.004)
    assert adjusted["a"] <= adjusted["b"] <= adjusted["c"] <= adjusted["d"]
    assert all(adjusted[k] >= raw[k] for k in raw) and all(adjusted[k] <= 1.0 for k in raw)


def _rows(arm: str, budget: int, regrets: list[float], evals: list[float]) -> list[dict]:
    return [{"arm": arm, "budget": budget, "seed": seed, "regret": regret, "real_evaluations": value,
             "hit": regret <= 0.5, "status": "run"} for seed, (regret, value) in enumerate(zip(regrets, evals))]


def test_compare_calls_a_steadily_better_arm_better_and_a_same_arm_a_match():
    proto = C.load_protocol()
    seeds = list(range(8))
    baseline = _rows(C.BASELINE, 10, [1.0 + 0.1 * s for s in seeds], [10.0] * 8)
    better = _rows("kg-raw", 10, [0.8 + 0.1 * s for s in seeds], [10.0] * 8)
    same = _rows("ei-raw", 10, [1.0 + 0.1 * s for s in seeds], [10.0] * 8)
    verdicts = {t["arm"]: t for t in C.compare(baseline + better + same, proto)["tests"] if t["metric"] == "regret"}
    assert verdicts["kg-raw"]["verdict"] == "improves"
    assert verdicts["kg-raw"]["mean_diff"] == pytest.approx(0.2)
    assert verdicts["kg-raw"]["p_holm"] < proto["statistics"]["alpha"]
    assert verdicts["ei-raw"]["verdict"] == "matches"
    assert verdicts["ei-raw"]["p_holm"] == pytest.approx(1.0)


def test_an_arm_that_buys_more_evaluations_loses_the_evaluation_test():
    proto = C.load_protocol()
    seeds = list(range(8))
    baseline = _rows(C.BASELINE, 15, [1.0 + 0.1 * s for s in seeds], [12.0] * 8)
    spendier = _rows("hyb-const", 15, [1.0 + 0.1 * s for s in seeds], [15.0] * 8)
    tests = {t["metric"]: t for t in C.compare(baseline + spendier, proto)["tests"] if t["arm"] == "hyb-const"}
    assert tests["real_evaluations"]["mean_diff"] == pytest.approx(-3.0)
    assert tests["regret"]["verdict"] == "matches"


# ------------------------------------------------------------------------------------------------- driver
def test_cross_check_names_the_arms_whose_cells_a_second_machine_moved():
    def artifact(regrets):
        return {"rows": [{"arm": arm, "budget": 10, "seed": 0, "regret": regret, "status": "run"}
                        for arm, regret in regrets.items()]}

    here = artifact({"al": 1.0, "al-physics": 2.0, "pure-bo": 0.5})
    other = artifact({"al": 1.0, "al-physics": 2.5, "pure-bo": 0.5})
    out = C.cross_check(here["rows"], other)
    assert out["cells"] == 3 and out["moved"] == 1
    assert out["by_arm"]["al-physics"]["moved"] == 1 and out["by_arm"]["al"]["moved"] == 0
    assert out["max_abs_regret_gap_K"] == pytest.approx(0.5)


def test_the_driver_writes_a_document_whose_report_agrees_with_it(monkeypatch, tmp_path):
    out = tmp_path / "ablation.json"
    argv = ["bench", "-o", str(out), "--seeds", "0", "--budgets", "10", "--arms", "fixed-doe,pure-bo",
            "--skip-diagnostics"]
    monkeypatch.setattr(sys, "argv", argv)
    assert C.main() == 0
    document = json.loads(out.read_text())
    assert document["format"] == "e15c-05-acquisition-ablation/1"
    assert [row["arm"] for row in document["rows"]] == ["fixed-doe", "pure-bo"]
    assert document["budgets"] == [10] and document["seeds"] == [0]
    assert "restricted to budgets" in " ".join(document["deviations"])
    assert document["diagnostics"] == [] and document["cross_check"] is None
    assert document["reproduction"]["cells"] == 2 and document["reproduction"]["mismatches"] == []
    markdown = out.with_suffix(".md").read_text()
    assert "`fixed-doe`" in markdown and "`pure-bo`" in markdown
    assert "frozen protocol" in markdown and "Paired tests against Pure BO" in markdown

    monkeypatch.setattr(sys, "argv", ["bench", "-o", str(out), "--report-only"])
    assert C.main() == 0
    assert out.with_suffix(".md").read_text() == markdown
