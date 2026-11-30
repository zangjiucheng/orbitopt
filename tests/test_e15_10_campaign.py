"""E15-10 campaign: frozen protocol integrity, the LLM ablation's plumbing, the pre-registered statistics.

The scientific verdict comes from the benchmark script; these tests pin the
instruments it depends on: the protocol stays frozen and digestible, the
stall-proposer converts and clamps unit-cube answers into the window's SI box
and fails into the campaign's failure accounting rather than crashing science,
the shadow-run estimate prices exactly what the ledger would reserve, and the
E14C-08 v4 helpers (exact Wilcoxon, Holm, Clopper-Pearson) behave on known data.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

import e14_llm as L  # noqa: E402
import e15_10_llm as E  # noqa: E402
from orbitopt.agent.providers import MockProvider, StructuredOutputError  # noqa: E402
from orbitopt.science.cases import heat_phase  # noqa: E402
from orbitopt.science.physics_features import IDENTITY_RESPONSE, feature_set  # noqa: E402
from orbitopt.science.surrogates import design_window  # noqa: E402

import bench_e15_10_campaign as C  # noqa: E402

STATE = {
    "step": 3, "incumbent": 331.5, "stalled": 2, "posterior_std_max": 0.3, "data_scale": 4.0,
    "budget": 41040.0, "spent": 12312.0, "level_cost": {"fdm-fine": 4104.0},
    "model_id": "e15.heat-1d-phase", "output": "T_mid",
    "window": {"names": ["k", "q0", "a", "phi"], "lower_si": [7.5, 750.0, 0.375, -0.185],
               "upper_si": [12.5, 1250.0, 0.625, 1.385], "unit": ["W/(m*K)", "W/m^3", "1", "rad"]},
    "observations": [{"inputs": [10.0, 1000.0, 0.5, 0.6], "value": 331.9, "fidelity": "fdm-fine"}],
}


# ----------------------------------------------------------------------------------------------- protocol
def test_protocol_is_frozen_and_digestible():
    proto = C.load_protocol()
    assert proto["status"] == "frozen"
    assert proto["digest"].startswith("sha256:")
    assert proto["statistics"]["protocol"].startswith("e14c-08")
    assert proto["shared_controls"]["budgets_top_rung_equivalents"] == [10, 15, 30]
    assert proto["shared_controls"]["seeds"] == list(range(10))
    assert set(proto["arms"]) == {"fixed-doe", "pure-bo", "mf-bo", "al", "llm-al", "al-physics"}


def test_protocol_digest_is_canonical():
    proto = C.load_protocol()
    bare = {k: v for k, v in json.loads(C.PROTOCOL_PATH.read_text()).items()}
    recomputed = json.dumps(bare, sort_keys=True, separators=(",", ":"))
    import hashlib
    assert proto["digest"] == "sha256:" + hashlib.sha256(recomputed.encode()).hexdigest()[:16]


def test_analytic_optimum_and_case_line_up():
    optimum = C._truth(C.OPTIMUM_INPUTS)
    assert 300.0 < optimum < 360.0
    worse = C._truth({**C.OPTIMUM_INPUTS, "q0": 800.0})
    assert worse > optimum


# ------------------------------------------------------------------------------------------- the proposer
def test_proposer_maps_unit_cube_into_the_si_window():
    proposer = E.StallProposer(MockProvider(['{"points": [[0.5, 0.5, 0.5, 0.5]], "rationale": "mid"}']))
    rows = proposer(STATE)[0]
    assert rows == pytest.approx({"k": 10.0, "q0": 1000.0, "a": 0.5, "phi": 0.6})


def test_proposer_clamps_out_of_range_values_into_the_window():
    proposer = E.StallProposer(MockProvider(['{"points": [[1.4, -0.2, 0.5, 0.5]], "rationale": "clamped"}']))
    row = proposer(STATE)[0]
    assert row["k"] == 12.5 and row["q0"] == 750.0


def test_proposer_schema_shape_checks_point_length():
    with pytest.raises(StructuredOutputError):  # one bad reply, one repair retry, still bad
        E.StallProposer(MockProvider(['{"points": [[0.5, 0.5]], "rationale": "wrong width"}',
                                      '{"points": [[0.5, 0.5]], "rationale": "still wrong"}'])).__call__(STATE)


def test_record_hook_collects_states_and_proposes_nothing():
    collected = []
    hook = E.record_hook(collected)
    assert hook(STATE) == []
    assert collected == [STATE]
    assert E.estimate_states([])["calls"] == 0


def test_estimate_prices_the_ledgers_reservation_rule():
    one, two = E.estimate_states([STATE]), E.estimate_states([STATE, STATE])
    assert two["calls"] == 2 and one["calls"] == 1
    assert abs(two["usd_reserved_total"] - 2 * one["usd_reserved_total"]) < 1e-9
    request = E.request_for(STATE)
    body = len(json.dumps(request.to_dict()))
    price = L.PRICES_USD_PER_MTOK["deepseek-flash"]
    expected = (body / L.CHARS_PER_TOKEN_FLOOR * price["cache_miss"] + E.MAX_TOKENS * price["output"]) / 1e6
    assert one["usd_reserved_total"] == pytest.approx(expected)


def test_bigger_state_prices_higher():
    fat = copy.deepcopy(STATE)
    fat["observations"] = [{"inputs": o["inputs"], "value": o["value"], "fidelity": "fdm-fine"}
                           for _ in range(12) for o in STATE["observations"]]
    assert E.estimate_states([fat])["usd_reserved_total"] > E.estimate_states([STATE])["usd_reserved_total"]


def test_prompt_names_the_case_and_the_budget():
    prompt = E.user_prompt(STATE)
    assert "e15.heat-1d-phase" in prompt and "fdm-fine" in prompt
    assert "12312" in prompt and "41040" in prompt


# ------------------------------------------------------------------------------------------ the features
def test_physics_feature_set_is_registered_and_decomposes_the_truth():
    feats = feature_set("e15.heat-1d-phase")
    assert feats.response == IDENTITY_RESPONSE
    probe = np.array([[10.0, 1000.0, 0.5, 0.6]])
    matrix = feats.design_matrix(probe, ["k", "q0", "a", "phi"])
    truth = heat_phase.analytic(dict(zip(["k", "q0", "a", "phi"], probe[0])))["T_mid"]
    assert matrix.shape == (1, 2)  # the two columns: uniform parabola + phase modulation
    assert matrix.sum() == pytest.approx(truth, abs=6e-13)  # their sum IS the reference, to IR noise


# ------------------------------------------------------------------------------------------ statistics
def test_wilcoxon_needs_six_nonzero_differences():
    assert C._wilcoxon([1.0, 1.0, 1.0, 1.0, 1.0]) == 1.0  # n_nonzero < 6: never imputed
    assert C._wilcoxon([1.0] * 6 + [0.0, 0.0]) < 0.05  # all positive: rejects
    assert C._wilcoxon([-1.0] * 8) > 0.99  # all negative: one-sided, no rejection
    assert C._wilcoxon([]) == 1.0


def test_holm_is_monotone_and_bounded():
    adjusted = C._holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adjusted["a"] <= adjusted["b"] and adjusted["a"] <= adjusted["c"]
    assert all(0.0 <= p <= 1.0 for p in adjusted.values())
    assert adjusted["a"] == pytest.approx(0.03)


def test_clopper_pearson_endpoints_and_coverage():
    lo, hi = C._clopper_pearson(0, 10)
    assert lo == 0.0 and 0.0 < hi < 1.0
    lo, hi = C._clopper_pearson(10, 10)
    assert lo > 0.0 and hi == 1.0
    lo, hi = C._clopper_pearson(5, 10)
    assert lo < 0.5 < hi


def test_bootstrap_ci_contains_the_median_and_uses_the_frozen_seed():
    diffs = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    lo, hi = C._bootstrap_median_ci(diffs)
    again = C._bootstrap_median_ci(diffs)
    assert (lo, hi) == again  # the protocol's resample seed 1410 makes it deterministic
    assert lo <= np.median(diffs) <= hi


# ------------------------------------------------------------------------- summaries and the comparison
def _row(arm, budget, seed, evals, regret, status="run", estimate=None):
    row = {"arm": arm, "budget": budget, "seed": seed, "real_evaluations": evals, "regret": regret,
           "hit": regret <= 0.5, "flops_spent": evals * 4104.0, "wall_s": 1.0, "llm_calls": 0,
           "llm_cost_usd": None, "status": status, "stop_reason": "test"}
    if estimate is not None:
        row.update({"estimate_calls": estimate, "estimate_usd_reserved": estimate * 0.001})
    return row


def test_summarise_reports_not_run_arms_as_untested_but_priced():
    rows = [_row("llm-al", 10, s, 8, 0.4, status="not_run", estimate=2) for s in range(10)]
    summary = C.summarise(rows)["llm-al"]
    assert summary["n"] == 10 and summary["n_run"] == 0
    assert summary["completion_rate"] is None and summary["penalized_mean_regret"] is None
    assert summary["hit_rate"] is None and summary["mean_regret"] is None
    assert summary["llm_cost_usd_reserved_estimate"] == pytest.approx(0.02)
    assert summary["llm_calls_estimate"] == 20


def _failed_row(arm, budget, seed, status="fit_failed"):
    """The shape `run_cell` records for a cell that never reached a recommendation."""
    row = _row(arm, budget, seed, 0, 0.0, status=status)
    row.update({"real_evaluations": None, "regret": None, "hit": False, "flops_spent": None, "fit_recoveries": 0,
                "stop_reason": "SurrogateFitError: test"})
    return row


def test_summarise_reports_completion_beside_the_regret_it_is_conditional_on():
    """The E15C-04 rule: an arm that loses its hardest cells may not look better for having lost them."""
    regrets = [0.1, 0.2, 0.3, 0.4, 3.0]
    rows = [_row("al", 10, s, 8, regrets[s]) for s in range(5)]
    rows += [_row("al-physics", 10, s, 8, regrets[s]) for s in range(4)] + [_failed_row("al-physics", 10, 4)]
    summary = C.summarise(rows)
    clean, dented = summary["al"], summary["al-physics"]
    assert clean["completion_rate"] == 1.0 and clean["n_attempted"] == 5
    assert dented["n_attempted"] == 5 and dented["completion_rate"] == pytest.approx(0.8)
    assert dented["mean_regret"] == pytest.approx(0.25)  # conditional on completing: the lost cell is not averaged in
    assert dented["penalized_mean_regret"] == pytest.approx(0.8)  # (0.1+0.2+0.3+0.4 + 3.0 penalty) / 5 attempted
    assert dented["mean_regret"] < clean["mean_regret"]  # the conditional mean alone flatters the arm that lost a cell
    assert dented["penalized_mean_regret"] > dented["mean_regret"]  # charging the loss moves it the other way
    assert clean["penalized_mean_regret"] == clean["mean_regret"]  # an arm that lost nothing is charged nothing
    assert dented["worst_case_regret"] == pytest.approx(3.0) == dented["regret_penalty_used"]
    assert dented["hit_rate_attempted"] == pytest.approx(4 / 5) and dented["hit_rate"] == pytest.approx(1.0)


def test_summarise_counts_the_fits_the_recovery_had_to_substitute():
    rows = [_row("al", 10, s, 8, 0.4) for s in range(3)]
    rows[0]["fit_recoveries"] = 2
    rows[1]["fit_recoveries"] = 1
    assert C.summarise(rows)["al"]["fit_recoveries"] == 3


def test_a_refused_surrogate_fit_is_recorded_as_its_own_cell_status(monkeypatch):
    """A surrogate that refused is a different fact from a crash, and neither kills the campaign."""
    from orbitopt.science.errors import SurrogateFitError

    def refuse(*_args, **_kwargs):
        raise SurrogateFitError("no restart reached a finite marginal likelihood on 12 points")

    monkeypatch.setattr(C, "_run_cell", refuse)
    row = C.run_cell("al-physics", 15, 8, {}, {}, None, 0.0)
    assert row["status"] == "fit_failed" and row["regret"] is None and row["real_evaluations"] is None
    assert "SurrogateFitError" in row["stop_reason"]
    assert C.summarise([row])["al-physics"]["completion_rate"] == 0.0

    def crash(*_args, **_kwargs):
        raise ZeroDivisionError("something this campaign does not model")

    monkeypatch.setattr(C, "_run_cell", crash)
    assert C.run_cell("al", 15, 8, {}, {}, None, 0.0)["status"] == "cell_error"


def test_compare_discloses_the_pairs_it_had_to_drop():
    proto = C.load_protocol()
    rows = [_row("al", 10, s, 10, 0.4) for s in range(5)]
    rows += [_row("llm-al", 10, s, 6, 0.4) for s in range(4)] + [_failed_row("llm-al", 10, 4)]
    tests = {(t["comparison"], t["metric"]): t for t in C.compare(rows, proto)["tests"]}
    t = tests[("llm-al vs al", "regret")]
    assert t["n"] == 4 and t["pairs_dropped"] == 1  # the paired tests stay paired, and say what they lost


def test_compare_drops_the_llm_row_when_the_gate_is_closed():
    proto = C.load_protocol()
    rows = [_row("al", 10, s, 8, 0.4) for s in range(5)]
    rows += [_row("llm-al", 10, s, 6, 0.4, status="not_run", estimate=2) for s in range(5)]
    tests = C.compare(rows + [_row("pure-bo", 10, s, 10, 1.0) for s in range(5)]
                      + [_row("fixed-doe", 10, s, 10, 2.0) for s in range(5)], proto)["tests"]
    for test in tests:
        if test["comparison"] == "llm-al vs al":
            assert test["n"] == 0 and not test["reject"]


def test_compare_credits_fewer_evaluations_only_at_matched_regret():
    proto = C.load_protocol()
    rows = [_row("al", 10, s, 10, 0.5) for s in range(8)]
    rows += [_row("llm-al", 10, s, 6, 1.5) for s in range(8)]  # fewer sims but WORSE regret
    rows += [_row("pure-bo", 10, s, 10, 1.0) for s in range(8)] + [_row("fixed-doe", 10, s, 10, 2.0)
                                                                   for s in range(8)]
    tests = {(t["comparison"], t["budget"], t["metric"]): t for t in C.compare(rows, proto)["tests"]}
    t = tests[("llm-al vs al", 10, "real_evaluations")]
    assert t["median_diff"] < 0 and not t["reject"]  # worse-regret savings count against, never for
    rows_good = [_row("al", 10, s, 10, 0.9) for s in range(8)] + [_row("llm-al", 10, s, 6, 0.5) for s in range(8)]
    tests = C.compare(rows_good + rows[16:], proto)["tests"]
    t = {(t["comparison"], t["metric"]): t for t in tests}[("llm-al vs al", "real_evaluations")]
    assert t["median_diff"] == 4 and t["reject"]


def test_verdict_says_not_tested_while_the_gate_is_closed():
    proto = C.load_protocol()
    rows = [_row("llm-al", 10, s, 6, 0.4, status="not_run", estimate=2) for s in range(10)]
    rows += [_row("al", 10, s, 10, 0.4) for s in range(10)]
    doc = {"protocol": proto, "budgets": [10], "statistics": C.compare(rows, proto), "rows": rows}
    assert "not tested" in C.verdict(doc)


def test_verdict_reads_the_llm_al_vs_al_row_among_all_comparisons():
    proto = C.load_protocol()
    rows = [_row("al", 10, s, 10, 0.9) for s in range(8)] + [_row("llm-al", 10, s, 6, 0.5) for s in range(8)]
    rows += [_row("pure-bo", 10, s, 10, 1.0) for s in range(8)] + [_row("fixed-doe", 10, s, 10, 2.0)
                                                                   for s in range(8)]
    doc = {"protocol": proto, "budgets": [10], "statistics": C.compare(rows, proto), "rows": rows}
    text = C.verdict(doc)
    assert "**H1 supported**" in text  # pure-bo vs fixed-doe ties on real evaluations; that row must not answer
    assert ". Per the pre-registered" in text


# ---------------------------------------------------------------------------- one real cell, both shapes
def test_fixed_doe_cell_spends_exactly_the_budget():
    import orbitopt.science as sci
    case = sci.case("e15.heat-1d-phase")
    proto = C.load_protocol()
    window = design_window(case, proto["case"]["window_fraction"])
    costs = {"fdm-coarse": 136.0, "fdm-mid": 520.0, "fdm-fine": 4104.0}
    optimum = C._truth(C.OPTIMUM_INPUTS)
    row = C.run_cell("fixed-doe", 6, 0, proto, costs, window, optimum)
    assert row["real_evaluations"] == 6 and row["status"] == "run"
    assert row["regret"] >= 0.0  # top-rung observations can never beat the analytic optimum
    assert row["flops_spent"] == pytest.approx(6 * 4104.0, rel=0.02)


# ------------------------------------------------------------------ crash tolerance (found on the first real run)
def test_a_crashing_cell_is_a_recorded_result_not_a_dead_campaign(monkeypatch):
    import orbitopt.science as sci
    case = sci.case("e15.heat-1d-phase")
    proto = C.load_protocol()
    window = design_window(case, proto["case"]["window_fraction"])
    costs = {"fdm-coarse": 136.0, "fdm-mid": 520.0, "fdm-fine": 4104.0}
    optimum = C._truth(C.OPTIMUM_INPUTS)
    monkeypatch.setattr(C, "_run_cell", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    row = C.run_cell("al-physics", 15, 8, proto, costs, window, optimum)
    assert row["status"] == "cell_error" and "boom" in row["stop_reason"]
    assert row["regret"] is None and row["real_evaluations"] is None


def test_the_cost_ceiling_hard_stop_still_propagates_through_the_guard(monkeypatch):
    monkeypatch.setattr(C, "_run_cell", lambda *a, **k: (_ for _ in ()).throw(L.CampaignHardStop("ceiling")))
    with pytest.raises(L.CampaignHardStop):
        C.run_cell("al", 10, 0, {}, {}, None, 0.0)
