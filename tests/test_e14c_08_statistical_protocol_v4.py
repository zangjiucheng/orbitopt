"""E14C-08: statistical protocol v4 — known-answer unit tests, freeze integrity, and the no-splicing rule.

Expected values are computed by hand (Kaplan-Meier products, Mantel-Cox sums, exact sign-flip enumerations,
profile counts), not by the code under test. The freeze file is checked against the module digest, the document
must quote the same digest, and the retrospective artifacts must exist and be labelled post hoc.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "benchmarks"))

import e14_stats_v4 as S  # noqa: E402
import e14_common as C  # noqa: E402

M = C.M


def _row(arm, inst, seed, success, cost=10.0, budget=100.0):
    return {"arm_id": arm, "instance_id": inst, "family": C.P.by_id(inst).family, "group": "", "seed": seed,
            "success": success, "evaluations": cost if success else budget, "budget_evaluations": budget,
            "wall_clock_s": cost if success else budget, "wall_budget_s": budget}


# ---------------------------------------------------------------------------------------- Kaplan-Meier, by hand
def test_km_curve_hand_computed():
    obs = [(1.0, True), (2.0, True), (3.0, False), (4.0, True)]
    # at-risk 4, event: 3/4; at-risk 3, event: 1/2; censor at 3 changes nothing; at t=4 only one subject remains
    # at risk and it fails -> 0.
    curve = S.km_curve(obs)
    assert [t for t, _ in curve] == [1.0, 2.0, 4.0]
    assert [s for _, s in curve] == pytest.approx([0.75, 0.5, 0.0])
    assert S.km_median(curve) == 2.0                      # first t with S <= 0.5
    assert S.km_at(curve, 0.5) == pytest.approx(0.0)
    assert S.km_at(curve, 3.0) == pytest.approx(0.5)      # survival 0.5 from t=2 through t=4
    assert S.km_at(curve, 4.0) == pytest.approx(1.0)


def test_km_ties_events_before_censorings_and_all_censored():
    curve = S.km_curve([(1.0, True), (2.0, False), (2.0, True), (4.0, True)])
    # S(1) = 3/4; at t=2 the risk set is {2, 2, 4} = 3 with one event -> 0.5; at t=4 the last fails -> 0.
    assert [t for t, _ in curve] == [1.0, 2.0, 4.0]
    assert [s for _, s in curve] == pytest.approx([0.75, 0.5, 0.0])
    assert S.km_curve([(1.0, False), (2.0, False)]) == []
    assert S.km_median([]) is None


# ---------------------------------------------------------------------------------- Mantel-Cox, by hand
def test_logrank_contrib_hand_computed():
    # treatment: events at 1 and 2; control: right-censored at 1 and 2 (never solved within budget).
    oe, var = S.logrank_contrib([1.0, 2.0], [True, True], [1.0, 2.0], [False, False])
    # t=1: n1=2, n2=2, n=4, d=1 -> E=1/2, O-E=1/2, V=1*(1/2)(1/2)(4-1)/(4-1)=1/4
    # t=2: n1=1, n2=1 (the subject censored at 1 left the risk set), n=2, d=1 -> O-E=1/2, V=1/4
    assert oe == pytest.approx(1.0)
    assert var == pytest.approx(0.5)  # chi-squared would be 2.0, p ~ 0.157


def test_logrank_contrib_no_events_is_zero():
    assert S.logrank_contrib([1.0], [False], [1.0], [False]) == (0.0, 0.0)


# --------------------------------------------------------------------------- sign-flip permutation, by hand
def test_signflip_exact_small_cases():
    assert S.signflip_p([0.0, 0.0]) == 1.0                       # nothing informative
    assert S.signflip_p([1.0, -1.0], resamples=2000) == pytest.approx(1.0)  # observed |sum| = 0
    # values (2, 2): outcomes |+-|=0, |++|=|+-|=4 -> exact p = 1/2; MC must sit near it
    p = S.signflip_p([2.0, 2.0], resamples=200_000, seed=S.SEED)
    assert 0.45 < p < 0.55
    assert S.signflip_p([2.0, 2.0], resamples=1000, seed=1) == S.signflip_p([2.0, 2.0], resamples=1000, seed=1)


# --------------------------------------------------------------------------------------------------- profiles
def _profile_rows():
    # arm A solves both cells (costs 4 and 16); B solves only the first (cost 8); budgets are 20.
    return [_row("A", "rosenbrock-d5", 0, True, 4, 20), _row("B", "rosenbrock-d5", 0, True, 8, 20),
            _row("A", "ackley-d5", 0, True, 16, 20), _row("B", "ackley-d5", 0, False, 20, 20)]


def test_performance_and_data_profile_hand_computed():
    prof = S.profiles(_profile_rows())
    a, b = prof["A"], prof["B"]
    assert a["performance_profile"]["1.0"] == pytest.approx(1.0)   # A is the best arm on both cells
    assert b["performance_profile"]["1.0"] == pytest.approx(0.0)
    assert b["performance_profile"]["2.0"] == pytest.approx(0.5)   # 8 <= 2 * 4 on the first cell only, forever
    assert b["performance_profile"]["100.0"] == pytest.approx(0.5)
    assert a["data_profile"]["0.2"] == pytest.approx(0.5)          # 4 <= 0.2*20, but 16 does not
    assert a["data_profile"]["1.0"] == pytest.approx(1.0)
    assert b["data_profile"]["0.2"] == pytest.approx(0.0)
    assert b["data_profile"]["0.5"] == pytest.approx(0.5)          # 8 <= 0.5*20


def test_unsolved_cells_never_count_in_performance_profile():
    rows = [_row("A", "rosenbrock-d5", 0, False, 10), _row("B", "rosenbrock-d5", 0, False, 10)]
    prof = S.profiles(rows)
    assert all(v == 0.0 for v in prof["A"]["performance_profile"].values())


# ---------------------------------------------------------------------------------------- conditional costs
def test_conditional_pair_hand_computed():
    t = [_row("T", "rosenbrock-d5", 0, True, 100), _row("T", "rosenbrock-d5", 1, True, 300),
         _row("T", "ackley-d5", 0, True, 100),
         _row("T", "cqp-simplex-d5", 0, True, 50),
         _row("T", "lp-wyndor-d2", 0, True, 20)]
    c = [_row("C", "rosenbrock-d5", 0, True, 400), _row("C", "rosenbrock-d5", 1, True, 400),
         _row("C", "ackley-d5", 0, True, 100),
         _row("C", "cqp-simplex-d5", 0, True, 10),
         _row("C", "lp-wyndor-d2", 0, False, 100)]
    strata = {i: C.P.by_id(i).family for i in ("rosenbrock-d5", "ackley-d5", "cqp-simplex-d5", "lp-wyndor-d2")}
    out = S.conditional_pair(t, c, "evaluations", strata)
    assert out["n_instances"] == 3 and out["coverage"] == "3/4"
    assert out["ert_treated"]["rosenbrock-d5"] == pytest.approx(200.0)
    assert out["ert_control"]["rosenbrock-d5"] == pytest.approx(400.0)
    # per-instance negative log-ratios: ln2, 0, -ln5 -> mean
    assert out["mean_neg_log_ratio"] == pytest.approx((math.log(2) + 0 - math.log(5)) / 3)
    # Wilcoxon over (ln 0.5, ln 5) [zero dropped], ranks 1 and 2 -> two-sided exact p = 1
    assert out["p"] == pytest.approx(1.0)
    lo, hi = out["ci"]
    assert lo <= out["mean_neg_log_ratio"] <= hi


def test_conditional_pair_ci_is_seeded_and_bracketing():
    prof_rows = _profile_rows()
    strata = {"rosenbrock-d5": "nlp", "ackley-d5": "global"}
    out = S.conditional_pair(prof_rows[:2] + [r for r in prof_rows if r["arm_id"] == "A"][1:],
                             [r for r in prof_rows if r["arm_id"] == "B"], "evaluations", strata)
    assert out["ci"][0] <= out["mean_neg_log_ratio"] <= out["ci"][1]


# ----------------------------------------------------------------------------------------- PoS endpoints
def test_pos_arm_hand_computed():
    # two instances share the nlp stratum so the cluster bootstrap is not degenerate; the global stratum has one
    # instance at rate 0.5 -> statistic = (nlp resample sum + 0.5) / 3 in {1/6, 1/2, 5/6}.
    rates = {"rosenbrock-d5": 10, "rosenbrock-d20": 0, "ackley-d5": 5}
    rows = [_row("A", inst, s, s < solved, 10) for inst, solved in rates.items() for s in range(10)]
    out = S.pos_arm(rows)
    assert (out["cells"], out["solved_cells"], out["instances"]) == (30, 15, 3)
    assert out["solve_rate"] == pytest.approx(0.5)
    assert out["ci"][0] <= 0.5 <= out["ci"][1] and out["ci"][0] < out["ci"][1]


def test_pos_paired_hand_computed_signflip():
    # 6 instances, 10 seeds; discordant instances have d = +1 and +2, the rest agree -> exact p = 1/2
    insts = ("rosenbrock-d5", "rosenbrock-d20", "ackley-d5", "ackley-d20", "lp-wyndor-d2", "rosenbrock-disk-d2")
    rates_t = {insts[0]: 10, insts[1]: 10, insts[2]: 0, insts[3]: 0, insts[4]: 0, insts[5]: 0}
    rates_c = {insts[0]: 9, insts[1]: 8, insts[2]: 0, insts[3]: 0, insts[4]: 0, insts[5]: 0}
    t = [_row("T", i, s, s < rates_t[i], 10) for i in insts for s in range(10)]
    c = [_row("C", i, s, s < rates_c[i], 10) for i in insts for s in range(10)]
    strata = {i: C.P.by_id(i).family for i in insts}
    out = S.pos_paired(t, c, strata)
    assert out["n_informative"] == 2 and out["p"] == pytest.approx(0.5)
    assert out["sample_set"] == "all_cells" and out["n_cells"] == 120
    assert out["mean_rate_diff"] == pytest.approx((0.1 + 0.2) / 6)  # seed-level rate diffs 1/10 and 2/10, 6 instances


def test_pos_paired_identical_arms_is_neutral():
    rows = _profile_rows()
    out = S.pos_paired(rows, rows, {"rosenbrock-d5": "nlp", "ackley-d5": "global"})
    assert out["p"] == 1.0 and out["mean_rate_diff"] == pytest.approx(0.0)
    assert out["mcnemar_seed0"] == pytest.approx(1.0)


# --------------------------------------------------------------------------------- censored time-to-target
def test_ttt_family_uses_logrank_contributions_and_censors_failures():
    # two instances; per instance the hand case of test_logrank_contrib (times /100 keeps the contribution,
    # the budget scaling is common to both arms). Budget 100; treatment events at 10 and 20; control censored.
    t, c, expected = [], [], []
    for k, inst in enumerate(("rosenbrock-d5", "rosenbrock-d20")):
        t += [_row("T", inst, 0, True, 10), _row("T", inst, 1, True, 20)]
        c += [_row("C", inst, 0, False, 100), _row("C", inst, 1, False, 100)]
        expected.append(1 / 2 + 2 / 3)
    out = S.ttt_family(t, c, "evaluations")
    assert out["n_cells"] == 8 and out["n_censored"] == 4 and out["n_instances"] == 2
    assert out["oe_sum"] == pytest.approx(sum(expected))
    assert out["median_ttt_budget_fraction"]["treatment"] == pytest.approx(0.1)  # S drops to 0.5 at the first event
    assert out["median_ttt_budget_fraction"]["control"] is None
    assert out["p"] == pytest.approx(0.5, abs=0.05)  # two identical positive contributions -> exact 1/2
    assert out["km_solved_fraction"]["control"]["1.0"] == pytest.approx(0.0)


# --------------------------------------------------------------------------------------------- partition
def test_partition_table_matches_frozen_rule_and_counts():
    scoring = [i for i in C.P.INSTANCES if i.split == "scoring"]
    assert set(S.PARTITION) == {i.id for i in scoring}
    counts = {cat: sum(1 for v in S.PARTITION.values() if v == cat)
              for cat in (S.PARTITION_SYMBOLIC, S.PARTITION_HIDDEN, S.PARTITION_NOVEL)}
    assert counts == {S.PARTITION_SYMBOLIC: 12, S.PARTITION_HIDDEN: 9, S.PARTITION_NOVEL: 8}
    for inst in scoring:
        if inst.well_known:
            expected = S.PARTITION_SYMBOLIC
        elif inst.blackboxes or inst.reference.method == "brute_force":
            expected = S.PARTITION_NOVEL
        else:
            expected = S.PARTITION_HIDDEN
        assert S.PARTITION[inst.id] == expected, inst.id
    assert S.PROTOCOL_V4["partition"] == dict(sorted(S.PARTITION.items()))


# ------------------------------------------------------------------------------------- freeze and document
def test_freeze_sealed_and_matches_module():
    doc = json.loads(S.FREEZE_PATH.read_text())
    assert C.seal_ok(doc)
    assert doc["protocol_digest"] == S.protocol_v4_digest()
    assert S.check_freeze() == doc["protocol_digest"]


def test_document_quotes_the_frozen_digest():
    doc_text = (REPO / "docs/benchmarks/e14c08_statistical_protocol_v4.md").read_text()
    assert S.protocol_v4_digest() in doc_text


def test_protocol_declares_one_sample_set_per_family():
    fam = S.PROTOCOL_V4["families"]
    assert set(S.TAU_GRID) and all(t >= 1.0 for t in S.TAU_GRID)
    for name, f in fam.items():
        assert f["sample_set"] in S.SAMPLE_SETS, name
    assert fam["pos"]["sample_set"] == fam["censored_ttt"]["sample_set"] == "all_cells"
    assert fam["conditional_cost"]["sample_set"] == "joint_success"


# ---------------------------------------------------------------------------- the no-splicing guarantee
def test_report_never_carries_a_combined_verdict():
    rows = _profile_rows() + [_row("B", "rosenbrock-d5", 0, False, 100, 100)]
    report = S.analyze_v4(rows, ["A", "B"])
    for comp in report["comparisons"]:
        assert "verdict" not in comp and "claim" not in str(set(comp) - {"pos", "conditional_cost", "censored_ttt"})
        assert "verdict" in comp["pos"] and "verdict" in comp["conditional_cost"]["evaluations"]
        assert "verdict" not in comp["censored_ttt"]
        assert comp["censored_ttt"]["claim_wording"].startswith("descriptive")
        # the anomaly v3 had cannot recur: the cost CI and its test come from the same instance list
        for ep in ("evaluations", "wall_clock"):
            cc = comp["conditional_cost"][ep]
            assert cc["test"].count("same joint-success instances") == 1 or cc["n_instances"] == 0
            assert "instances" in cc["claim_wording"]


def test_retrospective_artifacts_exist_and_are_labelled_post_hoc():
    doc = json.loads((S.V4_RESULTS / "retrospective-v3.json").read_text())
    assert C.seal_ok(doc)
    assert "v3" in doc["post_hoc"] and "protocol v4" in doc["post_hoc"]
    assert doc["protocol_digest"] == S.protocol_v4_digest()
    md = (S.V4_RESULTS / "retrospective-v3.md").read_text()
    assert "POST HOC" in md and S.protocol_v4_digest() in md
    # the v3 anomaly comparison is re-read per family, never as one word
    for name, entry in doc["v3_anomaly_check"].items():
        assert set(entry) == {"pos", "conditional_cost_evaluations", "censored_ttt_evaluations"}
        assert "claim_wording" in entry["conditional_cost_evaluations"]
