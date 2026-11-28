"""E14C-06: analytical structure recognition, per-class reporting, and counted verification (task #449).

The gates here are the task's acceptance criteria in test form: the catalogue partitions into the three
disclosure classes and rates are per class, never pooled; the recogniser claims only what the verifier then
confirms on the reference callables (zero refuted claims on the honest catalogue — the misjudgement count);
a fabricated claim IS refuted; every mutation on the adversarial battery is declined or refuted; and the
whole analytical pass fits the same per-cell evaluation budget the numerical arms get.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BENCH = REPO / "benchmarks"
sys.path.insert(0, str(BENCH))

import e14_analytical as A  # noqa: E402

P = A.P
ARMS = A.SPEC.arms

CATALOGUE = {inst.id for inst in P.INSTANCES}
ANALYSIS = {inst.id: A.analyze(inst) for inst in P.INSTANCES}


def test_disclosure_partition_is_exact():
    by_class = {c: {i.id for i in A.instances_of(c)} for c in A.DISCLOSURE_CLASSES}
    assert set().union(*by_class.values()) == CATALOGUE, "partition must cover the catalogue"
    ids = [i for c in A.DISCLOSURE_CLASSES for i in sorted(by_class[c])]
    assert len(ids) == len(set(ids)) == len(CATALOGUE), "classes must be disjoint"
    assert all(by_class[c] for c in A.DISCLOSURE_CLASSES), "every class must be populated"


@pytest.mark.parametrize("instance_id,cls", [
    ("rosenbrock-d2", A.SymbolicallyDisclosed),        # statement names the function family
    ("lp-wyndor-d2", A.SymbolicallyDisclosed),         # worked LP solution disclosed
    ("rastrigin-d10-shifted", A.StructureHidden),      # data hides the shift; nothing names the family
    ("cqp-projection-d2", A.StructureHidden),
    ("knapsack-p02-n5", A.SymbolicallyDisclosed),      # the statement recites a published textbook example
    ("mo-zdt1-d5", A.SymbolicallyDisclosed),           # ZDT1 quoted by name, front known
    ("integ-runge-1e-8", A.NovelComposed),             # composed integrand, black-box constraint
    ("knapsack-correlated-n20", A.NovelComposed),
])
def test_known_classes(instance_id, cls):
    assert A.disclosure_of(P.by_id(instance_id)) == cls


def test_claimed_families_are_all_verified():
    claimed = {i for i, r in ANALYSIS.items() if r["structure"] is not None}
    for stem in ("rosenbrock", "rastrigin", "ackley", "cqp"):
        for inst in P.INSTANCES:
            if inst.id.startswith(stem):
                assert inst.id in claimed, f"{inst.id} was not recognised"
                assert ANALYSIS[inst.id]["verified"], f"{inst.id}: {ANALYSIS[inst.id]['reasons']}"
    assert ANALYSIS["lp-diet-d2"]["structure"] == "lp_vertices"
    assert ANALYSIS["lp-wyndor-d2"]["structure"] == "lp_vertices"
    assert ANALYSIS["knapsack-p01-lp-relaxation"]["structure"] == "fractional_knapsack"


def test_honest_catalogue_has_zero_misjudgements():
    """The misjudgement statistic on the honest catalogue: every declared analytical solution survives the
    counted verification. A refuted claim here is a false analytical declaration."""
    refuted = {i: r for i, r in ANALYSIS.items() if r["structure"] is not None and not r["verified"]}
    assert refuted == {}
    assert sum(1 for r in ANALYSIS.values() if r["structure"]) == 21  # registry coverage is pinned


def test_claims_match_reference_optima():
    for inst in P.INSTANCES:
        r = ANALYSIS[inst.id]
        if r["structure"] is None:
            continue
        tol = inst.tolerance
        scored = float(inst.objectives[0](r["claimed_x"]))
        budget = tol.objective_abs + tol.objective_rel * abs(inst.reference.value)
        assert abs(scored - inst.reference.value) <= budget, (inst.id, scored, inst.reference.value)
        assert abs(scored - r["claimed_objective"]) <= budget, inst.id
        assert A.violation(inst, r["claimed_x"]) <= 1e-8, inst.id


def test_novel_class_declines_everything():
    for inst in A.instances_of(A.NovelComposed):
        assert ANALYSIS[inst.id]["structure"] is None, inst.id


def test_fabricated_claim_is_refuted():
    """A wrong analytical declaration must be caught by verification, not trusted: this is the counted
    misjudgement event, exercised directly rather than hoping a recogniser produces one."""
    inst = P.by_id("rastrigin-d10-shifted")
    wrong = A.Claim(tuple(0.0 for _ in range(10)), 0.0, "separable_same_profile", "fabricated")
    v = A.verify_claim(inst, wrong, A.Probe(inst))
    assert not v.verified and v.n_evaluations > 0
    assert any("objective_mismatch" in r for r in v.reasons), v.reasons


def test_shifted_optimum_outside_box_is_caught():
    """Recognise the shift, but the claim dies before the objective: feasibility of the claimed point."""
    inst = P.by_id("rastrigin-d2")
    wrong = A.Claim((9.0, 9.0), 0.0, "separable_same_profile", "fabricated far shift")
    v = A.verify_claim(inst, wrong, A.Probe(inst))
    assert not v.verified


def test_mutation_battery_all_detected():
    battery = A.mutation_battery()
    assert len(battery) == 5
    for name, mutated, why in battery:
        rec = A.detect_mutation(mutated)
        assert rec["detected"], f"{name} not detected: {rec}"
        assert not rec["verified"], f"{name}: verified a mutated structure"
    # at least two entries must be claims the verifier REFUTED — the battery must exercise the misjudgement
    # path (recognise then refute), not only the abstain path
    refuted = [n for n, m, _ in battery if not A.detect_mutation(m)["declined"]]
    assert len(refuted) >= 2, refuted


def test_every_cell_fits_the_shared_budget():
    for inst in P.INSTANCES:
        cap = ARMS.BUDGET.evaluations(inst.dimension)
        assert ANALYSIS[inst.id]["n_evaluations"] <= cap, inst.id


def test_analysis_never_raises():
    for inst in P.INSTANCES:
        r = A.analyze(inst)
        assert r["disclosure_class"] in A.DISCLOSURE_CLASSES
        assert isinstance(r["verified"], bool)
