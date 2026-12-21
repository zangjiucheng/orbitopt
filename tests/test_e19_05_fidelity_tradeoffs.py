"""E19-05: benchmark fidelity tradeoffs versus a fixed baseline.

The baseline propagates every candidate, so a screen-only arm that ranks
by cheap (screened) costs must show its selection error, not just its
speed. Metrics are measured in the baseline's propagated costs, the
validity envelope stops at the first failing error scale, and the report
round-trips through the strict interplanetary-transfer schema.
"""
from __future__ import annotations

import copy
import json

import pytest

from orbitopt.astro.fidelity import (
    FidelityArm,
    FidelityError,
    PerturbedPropagator,
    ValidityCriteria,
    benchmark_fidelity,
    fidelity_benchmark_report_from_document,
    validity_envelope,
)
from orbitopt.astro.screening import FIDELITY_HIGH, PropagationResult
from orbitopt.astro.transfer import Epoch, TransferCandidate, preset_request


def _candidate(cid, vinf):
    return TransferCandidate(candidate_id=cid, request_id="earth-mars",
                             departure_epoch=Epoch.from_iso_utc("2026-09-01"),
                             tof_days=200.0, departure_vinf_km_s=vinf,
                             arrival_vinf_km_s=2.9, delta_v_km_s=0.1,
                             arrival_periapsis_km=3889.5)


def _result(candidate, **overrides):
    kwargs = dict(fidelity=FIDELITY_HIGH, model="test-propagator", converged=True,
                  departure_epoch=candidate.departure_epoch, tof_days=candidate.tof_days,
                  departure_vinf_km_s=candidate.departure_vinf_km_s,
                  arrival_vinf_km_s=candidate.arrival_vinf_km_s,
                  delta_v_km_s=candidate.delta_v_km_s,
                  arrival_periapsis_km=candidate.arrival_periapsis_km)
    kwargs.update(overrides)
    return PropagationResult(**kwargs)


class ShiftingPropagator:
    """Screened-cheapest candidate is actually the most expensive."""

    def propagate(self, candidate, request):
        if candidate.candidate_id == "cand-a":
            return _result(candidate, departure_vinf_km_s=5.0)
        if candidate.candidate_id == "cand-b":
            return _result(candidate, departure_vinf_km_s=3.2)
        if candidate.candidate_id == "cand-c":
            return _result(candidate, departure_vinf_km_s=3.6)
        return _result(candidate)


def _candidates():
    return [_candidate("cand-a", 3.0), _candidate("cand-b", 3.5),
            _candidate("cand-c", 4.0), _candidate("cand-d", 7.0)]  # d: screened-infeasible


# --- baseline ---------------------------------------------------------------

def test_baseline_propagates_every_candidate_and_ranks_by_propagated_cost():
    report = benchmark_fidelity(preset_request(), _candidates(),
                                propagator=ShiftingPropagator(), max_promoted=2,
                                arms=[FidelityArm("top-3", max_promoted=3)])
    baseline = report.baseline
    assert baseline.n_propagations == 4  # even screened-infeasible cand-d
    assert baseline.promoted == ("cand-b", "cand-c")
    assert baseline.best_cost == pytest.approx(3.2 ** 2)
    by_id = baseline.outcome_by_id
    assert by_id["cand-a"].status == "feasible_not_promoted"
    assert by_id["cand-d"].status == "infeasible"
    assert report.candidate_count == 4 and report.max_promoted == 2


def test_baseline_records_propagation_failures_not_raises():
    class Broken:
        def propagate(self, candidate, request):
            if candidate.candidate_id == "cand-b":
                raise RuntimeError("boom")
            return _result(candidate, converged=(candidate.candidate_id != "cand-c"))

    report = benchmark_fidelity(preset_request(), _candidates(), propagator=Broken(),
                                max_promoted=2, arms=[FidelityArm("screen-only", kind="screen_only")])
    by_id = report.baseline.outcome_by_id
    assert by_id["cand-b"].status == "propagation_error"
    assert by_id["cand-c"].status == "not_converged"
    assert by_id["cand-a"].status == "promoted"


# --- arms vs baseline ---------------------------------------------------------

def test_screen_only_shows_selection_error_in_baseline_costs():
    report = benchmark_fidelity(preset_request(), _candidates(),
                                propagator=ShiftingPropagator(), max_promoted=2,
                                arms=[FidelityArm("screen-only", kind="screen_only", max_promoted=2)])
    arm = report.arms[0]
    assert arm.promoted == ("cand-a", "cand-b")  # screened ranking
    assert arm.n_propagations == 0
    assert arm.false_positives == ("cand-a",)
    assert arm.false_negatives == ("cand-c",)
    assert arm.false_feasible == ()  # a is baseline-feasible, just not top-2
    assert arm.mean_rank_displacement == pytest.approx(1.0)
    assert not arm.selection_exact
    # Best baseline-propagated cost among the arm's picks is b's, so regret is 0.
    assert arm.best_cost_regret == pytest.approx(0.0)
    assert arm.runtime_s >= 0.0 and arm.speedup_vs_baseline is not None


def test_top_k_arm_propagates_only_screened_top_k():
    report = benchmark_fidelity(preset_request(), _candidates(),
                                propagator=ShiftingPropagator(), max_promoted=2,
                                arms=[FidelityArm("top-1", max_promoted=1)])
    arm = report.arms[0]
    # Top-1 propagates the screened leader (cand-a); it stays feasible
    # after propagation, so the arm promotes it -- the baseline would not.
    assert arm.promoted == ("cand-a",)
    assert arm.n_propagations == 1
    assert arm.false_positives == ("cand-a",)
    assert arm.false_negatives == ("cand-b", "cand-c")
    assert arm.overlap_count == 0 and not arm.selection_exact


def test_default_arms_are_screen_only_and_two_budgets():
    report = benchmark_fidelity(preset_request(), _candidates(),
                                propagator=ShiftingPropagator(), max_promoted=2)
    assert [a.arm.name for a in report.arms] == ["screen-only", "top-3", "top-10"]


def test_false_feasible_when_baseline_rejects_screened_pick():
    class RejectA:
        def propagate(self, candidate, request):
            if candidate.candidate_id == "cand-a":
                return _result(candidate, departure_vinf_km_s=7.0)  # C3 49 > 36
            return _result(candidate)

    report = benchmark_fidelity(preset_request(), _candidates(), propagator=RejectA(),
                                max_promoted=2,
                                arms=[FidelityArm("screen-only", kind="screen_only")])
    arm = report.arms[0]
    assert "cand-a" in arm.promoted
    assert arm.false_feasible == ("cand-a",)
    assert report.baseline.outcome_by_id["cand-a"].status == "infeasible"


def test_validation():
    with pytest.raises(FidelityError):
        FidelityArm("x", kind="medium")
    with pytest.raises(FidelityError):
        ValidityCriteria(min_overlap_fraction=1.5)
    with pytest.raises(FidelityError):
        benchmark_fidelity(preset_request(), _candidates(), propagator=None)
    with pytest.raises(FidelityError):
        benchmark_fidelity(preset_request(), _candidates(), propagator=ShiftingPropagator(),
                           max_promoted=0)
    with pytest.raises(FidelityError):
        validity_envelope(preset_request(), _candidates(),
                          baseline_propagator=ShiftingPropagator(),
                          error_scales=[0.0, 0.0])


# --- perturbed propagator and validity envelope ------------------------------

def test_perturbed_propagator_zero_scale_is_identity_and_deterministic():
    base = ShiftingPropagator()
    cand = _candidate("cand-a", 3.0)
    req = preset_request()
    assert PerturbedPropagator(base, error_scale=0.0).propagate(cand, req) == base.propagate(cand, req)
    p1 = PerturbedPropagator(base, error_scale=1.0).propagate(cand, req)
    p2 = PerturbedPropagator(base, error_scale=1.0).propagate(cand, req)
    assert p1 == p2
    assert p1.model == "perturbed(test-propagator)" and p1.fidelity == "low-fidelity"
    with pytest.raises(FidelityError):
        PerturbedPropagator(base, error_scale=-1.0)


def test_envelope_is_contiguous_from_smallest_scale():
    envelope = validity_envelope(
        preset_request(), _candidates(), baseline_propagator=ShiftingPropagator(),
        error_scales=[100.0, 0.0, 0.25], max_promoted=2)  # unsorted input
    assert [p.error_scale for p in envelope.points] == [0.0, 0.25, 100.0]
    assert envelope.points[0].passed  # zero error reproduces the baseline
    assert envelope.valid_scales == (0.0,) or envelope.valid_scales[0] == 0.0
    assert envelope.max_valid_scale == envelope.valid_scales[-1] if envelope.valid_scales else None
    # The envelope stops at the first failure even if a later scale would pass.
    first_fail = next((i for i, p in enumerate(envelope.points) if not p.passed), None)
    if first_fail is not None:
        assert all(not p.passed or i <= first_fail for i, p in enumerate(envelope.points))
        assert len(envelope.valid_scales) == first_fail


def test_envelope_with_lenient_criteria_accepts_larger_scales():
    envelope = validity_envelope(
        preset_request(), _candidates(), baseline_propagator=ShiftingPropagator(),
        error_scales=[0.0, 0.1], max_promoted=2,
        criteria=ValidityCriteria(max_false_positives=10, max_false_negatives=10,
                                  max_cost_regret_rel=None, min_overlap_fraction=0.0))
    assert envelope.max_valid_scale == 0.1
    assert all(p.passed for p in envelope.points)


# --- report document -----------------------------------------------------------

def test_report_round_trips_and_rejects_tampering():
    report = benchmark_fidelity(preset_request(), _candidates(),
                                propagator=ShiftingPropagator(), max_promoted=2,
                                validity_scales=[0.0, 1.0])
    doc = report.to_document()
    json.dumps(doc, allow_nan=False)
    assert report.validity_envelope is not None
    restored = fidelity_benchmark_report_from_document(copy.deepcopy(doc))
    assert restored == report

    bad = copy.deepcopy(doc)
    bad["schema_version"] = "2.0"
    with pytest.raises(FidelityError):
        fidelity_benchmark_report_from_document(bad)
    bad = copy.deepcopy(doc)
    bad["arms"][0]["arm"]["kind"] = "medium"
    with pytest.raises(FidelityError):
        fidelity_benchmark_report_from_document(bad)
    bad = copy.deepcopy(doc)
    bad["baseline"]["promoted"] = ["cand-a", "cand-b", "cand-c"]  # > max_promoted
    with pytest.raises(FidelityError):
        fidelity_benchmark_report_from_document(bad)


def test_exports():
    from orbitopt.astro import FidelityArm as ExportedArm, benchmark_fidelity as exported
    assert ExportedArm is FidelityArm and exported is benchmark_fidelity


def test_perturbed_propagator_updates_observables_consistently():
    from orbitopt.astro.transfer import Observable

    class ObservablePropagator:
        def propagate(self, candidate, request):
            return _result(candidate, observables=(
                Observable("departure_vinf_km_s", candidate.departure_vinf_km_s, "km/s"),
                Observable("departure_c3_km2_s2", candidate.c3_km2_s2, "km^2/s^2"),
            ))

    envelope = validity_envelope(
        preset_request(), _candidates(), baseline_propagator=ObservablePropagator(),
        error_scales=[0.0, 0.5], max_promoted=2)
    assert envelope.points[0].passed
    perturbed_res = PerturbedPropagator(ObservablePropagator(), error_scale=0.5).propagate(
        _candidate("cand-a", 3.0), preset_request())
    rebuilt = perturbed_res.to_candidate(_candidate("cand-a", 3.0))
    assert rebuilt.c3_km2_s2 == pytest.approx(perturbed_res.departure_vinf_km_s ** 2)


def test_default_arms_inherit_rank_by_and_max_promoted():
    report = benchmark_fidelity(preset_request(), _candidates(),
                                propagator=ShiftingPropagator(), max_promoted=2,
                                rank_by="delta_v")
    assert all(a.arm.rank_by == "delta_v" for a in report.arms)
    assert report.arms[0].arm.max_promoted == 2


def test_validation_rejects_bad_propagator_criteria_zero_sep_and_dupes():
    with pytest.raises(FidelityError):
        FidelityArm("x", min_separation_days=(10.0, 0.0))
    with pytest.raises(FidelityError):
        benchmark_fidelity(preset_request(), _candidates(), propagator="not-a-propagator")
    with pytest.raises(FidelityError):
        benchmark_fidelity(preset_request(), _candidates(), propagator=ShiftingPropagator(),
                           arms=[FidelityArm("dup"), FidelityArm("dup")])
    with pytest.raises(FidelityError):
        validity_envelope(preset_request(), _candidates(),
                          baseline_propagator=ShiftingPropagator(),
                          error_scales=[0.0], criteria="not-criteria")


def test_zero_delta_v_and_empty_baseline_envelope_pass_at_zero_scale():
    zero_dv = [TransferCandidate(
        candidate_id="cand-zero", request_id="earth-mars",
        departure_epoch=Epoch.from_iso_utc("2026-09-01"), tof_days=200.0,
        departure_vinf_km_s=3.5, arrival_vinf_km_s=2.9, delta_v_km_s=0.0,
        arrival_periapsis_km=3889.5)]
    env_zero = validity_envelope(
        preset_request(), zero_dv, baseline_propagator=lambda c, r: _result(c),
        error_scales=[0.0], max_promoted=1, rank_by="delta_v")
    assert env_zero.points[0].best_cost_regret_rel == 0.0
    assert env_zero.points[0].passed

    infeasible = [_candidate("cand-bad", 7.0)]
    env_empty = validity_envelope(
        preset_request(), infeasible, baseline_propagator=lambda c, r: _result(c),
        error_scales=[0.0], max_promoted=1)
    assert env_empty.points[0].overlap_fraction == 1.0
    assert env_empty.points[0].passed


def test_report_rejects_tampered_envelope_and_baseline_mismatch():
    report = benchmark_fidelity(preset_request(), _candidates(),
                                propagator=ShiftingPropagator(), max_promoted=2,
                                validity_scales=[0.0, 100.0])
    doc = report.to_document()
    # Tampering valid_scales to include a failing scale must be rejected
    bad = copy.deepcopy(doc)
    bad["validity_envelope"]["valid_scales"] = [0.0, 100.0]
    bad["validity_envelope"]["max_valid_scale"] = 100.0
    with pytest.raises(FidelityError):
        fidelity_benchmark_report_from_document(bad)
    # Tampering point.passed to disagree with criteria must be rejected
    bad = copy.deepcopy(doc)
    bad["validity_envelope"]["points"][1]["passed"] = True
    bad["validity_envelope"]["valid_scales"] = [0.0, 100.0]
    bad["validity_envelope"]["max_valid_scale"] = 100.0
    with pytest.raises(FidelityError):
        fidelity_benchmark_report_from_document(bad)
    # Tampering candidate_count to disagree with baseline.outcomes must be rejected
    bad = copy.deepcopy(doc)
    bad["candidate_count"] = 99
    with pytest.raises(FidelityError):
        fidelity_benchmark_report_from_document(bad)


def test_committed_benchmark_artifact_validates():
    from pathlib import Path
    artifact = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "e19-05" / "fidelity-tradeoffs.json"
    doc = json.loads(artifact.read_text(encoding="utf-8"))
    report = fidelity_benchmark_report_from_document(doc["report"])
    assert report.candidate_count == 91
    assert report.baseline.n_propagations == 91
    assert report.validity_envelope is not None
