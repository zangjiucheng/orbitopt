"""E19-02: screening and promotion of transfer candidates (task #559).

The low-cost tier must bite on the E19-01 contract (infeasible
candidates are rejected, not raised), ranking must be deterministic,
and promotion must re-assess the *propagated* arc -- a screened arc
that only looks feasible, a non-converged propagation, or a drift
past the policy tolerances must not leave the pipeline. Every
non-promoted candidate must be accounted for exactly once.
"""
from __future__ import annotations

import copy
import json

import pytest

from orbitopt.astro import transfer as t
from orbitopt.astro.screening import (
    FIDELITY_HIGH,
    PromotedCandidate,
    PromotionPolicy,
    PropagationResult,
    ScreeningError,
    ScreeningReport,
    screen_and_promote,
    screen_candidates,
    screening_report_from_document,
)
from orbitopt.astro.transfer import (
    Epoch,
    TransferCandidate,
    TransferContractError,
    preset_request,
)


def _candidate(cid="cand-1", **overrides):
    kwargs = dict(candidate_id=cid, request_id="earth-mars",
                  departure_epoch=Epoch.from_iso_utc("2026-09-01"), tof_days=200.0,
                  departure_vinf_km_s=3.6, arrival_vinf_km_s=2.9,
                  delta_v_km_s=0.1, arrival_periapsis_km=3889.5)
    kwargs.update(overrides)
    return TransferCandidate(**kwargs)


def _result(candidate, **overrides):
    kwargs = dict(fidelity=FIDELITY_HIGH, model="test-propagator", converged=True,
                  departure_epoch=candidate.departure_epoch, tof_days=candidate.tof_days,
                  departure_vinf_km_s=candidate.departure_vinf_km_s,
                  arrival_vinf_km_s=candidate.arrival_vinf_km_s,
                  delta_v_km_s=candidate.delta_v_km_s,
                  arrival_periapsis_km=candidate.arrival_periapsis_km)
    kwargs.update(overrides)
    return PropagationResult(**kwargs)


class EchoPropagator:
    """Identity high-fidelity tier: propagates the screened arc unchanged."""

    def __init__(self, **result_overrides):
        self.overrides = result_overrides

    def propagate(self, candidate, request):
        assert candidate.request_id == request.request_id
        return _result(candidate, **self.overrides)


class FlakyPropagator:
    def propagate(self, candidate, request):
        if candidate.candidate_id == "cand-bad":
            raise RuntimeError("integrator blew up")
        return _result(candidate)


# --- policy ---------------------------------------------------------------

def test_policy_defaults_and_validation():
    policy = PromotionPolicy()
    assert (policy.max_promoted, policy.rank_by, policy.require_high_fidelity) == (3, "c3", True)
    assert policy.min_separation_days is None and policy.max_vinf_error_km_s is None
    with pytest.raises(ScreeningError):
        PromotionPolicy(max_promoted=0)
    with pytest.raises(ScreeningError):
        PromotionPolicy(rank_by="tof")
    with pytest.raises(ScreeningError):
        PromotionPolicy(max_vinf_error_km_s=-1.0)
    with pytest.raises(ScreeningError):
        PromotionPolicy(min_separation_days=(0.0, 0.0))
    with pytest.raises(ScreeningError):
        PromotionPolicy(min_separation_days=(10.0,))


def test_policy_round_trips_through_document():
    policy = PromotionPolicy(max_promoted=2, rank_by="delta_v", require_high_fidelity=False,
                             min_separation_days=(20.0, 40.0), max_tof_error_days=1.5)
    assert PromotionPolicy.from_document(policy.to_document()) == policy
    assert PromotionPolicy.from_document(PromotionPolicy().to_document()) == PromotionPolicy()


# --- low-cost screening ---------------------------------------------------

def test_screen_ranks_feasible_by_c3_and_marks_infeasible():
    req = preset_request()
    cheap = _candidate("cand-cheap", departure_vinf_km_s=3.0)
    dear = _candidate("cand-dear", departure_vinf_km_s=5.0)
    infeasible = _candidate("cand-infeasible", departure_vinf_km_s=7.0)  # C3 49 > 36
    screened = screen_candidates(req, [dear, infeasible, cheap])
    by_id = {s.candidate.candidate_id: s for s in screened}
    assert by_id["cand-cheap"].rank == 1
    assert by_id["cand-dear"].rank == 2
    assert by_id["cand-infeasible"].rank is None
    assert not by_id["cand-infeasible"].assessment.feasible
    assert by_id["cand-cheap"].cost == pytest.approx(9.0)


def test_screen_rank_by_delta_v_and_tie_break_by_id():
    req = preset_request()
    a = _candidate("cand-b", departure_vinf_km_s=3.0, delta_v_km_s=0.2)
    b = _candidate("cand-a", departure_vinf_km_s=3.0, delta_v_km_s=0.2)
    screened = screen_candidates(req, [a, b], rank_by="delta_v")
    assert [s.candidate.candidate_id for s in screened if s.rank == 1] == ["cand-a"]


def test_screen_rejects_duplicates_and_foreign_request():
    req = preset_request()
    with pytest.raises(ScreeningError):
        screen_candidates(req, [_candidate("cand-1"), _candidate("cand-1")])
    with pytest.raises(TransferContractError):
        screen_candidates(req, [_candidate("cand-1", request_id="other-request")])


# --- promotion ------------------------------------------------------------

def test_promotion_limit_records_overflow_as_rejection():
    req = preset_request()
    cands = [_candidate(f"cand-{i}", departure_vinf_km_s=3.0 + 0.1 * i) for i in range(4)]
    report = screen_and_promote(req, cands, policy=PromotionPolicy(
        max_promoted=2, require_high_fidelity=False), propagator=None)
    assert [p.candidate.candidate_id for p in report.promoted] == ["cand-0", "cand-1"]
    assert len(report.promoted) == 2 and len(report.rejected) == 2
    assert all(r.stage == "promotion" and r.reason == "promotion_limit" for r in report.rejected)
    assert report.policy.max_promoted == 2  # rules recorded in the report


def test_infeasible_never_promoted_and_recorded_with_violations():
    req = preset_request()
    report = screen_and_promote(req, [_candidate("cand-bad", departure_vinf_km_s=7.0)],
                                policy=PromotionPolicy(require_high_fidelity=False))
    assert report.promoted == ()
    assert report.rejected[0].stage == "screen"
    assert report.rejected[0].reason == "constraint_violation"
    assert report.rejected[0].violations  # binding failures carried


def test_high_fidelity_required_without_propagator_fails_closed():
    with pytest.raises(ScreeningError):
        screen_and_promote(preset_request(), [_candidate()], policy=PromotionPolicy())


def test_echo_propagator_promotes_and_records_propagation():
    report = screen_and_promote(preset_request(), [_candidate()],
                                policy=PromotionPolicy(), propagator=EchoPropagator())
    assert len(report.promoted) == 1
    promoted = report.promoted[0]
    assert isinstance(promoted, PromotedCandidate)
    assert promoted.propagation is not None and promoted.propagation.converged
    assert promoted.assessment.feasible
    assert promoted.candidate.departure_vinf_km_s == 3.6
    assert report.rejected == ()


def test_propagation_is_reassessed_not_trusted():
    # Screened arc is feasible; the propagated one breaks max_vinf.
    report = screen_and_promote(preset_request(), [_candidate()],
                                policy=PromotionPolicy(),
                                propagator=EchoPropagator(arrival_vinf_km_s=7.0))
    assert report.promoted == ()
    assert report.rejected[0].stage == "high_fidelity"
    assert report.rejected[0].reason == "high_fidelity_constraint_violation"
    assert report.rejected[0].violations


def test_not_converged_and_propagation_error_reject_only_that_candidate():
    req = preset_request()
    report = screen_and_promote(
        req, [_candidate("cand-bad"), _candidate("cand-good", departure_vinf_km_s=3.0)],
        policy=PromotionPolicy(), propagator=FlakyPropagator())
    assert [p.candidate.candidate_id for p in report.promoted] == ["cand-good"]
    assert report.rejected[0].candidate_id == "cand-bad"
    assert report.rejected[0].reason == "propagation_error"

    report = screen_and_promote(req, [_candidate()],
                                policy=PromotionPolicy(),
                                propagator=EchoPropagator(converged=False))
    assert report.promoted == ()
    assert report.rejected[0].reason == "not_converged"

    # require_converged=False lets a non-converged (but feasible) arc through.
    report = screen_and_promote(req, [_candidate()],
                                policy=PromotionPolicy(require_converged=False),
                                propagator=EchoPropagator(converged=False))
    assert len(report.promoted) == 1


def test_agreement_tolerance_rejects_drift():
    policy = PromotionPolicy(max_vinf_error_km_s=0.1, max_tof_error_days=1.0,
                             max_periapsis_error_km=10.0)
    report = screen_and_promote(preset_request(), [_candidate()], policy=policy,
                                propagator=EchoPropagator(departure_vinf_km_s=3.8))
    assert report.promoted == ()
    assert report.rejected[0].stage == "agreement"
    assert report.rejected[0].reason == "agreement_exceeded"
    # Within tolerance promotes.
    report = screen_and_promote(preset_request(), [_candidate()], policy=policy,
                                propagator=EchoPropagator(departure_vinf_km_s=3.65))
    assert len(report.promoted) == 1


def test_min_separation_suppresses_near_duplicates():
    policy = PromotionPolicy(require_high_fidelity=False, max_promoted=10,
                             min_separation_days=(20.0, 40.0))
    near = _candidate("cand-near", departure_epoch=Epoch.from_iso_utc("2026-09-05"),
                      tof_days=210.0, departure_vinf_km_s=3.1)
    far = _candidate("cand-far", departure_epoch=Epoch.from_iso_utc("2026-10-01"),
                     tof_days=250.0, departure_vinf_km_s=3.2)
    report = screen_and_promote(preset_request(),
                                [_candidate("cand-best", departure_vinf_km_s=3.0), near, far],
                                policy=policy)
    assert [p.candidate.candidate_id for p in report.promoted] == ["cand-best", "cand-far"]
    assert report.rejected[0].reason == "duplicate"


def test_plain_callable_propagator_accepted():
    report = screen_and_promote(preset_request(), [_candidate()], policy=PromotionPolicy(),
                                propagator=lambda cand, req: _result(cand))
    assert len(report.promoted) == 1


def test_empty_input_is_an_empty_report():
    report = screen_and_promote(preset_request(), [],
                                policy=PromotionPolicy(require_high_fidelity=False))
    assert (report.screened, report.promoted, report.rejected) == ((), (), ())
    assert report.n_feasible == 0


# --- report document ------------------------------------------------------

def test_report_round_trips_and_partitions():
    req = preset_request()
    cands = [_candidate("cand-good", departure_vinf_km_s=3.0),
             _candidate("cand-bad", departure_vinf_km_s=7.0),
             _candidate("cand-overflow", departure_vinf_km_s=3.5)]
    report = screen_and_promote(req, cands, policy=PromotionPolicy(max_promoted=1),
                                propagator=EchoPropagator())
    doc = report.to_document()
    json.dumps(doc, allow_nan=False)  # strict JSON, like the contract
    restored = screening_report_from_document(copy.deepcopy(doc))
    assert isinstance(restored, ScreeningReport)
    assert restored == report
    promoted_ids = {p.candidate.candidate_id for p in restored.promoted}
    rejected_ids = {r.candidate_id for r in restored.rejected}
    screened_ids = {s.candidate.candidate_id for s in restored.screened}
    assert promoted_ids | rejected_ids == screened_ids
    assert not (promoted_ids & rejected_ids)
    assert restored.policy == report.policy


def test_report_document_rejects_tampering():
    report = screen_and_promote(preset_request(), [_candidate()],
                                policy=PromotionPolicy(require_high_fidelity=False))
    doc = copy.deepcopy(report.to_document())
    doc["schema_version"] = "2.0"
    with pytest.raises(ScreeningError):
        screening_report_from_document(doc)
    doc = copy.deepcopy(report.to_document())
    doc["promoted"] = []  # screened candidate now unaccounted for
    with pytest.raises(ScreeningError):
        screening_report_from_document(doc)
    doc = copy.deepcopy(report.to_document())
    doc["policy"]["rank_by"] = "tof"
    with pytest.raises(ScreeningError):
        screening_report_from_document(doc)


def test_propagation_result_validation():
    with pytest.raises(ScreeningError):
        _result(_candidate(), tof_days=-1.0)
    with pytest.raises(ScreeningError):
        _result(_candidate(), departure_dla_deg=91.0)
    assert _result(_candidate()).to_document()["fidelity"] == FIDELITY_HIGH
    assert PropagationResult.from_document(_result(_candidate()).to_document()) \
        == _result(_candidate())


def test_exports():
    from orbitopt.astro import (
        PromotionPolicy as ExportedPolicy,
        ScreeningReport as ExportedReport,
        screen_and_promote as exported,
    )
    assert ExportedPolicy is PromotionPolicy and ExportedReport is ScreeningReport
    assert exported is screen_and_promote


def test_min_separation_rejects_zero_axis():
    with pytest.raises(ScreeningError):
        PromotionPolicy(min_separation_days=(20.0, 0.0))
    with pytest.raises(ScreeningError):
        PromotionPolicy(min_separation_days=(0.0, 40.0))


def test_invalid_propagator_raises_screening_error():
    with pytest.raises(ScreeningError):
        screen_and_promote(preset_request(), [_candidate()],
                           policy=PromotionPolicy(), propagator="not-a-propagator")


def test_propagator_dropping_binding_dla_is_rejected():
    from dataclasses import replace
    from orbitopt.astro.transfer import Constraints, DepartureConstraints
    req = replace(preset_request(), constraints=Constraints(
        departure=DepartureConstraints(max_dla_deg=30.0)))
    cand = _candidate("cand-dla", departure_dla_deg=15.0)
    # Propagator drops departure_dla_deg -> must not silently pass max_dla_deg.
    report = screen_and_promote(req, [cand], policy=PromotionPolicy(),
                                propagator=EchoPropagator(departure_dla_deg=None))
    assert report.promoted == ()
    assert report.rejected[0].reason == "propagation_error"


def test_propagation_result_rejects_inconsistent_observables():
    from orbitopt.astro.transfer import Observable
    with pytest.raises(ScreeningError):
        _result(_candidate(), observables=(Observable("departure_vinf_km_s", 9.9, "km/s"),))
    with pytest.raises(ScreeningError):
        _result(_candidate(), departure_dla_deg=None,
                observables=(Observable("departure_dla_deg", 5.0, "deg"),))


def test_report_document_rejects_deep_tampering():
    req = preset_request()
    report = screen_and_promote(req, [_candidate("c1", departure_vinf_km_s=3.0),
                                      _candidate("c2", departure_vinf_km_s=7.0)],
                                policy=PromotionPolicy(max_promoted=1),
                                propagator=EchoPropagator())
    base = report.to_document()
    # 1. Tampered feasible boolean on assessment
    tampered = copy.deepcopy(base)
    tampered["screened"][1]["assessment"]["feasible"] = True
    with pytest.raises(ScreeningError):
        screening_report_from_document(tampered)
    # 2. Tampered cost disagreeing with policy.rank_by
    tampered = copy.deepcopy(base)
    tampered["screened"][0]["cost"] = 999.0
    with pytest.raises(ScreeningError):
        screening_report_from_document(tampered)
    # 3. Tampered promoted.propagation removed under require_high_fidelity=True
    tampered = copy.deepcopy(base)
    tampered["promoted"][0]["propagation"] = None
    with pytest.raises(ScreeningError):
        screening_report_from_document(tampered)
    # 4. Tampered promoted.candidate disagreeing with promoted.propagation
    tampered = copy.deepcopy(base)
    tampered["promoted"][0]["candidate"]["delta_v_km_s"] = 9.9
    with pytest.raises(ScreeningError):
        screening_report_from_document(tampered)
