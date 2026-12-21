"""E25-01: civil conjunction screening -- catalog quality, covariance
applicability, and typed encounter evidence (task #571)."""
from __future__ import annotations

import json
import math

import pytest

from orbitopt.ssa import (CATALOG_QUALITIES, CATALOG_SOURCE_KINDS, COVARIANCE_KINDS,
                          CatalogObject, CatalogSource, PrimaryState, SSAContractError,
                          ScreeningConfig, ScreeningReport, ScreeningRequest, assess_covariance_applicability,
                          capability_report, check_request_supported, closest_approach,
                          collision_probability, miss_vector_ric, reference_case,
                          screen_conjunctions)
from orbitopt.ssa.screening import _diagonal_covariance


def _source(**kw) -> CatalogSource:
    params = dict(source_id="src-1", provider="Public civil catalog",
                  source_kind="public_catalog", quality="high", completeness=0.95,
                  epoch_s=0.0, max_age_s=3600.0)
    params.update(kw)
    return CatalogSource(**params)


def _primary(**kw) -> PrimaryState:
    params = dict(primary_id="p1", label="Primary", state=(7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0),
                  epoch_s=0.0, hard_body_radius_m=5.0,
                  covariance=_diagonal_covariance(100.0, 0.1), covariance_validity_s=60.0)
    params.update(kw)
    return PrimaryState(**params)


def _secondary(**kw) -> CatalogObject:
    params = dict(object_id="s1", label="Secondary", object_class="debris", source=_source(),
                  state=(7.0e6, 1000.0, 0.0, 0.0, -7500.0, 0.0), epoch_s=0.0,
                  hard_body_radius_m=5.0, covariance=_diagonal_covariance(100.0, 0.1),
                  covariance_kind="covariance", covariance_validity_s=60.0)
    params.update(kw)
    return CatalogObject(**params)


def _request(entries, **config_kw) -> ScreeningRequest:
    return ScreeningRequest(request_id="r1", primary=_primary(), catalog_entries=tuple(entries),
                            config=ScreeningConfig(start_s=0.0, end_s=10.0, **config_kw))


def test_registries_declare_civil_quality_and_covariance_kinds():
    assert CATALOG_QUALITIES == ("high", "medium", "low", "unknown")
    assert set(CATALOG_SOURCE_KINDS) == {"public_catalog", "public_ephemeris", "civil_sensor_network"}
    assert COVARIANCE_KINDS == ("covariance", "nominal", "none")
    assert _source().stale_at == 3600.0
    assert _primary().covariance_kind == "covariance"
    assert _primary(covariance=None, covariance_validity_s=None).covariance_kind == "none"


def test_catalog_source_is_civil_and_quality_bounded():
    with pytest.raises(SSAContractError):  # non-civil is refused, not flagged
        _source(is_civil=False)
    with pytest.raises(SSAContractError):
        _source(source_kind="classified_feed")
    with pytest.raises(SSAContractError):
        _source(quality="excellent")
    with pytest.raises(SSAContractError):
        _source(completeness=1.2)
    with pytest.raises(SSAContractError):
        _source(max_age_s=0.0)


def test_covariance_kind_presence_and_validity_are_consistent():
    with pytest.raises(SSAContractError):  # 'none' must carry no covariance
        _secondary(covariance_kind="none")
    with pytest.raises(SSAContractError):  # 'covariance' requires a validity window
        _secondary(covariance_validity_s=None)
    with pytest.raises(SSAContractError):  # 'nominal' requires a covariance to carry
        _secondary(covariance_kind="nominal", covariance=None, covariance_validity_s=None)
    with pytest.raises(SSAContractError):  # indefinite covariance fails closed (via E24)
        _secondary(covariance=tuple(-1.0 if i == j else 0.0 for i in range(6) for j in range(6)))
    assert _secondary(covariance_kind="nominal", covariance_validity_s=None).covariance_kind == "nominal"


def test_request_refuses_mixed_frames_timescales_and_duplicate_ids():
    with pytest.raises(SSAContractError):
        _request((_secondary(frame="ECEF"),))
    with pytest.raises(SSAContractError):
        _request((_secondary(timescale="UTC"),))
    with pytest.raises(SSAContractError):
        _request((_secondary(), _secondary()))


def test_applicability_verdicts():
    verdict, reason = assess_covariance_applicability(
        covariance_kind="covariance", covariance=_diagonal_covariance(1.0, 1.0),
        tca_s=30.0, epoch_s=0.0, covariance_validity_s=60.0)
    assert (verdict, reason) == ("applicable", "")
    assert assess_covariance_applicability(
        covariance_kind="covariance", covariance=_diagonal_covariance(1.0, 1.0),
        tca_s=61.0, epoch_s=0.0, covariance_validity_s=60.0)[0] == "expired"
    assert assess_covariance_applicability(
        covariance_kind="nominal", covariance=_diagonal_covariance(1.0, 1.0),
        tca_s=0.0, epoch_s=0.0, covariance_validity_s=None)[0] == "nominal_only"
    assert assess_covariance_applicability(
        covariance_kind="none", covariance=None, tca_s=0.0, epoch_s=0.0,
        covariance_validity_s=None)[0] == "unavailable"


def test_closest_approach_is_exact_for_straight_line_motion():
    config = ScreeningConfig(start_s=0.0, end_s=10.0)
    tca, miss, rel_vel = closest_approach(_primary(), _secondary(), config)
    assert tca == pytest.approx(1000.0 / 15000.0)
    assert miss == pytest.approx((0.0, 0.0, 0.0))
    assert rel_vel == pytest.approx((0.0, -15000.0, 0.0))
    # A 100 m cross-track offset stays a 100 m miss.
    _tca, miss, _ = closest_approach(_primary(), _secondary(state=(7.0e6, 1000.0, 100.0, 0.0, -7500.0, 0.0)), config)
    assert math.dist(miss, (0.0, 0.0, 0.0)) == pytest.approx(100.0)
    # TCA before the window clamps to the window start.
    tca, _, _ = closest_approach(_primary(), _secondary(state=(7.0e6, -1000.0, 0.0, 0.0, -7500.0, 0.0)), config)
    assert tca == 0.0


def test_ric_miss_vector_places_cross_track_offset_on_cross_axis():
    ric = miss_vector_ric(_primary(), (0.0, 0.0, 100.0), 0.0)
    assert ric == pytest.approx((0.0, 0.0, 100.0))  # primary radial is +X, in-track +Y


def test_collision_probability_matches_isotropic_analytic_value():
    cov = _diagonal_covariance(100.0, 0.1)  # combined position sigma sqrt(2)*100
    pc = collision_probability(miss_vector=(0.0, 0.0, 0.0), relative_velocity=(0.0, -15000.0, 0.0),
                               primary_covariance=cov, secondary_covariance=cov,
                               hard_body_radius_m=10.0)
    assert pc == pytest.approx(1.0 - math.exp(-10.0 ** 2 / (2 * 20000.0)), rel=1e-9)
    far = collision_probability(miss_vector=(500.0, 0.0, 0.0), relative_velocity=(0.0, -15000.0, 0.0),
                                primary_covariance=cov, secondary_covariance=cov,
                                hard_body_radius_m=10.0)
    assert 0.0 <= far < pc


def test_reference_screening_publishes_typed_evidence_and_exclusions():
    rep = screen_conjunctions(reference_case(), provenance="test")
    assert rep.n_catalog_entries == 4 and rep.n_screened == 3 and rep.n_in_window == 3
    assert len(rep.encounters) == 2  # the 5 km far miss is outside the 1 km radius
    assert [x.object_id for x in rep.excluded] == ["sec-stale"]
    assert rep.excluded[0].reason == "stale_catalog"
    by_id = {e.secondary_id: e for e in rep.encounters}
    close = by_id["sec-close"]
    assert close.miss_distance_m == pytest.approx(0.0)
    assert close.pc_applicable and close.collision_probability > 0.0
    assert close.flagged and close.encounter_plane_sigmas_m == pytest.approx((math.sqrt(20000.0),) * 2)
    assert close.catalog_quality == "high"
    nominal = by_id["sec-nominal"]
    assert nominal.miss_distance_m == pytest.approx(100.0)
    assert not nominal.pc_applicable and nominal.collision_probability is None
    assert nominal.secondary_covariance_applicability == "nominal_only"
    assert "nominal" in nominal.pc_reason and nominal.encounter_plane_sigmas_m is None
    assert "dynamics_model" in rep.not_modelled and "covariance_propagation" in rep.not_modelled


def test_expired_covariance_withholds_pc_but_keeps_geometric_evidence():
    # Secondary state epoch 0 with validity 0.01 s; TCA is ~0.067 s, outside it.
    rep = screen_conjunctions(_request((_secondary(covariance_validity_s=0.01),)))
    assert len(rep.encounters) == 1
    (encounter,) = rep.encounters
    assert encounter.miss_distance_m == pytest.approx(0.0)
    assert encounter.secondary_covariance_applicability == "expired"
    assert not encounter.pc_applicable and encounter.collision_probability is None
    assert encounter.flagged  # geometric overlap still flags


def test_no_covariance_secondary_is_unavailable_not_nominal():
    rep = screen_conjunctions(_request((_secondary(covariance=None, covariance_kind="none",
                                                   covariance_validity_s=None),)))
    (encounter,) = rep.encounters
    assert encounter.secondary_covariance_applicability == "unavailable"
    assert not encounter.pc_applicable


def test_schema_round_trips_request_and_report_and_rejects_tampering():
    req = reference_case()
    assert ScreeningRequest.from_dict(json.loads(json.dumps(req.to_dict()))) == req
    rep = screen_conjunctions(req)
    assert ScreeningReport.from_dict(json.loads(json.dumps(rep.to_dict()))) == rep
    tampered = rep.to_dict(); tampered["encounters"][0]["collision_probability"] = 0.5
    with pytest.raises(SSAContractError):  # Pc present but flagged/miss re-derivation disagrees? use pc_reason
        tampered["encounters"][0]["pc_reason"] = "forged"
        ScreeningReport.from_dict(tampered)
    bad_counts = rep.to_dict(); bad_counts["n_screened"] = 99
    with pytest.raises(SSAContractError):
        ScreeningReport.from_dict(bad_counts)


def test_primary_composes_from_e24_estimation_artifact():
    from orbitopt.od.estimation import estimate_batch, reference_case as od_reference_case

    stage, observations, _truth = od_reference_case()
    artifact = estimate_batch(stage, observations)
    primary = PrimaryState.from_estimation_artifact(
        artifact, primary_id="od-primary", label="OD estimate",
        hard_body_radius_m=5.0, covariance_validity_s=60.0)
    assert primary.state == artifact.state
    assert primary.covariance == artifact.covariance
    assert primary.frame == stage.frame and primary.timescale == stage.timescale
    assert primary.epoch_s == stage.start_s


def test_planner_capability_derives_from_registries():
    report = capability_report()
    assert report["source_kinds"] == list(CATALOG_SOURCE_KINDS)
    assert report["covariance_kinds"] == list(COVARIANCE_KINDS)
    assert report["screening_method"] == "linear_closest_approach"
    assert report["pc_requires_both_covariances_applicable"] is True
    assert report["covariance_propagation_modelled"] is False
    check_request_supported(reference_case())  # does not raise
    with pytest.raises(SSAContractError):
        from orbitopt.ssa.planner import SsaCapability
        check_request_supported(reference_case(),
                                SsaCapability(source_kinds=("public_ephemeris",)))


def test_empty_catalog_screens_to_an_auditable_negative():
    rep = screen_conjunctions(_request(()))
    assert rep.encounters == () and rep.n_catalog_entries == 0 and rep.n_screened == 0
