"""E19-01: the Interplanetary Transfer Contract (task #558).

The contract is only worth having if it bites: windows inclusive at
both ends, epochs that refuse ephemeris seconds, frames that fail
closed, derived quantities recomputed (a lying document is rejected),
and candidates assessed against every binding constraint.
"""
from __future__ import annotations

import copy
import json
import math

import pytest

from orbitopt.astro import transfer as t
from orbitopt.astro.transfer import (
    Constraints,
    DepartureConstraints,
    Epoch,
    EpochWindow,
    Observable,
    TransferBody,
    TransferCandidate,
    TransferConstraints,
    TransferContractError,
    TransferFrame,
    TransferRequest,
    assess_candidate,
    document_to_json_text,
    observable_applicable,
    preset_request,
)


def _candidate(**overrides):
    kwargs = dict(candidate_id="cand-1", request_id="earth-mars",
                  departure_epoch=Epoch.from_iso_utc("2026-09-01"), tof_days=200.0,
                  departure_vinf_km_s=3.6, arrival_vinf_km_s=2.9,
                  delta_v_km_s=0.1, arrival_periapsis_km=3889.5)
    kwargs.update(overrides)
    return TransferCandidate(**kwargs)


def _request(**overrides):
    kwargs = dict(request_id="req-1", origin="earth", destination="mars",
                  departure_window=EpochWindow(Epoch.from_iso_utc("2026-09-01"),
                                               Epoch.from_iso_utc("2027-02-01"),
                                               kind="departure"),
                  arrival_window=EpochWindow(Epoch.from_iso_utc("2026-12-01"),
                                             Epoch.from_iso_utc("2028-02-01"),
                                             kind="arrival"),
                  heliocentric_frame=TransferFrame.heliocentric_eclipj2000(),
                  departure_frame=TransferFrame.body_centred("earth"),
                  arrival_frame=TransferFrame.body_centred("mars"))
    kwargs.update(overrides)
    return TransferRequest(**kwargs)


# --- epochs ---------------------------------------------------------------

def test_epoch_round_trips_through_tdb_seconds():
    e = Epoch.from_iso_utc("2026-09-01T12:00:00Z")
    assert Epoch.from_tdb_seconds(e.to_tdb_seconds()).mjd2000_utc == pytest.approx(
        e.mjd2000_utc, abs=1e-6)
    assert e.to_iso_utc() == "2026-09-01T12:00:00Z"


def test_epoch_rejects_ephemeris_seconds_and_non_utc():
    with pytest.raises(TransferContractError):
        Epoch(1.0e9)  # TDB seconds since J2000, not MJD2000 days
    with pytest.raises(TransferContractError):
        Epoch.from_iso_utc("2026-09-01T12:00:00+02:00")


def test_epoch_plus_days_is_the_arrival_arithmetic():
    assert Epoch.from_iso_utc("2026-09-01").plus_days(200.0) == Epoch(9940.0)


# --- frames ---------------------------------------------------------------

def test_frame_discipline():
    assert TransferFrame.heliocentric_eclipj2000().heliocentric
    assert TransferFrame.body_centred("earth").inertial
    assert not TransferFrame("IAU_BODY_FIXED", "earth").inertial
    with pytest.raises(TransferContractError):
        TransferFrame("IAU_BODY_FIXED", "sun")
    with pytest.raises(TransferContractError):
        TransferFrame("EQUATORIAL", "earth")


def test_request_rejects_rotating_or_miscentred_frames():
    with pytest.raises(TransferContractError):
        _request(departure_frame=TransferFrame("IAU_BODY_FIXED", "earth"))
    with pytest.raises(TransferContractError):
        _request(arrival_frame=TransferFrame.body_centred("earth"))  # Mars state on Earth
    with pytest.raises(TransferContractError):
        _request(heliocentric_frame=TransferFrame("GCRS", "sun"))


def test_unqualified_pair_and_same_body_rejected():
    with pytest.raises(TransferContractError, match="not qualified"):
        _request(origin="mars", destination="earth")
    with pytest.raises(TransferContractError):
        _request(destination="earth")


# --- windows --------------------------------------------------------------

def test_window_inclusive_and_grid():
    w = EpochWindow(Epoch(100.0), Epoch(110.0), grid_step_days=3.0, kind="departure")
    assert w.contains(Epoch(100.0)) and w.contains(Epoch(110.0))
    assert not w.contains(Epoch(99.999))
    assert [e.mjd2000_utc for e in w.grid_epochs()] == [100.0, 103.0, 106.0, 109.0]
    with pytest.raises(TransferContractError):
        EpochWindow(Epoch(110.0), Epoch(100.0))
    with pytest.raises(TransferContractError):
        EpochWindow(Epoch(100.0), Epoch(110.0), grid_step_days=11.0)
    with pytest.raises(TransferContractError):
        EpochWindow(Epoch(100.0), Epoch(110.0)).grid_epochs()


def test_constraints_reject_empty_tof_interval():
    with pytest.raises(TransferContractError):
        TransferConstraints(min_tof_days=320.0, max_tof_days=130.0)


# --- observables ----------------------------------------------------------

def test_observable_registry_bites():
    assert observable_applicable("departure_c3_km2_s2", "departure")
    assert not observable_applicable("departure_c3_km2_s2", "arrival")
    with pytest.raises(TransferContractError):
        Observable("departure_c3_km2_s2", 12.96, "km/s")  # wrong unit
    with pytest.raises(TransferContractError):
        Observable("departure_c3_km2_s2", 12.96, "km^2/s^2", stage="arrival")
    with pytest.raises(TransferContractError):
        Observable("range_rate_km_s", 1.0, "km/s")  # unknown name
    with pytest.raises(TransferContractError):
        _candidate(observables=(Observable("departure_vinf_km_s", 9.9, "km/s"),))


# --- request / candidate documents ----------------------------------------

def test_preset_round_trips_through_strict_json():
    req = preset_request()
    assert req.origin_body == TransferBody("earth", 398600.435513, 6378.137)
    assert req.destination_body.radius_km == 3389.5
    doc = json.loads(document_to_json_text(req.to_document()))
    assert TransferRequest.from_document(doc) == req


def test_candidate_derived_quantities_round_trip_and_are_recomputed():
    cand = _candidate()
    assert cand.arrival_epoch == Epoch(9940.0)
    assert cand.c3_km2_s2 == pytest.approx(3.6 ** 2)
    doc = cand.to_document()
    assert TransferCandidate.from_document(doc) == cand
    lying = copy.deepcopy(doc)
    lying["c3_km2_s2"] += 0.1
    with pytest.raises(TransferContractError, match="c3_km2_s2"):
        TransferCandidate.from_document(lying)
    lying = copy.deepcopy(doc)
    lying["arrival_epoch_mjd2000_utc"] += 1.0
    with pytest.raises(TransferContractError, match="arrival_epoch"):
        TransferCandidate.from_document(lying)


def test_request_document_rejects_tampered_body_constants():
    doc = preset_request().to_document()
    doc["origin"]["gm_km3_s2"] = 398600.0
    with pytest.raises(TransferContractError, match="cited BODIES registry"):
        TransferRequest.from_document(doc)


def test_documents_reject_wrong_version_and_kind():
    doc = preset_request().to_document()
    doc["schema_version"] = "2.0"
    with pytest.raises(TransferContractError):
        TransferRequest.from_document(doc)
    doc = preset_request().to_document()
    doc["artifact_kind"] = "transfer_candidate"
    with pytest.raises(TransferContractError):
        TransferRequest.from_document(doc)
    doc = preset_request().to_document()
    doc["bogus"] = True
    with pytest.raises(TransferContractError):
        TransferRequest.from_document(doc)  # additionalProperties: false


def test_document_to_json_text_refuses_non_finite():
    with pytest.raises(ValueError):
        document_to_json_text({"x": math.inf})


# --- assessment -----------------------------------------------------------

def test_assess_candidate_feasible_and_each_binding_constraint():
    req = preset_request()
    assert assess_candidate(_candidate(), req).feasible

    cases = [
        (_candidate(departure_epoch=Epoch.from_iso_utc("2026-08-01")), "departure_window"),
        (_candidate(tof_days=100.0), "transfer.min_tof_days"),
        (_candidate(tof_days=400.0), "transfer.max_tof_days"),
        (_candidate(departure_vinf_km_s=6.5), "departure.max_vinf_km_s"),
        (_candidate(departure_vinf_km_s=6.5), "departure.max_c3_km2_s2"),
        (_candidate(arrival_vinf_km_s=6.5), "arrival.max_vinf_km_s"),
        (_candidate(arrival_periapsis_km=3389.5 + 50.0), "arrival.min_periapsis_altitude_km"),
    ]
    # Arrival-window violation needs a narrow arrival window: under the
    # preset, min TOF 130 d from the earliest departure always lands
    # inside it, so use a custom request whose arrival window closes
    # before this candidate arrives.
    narrow = _request(request_id="earth-mars", constraints=Constraints(),
                      arrival_window=EpochWindow(Epoch.from_iso_utc("2026-12-01"),
                                                 Epoch.from_iso_utc("2027-01-01"),
                                                 kind="arrival"))
    assert [v.constraint for v in assess_candidate(_candidate(), narrow).violations] == [
        "arrival_window"]
    for cand, constraint in cases:
        assessment = assess_candidate(cand, req)
        assert not assessment.feasible
        assert constraint in [v.constraint for v in assessment.violations], cand

    # C3 is derived: a v_inf over the C3 bound but under the v_inf bound
    req2 = _request(request_id="earth-mars", constraints=Constraints(
        departure=DepartureConstraints(max_c3_km2_s2=10.0)))
    assessment = assess_candidate(_candidate(), req2)
    assert [v.constraint for v in assessment.violations] == ["departure.max_c3_km2_s2"]
    assert assessment.violations[0].actual == pytest.approx(12.96)


def test_assess_candidate_rejects_request_mismatch():
    with pytest.raises(TransferContractError):
        assess_candidate(_candidate(), _request(request_id="other"))


def test_assess_candidate_dla_bound():
    req = _request(request_id="earth-mars", constraints=Constraints(
        departure=DepartureConstraints(max_dla_deg=30.0)))
    cand = _candidate(departure_dla_deg=45.0)
    assert [v.constraint for v in assess_candidate(cand, req).violations] == [
        "departure.max_dla_deg"]
    assert assess_candidate(_candidate(departure_dla_deg=10.0), req).feasible
    # Binding DLA constraint must fail closed when candidate omits departure_dla_deg.
    with pytest.raises(TransferContractError, match="departure_dla_deg"):
        assess_candidate(_candidate(departure_dla_deg=None), req)


def test_assess_candidate_fails_closed_on_unassessed_inclination():
    req = _request(request_id="earth-mars", constraints=Constraints(
        transfer=TransferConstraints(max_inclination_deg=5.0)))
    with pytest.raises(TransferContractError, match="max_inclination_deg"):
        assess_candidate(_candidate(), req)


def test_window_violation_reports_violated_endpoint():
    req = preset_request()
    before = assess_candidate(_candidate(departure_epoch=req.departure_window.start.plus_days(-5.0)), req)
    v_before = next(v for v in before.violations if v.constraint == "departure_window")
    assert v_before.limit == req.departure_window.start.mjd2000_utc
    after = assess_candidate(_candidate(departure_epoch=req.departure_window.end.plus_days(5.0)), req)
    v_after = next(v for v in after.violations if v.constraint == "departure_window")
    assert v_after.limit == req.departure_window.end.mjd2000_utc


def test_epoch_from_tdb_seconds_out_of_range_and_grid_clamping():
    with pytest.raises(TransferContractError):
        Epoch.from_tdb_seconds(1.0e15)
    w = EpochWindow(Epoch(0.0), Epoch(0.3), grid_step_days=0.1, kind="departure")
    epochs = w.grid_epochs()
    assert all(w.contains(e) for e in epochs)
    assert epochs[-1] == Epoch(0.3)


def test_candidate_rejects_orphan_dla_observable_and_arrival_overflow():
    with pytest.raises(TransferContractError, match="departure_dla_deg"):
        _candidate(departure_dla_deg=None,
                   observables=(Observable("departure_dla_deg", 12.0, "deg"),))
    from orbitopt.timescales import MJD2000_MAX_UTC_DAYS
    with pytest.raises(TransferContractError):
        _candidate(departure_epoch=Epoch(float(MJD2000_MAX_UTC_DAYS)), tof_days=10.0)


def test_astro_init_preserves_frames_frame_kinds():
    import orbitopt.astro as astro
    from orbitopt.astro import frames
    assert astro.FRAME_KINDS is frames.FRAME_KINDS
    assert astro.TRANSFER_FRAME_KINDS is t.FRAME_KINDS
    assert len(astro.__all__) == len(set(astro.__all__))
