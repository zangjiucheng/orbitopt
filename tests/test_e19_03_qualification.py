"""E19-03: qualification of trajectory and launch-window search (#560).

The grid search must account for every (departure, TOF) point, frozen
observables and ``assess_candidate`` must agree with an independent
reference re-implementation, refining the grid must not lose feasible
points or worsen the best C3, and the failure modes -- epoch
boundaries, infeasible windows, arrival failures -- must be recorded
as results, not raised.
"""
from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest

from orbitopt.astro import qualification as q
from orbitopt.astro.qualification import (
    EvaluatorObservables,
    QualificationError,
    build_grid_points,
    compare_assessments,
    compare_frozen_observables,
    launch_window_search_from_document,
    qualify_grid_resolution,
    qualify_launch_window,
    qualification_report_from_document,
    reference_assessment,
    reference_observables,
    search_launch_window,
)
from orbitopt.astro.transfer import (
    ArrivalConstraints,
    Constraints,
    DepartureConstraints,
    Epoch,
    EpochWindow,
    Observable,
    TransferCandidate,
    TransferConstraints,
    preset_request,
)

MARS_PERIAPSIS = 3389.5 + 500.0  # preset aim point: 500 km altitude


def _request(dep_start="2026-09-01", dep_end="2027-02-01",
             arr_start="2026-12-01", arr_end="2028-02-01",
             min_tof=130.0, max_tof=320.0, **constraint_overrides):
    base = preset_request()
    constraints = Constraints(
        departure=DepartureConstraints(**constraint_overrides.get("departure", {})),
        arrival=ArrivalConstraints(**constraint_overrides.get("arrival", {})),
        transfer=TransferConstraints(min_tof_days=min_tof, max_tof_days=max_tof,
                                     **constraint_overrides.get("transfer", {})),
    )
    return replace(
        base,
        departure_window=EpochWindow(Epoch.from_iso_utc(dep_start),
                                     Epoch.from_iso_utc(dep_end), kind="departure"),
        arrival_window=EpochWindow(Epoch.from_iso_utc(arr_start),
                                   Epoch.from_iso_utc(arr_end), kind="arrival"),
        constraints=constraints,
    )


def _candidate(cid="cand-1", **overrides):
    kwargs = dict(candidate_id=cid, request_id="earth-mars",
                  departure_epoch=Epoch.from_iso_utc("2026-09-01"), tof_days=200.0,
                  departure_vinf_km_s=3.6, arrival_vinf_km_s=2.9,
                  delta_v_km_s=0.1, arrival_periapsis_km=MARS_PERIAPSIS)
    kwargs.update(overrides)
    return TransferCandidate(**kwargs)


class ConstantEvaluator:
    """Feasible everywhere unless told otherwise."""

    def __init__(self, **overrides):
        self.overrides = overrides

    def evaluate(self, request, departure_epoch, tof_days):
        kwargs = dict(departure_vinf_km_s=3.5, arrival_vinf_km_s=3.0,
                      delta_v_km_s=0.1, arrival_periapsis_km=MARS_PERIAPSIS)
        kwargs.update(self.overrides)
        return EvaluatorObservables(**kwargs)


def _qualify_kwargs():
    return dict(coarse_departure_step_days=61.0, coarse_tof_step_days=95.0,
                fine_departure_step_days=61.0, fine_tof_step_days=95.0)


# --- the grid --------------------------------------------------------------

def test_grid_walks_from_inclusive_start_and_stops_at_last_point_inside():
    req = preset_request()  # 153-day departure window, TOF 130..320
    grid = build_grid_points(req, departure_step_days=60.0, tof_step_days=95.0)
    departures = {epoch.mjd2000_utc for epoch, _ in grid}
    tofs = {tof for _, tof in grid}
    start = req.departure_window.start.mjd2000_utc
    assert departures == {start, start + 60.0, start + 120.0}  # 180 is past the end
    assert tofs == {130.0, 225.0, 320.0}  # max included when the step divides the range
    assert len(grid) == 3 * 3


def test_grid_rejects_oversized_step_and_open_tof_bounds():
    req = preset_request()
    with pytest.raises(QualificationError):
        build_grid_points(req, departure_step_days=154.0, tof_step_days=95.0)
    with pytest.raises(QualificationError):
        build_grid_points(req, departure_step_days=61.0, tof_step_days=191.0)
    open_tof = replace(req, constraints=Constraints())
    with pytest.raises(QualificationError):
        build_grid_points(open_tof, departure_step_days=61.0, tof_step_days=95.0)


# --- the search --------------------------------------------------------------

def test_search_partitions_feasible_infeasible_and_picks_cheapest():
    class TofDependent:
        def evaluate(self, request, departure_epoch, tof_days):
            # Short arcs break the departure v_inf bound; long arcs do not.
            vinf = 7.0 if tof_days < 200.0 else 3.5
            return EvaluatorObservables(vinf, 3.0, 0.1, MARS_PERIAPSIS)

    search = search_launch_window(preset_request(), TofDependent(),
                                  departure_step_days=61.0, tof_step_days=95.0)
    assert search.n_points == 9
    assert search.n_feasible + search.n_infeasible + search.n_arrival_failures == 9
    assert search.n_feasible == 6 and search.n_infeasible == 3
    assert [p.candidate.candidate_id for p in search.points] == \
        [f"grid-{i:04d}" for i in range(9)]
    assert search.best_feasible.c3_km2_s2 == pytest.approx(3.5 ** 2)
    assert all(p.status == "feasible" for p in search.points if p.tof_days >= 200.0)
    assert all(p.status == "infeasible" for p in search.points if p.tof_days < 200.0)


def test_plain_callable_evaluator_accepted():
    search = search_launch_window(
        preset_request(),
        lambda req, epoch, tof: EvaluatorObservables(3.5, 3.0, 0.1, MARS_PERIAPSIS),
        departure_step_days=61.0, tof_step_days=95.0)
    assert search.n_feasible == 9


def test_evaluator_observables_validation():
    with pytest.raises(QualificationError):
        EvaluatorObservables(-1.0, 3.0, 0.1, MARS_PERIAPSIS)
    with pytest.raises(QualificationError):
        EvaluatorObservables(3.5, 3.0, 0.1, MARS_PERIAPSIS, departure_dla_deg=91.0)


# --- independent reference ---------------------------------------------------

def test_reference_observables_recomputed_from_raw_fields():
    candidate = _candidate()
    ref = reference_observables(candidate, preset_request())
    assert ref.c3_km2_s2 == pytest.approx(3.6 ** 2)
    assert ref.arrival_mjd2000_utc == pytest.approx(
        candidate.departure_epoch.mjd2000_utc + 200.0)
    assert ref.arrival_epoch == candidate.arrival_epoch
    assert ref.periapsis_altitude_km == pytest.approx(500.0)


@pytest.mark.parametrize("overrides", [
    {},  # feasible
    {"departure_vinf_km_s": 7.0},  # C3 and v_inf bounds
    {"tof_days": 100.0},  # below min TOF
    {"tof_days": 400.0},  # above max TOF
    {"arrival_vinf_km_s": 7.0},
    {"arrival_periapsis_km": 3389.5 + 50.0},  # below 100 km altitude floor
    {"departure_epoch": Epoch.from_iso_utc("2026-08-01")},  # before departure window
    {"departure_epoch": Epoch.from_iso_utc("2027-03-01")},  # after departure window
])
def test_reference_assessment_agrees_with_assess_candidate(overrides):
    candidate = _candidate(**overrides)
    assert compare_assessments(candidate, preset_request())
    reference = reference_assessment(candidate, preset_request())
    assert reference.feasible == (not overrides)


def test_reference_assessment_catches_multi_violation_candidate():
    candidate = _candidate(departure_vinf_km_s=7.0, arrival_vinf_km_s=7.0,
                           arrival_periapsis_km=3389.5 + 10.0)
    reference = reference_assessment(candidate, preset_request())
    assert {v.constraint for v in reference.violations} == {
        "departure.max_c3_km2_s2", "departure.max_vinf_km_s",
        "arrival.max_vinf_km_s", "arrival.min_periapsis_altitude_km"}
    assert compare_assessments(candidate, preset_request())


def test_frozen_observables_agree_with_reference_by_default():
    candidate = _candidate(observables=(
        Observable("departure_c3_km2_s2", 3.6 ** 2, "km^2/s^2"),
        Observable("time_of_flight_days", 200.0, "d"),
        Observable("arrival_periapsis_km", MARS_PERIAPSIS, "km"),
    ))
    assert compare_frozen_observables(candidate, preset_request()) == ()


def test_frozen_observable_drift_caught_when_tolerance_tightened():
    # Within the contract's 1e-9 parse tolerance, so the candidate
    # constructs; tighter than 1e-9 qualification tolerance flags it.
    frozen_c3 = 3.6 ** 2 * (1.0 + 1e-10)
    candidate = _candidate(observables=(
        Observable("departure_c3_km2_s2", frozen_c3, "km^2/s^2"),))
    assert compare_frozen_observables(candidate, preset_request()) == ()
    mismatches = compare_frozen_observables(candidate, preset_request(), rtol=1e-12)
    assert len(mismatches) == 1
    assert mismatches[0].name == "departure_c3_km2_s2"
    assert mismatches[0].frozen == pytest.approx(frozen_c3)
    assert mismatches[0].reference == pytest.approx(3.6 ** 2)


# --- epoch boundaries ---------------------------------------------------------

def test_epoch_boundaries_are_inclusive_at_both_ends():
    # Arrival window is exactly [dep_start + min_tof, dep_end + max_tof].
    req = _request(dep_start="2026-09-01", dep_end="2026-09-11",
                   arr_start="2027-01-09", arr_end="2027-01-29",
                   min_tof=130.0, max_tof=140.0)
    search = search_launch_window(req, ConstantEvaluator(),
                                  departure_step_days=10.0, tof_step_days=10.0)
    assert search.n_points == 4
    assert search.n_feasible == 4  # corners land exactly on window ends
    # One epsilon outside either departure or arrival end fails, in
    # both implementations.
    outside_dep = _candidate(departure_epoch=req.departure_window.start.plus_days(-0.001),
                             tof_days=130.0)
    # Departure before its window also puts the arrival before its
    # window (arrival start is departure start + min_tof here).
    assert [v.constraint for v in reference_assessment(outside_dep, req).violations] \
        == ["departure_window", "arrival_window"]
    assert compare_assessments(outside_dep, req)
    outside_arr = _candidate(departure_epoch=req.departure_window.end,
                             tof_days=140.001)
    # Pushing past the arrival end via TOF also breaks the TOF bound.
    assert [v.constraint for v in reference_assessment(outside_arr, req).violations] \
        == ["transfer.max_tof_days", "arrival_window"]
    assert compare_assessments(outside_arr, req)


def test_constraint_bounds_are_strictly_greater_only():
    # actual == limit passes in both implementations (preset: max_vinf 6, max_c3 36).
    at_limit = _candidate(departure_vinf_km_s=6.0, arrival_vinf_km_s=6.0)
    assert reference_assessment(at_limit, preset_request()).feasible
    assert compare_assessments(at_limit, preset_request())
    above = _candidate(departure_vinf_km_s=6.001)
    assert not reference_assessment(above, preset_request()).feasible
    assert compare_assessments(above, preset_request())


# --- grid resolution ----------------------------------------------------------

def test_grid_resolution_passes_for_deterministic_evaluator():
    class LaterIsCheaper:
        def evaluate(self, request, departure_epoch, tof_days):
            days = departure_epoch.mjd2000_utc - request.departure_window.start.mjd2000_utc
            return EvaluatorObservables(3.5 - 0.001 * days, 3.0, 0.1, MARS_PERIAPSIS)

    report = qualify_grid_resolution(
        preset_request(), LaterIsCheaper(),
        coarse_departure_step_days=60.0, coarse_tof_step_days=95.0,
        fine_departure_step_days=30.0, fine_tof_step_days=47.5)
    assert report.passed
    assert report.coarse_points_subset_of_fine
    assert report.feasible_count_monotonic
    assert report.best_cost_nonworsening
    assert report.best_cost_improvement >= 0.0
    assert report.fine.n_points > report.coarse.n_points


def test_grid_resolution_requires_fine_steps_to_divide_coarse():
    with pytest.raises(QualificationError):
        qualify_grid_resolution(preset_request(), ConstantEvaluator(),
                                coarse_departure_step_days=60.0, coarse_tof_step_days=95.0,
                                fine_departure_step_days=40.0, fine_tof_step_days=47.5)


def test_grid_resolution_catches_a_fine_grid_that_loses_the_best_arc():
    class Degrading:
        """Every successive evaluation is dearer: the fine grid runs
        after the coarse grid, so it must look worse."""

        def __init__(self):
            self.calls = 0

        def evaluate(self, request, departure_epoch, tof_days):
            self.calls += 1
            return EvaluatorObservables(min(5.9, 3.0 + 0.05 * self.calls),
                                        3.0, 0.1, MARS_PERIAPSIS)

    report = qualify_grid_resolution(
        preset_request(), Degrading(),
        coarse_departure_step_days=61.0, coarse_tof_step_days=95.0,
        fine_departure_step_days=61.0, fine_tof_step_days=95.0)
    assert report.coarse_points_subset_of_fine
    assert not report.best_cost_nonworsening
    assert not report.passed


# --- infeasible windows ---------------------------------------------------------

def test_infeasible_window_is_a_result_not_an_error():
    # Arrival window ends before departure + min_tof: no grid point can
    # land inside it, at either resolution.
    req = _request(arr_start="2026-12-01", arr_end="2026-12-15")
    search = search_launch_window(req, ConstantEvaluator(),
                                  departure_step_days=61.0, tof_step_days=95.0)
    assert search.n_feasible == 0 and search.n_infeasible == 9
    assert search.best_feasible is None and search.best_c3 is None
    report = qualify_launch_window(req, ConstantEvaluator(), **_qualify_kwargs())
    assert report.passed  # consistently infeasible qualifies as infeasible
    assert report.grid_resolution.fine.n_feasible == 0


def test_all_points_infeasible_by_evaluator_is_also_a_result():
    search = search_launch_window(
        preset_request(), ConstantEvaluator(departure_vinf_km_s=7.0),
        departure_step_days=61.0, tof_step_days=95.0)
    assert search.n_feasible == 0
    assert all(p.status == "infeasible" for p in search.points)


# --- arrival failures -----------------------------------------------------------

def test_arrival_failure_records_the_point_and_the_search_continues():
    class Flaky:
        def evaluate(self, request, departure_epoch, tof_days):
            if tof_days == 225.0:
                raise RuntimeError("arrival solver diverged")
            if departure_epoch.mjd2000_utc == request.departure_window.end.mjd2000_utc:
                return None  # unusable result: also an arrival failure
            return EvaluatorObservables(3.5, 3.0, 0.1, MARS_PERIAPSIS)

    search = search_launch_window(preset_request(), Flaky(),
                                  departure_step_days=51.0, tof_step_days=95.0)
    assert search.n_points == 12
    assert search.n_arrival_failures == 6  # 4 at tof 225 + 2 at departure end
    assert search.n_feasible == 6
    failures = [p for p in search.points if p.status == "arrival_failure"]
    assert all(p.candidate is None and p.assessment is None and p.error for p in failures)
    assert any("arrival solver diverged" in p.error for p in failures)
    assert any("EvaluatorObservables" in p.error for p in failures)
    report = qualify_launch_window(preset_request(), Flaky(), **_qualify_kwargs())
    assert report.passed
    assert len(report.observable_checks) == 6  # failure points have no candidate to check


# --- aggregate report -------------------------------------------------------------

def test_qualify_launch_window_passes_and_checks_every_fine_point():
    report = qualify_launch_window(preset_request(), ConstantEvaluator(), **_qualify_kwargs())
    assert report.passed
    assert report.grid_resolution.passed
    assert len(report.observable_checks) == 9
    assert len(report.assessment_checks) == 9
    assert all(c.passed for c in report.observable_checks)
    assert all(c.agreed for c in report.assessment_checks)


def test_qualification_report_round_trips_and_rejects_tampering():
    report = qualify_launch_window(preset_request(), ConstantEvaluator(), **_qualify_kwargs())
    doc = report.to_document()
    json.dumps(doc, allow_nan=False)  # strict JSON, like the contract
    restored = qualification_report_from_document(copy.deepcopy(doc))
    assert restored == report

    tampered = copy.deepcopy(doc)
    tampered["passed"] = False
    with pytest.raises(QualificationError):
        qualification_report_from_document(tampered)
    tampered = copy.deepcopy(doc)
    tampered["schema_version"] = "2.0"
    with pytest.raises(QualificationError):
        qualification_report_from_document(tampered)


def test_launch_window_search_round_trips():
    search = search_launch_window(preset_request(), ConstantEvaluator(),
                                  departure_step_days=61.0, tof_step_days=95.0)
    doc = search.to_document()
    json.dumps(doc, allow_nan=False)
    assert launch_window_search_from_document(copy.deepcopy(doc)) == search


def test_exports():
    from orbitopt.astro import (
        EvaluatorObservables as ExportedEvaluator,
        QualificationReport as ExportedReport,
        qualify_launch_window as exported,
    )
    assert ExportedEvaluator is EvaluatorObservables
    assert ExportedReport is q.QualificationReport
    assert exported is qualify_launch_window


def test_grid_resolution_non_dyadic_step_ratios_pass_subset_check():
    report = qualify_grid_resolution(
        preset_request(), ConstantEvaluator(),
        coarse_departure_step_days=153.0 / 3.0, coarse_tof_step_days=19.0 / 3.0 * 5.0,
        fine_departure_step_days=153.0 / 9.0, fine_tof_step_days=19.0 / 9.0 * 5.0)
    assert report.passed
    assert report.coarse_points_subset_of_fine


def test_search_rejects_bad_evaluator_prefix_and_divides():
    with pytest.raises(QualificationError):
        search_launch_window(preset_request(), 123,
                             departure_step_days=61.0, tof_step_days=95.0)
    with pytest.raises(QualificationError):
        search_launch_window(preset_request(), ConstantEvaluator(),
                             departure_step_days=61.0, tof_step_days=95.0,
                             candidate_id_prefix="---")
    with pytest.raises(QualificationError):
        qualify_grid_resolution(preset_request(), ConstantEvaluator(),
                                coarse_departure_step_days=60.0, coarse_tof_step_days=95.0,
                                fine_departure_step_days=0.0, fine_tof_step_days=47.5)


def test_reference_assessment_fails_closed_on_missing_dla_and_inclination():
    req_dla = _request(departure={"max_dla_deg": 30.0})
    with pytest.raises(QualificationError, match="departure_dla_deg"):
        reference_assessment(_candidate(departure_dla_deg=None), req_dla)
    req_inc = _request(transfer={"max_inclination_deg": 5.0})
    with pytest.raises(QualificationError, match="max_inclination_deg"):
        reference_assessment(_candidate(), req_inc)


def test_qualification_report_rejects_tampered_flags_and_stripped_checks():
    report = qualify_launch_window(preset_request(), ConstantEvaluator(), **_qualify_kwargs())
    base = report.to_document()
    # 1. Stripping observable_checks or assessment_checks must be rejected
    tampered = copy.deepcopy(base)
    tampered["observable_checks"] = []
    with pytest.raises(QualificationError):
        qualification_report_from_document(tampered)
    tampered = copy.deepcopy(base)
    tampered["assessment_checks"] = []
    with pytest.raises(QualificationError):
        qualification_report_from_document(tampered)
    # 2. Tampering with AssessmentCheck.agreed must be rejected
    tampered = copy.deepcopy(base)
    tampered["assessment_checks"][0]["agreed"] = False
    tampered["passed"] = False
    with pytest.raises(QualificationError):
        qualification_report_from_document(tampered)
    # 3. Tampering with GridResolutionReport flags must be rejected
    tampered = copy.deepcopy(base)
    tampered["grid_resolution"]["coarse_points_subset_of_fine"] = False
    tampered["grid_resolution"]["passed"] = False
    tampered["passed"] = False
    with pytest.raises(QualificationError):
        qualification_report_from_document(tampered)
    # 4. Tampering with assessment.feasible on a search point must be rejected
    tampered = copy.deepcopy(base)
    tampered["grid_resolution"]["fine"]["points"][0]["assessment"]["feasible"] = False
    with pytest.raises(QualificationError):
        qualification_report_from_document(tampered)
