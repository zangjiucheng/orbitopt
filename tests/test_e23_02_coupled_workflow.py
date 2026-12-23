"""E23-02: compose and qualify the coupled workflow (task #568).

Covers composition under the E23-01 contracts: event-landing timelines,
the fail-closed producer sampler, topological execution through the
existing orbit/attitude/subsystem interfaces, artifact writing/loading
with digest re-check, independent qualification (analytic orbit, RK4
reference, independent attitude integrator, subsystem closure), the
uncoupled limiting cases, and Workbench/core parity.
"""
from __future__ import annotations

import json
import math

import pytest

from orbitopt.digital_twin import (
    CoupledWorkflow, Coupling, SynchronizationPolicy, TwinContractError,
    TwinEvent, TwinStage,
)
from orbitopt.digital_twin.composition import (
    CoupledRunConfig, ProducerSeries, StageBinding, build_timeline,
    circular_orbit_points, load_coupled_report, orbit_payload, run_coupled_workflow,
    topological_order, write_coupled_report,
)
from orbitopt.digital_twin.qualification import qualify_coupled_workflow
from orbitopt.subsystems import get_consumer
from orbitopt.viz.workbench import digital_twin as wb


def main_workflow(**overrides) -> CoupledWorkflow:
    params = dict(
        workflow_id="twin-1", timescale="TDB", start_s=0.0, end_s=300.0,
        stages=(
            TwinStage("orbit-1", "orbit", "propagation", 0.0, 300.0),
            TwinStage("att-1", "attitude", "pointing", 0.0, 300.0),
            TwinStage("power-1", "subsystem", "power", 0.0, 300.0),
        ),
        events=(TwinEvent("eclipse", "eclipse_entry", 120.0, discontinuity=True),),
        couplings=(
            Coupling("orbit-1", "att-1", "orbit_state"),
            Coupling("orbit-1", "power-1", "illumination"),
        ),
        sync=SynchronizationPolicy(mode="event_driven", max_step_s=30.0),
    )
    params.update(overrides)
    return CoupledWorkflow(**params)


# ------------------------------------------------------------------ timelines
def test_event_driven_timeline_lands_on_events_and_caps_step():
    wf = main_workflow()
    times = build_timeline(wf, wf.stages[0])
    assert 120.0 in times
    assert all(b - a <= 30.0 + 1e-9 for a, b in zip(times, times[1:]))
    assert times[0] == 0.0 and times[-1] == 300.0


def test_common_grid_timeline_is_uniform_and_inserts_events():
    wf = main_workflow(sync=SynchronizationPolicy(mode="common_grid", max_step_s=25.0))
    times = build_timeline(wf, wf.stages[0])
    assert 120.0 in times and times[0] == 0.0 and times[-1] == 300.0
    assert all(b - a <= 25.0 + 1e-9 for a, b in zip(times, times[1:]))


def test_topological_order_producers_first_regardless_of_declaration():
    wf = CoupledWorkflow(
        workflow_id="order", timescale="TDB", start_s=0.0, end_s=60.0,
        stages=(TwinStage("att-1", "attitude", "hold", 0.0, 60.0),
                TwinStage("orbit-1", "orbit", "propagation", 0.0, 60.0)),
        couplings=(Coupling("orbit-1", "att-1", "orbit_state"),))
    assert [s.stage_id for s in topological_order(wf)] == ["orbit-1", "att-1"]


# ------------------------------------------------------------------ sampler
def _series() -> ProducerSeries:
    return ProducerSeries("p", "orbit", (
        (0.0, {"orbit_state": {"t_s": 0.0, "x": 0.0}}),
        (10.0, {"orbit_state": {"t_s": 10.0, "x": 10.0}})))


def test_sampler_exact_linear_and_left_hold():
    coupling = Coupling("p", "c", "orbit_state")
    assert _series().sample_at(10.0, coupling=coupling,
                               policy=SynchronizationPolicy(max_step_s=10.0))["x"] == 10.0
    assert _series().sample_at(2.5, coupling=coupling,
                               policy=SynchronizationPolicy(max_step_s=10.0,
                                                            sync_tolerance_s=9.0))["x"] == 2.5
    assert _series().sample_at(2.5, coupling=coupling,
                               policy=SynchronizationPolicy(max_step_s=10.0,
                                                            interpolation="left_hold"))["x"] == 0.0


def test_sampler_refuses_extrapolation_chord_and_stale():
    coupling = Coupling("p", "c", "orbit_state")
    policy = SynchronizationPolicy(max_step_s=10.0)
    with pytest.raises(TwinContractError, match="extrapolation"):
        _series().sample_at(20.0, coupling=coupling, policy=policy)
    with pytest.raises(TwinContractError, match="chord"):
        _series().sample_at(5.0, coupling=coupling, policy=policy, discontinuity_times=[5.0])
    with pytest.raises(TwinContractError, match="non-causal|stale"):
        _series().sample_at(9.0, coupling=Coupling("p", "c", "orbit_state",
                                                   max_staleness_s=1.0), policy=policy)
    # left_hold is the pre-event state across a discontinuity: allowed.
    assert _series().sample_at(5.0, coupling=coupling,
                               policy=SynchronizationPolicy(max_step_s=10.0,
                                                            interpolation="left_hold"),
                               discontinuity_times=[5.0])["x"] == 0.0


# ------------------------------------------------------------------ coupled run
def test_coupled_run_produces_one_artifact_per_stage_with_manifest():
    report = run_coupled_workflow(main_workflow())
    assert sorted(report.stage_artifacts) == ["att-1", "orbit-1", "power-1"]
    report.manifest.check_against(main_workflow())
    assert report.stage_artifacts["orbit-1"]["kind"] == "orbit"
    assert report.stage_artifacts["att-1"]["history"]["stage_id"] == "att-1"
    assert report.stage_artifacts["power-1"]["model_id"] == "lumped-solar-power"
    assert len(report.stage_artifacts["power-1"]["series_digest"]) == 64
    # The discontinuity instant is sampled, not stepped over.
    assert 120.0 in [s["t_s"] for s in report.stage_artifacts["orbit-1"]["samples"]]


def test_write_and_load_round_trip_and_digest_tamper_refused(tmp_path):
    report = run_coupled_workflow(main_workflow())
    write_coupled_report(report, tmp_path)
    assert load_coupled_report(tmp_path).digest == report.digest
    doc = json.loads((tmp_path / "coupled-run.json").read_text())
    doc["stage_artifacts"]["power-1"]["series_digest"] = "0" * 64
    (tmp_path / "coupled-run.json").write_text(json.dumps(doc))
    with pytest.raises(TwinContractError, match="digest mismatch"):
        load_coupled_report(tmp_path)


def test_pointing_and_subsystem_stages_require_orbit_coupling():
    with pytest.raises(TwinContractError, match="needs a Coupling"):
        run_coupled_workflow(CoupledWorkflow(
            workflow_id="bad", timescale="TDB", start_s=0.0, end_s=10.0,
            stages=(TwinStage("a", "attitude", "pointing", 0.0, 10.0),), couplings=()))
    with pytest.raises(TwinContractError, match="needs a Coupling"):
        run_coupled_workflow(CoupledWorkflow(
            workflow_id="bad", timescale="TDB", start_s=0.0, end_s=10.0,
            stages=(TwinStage("p", "subsystem", "power", 0.0, 10.0),), couplings=()))


def test_slew_binding_drives_final_attitude():
    wf = CoupledWorkflow(workflow_id="slew", timescale="TDB", start_s=0.0, end_s=30.0,
                         stages=(TwinStage("att-1", "attitude", "slew", 0.0, 30.0),),
                         couplings=())
    target = (math.cos(math.pi / 4), 0.0, 0.0, math.sin(math.pi / 4))
    report = run_coupled_workflow(wf, CoupledRunConfig(
        bindings={"att-1": StageBinding(desired_quaternion=target, dt_s=0.1)}))
    final = report.stage_artifacts["att-1"]["history"]["samples"][-1]
    dot = sum(x * y for x, y in zip(final["quaternion"], target))
    assert abs(abs(dot) - 1.0) <= 1e-3


def test_subsystem_parameter_binding_changes_series():
    base = run_coupled_workflow(main_workflow()).stage_artifacts["power-1"]["series_digest"]
    overridden = run_coupled_workflow(main_workflow(), CoupledRunConfig(
        bindings={"power-1": StageBinding(parameters={"bus_load_w": 50.0})}
    )).stage_artifacts["power-1"]["series_digest"]
    assert overridden != base


# ------------------------------------------------------------------ qualification
def test_main_workflow_qualifies_against_independent_references():
    report = qualify_coupled_workflow(main_workflow())
    assert report.passed, [c.name for c in report.failed_checks]
    names = {c.name for c in report.checks}
    assert "orbit-1.analytic_orbit" in names
    assert "orbit-1.numerical_reference" in names
    assert "att-1.uncoupled_agreement" in names
    assert "power-1.uncoupled_agreement" in names
    assert "manifest.binds_workflow" in names


def test_torque_free_hold_qualifies_against_independent_integrator():
    wf = CoupledWorkflow(workflow_id="hold", timescale="TDB", start_s=0.0, end_s=60.0,
                         stages=(TwinStage("att-1", "attitude", "hold", 0.0, 60.0),),
                         couplings=())
    config = CoupledRunConfig(bindings={"att-1": StageBinding(
        kp=0.0, kd=0.0, initial_omega=(0.0, 0.0, 0.2), dt_s=0.1)})
    report = qualify_coupled_workflow(wf, config)
    assert report.passed, [c.name for c in report.failed_checks]
    assert any(c.name == "att-1.independent_integrator" and c.passed
               for c in report.checks)


def test_common_grid_thermal_and_communications_qualify():
    wf = CoupledWorkflow(
        workflow_id="grid", timescale="TDB", start_s=0.0, end_s=180.0,
        stages=(TwinStage("orbit-1", "orbit", "propagation", 0.0, 180.0),
                TwinStage("th-1", "subsystem", "thermal", 0.0, 180.0),
                TwinStage("com-1", "subsystem", "communications", 0.0, 180.0)),
        couplings=(Coupling("orbit-1", "th-1", "orbit_state"),
                   Coupling("orbit-1", "com-1", "ground_geometry")),
        sync=SynchronizationPolicy(mode="common_grid", max_step_s=20.0))
    report = qualify_coupled_workflow(wf)
    assert report.passed, [(c.name, c.detail) for c in report.checks if not c.passed]


def test_ground_geometry_keeps_a_geostationary_satellite_overhead():
    geo = get_consumer("geo-reference-bus")
    for point in circular_orbit_points(geo, (0.0, 21600.0, 43200.0)):
        view = orbit_payload(point, "ground_geometry", geo.ground_station_m)
        assert view["elevation_deg"] == pytest.approx(90.0, abs=0.1)
        assert view["range_m"] == pytest.approx(35_786_000.0, rel=1e-6)


# ------------------------------------------------------------------ workbench
def test_workbench_run_matches_core_and_loads(tmp_path):
    wf = main_workflow()
    workbench = wb.run_coupled(wf, out_dir=tmp_path / "wb")
    assert workbench.digest == run_coupled_workflow(wf).digest
    assert wb.load_coupled_report(tmp_path / "wb").digest == workbench.digest
    view = wb.view_coupled_report(workbench)
    assert view["manifest_binds"] is True
    assert view["sample_counts"]["orbit-1"] == len(workbench.stage_artifacts["orbit-1"]["samples"])


def test_workbench_qualification_view_rollup():
    view = wb.view_qualification_report(wb.qualify_coupled(main_workflow()))
    assert view["passed"] is True and view["failed_checks"] == []


def test_sampler_checks_held_age_at_jumps_and_age_of_actual_nearest_sample():
    edge = Coupling("p", "c", "orbit_state", max_staleness_s=1.0)
    with pytest.raises(TwinContractError, match="stale"):
        _series().sample_at(5, coupling=edge, policy=SynchronizationPolicy(interpolation="left_hold"),
                            discontinuity_times=[5])
    with pytest.raises(TwinContractError, match="chord"):
        _series().sample_at(9, coupling=edge, policy=SynchronizationPolicy(sync_tolerance_s=1),
                            discontinuity_times=[10])
    nearest = SynchronizationPolicy(interpolation="nearest", sync_tolerance_s=1)
    assert _series().sample_at(9, coupling=edge, policy=nearest)["x"] == 10
    with pytest.raises(TwinContractError, match="strictly increase"):
        ProducerSeries("p", "orbit", [(0, {}), (0, {})])


def test_offset_windows_land_on_events_and_use_exact_orbit_samples(monkeypatch):
    from orbitopt.attitude.propagation import OrbitHistory

    queries = set()
    state_at = OrbitHistory.state_at

    def record_query(history, t_s):
        queries.add(t_s)
        return state_at(history, t_s)

    monkeypatch.setattr(OrbitHistory, "state_at", record_query)
    wf = main_workflow(
        stages=(TwinStage("orbit-1", "orbit", "propagation", 0, 10),
                TwinStage("att-1", "attitude", "pointing", 1.25, 7.25),
                TwinStage("power-1", "subsystem", "power", 2.5, 8.5)),
        events=(TwinEvent("contact", "scheduled", 3.125),),
        sync=SynchronizationPolicy(max_step_s=2))
    report = run_coupled_workflow(wf)
    orbit = {s["t_s"] for s in report.stage_artifacts["orbit-1"]["samples"]}
    attitude = [s["t_s"] for s in report.stage_artifacts["att-1"]["history"]["samples"]]
    assert 3.125 in attitude and set(attitude) <= orbit
    midpoints = {(a + b) / 2 for a, b in zip(attitude, attitude[1:])}
    assert midpoints <= queries <= orbit
    assert report.stage_artifacts["power-1"]["series"]["t_s"] == list(build_timeline(wf, wf.stages[2]))
    result = qualify_coupled_workflow(wf, report=report)
    assert result.passed, result.failed_checks
    with pytest.raises(TwinContractError, match="max_step_s"):
        run_coupled_workflow(wf, CoupledRunConfig(bindings={"att-1": StageBinding(dt_s=3)}))


def test_partial_producer_span_cannot_silently_truncate_subsystem():
    wf = main_workflow(stages=(TwinStage("o", "orbit", "propagation", 0, 20),
                               TwinStage("p", "subsystem", "power", 0, 30)),
                       couplings=(Coupling("o", "p", "illumination"),))
    with pytest.raises(TwinContractError, match="does not cover"):
        run_coupled_workflow(wf)


def test_report_requires_digest_and_consistent_files(tmp_path):
    wf = main_workflow(stages=(TwinStage("o", "orbit", "propagation", 0, 10),), couplings=())
    report = run_coupled_workflow(wf)
    write_coupled_report(report, tmp_path)
    path = tmp_path / "coupled-run.json"
    data = report.to_dict()
    del data["digest"]
    path.write_text(json.dumps(data))
    with pytest.raises(TwinContractError, match="digest"):
        load_coupled_report(tmp_path)
    for ref in ("manifest.json", "stages/o.json"):
        write_coupled_report(report, tmp_path)
        (tmp_path / ref).write_text("{}")
        with pytest.raises(TwinContractError, match="differs"):
            load_coupled_report(tmp_path)


def test_qualification_checks_actual_budget_values_even_with_fresh_report_digest():
    from dataclasses import replace

    wf = main_workflow(stages=(TwinStage("o", "orbit", "propagation", 0, 10),
                               TwinStage("p", "subsystem", "power", 0, 10)),
                       couplings=(Coupling("o", "p", "illumination"),))
    report = run_coupled_workflow(wf)
    report.stage_artifacts["p"]["series"]["channels"].clear()
    result = qualify_coupled_workflow(wf, report=replace(report, digest=""))
    assert "p.uncoupled_agreement" in result.failed_checks
