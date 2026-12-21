"""E23-01: event and synchronization semantics (task #567).

Covers the frozen contracts only: deterministic simultaneous-event
ordering, pre/post-event and half-open window semantics, fail-closed
synchronization (no extrapolation, causality, staleness, tolerance),
coupling payload/domain/overlap/acyclicity rules, and JSON/schema
round-trips for workflows and artifact manifests.
"""
from __future__ import annotations

import json

import pytest

from orbitopt.digital_twin import (
    CoupledArtifactManifest, CoupledWorkflow, Coupling, SynchronizationPolicy,
    TwinContractError, TwinEvent, TwinStage, sort_events,
)
from orbitopt.digital_twin.contracts import NOT_MODELLED


def workflow(**overrides) -> CoupledWorkflow:
    params = dict(
        workflow_id="twin-1", timescale="TDB", start_s=0.0, end_s=1000.0,
        stages=(
            TwinStage("orbit-1", "orbit", "propagation", 0.0, 1000.0),
            TwinStage("att-1", "attitude", "pointing", 0.0, 1000.0),
            TwinStage("power-1", "subsystem", "power", 0.0, 1000.0),
        ),
        events=(TwinEvent("eclipse", "eclipse_entry", 300.0, discontinuity=True),),
        couplings=(
            Coupling("orbit-1", "att-1", "orbit_state"),
            Coupling("orbit-1", "power-1", "illumination"),
        ),
    )
    params.update(overrides)
    return CoupledWorkflow(**params)


# ------------------------------------------------------------------ events
def test_simultaneous_events_order_by_time_priority_then_id():
    events = sort_events([
        TwinEvent("z-last", "scheduled", 10.0, priority=1),
        TwinEvent("a-first", "scheduled", 10.0, priority=0),
        TwinEvent("earlier", "scheduled", 5.0, priority=9),
    ])
    assert [e.event_id for e in events] == ["earlier", "a-first", "z-last"]
    # Declaration order does not matter: same set, reversed input.
    assert [e.event_id for e in sort_events(list(reversed(events)))] == \
        ["earlier", "a-first", "z-last"]


def test_duplicate_event_ids_refused():
    with pytest.raises(TwinContractError, match="duplicate event ids"):
        sort_events([TwinEvent("dup", "scheduled", 1.0), TwinEvent("dup", "scheduled", 2.0)])


def test_event_window_and_applies_to_checked():
    with pytest.raises(TwinContractError, match="outside workflow window"):
        workflow(events=(TwinEvent("late", "scheduled", 1000.1),))
    with pytest.raises(TwinContractError, match="not a stage"):
        workflow(events=(TwinEvent("ghost", "scheduled", 1.0, applies_to="nope"),))
    # Boundary instants are inside the window.
    assert workflow(events=(TwinEvent("start", "stage_boundary", 0.0),
                            TwinEvent("end", "stage_boundary", 1000.0))).events[0].t_s == 0.0


def test_events_at_and_in_use_application_order_and_half_open_window():
    wf = workflow(events=(
        TwinEvent("b", "scheduled", 10.0, priority=1),
        TwinEvent("a", "scheduled", 10.0, priority=0),
        TwinEvent("c", "scheduled", 20.0),
    ))
    assert [e.event_id for e in wf.events_at(10.0)] == ["a", "b"]
    assert [e.event_id for e in wf.events_in(10.0, 20.0)] == ["a", "b"]  # 20.0 excluded
    assert wf.events_at(11.0) == ()


def test_stage_windows_are_half_open():
    wf = workflow(stages=(
        TwinStage("orbit-1", "orbit", "propagation", 0.0, 500.0),
        TwinStage("orbit-2", "orbit", "propagation", 500.0, 1000.0),
    ), couplings=())
    assert [s.stage_id for s in wf.active_stages(499.9)] == ["orbit-1"]
    assert [s.stage_id for s in wf.active_stages(500.0)] == ["orbit-2"]


# ------------------------------------------------------------------ sync
def test_sync_policy_is_fail_closed():
    with pytest.raises(TwinContractError, match="extrapolation"):
        SynchronizationPolicy(extrapolation=True)
    with pytest.raises(TwinContractError, match="sync_tolerance"):
        SynchronizationPolicy(max_step_s=1.0, sync_tolerance_s=1.0)
    with pytest.raises(TwinContractError, match="max_step"):
        SynchronizationPolicy(max_step_s=0.0)
    assert SynchronizationPolicy().extrapolation is False


def test_causality_and_staleness():
    policy = SynchronizationPolicy(sync_tolerance_s=0.5, max_step_s=10.0)
    policy.check_causal(100.0, 100.0)          # same instant is causal
    policy.check_causal(100.4, 100.0)          # within tolerance
    with pytest.raises(TwinContractError, match="non-causal"):
        policy.check_causal(100.6, 100.0)
    policy.check_stale(95.0, 100.0, max_staleness_s=5.0)
    with pytest.raises(TwinContractError, match="stale"):
        policy.check_stale(94.9, 100.0, max_staleness_s=5.0)


# ---------------------------------------------------------------- couplings
def test_coupling_payload_must_match_producer_domain():
    with pytest.raises(TwinContractError, match="cannot produce"):
        workflow(couplings=(Coupling("power-1", "att-1", "orbit_state"),))
    with pytest.raises(TwinContractError, match="unknown stage"):
        workflow(couplings=(Coupling("orbit-1", "ghost", "orbit_state"),))


def test_coupling_requires_overlap_and_no_self_loop():
    with pytest.raises(TwinContractError, match="do not overlap"):
        workflow(stages=(
            TwinStage("orbit-1", "orbit", "propagation", 0.0, 100.0),
            TwinStage("att-1", "attitude", "pointing", 200.0, 300.0),
        ), couplings=(Coupling("orbit-1", "att-1", "orbit_state"),))
    with pytest.raises(TwinContractError, match="itself"):
        Coupling("orbit-1", "orbit-1", "orbit_state")


def test_coupling_cycles_refused():
    with pytest.raises(TwinContractError, match="cycle"):
        workflow(couplings=(
            Coupling("orbit-1", "att-1", "orbit_state"),
            Coupling("att-1", "power-1", "attitude_state"),
            Coupling("power-1", "orbit-1", "subsystem_budget"),
        ))


def test_stage_kind_must_match_domain_vocabulary():
    with pytest.raises(TwinContractError, match="for domain"):
        TwinStage("x", "attitude", "propagation", 0.0, 1.0)
    with pytest.raises(TwinContractError, match="for domain"):
        TwinStage("x", "subsystem", "slew", 0.0, 1.0)
    # Attitude kinds are reused, not re-invented.
    assert TwinStage("x", "attitude", "hold", 0.0, 1.0).kind == "hold"


def test_workflow_rejects_mixed_or_bad_timebase_and_dropped_disclosure():
    with pytest.raises(TwinContractError, match="timescale"):
        workflow(timescale="GPS")
    with pytest.raises(TwinContractError, match="not_modelled omits"):
        workflow(not_modelled=())
    with pytest.raises(TwinContractError, match="outside workflow window"):
        workflow(stages=(TwinStage("orbit-1", "orbit", "propagation", 0.0, 2000.0),))


# ------------------------------------------------------------------ round-trip
def test_workflow_json_round_trip():
    wf = workflow(sync=SynchronizationPolicy(mode="common_grid", max_step_s=2.0,
                                             interpolation="left_hold",
                                             event_handling="substep_to_event"))
    doc = json.loads(json.dumps(wf.to_dict()))
    assert CoupledWorkflow.from_dict(doc) == wf
    assert CoupledWorkflow.from_dict(wf.to_dict()).events[0].discontinuity is True


def test_workflow_from_dict_rejects_schema_and_cross_field_violations():
    doc = workflow().to_dict()
    doc["kind"] = "not-a-workflow"
    with pytest.raises(TwinContractError):
        CoupledWorkflow.from_dict(doc)
    doc = workflow().to_dict()
    doc["events"].append({"event_id": "bad", "kind": "scheduled", "t_s": 9999.0,
                          "priority": 0, "origin": "scheduled", "applies_to": None,
                          "discontinuity": False})
    with pytest.raises(TwinContractError, match="outside workflow window"):
        CoupledWorkflow.from_dict(doc)


def test_manifest_binds_exactly_the_workflow_stages():
    wf = workflow()
    manifest = CoupledArtifactManifest(
        workflow_id="twin-1",
        stage_artifacts={"orbit-1": "art/orbit.json", "att-1": "art/att.json",
                         "power-1": "art/power.json"},
        provenance="test")
    manifest.check_against(wf)
    assert CoupledArtifactManifest.from_dict(
        json.loads(json.dumps(manifest.to_dict()))) == manifest
    dropped = CoupledArtifactManifest(
        workflow_id="twin-1", stage_artifacts={"orbit-1": "art/orbit.json"})
    with pytest.raises(TwinContractError, match="!= workflow stages"):
        dropped.check_against(wf)
    with pytest.raises(TwinContractError, match="not_modelled omits"):
        CoupledArtifactManifest(workflow_id="twin-1",
                                stage_artifacts={"orbit-1": "x"}, not_modelled=())
    assert NOT_MODELLED  # disclosure vocabulary stays non-empty
