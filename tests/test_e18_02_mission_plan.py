"""E18-02: the mission-plan IR v0 contract.

Round trip, digest (pinned, cosmetic-insensitive, approval-stable),
DAG and typed-binding rejection, unsupported tools, locked constraints,
budgets/units, verifier requirements, digest-bound approval (stale on
edit or expiry), and the documented worked example.
"""

import dataclasses
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import pytest

from orbitopt.mission.plan import (
    PLAN_SCHEMA,
    Approval,
    Binding,
    Constraint,
    InvalidPlanError,
    MissionPlan,
    OutputDecl,
    PlanErrorCode,
    ResourceBudget,
    ResourceRequirement,
    Stage,
    VerifierRequirement,
    approve,
    is_approved,
    load_plan,
    parse_plan,
    validate_approval,
    validate_plan,
    write_plan,
)

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "mission-plan-ir.md"
TOOLS = frozenset({"orbit.free_return.v1", "orbit.propagate.v1", "report.render.v1"})
replace = dataclasses.replace


def demo() -> MissionPlan:
    return MissionPlan(
        id="cislunar-demo", version="0.1.0", title="Demo",
        stages=(
            Stage("free-return", "candidate_generation", tool_id="orbit.free_return.v1",
                  outputs=(OutputDecl("arrival_state", "state_vector"),)),
            Stage("propagate", "propagation", tool_id="orbit.propagate.v1",
                  depends_on=("free-return",),
                  inputs=(Binding("initial", "state_vector", "stage", "free-return", "arrival_state"),),
                  outputs=(OutputDecl("trajectory", "trajectory"),)),
            Stage("report", "reporting", tool_id="report.render.v1",
                  depends_on=("propagate",),
                  inputs=(Binding("traj", "trajectory", "stage", "propagate", "trajectory"),
                          Binding("label", "text", "constant", value="demo")),
                  resources=(ResourceRequirement("data", "data", 12.0, ""),)),
        ),
        resources=(ResourceBudget("propellant", "propellant", 100.0, "kg"),),
        constraints=(Constraint("propellant-cap", "propellant", "<=", 40.0, unit="kg"),),
        verifier_requirements=(VerifierRequirement("replay", "independent_propagation", "arrival_state",
                                                   tolerance=1e-6),),
    )


def codes(plan, **kw):
    return [(e.code, e.path) for e in validate_plan(plan, supported_tools=TOOLS, **kw)]


def test_valid_plan_and_topological_order():
    plan = demo()
    assert validate_plan(plan, supported_tools=TOOLS) == []
    assert plan.topological_order() == ("free-return", "propagate", "report")
    assert plan.get_stage("propagate").kind == "propagation"


def test_round_trip_through_json_is_exact():
    plan = demo()
    back = parse_plan(json.loads(json.dumps(plan.to_dict())), supported_tools=TOOLS)
    assert back == plan
    assert back.to_dict() == plan.to_dict()
    assert back.digest() == plan.digest()


def test_write_and_load_plan(tmp_path):
    path = tmp_path / "plan.json"
    write_plan(demo(), path, supported_tools=TOOLS)
    assert load_plan(path, supported_tools=TOOLS) == demo()
    with pytest.raises(InvalidPlanError):
        write_plan(replace(demo(), version="1"), path, supported_tools=TOOLS)


def test_digest_is_pinned_and_ignores_cosmetics():
    # Pinned: the digest is a cross-machine contract (same worked example as the docs).
    plan = parse_plan(_doc_plan(), supported_tools=TOOLS)
    assert plan.digest() == "f8e636360b64f5aa24a43aba3a21c35958bfec67b9c887fd812c309d7bcbb929"
    cosmetic = replace(plan, title="Renamed", description="d", metadata={"k": 1},
                       stages=tuple(replace(s, description="note") for s in plan.stages))
    assert cosmetic.digest() == plan.digest()
    assert approve(plan, "ada", "2026-12-20T12:00:00Z").digest() == plan.digest()


@pytest.mark.parametrize("change", [
    lambda p: replace(p, id="other"),
    lambda p: replace(p, version="0.2.0"),
    lambda p: replace(p, stages=p.stages[:1] + (replace(p.stages[1], tool_id="orbit.propagate.v1"),)),
    lambda p: replace(p, stages=tuple(reversed(p.stages))),
    lambda p: replace(p, resources=(ResourceBudget("propellant", "propellant", 50.0, "kg"),)),
    lambda p: replace(p, constraints=(replace(p.constraints[0], value=10.0),)),
    lambda p: replace(p, verifier_requirements=(replace(p.verifier_requirements[0], tolerance=1e-3),)),
])
def test_digest_changes_with_every_semantic_field(change):
    assert change(demo()).digest() != demo().digest()


def test_locked_constraints_default_to_user_and_fingerprint_protects_them():
    plan = demo()
    assert plan.constraints[0].locked is True
    assert plan.locked_fingerprint() == replace(plan, title="x").locked_fingerprint()
    # Adding an unlocked agent constraint keeps the fingerprint; weakening a locked one moves it.
    harmless = replace(plan, constraints=plan.constraints + (
        Constraint("extra", "propellant", ">=", 1.0, origin="agent"),))
    assert validate_plan(harmless, supported_tools=TOOLS) == []
    assert harmless.locked_fingerprint() == plan.locked_fingerprint()
    weakened = replace(plan, constraints=(replace(plan.constraints[0], value=99.0),))
    assert weakened.locked_fingerprint() != plan.locked_fingerprint()


def test_schema_rejects_malformed_dicts_with_a_path():
    data = demo().to_dict()
    data["stages"][0].pop("kind")
    with pytest.raises(InvalidPlanError) as info:
        parse_plan(data, supported_tools=TOOLS)
    assert {(e.code, e.path) for e in info.value.errors} == {(PlanErrorCode.SCHEMA, "/stages/0")}
    data = demo().to_dict()
    data["schemaVersion"] = "2.0"
    with pytest.raises(InvalidPlanError) as info:
        parse_plan(data, supported_tools=TOOLS)
    assert {(e.code, e.path) for e in info.value.errors} == {(PlanErrorCode.SCHEMA, "/schemaVersion")}


INVALID = [
    ("bad version", lambda p: replace(p, version="1"), PlanErrorCode.INVALID_VERSION, "/version"),
    ("no stages", lambda p: replace(p, stages=()), PlanErrorCode.NO_STAGES, "/stages"),
    ("duplicate stage", lambda p: replace(p, stages=p.stages + (p.stages[0],)),
     PlanErrorCode.DUPLICATE_NAME, "/stages/3"),
    ("bad stage kind", lambda p: replace(p, stages=(replace(p.stages[0], kind="trajectory"),) + p.stages[1:]),
     PlanErrorCode.INVALID_VALUE, "/stages/0/kind"),
    ("bad tool id shape", lambda p: replace(p, stages=(replace(p.stages[0], tool_id="Orbit.FreeReturn"),) + p.stages[1:]),
     PlanErrorCode.INVALID_NAME, "/stages/0/tool_id"),
    ("unknown dependency", lambda p: replace(p, stages=p.stages[:1] + (replace(p.stages[1], depends_on=("nope",)),) + p.stages[2:]),
     PlanErrorCode.UNKNOWN_STAGE, "/stages/1/depends_on/0"),
    ("self dependency", lambda p: replace(p, stages=p.stages[:1] + (replace(p.stages[1], depends_on=("propagate",)),) + p.stages[2:]),
     PlanErrorCode.SELF_DEPENDENCY, "/stages/1/depends_on/0"),
    ("binding without dependency", lambda p: replace(p, stages=p.stages[:1] + (replace(p.stages[1], depends_on=()),) + p.stages[2:]),
     PlanErrorCode.MISSING_DEPENDENCY, "/stages/1/inputs/0/source_stage"),
    ("binding from unknown stage", lambda p: replace(p, stages=p.stages[:1] + (
        replace(p.stages[1], inputs=(Binding("initial", "state_vector", "stage", "ghost", "arrival_state"),)),) + p.stages[2:]),
     PlanErrorCode.UNKNOWN_STAGE, "/stages/1/inputs/0/source_stage"),
    ("binding from unknown output", lambda p: replace(p, stages=p.stages[:1] + (
        replace(p.stages[1], inputs=(Binding("initial", "state_vector", "stage", "free-return", "nope"),)),) + p.stages[2:]),
     PlanErrorCode.UNKNOWN_OUTPUT, "/stages/1/inputs/0/source_output"),
    ("binding type mismatch", lambda p: replace(p, stages=p.stages[:1] + (
        replace(p.stages[1], inputs=(Binding("initial", "trajectory", "stage", "free-return", "arrival_state"),)),) + p.stages[2:]),
     PlanErrorCode.TYPE_MISMATCH, "/stages/1/inputs/0/type"),
    ("constant without value", lambda p: replace(p, stages=p.stages[:2] + (
        replace(p.stages[2], inputs=p.stages[2].inputs + (Binding("flag", "text", "constant"),)),)),
     PlanErrorCode.MISSING_BINDING_VALUE, "/stages/2/inputs/2/value"),
    ("duplicate output", lambda p: replace(p, stages=(replace(p.stages[0], outputs=(
        p.stages[0].outputs + (OutputDecl("arrival_state", "state_vector"),))),) + p.stages[1:]),
     PlanErrorCode.DUPLICATE_NAME, "/stages/0/outputs/1"),
    ("negative budget limit", lambda p: replace(p, resources=(ResourceBudget("propellant", "propellant", -1.0, "kg"),)),
     PlanErrorCode.NON_POSITIVE, "/resources/0/limit"),
    ("nan budget limit", lambda p: replace(p, resources=(ResourceBudget("propellant", "propellant", math.nan, "kg"),)),
     PlanErrorCode.NON_FINITE, "/resources/0/limit"),
    ("unknown unit", lambda p: replace(p, resources=(ResourceBudget("propellant", "propellant", 1.0, "furlong"),)),
     PlanErrorCode.UNKNOWN_UNIT, "/resources/0/unit"),
    ("unknown resource kind", lambda p: replace(p, resources=(ResourceBudget("x", "money", 1.0, "kg"),)),
     PlanErrorCode.INVALID_VALUE, "/resources/0/kind"),
    ("locked agent constraint", lambda p: replace(p, constraints=(
        Constraint("c", "propellant", "<=", 1.0, origin="agent", locked=True),)),
     PlanErrorCode.LOCKED_NON_USER, "/constraints/0/locked"),
    ("constraint on unknown resource", lambda p: replace(p, constraints=(
        Constraint("c", "xenon", "<=", 1.0),)),
     PlanErrorCode.UNKNOWN_RESOURCE, "/constraints/0/subject"),
    ("constraint on unknown stage output", lambda p: replace(p, constraints=(
        Constraint("c", "propagate.nope", "<=", 1.0),)),
     PlanErrorCode.UNKNOWN_OUTPUT, "/constraints/0/subject"),
    ("bad constraint sense", lambda p: replace(p, constraints=(
        Constraint("c", "propellant", "<", 1.0),)),
     PlanErrorCode.INVALID_VALUE, "/constraints/0/sense"),
    ("unknown verifier method", lambda p: replace(p, verifier_requirements=(
        VerifierRequirement("v", "vibes", "arrival_state"),)),
     PlanErrorCode.INVALID_VALUE, "/verifier_requirements/0/method"),
    ("non-positive tolerance", lambda p: replace(p, verifier_requirements=(
        VerifierRequirement("v", "analytical", "arrival_state", tolerance=0.0),)),
     PlanErrorCode.NON_POSITIVE, "/verifier_requirements/0/tolerance"),
]


@pytest.mark.parametrize("label, mutate, code, path", INVALID, ids=[c[0] for c in INVALID])
def test_invalid_plan_is_rejected_with_a_specific_error(label, mutate, code, path):
    assert (code, path) in codes(mutate(demo()))


def test_cycle_through_depends_on_is_rejected():
    plan = replace(demo(), stages=(replace(demo().stages[0], depends_on=("propagate",)),) + demo().stages[1:])
    assert (PlanErrorCode.CYCLE, "/stages") in codes(plan)
    with pytest.raises(ValueError):
        plan.topological_order()


def test_cycle_through_bindings_only_is_rejected():
    # A binding back-edge with no explicit depends_on cycle: propagate already
    # depends on free-return; make free-return bind propagate's output too.
    plan = replace(demo(), stages=(
        replace(demo().stages[0], depends_on=("propagate",),
                inputs=(Binding("traj", "trajectory", "stage", "propagate", "trajectory"),)),
    ) + demo().stages[1:])
    assert (PlanErrorCode.CYCLE, "/stages") in codes(plan)


def test_unsupported_tool_rejected_by_default_and_by_allowlist():
    plan = demo()
    # Default SUPPORTED_TOOLS is empty: every tool-naming stage is unsupported.
    assert all(e.code is PlanErrorCode.UNSUPPORTED_TOOL for e in validate_plan(plan))
    assert len(validate_plan(plan)) == 3
    with pytest.raises(InvalidPlanError) as info:
        parse_plan(plan.to_dict(), supported_tools={"orbit.free_return.v1"})
    assert {e.code for e in info.value.errors} == {PlanErrorCode.UNSUPPORTED_TOOL}
    assert validate_plan(plan, supported_tools=TOOLS) == []


def test_approval_is_digest_bound_and_stale_on_edit():
    plan = demo()
    approved = approve(plan, "ada", "2026-12-20T12:00:00Z", expires_at="2027-01-20T12:00:00Z")
    assert approved.approval.plan_digest == plan.digest()
    assert is_approved(approved, supported_tools=TOOLS, now="2026-12-21T00:00:00Z")
    edited = replace(approved, version="0.2.0")
    assert (PlanErrorCode.APPROVAL_DIGEST_MISMATCH, "/approval/plan_digest") in codes(edited)
    assert not is_approved(edited, supported_tools=TOOLS, now="2026-12-21T00:00:00Z")


def test_approval_expiry_and_bad_timestamps():
    approved = approve(demo(), "ada", "2026-12-20T12:00:00Z", expires_at="2027-01-20T12:00:00Z")
    assert (PlanErrorCode.APPROVAL_STALE, "/approval/expires_at") in codes(
        approved, now=datetime(2027, 1, 20, 12, tzinfo=timezone.utc))
    assert validate_plan(approved, supported_tools=TOOLS, now="2027-01-19T23:59:59Z") == []
    future = approve(demo(), "ada", "2027-01-01T00:00:00Z")
    assert (PlanErrorCode.APPROVAL_INVALID, "/approval/approved_at") in codes(future, now="2026-12-20T00:00:00Z")
    bad = replace(demo(), approval=Approval("ada", demo().digest(), "not-a-date"))
    assert (PlanErrorCode.APPROVAL_INVALID, "/approval/approved_at") in codes(bad)


def test_validate_approval_rejects_tampered_digest():
    plan = demo()
    approval = Approval("ada", "0" * 64, "2026-12-20T12:00:00Z")
    errors = validate_approval(plan, approval)
    assert [(e.code, e.path) for e in errors] == [
        (PlanErrorCode.APPROVAL_DIGEST_MISMATCH, "/approval/plan_digest")]


def test_unapproved_plan_is_valid_but_not_approved():
    plan = demo()
    assert validate_plan(plan, supported_tools=TOOLS) == []
    assert not is_approved(plan, supported_tools=TOOLS)


def _doc_plan():
    return json.loads(re.search(r"```json\n(.*?)```", DOC.read_text(encoding="utf-8"), re.S).group(1))


def test_documented_worked_example_parses_and_validates():
    plan = parse_plan(_doc_plan(), supported_tools=TOOLS)
    assert plan.topological_order() == ("free-return", "propagate", "report")
    assert plan.constraints[0].locked is True
    # The documented example round-trips through the packaged schema.
    assert json.loads(json.dumps(plan.to_dict()))["schemaVersion"] == "1.0"
    assert PLAN_SCHEMA == "mission-plan-1.0.json"
