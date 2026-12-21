"""The mission-plan IR (E18-02): a versioned mission with resources, typed
stage bindings and a DAG, locked constraints, budgets, verifier requirements
and a digest-bound approval.

The contract between the planner (E18-04), deterministic execution (E18-03)
and independent verification (E18-05). Construction never validates, so a
malformed plan (for example one a planner proposed) can still be built and
asked for all its errors at once: :func:`validate_plan` returns them as typed
:class:`PlanError` values, and :func:`parse_plan` is the boundary for
untrusted dict input that raises one :class:`InvalidPlanError` carrying all
of them. The JSON Schema ``schemas/mission-plan-1.0.json`` checks structure
only (types, required fields, enumerations); every value rule lives in
:func:`validate_plan` so it reports one specific ``PlanErrorCode`` whether
the plan came from Python or JSON.

A plan's :meth:`MissionPlan.digest` is the SHA-256 of every semantic field
(``title``, ``description``s, ``metadata`` and the approval itself are
excluded, so :func:`approve` does not move the digest it binds). An
:class:`Approval` records that digest; any semantic edit after approval
makes it stale, and :func:`validate_plan` rejects it.

Tool support is an allowlist, not a global registry: :func:`validate_plan`
takes ``supported_tools`` (the tool ids the caller can actually run). The
default :data:`SUPPORTED_TOOLS` is empty, so a stage naming a tool is
rejected until the executor supplies the ids it supports -- a plan that
names a tool nobody registered never validates by accident.
"""

from __future__ import annotations

import json
import math
import numbers
import re
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

from jsonschema import Draft202012Validator

from orbitopt.optimization.problem import canonical_digest, load_schema, to_plain
from orbitopt.optimization.units import UnitError, parse_unit

PLAN_SCHEMA_VERSION = "1.0"
PLAN_SCHEMA = "mission-plan-1.0.json"
PLAN_SCHEMAS = {PLAN_SCHEMA_VERSION: PLAN_SCHEMA}
"""The plan schema for each ``schemaVersion`` that still parses; ``to_dict`` writes the newest."""

STAGE_KINDS = ("candidate_generation", "propagation", "optimization", "sensitivity",
               "model_comparison", "reporting", "verification", "custom")
RESOURCE_KINDS = ("mass", "propellant", "delta_v", "energy", "power", "data", "compute", "wall_time")
CONSTRAINT_SENSES = ("<=", ">=", "==")
ORIGINS = ("user", "compiler", "agent")
VERIFICATION_METHODS = ("analytical", "reference_solution", "alternate_solver", "independent_propagation")
TOOL_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*\.v[1-9][0-9]*$")
"""Dotted lower-case names ending in a version segment, e.g. ``orbit.propagate.v1`` -- the same shape as the E14-04 tool registry ids."""
VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")
DIGEST_PATTERN = re.compile(r"^[0-9a-f]{64}$")
SUPPORTED_TOOLS: frozenset[str] = frozenset()
"""Tool ids this IR version supports out of the box: none. Executors pass their own allowlist to ``validate_plan``."""


class PlanErrorCode(str, Enum):
    """What is wrong with a plan. Callers branch on this, never on messages."""

    SCHEMA = "schema"
    INVALID_VALUE = "invalid_value"
    INVALID_NAME = "invalid_name"
    INVALID_VERSION = "invalid_version"
    DUPLICATE_NAME = "duplicate_name"
    NO_STAGES = "no_stages"
    UNKNOWN_STAGE = "unknown_stage"
    UNKNOWN_OUTPUT = "unknown_output"
    UNKNOWN_RESOURCE = "unknown_resource"
    UNKNOWN_TOOL = "unknown_tool"
    UNSUPPORTED_TOOL = "unsupported_tool"
    TYPE_MISMATCH = "type_mismatch"
    CYCLE = "cycle"
    SELF_DEPENDENCY = "self_dependency"
    MISSING_DEPENDENCY = "missing_dependency"
    MISSING_BINDING_VALUE = "missing_binding_value"
    LOCKED_NON_USER = "locked_non_user"
    NON_FINITE = "non_finite"
    NON_POSITIVE = "non_positive"
    UNKNOWN_UNIT = "unknown_unit"
    APPROVAL_DIGEST_MISMATCH = "approval_digest_mismatch"
    APPROVAL_STALE = "approval_stale"
    APPROVAL_INVALID = "approval_invalid"


@dataclass(frozen=True)
class PlanError:
    """One validation failure: a code, a JSON-pointer path into the dict form, a message."""

    code: PlanErrorCode
    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path or '/'}: [{self.code.value}] {self.message}"


class InvalidPlanError(ValueError):
    """Raised with every validation failure of a plan at once, in ``errors``."""

    def __init__(self, errors):
        self.errors = tuple(errors)
        super().__init__("invalid mission plan:\n" + "\n".join(f"  {e}" for e in self.errors))


_UNSET = object()
"""Sentinel for a constant binding that carries no ``value`` (see :class:`Binding`)."""


@dataclass(frozen=True)
class ResourceBudget:
    """A resource cap for the whole plan: ``name`` may not exceed ``limit`` in ``unit``."""

    name: str
    kind: str
    limit: float
    unit: str


@dataclass(frozen=True)
class ResourceRequirement:
    """What one stage needs of a resource kind, in ``unit``."""

    name: str
    kind: str
    quantity: float
    unit: str


@dataclass(frozen=True)
class OutputDecl:
    """One output a stage declares it produces, with its declared ``type``."""

    name: str
    type: str


@dataclass(frozen=True)
class Binding:
    """One typed input to a stage.

    ``kind == "stage"`` takes ``source_stage`` / ``source_output`` naming an
    output of another stage (which must be listed in ``depends_on`` and whose
    declared type must equal ``type``). ``kind == "constant"`` takes ``value``
    (any JSON value) and no source. ``value`` defaults to a sentinel so a
    constant binding built without a value is detectable by validation
    instead of being confused with a legitimate ``None`` constant.
    """

    name: str
    type: str
    kind: str = "stage"
    source_stage: str | None = None
    source_output: str | None = None
    value: Any = _UNSET


@dataclass(frozen=True)
class Stage:
    """One stage of the plan: a tool (or a tool-less stage), typed inputs and
    outputs, resource needs, and explicit ``depends_on`` edges.

    The DAG is the union of ``depends_on`` and the stage bindings' sources;
    a binding's source must appear in ``depends_on``.
    """

    id: str
    kind: str
    tool_id: str | None = None
    depends_on: tuple[str, ...] = ()
    inputs: tuple[Binding, ...] = ()
    outputs: tuple[OutputDecl, ...] = ()
    resources: tuple[ResourceRequirement, ...] = ()
    description: str = ""

    def __post_init__(self):
        for name in ("depends_on", "inputs", "outputs", "resources"):
            object.__setattr__(self, name, tuple(getattr(self, name)))


@dataclass(frozen=True)
class Constraint:
    """A bound on a stage output (``"stage_id.output"``) or a resource budget.

    ``locked`` defaults to ``origin == "user"``; only a user constraint may
    be locked, and locked constraints are what
    :meth:`MissionPlan.locked_fingerprint` protects.
    """

    name: str
    subject: str
    sense: str
    value: float
    unit: str = ""
    origin: str = "user"
    locked: bool | None = None
    description: str = ""

    def __post_init__(self):
        if self.locked is None:
            object.__setattr__(self, "locked", self.origin == "user")


@dataclass(frozen=True)
class VerifierRequirement:
    """One independent check the verifier must run over ``observable``."""

    name: str
    method: str
    observable: str
    required: bool = True
    tolerance: float | None = None
    description: str = ""


@dataclass(frozen=True)
class Approval:
    """An approval bound to the plan digest it was given for.

    ``plan_digest`` must equal :meth:`MissionPlan.digest` at validation
    time; an edit after approval, an expiry at or before ``now``, or a
    malformed or future timestamp makes the approval stale or invalid.
    """

    approver: str
    plan_digest: str
    approved_at: str
    expires_at: str | None = None
    note: str = ""


@dataclass(frozen=True, kw_only=True)
class MissionPlan:
    """A complete mission plan: the contract between planner, executor and verifier."""

    id: str
    version: str
    stages: tuple[Stage, ...]
    resources: tuple[ResourceBudget, ...] = ()
    constraints: tuple[Constraint, ...] = ()
    verifier_requirements: tuple[VerifierRequirement, ...] = ()
    approval: Approval | None = None
    title: str = ""
    description: str = ""
    spacecraft_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        for name in ("stages", "resources", "constraints", "verifier_requirements"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict:
        """The JSON-ready dict form; every field is written, defaults included.

        A constant binding's ``value`` is written only when one was given;
        the schema requires it for ``kind == "constant"``.
        """
        data = {"schemaVersion": PLAN_SCHEMA_VERSION, **to_plain(self)}
        for stage in data["stages"]:
            for binding in stage["inputs"]:
                if binding.get("value") is _UNSET:
                    binding.pop("value", None)
        return data

    @classmethod
    def from_dict(cls, data: Mapping) -> "MissionPlan":
        """Inverse of ``to_dict`` for schema-valid input; use ``parse_plan`` for untrusted input."""

        def bindings(items):
            out = []
            for item in items:
                kwargs = {k: item[k] for k in ("name", "type", "kind") if k in item}
                if "source_stage" in item:
                    kwargs["source_stage"] = item["source_stage"]
                if "source_output" in item:
                    kwargs["source_output"] = item["source_output"]
                if "value" in item:
                    kwargs["value"] = item["value"]
                out.append(Binding(**kwargs))
            return tuple(out)

        approval = data.get("approval")
        return cls(
            id=data["id"],
            version=data["version"],
            title=data.get("title", ""),
            description=data.get("description", ""),
            spacecraft_id=data.get("spacecraft_id"),
            resources=tuple(ResourceBudget(**item) for item in data.get("resources", ())),
            stages=tuple(Stage(
                id=item["id"], kind=item["kind"], tool_id=item.get("tool_id"),
                depends_on=tuple(item.get("depends_on", ())),
                inputs=bindings(item.get("inputs", ())),
                outputs=tuple(OutputDecl(**o) for o in item.get("outputs", ())),
                resources=tuple(ResourceRequirement(**r) for r in item.get("resources", ())),
                description=item.get("description", ""),
            ) for item in data["stages"]),
            constraints=tuple(Constraint(**item) for item in data.get("constraints", ())),
            verifier_requirements=tuple(VerifierRequirement(**item) for item in data.get("verifier_requirements", ())),
            approval=Approval(**approval) if approval else None,
            metadata=dict(data.get("metadata", {})),
        )

    def digest(self) -> str:
        """SHA-256 of every semantic field; ``title``, ``description``s, ``metadata`` and the approval are excluded.

        Stage order is part of the plan and therefore of the digest. See
        ``orbitopt.optimization.problem.canonical_digest`` for the float quantisation.
        """
        data = self.to_dict()
        for key in ("title", "description", "metadata", "approval"):
            data.pop(key, None)
        return canonical_digest(_digest_view(data))

    def locked_fingerprint(self) -> str:
        """Digest of what an approver must not weaken: locked constraints and resource budgets.

        Order-insensitive (sorted by name); excludes descriptions, stage
        tools and everything unlocked, so adding a tightening constraint
        keeps the fingerprint.
        """
        return canonical_digest({
            "constraints": sorted((_without(item, "description") for item in
                                   (to_plain(c) for c in self.constraints if c.locked)),
                                  key=lambda d: d["name"]),
            "resources": sorted((to_plain(r) for r in self.resources), key=lambda d: d["name"]),
        })

    def get_stage(self, stage_id: str) -> Stage:
        """The stage named ``stage_id``; raises ``KeyError`` when there is none."""
        for stage in self.stages:
            if stage.id == stage_id:
                return stage
        raise KeyError(stage_id)

    def topological_order(self) -> tuple[str, ...]:
        """Stage ids in an order where every dependency comes first.

        Ties break by declaration order. Raises ``ValueError`` on a cycle;
        :func:`validate_plan` reports cycles as ``PlanErrorCode.CYCLE``.
        """
        deps = {s.id: [d for d in _stage_dependencies(self, s) if d != s.id] for s in self.stages}
        order: list[str] = []
        done: set[str] = set()
        while len(order) < len(deps):
            progressed = False
            for stage_id in deps:
                if stage_id not in done and all(d in done for d in deps[stage_id]):
                    order.append(stage_id)
                    done.add(stage_id)
                    progressed = True
            if not progressed:
                raise ValueError(f"stage DAG has a cycle among {sorted(set(deps) - done)}")
        return tuple(order)


def _stage_dependencies(plan: MissionPlan, stage: Stage) -> list[str]:
    """Every stage ``stage`` runs after: explicit ``depends_on`` plus binding sources, in declaration order."""
    out = list(stage.depends_on)
    for binding in stage.inputs:
        if binding.kind == "stage" and binding.source_stage and binding.source_stage not in out:
            out.append(binding.source_stage)
    return out


def _without(data: dict, *keys: str) -> dict:
    return {k: v for k, v in data.items() if k not in keys}


def _digest_view(data: dict) -> dict:
    """The semantic view the plan digest hashes.

    Drops only the schema's own ``description`` fields (stages, constraints,
    verifier requirements), never keys inside a constant binding's value.
    Constant values are hashed as exact canonical JSON: they carry ids and
    seeds, which the 12-significant-digit float quantisation of
    ``canonical_digest`` would otherwise collapse.
    """
    out = dict(data)
    for section in ("constraints", "verifier_requirements"):
        out[section] = [_without(item, "description") for item in out.get(section, ())]
    stages = []
    for stage in out.get("stages", ()):
        stage = _without(stage, "description")
        stage["inputs"] = [
            {**b, "value": "exact:" + json.dumps(b["value"], sort_keys=True, separators=(",", ":"),
                                                 allow_nan=True)}
            if b.get("kind") == "constant" and "value" in b else b
            for b in stage.get("inputs", ())]
        stages.append(stage)
    out["stages"] = stages
    return out


def _number(value: Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _valid_name(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and not any(ch.isspace() for ch in value)


def _parse_timestamp(value: Any) -> datetime | None:
    """An ISO 8601 timestamp as an aware datetime (naive input is taken as UTC), or ``None`` when unparseable."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00") if value.endswith("Z") else value)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=timezone.utc)


def _as_datetime(value: datetime | str | None) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    return _parse_timestamp(value)


def approve(plan: MissionPlan, approver: str, approved_at: str, *, expires_at: str | None = None,
            note: str = "") -> MissionPlan:
    """A copy of ``plan`` carrying an :class:`Approval` bound to its current digest.

    The digest excludes the approval, so approving does not move the digest
    it binds. Any later semantic edit makes the approval stale.
    """
    return replace(plan, approval=Approval(approver=approver, plan_digest=plan.digest(),
                                           approved_at=approved_at, expires_at=expires_at, note=note))


def is_approved(plan: MissionPlan, *, supported_tools: Collection[str] | None = None,
                now: datetime | str | None = None) -> bool:
    """Whether ``plan`` carries an approval that :func:`validate_plan` accepts (digest-bound, unexpired)."""
    return plan.approval is not None and validate_plan(plan, supported_tools=supported_tools, now=now) == []


def _schema_errors(document: Any) -> list[PlanError]:
    """Validate a dict against the packaged schema; one ``PlanError`` per violation."""
    validator = Draft202012Validator(load_schema(PLAN_SCHEMA))
    found = sorted(validator.iter_errors(document), key=lambda e: [str(p) for p in e.absolute_path])
    return [PlanError(PlanErrorCode.SCHEMA, "/" + "/".join(str(p) for p in e.absolute_path), e.message)
            for e in found]


def schema_for(document: Any, schemas: Mapping[str, str]) -> str:
    """The schema a document's ``schemaVersion`` names, or the newest when it names no known version."""
    version = document.get("schemaVersion") if isinstance(document, Mapping) else None
    return schemas.get(version, schemas[PLAN_SCHEMA_VERSION])


def parse_plan(data: Mapping, *, supported_tools: Collection[str] | None = None,
               now: datetime | str | None = None) -> MissionPlan:
    """Parse untrusted dict input: schema, then ``from_dict``, then ``validate_plan``.

    Raises one :class:`InvalidPlanError` carrying every error found at the
    first failing stage.
    """
    errors = _schema_errors(data)
    if errors:
        raise InvalidPlanError(errors)
    plan = MissionPlan.from_dict(data)
    errors = validate_plan(plan, supported_tools=supported_tools, now=now)
    if errors:
        raise InvalidPlanError(errors)
    return plan


def load_plan(path, *, validate: bool = True, supported_tools: Collection[str] | None = None,
              now: datetime | str | None = None) -> MissionPlan:
    """Read a mission-plan JSON document from disk, validated by default."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object at the top level, got {type(data).__name__}")
    if validate:
        return parse_plan(data, supported_tools=supported_tools, now=now)
    return MissionPlan.from_dict(data)


def write_plan(plan: MissionPlan, path, *, validate: bool = True,
               supported_tools: Collection[str] | None = None) -> None:
    """Validate (by default) and write ``plan`` to disk as JSON."""
    if validate:
        errors = validate_plan(plan, supported_tools=supported_tools)
        if errors:
            raise InvalidPlanError(errors)
    Path(path).write_text(json.dumps(plan.to_dict(), indent=2), encoding="utf-8")


class _Collector:
    def __init__(self):
        self.errors: list[PlanError] = []

    def __call__(self, code: PlanErrorCode, path: str, message: str) -> None:
        self.errors.append(PlanError(code, path, message))

    def unit(self, text: Any, path: str, *, allow_empty: bool = False) -> bool:
        if not isinstance(text, str) or not text.strip():
            if allow_empty:
                return True
            self(PlanErrorCode.INVALID_VALUE, path, "a unit must be a non-empty string")
            return False
        try:
            parse_unit(text)
        except UnitError as exc:
            self(PlanErrorCode.UNKNOWN_UNIT, path, str(exc))
            return False
        return True

    def enum(self, value: Any, allowed: tuple[str, ...], path: str) -> bool:
        if value not in allowed:
            self(PlanErrorCode.INVALID_VALUE, path, f"{value!r} is not one of {list(allowed)}")
            return False
        return True

    def finite(self, value: Any, path: str) -> bool:
        if not _number(value):
            self(PlanErrorCode.INVALID_VALUE, path, f"{value!r} is not a number")
            return False
        try:
            finite = math.isfinite(value)
        except OverflowError:  # an int beyond float range
            finite = False
        if not finite:
            self(PlanErrorCode.NON_FINITE, path, f"{value!r} is not finite")
            return False
        return True

    def positive(self, value: Any, path: str) -> None:
        if self.finite(value, path) and value <= 0:
            self(PlanErrorCode.NON_POSITIVE, path, f"value must be positive, got {value}")

    def unique(self, names: Sequence[Any], path: str) -> None:
        seen: set[str] = set()
        for i, name in enumerate(names):
            if not _valid_name(name):
                self(PlanErrorCode.INVALID_NAME, f"{path}/{i}", f"{name!r} is not a valid name")
            elif name in seen:
                self(PlanErrorCode.DUPLICATE_NAME, f"{path}/{i}", f"name {name!r} is declared twice")
            else:
                seen.add(name)


def _check_resource(err: _Collector, item, path: str, *, quantity: str) -> None:
    err.enum(item.kind, RESOURCE_KINDS, f"{path}/kind")
    # data and compute are counted, not measured: an empty unit (a count) is allowed for them.
    err.unit(item.unit, f"{path}/unit", allow_empty=item.kind in ("data", "compute"))
    value = getattr(item, quantity)
    if quantity == "limit":
        err.positive(value, f"{path}/{quantity}")
    elif err.finite(value, f"{path}/{quantity}") and value < 0:
        err(PlanErrorCode.NON_POSITIVE, f"{path}/{quantity}", f"{quantity} must be >= 0, got {value}")


def _check_cycle(err: _Collector, plan: MissionPlan) -> None:
    deps = {s.id: [d for d in _stage_dependencies(plan, s) if d != s.id and any(t.id == d for t in plan.stages)]
            for s in plan.stages}
    order: list[str] = []
    done: set[str] = set()
    while len(order) < len(deps):
        progressed = False
        for stage_id in deps:
            if stage_id not in done and all(d in done for d in deps[stage_id]):
                order.append(stage_id)
                done.add(stage_id)
                progressed = True
        if not progressed:
            err(PlanErrorCode.CYCLE, "/stages",
                f"stage DAG has a cycle among {sorted(set(deps) - done)}")
            return


def validate_approval(plan: MissionPlan, approval: Approval, *,
                      now: datetime | str | None = None) -> list[PlanError]:
    """Digest and expiry checks for one approval against ``plan``; empty when it binds and is current."""
    err = _Collector()
    if not _valid_name(approval.approver):
        err(PlanErrorCode.APPROVAL_INVALID, "/approval/approver", "an approval needs a non-empty approver")
    if not isinstance(approval.plan_digest, str) or not DIGEST_PATTERN.match(approval.plan_digest):
        err(PlanErrorCode.APPROVAL_INVALID, "/approval/plan_digest",
            "plan_digest must be a 64-digit lowercase hex SHA-256")
    elif approval.plan_digest != plan.digest():
        err(PlanErrorCode.APPROVAL_DIGEST_MISMATCH, "/approval/plan_digest",
            "the approval was given for a different plan (its digest no longer matches); re-approve")
    approved_at = _parse_timestamp(approval.approved_at)
    if approved_at is None:
        err(PlanErrorCode.APPROVAL_INVALID, "/approval/approved_at",
            f"{approval.approved_at!r} is not an ISO 8601 timestamp")
    expires_at = None
    if approval.expires_at is not None:
        expires_at = _parse_timestamp(approval.expires_at)
        if expires_at is None:
            err(PlanErrorCode.APPROVAL_INVALID, "/approval/expires_at",
                f"{approval.expires_at!r} is not an ISO 8601 timestamp")
    if approved_at is not None and expires_at is not None and expires_at <= approved_at:
        err(PlanErrorCode.APPROVAL_INVALID, "/approval/expires_at", "expires_at must be after approved_at")
    moment = _as_datetime(now)
    if moment is not None:
        if approved_at is not None and approved_at > moment:
            err(PlanErrorCode.APPROVAL_INVALID, "/approval/approved_at", "approved_at is in the future")
        if expires_at is not None and expires_at <= moment:
            err(PlanErrorCode.APPROVAL_STALE, "/approval/expires_at", "the approval has expired")
    return err.errors


def validate_plan(plan: MissionPlan, *, supported_tools: Collection[str] | None = None,
                  now: datetime | str | None = None) -> list[PlanError]:
    """Every semantic error in ``plan``, each with a specific ``PlanErrorCode``; empty when valid.

    ``supported_tools`` is the allowlist of tool ids the caller can run;
    ``None`` means :data:`SUPPORTED_TOOLS` (empty: no tool is supported
    until an executor supplies its ids). ``now`` judges approval expiry.
    """
    err = _Collector()
    allowed_tools = SUPPORTED_TOOLS if supported_tools is None else frozenset(supported_tools)
    if not _valid_name(plan.id):
        err(PlanErrorCode.INVALID_NAME, "/id", f"plan id {plan.id!r} is not a valid name")
    if not isinstance(plan.version, str) or not VERSION_PATTERN.match(plan.version):
        err(PlanErrorCode.INVALID_VERSION, "/version",
            f"plan version {plan.version!r} must be semver (e.g. '0.1.0')")
    if not plan.stages:
        err(PlanErrorCode.NO_STAGES, "/stages", "a plan needs at least one stage")

    by_id: dict[str, Stage] = {}
    for i, stage in enumerate(plan.stages):
        if _valid_name(stage.id) and stage.id not in by_id:
            by_id.setdefault(stage.id, stage)
    err.unique([s.id for s in plan.stages], "/stages")

    for i, stage in enumerate(plan.stages):
        path = f"/stages/{i}"
        err.enum(stage.kind, STAGE_KINDS, f"{path}/kind")
        if stage.tool_id is not None:
            if not isinstance(stage.tool_id, str) or not TOOL_ID_PATTERN.match(stage.tool_id):
                err(PlanErrorCode.INVALID_NAME, f"{path}/tool_id",
                    f"tool id {stage.tool_id!r} must be dotted lower-case identifiers ending in a .vN segment")
            elif stage.tool_id not in allowed_tools:
                err(PlanErrorCode.UNSUPPORTED_TOOL, f"{path}/tool_id",
                    f"tool {stage.tool_id!r} is not in the supported tools")
        outputs = {o.name: o for o in stage.outputs if _valid_name(o.name)}
        err.unique([o.name for o in stage.outputs], f"{path}/outputs")
        for j, output in enumerate(stage.outputs):
            if not isinstance(output.type, str) or not output.type.strip():
                err(PlanErrorCode.INVALID_VALUE, f"{path}/outputs/{j}/type",
                    "an output needs a non-empty type")
        err.unique(list(stage.depends_on), f"{path}/depends_on")
        for j, dep in enumerate(stage.depends_on):
            if dep == stage.id:
                err(PlanErrorCode.SELF_DEPENDENCY, f"{path}/depends_on/{j}",
                    f"stage {stage.id!r} depends on itself")
            elif dep not in by_id:
                err(PlanErrorCode.UNKNOWN_STAGE, f"{path}/depends_on/{j}",
                    f"stage {stage.id!r} depends on unknown stage {dep!r}")
        err.unique([b.name for b in stage.inputs], f"{path}/inputs")
        for j, binding in enumerate(stage.inputs):
            bpath = f"{path}/inputs/{j}"
            if not isinstance(binding.type, str) or not binding.type.strip():
                err(PlanErrorCode.INVALID_VALUE, f"{bpath}/type", "a binding needs a non-empty type")
            if binding.kind == "stage":
                if not binding.source_stage or not binding.source_output:
                    err(PlanErrorCode.INVALID_VALUE, bpath,
                        "a stage binding needs source_stage and source_output")
                    continue
                if binding.source_stage == stage.id:
                    err(PlanErrorCode.SELF_DEPENDENCY, f"{bpath}/source_stage",
                        f"stage {stage.id!r} binds its own output {binding.source_output!r}")
                elif binding.source_stage not in by_id:
                    err(PlanErrorCode.UNKNOWN_STAGE, f"{bpath}/source_stage",
                        f"binding {binding.name!r} reads from unknown stage {binding.source_stage!r}")
                elif binding.source_stage not in stage.depends_on:
                    err(PlanErrorCode.MISSING_DEPENDENCY, f"{bpath}/source_stage",
                        f"stage {stage.id!r} binds {binding.source_stage!r} without listing it in depends_on")
                if binding.source_stage in by_id:
                    source = by_id[binding.source_stage]
                    producer = {o.name: o for o in source.outputs}.get(binding.source_output)
                    if producer is None:
                        err(PlanErrorCode.UNKNOWN_OUTPUT, f"{bpath}/source_output",
                            f"stage {binding.source_stage!r} declares no output {binding.source_output!r}")
                    elif producer.type != binding.type:
                        err(PlanErrorCode.TYPE_MISMATCH, f"{bpath}/type",
                            f"binding {binding.name!r} declares type {binding.type!r} but "
                            f"{binding.source_stage!r}.{binding.source_output!r} has type {producer.type!r}")
            elif binding.kind == "constant":
                if binding.value is _UNSET:
                    err(PlanErrorCode.MISSING_BINDING_VALUE, f"{bpath}/value",
                        f"constant binding {binding.name!r} has no value")
                if binding.source_stage or binding.source_output:
                    err(PlanErrorCode.INVALID_VALUE, bpath,
                        "a constant binding takes no source_stage/source_output")
            else:
                err(PlanErrorCode.INVALID_VALUE, f"{bpath}/kind",
                    f"binding kind {binding.kind!r} is not one of ['stage', 'constant']")
        for j, requirement in enumerate(stage.resources):
            _check_resource(err, requirement, f"{path}/resources/{j}", quantity="quantity")

    _check_cycle(err, plan)

    err.unique([r.name for r in plan.resources], "/resources")
    for i, budget in enumerate(plan.resources):
        _check_resource(err, budget, f"/resources/{i}", quantity="limit")

    err.unique([c.name for c in plan.constraints], "/constraints")
    stage_outputs = {f"{s.id}.{o.name}" for s in plan.stages if isinstance(s.id, str)
                     for o in s.outputs if isinstance(o.name, str)}
    resource_names = {r.name for r in plan.resources}
    for i, constraint in enumerate(plan.constraints):
        path = f"/constraints/{i}"
        err.enum(constraint.sense, CONSTRAINT_SENSES, f"{path}/sense")
        err.enum(constraint.origin, ORIGINS, f"{path}/origin")
        err.finite(constraint.value, f"{path}/value")
        if constraint.unit:
            err.unit(constraint.unit, f"{path}/unit")
        if constraint.locked and constraint.origin != "user":
            err(PlanErrorCode.LOCKED_NON_USER, f"{path}/locked",
                f"only user constraints may be locked, not {constraint.origin!r}")
        # Ids and budget names may themselves contain '.', so match the
        # declared names instead of splitting the subject.
        subject = constraint.subject
        if subject in stage_outputs or subject in resource_names:
            pass
        elif "." in subject:
            owners = [s for s in by_id if subject.startswith(s + ".")]
            if not owners:
                err(PlanErrorCode.UNKNOWN_STAGE, f"{path}/subject",
                    f"constraint {constraint.name!r} limits unknown stage {subject.split('.', 1)[0]!r}")
            else:
                stage_id = max(owners, key=len)
                err(PlanErrorCode.UNKNOWN_OUTPUT, f"{path}/subject",
                    f"stage {stage_id!r} declares no output {subject[len(stage_id) + 1:]!r}")
        else:
            err(PlanErrorCode.UNKNOWN_RESOURCE, f"{path}/subject",
                f"constraint {constraint.name!r} limits unknown resource {subject!r}")

    err.unique([v.name for v in plan.verifier_requirements], "/verifier_requirements")
    for i, requirement in enumerate(plan.verifier_requirements):
        path = f"/verifier_requirements/{i}"
        err.enum(requirement.method, VERIFICATION_METHODS, f"{path}/method")
        if not isinstance(requirement.observable, str) or not requirement.observable.strip():
            err(PlanErrorCode.INVALID_VALUE, f"{path}/observable",
                "a verifier requirement needs a non-empty observable")
        if requirement.tolerance is not None:
            err.positive(requirement.tolerance, f"{path}/tolerance")

    if plan.approval is not None:
        err.errors.extend(validate_approval(plan, plan.approval, now=now))
    return err.errors
