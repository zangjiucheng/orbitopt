"""Event and synchronization semantics for the integrated digital twin (E23-01).

Freezes the coupling and timing contracts E23-02 composes stages under,
before any coupled execution exists. This module declares; it does not run
anything. Concretely it fixes:

* **One timebase.** A :class:`CoupledWorkflow` carries exactly one timescale
  (the package's one epoch vocabulary) and one origin. Every time in the
  workflow is elapsed seconds ``t_s`` from that origin. Mixing timescales,
  or reading a sample in another timescale's units, is unrepresentable:
  there is no per-stage timescale field.
* **Event semantics.** A :class:`TwinEvent` is an instant at ``t_s``. The
  pre-event state holds for ``t < t_s`` and the post-event state for
  ``t >= t_s``; no stage may step *over* an event or interpolate *across*
  one. Events at the same instant apply in a deterministic order
  (``t_s``, then ``priority`` low-first, then ``event_id``), independent of
  declaration order. ``discontinuity`` events additionally forbid chorded
  interpolation across the instant (the E10-04 rule: reconstruct from the
  left sample, never chord across a jump).
* **Synchronization.** A :class:`SynchronizationPolicy` names the master
  clock (``event_driven`` or a ``common_grid``), the maximum step, the
  alignment tolerance, the interpolation rule and the event-landing rule.
  Extrapolation is fail-closed (the only representable value is ``False``).
  A consumer may use a producer sample only when the sample is not from the
  future beyond ``sync_tolerance_s`` (causality).
* **Coupling.** A :class:`Coupling` names one producer stage, one consumer
  stage and one payload from a closed per-domain vocabulary, how the
  consumer samples it (``at_event`` / ``at_step`` / ``on_request``) and how
  stale a held sample may be. Couplings form a directed acyclic graph:
  a stage may not feed itself, directly or transitively.

Stage kinds reuse the existing vocabularies (attitude stage kinds and
subsystem kinds) instead of inventing a second dialect; the orbit domain
contributes ``propagation``. Stdlib only (plus jsonschema, a base
dependency), like the rest of the contract layer.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Mapping

from orbitopt.attitude.contracts import STAGE_KINDS as ATTITUDE_STAGE_KINDS
from orbitopt.flightlab.contract import FRAMES
from orbitopt.mission.contract import EPOCH_TIMESCALES
from orbitopt.subsystems.ports import KINDS as SUBSYSTEM_KINDS

SCHEMA_VERSION = "digital-twin-1.0"
SCHEMA_FILE = "digital-twin-1.0.json"
MISSION_FRAMES = FRAMES

DOMAINS = ("orbit", "attitude", "subsystem")
STAGE_KINDS_BY_DOMAIN = {
    "orbit": ("propagation",),
    "attitude": tuple(ATTITUDE_STAGE_KINDS),
    "subsystem": tuple(SUBSYSTEM_KINDS),
}

EVENT_KINDS = ("stage_boundary", "eclipse_entry", "eclipse_exit",
               "ground_contact_start", "ground_contact_end",
               "attitude_mode_change", "maneuver", "subsystem_mode_change",
               "scheduled")
EVENT_ORIGINS = ("scheduled", "detected", "stage_boundary")
SYNC_MODES = ("event_driven", "common_grid")
INTERPOLATIONS = ("linear", "left_hold", "nearest")
EVENT_HANDLINGS = ("stop_at_event", "substep_to_event")
SAMPLING_MODES = ("at_event", "at_step", "on_request")
PAYLOADS_BY_DOMAIN = {
    "orbit": ("orbit_state", "illumination", "ground_geometry"),
    "attitude": ("attitude_state", "pointing_direction"),
    "subsystem": ("subsystem_budget",),
}

#: Effects no E23-01 contract models; disclosed on every workflow so a
#: coupled run cannot silently read as full closed-loop truth.
NOT_MODELLED = ("closed_loop_feedback", "latency_and_jitter",
                "ephemeris_uncertainty", "subsystem_feedback_to_dynamics")


class TwinContractError(ValueError):
    """A twin workflow, stage, event, coupling or policy violates the contract."""


def _finite(value, where: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise TwinContractError(f"{where}: {value!r} is not a number") from exc
    if not math.isfinite(out):
        raise TwinContractError(f"{where}: {value!r} is not finite")
    return out


def _nonempty(value, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TwinContractError(f"{where} must be a non-blank string, got {value!r}")
    return value


@lru_cache(maxsize=None)
def _schema() -> dict:
    traversable = resources.files("orbitopt").joinpath("schemas", SCHEMA_FILE)
    try:
        return json.loads(traversable.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise TwinContractError(f"No packaged schema file orbitopt/schemas/{SCHEMA_FILE}") from exc


def validate_document(doc: Mapping, *, where: str = "digital-twin document") -> None:
    """Validate against the packaged schema. Cross-field rules are enforced
    by the dataclass constructors, which every ``from_dict`` calls."""
    import jsonschema

    try:
        jsonschema.validate(instance=dict(doc), schema=_schema())
    except jsonschema.ValidationError as exc:
        raise TwinContractError(f"{where} violates {SCHEMA_FILE}: {exc.message}") from exc


@dataclass(frozen=True)
class TwinStage:
    """One stage declaration over ``[start_s, end_s]`` on the workflow timebase."""

    stage_id: str
    domain: str
    kind: str
    start_s: float
    end_s: float
    frame: str = "GCRS"

    def __post_init__(self):
        _nonempty(self.stage_id, "TwinStage.stage_id")
        if self.domain not in DOMAINS:
            raise TwinContractError(f"stage {self.stage_id}: domain {self.domain!r} not in {DOMAINS}")
        if self.kind not in STAGE_KINDS_BY_DOMAIN[self.domain]:
            raise TwinContractError(
                f"stage {self.stage_id}: kind {self.kind!r} not in "
                f"{STAGE_KINDS_BY_DOMAIN[self.domain]} for domain {self.domain!r}")
        if self.frame not in MISSION_FRAMES:
            raise TwinContractError(f"stage {self.stage_id}: frame {self.frame!r} not in {MISSION_FRAMES}")
        start, end = _finite(self.start_s, "TwinStage.start_s"), _finite(self.end_s, "TwinStage.end_s")
        if end <= start:
            raise TwinContractError(f"stage {self.stage_id}: end_s {end} must exceed start_s {start}")
        object.__setattr__(self, "start_s", start)
        object.__setattr__(self, "end_s", end)

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def active_at(self, t_s: float) -> bool:
        """Active on the half-open interval ``[start_s, end_s)``: a stage
        ending at ``t`` hands over to the next stage at ``t`` itself."""
        return self.start_s <= t_s < self.end_s

    def to_dict(self) -> dict:
        return {"stage_id": self.stage_id, "domain": self.domain, "kind": self.kind,
                "start_s": self.start_s, "end_s": self.end_s, "frame": self.frame}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "TwinStage":
        return cls(stage_id=str(doc["stage_id"]), domain=str(doc["domain"]), kind=str(doc["kind"]),
                   start_s=doc["start_s"], end_s=doc["end_s"],
                   frame=str(doc.get("frame", "GCRS")))


@dataclass(frozen=True)
class TwinEvent:
    """An instant ``t_s`` at which state or mode changes.

    Pre-event state holds for ``t < t_s``; post-event state for
    ``t >= t_s``. ``discontinuity`` marks a jump (cutoff, separation,
    eclipse entry) across which interpolation must not chord.
    ``applies_to`` is a stage id, or ``None`` for a workflow-wide event.
    """

    event_id: str
    kind: str
    t_s: float
    priority: int = 0
    origin: str = "scheduled"
    applies_to: str | None = None
    discontinuity: bool = False

    def __post_init__(self):
        _nonempty(self.event_id, "TwinEvent.event_id")
        if self.kind not in EVENT_KINDS:
            raise TwinContractError(f"event {self.event_id}: kind {self.kind!r} not in {EVENT_KINDS}")
        if self.origin not in EVENT_ORIGINS:
            raise TwinContractError(f"event {self.event_id}: origin {self.origin!r} not in {EVENT_ORIGINS}")
        if not isinstance(self.priority, int) or isinstance(self.priority, bool):
            raise TwinContractError(f"event {self.event_id}: priority must be an int, got {self.priority!r}")
        if self.applies_to is not None:
            _nonempty(self.applies_to, f"event {self.event_id} applies_to")
        if not isinstance(self.discontinuity, bool):
            raise TwinContractError(f"event {self.event_id}: discontinuity must be a bool")
        object.__setattr__(self, "t_s", _finite(self.t_s, "TwinEvent.t_s"))

    def order_key(self) -> tuple[float, int, str]:
        """Deterministic application order: time, then priority, then id."""
        return (self.t_s, self.priority, self.event_id)

    def to_dict(self) -> dict:
        return {"event_id": self.event_id, "kind": self.kind, "t_s": self.t_s,
                "priority": self.priority, "origin": self.origin,
                "applies_to": self.applies_to, "discontinuity": self.discontinuity}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "TwinEvent":
        return cls(event_id=str(doc["event_id"]), kind=str(doc["kind"]), t_s=doc["t_s"],
                   priority=doc.get("priority", 0), origin=str(doc.get("origin", "scheduled")),
                   applies_to=doc.get("applies_to"),
                   discontinuity=bool(doc.get("discontinuity", False)))


def sort_events(events) -> tuple[TwinEvent, ...]:
    """Events in application order (time, priority, id), duplicates by id refused."""
    ordered = tuple(sorted(events, key=lambda e: e.order_key()))
    ids = [e.event_id for e in ordered]
    if len(set(ids)) != len(ids):
        raise TwinContractError(f"duplicate event ids: {sorted({i for i in ids if ids.count(i) > 1})}")
    return ordered


@dataclass(frozen=True)
class SynchronizationPolicy:
    """How coupled stages advance on the one timebase.

    Both event-landing rules land exactly on an event and restart (or
    substep) from the post-event state; neither steps over an event.
    ``extrapolation`` is frozen to ``False``: a consumer outside a
    producer's sampled span holds or refuses, never extrapolates.
    """

    mode: str = "event_driven"
    max_step_s: float = 10.0
    sync_tolerance_s: float = 0.0
    interpolation: str = "linear"
    event_handling: str = "stop_at_event"
    extrapolation: bool = False

    def __post_init__(self):
        if self.mode not in SYNC_MODES:
            raise TwinContractError(f"sync mode {self.mode!r} not in {SYNC_MODES}")
        if self.interpolation not in INTERPOLATIONS:
            raise TwinContractError(f"interpolation {self.interpolation!r} not in {INTERPOLATIONS}")
        if self.event_handling not in EVENT_HANDLINGS:
            raise TwinContractError(f"event_handling {self.event_handling!r} not in {EVENT_HANDLINGS}")
        if self.extrapolation is not False:
            raise TwinContractError("extrapolation is frozen to False: consumers may hold or "
                                    "refuse outside a producer's span, never extrapolate")
        step = _finite(self.max_step_s, "SynchronizationPolicy.max_step_s")
        if step <= 0.0:
            raise TwinContractError(f"max_step_s must be positive, got {step}")
        tol = _finite(self.sync_tolerance_s, "SynchronizationPolicy.sync_tolerance_s")
        if not 0.0 <= tol < step:
            raise TwinContractError(f"sync_tolerance_s {tol} must satisfy 0 <= tolerance < max_step_s {step}")
        object.__setattr__(self, "max_step_s", step)
        object.__setattr__(self, "sync_tolerance_s", tol)

    def check_causal(self, producer_t_s: float, consumer_t_s: float) -> None:
        """Refuse a producer sample from the future beyond tolerance."""
        producer_t_s = _finite(producer_t_s, "producer_t_s")
        consumer_t_s = _finite(consumer_t_s, "consumer_t_s")
        if producer_t_s > consumer_t_s + self.sync_tolerance_s:
            raise TwinContractError(
                f"non-causal coupling: producer sample at {producer_t_s} used at consumer "
                f"time {consumer_t_s} (sync_tolerance_s={self.sync_tolerance_s})")

    def check_stale(self, producer_t_s: float, consumer_t_s: float, max_staleness_s: float) -> None:
        producer_t_s = _finite(producer_t_s, "producer_t_s")
        consumer_t_s = _finite(consumer_t_s, "consumer_t_s")
        if producer_t_s > consumer_t_s + self.sync_tolerance_s:
            self.check_causal(producer_t_s, consumer_t_s)
        if consumer_t_s - producer_t_s > max_staleness_s:
            raise TwinContractError(
                f"stale coupling: producer sample at {producer_t_s} used at {consumer_t_s} "
                f"(age {consumer_t_s - producer_t_s} > max_staleness_s {max_staleness_s})")

    def to_dict(self) -> dict:
        return {"mode": self.mode, "max_step_s": self.max_step_s,
                "sync_tolerance_s": self.sync_tolerance_s, "interpolation": self.interpolation,
                "event_handling": self.event_handling, "extrapolation": self.extrapolation}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "SynchronizationPolicy":
        return cls(mode=str(doc.get("mode", "event_driven")),
                   max_step_s=doc.get("max_step_s", 10.0),
                   sync_tolerance_s=doc.get("sync_tolerance_s", 0.0),
                   interpolation=str(doc.get("interpolation", "linear")),
                   event_handling=str(doc.get("event_handling", "stop_at_event")),
                   extrapolation=doc.get("extrapolation", False))


@dataclass(frozen=True)
class Coupling:
    """One producer -> consumer data flow, over the workflow timebase."""

    producer_stage: str
    consumer_stage: str
    payload: str
    sampling: str = "at_step"
    max_staleness_s: float = 10.0

    def __post_init__(self):
        _nonempty(self.producer_stage, "Coupling.producer_stage")
        _nonempty(self.consumer_stage, "Coupling.consumer_stage")
        if self.producer_stage == self.consumer_stage:
            raise TwinContractError(f"coupling {self.producer_stage!r} -> itself is not a coupling")
        if self.sampling not in SAMPLING_MODES:
            raise TwinContractError(f"sampling {self.sampling!r} not in {SAMPLING_MODES}")
        staleness = _finite(self.max_staleness_s, "Coupling.max_staleness_s")
        if staleness < 0.0:
            raise TwinContractError(f"max_staleness_s must be >= 0, got {staleness}")
        object.__setattr__(self, "max_staleness_s", staleness)

    def to_dict(self) -> dict:
        return {"producer_stage": self.producer_stage, "consumer_stage": self.consumer_stage,
                "payload": self.payload, "sampling": self.sampling,
                "max_staleness_s": self.max_staleness_s}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "Coupling":
        return cls(producer_stage=str(doc["producer_stage"]),
                   consumer_stage=str(doc["consumer_stage"]), payload=str(doc["payload"]),
                   sampling=str(doc.get("sampling", "at_step")),
                   max_staleness_s=doc.get("max_staleness_s", 10.0))


def _check_acyclic(couplings, stage_ids) -> None:
    edges: dict[str, set[str]] = {sid: set() for sid in stage_ids}
    for coupling in couplings:
        edges.setdefault(coupling.producer_stage, set()).add(coupling.consumer_stage)
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(node: str, path: tuple[str, ...]) -> None:
        if node in visited:
            return
        if node in visiting:
            raise TwinContractError(f"coupling cycle: {' -> '.join((*path, node))}")
        visiting.add(node)
        for nxt in sorted(edges.get(node, ())):
            visit(nxt, (*path, node))
        visiting.discard(node)
        visited.add(node)

    for sid in sorted(edges):
        visit(sid, ())


@dataclass(frozen=True)
class CoupledWorkflow:
    """The frozen composition contract: stages, events, couplings, policy.

    ``start_s`` / ``end_s`` bound every stage and event; the frame is the
    one frame vocabulary; ``not_modelled`` may only grow relative to
    :data:`NOT_MODELLED` (fail-closed disclosure, as in attitude artifacts).
    """

    workflow_id: str
    timescale: str
    start_s: float
    end_s: float
    stages: tuple[TwinStage, ...]
    events: tuple[TwinEvent, ...] = ()
    couplings: tuple[Coupling, ...] = ()
    frame: str = "GCRS"
    sync: SynchronizationPolicy = field(default_factory=SynchronizationPolicy)
    not_modelled: tuple[str, ...] = NOT_MODELLED
    provenance: str = ""

    def __post_init__(self):
        _nonempty(self.workflow_id, "CoupledWorkflow.workflow_id")
        if self.timescale not in EPOCH_TIMESCALES:
            raise TwinContractError(f"timescale {self.timescale!r} not in {EPOCH_TIMESCALES}")
        if self.frame not in MISSION_FRAMES:
            raise TwinContractError(f"frame {self.frame!r} not in {MISSION_FRAMES}")
        start, end = _finite(self.start_s, "CoupledWorkflow.start_s"), _finite(self.end_s, "CoupledWorkflow.end_s")
        if end <= start:
            raise TwinContractError(f"workflow {self.workflow_id}: end_s {end} must exceed start_s {start}")
        object.__setattr__(self, "start_s", start)
        object.__setattr__(self, "end_s", end)
        if not isinstance(self.sync, SynchronizationPolicy):
            raise TwinContractError("CoupledWorkflow.sync must be a SynchronizationPolicy")
        stages = tuple(self.stages)
        if not stages:
            raise TwinContractError(f"workflow {self.workflow_id}: at least one stage is required")
        for stage in stages:
            if not isinstance(stage, TwinStage):
                raise TwinContractError(f"workflow {self.workflow_id}: stages must be TwinStage")
            if stage.start_s < start or stage.end_s > end:
                raise TwinContractError(
                    f"stage {stage.stage_id}: window [{stage.start_s}, {stage.end_s}) outside "
                    f"workflow window [{start}, {end})")
        ids = [s.stage_id for s in stages]
        if len(set(ids)) != len(ids):
            raise TwinContractError(f"workflow {self.workflow_id}: duplicate stage ids {sorted(ids)}")
        object.__setattr__(self, "stages", stages)
        by_id = {s.stage_id: s for s in stages}
        events = sort_events(self.events)
        for event in events:
            if not isinstance(event, TwinEvent):
                raise TwinContractError(f"workflow {self.workflow_id}: events must be TwinEvent")
            if not start <= event.t_s <= end:
                raise TwinContractError(
                    f"event {event.event_id}: t_s {event.t_s} outside workflow window [{start}, {end}]")
            if event.applies_to is not None and event.applies_to not in by_id:
                raise TwinContractError(
                    f"event {event.event_id}: applies_to {event.applies_to!r} is not a stage")
        object.__setattr__(self, "events", events)
        couplings = tuple(self.couplings)
        for coupling in couplings:
            if not isinstance(coupling, Coupling):
                raise TwinContractError(f"workflow {self.workflow_id}: couplings must be Coupling")
            if coupling.producer_stage not in by_id or coupling.consumer_stage not in by_id:
                raise TwinContractError(
                    f"coupling {coupling.producer_stage!r} -> {coupling.consumer_stage!r}: "
                    f"unknown stage (have {sorted(by_id)})")
            producer, consumer = by_id[coupling.producer_stage], by_id[coupling.consumer_stage]
            if coupling.payload not in PAYLOADS_BY_DOMAIN[producer.domain]:
                raise TwinContractError(
                    f"coupling {coupling.producer_stage!r} ({producer.domain}) cannot produce "
                    f"payload {coupling.payload!r}; allowed: {PAYLOADS_BY_DOMAIN[producer.domain]}")
            if max(producer.start_s, consumer.start_s) >= min(producer.end_s, consumer.end_s):
                raise TwinContractError(
                    f"coupling {coupling.producer_stage!r} -> {coupling.consumer_stage!r}: "
                    f"stage windows [{producer.start_s}, {producer.end_s}) and "
                    f"[{consumer.start_s}, {consumer.end_s}) do not overlap")
        _check_acyclic(couplings, ids)
        object.__setattr__(self, "couplings", couplings)
        not_modelled = tuple(str(x) for x in self.not_modelled)
        missing = [x for x in NOT_MODELLED if x not in not_modelled]
        if missing:
            raise TwinContractError(f"workflow {self.workflow_id}: not_modelled omits {missing}")
        object.__setattr__(self, "not_modelled", not_modelled)
        if self.provenance:
            _nonempty(self.provenance, "CoupledWorkflow.provenance")

    def stage(self, stage_id: str) -> TwinStage:
        for stage in self.stages:
            if stage.stage_id == stage_id:
                return stage
        raise TwinContractError(f"workflow {self.workflow_id}: no stage {stage_id!r}")

    def active_stages(self, t_s: float) -> tuple[TwinStage, ...]:
        """Stages active at ``t_s`` (half-open windows), in declaration order."""
        return tuple(s for s in self.stages if s.active_at(t_s))

    def events_at(self, t_s: float) -> tuple[TwinEvent, ...]:
        """Events exactly at ``t_s``, in application order."""
        return tuple(e for e in self.events if e.t_s == t_s)

    def events_in(self, start_s: float, end_s: float) -> tuple[TwinEvent, ...]:
        """Events with ``start_s <= t_s < end_s``, in application order."""
        return tuple(e for e in self.events if start_s <= e.t_s < end_s)

    def couplings_into(self, consumer_stage: str) -> tuple[Coupling, ...]:
        return tuple(c for c in self.couplings if c.consumer_stage == consumer_stage)

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "coupled-workflow",
                "workflow_id": self.workflow_id, "timescale": self.timescale,
                "start_s": self.start_s, "end_s": self.end_s, "frame": self.frame,
                "sync": self.sync.to_dict(),
                "stages": [s.to_dict() for s in self.stages],
                "events": [e.to_dict() for e in self.events],
                "couplings": [c.to_dict() for c in self.couplings],
                "not_modelled": list(self.not_modelled), "provenance": self.provenance}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "CoupledWorkflow":
        validate_document(doc, where=f"coupled workflow {doc.get('workflow_id', '?')}")
        if doc.get("kind") != "coupled-workflow":
            raise TwinContractError(f"workflow document kind {doc.get('kind')!r} != 'coupled-workflow'")
        return cls(workflow_id=str(doc["workflow_id"]), timescale=str(doc["timescale"]),
                   start_s=doc["start_s"], end_s=doc["end_s"], frame=str(doc.get("frame", "GCRS")),
                   sync=SynchronizationPolicy.from_dict(dict(doc.get("sync", {}))),
                   stages=tuple(TwinStage.from_dict(s) for s in doc["stages"]),
                   events=tuple(TwinEvent.from_dict(e) for e in doc.get("events", [])),
                   couplings=tuple(Coupling.from_dict(c) for c in doc.get("couplings", [])),
                   not_modelled=tuple(doc.get("not_modelled", NOT_MODELLED)),
                   provenance=str(doc.get("provenance", "")))


@dataclass(frozen=True)
class CoupledArtifactManifest:
    """What a composed run produced: one artifact reference per workflow
    stage. The manifest binds exactly the workflow's stages -- no stage may
    be dropped or invented after the fact."""

    workflow_id: str
    stage_artifacts: Mapping[str, str]
    not_modelled: tuple[str, ...] = NOT_MODELLED
    provenance: str = ""

    def __post_init__(self):
        _nonempty(self.workflow_id, "CoupledArtifactManifest.workflow_id")
        artifacts = dict(self.stage_artifacts)
        if not artifacts:
            raise TwinContractError("manifest needs at least one stage artifact")
        for stage_id, ref in artifacts.items():
            _nonempty(stage_id, "manifest stage_artifacts key")
            _nonempty(ref, f"manifest artifact for stage {stage_id!r}")
        object.__setattr__(self, "stage_artifacts", artifacts)
        not_modelled = tuple(str(x) for x in self.not_modelled)
        missing = [x for x in NOT_MODELLED if x not in not_modelled]
        if missing:
            raise TwinContractError(f"manifest {self.workflow_id}: not_modelled omits {missing}")
        object.__setattr__(self, "not_modelled", not_modelled)

    def check_against(self, workflow: CoupledWorkflow) -> None:
        """Refuse a manifest that does not bind exactly ``workflow``'s stages."""
        if self.workflow_id != workflow.workflow_id:
            raise TwinContractError(
                f"manifest workflow {self.workflow_id!r} != workflow {workflow.workflow_id!r}")
        want = {s.stage_id for s in workflow.stages}
        got = set(self.stage_artifacts)
        if got != want:
            raise TwinContractError(
                f"manifest stages {sorted(got)} != workflow stages {sorted(want)}")

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "coupled-artifact-manifest",
                "workflow_id": self.workflow_id,
                "stage_artifacts": dict(self.stage_artifacts),
                "not_modelled": list(self.not_modelled), "provenance": self.provenance}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "CoupledArtifactManifest":
        validate_document(doc, where="coupled artifact manifest")
        if doc.get("kind") != "coupled-artifact-manifest":
            raise TwinContractError(
                f"manifest document kind {doc.get('kind')!r} != 'coupled-artifact-manifest'")
        return cls(workflow_id=str(doc["workflow_id"]),
                   stage_artifacts=dict(doc["stage_artifacts"]),
                   not_modelled=tuple(doc.get("not_modelled", NOT_MODELLED)),
                   provenance=str(doc.get("provenance", "")))
