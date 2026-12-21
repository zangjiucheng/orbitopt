"""Coupled execution of a :class:`~orbitopt.digital_twin.contracts.CoupledWorkflow`
(E23-02).

E23-01 froze the contracts; this module runs them. It composes the three
qualified model families over one timebase without inventing new physics:

* **orbit** stages propagate the named consumer's circular, equatorial
  two-body orbit analytically (the same geometry
  :func:`orbitopt.subsystems.reference.orbit_history` samples), with
  illumination from the E20 cylindrical shadow;
* **attitude** stages run through the existing
  :func:`orbitopt.attitude.propagation.run_stage` PD controller, fed an
  :class:`OrbitHistory` built from the coupled orbit producer's samples;
* **subsystem** stages run the existing E22 reference models through the
  :class:`SubsystemRegistry`, fed :class:`SubsystemContext` records built
  from the coupled orbit producer's samples.

Synchronization is enforced, not assumed: :func:`build_timeline` lands
exactly on every event and never exceeds ``max_step_s``; attitude stages
land on events without resetting controller state. The producer sampler
refuses extrapolation, non-causal
and stale samples, and chorded interpolation across a discontinuity.
Stages execute in coupling-topological order, and the run reports one
artifact per stage plus a :class:`CoupledArtifactManifest` binding exactly
the workflow's stages.

Each attitude stage is a single :func:`run_stage` call on the producer history,
and a subsystem stage is a single registry simulation over the producer
samples -- so a coupled run reduces to the uncoupled runs it composes.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from orbitopt.attitude.contracts import (NOT_MODELLED as ATTITUDE_NOT_MODELLED,
                                         AttitudeArtifact, AttitudeContractError,
                                         AttitudeStage, InertiaTensor, PointingStage,
                                         PointingTarget, SlewStage)
from orbitopt.attitude.propagation import OrbitHistory, OrbitSample, dcm_from_quaternion, integration_steps, run_stage
from orbitopt.environment.constants import EARTH_EQUATORIAL_RADIUS_M, MU_EARTH_M3_S2
from orbitopt.environment.shadow import ShadowBody, cylindrical_shadow_fraction
from orbitopt.subsystems.ports import (SubsystemContractError, SubsystemContext,
                                       SubsystemRegistry)
from orbitopt.subsystems.reference import (REFERENCE_MODELS, ConsumerProfile,
                                           get_consumer)

from .contracts import (NOT_MODELLED, CoupledArtifactManifest, CoupledWorkflow,
                        Coupling, SynchronizationPolicy, TwinContractError,
                        TwinStage)

REPORT_FILENAME = "coupled-run.json"
MANIFEST_FILENAME = "manifest.json"
STAGES_DIRNAME = "stages"

SUBSYSTEM_MODEL_BY_KIND = {
    "power": "lumped-solar-power",
    "thermal": "lumped-node-thermal",
    "communications": "free-space-link-budget",
}

_EPS = 1e-9


def _finite(value, where: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise TwinContractError(f"{where}: {value!r} is not a number") from exc
    if not math.isfinite(out):
        raise TwinContractError(f"{where}: {value!r} is not finite")
    return out


def _vec3(value, where: str) -> tuple[float, float, float]:
    try:
        vec = tuple(float(c) for c in value)
    except (TypeError, ValueError) as exc:
        raise TwinContractError(f"{where}: {value!r} is not a 3-vector") from exc
    if len(vec) != 3 or not all(math.isfinite(c) for c in vec):
        raise TwinContractError(f"{where}: {value!r} must be 3 finite components")
    return vec


def _unit(vec, where: str) -> tuple[float, float, float]:
    v = _vec3(vec, where)
    norm = math.sqrt(sum(c * c for c in v))
    if norm <= 0.0:
        raise TwinContractError(f"{where}: zero vector has no direction")
    return tuple(c / norm for c in v)


# ------------------------------------------------------------------ orbit
@dataclass(frozen=True)
class OrbitPoint:
    """One orbit-producer sample on the workflow timebase."""

    t_s: float
    position_m: tuple[float, float, float]
    velocity_m_s: tuple[float, float, float]
    illumination_fraction: float
    sun_direction: tuple[float, float, float]

    def to_dict(self) -> dict:
        return {"t_s": self.t_s,
                "position_m": list(self.position_m),
                "velocity_m_s": list(self.velocity_m_s),
                "illumination_fraction": self.illumination_fraction,
                "sun_direction": list(self.sun_direction)}


@dataclass(frozen=True)
class OrbitGeometry:
    """Circular equatorial orbit parameters for a named consumer."""

    radius_m: float
    speed_m_s: float
    period_s: float

    @classmethod
    def for_consumer(cls, consumer: ConsumerProfile) -> "OrbitGeometry":
        radius = EARTH_EQUATORIAL_RADIUS_M + consumer.altitude_km * 1e3
        speed = math.sqrt(MU_EARTH_M3_S2 / radius)
        return cls(radius_m=radius, speed_m_s=speed,
                   period_s=2.0 * math.pi * radius / speed)


def circular_orbit_points(consumer: ConsumerProfile, times,
                          *, sun_direction=(1.0, 0.0, 0.0),
                          t0_mjd2000: float = 0.0) -> tuple[OrbitPoint, ...]:
    """Analytic circular-orbit samples at ``times`` (elapsed seconds).

    Angle 0 on +x at ``t_s = 0``, counterclockwise in the equatorial plane.
    ``t_mjd2000`` is ``t0_mjd2000 + t_s / 86400``. Illumination is the E20
    cylindrical shadow against the fixed Sun direction, exactly as
    :func:`orbitopt.subsystems.reference.orbit_history` evaluates it.
    """
    geometry = OrbitGeometry.for_consumer(consumer)
    sun = _unit(sun_direction, "sun_direction")
    sun_pos = tuple(c * 1.495978707e11 for c in sun)
    earth = ShadowBody.earth()
    mean_motion = geometry.speed_m_s / geometry.radius_m
    points = []
    for t in times:
        t = _finite(t, "orbit time")
        angle = mean_motion * t
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        r = (geometry.radius_m * cos_a, geometry.radius_m * sin_a, 0.0)
        v = (-geometry.speed_m_s * sin_a, geometry.speed_m_s * cos_a, 0.0)
        fraction = cylindrical_shadow_fraction(
            r, sun_pos, (0.0, 0.0, 0.0), earth).illumination_fraction
        points.append(OrbitPoint(t_s=t, position_m=r, velocity_m_s=v,
                                 illumination_fraction=fraction, sun_direction=sun))
    return tuple(points)


def orbit_history_from_points(points, frame: str) -> OrbitHistory:
    """An :class:`OrbitHistory` over ``points`` (needs at least two)."""
    pts = tuple(points)
    if len(pts) < 2:
        raise TwinContractError("OrbitHistory needs at least two orbit points")
    return OrbitHistory(frame=frame, samples=tuple(
        OrbitSample(t_s=p.t_s, position_m=p.position_m, velocity_m_s=p.velocity_m_s,
                    sun_direction=p.sun_direction) for p in pts))


def contexts_from_orbit_points(points, consumer: ConsumerProfile,
                               *, t0_mjd2000: float = 0.0) -> tuple[SubsystemContext, ...]:
    """Subsystem contexts from orbit points for ``consumer``."""
    return tuple(SubsystemContext(
        r_m=p.position_m, v_m_s=p.velocity_m_s, t_mjd2000=t0_mjd2000 + p.t_s / 86400.0,
        t_s=p.t_s, illumination_fraction=p.illumination_fraction,
        sun_direction=p.sun_direction, spacecraft=consumer.spacecraft(),
        ground_station_m=consumer.ground_station_m) for p in points)


# ------------------------------------------------------------------ timeline
def build_timeline(workflow: CoupledWorkflow, stage: TwinStage) -> tuple[float, ...]:
    """Sample times for ``stage`` under the workflow's sync policy.

    Both modes land exactly on every event in the stage window and keep
    every gap at or below ``max_step_s``. ``common_grid`` anchors a uniform
    grid at ``stage.start_s`` and inserts event times; ``event_driven``
    takes the window ends plus event times and substeps any gap over
    ``max_step_s`` into equal parts.
    """
    policy = workflow.sync
    events = [e.t_s for e in workflow.events if stage.start_s < e.t_s < stage.end_s]
    if policy.mode == "common_grid":
        times: set[float] = {stage.start_s, stage.end_s}
        t = stage.start_s
        while t < stage.end_s - _EPS:
            if t + policy.max_step_s <= t:
                raise TwinContractError("common grid step cannot advance time")
            t = min(t + policy.max_step_s, stage.end_s)
            times.add(t)
        times.update(events)
        return tuple(sorted(times))
    # event_driven
    breaks = sorted({stage.start_s, stage.end_s, *events})
    times: list[float] = []
    for a, b in zip(breaks, breaks[1:]):
        n = max(1, math.ceil((b - a) / policy.max_step_s - _EPS))
        times.extend(a + (b - a) * k / n for k in range(n))
    times.append(breaks[-1])
    return tuple(times)


def topological_order(workflow: CoupledWorkflow) -> tuple[TwinStage, ...]:
    """Stages producers-first (coupling DAG); declaration order breaks ties."""
    indegree = {s.stage_id: 0 for s in workflow.stages}
    consumers: dict[str, list[str]] = {s.stage_id: [] for s in workflow.stages}
    for coupling in workflow.couplings:
        indegree[coupling.consumer_stage] += 1
        consumers[coupling.producer_stage].append(coupling.consumer_stage)
    ready = [s.stage_id for s in workflow.stages if indegree[s.stage_id] == 0]
    ordered: list[str] = []
    by_id = {s.stage_id: s for s in workflow.stages}
    while ready:
        sid = ready.pop(0)
        ordered.append(sid)
        for nxt in consumers[sid]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                ready.append(nxt)
    if len(ordered) != len(workflow.stages):  # unreachable: contract rejects cycles
        raise TwinContractError(f"workflow {workflow.workflow_id}: coupling cycle")
    return tuple(by_id[sid] for sid in ordered)


# ------------------------------------------------------------------ payloads
def orbit_payload(point: OrbitPoint, payload: str, ground_station_m) -> dict:
    if payload == "orbit_state":
        return {"t_s": point.t_s, "position_m": list(point.position_m),
                "velocity_m_s": list(point.velocity_m_s)}
    if payload == "illumination":
        return {"t_s": point.t_s, "illumination_fraction": point.illumination_fraction}
    if payload == "ground_geometry":
        los = tuple(point.position_m[i] - ground_station_m[i] for i in range(3))
        range_m = math.sqrt(sum(c * c for c in los))
        sin_el = sum(los[i] * ground_station_m[i] for i in range(3)) / (
            range_m * math.sqrt(sum(c * c for c in ground_station_m)))
        return {"t_s": point.t_s, "range_m": range_m,
                "elevation_deg": math.degrees(math.asin(max(-1.0, min(1.0, sin_el))))}
    raise TwinContractError(f"orbit stage cannot produce payload {payload!r}")


def attitude_payload(sample, payload: str) -> dict:
    if payload == "attitude_state":
        return {"t_s": sample.t_s, "quaternion": list(sample.quaternion),
                "omega_rad_s": list(sample.omega_rad_s)}
    if payload == "pointing_direction":
        dcm = dcm_from_quaternion(sample.quaternion)
        return {"t_s": sample.t_s, "body_axis": [1.0, 0.0, 0.0],
                "inertial_direction": [dcm[0][0], dcm[1][0], dcm[2][0]]}
    raise TwinContractError(f"attitude stage cannot produce payload {payload!r}")


def subsystem_payload(series, index: int, payload: str) -> dict:
    if payload != "subsystem_budget":
        raise TwinContractError(f"subsystem stage cannot produce payload {payload!r}")
    return {"t_s": series.t_s[index],
            "values": {c.name: c.values[index] for c in series.channels}}


def _interp_payload(a: Mapping, b: Mapping, f: float) -> dict:
    out: dict = {}
    for key, va in a.items():
        vb = b.get(key)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            out[key] = va + f * (vb - va)
        elif isinstance(va, list) and isinstance(vb, list) and len(va) == len(vb) \
                and all(isinstance(x, (int, float)) for x in (*va, *vb)):
            out[key] = [x + f * (y - x) for x, y in zip(va, vb)]
        else:
            out[key] = va
    return out


class ProducerSeries:
    """A producer stage's sampled payloads, in time order.

    ``samples`` is a tuple of ``(t_s, {payload: payload_dict})``. Consumers
    read through :meth:`sample_at`, which enforces the sync policy.
    """

    def __init__(self, stage_id: str, domain: str, samples):
        self.stage_id = stage_id
        self.domain = domain
        self.samples = tuple(samples)
        self._times = [_finite(t, "producer time") for t, _ in self.samples]
        if any(a >= b for a, b in zip(self._times, self._times[1:])):
            raise TwinContractError("producer sample times must strictly increase")

    @property
    def times(self) -> tuple[float, ...]:
        return tuple(self._times)

    def sample_at(self, t_s: float, *, coupling: Coupling, policy: SynchronizationPolicy,
                  discontinuity_times=()) -> dict:
        """The ``coupling.payload`` value at consumer time ``t_s``.

        Exact hits return the sample. Otherwise the policy's interpolation
        applies between the bracketing samples, except across a
        discontinuity, where only ``left_hold`` (the pre-event state) is
        allowed. Outside the sampled span, and for non-causal or stale
        samples, this raises :class:`TwinContractError` -- never extrapolates.
        """
        t = _finite(t_s, "consumer t_s")
        if not self.samples:
            raise TwinContractError(f"producer {self.stage_id} produced no samples")
        if t < self._times[0] or t > self._times[-1]:
            raise TwinContractError(
                f"producer {self.stage_id} span [{self._times[0]}, {self._times[-1]}] does not "
                f"cover consumer time {t}; extrapolation is frozen to False")
        idx = bisect.bisect_left(self._times, t)
        if idx < len(self._times) and self._times[idx] == t:
            return dict(self.samples[idx][1][coupling.payload])
        a_t, a_payloads = self.samples[idx - 1]
        b_t, b_payloads = self.samples[idx]
        if any(a_t < d <= b_t for d in discontinuity_times):
            if policy.interpolation != "left_hold":
                raise TwinContractError(
                    f"interpolation {policy.interpolation!r} would chord across a discontinuity "
                    f"at {sorted(d for d in discontinuity_times if a_t < d <= b_t)}; "
                    "land on the event or use left_hold")
        if policy.interpolation == "left_hold":
            # Only the past (pre-event) sample is read: causal by construction.
            policy.check_stale(a_t, t, coupling.max_staleness_s)
            return dict(a_payloads[coupling.payload])
        if policy.interpolation == "nearest":
            chosen_t, chosen = (a_t, a_payloads) if t - a_t <= b_t - t else (b_t, b_payloads)
            policy.check_stale(chosen_t, t, coupling.max_staleness_s)
            return dict(chosen[coupling.payload])
        policy.check_causal(b_t, t)
        policy.check_stale(a_t, t, coupling.max_staleness_s)
        f = (t - a_t) / (b_t - a_t)
        return _interp_payload(a_payloads[coupling.payload], b_payloads[coupling.payload], f)


# ------------------------------------------------------------------ bindings
@dataclass(frozen=True)
class StageBinding:
    """Per-stage parameters the :class:`TwinStage` declaration does not carry.

    Everything defaults to the existing stage/model defaults, so an
    unbound stage runs exactly as its domain's reference interfaces do.
    """

    inertia: tuple[float, float, float] | None = None
    kp: float | None = None
    kd: float | None = None
    tolerance_rad: float | None = None
    target_mode: str | None = None
    target_body_axis: tuple[float, float, float] | None = None
    fixed_direction: tuple[float, float, float] | None = None
    desired_quaternion: tuple[float, float, float, float] | None = None
    initial_quaternion: tuple[float, float, float, float] | None = None
    initial_omega: tuple[float, float, float] | None = None
    dt_s: float | None = None
    model_id: str | None = None
    parameters: Mapping | None = None

    def to_dict(self) -> dict:
        return {"inertia": self.inertia, "kp": self.kp, "kd": self.kd,
                "tolerance_rad": self.tolerance_rad, "target_mode": self.target_mode,
                "target_body_axis": self.target_body_axis,
                "fixed_direction": self.fixed_direction,
                "desired_quaternion": self.desired_quaternion,
                "initial_quaternion": self.initial_quaternion,
                "initial_omega": self.initial_omega, "dt_s": self.dt_s,
                "model_id": self.model_id, "parameters": dict(self.parameters) if self.parameters else None}


@dataclass(frozen=True)
class CoupledRunConfig:
    consumer_id: str = "leo-reference-bus"
    bindings: Mapping[str, StageBinding] = field(default_factory=dict)
    sun_direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    t0_mjd2000: float = 0.0
    provenance: str = ""

    def binding_for(self, stage_id: str) -> StageBinding:
        return self.bindings.get(stage_id, StageBinding())

    def consumer(self) -> ConsumerProfile:
        try:
            return get_consumer(self.consumer_id)
        except SubsystemContractError as exc:
            raise TwinContractError(str(exc)) from exc

    def to_dict(self) -> dict:
        return {"consumer_id": self.consumer_id,
                "bindings": {k: v.to_dict() for k, v in self.bindings.items()},
                "sun_direction": list(self.sun_direction),
                "t0_mjd2000": self.t0_mjd2000, "provenance": self.provenance}


def resolve_attitude_stage(twin_stage: TwinStage, binding: StageBinding) -> AttitudeStage:
    try:
        common = dict(
            stage_id=twin_stage.stage_id, kind=twin_stage.kind,
            start_s=twin_stage.start_s, end_s=twin_stage.end_s, frame=twin_stage.frame,
            inertia=InertiaTensor(binding.inertia if binding.inertia is not None
                                  else (10.0, 10.0, 10.0)),
            kp=20.0 if binding.kp is None else binding.kp,
            kd=5.0 if binding.kd is None else binding.kd,
            tolerance_rad=0.01 if binding.tolerance_rad is None else binding.tolerance_rad)
        if twin_stage.kind == "pointing":
            return PointingStage(**common, target=PointingTarget(
                mode=binding.target_mode or "nadir",
                body_axis=binding.target_body_axis or (1.0, 0.0, 0.0),
                fixed_direction=binding.fixed_direction))
        if twin_stage.kind == "slew":
            return SlewStage(**common, desired_quaternion=binding.desired_quaternion
                             if binding.desired_quaternion is not None else (1.0, 0.0, 0.0, 0.0))
        return AttitudeStage(**common)
    except AttitudeContractError as exc:
        raise TwinContractError(f"attitude stage {twin_stage.stage_id}: {exc}") from exc


def resolve_subsystem_model(twin_stage: TwinStage, binding: StageBinding):
    model_id = binding.model_id or SUBSYSTEM_MODEL_BY_KIND.get(twin_stage.kind)
    if model_id is None:
        raise TwinContractError(
            f"subsystem kind {twin_stage.kind!r} has no reference model; set binding model_id")
    for model in REFERENCE_MODELS:
        if model.model_id == model_id:
            try:
                return model.with_parameters(dict(binding.parameters)) if binding.parameters else model
            except SubsystemContractError as exc:
                raise TwinContractError(f"subsystem stage {twin_stage.stage_id}: {exc}") from exc
    raise TwinContractError(
        f"subsystem stage {twin_stage.stage_id}: unknown model {model_id!r}; "
        f"reference models: {[m.model_id for m in REFERENCE_MODELS]}")


# ------------------------------------------------------------------ execution
def _orbit_coupling_into(workflow: CoupledWorkflow, stage: TwinStage):
    for coupling in workflow.couplings_into(stage.stage_id):
        producer = workflow.stage(coupling.producer_stage)
        if producer.domain == "orbit":
            return coupling, producer
    return None, None


def attitude_schedule(workflow, stage, binding):
    dt = min(0.5, workflow.sync.max_step_s) if binding.dt_s is None else _finite(binding.dt_s, "dt_s")
    if not 0 < dt <= workflow.sync.max_step_s:
        raise TwinContractError("attitude dt_s must be positive and no larger than max_step_s")
    return dt, tuple(e.t_s for e in workflow.events if stage.start_s < e.t_s < stage.end_s)


def _run_orbit_stage(workflow, stage, config, consumer):
    times = set(build_timeline(workflow, stage))
    for edge in workflow.couplings:
        if edge.producer_stage != stage.stage_id:
            continue
        target = workflow.stage(edge.consumer_stage)
        if target.domain == "subsystem":
            times.update(build_timeline(workflow, target))
        elif target.kind == "pointing":
            # Supply exact states at every RK4 query, including the half step.
            dt, events = attitude_schedule(workflow, target, config.binding_for(target.stage_id))
            for a, b, _ in integration_steps(target.start_s, target.end_s, dt, events):
                times.update((a, a + (b - a) * 0.5, b))
    points = circular_orbit_points(
        consumer, sorted(times), sun_direction=config.sun_direction,
        t0_mjd2000=config.t0_mjd2000)
    artifact = {"kind": "orbit", "stage_id": stage.stage_id, "domain": stage.domain,
                "consumer_id": config.consumer_id,
                "period_s": OrbitGeometry.for_consumer(consumer).period_s,
                "samples": [{**p.to_dict(),
                             "t_mjd2000": config.t0_mjd2000 + p.t_s / 86400.0} for p in points]}
    return artifact, points


def _run_attitude_stage(workflow, stage, config, orbit_points_by_stage,
                        previous_final_state):
    binding = config.binding_for(stage.stage_id)
    resolved = resolve_attitude_stage(stage, binding)
    coupling, producer = _orbit_coupling_into(workflow, stage)
    history = None
    if stage.kind == "pointing":
        if coupling is None or coupling.payload != "orbit_state":
            raise TwinContractError(
                f"pointing stage {stage.stage_id} needs a Coupling from an orbit stage "
                f"with payload 'orbit_state'")
        points = orbit_points_by_stage[producer.stage_id]
        if points[0].t_s > stage.start_s or points[-1].t_s < stage.end_s:
            raise TwinContractError(
                f"orbit producer {producer.stage_id} span [{points[0].t_s}, {points[-1].t_s}] "
                f"does not cover pointing stage {stage.stage_id} [{stage.start_s}, {stage.end_s}]")
        history = orbit_history_from_points(
            [p for p in points if stage.start_s <= p.t_s <= stage.end_s], stage.frame)
    dt, events = attitude_schedule(workflow, stage, binding)
    initial = previous_final_state
    if initial is None:
        from orbitopt.attitude.contracts import AttitudeState
        initial = AttitudeState(
            t_s=stage.start_s,
            quaternion=binding.initial_quaternion if binding.initial_quaternion is not None
            else (1.0, 0.0, 0.0, 0.0),
            omega_rad_s=binding.initial_omega if binding.initial_omega is not None else (0.0, 0.0, 0.0))
    elif initial.t_s != stage.start_s:
        raise TwinContractError(
            f"attitude stage {stage.stage_id}: chained initial state t_s {initial.t_s} "
            f"!= stage start {stage.start_s}")
    run = run_stage(resolved, initial, orbit_history=history, dt_s=dt, event_times=events)
    artifact_obj = AttitudeArtifact(stage=resolved, history=run,
        timescale=workflow.timescale,
        actuator_fidelity=resolved.actuator.fidelity.level,
        not_modelled=ATTITUDE_NOT_MODELLED, provenance=config.provenance)
    return artifact_obj.to_dict(), run.final_state


def _run_subsystem_stage(workflow, stage, config, consumer, orbit_points_by_stage):
    coupling, producer = _orbit_coupling_into(workflow, stage)
    if coupling is None:
        raise TwinContractError(
            f"subsystem stage {stage.stage_id} needs a Coupling from an orbit stage")
    # A parallel pointing stage may need many additional orbit samples.
    # Keep the subsystem integration grid independent of those requests.
    by_time = {p.t_s: p for p in orbit_points_by_stage[producer.stage_id]}
    points = [by_time[t] for t in build_timeline(workflow, stage)]
    contexts = contexts_from_orbit_points(points, consumer, t0_mjd2000=config.t0_mjd2000)
    model = resolve_subsystem_model(stage, config.binding_for(stage.stage_id))
    series = SubsystemRegistry((model,)).simulate(model.model_id, contexts,
                                                  consumer_id=config.consumer_id)
    artifact = {"kind": "subsystem", "stage_id": stage.stage_id, "domain": stage.domain,
                "model_id": model.model_id, "series": series.to_dict(),
                "series_digest": series.digest()}
    return artifact


# ------------------------------------------------------------------ report
@dataclass(frozen=True)
class CoupledRunReport:
    workflow_id: str
    timescale: str
    frame: str
    sync: Mapping
    consumer_id: str
    stage_artifacts: Mapping[str, dict]
    manifest: CoupledArtifactManifest
    not_modelled: tuple[str, ...] = NOT_MODELLED
    provenance: str = ""
    digest: str = ""

    def __post_init__(self):
        object.__setattr__(self, "not_modelled", tuple(self.not_modelled))
        if not self.digest:
            object.__setattr__(self, "digest", compute_digest(self.workflow_id,
                                                              self.stage_artifacts))

    def to_dict(self) -> dict:
        return {"schema_version": "coupled-run-1.0", "kind": "coupled-run",
                "workflow_id": self.workflow_id, "timescale": self.timescale,
                "frame": self.frame, "sync": dict(self.sync),
                "consumer_id": self.consumer_id,
                "stage_artifacts": dict(self.stage_artifacts),
                "manifest": self.manifest.to_dict(),
                "not_modelled": list(self.not_modelled),
                "provenance": self.provenance, "digest": self.digest}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "CoupledRunReport":
        if not isinstance(doc, Mapping) or doc.get("schema_version") != "coupled-run-1.0":
            raise TwinContractError("unsupported coupled run schema")
        if not isinstance(doc.get("digest"), str) or not doc["digest"]:
            raise TwinContractError("coupled run requires a digest")
        if doc.get("kind") != "coupled-run":
            raise TwinContractError(f"run report kind {doc.get('kind')!r} != 'coupled-run'")
        report = cls(
            workflow_id=str(doc["workflow_id"]), timescale=str(doc["timescale"]),
            frame=str(doc["frame"]), sync=dict(doc["sync"]),
            consumer_id=str(doc["consumer_id"]),
            stage_artifacts=dict(doc["stage_artifacts"]),
            manifest=CoupledArtifactManifest.from_dict(dict(doc["manifest"])),
            not_modelled=tuple(doc["not_modelled"]),
            provenance=str(doc.get("provenance", "")), digest=doc["digest"])
        report.validate()
        return report

    def validate(self) -> None:
        if self.digest != compute_digest(self.workflow_id, self.stage_artifacts):
            raise TwinContractError("digest mismatch -- report was altered")
        refs = {}
        for key in self.stage_artifacts:
            if not key or "/" in key or "\\" in key or key in (".", ".."):
                raise TwinContractError(f"invalid stage file name {key!r}")
            refs[key] = f"{STAGES_DIRNAME}/{key}.json"
        if (self.manifest.workflow_id != self.workflow_id or self.manifest.stage_artifacts != refs
                or self.manifest.not_modelled != self.not_modelled
                or self.manifest.provenance != self.provenance):
            raise TwinContractError("manifest does not match coupled run")


def compute_digest(workflow_id: str, stage_artifacts: Mapping) -> str:
    payload = json.dumps({"workflow_id": workflow_id, "stage_artifacts": stage_artifacts},
                         sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def run_coupled_workflow(workflow: CoupledWorkflow,
                         config: CoupledRunConfig | None = None) -> CoupledRunReport:
    """Run ``workflow`` under E23-01 semantics and return its report.

    Raises :class:`TwinContractError` for contract violations, missing
    required couplings, uncovered windows, or unresolvable bindings --
    never returns a partial run.
    """
    if not isinstance(workflow, CoupledWorkflow):
        raise TwinContractError("run_coupled_workflow expects a CoupledWorkflow")
    config = config or CoupledRunConfig()
    for edge in workflow.couplings:
        source = workflow.stage(edge.producer_stage)
        target = workflow.stage(edge.consumer_stage)
        if source.start_s > target.start_s or source.end_s < target.end_s:
            raise TwinContractError(f"producer {source.stage_id} does not cover {target.stage_id}")
    consumer = config.consumer()
    artifacts: dict[str, dict] = {}
    orbit_points: dict[str, tuple[OrbitPoint, ...]] = {}
    previous_attitude_final = None
    previous_attitude_end = None
    for stage in topological_order(workflow):
        if stage.domain == "orbit":
            artifact, orbit_points[stage.stage_id] = _run_orbit_stage(workflow, stage, config, consumer)
        elif stage.domain == "attitude":
            initial = (previous_attitude_final
                       if previous_attitude_end == stage.start_s else None)
            artifact, previous_attitude_final = _run_attitude_stage(
                workflow, stage, config, orbit_points, initial)
            previous_attitude_end = stage.end_s
        elif stage.domain == "subsystem":
            artifact = _run_subsystem_stage(
                workflow, stage, config, consumer, orbit_points)
        else:  # pragma: no cover - TwinStage rejects other domains
            raise TwinContractError(f"stage {stage.stage_id}: unknown domain {stage.domain!r}")
        artifacts[stage.stage_id] = artifact
    manifest = CoupledArtifactManifest(
        workflow_id=workflow.workflow_id,
        stage_artifacts={s.stage_id: f"{STAGES_DIRNAME}/{s.stage_id}.json"
                         for s in workflow.stages},
        not_modelled=workflow.not_modelled, provenance=config.provenance)
    manifest.check_against(workflow)
    return CoupledRunReport(
        workflow_id=workflow.workflow_id, timescale=workflow.timescale,
        frame=workflow.frame, sync=workflow.sync.to_dict(),
        consumer_id=config.consumer_id, stage_artifacts=artifacts,
        manifest=manifest, not_modelled=workflow.not_modelled,
        provenance=config.provenance)


def write_coupled_report(report: CoupledRunReport, out_dir: str | Path) -> Path:
    """Write ``coupled-run.json``, ``manifest.json`` and per-stage files."""
    report.validate()
    root = Path(out_dir)
    (root / STAGES_DIRNAME).mkdir(parents=True, exist_ok=True)
    for stage_id, artifact in report.stage_artifacts.items():
        (root / STAGES_DIRNAME / f"{stage_id}.json").write_text(
            json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (root / MANIFEST_FILENAME).write_text(
        json.dumps(report.manifest.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    (root / REPORT_FILENAME).write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return root


def load_coupled_report(out_dir: str | Path) -> CoupledRunReport:
    """Read ``coupled-run.json`` from ``out_dir`` and re-check its digest."""
    path = Path(out_dir) / REPORT_FILENAME
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise TwinContractError(f"cannot read {path}: {exc}") from None
    except ValueError as exc:
        raise TwinContractError(f"{path}: not valid JSON: {exc}") from None
    try:
        report = CoupledRunReport.from_dict(doc)
        files = [(MANIFEST_FILENAME, report.manifest.to_dict())]
        files.extend((ref, report.stage_artifacts[key])
                     for key, ref in report.manifest.stage_artifacts.items())
        for ref, expected in files:
            if json.loads((path.parent / ref).read_text(encoding="utf-8")) != expected:
                raise TwinContractError(f"{ref} differs from coupled run")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise TwinContractError(f"{path}: invalid coupled report: {exc}") from exc
    return report


__all__ = [
    "CoupledRunConfig", "CoupledRunReport", "MANIFEST_FILENAME", "OrbitGeometry",
    "OrbitPoint", "ProducerSeries", "REPORT_FILENAME", "STAGES_DIRNAME",
    "StageBinding", "SUBSYSTEM_MODEL_BY_KIND", "build_timeline",
    "circular_orbit_points", "compute_digest", "contexts_from_orbit_points",
    "load_coupled_report", "orbit_history_from_points", "resolve_attitude_stage",
    "resolve_subsystem_model", "run_coupled_workflow", "topological_order",
    "write_coupled_report",
]
