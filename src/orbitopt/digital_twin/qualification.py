"""Independent qualification of a coupled run (E23-02).

Qualification never trusts the composition layer's physics. It re-derives
reference results from first principles, restated here on purpose:

* **Orbit.** Position/velocity against a restated analytic circular-orbit
  formula (constants duplicated, not imported from the runner's source),
  specific-energy and angular-momentum invariants, and a second, RK4
  two-body integration of the equations of motion stepped to each sample
  time -- a different method from the analytic production path.
* **Attitude.** Coupled histories against a direct
  :func:`orbitopt.attitude.propagation.run_stage` on the same inputs
  (the uncoupled limiting case: segmentation must not change the run),
  plus either the independent Lie-group reference integrator of
  :mod:`orbitopt.attitude.qualification` (torque-free stages, ``kp=kd=0``)
  or a pointing-error recomputation through that module's independent DCM.
* **Subsystems.** Each stage's series through the independent channel
  recomputation in :mod:`orbitopt.subsystems.verification`, plus a
  fresh registry simulation on contexts rebuilt from the producer
  artifact (uncoupled agreement of the coupling plumbing).
* **Semantics.** Event landing, no interval straddling a discontinuity,
  ``max_step_s`` gaps, coupling coverage, manifest binding and digest.

Failures are returned as failed checks in a
:class:`CoupledQualificationReport` -- negative results are retained,
not raised. Only contract violations (the run itself refusing) raise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from orbitopt.attitude.contracts import AttitudeState
from orbitopt.attitude.propagation import OrbitHistory, OrbitSample, run_stage
from orbitopt.attitude.qualification import independent_dcm, reference_propagate
from orbitopt.digital_twin.composition import (CoupledRunConfig, CoupledRunReport,
                                               OrbitPoint, ProducerSeries,
                                               contexts_from_orbit_points,
                                               compute_digest, orbit_payload,
                                               resolve_attitude_stage,
                                               resolve_subsystem_model,
                                               run_coupled_workflow)
from orbitopt.digital_twin.contracts import (NOT_MODELLED, CoupledWorkflow,
                                             TwinContractError)
from orbitopt.subsystems.ports import SubsystemRegistry
from orbitopt.subsystems.verification import (verify_link_closure,
                                              verify_power_closure,
                                              verify_thermal_closure)

# Restated on purpose: importing these from the production source would
# couple the check to the code it checks.
_MU_EARTH_M3_S2 = 3.986004415e14
_EARTH_EQUATORIAL_RADIUS_M = 6378137.0

_VERIFIERS = {
    "lumped-solar-power": verify_power_closure,
    "lumped-node-thermal": verify_thermal_closure,
    "free-space-link-budget": verify_link_closure,
}


@dataclass(frozen=True)
class CoupledCheck:
    name: str
    reference: str
    passed: bool
    max_error: float | None = None
    tolerance: float | None = None
    detail: str = ""

    def to_dict(self) -> dict:
        return {"name": self.name, "reference": self.reference, "passed": self.passed,
                "max_error": self.max_error, "tolerance": self.tolerance,
                "detail": self.detail}


@dataclass(frozen=True)
class CoupledQualificationReport:
    workflow_id: str
    checks: tuple[CoupledCheck, ...]

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)

    @property
    def failed_checks(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.checks if not c.passed)

    def to_dict(self) -> dict:
        return {"format": "orbitopt-e23-02-coupled-qualification-1.0",
                "workflow_id": self.workflow_id, "passed": self.passed,
                "failed_checks": list(self.failed_checks),
                "checks": [c.to_dict() for c in self.checks]}


def _check(name, reference, passed, *, max_error=None, tolerance=None, detail=""):
    return CoupledCheck(name=name, reference=reference, passed=bool(passed),
                        max_error=max_error, tolerance=tolerance, detail=detail)


def _vec_err(a, b) -> float:
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


def _analytic_state(altitude_km: float, t_s: float):
    """Restated circular equatorial orbit: angle = sqrt(mu/a^3) * t."""
    a = _EARTH_EQUATORIAL_RADIUS_M + altitude_km * 1e3
    n = math.sqrt(_MU_EARTH_M3_S2 / a ** 3)
    angle = n * t_s
    speed = n * a
    return (a * math.cos(angle), a * math.sin(angle), 0.0), \
           (-speed * math.sin(angle), speed * math.cos(angle), 0.0)


def _rk4_two_body(r0, v0, times, *, max_dt_s=1.0):
    """Independent two-body RK4 integration, stepped to each sample time."""
    state = [*r0, *v0]

    def deriv(y):
        r_norm = math.sqrt(sum(c * c for c in y[:3]))
        acc = tuple(-_MU_EARTH_M3_S2 * c / r_norm ** 3 for c in y[:3])
        return [*y[3:], *acc]

    out, t = [], 0.0
    for target in times:
        while t < target - 1e-12:
            h = min(max_dt_s, target - t)
            k1 = deriv(state)
            k2 = deriv([state[i] + 0.5 * h * k1[i] for i in range(6)])
            k3 = deriv([state[i] + 0.5 * h * k2[i] for i in range(6)])
            k4 = deriv([state[i] + h * k3[i] for i in range(6)])
            state = [state[i] + h / 6.0 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i])
                     for i in range(6)]
            t += h
        out.append((tuple(state[:3]), tuple(state[3:])))
    return out


def _orbit_checks(workflow, report, config, consumer, checks):
    for stage in workflow.stages:
        if stage.domain != "orbit":
            continue
        artifact = report.stage_artifacts[stage.stage_id]
        samples = artifact["samples"]
        pos_err = vel_err = 0.0
        for s in samples:
            r_exp, v_exp = _analytic_state(consumer.altitude_km, s["t_s"])
            pos_err = max(pos_err, _vec_err(s["position_m"], r_exp))
            vel_err = max(vel_err, _vec_err(s["velocity_m_s"], v_exp))
        checks.append(_check(f"{stage.stage_id}.analytic_orbit", "analytic",
                             pos_err <= 1e-6 and vel_err <= 1e-9,
                             max_error=max(pos_err, vel_err), tolerance=1e-6,
                             detail="restated circular-orbit formula"))
        # Invariants: specific energy -mu/(2a), |h| = a * speed.
        a = _EARTH_EQUATORIAL_RADIUS_M + consumer.altitude_km * 1e3
        speed = math.sqrt(_MU_EARTH_M3_S2 / a)
        e_err = h_err = 0.0
        for s in samples:
            r, v = s["position_m"], s["velocity_m_s"]
            energy = 0.5 * sum(c * c for c in v) - _MU_EARTH_M3_S2 / math.sqrt(
                sum(c * c for c in r))
            h_vec = (r[1] * v[2] - r[2] * v[1], r[2] * v[0] - r[0] * v[2],
                     r[0] * v[1] - r[1] * v[0])
            e_err = max(e_err, abs(energy + _MU_EARTH_M3_S2 / (2.0 * a)))
            h_err = max(h_err, abs(math.sqrt(sum(c * c for c in h_vec)) - a * speed))
        checks.append(_check(f"{stage.stage_id}.orbit_invariants", "invariant",
                             e_err <= 1e-3 and h_err <= 1e-3,
                             max_error=max(e_err, h_err), tolerance=1e-3))
        r0, v0 = _analytic_state(consumer.altitude_km, 0.0)
        reference = _rk4_two_body(r0, v0, [s["t_s"] for s in samples])
        num_err = max(_vec_err(s["position_m"], r_ref)
                      for s, (r_ref, _v) in zip(samples, reference))
        checks.append(_check(f"{stage.stage_id}.numerical_reference", "independent-integrator",
                             num_err <= 1e-2, max_error=num_err, tolerance=1e-2,
                             detail="RK4 two-body, 1 s substeps"))


def _sample_times_of(artifact: dict) -> list[float]:
    if "samples" in artifact:
        return [s["t_s"] for s in artifact["samples"]]
    if "history" in artifact:
        return [s["t_s"] for s in artifact["history"]["samples"]]
    return list(artifact["series"]["t_s"])


def _semantic_checks(workflow, report, consumer_profile, checks):
    policy = workflow.sync
    for stage in workflow.stages:
        times = _sample_times_of(report.stage_artifacts[stage.stage_id])
        gaps = [b - a for a, b in zip(times, times[1:])]
        checks.append(_check(f"{stage.stage_id}.max_step", "sync-policy",
                             bool(times) and all(g <= policy.max_step_s + 1e-9 for g in gaps),
                             max_error=max(gaps) if gaps else None,
                             tolerance=policy.max_step_s))
        missing = [e.event_id for e in workflow.events
                   if stage.start_s < e.t_s < stage.end_s and e.t_s not in times]
        checks.append(_check(f"{stage.stage_id}.event_landing", "event-semantics",
                             not missing, detail=f"missing event samples: {missing}"))
        straddled = [e.event_id for e in workflow.events if e.discontinuity
                     and any(a < e.t_s < b for a, b in zip(times, times[1:]))]
        checks.append(_check(f"{stage.stage_id}.no_chord_across_discontinuity",
                             "event-semantics", not straddled,
                             detail=f"intervals straddling discontinuity: {straddled}"))
    for coupling in workflow.couplings:
        producer = workflow.stage(coupling.producer_stage)
        consumer = workflow.stage(coupling.consumer_stage)
        p_times = _sample_times_of(report.stage_artifacts[producer.stage_id])
        covered = p_times and p_times[0] <= consumer.start_s and p_times[-1] >= consumer.end_s
        checks.append(_check(
            f"coupling.{producer.stage_id}->{consumer.stage_id}.coverage",
            "sync-policy", bool(covered),
            detail=f"producer span [{p_times[0] if p_times else None}, "
                   f"{p_times[-1] if p_times else None}] vs consumer "
                   f"[{consumer.start_s}, {consumer.end_s}]"))
        # Exercise the real sampler at the consumer window midpoint.
        detail, ok = "", True
        if covered and producer.domain == "orbit":
            def _payloads(s):
                point = OrbitPoint(t_s=s["t_s"], position_m=tuple(s["position_m"]),
                                   velocity_m_s=tuple(s["velocity_m_s"]),
                                   illumination_fraction=s["illumination_fraction"],
                                   sun_direction=tuple(s["sun_direction"]))
                return {name: orbit_payload(point, name, consumer_profile.ground_station_m)
                        for name in ("orbit_state", "illumination", "ground_geometry")}

            series = ProducerSeries(producer.stage_id, "orbit", tuple(
                (s["t_s"], _payloads(s))
                for s in report.stage_artifacts[producer.stage_id]["samples"]))
            # Probe at a producer sample time (exact hit): with tolerance 0 a
            # bracketing interpolation would read a future sample, which the
            # E23-01 causality rule refuses -- so exact hits are the probe.
            probe = max((t for t in p_times
                         if t <= 0.5 * (consumer.start_s + consumer.end_s)),
                        default=p_times[0])
            try:
                series.sample_at(probe, coupling=coupling, policy=policy,
                                 discontinuity_times=[e.t_s for e in workflow.events
                                                       if e.discontinuity])
            except TwinContractError as exc:
                ok, detail = False, str(exc)
        checks.append(_check(
            f"coupling.{producer.stage_id}->{consumer.stage_id}.sampler", "sync-policy",
            ok, detail=detail))


def _attitude_checks(workflow, report, config, checks):
    # Coupled vs direct run_stage on the same producer history (segmented at
    # the same discontinuity events): validates the composition layer.
    previous_final = None
    previous_end = None
    for stage in workflow.stages:
        if stage.domain != "attitude":
            continue
        artifact = report.stage_artifacts[stage.stage_id]
        coupled = artifact["history"]["samples"]
        binding = config.binding_for(stage.stage_id)
        resolved = resolve_attitude_stage(stage, binding)
        dt = binding.dt_s if binding.dt_s is not None else min(0.5, workflow.sync.max_step_s)
        initial = previous_final if previous_end == stage.start_s else None
        if initial is None:
            initial = AttitudeState(
                t_s=stage.start_s,
                quaternion=binding.initial_quaternion or (1.0, 0.0, 0.0, 0.0),
                omega_rad_s=binding.initial_omega or (0.0, 0.0, 0.0))
        cuts = sorted({e.t_s for e in workflow.events
                       if e.discontinuity and stage.start_s < e.t_s < stage.end_s})
        bounds = [stage.start_s, *cuts, stage.end_s]
        history = None
        if stage.kind == "pointing":
            producer_id = next(c.producer_stage for c in workflow.couplings_into(stage.stage_id)
                               if workflow.stage(c.producer_stage).domain == "orbit")
            history = OrbitHistory(frame=stage.frame, samples=tuple(
                OrbitSample(t_s=s["t_s"], position_m=tuple(s["position_m"]),
                            velocity_m_s=tuple(s["velocity_m_s"]),
                            sun_direction=tuple(s["sun_direction"]))
                for s in report.stage_artifacts[producer_id]["samples"]
                if stage.start_s <= s["t_s"] <= stage.end_s))
        from dataclasses import replace as _replace
        direct_samples, cur = [], initial
        for a, b in zip(bounds, bounds[1:]):
            seg_history = history
            if history is not None and (a, b) != (stage.start_s, stage.end_s):
                seg_history = OrbitHistory(frame=stage.frame, samples=tuple(
                    s for s in history.samples if a <= s.t_s <= b))
            run = run_stage(_replace(resolved, start_s=a, end_s=b), cur,
                            orbit_history=seg_history, dt_s=dt)
            direct_samples.extend(list(run.samples)[1:] if direct_samples else list(run.samples))
            cur = run.final_state
        previous_final, previous_end = cur, stage.end_s
        err = 0.0
        if len(direct_samples) == len(coupled):
            for got, want in zip(coupled, direct_samples):
                sign = -1.0 if sum(x * y for x, y in zip(got["quaternion"],
                                                         want.quaternion)) < 0 else 1.0
                err = max(err, max(abs(x - sign * y) for x, y in zip(got["quaternion"],
                                                                     want.quaternion)),
                          _vec_err(got["omega_rad_s"], want.omega_rad_s))
        checks.append(_check(f"{stage.stage_id}.uncoupled_agreement", "uncoupled-run",
                             len(direct_samples) == len(coupled) and err <= 1e-12,
                             max_error=err if len(direct_samples) == len(coupled) else None,
                             tolerance=1e-12,
                             detail="direct run_stage on producer history, same segmentation"))
        # Independent physics / reporting check.
        if resolved.kp == 0.0 and resolved.kd == 0.0 and stage.kind != "pointing":
            ref = reference_propagate(initial, resolved.inertia.kg_m2, (0.0, 0.0, 0.0),
                                      stage.end_s, dt_s=min(0.01, dt))
            _, r_ref, _ = ref[-1]
            final_q = tuple(coupled[-1]["quaternion"])
            q_err = max(abs(independent_dcm(final_q)[i][j] - r_ref[i][j])
                        for i in range(3) for j in range(3))
            checks.append(_check(f"{stage.stage_id}.independent_integrator",
                                 "independent-integrator", q_err <= 1e-4,
                                 max_error=q_err, tolerance=1e-4,
                                 detail="Lie-group midpoint reference, kp=kd=0"))
        elif stage.kind == "pointing" and coupled and coupled[-1].get("pointing_error_rad") is not None:
            from orbitopt.attitude.propagation import pointing_error_rad
            assert history is not None
            target = history.target_direction(resolved.target, coupled[-1]["t_s"])
            recomputed = pointing_error_rad(tuple(coupled[-1]["quaternion"]),
                                            resolved.target.body_axis, target)
            # Recompute through the independent DCM instead of the production one.
            dcm = independent_dcm(tuple(coupled[-1]["quaternion"]))
            body = resolved.target.body_axis
            axis_image = tuple(sum(dcm[i][j] * body[j] for j in range(3)) for i in range(3))
            independent_err = math.acos(max(-1.0, min(1.0,
                                         sum(axis_image[i] * target[i] for i in range(3)))))
            checks.append(_check(f"{stage.stage_id}.pointing_error_independent",
                                 "independent-dcm",
                                 abs(independent_err - recomputed) <= 1e-9
                                 and abs(independent_err - coupled[-1]["pointing_error_rad"]) <= 1e-9,
                                 max_error=abs(independent_err - coupled[-1]["pointing_error_rad"]),
                                 tolerance=1e-9))
        else:
            norm_err = max(abs(math.sqrt(sum(c * c for c in s["quaternion"])) - 1.0)
                           for s in coupled)
            checks.append(_check(f"{stage.stage_id}.quaternion_unit_norm", "invariant",
                                 norm_err <= 1e-12, max_error=norm_err, tolerance=1e-12))


def _subsystem_checks(workflow, report, config, consumer, checks):
    for stage in workflow.stages:
        if stage.domain != "subsystem":
            continue
        artifact = report.stage_artifacts[stage.stage_id]
        producer_id = next(c.producer_stage for c in workflow.couplings_into(stage.stage_id)
                           if workflow.stage(c.producer_stage).domain == "orbit")
        points = tuple(OrbitPoint(t_s=s["t_s"], position_m=tuple(s["position_m"]),
                                  velocity_m_s=tuple(s["velocity_m_s"]),
                                  illumination_fraction=s["illumination_fraction"],
                                  sun_direction=tuple(s["sun_direction"]))
                       for s in report.stage_artifacts[producer_id]["samples"]
                       if stage.start_s <= s["t_s"] <= stage.end_s)
        contexts = contexts_from_orbit_points(points, consumer,
                                              t0_mjd2000=config.t0_mjd2000)
        model = resolve_subsystem_model(stage, config.binding_for(stage.stage_id))
        fresh = SubsystemRegistry((model,)).simulate(model.model_id, contexts,
                                                     consumer_id=config.consumer_id)
        checks.append(_check(f"{stage.stage_id}.uncoupled_agreement", "uncoupled-run",
                             fresh.digest() == artifact["series_digest"],
                             detail="fresh registry simulation on rebuilt contexts"))
        verifier = _VERIFIERS.get(model.model_id)
        if verifier is None:
            checks.append(_check(f"{stage.stage_id}.independent_closure", "independent-recomputation",
                                 False, detail=f"no verifier registered for {model.model_id}"))
            continue
        for budget_check in verifier(model, contexts, fresh,
                                     consumer_id=config.consumer_id).checks:
            checks.append(_check(f"{stage.stage_id}.{budget_check.name}",
                                 "independent-recomputation", budget_check.passed,
                                 max_error=0.0 if budget_check.passed else 1.0,
                                 tolerance=0.0, detail=budget_check.detail))


def qualify_coupled_workflow(workflow: CoupledWorkflow,
                             config: CoupledRunConfig | None = None,
                             report: CoupledRunReport | None = None) -> CoupledQualificationReport:
    """Qualify a coupled run against independent references.

    Runs the workflow unless ``report`` is supplied. Contract violations
    raise :class:`TwinContractError`; value disagreements are returned as
    failed checks, so a negative result is a report, not an exception.
    """
    config = config or CoupledRunConfig()
    report = report or run_coupled_workflow(workflow, config)
    consumer = config.consumer()
    checks: list[CoupledCheck] = []
    _orbit_checks(workflow, report, config, consumer, checks)
    _semantic_checks(workflow, report, consumer, checks)
    _attitude_checks(workflow, report, config, checks)
    _subsystem_checks(workflow, report, config, consumer, checks)
    try:
        report.manifest.check_against(workflow)
        manifest_ok, manifest_detail = True, ""
    except TwinContractError as exc:
        manifest_ok, manifest_detail = False, str(exc)
    checks.append(_check("manifest.binds_workflow", "artifact-interface", manifest_ok,
                         detail=manifest_detail))
    checks.append(_check("report.digest", "artifact-interface",
                         report.digest == compute_digest(report.workflow_id,
                                                         report.stage_artifacts)))
    checks.append(_check("not_modelled.disclosed", "fail-closed-disclosure",
                         set(NOT_MODELLED) <= set(report.not_modelled)))
    return CoupledQualificationReport(workflow_id=workflow.workflow_id, checks=tuple(checks))


__all__ = ["CoupledCheck", "CoupledQualificationReport", "qualify_coupled_workflow"]
