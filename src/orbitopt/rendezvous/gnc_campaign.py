"""Closed-loop campaign runner (E13-04): fly an E12-10 sample with feedback.

One function, :func:`fly_closed_loop_sample`, is the closed-loop counterpart
of :func:`orbitopt.rendezvous.robustness.fly_truth_sample`. The sample
identity is *unchanged* -- same cluster/index/seed stream from the same
``DisturbanceModel``, same planning view, same ``plan_sample`` gate and
screen (so a ``planning_infeasible`` sample is infeasible closed-loop too),
same perturbed truth physics (perturbed J2, co-rotating drag), same
execution-error draws for burn 1 and the arrival burn. What changes is the
commanding: the campaign's ground plan is fired as a planned maneuver at the
gate, then the E13-04 loop -- relative GNSS sensor (E13-03), relative-state
EKF (E13-02), CW mid-course law (E13-04) -- re-solves the remaining burns
from the *estimate*, at a mid-course epoch and again a declared lead time
before arrival.

Pairing rules that keep the open/closed comparison honest:

* burn 1 executes with ``draws.burn_factors[0]`` / ``draws.burn_angle_...[0]``
  -- the identical throttle/pointing error the open-loop campaign applied;
* the arrival burn is re-targeted, but executes with the sample's burn-2
  draws -- the same actuator, a different vector;
* the mid-course correction is a NEW burn, so its execution error is drawn
  from ``default_rng([sample seed, 2])`` in the campaign's execution model --
  deterministic, and consuming none of the sample's paired streams;
* passive releases: no-burn and gate-abort start from the same
  burn-free states as the open-loop campaign; the hold-point coast starts
  from where the closed loop actually arrived.

The declared sensing (a cartesian RelNAV-class measurement, 2 m / 3 mm/s
1-sigma, 20 s cadence, 2 s latency, no dropouts, zero bias) is a DESIGN
ASSUMPTION carried with provenance in the run-log config; it is not a
re-declaration of the campaign's perturbations, which stay bit-identical.

E13-05 adds one seam: an optional ``law_factory`` swaps the guidance law
for the sample (sensing, plant, actuator and grading untouched) and gives
any burn phase the law names its own execution draw from slot 101 upward.
The E13-05 arms (LQR, MPC) fly through this hook; the default law keeps the
baseline flight bit-identical.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Callable

import numpy as np

from orbitopt.gnc.clock import ClockSpec, ControllerSpec, EstimatorSpec
from orbitopt.gnc.closed_loop import (
    delta_v_ledger,
    simulate_closed_loop,
    tracking_error,
)
from orbitopt.gnc.ekf import (
    CwProcess,
    RelativeNavEKF,
    RelativePosition,
    RelativeVelocity,
    Stacked,
    cw_dynamics,
    lvlh_relative_dynamics,
    rolling_lvlh_rate,
)
from orbitopt.gnc.feed import GuidanceLaw
from orbitopt.gnc.guidance import CwMidCourseLaw, ManeuverPlan, ReferenceEphemeris
from orbitopt.gnc.recording import GncRunLog
from orbitopt.gnc.sensors import ChannelErrorConfig, DropoutConfig, RelativeSensorModel
from orbitopt.gnc.supervisor import SafetyEnvelope, SafetySupervisor, SupervisorConfig, \
    score_supervision
from orbitopt.mission.contract import Epoch
from orbitopt.mission.multispacecraft import (
    MultiSpacecraftMission,
    SpacecraftSpec,
    mission_to_dict,
)
from orbitopt.relative.frames import eci_to_lvlh
from orbitopt.relative.propagation import EARTH_J2, _accel, propagate_pair

from . import robustness as rb
from .config import RendezvousMissionConfig
from .planner import RendezvousPlanError, initial_states
from .safety import evaluate_trajectory_safety
from .robustness import (
    FlightOutcome,
    PassiveRelease,
    RobustnessCampaign,
)

#: Provenance of the declared sensing (mandatory on every channel).
SENSOR_SOURCE = ("DESIGN ASSUMPTION (E13-04): dual-constellation relative GNSS / RelNAV "
                 "at LEO rendezvous ranges -- 2 m 1-sigma position, 3 mm/s 1-sigma "
                 "relative velocity, 20 s cadence, 2 s latency, no dropouts, zero bias")

T0_EPOCH = Epoch(9000.0, "TDB")  # bookkeeping epoch; campaign times are seconds from t0


def _mission_doc(cfg: RendezvousMissionConfig) -> dict:
    """The contract-valid mission document for the sealed run log: the
    campaign's chief as the TARGET, the chaser as the CHASER, one shared
    frame and epoch."""
    return mission_to_dict(MultiSpacecraftMission(
        mission_id=f"{cfg.mission_id}-cl", title=f"{cfg.mission_id} closed-loop flight",
        frame=cfg.dynamics.frame, epoch=T0_EPOCH,
        spacecraft=(SpacecraftSpec("tgt", "TARGET"), SpacecraftSpec("chaser", "CHASER")),
        metadata={"kind": "orbitopt.gnc.campaign-sample-1.0"}))


@dataclass(frozen=True)
class ClosedLoopSampleConfig:
    """The closed-loop overlay on the E12-10 campaign: sensing, cadences,
    guidance schedule, filter process noise. Perturbations are NOT here --
    they stay the campaign's, untouched."""

    pos_sigma_m: float = 2.0
    vel_sigma_m_s: float = 0.003
    sensor_period_s: float = 20.0
    sensor_latency_s: float = 2.0
    cadence_s: float = 10.0          # estimator and controller tick
    terminal_lead_s: float = 22.0    # arrival burn actuates in (t_f - 20,
    #   t_f - 10]: the law decides on the estimate (one cadence stale) and the
    #   actuator fires one cadence later, so the schedule needs 2 cadences of
    #   margin, and a velocity-nulling burn parked further out leaves the
    #   closing pass unfinished -- the final burn belongs within a cadence of t_f
    coast_s: float = 60.0            # run continues this long past t_f
    q_accel_m2_s3: float | tuple = 3.0e-8    # CW process noise covering the
    #   unmodelled differential J2/drag between planning and truth physics
    #   (DESIGN ASSUMPTION tuned on the drift leg: ~0.15 m/s of velocity
    #   growth); one density or one per LVLH axis (calibrate_q_accel)
    lvlh_roll: bool = False          # filter rho_dot = d(rho)/dt in the LVLH frame
    #   as it rolls under the chief's nominal J2 (ekf.lvlh_roll_rate); off,
    #   it is eci_to_lvlh's normal-only rate and CW mis-predicts cross-track
    #   position by ~13 mm/s at 10-20 km along-track (E13-07b)
    q_shape_tau_s: tuple | None = None   # per LVLH axis: the density adds
    #   tau_i * a_i^2, a = the two-body + J2 acceleration CW leaves out at the
    #   estimate (ekf.RelativeNavEKF; needs lvlh_roll). None: constant density
    roll_position_noise_scale: float = 0.0   # position-only roll noise
    #   (ekf.RelativeNavEKF): (scale * dt * w_x)^2 * m m' on the position
    #   block, m = (0, rho_z, -rho_y). Carries the roll error into position
    #   without over-covering velocity; needs lvlh_roll. 0: off.
    midcourse_fraction: float = 0.5  # correction at t1 + f * tof
    retarget_cap_m_s: float = 8.0    # terminal nulling burn is the campaign's
    #   arrival dv2 (~5.7 m/s nominal) plus correction margin
    pre_terminal_lead_s: float = 40.0   # position trim (2 cadences ahead of the
    #   terminal burn): fixes the truth-vs-plan offset a 7-s-out velocity burn
    #   cannot (radial error is what the passive hold-point coast drifts
    #   through the corridor)
    pre_terminal_velocity_weight: float = 0.25   # trim: position-focused
    trim_cap_m_s: float = 3.0
    terminal_velocity_weight: float = 100.0  # final burn: null the closing speed
    deadband_m_s: float = 0.01


@dataclass(frozen=True)
class GuidanceContext:
    """Everything a guidance law needs to build itself for one sample, handed
    to the optional ``law_factory`` of :func:`fly_closed_loop_sample` (E13-05):
    the plan and its gate/terminal epochs, the paired draws (for provenance
    only -- a law must never consume them; the actuator owns execution
    error), and the reference ephemeris. The factory replaces the law ONLY;
    sensing, filtering, plant, actuator and grading stay the campaign's."""

    cfg: Any
    campaign: Any
    clc: Any
    sol: Any
    draws: Any
    reference: ReferenceEphemeris
    t1_s: float
    tof_s: float
    t_f_s: float
    dv1_eci_m_s: tuple


def default_guidance_law(ctx: GuidanceContext):
    """The E13-04 baseline law (the schedule ``fly_closed_loop_sample`` used
    to hard-code): planned gate burn, mid-course retarget, position trim,
    arrival nulling."""
    cfg, clc = ctx.cfg, ctx.clc
    dv1 = ctx.dv1_eci_m_s
    return CwMidCourseLaw(
        maneuvers=(
            ManeuverPlan("departure", ctx.t1_s, "planned", dv_planned_eci_m_s=dv1,
                         dv_cap_m_s=max(1.5 * float(np.linalg.norm(dv1)),
                                        float(np.linalg.norm(dv1)) + 1.0)),
            ManeuverPlan("midcourse", ctx.t1_s + clc.midcourse_fraction * ctx.tof_s, "retarget",
                         dv_cap_m_s=clc.retarget_cap_m_s),
            ManeuverPlan("terminal_trim", ctx.t_f_s - clc.pre_terminal_lead_s, "retarget",
                         dv_cap_m_s=clc.trim_cap_m_s,
                         velocity_weight=clc.pre_terminal_velocity_weight),
            ManeuverPlan("arrival", ctx.t_f_s - clc.terminal_lead_s, "retarget",
                         dv_cap_m_s=clc.retarget_cap_m_s,
                         velocity_weight=clc.terminal_velocity_weight)),
        reference=ctx.reference, t_terminal_s=ctx.t_f_s,
        terminal_rho_lvlh_m=cfg.hold_point_rel_lvlh,
        budget_m_s=float(cfg.delta_v_budget_m_s), deadband_m_s=clc.deadband_m_s)


def _sensor(clc: ClosedLoopSampleConfig, seed: int, n_ticks: int):
    chans = tuple(ChannelErrorConfig(c, s, 0.0, SENSOR_SOURCE) for c, s in
                  (("rel_pos_x_m", clc.pos_sigma_m), ("rel_pos_y_m", clc.pos_sigma_m),
                   ("rel_pos_z_m", clc.pos_sigma_m),
                   ("rel_vel_x_m_s", clc.vel_sigma_m_s), ("rel_vel_y_m_s", clc.vel_sigma_m_s),
                   ("rel_vel_z_m_s", clc.vel_sigma_m_s)))
    model = RelativeSensorModel("relnav", "cartesian_relnav", clc.sensor_period_s, 0.0,
                                clc.sensor_latency_s, int(seed), chans,
                                dropout=DropoutConfig(), bias_covariance_mode="none",
                                source=SENSOR_SOURCE)
    return model, model.sensor_spec(max(2, int(n_ticks)))


def _reference(cfg: RendezvousMissionConfig, t_end_s: float, step_s: float = 60.0):
    """Nominal chief on the PLANNING dynamics (two-body + config J2, no
    campaign disturbances, no drag) -- the ephemeris a ground plan uplinks."""
    r0c, v0c, _r0d, _v0d = initial_states(cfg)
    tt = np.arange(0.0, t_end_s + 0.5 * step_s, step_s)
    tt[-1] = max(tt[-1], t_end_s)
    tr = propagate_pair(r0c, v0c, r0c, v0c, list(tt), frame=cfg.dynamics.frame,
                        mu=cfg.dynamics.mu, j2=(EARTH_J2 if cfg.dynamics.j2 else 0.0),
                        where="gnc_campaign: reference ephemeris")
    return ReferenceEphemeris(
        times_s=tuple(float(x) for x in tt),
        chief_r_m=tuple(tr.chief_r[0, i, :] for i in range(len(tt))),
        chief_v_m_s=tuple(tr.chief_v[0, i, :] for i in range(len(tt))),
        frame=cfg.dynamics.frame, mu_m3_s2=float(cfg.dynamics.mu))


def _nav_chief_accel(cfg: RendezvousMissionConfig):
    """The chief acceleration navigation knows: the planning model's
    two-body + nominal J2, never the sample's perturbed truth draw."""
    mu, j2 = float(cfg.dynamics.mu), (EARTH_J2 if cfg.dynamics.j2 else 0.0)
    return lambda r: _accel(np.asarray(r, dtype=float), mu, j2)


def _execution_draws(model: rb.DisturbanceModel, seed: int, burn_slot: int) -> tuple:
    """The execution error of a NEW burn, in the campaign's own model and
    stream style (``default_rng([seed, slot])``, magnitude then rotation
    vector) -- never consuming the sample's paired streams."""
    exe = model.execution
    rng = np.random.default_rng([int(seed), int(burn_slot)])
    if exe.enabled and exe.sigma_magnitude_rel > 0.0:
        mag = float(1.0 + exe.sigma_magnitude_rel * rng.standard_normal())
    else:
        mag = 1.0
    if exe.enabled and exe.sigma_pointing_deg > 0.0:
        sig = math.radians(exe.sigma_pointing_deg) / math.sqrt(3.0)
        ang = tuple(float(sig * rng.standard_normal()) for _ in range(3))
    else:
        ang = (0.0, 0.0, 0.0)
    return mag, ang


def fly_closed_loop_sample(cfg: RendezvousMissionConfig, campaign: RobustnessCampaign,
                           tof_s: float, seed_base: int, cluster: int, index: int, *,
                           clc: ClosedLoopSampleConfig | None = None,
                           run_id: str | None = None,
                           law_factory: "Callable[[GuidanceContext], GuidanceLaw] | None" = None,
                           supervisor: SupervisorConfig | None = None,
                           observation_hook=None) -> tuple[FlightOutcome, dict, GncRunLog | None]:
    """Fly one campaign sample closed-loop. Returns ``(FlightOutcome,
    assessment, run_log)`` -- the FlightOutcome grades exactly like the
    campaign's own (same trajectory checks, budget and arrival tolerances,
    passive releases where the campaign grades them), and the assessment
    carries the closed-loop deviations: tracking error, the delta-v ledger by
    phase, refusals, and the settle/convergence evidence. A planning failure
    is the same ``planning_infeasible`` outcome the open-loop campaign
    reports (the plan is the identical ``plan_sample``), with ``None`` log.

    ``law_factory`` (E13-05) replaces the guidance law only: called once per
    sample with the :class:`GuidanceContext`, it returns any ``GuidanceLaw``.
    Default is :func:`default_guidance_law`, the E13-04 schedule, so the
    baseline flight is bit-identical to the pre-hook behaviour. Execution
    error for any burn phase the law names beyond the scheduled four draws
    ``default_rng([seed, slot])`` from slot 101 upward -- still the
    campaign's model, still never a paired stream.

    With ``supervisor`` given (E13-06) the guidance law is wrapped in a
    :class:`orbitopt.gnc.supervisor.SafetySupervisor` on the mission's own
    E12-04 envelope, and ``assessment["supervision"]`` carries the
    event stream, the truth-scored missed/false-alarm statistics and the
    independent post-abort passive-safety check; ``observation_hook`` (see
    :func:`orbitopt.gnc.closed_loop.simulate_closed_loop`) injects a declared
    navigation fault for supervised negative tests."""
    clc = clc or ClosedLoopSampleConfig()
    model = campaign.disturbances
    draws = rb.draw_sample(model, int(seed_base), int(cluster), int(index))
    nan = float("nan")
    try:
        sol = rb.plan_sample(cfg, float(tof_s), draws)
    except (RendezvousPlanError, ValueError, np.linalg.LinAlgError) as exc:
        return (FlightOutcome(
            ok=False, failure_class="planning_infeasible", reason=str(exc)[:400],
            position_error_m=nan, relative_speed_m_s=nan, realized_delta_v_m_s=nan,
            planned_delta_v_m_s=nan, min_range_m=nan, min_range_epoch_s=nan,
            gate_epoch_s=nan, tof_s=float(tof_s), times_s=np.empty(0),
            rel_lvlh=np.empty((0, 6))),
            {"planning_error": str(exc)[:400]}, None)

    t1, tof = float(sol["t1"]), float(sol["tof"])
    t_f = t1 + tof
    t_end = t_f + clc.coast_s
    frame, mu = cfg.dynamics.frame, cfg.dynamics.mu
    r0c, v0c, r0d, v0d = initial_states(cfg)
    y0 = np.concatenate((r0c, r0d, v0c, v0d))

    # ---- truth plant: the campaign's physics, advanced between events -----
    drag_on = model.drag if (model.drag is not None and model.drag.enabled
                             and model.is_active("drag")) else None
    j2_truth = (EARTH_J2 * draws.j2_factor) if model.is_active("j2") \
        else (EARTH_J2 if cfg.dynamics.j2 else 0.0)
    dt_s = float(campaign.sample_dt_s)
    period = 2.0 * math.pi * math.sqrt(float(np.linalg.norm(r0c)) ** 3 / mu)
    sub_dt = min(dt_s, period / 500.0)
    snaps: dict = {}

    def deriv(y: np.ndarray) -> np.ndarray:
        return rb._truth_deriv(y, mu, j2_truth, drag_on, draws.drag_factor)

    def plant(y: np.ndarray, t_from: float, t_to: float) -> np.ndarray:
        snaps[float(t_from)] = np.asarray(y, dtype=float).copy()
        if t_to <= t_from:
            return np.asarray(y, dtype=float).copy()
        out = rb._integrate_pair(np.asarray(y, dtype=float),
                                 rb._grid(t_from, t_to, dt_s), deriv,
                                 sub_dt=sub_dt, integrator="rk4")[-1]
        snaps[float(t_to)] = out.copy()
        return out

    # ---- actuator: the campaign's execution model, per phase ---------------
    # departure/arrival reuse the sample's paired burn draws; every NEW burn
    # (midcourse and anything later) gets the campaign's own execution-model
    # stream, default_rng([seed, slot]) -- never touching the paired streams.
    # The slot for a law-invented burn (E13-05 feedback pulses) is a counter
    # from 101, so it can never collide with the scheduled slots 2/3.
    phases = {"departure": (draws.burn_factors[0], draws.burn_angle_vectors_rad[0]),
              "arrival": (draws.burn_factors[1], draws.burn_angle_vectors_rad[1])}
    new_burn_slot = {"midcourse": 2, "terminal_trim": 3}
    slot_state = {"next": 100}

    def actuator(command) -> tuple:
        ph = str(command.metadata.get("phase", ""))
        if ph == "departure":
            mag, ang = phases["departure"]
        elif ph == "arrival":
            mag, ang = phases["arrival"]
        elif ph in new_burn_slot:
            mag, ang = _execution_draws(model, draws.seed, new_burn_slot[ph])
        elif ph and ph != "coast":
            slot_state["next"] += 1
            mag, ang = _execution_draws(model, draws.seed, slot_state["next"])
        else:
            return (0.0, 0.0, 0.0)  # coast: nothing to misfire
        realized = rb._rotate(np.asarray(command.delta_v_eci_m_s, dtype=float) * mag, ang)
        return tuple(float(x) for x in realized)

    # ---- sensing, filter, law ----------------------------------------------
    sensor, sensor_spec = _sensor(clc, draws.seed, math.ceil(t_end / clc.sensor_period_s) + 2)
    clock = ClockSpec(
        t0=T0_EPOCH, dt_dynamics_s=dt_s, sensors=(sensor_spec,),
        estimator=EstimatorSpec(period_s=clc.cadence_s, phase_s=0.0, latency_s=0.0),
        controller=ControllerSpec(period_s=clc.cadence_s, phase_s=0.0, latency_s=0.0))
    ref = _reference(cfg, t_end)
    r0c_b, v0c_b, r0d_b, v0d_b = rb._planning_view(cfg, draws)   # what nav believes
    rho0, rhod0 = eci_to_lvlh(r0c_b, v0c_b, r0d_b - r0c_b, v0d_b - v0c_b, frame,
                              where="gnc_campaign: filter initial belief")
    chief_accel = _nav_chief_accel(cfg) if clc.lvlh_roll else None
    if chief_accel is not None:
        rhod0 = rolling_lvlh_rate(rho0, rhod0, r0c_b, v0c_b, chief_accel(r0c_b))
    nav = model.initial_state
    p0_diag = np.array([s * s if s > 0.0 else 1.0e-6 for s in nav.sigma_pos_lvlh_m]
                       + [s * s if s > 0.0 else 1.0e-10 for s in nav.sigma_vel_lvlh_m_s])
    filt = RelativeNavEKF(CwProcess(ref.mean_motion), np.concatenate((rho0, rhod0)),
                          np.diag(p0_diag), q_accel_m2_s3=clc.q_accel_m2_s3,
                          chief_accel=chief_accel, q_shape_tau_s=clc.q_shape_tau_s,
                          roll_position_noise_scale=clc.roll_position_noise_scale)
    dv1 = tuple(float(x) for x in sol["dv1"])
    gctx = GuidanceContext(cfg=cfg, campaign=campaign, clc=clc, sol=sol, draws=draws,
                           reference=ref, t1_s=t1, tof_s=tof, t_f_s=t_f, dv1_eci_m_s=dv1)
    law = default_guidance_law(gctx) if law_factory is None else law_factory(gctx)
    sup = None
    if supervisor is not None:
        if cfg.safety is None:
            raise ValueError(f"fly_closed_loop_sample(supervisor=...): {cfg.mission_id} carries "
                             "no 'safety' block to supervise against")
        sup = SafetySupervisor(law=law, reference=ref,
                               envelope=SafetyEnvelope.from_safety_cfg(cfg.safety),
                               config=supervisor, target_id="tgt", chaser_id="chaser")

    # ---- fly ---------------------------------------------------------------
    hold = np.asarray(cfg.hold_point_rel_lvlh, dtype=float)
    log = simulate_closed_loop(
        run_id=run_id or f"cl-{cfg.mission_id}-{seed_base}-{cluster}-{index}", clock=clock,
        frame=frame, target_id="tgt", chaser_id="chaser",
        chief_r_m=r0c, chief_v_m_s=v0c, deputy_r_m=r0d, deputy_v_m_s=v0d,
        sensors={"relnav": sensor},
        measurement_models={"relnav": Stacked((RelativePosition(), RelativeVelocity()))},
        filter=filt, laws={"chaser": sup if sup is not None else law},
        t_end_s=t_end, plant=plant, actuator=actuator,
        observation_hook=observation_hook,
        mission=_mission_doc(cfg),
        config_extra={
            "mu_m3_s2": mu,
            "j2": j2_truth,
            "truth_drag": (None if drag_on is None else
                           {"model": asdict(drag_on), "density_factor": draws.drag_factor}),
            "closed_loop": {"campaign": campaign.mission_id, "seed_base": int(seed_base),
                            "cluster": int(cluster), "index": int(index), "seed": draws.seed,
                            "sensor": {"pos_sigma_m": clc.pos_sigma_m,
                                        "vel_sigma_m_s": clc.vel_sigma_m_s,
                                        "period_s": clc.sensor_period_s,
                                        "latency_s": clc.sensor_latency_s, "source": SENSOR_SOURCE},
                            "terminal_lead_s": clc.terminal_lead_s,
                            "midcourse_fraction": clc.midcourse_fraction,
                            "retarget_cap_m_s": clc.retarget_cap_m_s,
                            "q_accel_m2_s3": clc.q_accel_m2_s3,
                             **({"q_shape_tau_s": list(clc.q_shape_tau_s)}
                                if clc.q_shape_tau_s is not None else {}),
                             **({"roll_position_noise_scale": float(clc.roll_position_noise_scale)}
                                if clc.roll_position_noise_scale != 0.0 else {}),
                            "plant": "campaign truth (perturbed j2 + drag, rk4)",
                            "draws": draws.to_dict(), "planned_total_m_s": float(sol["total_m_s"])},
            "supervisor": None if supervisor is None else {
                "config": {"k_sigma": supervisor.k_sigma,
                           "warn_keep_out_m": supervisor.warn_keep_out_m,
                           "warn_cross_track_m": supervisor.warn_cross_track_m,
                           "warn_cone_deg": supervisor.warn_cone_deg,
                           "warn_approach_speed_m_s": supervisor.warn_approach_speed_m_s,
                           "warn_passive_margin_m": supervisor.warn_passive_margin_m,
                           "trip_ticks": supervisor.trip_ticks,
                           "clear_ticks": supervisor.clear_ticks,
                           "hold_max_s": supervisor.hold_max_s,
                           "passive_step_s": supervisor.passive_step_s,
                           "q_accel_m2_s3": supervisor.q_accel_m2_s3,
                           "abort_on_unsafe_coast": supervisor.abort_on_unsafe_coast,
                           "abort_burn_max_m_s": supervisor.abort_burn_max_m_s},
                "envelope": {"keep_out_radius_m": cfg.safety.keep_out_radius_m,
                             "cross_track_max_m": cfg.safety.cross_track_max_m,
                             "cone_half_angle_deg": cfg.safety.cone_half_angle_deg,
                             "cone_range_m": cfg.safety.cone_range_m,
                             "passive_contingency_s": cfg.safety.passive_contingency_s,
                             "source": "mission SafetyCfg (E12-04) via SafetyEnvelope"},
                "source": "DESIGN ASSUMPTION (E13-06): tuning set; see "
                          "orbitopt.gnc.supervisor module docstring"},
            "convergence_expected": True})

    # ---- grade on the campaign's own contract ------------------------------
    # arrival state at t_f: the last plant snapshot at or before t_f already
    # carries every executed impulse (the runner re-enters the plant at the
    # actuation epoch with the jumped state), so coasting it forward is exact.
    t_g = max(k for k in snaps if k <= t_f + 1.0e-9)
    y_arr = plant(snaps[t_g], t_g, t_f) if t_g < t_f - 1.0e-9 else snaps[t_g]
    gate = plant(y0, 0.0, t1)

    times = list(clock.dynamics_times(t_f))
    if times[-1] < t_f - 1.0e-9:
        times.append(t_f)
    by_t = {r.t_s: r for r in log.records["truth"] if r.spacecraft_id == "chaser"}
    tgt = {r.t_s: r for r in log.records["truth"] if r.spacecraft_id == "tgt"}
    rows = []
    for t in times:
        if t in by_t and t in tgt:
            rr_d, rr_c = np.asarray(by_t[t].r_m), np.asarray(tgt[t].r_m)
            vv_d, vv_c = np.asarray(by_t[t].v_m_s), np.asarray(tgt[t].v_m_s)
        else:
            rr_c, rr_d, vv_c, vv_d = y_arr[0:3], y_arr[3:6], y_arr[6:9], y_arr[9:12]
        rho, rho_dot = eci_to_lvlh(rr_c, vv_c, rr_d - rr_c, vv_d - vv_c, frame,
                                   where="gnc_campaign: flown rel_lvlh")
        rows.append((t, rho, rho_dot))
    times = np.array([r[0] for r in rows])
    rel = np.hstack((np.vstack([r[1] for r in rows]), np.vstack([r[2] for r in rows])))
    if not (np.all(np.isfinite(rel)) and np.all(np.isfinite(y_arr))):
        outcome = FlightOutcome(
            ok=True, failure_class="other", reason="closed-loop truth went non-finite",
            position_error_m=nan, relative_speed_m_s=nan, realized_delta_v_m_s=nan,
            planned_delta_v_m_s=float(sol["total_m_s"]), min_range_m=nan,
            min_range_epoch_s=nan, gate_epoch_s=t1, tof_s=tof, times_s=times,
            rel_lvlh=rel)
        return outcome, {"non_finite": True}, log

    ledger = delta_v_ledger(log, budget_m_s=float(cfg.delta_v_budget_m_s))
    tracking = tracking_error(log, settle_after_s=0.0)
    passive: tuple[PassiveRelease, ...] = ()
    if campaign.passive_contingency_in_success and cfg.safety is not None:
        passive = rb._truth_passive_releases(
            cfg, deriv, sub_dt=sub_dt, integrator="rk4", dt_s=dt_s, t1=t1, tof=tof,
            initial_pair=y0, gate_pair=gate,
            arrival_pair=y_arr)
    grade = rb.grade_flight(cfg, times, rel,
                            realized_delta_v_m_s=ledger["realized_total_m_s"],
                            planned_delta_v_m_s=ledger["commanded_total_m_s"],
                            passive=passive)
    rng = np.linalg.norm(rel[:, :3], axis=1)
    i = int(np.argmin(rng))
    outcome = FlightOutcome(
        ok=True, failure_class=grade["failure_class"], reason=grade["reason"],
        position_error_m=float(np.linalg.norm(rel[-1, :3] - hold)),
        relative_speed_m_s=float(np.linalg.norm(rel[-1, 3:])),
        realized_delta_v_m_s=ledger["realized_total_m_s"],
        planned_delta_v_m_s=ledger["commanded_total_m_s"],
        min_range_m=float(rng[i]), min_range_epoch_s=float(times[i]),
        gate_epoch_s=t1, tof_s=tof, times_s=times, rel_lvlh=rel, passive=passive)

    assessment = {"draws": draws.to_dict(), "t1_s": t1, "tof_s": tof,
                  "t_f_s": t_f, "grade": grade, "ledger": ledger, "tracking": tracking,
                  "convergence": dict(log.config["convergence"]),
                  "law_refusals": list(law.refusals),
                  "law_solve_time": dict(getattr(law, "solve_time_stats", {}) or {}),
                  "n_observations": len(log.records["observation"]),
                  "n_estimates": len(log.records["estimate"])}
    if sup is not None:
        assessment["supervision"] = supervise_assessment(
            cfg, [e.to_dict() for e in sup.events], outcome,
            final_state=sup.state, config=supervisor, burns=[dict(b) for b in sup.burns])
    assessment["attribution"] = attribute_failure(outcome, assessment, cfg)
    return outcome, assessment, log


def supervise_assessment(cfg: RendezvousMissionConfig, events, outcome: FlightOutcome, *,
                         final_state: str, config: SupervisorConfig | None = None,
                         burns: list | None = None, **score_opts) -> dict:
    """The E13-06 truth scoring of one supervised flight, from the event
    stream, the outcome's own truth samples and the mission config -- the
    three acceptance quantities in one record:

    * ``score``: :func:`orbitopt.gnc.supervisor.score_supervision` against
      the four E12-04 trajectory checks evaluated on the flown truth samples
      (the reuse the task asks for: the truth side is ``evaluate_trajectory_safety``,
      untouched);
    * ``post_abort``: independent check of the passive trajectory *after* the
      first abort -- the truth samples from the abort epoch re-graded with
      :func:`orbitopt.rendezvous.safety.evaluate_trajectory_safety`, with
      ``covered`` saying whether the sampled window reaches the full passive
      contingency horizon (an abort near the end of the run gets a short
      honest window, not a free pass);
    * ``burns``: the E13C-03 safe-abort maneuver log (empty unless the
      supervisor was configured with ``abort_burn_max_m_s``)."""
    checks = evaluate_trajectory_safety(cfg, outcome.times_s, outcome.rel_lvlh[:, :3],
                                        outcome.rel_lvlh[:, 3:])
    score = score_supervision(events, checks, t_end_s=float(outcome.times_s[-1]), **score_opts)
    abort_t = next((float(e["t_s"]) for e in events if e["state_to"] == "abort"), None)
    post_abort: dict = {"aborted": abort_t is not None, "t_abort_s": abort_t}
    if abort_t is not None and outcome.times_s.size:
        t, rel = np.asarray(outcome.times_s), np.asarray(outcome.rel_lvlh)
        m = t >= abort_t
        pa = evaluate_trajectory_safety(cfg, t[m], rel[m, :3], rel[m, 3:])
        window = float(t[m][-1] - t[m][0])
        contingency = float(cfg.safety.passive_contingency_s)
        post_abort.update({
            "window_s": window, "contingency_s": contingency,
            "covered": bool(window >= contingency),
            "keep_out_min_margin_m": float(pa["keep_out"].min_margin),
            "keep_out_violations": int(pa["keep_out"].violation_count),
            "checks_passed": {name: bool(c.passed) for name, c in pa.items()},
            "keep_out_passed": bool(pa["keep_out"].passed)})
    return {"final_state": final_state, "events": list(events), "score": score,
            "post_abort": post_abort, "burns": [dict(b) for b in (burns or [])],
            "config": None if config is None else {"k_sigma": config.k_sigma,
                                                   "warn_passive_margin_m": config.warn_passive_margin_m,
                                                   "hold_max_s": config.hold_max_s}}


# ---------------------------------------------------------------------------
# failure attribution: navigation / guidance / execution / safety constraint
# ---------------------------------------------------------------------------

#: DESIGN ASSUMPTION thresholds (E13-04), used by :func:`attribute_failure`.
#: A terminal miss is charged to NAVIGATION when the estimate was already
#: wrong by more than this at any logged epoch; to EXECUTION when the
#: commanded-minus-realized gap, propagated through the run with the CW
#: position-drift gain below, could by itself account for the miss; to
#: GUIDANCE otherwise (navigation knew, the actuator delivered, the law
#: still aimed wrong). Safety and planning keep the mission's own precedence.
NAV_CHARGE_POS_M = 20.0
DRIFT_GAIN_M_PER_M_S = 6.0  # 1.5 * n * tof at LEO-RDV-004 geometry (n=0.00108, tof=3417 s)


def attribute_failure(outcome: FlightOutcome, assessment: Mapping[str, Any],
                      cfg: RendezvousMissionConfig) -> str | None:
    """One attribution class per outcome, from the run-log evidence only:
    ``navigation`` / ``guidance`` / ``execution`` / ``safety_constraint`` (plus
    ``planning`` and ``propagation`` for the two structural outcomes, and
    ``None`` on success). The mission classes in ``outcome.failure_class``
    stay the paired primary metric; this splits their causes."""
    cls = outcome.failure_class
    if cls is None:
        return None
    if cls == "planning_infeasible":
        return "planning"
    if cls == "other":
        return "propagation"
    if cls == "safety_violation":
        return "safety_constraint"
    ledger = assessment["ledger"]
    gap = float(sum(ledger["execution_gap_by_phase_m_s"].values()))
    if cls == "fuel_over_budget":
        return "guidance" if ledger["commanded_total_m_s"] > float(cfg.delta_v_budget_m_s) \
            else "execution"
    if float(assessment["tracking"].get("max_pos_m", 0.0)) > NAV_CHARGE_POS_M:
        return "navigation"
    if gap * DRIFT_GAIN_M_PER_M_S >= outcome.position_error_m:
        return "execution"
    return "guidance"


# ---------------------------------------------------------------------------
# process-noise calibration (E13-07b / Q-12)
# ---------------------------------------------------------------------------




def calibrate_q_accel(cfg: RendezvousMissionConfig, campaign: RobustnessCampaign,
                      tof_s: float, *, arm: str = "train", n_per_cluster: int = 3,
                      max_clusters: int | None = None, lvlh_roll: bool = True,
                      interval_s: float | None = None) -> dict:
    """Per-axis white-acceleration densities ``q_i`` [m^2 s^-3] for the
    EKF, measured from what the CW process model gets wrong on the
    campaign's own truth physics.

    Process noise is the covariance of the model error over the interval
    the filter predicts across between measurements. So: fly train draws
    open loop on the truth plant along their own plan (the pre-gate drift,
    the executed gate burn, the transfer to arrival -- the physics and
    geometry :func:`fly_closed_loop_sample` flies, without the loop's
    corrections), express the truth in the filter's axes, and collect
    ``w = x(t + T) - Phi_CW(T) x(t)`` at every grid epoch of each coast leg
    (no interval spans a burn), ``T`` = the sensor period
    (:func:`orbitopt.gnc.nav_metrics.estimate_q_from_interval_residuals`,
    which also reports whether the residual has the shape a
    white-acceleration ``Q`` can carry).

    ``omitted_cw_term`` splits the rolling residual into the acceleration
    CW leaves out at the state (``(A - A_CW) x``, ``A`` the two-body + J2
    :func:`~orbitopt.gnc.ekf.lvlh_relative_dynamics`) and a remainder: the
    calibration behind ``RelativeNavEKF(q_shape_tau_s=...)``.

    The residuals are formed twice, once per ``rho_dot`` convention: with
    :func:`orbitopt.relative.frames.eci_to_lvlh`'s normal-only rate
    (``normal_only``) and with the rolling-frame rate the EKF uses under
    ``lvlh_roll`` (``rolling``). The returned ``per_axis_q_m2_s3`` pools both
    legs in the convention matching ``lvlh_roll``; ``by_leg`` keeps them
    apart, because the model error is not stationary (it shrinks with
    range). E13-07b found the normal-only residual's cross-track POSITION
    block hundreds of times what any acceleration density implies: the LVLH
    roll under J2 is a velocity-level error, so a scalar ``q`` raised to
    cover it over-covers every velocity axis.

    Conventions: one campaign arm (``train`` by default: calibration and
    reported results stay disjoint); the second moment, not the variance
    about the mean, so a deterministic model error counts too.
    """
    from orbitopt.gnc.nav_metrics import estimate_q_from_interval_residuals
    from orbitopt.relative.cw import cw_state_transition

    model = campaign.disturbances
    plan = campaign.arm(arm)
    frame, mu = cfg.dynamics.frame, cfg.dynamics.mu
    r0c, v0c, r0d, v0d = initial_states(cfg)
    y0 = np.concatenate((r0c, r0d, v0c, v0d))
    period = 2.0 * math.pi * math.sqrt(float(np.linalg.norm(r0c)) ** 3 / mu)
    dt_s = float(campaign.sample_dt_s)
    sub_dt = min(dt_s, period / 500.0)
    interval = float(ClosedLoopSampleConfig().sensor_period_s if interval_s is None
                     else interval_s)
    lag = int(round(interval / dt_s))
    if lag < 1 or abs(lag * dt_s - interval) > 1.0e-9:
        raise ValueError(f"calibrate_q_accel: interval_s {interval} must be a whole number of "
                         f"truth samples ({dt_s} s)")
    drag_on = model.drag if (model.drag is not None and model.drag.enabled
                             and model.is_active("drag")) else None
    n_clusters = int(plan.n_clusters if max_clusters is None
                     else min(int(max_clusters), int(plan.n_clusters)))
    n_ref = float(_reference(cfg, float(tof_s) + 3600.0).mean_motion)
    phi = cw_state_transition(n_ref, interval)
    nav_accel = _nav_chief_accel(cfg)

    a_cw = cw_dynamics(n_ref)

    def leg_residuals(y: np.ndarray) -> dict:
        rho, rho_dot = eci_to_lvlh(y[:, 0:3], y[:, 6:9], y[:, 3:6] - y[:, 0:3],
                                   y[:, 9:12] - y[:, 6:9], frame,
                                   where="gnc_campaign: q calibration sample")
        rolling = rolling_lvlh_rate(rho, rho_dot, y[:, 0:3], y[:, 6:9], nav_accel(y[:, 0:3]))
        out = {}
        for name, rate in (("normal_only", rho_dot), ("rolling", rolling)):
            x = np.hstack((rho, rate))
            out[name] = x[lag:] - x[:-lag] @ phi.T
        # the rolling residual less the acceleration CW leaves out, (A - A_CW) x,
        # held over the interval
        x = np.hstack((rho, rolling))[:-lag]
        a_full = lvlh_relative_dynamics(y[:-lag, 0:3], y[:-lag, 6:9], nav_accel)
        a = np.einsum("kij,kj->ki", a_full[:, 3:] - a_cw[3:], x)
        out["rolling_less_omitted"] = out["rolling"] - np.hstack((a * (interval ** 2 / 2.0),
                                                                  a * interval))
        return out

    convs = ("normal_only", "rolling", "rolling_less_omitted")
    resid: dict = {(leg, conv): [] for leg in ("drift", "transfer") for conv in convs}
    draws_used: list[dict] = []
    skipped: list[dict] = []
    for c in range(n_clusters):
        for i in range(int(n_per_cluster)):
            draws = rb.draw_sample(model, int(plan.seed_base), int(c), int(i))
            try:
                sol = rb.plan_sample(cfg, float(tof_s), draws)
            except (RendezvousPlanError, ValueError, np.linalg.LinAlgError) as exc:
                skipped.append({"cluster": int(c), "index": int(i), "reason": str(exc)[:200]})
                continue
            t1, tof = float(sol["t1"]), float(sol["tof"])
            j2_truth = (EARTH_J2 * draws.j2_factor) if model.is_active("j2") \
                else (EARTH_J2 if cfg.dynamics.j2 else 0.0)

            def deriv(y: np.ndarray, _j2=j2_truth, _f=draws.drag_factor) -> np.ndarray:
                return rb._truth_deriv(y, mu, _j2, drag_on, _f)

            dv1, _dv2 = rb._executed_burns(sol, draws)
            grid_a = rb._grid(0.0, t1, dt_s)
            leg_a = rb._integrate_pair(y0, grid_a, deriv, sub_dt=sub_dt, integrator="rk4")
            after1 = leg_a[-1].copy()
            after1[9:12] += dv1
            grid_b = rb._grid(0.0, tof, dt_s)
            leg_b = rb._integrate_pair(after1, grid_b, deriv, sub_dt=sub_dt, integrator="rk4")
            for leg, grid, y in (("drift", grid_a, leg_a), ("transfer", grid_b, leg_b)):
                uniform = np.abs(np.round(grid / dt_s) * dt_s - grid) <= 1.0e-9
                if np.count_nonzero(uniform) > lag:
                    for conv, w in leg_residuals(y[uniform]).items():
                        resid[(leg, conv)].append(w)
            draws_used.append({"cluster": int(c), "index": int(i), "seed": int(draws.seed),
                               "t1_s": t1, "tof_s": tof})
    if len(draws_used) < 2:
        raise ValueError(f"calibrate_q_accel: only {len(draws_used)} usable draws from arm "
                         f"{arm!r}; {len(skipped)} skipped")
    by_convention = {conv: estimate_q_from_interval_residuals(
        np.vstack(resid[("drift", conv)] + resid[("transfer", conv)]), interval)
        for conv in convs}
    by_leg = {leg: {conv: estimate_q_from_interval_residuals(np.vstack(resid[(leg, conv)]),
                                                             interval)
                    for conv in convs}
              for leg in ("drift", "transfer") if resid[(leg, "rolling")]}
    used = by_convention["rolling" if lvlh_roll else "normal_only"]
    q_roll = np.asarray(by_convention["rolling"]["per_axis_q_m2_s3"])
    q_rest = np.asarray(by_convention["rolling_less_omitted"]["per_axis_q_m2_s3"])
    return {
        "arm": str(arm), "seed_base": int(plan.seed_base),
        "n_clusters_used": n_clusters, "n_per_cluster": int(n_per_cluster),
        "n_used": len(draws_used), "skipped": skipped, "draws": draws_used,
        "interval_s": interval, "lvlh_roll": bool(lvlh_roll),
        "per_axis_q_m2_s3": list(used["per_axis_q_m2_s3"]),
        "by_convention": by_convention, "by_leg": by_leg,
        "omitted_cw_term": {
            "tau_s": interval,
            "remainder_q_m2_s3": [float(v) for v in q_rest],
            "velocity_second_moment_explained": [float(v) for v in 1.0 - q_rest / q_roll],
            "reading": "the rolling residual splits into the acceleration CW leaves out at the "
                       "state, (A - A_CW) x with A = ekf.lvlh_relative_dynamics of the chief on "
                       "the planning model, and a remainder; over one interval T the first has "
                       "density T * a^2, so q_i = remainder_i + tau_i a_i^2 with tau_i = T "
                       "reproduces the measured density on average"},
        "method": "one-interval CW(n_ref) prediction residuals of the truth plant along each "
                  "draw's own open-loop plan (pre-gate drift and transfer legs), per LVLH axis, "
                  "single-arm campaign draws",
    }
