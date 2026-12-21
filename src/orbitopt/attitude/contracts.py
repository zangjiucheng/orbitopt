"""Typed attitude and pointing stage contracts (E21-01).

One typed shape for every rigid-body pointing / slew stage, so a planner,
a propagator and a Workbench panel all read the same declaration instead of
re-deriving it from ad-hoc dictionaries:

* :class:`ActuatorSpec` / :class:`ActuatorFidelity` -- *how honestly* the
  actuator is modelled. ``ideal`` applies the commanded torque directly;
  ``saturated`` clamps it to the declared torque limit; ``saturated_lagged``
  additionally passes it through a first-order lag. A stage may not claim a
  fidelity its spec cannot support (lag without ``lag_time_constant_s``,
  saturation without ``max_torque_n_m``) -- fail-closed at construction.
* :class:`PointingTarget` -- what a pointing stage tracks, evaluated from an
  :class:`~orbitopt.attitude.propagation.OrbitHistory`: ``nadir``,
  ``velocity``, ``sun`` (supplied by the history) or a ``fixed_inertial``
  direction.
* :class:`AttitudeStage` / :class:`PointingStage` / :class:`SlewStage` --
  the stage declaration. A slew stage targets a fixed desired quaternion;
  a pointing stage targets a direction the orbit history supplies.
* :class:`AttitudeHistory` / :class:`AttitudeArtifact` -- what a run
  produces: sampled quaternion / rate / applied torque / pointing error,
  plus the frame, timescale, fidelity and not-modelled disclosure of the
  run that made it.

Conventions (same formula as ``orbitopt.flightlab.sixdof.rigidbody``):
quaternions are scalar-first ``(w, x, y, z)`` and ``R(q)`` is the active
body -> inertial map, ``v_inertial = R(q) v_body``; ``omega`` is body rates
``(p, q, r)`` in rad/s. Times are elapsed seconds from the stage start
unless a field says otherwise; the epoch/timescale live on the artifact.

Stdlib only (plus jsonschema, a base dependency), like the rest of the
contract layer: importing this package never drags in numpy or Qt.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Mapping

from orbitopt.flightlab.contract import FRAMES
from orbitopt.mission.contract import EPOCH_TIMESCALES

SCHEMA_VERSION = "attitude-stage-1.0"
SCHEMA_FILE = "attitude-stage-1.0.json"

#: The package's one frame vocabulary, re-exported (no second dialect).
MISSION_FRAMES = FRAMES

ACTUATOR_KINDS = ("reaction_wheel", "control_moment_gyroscope", "magnetorquer",
                  "thruster", "gimbal", "ideal_torque_source")
ACTUATOR_FIDELITIES = ("ideal", "saturated", "saturated_lagged")
POINTING_MODES = ("nadir", "velocity", "sun", "fixed_inertial")
STAGE_KINDS = ("pointing", "slew", "hold")

#: Effects no E21-01 stage models; disclosed on every artifact so a report
#: cannot silently read a torque-free / actuator-only run as full dynamics.
NOT_MODELLED = ("gravity_gradient_torque", "aerodynamic_torque",
                "solar_radiation_pressure_torque", "magnetic_torque",
                "inertia_variation", "flexibility_and_slosh")


class AttitudeContractError(ValueError):
    """A stage, actuator, state or history document violates the contract."""


def _finite(value, where: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise AttitudeContractError(f"{where}: {value!r} is not a number") from exc
    if not math.isfinite(out):
        raise AttitudeContractError(f"{where}: {value!r} is not finite")
    return out


def _vec3(value, where: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)):
        raise AttitudeContractError(f"{where}: expected a 3-vector, got {value!r}")
    try:
        parts = tuple(value)
    except TypeError as exc:
        raise AttitudeContractError(f"{where}: expected a 3-vector, got {value!r}") from exc
    if len(parts) != 3:
        raise AttitudeContractError(f"{where}: expected 3 components, got {len(parts)}")
    return tuple(_finite(c, f"{where}[{i}]") for i, c in enumerate(parts))


def _unit(vec: tuple[float, float, float], where: str) -> tuple[float, float, float]:
    norm = math.sqrt(sum(c * c for c in vec))
    if norm <= 0.0:
        raise AttitudeContractError(f"{where}: zero vector cannot be a direction")
    return tuple(c / norm for c in vec)


def _nonempty(value, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AttitudeContractError(f"{where} must be a non-blank string, got {value!r}")
    return value


@lru_cache(maxsize=None)
def _schema() -> dict:
    traversable = resources.files("orbitopt").joinpath("schemas", SCHEMA_FILE)
    try:
        return json.loads(traversable.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise AttitudeContractError(f"No packaged schema file orbitopt/schemas/{SCHEMA_FILE}") from exc


def validate_document(doc: Mapping, *, where: str = "attitude document") -> None:
    """Validate a stage / history / artifact document against the packaged
    schema. Cross-field rules the schema cannot express are enforced by the
    dataclass constructors, which every ``from_dict`` calls."""
    import jsonschema

    try:
        jsonschema.validate(instance=dict(doc), schema=_schema())
    except jsonschema.ValidationError as exc:
        raise AttitudeContractError(f"{where} violates {SCHEMA_FILE}: {exc.message}") from exc


@dataclass(frozen=True)
class ActuatorFidelity:
    """How honestly an actuator is modelled.

    ``ideal`` -- commanded torque applied directly (no limit, no lag).
    ``saturated`` -- commanded torque clamped component-wise to
    ``max_torque_n_m``. ``saturated_lagged`` -- saturation, then a first-order
    lag ``tau_dot = (tau_sat - tau) / lag_time_constant_s``.
    """

    level: str = "ideal"

    def __post_init__(self):
        if self.level not in ACTUATOR_FIDELITIES:
            raise AttitudeContractError(
                f"actuator fidelity {self.level!r} not in {ACTUATOR_FIDELITIES}")


@dataclass(frozen=True)
class ActuatorSpec:
    """One attitude actuator, with the fidelity it is declared at."""

    kind: str
    fidelity: ActuatorFidelity = ActuatorFidelity()
    max_torque_n_m: float | None = None
    lag_time_constant_s: float | None = None

    def __post_init__(self):
        _nonempty(self.kind, "ActuatorSpec.kind")
        if self.kind not in ACTUATOR_KINDS:
            raise AttitudeContractError(
                f"actuator kind {self.kind!r} not in {ACTUATOR_KINDS}")
        if not isinstance(self.fidelity, ActuatorFidelity):
            raise AttitudeContractError(
                f"ActuatorSpec.fidelity must be an ActuatorFidelity, got {self.fidelity!r}")
        if self.max_torque_n_m is not None:
            value = _finite(self.max_torque_n_m, "ActuatorSpec.max_torque_n_m")
            if value <= 0.0:
                raise AttitudeContractError("ActuatorSpec.max_torque_n_m must be positive")
            object.__setattr__(self, "max_torque_n_m", value)
        if self.lag_time_constant_s is not None:
            value = _finite(self.lag_time_constant_s, "ActuatorSpec.lag_time_constant_s")
            if value <= 0.0:
                raise AttitudeContractError("ActuatorSpec.lag_time_constant_s must be positive")
            object.__setattr__(self, "lag_time_constant_s", value)
        # Fail-closed: a fidelity may not claim physics the spec does not carry.
        if self.fidelity.level in ("saturated", "saturated_lagged") and self.max_torque_n_m is None:
            raise AttitudeContractError(
                f"fidelity {self.fidelity.level!r} requires max_torque_n_m")
        if self.fidelity.level == "saturated_lagged" and self.lag_time_constant_s is None:
            raise AttitudeContractError("fidelity 'saturated_lagged' requires lag_time_constant_s")

    def to_dict(self) -> dict:
        return {"kind": self.kind, "fidelity": self.fidelity.level,
                "max_torque_n_m": self.max_torque_n_m,
                "lag_time_constant_s": self.lag_time_constant_s}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "ActuatorSpec":
        return cls(kind=str(doc["kind"]),
                   fidelity=ActuatorFidelity(str(doc.get("fidelity", "ideal"))),
                   max_torque_n_m=doc.get("max_torque_n_m"),
                   lag_time_constant_s=doc.get("lag_time_constant_s"))


@dataclass(frozen=True)
class InertiaTensor:
    """Body-frame principal inertia ``(Ixx, Iyy, Izz)`` in kg m^2."""

    kg_m2: tuple[float, float, float]

    def __post_init__(self):
        vec = _vec3(self.kg_m2, "InertiaTensor.kg_m2")
        if any(c <= 0.0 for c in vec):
            raise AttitudeContractError(f"inertia diagonals must be positive, got {vec}")
        object.__setattr__(self, "kg_m2", vec)

    def to_dict(self) -> dict:
        return {"kg_m2": list(self.kg_m2)}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "InertiaTensor":
        return cls(kg_m2=tuple(doc["kg_m2"]))


@dataclass(frozen=True)
class PointingTarget:
    """What a pointing stage tracks.

    ``body_axis`` is the body-fixed unit vector that must end up pointing
    along the target direction in the inertial frame (``R(q) body_axis`` is
    the target direction).
    For ``fixed_inertial`` the direction is ``fixed_direction``; for the
    other modes the direction is derived from the orbit history at each
    instant (``sun`` needs the history to carry Sun directions).
    """

    mode: str
    body_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    fixed_direction: tuple[float, float, float] | None = None

    def __post_init__(self):
        if self.mode not in POINTING_MODES:
            raise AttitudeContractError(f"pointing mode {self.mode!r} not in {POINTING_MODES}")
        object.__setattr__(self, "body_axis", _unit(_vec3(self.body_axis, "PointingTarget.body_axis"),
                                                     "PointingTarget.body_axis"))
        if self.mode == "fixed_inertial":
            if self.fixed_direction is None:
                raise AttitudeContractError("fixed_inertial target requires fixed_direction")
            object.__setattr__(self, "fixed_direction",
                               _unit(_vec3(self.fixed_direction, "PointingTarget.fixed_direction"),
                                     "PointingTarget.fixed_direction"))
        elif self.fixed_direction is not None:
            raise AttitudeContractError(
                f"mode {self.mode!r} derives its direction from the orbit history; "
                "fixed_direction must be None")

    def to_dict(self) -> dict:
        return {"mode": self.mode, "body_axis": list(self.body_axis),
                "fixed_direction": None if self.fixed_direction is None else list(self.fixed_direction)}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "PointingTarget":
        return cls(mode=str(doc["mode"]),
                   body_axis=tuple(doc.get("body_axis", (1.0, 0.0, 0.0))),
                   fixed_direction=doc.get("fixed_direction"))


@dataclass(frozen=True)
class AttitudeState:
    """Attitude state at one instant: scalar-first quaternion (active
    body -> inertial) and body rates (p, q, r) in rad/s."""

    t_s: float
    quaternion: tuple[float, float, float, float]
    omega_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        object.__setattr__(self, "t_s", _finite(self.t_s, "AttitudeState.t_s"))
        if isinstance(self.quaternion, (str, bytes)):
            raise AttitudeContractError("AttitudeState.quaternion: expected 4 components")
        try:
            quat = tuple(_finite(c, f"AttitudeState.quaternion[{i}]")
                         for i, c in enumerate(self.quaternion))
        except TypeError as exc:
            raise AttitudeContractError(
                f"AttitudeState.quaternion: expected 4 components, got {self.quaternion!r}") from exc
        if len(quat) != 4:
            raise AttitudeContractError(
                f"AttitudeState.quaternion: expected 4 components, got {len(quat)}")
        norm = math.sqrt(sum(c * c for c in quat))
        if norm <= 0.0:
            raise AttitudeContractError("AttitudeState.quaternion: zero quaternion is not a rotation")
        object.__setattr__(self, "quaternion", tuple(c / norm for c in quat))
        object.__setattr__(self, "omega_rad_s", _vec3(self.omega_rad_s, "AttitudeState.omega_rad_s"))

    @classmethod
    def identity(cls, t_s: float = 0.0) -> "AttitudeState":
        return cls(t_s=t_s, quaternion=(1.0, 0.0, 0.0, 0.0))

    def to_dict(self) -> dict:
        return {"t_s": self.t_s, "quaternion": list(self.quaternion),
                "omega_rad_s": list(self.omega_rad_s)}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "AttitudeState":
        return cls(t_s=doc["t_s"], quaternion=tuple(doc["quaternion"]),
                   omega_rad_s=tuple(doc.get("omega_rad_s", (0.0, 0.0, 0.0))))


@dataclass(frozen=True)
class AttitudeStage:
    """Base declaration of one attitude stage over ``[start_s, end_s]``.

    ``frame`` is the inertial frame the quaternion and orbit history are
    expressed in (the package's one frame vocabulary; ECEF is allowed here
    only as an explicit label -- the dynamics are frame-agnostic rigid-body
    equations, and converting is the caller's job). ``kp`` / ``kd`` are the
    PD gains (torque per radian of axis-angle error, torque per rad/s of
    rate) of the slew/pointing controller; ``tolerance_rad`` is the
    pointing-error target a report grades the history against.
    """

    stage_id: str
    kind: str
    start_s: float
    end_s: float
    frame: str = "GCRS"
    inertia: InertiaTensor = field(default_factory=lambda: InertiaTensor((10.0, 10.0, 10.0)))
    actuator: ActuatorSpec = field(default_factory=lambda: ActuatorSpec(kind="ideal_torque_source"))
    kp: float = 20.0
    kd: float = 5.0
    tolerance_rad: float = 0.01

    def __post_init__(self):
        _nonempty(self.stage_id, "AttitudeStage.stage_id")
        if self.kind not in STAGE_KINDS:
            raise AttitudeContractError(f"stage kind {self.kind!r} not in {STAGE_KINDS}")
        if type(self) is AttitudeStage and self.kind != "hold":
            # Only ``hold`` has no extra fields; a bare base stage claiming
            # ``pointing`` / ``slew`` would carry no target to run against.
            raise AttitudeContractError(
                f"stage kind {self.kind!r} needs {'PointingStage' if self.kind == 'pointing' else 'SlewStage'}")
        if self.frame not in MISSION_FRAMES:
            raise AttitudeContractError(f"frame {self.frame!r} not in {MISSION_FRAMES}")
        start, end = _finite(self.start_s, "AttitudeStage.start_s"), _finite(self.end_s, "AttitudeStage.end_s")
        if end <= start:
            raise AttitudeContractError(f"stage {self.stage_id}: end_s {end} must exceed start_s {start}")
        object.__setattr__(self, "start_s", start)
        object.__setattr__(self, "end_s", end)
        if not isinstance(self.inertia, InertiaTensor):
            raise AttitudeContractError(f"stage {self.stage_id}: inertia must be an InertiaTensor")
        if not isinstance(self.actuator, ActuatorSpec):
            raise AttitudeContractError(f"stage {self.stage_id}: actuator must be an ActuatorSpec")
        for name in ("kp", "kd"):
            value = _finite(getattr(self, name), f"AttitudeStage.{name}")
            if value < 0.0:
                raise AttitudeContractError(f"AttitudeStage.{name} must be >= 0, got {value}")
            object.__setattr__(self, name, value)
        tol = _finite(self.tolerance_rad, "AttitudeStage.tolerance_rad")
        if not 0.0 < tol <= math.pi:
            raise AttitudeContractError(f"AttitudeStage.tolerance_rad must be in (0, pi], got {tol}")
        object.__setattr__(self, "tolerance_rad", tol)

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def base_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "stage_id": self.stage_id, "kind": self.kind,
                "start_s": self.start_s, "end_s": self.end_s, "frame": self.frame,
                "inertia": self.inertia.to_dict(), "actuator": self.actuator.to_dict(),
                "kp": self.kp, "kd": self.kd, "tolerance_rad": self.tolerance_rad}

    def to_dict(self) -> dict:
        return self.base_dict()

    @classmethod
    def from_dict(cls, doc: Mapping) -> "AttitudeStage":
        validate_document(doc, where=f"attitude stage {doc.get('stage_id', '?')}")
        kind = str(doc["kind"])
        common = dict(stage_id=str(doc["stage_id"]), kind=kind, start_s=doc["start_s"], end_s=doc["end_s"],
                      frame=str(doc.get("frame", "GCRS")),
                      inertia=InertiaTensor.from_dict(dict(doc["inertia"])),
                      actuator=ActuatorSpec.from_dict(dict(doc["actuator"])),
                      kp=doc.get("kp", 20.0), kd=doc.get("kd", 5.0),
                      tolerance_rad=doc.get("tolerance_rad", 0.01))
        if kind == "pointing":
            return PointingStage(**common, target=PointingTarget.from_dict(dict(doc["target"])))
        if kind == "slew":
            return SlewStage(**common, desired_quaternion=tuple(doc["desired_quaternion"]))
        if kind == "hold":
            return AttitudeStage(**common)
        raise AttitudeContractError(f"stage kind {kind!r} not in {STAGE_KINDS}")


@dataclass(frozen=True)
class PointingStage(AttitudeStage):
    """Track a direction derived from the orbit history (or a fixed one)."""

    target: PointingTarget = field(default=None)  # type: ignore[assignment]

    def __post_init__(self):
        super().__post_init__()
        if self.kind != "pointing":
            raise AttitudeContractError(f"PointingStage kind must be 'pointing', got {self.kind!r}")
        if not isinstance(self.target, PointingTarget):
            raise AttitudeContractError("PointingStage.target must be a PointingTarget")

    def to_dict(self) -> dict:
        doc = self.base_dict()
        doc["target"] = self.target.to_dict()
        return doc


@dataclass(frozen=True)
class SlewStage(AttitudeStage):
    """Rotate to a fixed desired quaternion (active body -> inertial)."""

    desired_quaternion: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)

    def __post_init__(self):
        super().__post_init__()
        if self.kind != "slew":
            raise AttitudeContractError(f"SlewStage kind must be 'slew', got {self.kind!r}")
        # Normalise through AttitudeState so a zero quaternion fails closed.
        object.__setattr__(self, "desired_quaternion",
                           AttitudeState(t_s=0.0, quaternion=self.desired_quaternion).quaternion)

    def to_dict(self) -> dict:
        doc = self.base_dict()
        doc["desired_quaternion"] = list(self.desired_quaternion)
        return doc


@dataclass(frozen=True)
class AttitudeSample:
    """One history sample: state plus what the actuator actually did."""

    t_s: float
    quaternion: tuple[float, float, float, float]
    omega_rad_s: tuple[float, float, float]
    torque_applied_n_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    pointing_error_rad: float | None = None

    def __post_init__(self):
        state = AttitudeState(t_s=self.t_s, quaternion=self.quaternion, omega_rad_s=self.omega_rad_s)
        object.__setattr__(self, "t_s", state.t_s)
        object.__setattr__(self, "quaternion", state.quaternion)
        object.__setattr__(self, "omega_rad_s", state.omega_rad_s)
        object.__setattr__(self, "torque_applied_n_m", _vec3(self.torque_applied_n_m,
                                                             "AttitudeSample.torque_applied_n_m"))
        if self.pointing_error_rad is not None:
            err = _finite(self.pointing_error_rad, "AttitudeSample.pointing_error_rad")
            if not 0.0 <= err <= math.pi:
                raise AttitudeContractError(f"pointing_error_rad must be in [0, pi], got {err}")
            object.__setattr__(self, "pointing_error_rad", err)

    def to_dict(self) -> dict:
        return {"t_s": self.t_s, "quaternion": list(self.quaternion),
                "omega_rad_s": list(self.omega_rad_s),
                "torque_applied_n_m": list(self.torque_applied_n_m),
                "pointing_error_rad": self.pointing_error_rad}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "AttitudeSample":
        return cls(t_s=doc["t_s"], quaternion=tuple(doc["quaternion"]),
                   omega_rad_s=tuple(doc["omega_rad_s"]),
                   torque_applied_n_m=tuple(doc.get("torque_applied_n_m", (0.0, 0.0, 0.0))),
                   pointing_error_rad=doc.get("pointing_error_rad"))


@dataclass(frozen=True)
class AttitudeHistory:
    """The sampled attitude of one stage run, in the stage's frame."""

    stage_id: str
    kind: str
    frame: str
    samples: tuple[AttitudeSample, ...]

    def __post_init__(self):
        _nonempty(self.stage_id, "AttitudeHistory.stage_id")
        if self.kind not in STAGE_KINDS:
            raise AttitudeContractError(f"history kind {self.kind!r} not in {STAGE_KINDS}")
        if self.frame not in MISSION_FRAMES:
            raise AttitudeContractError(f"history frame {self.frame!r} not in {MISSION_FRAMES}")
        samples = tuple(self.samples)
        if not samples:
            raise AttitudeContractError(f"history {self.stage_id}: at least one sample is required")
        for s in samples:
            if not isinstance(s, AttitudeSample):
                raise AttitudeContractError(f"history {self.stage_id}: samples must be AttitudeSample")
        if any(b.t_s <= a.t_s for a, b in zip(samples, samples[1:])):
            raise AttitudeContractError(f"history {self.stage_id}: sample times must strictly increase")
        object.__setattr__(self, "samples", samples)

    @property
    def start_s(self) -> float:
        return self.samples[0].t_s

    @property
    def end_s(self) -> float:
        return self.samples[-1].t_s

    @property
    def final_state(self) -> AttitudeState:
        s = self.samples[-1]
        return AttitudeState(t_s=s.t_s, quaternion=s.quaternion, omega_rad_s=s.omega_rad_s)

    def max_pointing_error_rad(self) -> float | None:
        errs = [s.pointing_error_rad for s in self.samples if s.pointing_error_rad is not None]
        return max(errs) if errs else None

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "attitude-history",
                "stage_id": self.stage_id, "stage_kind": self.kind, "frame": self.frame,
                "samples": [s.to_dict() for s in self.samples]}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "AttitudeHistory":
        validate_document(doc, where=f"attitude history {doc.get('stage_id', '?')}")
        if doc.get("kind") != "attitude-history":
            raise AttitudeContractError(
                f"history document kind {doc.get('kind')!r} != 'attitude-history'")
        return cls(stage_id=str(doc["stage_id"]), kind=str(doc["stage_kind"]),
                   frame=str(doc["frame"]),
                   samples=tuple(AttitudeSample.from_dict(s) for s in doc["samples"]))


@dataclass(frozen=True)
class AttitudeArtifact:
    """A stage plus its history, with the run's disclosure record."""

    stage: AttitudeStage
    history: AttitudeHistory
    timescale: str = "TDB"
    actuator_fidelity: str = "ideal"
    not_modelled: tuple[str, ...] = NOT_MODELLED
    provenance: str = ""

    def __post_init__(self):
        if not isinstance(self.stage, AttitudeStage):
            raise AttitudeContractError("AttitudeArtifact.stage must be an AttitudeStage")
        if not isinstance(self.history, AttitudeHistory):
            raise AttitudeContractError("AttitudeArtifact.history must be an AttitudeHistory")
        if self.history.stage_id != self.stage.stage_id or self.history.kind != self.stage.kind:
            raise AttitudeContractError(
                f"artifact history ({self.history.stage_id}/{self.history.kind}) does not match "
                f"its stage ({self.stage.stage_id}/{self.stage.kind})")
        if self.timescale not in EPOCH_TIMESCALES:
            raise AttitudeContractError(f"artifact timescale {self.timescale!r} not in {EPOCH_TIMESCALES}")
        if self.actuator_fidelity != self.stage.actuator.fidelity.level:
            raise AttitudeContractError(
                f"artifact actuator_fidelity {self.actuator_fidelity!r} disagrees with the stage's "
                f"declared fidelity {self.stage.actuator.fidelity.level!r}")
        not_modelled = tuple(str(x) for x in self.not_modelled)
        missing = [x for x in NOT_MODELLED if x not in not_modelled]
        if missing:
            # Fail-closed disclosure: no stage models these, so no artifact
            # may drop them from its not-modelled record.
            raise AttitudeContractError(f"artifact not_modelled omits {missing}")
        object.__setattr__(self, "not_modelled", not_modelled)
        _nonempty(self.provenance, "AttitudeArtifact.provenance") if self.provenance else None

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "attitude-artifact",
                "stage": self.stage.to_dict(), "history": self.history.to_dict(),
                "timescale": self.timescale, "actuator_fidelity": self.actuator_fidelity,
                "not_modelled": list(self.not_modelled), "provenance": self.provenance}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "AttitudeArtifact":
        validate_document(doc, where="attitude artifact")
        if doc.get("kind") != "attitude-artifact":
            raise AttitudeContractError(
                f"artifact document kind {doc.get('kind')!r} != 'attitude-artifact'")
        return cls(stage=AttitudeStage.from_dict(dict(doc["stage"])),
                   history=AttitudeHistory.from_dict(dict(doc["history"])),
                   timescale=str(doc.get("timescale", "TDB")),
                   actuator_fidelity=str(doc.get("actuator_fidelity", "ideal")),
                   not_modelled=tuple(doc.get("not_modelled", NOT_MODELLED)),
                   provenance=str(doc.get("provenance", "")))
