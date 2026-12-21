"""Typed orbit-determination observation and estimation-stage contracts (E24-01).

The registration layer of the orbit-determination epic (#542): one typed
vocabulary for what can be measured, how a measurement can be biased, in
which frame a state is stated, and which estimation stages a planner may
declare -- plus the artifacts a stage run produces (state, covariance and
per-observation residuals). Later E24 tasks add propagators and filters
behind these declarations; nothing here invents a dynamics model, so an
artifact discloses :data:`NOT_MODELLED` on every run.

* :data:`MEASUREMENT_TYPES` -- the measurement registry: kind, unit, the
  frame requirement of its geometry, and which bias models may attach.
  Scalar kinds (range, range rate, pseudorange) are line-of-sight
  quantities; their frame is the frame of the state and station vectors.
  ``azimuth`` / ``elevation`` are spherical coordinates about the frame
  ``+X`` axis and position components are Cartesian state components, so
  they require an inertial state frame.
* :data:`BIAS_KINDS` / :class:`BiasModel` -- constant offsets, random-walk
  parameters (process noise is mandatory), range scale factors and
  pseudorange clock offsets. A random-walk bias without a process noise
  and a bias on a measurement kind that does not support it fail closed.
* :class:`EstimationStage` -- estimator kind, inertial frame, timescale,
  measurement kinds, biases, outlier gate, convergence controls and the
  process-noise rule (filters and the smoother need it, batch
  least-squares must not declare one).
* :class:`Observation` / :class:`Residual` / :class:`EstimationArtifact` --
  a measurement with its declared ``sigma`` in the measurement unit, the
  observed-minus-predicted residual with its normalized form, and a run
  result whose 6x6 state covariance is validated symmetric and positive
  definite and whose ``chi_square`` is re-derived from its residuals.

Frames are the package's one vocabulary (:data:`MISSION_FRAMES`, re-exported
from ``orbitopt.flightlab.contract``); state frames are restricted to the
inertial members, exactly as the E20 environment contract does. Stdlib
only (plus jsonschema, a base dependency), like the attitude contract
layer: importing this package never drags in numpy or Qt.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from typing import Mapping

from orbitopt.flightlab.contract import FRAMES
from orbitopt.mission.contract import EPOCH_TIMESCALES

SCHEMA_VERSION = "od-estimation-1.0"
SCHEMA_FILE = "od-estimation-1.0.json"

#: The package's one frame vocabulary, re-exported (no second dialect).
MISSION_FRAMES = FRAMES

#: State frames: the inertial members of the vocabulary. ``ECEF`` is
#: rotating and is refused as a state frame, as in E20.
INERTIAL_FRAMES = ("GCRS", "LAUNCH_ECI")

STATE_COMPONENTS = ("position_x_m", "position_y_m", "position_z_m",
                    "velocity_x_m_s", "velocity_y_m_s", "velocity_z_m_s")
"""The six Cartesian state components, in covariance order."""

#: Effects no E24-01 stage models; disclosed on every artifact so a
#: single-epoch batch fit cannot be read as a propagated solution.
NOT_MODELLED = ("dynamics_model", "station_ephemeris_error",
                "ionospheric_delay", "tropospheric_delay")


class ODContractError(ValueError):
    """An OD declaration, observation, residual or artifact violates the contract."""


@dataclass(frozen=True)
class MeasurementType:
    """One entry of the measurement registry.

    ``frame_requirement`` is ``"scalar"`` for line-of-sight quantities
    (frame enters only through the state/station vectors) or
    ``"inertial_state"`` for spherical/Cartesian quantities whose meaning
    depends on the frame axes.
    """

    kind: str
    unit: str
    frame_requirement: str
    supported_bias_kinds: tuple[str, ...]
    description: str


MEASUREMENT_TYPES: dict[str, MeasurementType] = {
    m.kind: m for m in (
        MeasurementType("range_m", "m", "scalar", ("constant", "random_walk", "scale_factor"),
                        "Line-of-sight distance from the station to the target."),
        MeasurementType("range_rate_m_s", "m/s", "scalar", ("constant", "random_walk"),
                        "Rate of change of line-of-sight distance."),
        MeasurementType("azimuth_rad", "rad", "inertial_state", ("constant", "random_walk"),
                        "Spherical azimuth of the line of sight about the frame +X axis."),
        MeasurementType("elevation_rad", "rad", "inertial_state", ("constant", "random_walk"),
                        "Spherical elevation of the line of sight above the frame XY plane."),
        MeasurementType("position_x_m", "m", "inertial_state", ("constant", "random_walk"),
                        "Target position component along the frame X axis."),
        MeasurementType("position_y_m", "m", "inertial_state", ("constant", "random_walk"),
                        "Target position component along the frame Y axis."),
        MeasurementType("position_z_m", "m", "inertial_state", ("constant", "random_walk"),
                        "Target position component along the frame Z axis."),
        MeasurementType("pseudorange_m", "m", "scalar", ("constant", "random_walk", "clock_offset"),
                        "Range plus a station clock offset, in range units."),
    )
}

MEASUREMENT_KINDS = tuple(MEASUREMENT_TYPES)

BIAS_KINDS = ("constant", "random_walk", "scale_factor", "clock_offset")
"""Bias parameterizations. ``constant`` adds a fixed offset; ``random_walk``
is a constant offset within one batch fit with a declared process noise;
``scale_factor`` multiplies the predicted measurement by ``1 + value``
(range only); ``clock_offset`` adds a fixed offset (pseudorange only)."""


@dataclass(frozen=True)
class BiasModel:
    """One bias parameter attached to a measurement kind.

    ``prior_sigma`` is required when the parameter is estimable; a
    ``random_walk`` bias additionally requires ``process_noise`` (its
    per-second variance). Fixed (``estimable=False``) biases carry their
    declared ``initial_value`` into every prediction.
    """

    parameter_id: str
    kind: str
    measurement_kind: str
    initial_value: float = 0.0
    prior_sigma: float | None = None
    process_noise: float | None = None
    estimable: bool = True

    def __post_init__(self):
        _nonempty(self.parameter_id, "BiasModel.parameter_id")
        if self.kind not in BIAS_KINDS:
            raise ODContractError(f"bias kind {self.kind!r} not in {BIAS_KINDS}")
        mtype = MEASUREMENT_TYPES.get(self.measurement_kind)
        if mtype is None:
            raise ODContractError(f"bias measurement kind {self.measurement_kind!r} "
                                  f"not in {MEASUREMENT_KINDS}")
        if self.kind not in mtype.supported_bias_kinds:
            raise ODContractError(
                f"bias kind {self.kind!r} is not supported for {self.measurement_kind!r}; "
                f"supported: {mtype.supported_bias_kinds}")
        object.__setattr__(self, "initial_value",
                           _finite(self.initial_value, "BiasModel.initial_value"))
        if not isinstance(self.estimable, bool):
            raise ODContractError(f"BiasModel.estimable must be a bool, got {self.estimable!r}")
        if self.prior_sigma is not None:
            value = _finite(self.prior_sigma, "BiasModel.prior_sigma")
            if value <= 0.0:
                raise ODContractError("BiasModel.prior_sigma must be positive")
            object.__setattr__(self, "prior_sigma", value)
        if self.process_noise is not None:
            value = _finite(self.process_noise, "BiasModel.process_noise")
            if value <= 0.0:
                raise ODContractError("BiasModel.process_noise must be positive")
            object.__setattr__(self, "process_noise", value)
        if self.kind == "random_walk" and self.process_noise is None:
            raise ODContractError(f"random_walk bias {self.parameter_id!r} requires process_noise")
        if self.estimable and self.prior_sigma is None:
            raise ODContractError(
                f"estimable bias {self.parameter_id!r} requires prior_sigma")

    @property
    def unit(self) -> str:
        """The bias parameter's unit: the measurement unit, except scale_factor (dimensionless)."""
        return "1" if self.kind == "scale_factor" else MEASUREMENT_TYPES[self.measurement_kind].unit

    def to_dict(self) -> dict:
        return {"parameter_id": self.parameter_id, "kind": self.kind,
                "measurement_kind": self.measurement_kind, "initial_value": self.initial_value,
                "prior_sigma": self.prior_sigma, "process_noise": self.process_noise,
                "estimable": self.estimable}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "BiasModel":
        return cls(parameter_id=str(doc["parameter_id"]), kind=str(doc["kind"]),
                   measurement_kind=str(doc["measurement_kind"]),
                   initial_value=doc.get("initial_value", 0.0),
                   prior_sigma=doc.get("prior_sigma"),
                   process_noise=doc.get("process_noise"),
                   estimable=bool(doc.get("estimable", True)))


@dataclass(frozen=True)
class EstimationKindSpec:
    """What one estimator kind accepts: its measurements and whether it
    needs a process-noise declaration."""

    kind: str
    requires_process_noise: bool
    description: str


ESTIMATION_KINDS: dict[str, EstimationKindSpec] = {
    s.kind: s for s in (
        EstimationKindSpec("batch_least_squares", False,
                           "Weighted Gauss-Newton fit of one state (plus estimable biases) "
                           "to a batch of observations."),
        EstimationKindSpec("ekf", True,
                           "Extended Kalman filter over the six Cartesian state components."),
        EstimationKindSpec("ukf", True,
                           "Unscented Kalman filter over the six Cartesian state components."),
        EstimationKindSpec("rts_smoother", True,
                           "Rauch-Tung-Striebel smoother over a filter trajectory."),
    )
}
ESTIMATION_KIND_NAMES = tuple(ESTIMATION_KINDS)


@dataclass(frozen=True)
class EstimationStage:
    """One estimation stage declaration over ``[start_s, end_s]`` (elapsed
    seconds from the epoch the caller supplies)."""

    stage_id: str
    kind: str
    frame: str = "GCRS"
    timescale: str = "TDB"
    start_s: float = 0.0
    end_s: float = 1.0
    measurement_kinds: tuple[str, ...] = ("range_m", "range_rate_m_s")
    biases: tuple[BiasModel, ...] = ()
    outlier_threshold: float = 3.0
    convergence_tolerance: float = 1e-9
    max_iterations: int = 50
    process_noise_accel_m_s2: float | None = None
    initial_state: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    initial_covariance: tuple[float, ...] = ()

    def __post_init__(self):
        _nonempty(self.stage_id, "EstimationStage.stage_id")
        spec = ESTIMATION_KINDS.get(self.kind)
        if spec is None:
            raise ODContractError(f"estimation kind {self.kind!r} not in {ESTIMATION_KIND_NAMES}")
        if self.frame not in INERTIAL_FRAMES:
            raise ODContractError(
                f"state frame {self.frame!r} is not inertial; state frames are {INERTIAL_FRAMES} "
                f"(the vocabulary is {MISSION_FRAMES})")
        if self.timescale not in EPOCH_TIMESCALES:
            raise ODContractError(f"timescale {self.timescale!r} not in {EPOCH_TIMESCALES}")
        start, end = _finite(self.start_s, "EstimationStage.start_s"), _finite(self.end_s, "EstimationStage.end_s")
        if end <= start:
            raise ODContractError(f"stage {self.stage_id}: end_s {end} must exceed start_s {start}")
        object.__setattr__(self, "start_s", start)
        object.__setattr__(self, "end_s", end)
        kinds = tuple(self.measurement_kinds)
        if not kinds:
            raise ODContractError(f"stage {self.stage_id}: no measurement kinds declared")
        for kind in kinds:
            if kind not in MEASUREMENT_TYPES:
                raise ODContractError(f"stage {self.stage_id}: measurement kind {kind!r} "
                                      f"not in {MEASUREMENT_KINDS}")
        if len(set(kinds)) != len(kinds):
            raise ODContractError(f"stage {self.stage_id}: duplicate measurement kinds {kinds}")
        object.__setattr__(self, "measurement_kinds", kinds)
        biases = tuple(self.biases)
        for bias in biases:
            if not isinstance(bias, BiasModel):
                raise ODContractError(f"stage {self.stage_id}: biases must be BiasModel, got {bias!r}")
            if bias.measurement_kind not in kinds:
                raise ODContractError(
                    f"stage {self.stage_id}: bias {bias.parameter_id!r} is for "
                    f"{bias.measurement_kind!r}, which the stage does not measure")
        if len({b.parameter_id for b in biases}) != len(biases):
            raise ODContractError(f"stage {self.stage_id}: duplicate bias parameter ids")
        object.__setattr__(self, "biases", biases)
        threshold = _finite(self.outlier_threshold, "EstimationStage.outlier_threshold")
        if threshold <= 0.0:
            raise ODContractError("outlier_threshold must be positive")
        object.__setattr__(self, "outlier_threshold", threshold)
        tolerance = _finite(self.convergence_tolerance, "EstimationStage.convergence_tolerance")
        if tolerance <= 0.0:
            raise ODContractError("convergence_tolerance must be positive")
        object.__setattr__(self, "convergence_tolerance", tolerance)
        if isinstance(self.max_iterations, bool) or not isinstance(self.max_iterations, int) \
                or self.max_iterations < 1:
            raise ODContractError(f"max_iterations must be a positive int, got {self.max_iterations!r}")
        if spec.requires_process_noise:
            if self.process_noise_accel_m_s2 is None:
                raise ODContractError(f"{self.kind} requires process_noise_accel_m_s2")
            value = _finite(self.process_noise_accel_m_s2, "process_noise_accel_m_s2")
            if value <= 0.0:
                raise ODContractError("process_noise_accel_m_s2 must be positive")
            object.__setattr__(self, "process_noise_accel_m_s2", value)
        elif self.process_noise_accel_m_s2 is not None:
            raise ODContractError(f"{self.kind} takes no process noise; process_noise_accel_m_s2 "
                                  "must be None")
        if len(self.initial_state) != 6:
            raise ODContractError(f"initial_state must have 6 components, got {len(self.initial_state)}")
        object.__setattr__(self, "initial_state",
                           tuple(_finite(c, f"initial_state[{i}]") for i, c in enumerate(self.initial_state)))
        if self.initial_covariance:
            object.__setattr__(self, "initial_covariance",
                               validate_covariance(self.initial_covariance, 6, "initial_covariance"))

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": self.kind,
                "stage_id": self.stage_id, "frame": self.frame, "timescale": self.timescale,
                "start_s": self.start_s, "end_s": self.end_s,
                "measurement_kinds": list(self.measurement_kinds),
                "biases": [b.to_dict() for b in self.biases],
                "outlier_threshold": self.outlier_threshold,
                "convergence_tolerance": self.convergence_tolerance,
                "max_iterations": self.max_iterations,
                "process_noise_accel_m_s2": self.process_noise_accel_m_s2,
                "initial_state": list(self.initial_state),
                "initial_covariance": list(self.initial_covariance)}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "EstimationStage":
        validate_document(doc, where=f"estimation stage {doc.get('stage_id', '?')}")
        return cls(stage_id=str(doc["stage_id"]), kind=str(doc["kind"]),
                   frame=str(doc.get("frame", "GCRS")),
                   timescale=str(doc.get("timescale", "TDB")),
                   start_s=doc["start_s"], end_s=doc["end_s"],
                   measurement_kinds=tuple(doc.get("measurement_kinds", ("range_m", "range_rate_m_s"))),
                   biases=tuple(BiasModel.from_dict(b) for b in doc.get("biases", ())),
                   outlier_threshold=doc.get("outlier_threshold", 3.0),
                   convergence_tolerance=doc.get("convergence_tolerance", 1e-9),
                   max_iterations=doc.get("max_iterations", 50),
                   process_noise_accel_m_s2=doc.get("process_noise_accel_m_s2"),
                   initial_state=tuple(doc.get("initial_state", (0.0,) * 6)),
                   initial_covariance=tuple(doc.get("initial_covariance", ())))


@dataclass(frozen=True)
class Observation:
    """One measurement of the target, taken from a station at
    ``station_position_m`` / ``station_velocity_m_s`` (both in ``frame``).
    ``sigma`` is the declared 1-sigma noise in the measurement's unit.
    ``frame`` is the frame of the state and station vectors; an observation
    of an ``inertial_state`` measurement must be stated in an inertial
    frame (the stage enforces equality with its own frame at fit time)."""

    observation_id: str
    measurement_kind: str
    t_s: float
    value: float
    sigma: float
    frame: str = "GCRS"
    station_position_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    station_velocity_m_s: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self):
        _nonempty(self.observation_id, "Observation.observation_id")
        mtype = MEASUREMENT_TYPES.get(self.measurement_kind)
        if mtype is None:
            raise ODContractError(f"measurement kind {self.measurement_kind!r} not in {MEASUREMENT_KINDS}")
        if self.frame not in MISSION_FRAMES:
            raise ODContractError(f"observation frame {self.frame!r} not in {MISSION_FRAMES}")
        if mtype.frame_requirement == "inertial_state" and self.frame not in INERTIAL_FRAMES:
            raise ODContractError(
                f"{self.measurement_kind} is an inertial_state measurement; frame "
                f"{self.frame!r} is rotating, use one of {INERTIAL_FRAMES}")
        object.__setattr__(self, "t_s", _finite(self.t_s, "Observation.t_s"))
        object.__setattr__(self, "value", _finite(self.value, "Observation.value"))
        sigma = _finite(self.sigma, "Observation.sigma")
        if sigma <= 0.0:
            raise ODContractError(
                f"observation {self.observation_id}: sigma must be positive, got {sigma}")
        object.__setattr__(self, "sigma", sigma)
        object.__setattr__(self, "station_position_m",
                           _vec3(self.station_position_m, "Observation.station_position_m"))
        object.__setattr__(self, "station_velocity_m_s",
                           _vec3(self.station_velocity_m_s, "Observation.station_velocity_m_s"))

    @property
    def unit(self) -> str:
        return MEASUREMENT_TYPES[self.measurement_kind].unit

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "observation",
                "observation_id": self.observation_id, "measurement_kind": self.measurement_kind,
                "t_s": self.t_s, "value": self.value, "sigma": self.sigma, "frame": self.frame,
                "station_position_m": list(self.station_position_m),
                "station_velocity_m_s": list(self.station_velocity_m_s)}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "Observation":
        validate_document(doc, where=f"observation {doc.get('observation_id', '?')}")
        return cls(observation_id=str(doc["observation_id"]),
                   measurement_kind=str(doc["measurement_kind"]), t_s=doc["t_s"],
                   value=doc["value"], sigma=doc["sigma"],
                   frame=str(doc.get("frame", "GCRS")),
                   station_position_m=tuple(doc.get("station_position_m", (0.0, 0.0, 0.0))),
                   station_velocity_m_s=tuple(doc.get("station_velocity_m_s", (0.0, 0.0, 0.0))))


def validate_covariance(flat, dim: int, where: str) -> tuple[float, ...]:
    """Validate a row-major ``dim`` x ``dim`` covariance: finite, symmetric
    and positive definite (Cholesky). A singular or indefinite matrix is a
    claim of impossible knowledge and fails closed."""
    try:
        values = tuple(float(v) for v in flat)
    except (TypeError, ValueError) as exc:
        raise ODContractError(f"{where}: expected {dim * dim} numbers, got {flat!r}") from exc
    if len(values) != dim * dim:
        raise ODContractError(f"{where}: expected {dim * dim} entries for a {dim}x{dim} "
                              f"covariance, got {len(values)}")
    for i, v in enumerate(values):
        if not math.isfinite(v):
            raise ODContractError(f"{where}[{i}] is not finite: {v!r}")
    for i in range(dim):
        for j in range(i + 1, dim):
            if abs(values[i * dim + j] - values[j * dim + i]) > 1e-9 * max(1.0, abs(values[i * dim + j])):
                raise ODContractError(f"{where}: not symmetric at ({i}, {j})")
    # Cholesky: a positive-definite matrix admits a real L with A = L L^T.
    lower = [[0.0] * dim for _ in range(dim)]
    for i in range(dim):
        for j in range(i + 1):
            s = values[i * dim + j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            if i == j:
                if s <= 0.0:
                    raise ODContractError(f"{where}: not positive definite (non-positive "
                                          f"diagonal pivot at {i})")
                lower[i][j] = math.sqrt(s)
            else:
                lower[i][j] = s / lower[j][j]
    return values


def covariance_sigmas(flat, dim: int = 6, where: str = "covariance") -> tuple[float, ...]:
    """The 1-sigma of each component from a validated covariance's diagonal."""
    values = validate_covariance(flat, dim, where)
    return tuple(math.sqrt(values[i * dim + i]) for i in range(dim))


@dataclass(frozen=True)
class Residual:
    """Observed minus predicted for one observation. ``residual``,
    ``normalized_residual`` and ``outlier`` are derived, not stored, so a
    serialized residual cannot disagree with its own observed/predicted."""

    observation_id: str
    measurement_kind: str
    observed: float
    predicted: float
    sigma: float
    threshold: float = 3.0

    def __post_init__(self):
        _nonempty(self.observation_id, "Residual.observation_id")
        if self.measurement_kind not in MEASUREMENT_TYPES:
            raise ODContractError(f"residual measurement kind {self.measurement_kind!r} "
                                  f"not in {MEASUREMENT_KINDS}")
        for name in ("observed", "predicted"):
            object.__setattr__(self, name, _finite(getattr(self, name), f"Residual.{name}"))
        sigma = _finite(self.sigma, "Residual.sigma")
        if sigma <= 0.0:
            raise ODContractError("Residual.sigma must be positive")
        object.__setattr__(self, "sigma", sigma)
        threshold = _finite(self.threshold, "Residual.threshold")
        if threshold <= 0.0:
            raise ODContractError("Residual.threshold must be positive")
        object.__setattr__(self, "threshold", threshold)

    @property
    def residual(self) -> float:
        return self.observed - self.predicted

    @property
    def normalized_residual(self) -> float:
        return self.residual / self.sigma

    @property
    def outlier(self) -> bool:
        return abs(self.normalized_residual) > self.threshold

    @property
    def unit(self) -> str:
        return MEASUREMENT_TYPES[self.measurement_kind].unit

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "residual",
                "observation_id": self.observation_id, "measurement_kind": self.measurement_kind,
                "observed": self.observed, "predicted": self.predicted, "sigma": self.sigma,
                "threshold": self.threshold,
                "residual": self.residual, "normalized_residual": self.normalized_residual,
                "outlier": self.outlier}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "Residual":
        validate_document(doc, where=f"residual {doc.get('observation_id', '?')}")
        if doc.get("residual") is not None and abs(float(doc["residual"])
                                                  - (float(doc["observed"]) - float(doc["predicted"]))) > 1e-9:
            raise ODContractError(
                f"residual {doc['observation_id']}: stored residual disagrees with observed - predicted")
        return cls(observation_id=str(doc["observation_id"]),
                   measurement_kind=str(doc["measurement_kind"]),
                   observed=doc["observed"], predicted=doc["predicted"], sigma=doc["sigma"],
                   threshold=doc.get("threshold", 3.0))


@dataclass(frozen=True)
class EstimationArtifact:
    """A stage plus its estimated state, covariance and residuals.

    ``chi_square`` must equal the sum of squared normalized residuals
    (re-checked on construction and on ``from_dict``); ``not_modelled``
    must disclose every entry of :data:`NOT_MODELLED`.
    """

    stage: EstimationStage
    state: tuple[float, ...]
    covariance: tuple[float, ...]
    residuals: tuple[Residual, ...] = ()
    chi_square: float = 0.0
    n_iterations: int = 0
    converged: bool = False
    not_modelled: tuple[str, ...] = NOT_MODELLED
    provenance: str = ""

    def __post_init__(self):
        if not isinstance(self.stage, EstimationStage):
            raise ODContractError("EstimationArtifact.stage must be an EstimationStage")
        if len(self.state) != 6:
            raise ODContractError(f"artifact state must have 6 components, got {len(self.state)}")
        object.__setattr__(self, "state",
                           tuple(_finite(c, f"artifact state[{i}]") for i, c in enumerate(self.state)))
        object.__setattr__(self, "covariance", validate_covariance(self.covariance, 6, "artifact covariance"))
        residuals = tuple(self.residuals)
        for r in residuals:
            if not isinstance(r, Residual):
                raise ODContractError("artifact residuals must be Residual instances")
            if r.measurement_kind not in self.stage.measurement_kinds:
                raise ODContractError(
                    f"residual {r.observation_id}: kind {r.measurement_kind!r} not in stage "
                    f"{self.stage.stage_id}'s measurement kinds")
        object.__setattr__(self, "residuals", residuals)
        chi = _finite(self.chi_square, "EstimationArtifact.chi_square")
        if chi < 0.0:
            raise ODContractError("chi_square must be >= 0")
        derived = sum(r.normalized_residual ** 2 for r in residuals)
        if abs(chi - derived) > 1e-6 * max(1.0, derived):
            raise ODContractError(
                f"artifact chi_square {chi} != sum of squared normalized residuals {derived}")
        object.__setattr__(self, "chi_square", chi)
        if isinstance(self.n_iterations, bool) or not isinstance(self.n_iterations, int) \
                or self.n_iterations < 0:
            raise ODContractError(f"n_iterations must be a non-negative int, got {self.n_iterations!r}")
        if not isinstance(self.converged, bool):
            raise ODContractError("converged must be a bool")
        missing = [x for x in NOT_MODELLED if x not in self.not_modelled]
        if missing:
            raise ODContractError(f"artifact not_modelled omits {missing}")
        object.__setattr__(self, "not_modelled", tuple(str(x) for x in self.not_modelled))

    @property
    def sigmas(self) -> tuple[float, ...]:
        """1-sigma per state component, in :data:`STATE_COMPONENTS` order."""
        return covariance_sigmas(self.covariance, 6, "artifact covariance")

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "kind": "estimation-artifact",
                "stage": self.stage.to_dict(), "state": list(self.state),
                "covariance": list(self.covariance),
                "residuals": [r.to_dict() for r in self.residuals],
                "chi_square": self.chi_square, "n_iterations": self.n_iterations,
                "converged": self.converged, "not_modelled": list(self.not_modelled),
                "provenance": self.provenance}

    @classmethod
    def from_dict(cls, doc: Mapping) -> "EstimationArtifact":
        validate_document(doc, where="estimation artifact")
        if doc.get("kind") != "estimation-artifact":
            raise ODContractError(f"artifact document kind {doc.get('kind')!r} != 'estimation-artifact'")
        return cls(stage=EstimationStage.from_dict(dict(doc["stage"])),
                   state=tuple(doc["state"]), covariance=tuple(doc["covariance"]),
                   residuals=tuple(Residual.from_dict(r) for r in doc.get("residuals", ())),
                   chi_square=doc["chi_square"], n_iterations=doc.get("n_iterations", 0),
                   converged=bool(doc.get("converged", False)),
                   not_modelled=tuple(doc.get("not_modelled", NOT_MODELLED)),
                   provenance=str(doc.get("provenance", "")))


@lru_cache(maxsize=None)
def _schema() -> dict:
    traversable = resources.files("orbitopt").joinpath("schemas", SCHEMA_FILE)
    try:
        return json.loads(traversable.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ODContractError(f"No packaged schema file orbitopt/schemas/{SCHEMA_FILE}") from exc


def validate_document(doc: Mapping, *, where: str = "OD document") -> None:
    """Validate a stage / observation / residual / artifact document against
    the packaged schema. Cross-field rules the schema cannot express are
    enforced by the dataclass constructors, which every ``from_dict`` calls."""
    import jsonschema

    try:
        jsonschema.validate(instance=dict(doc), schema=_schema())
    except jsonschema.ValidationError as exc:
        raise ODContractError(f"{where} violates {SCHEMA_FILE}: {exc.message}") from exc


def _finite(value, where: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise ODContractError(f"{where}: {value!r} is not a number") from exc
    if not math.isfinite(out):
        raise ODContractError(f"{where}: {value!r} is not finite")
    return out


def _vec3(value, where: str) -> tuple[float, float, float]:
    if isinstance(value, (str, bytes)):
        raise ODContractError(f"{where}: expected a 3-vector, got {value!r}")
    try:
        parts = tuple(value)
    except TypeError as exc:
        raise ODContractError(f"{where}: expected a 3-vector, got {value!r}") from exc
    if len(parts) != 3:
        raise ODContractError(f"{where}: expected 3 components, got {len(parts)}")
    return tuple(_finite(c, f"{where}[{i}]") for i, c in enumerate(parts))


def _nonempty(value, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ODContractError(f"{where} must be a non-blank string, got {value!r}")
    return value
