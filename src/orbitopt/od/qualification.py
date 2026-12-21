"""Qualify batch estimates on held-out observations (E24-02).

E24-01 built the batch fitter; this module verifies it instead of trusting
it. Each preregistered case fixes -- before any result exists -- a truth
state, station geometry, measurement sigmas, an initial-guess offset, a
held-out station, a noise seed and a trial count. Every trial draws fresh
Gaussian noise with ``random.Random(seed)`` (stdlib only, deterministic),
fits only the non-held-out observations with
:func:`~orbitopt.od.estimation.estimate_batch`, and then scores the fit
against things it never saw:

* truth error -- per-component error and position/velocity norms against
  the known truth;
* held-out residuals -- :func:`~orbitopt.od.estimation.compute_residuals`
  on the held-out station, pooled chi-square, RMS normalized residual and
  outlier rate;
* covariance coverage -- the fraction of trials whose truth lies inside
  the artifact's 3-sigma per-component intervals and inside the joint
  99% chi-square ellipsoid (``mahalanobis_sq <= 16.812`` for 6 dof), plus
  the mean Mahalanobis distance, nominally 6.

A case qualifies only if every preregistered gate in
:class:`QualificationGates` passes; gates are anchored to nominal
statistics (3-sigma coverage 0.997, joint 99% coverage 0.99, held-out
RMS nominally 1.0 inflated by estimate error), not tuned to a run.

Scope limit, disclosed rather than hidden: :class:`EstimationArtifact`
carries no fitted bias values, so qualification accepts only fixed
(``estimable=False``) biases, which :func:`compute_residuals` applies at
their declared values. Estimable-bias qualification needs a bias posterior
the artifact does not yet expose. Like every E24-01 artifact, qualified
runs remain single-state batch fits: ``dynamics_model`` stays not
modelled.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace

from .contracts import (MEASUREMENT_TYPES, ODContractError, BiasModel,
                        EstimationArtifact, EstimationStage, Observation,
                        validate_covariance)
from .estimation import compute_residuals, estimate_batch, predict

QUALIFICATION_VERSION = "od-qualification-1.0"

#: 99% quantile of the chi-square distribution with 6 degrees of freedom:
#: the joint ellipsoid ``(x - truth)^T C^-1 (x - truth) <= 16.812``.
CHI2_6_99 = 16.812
COVERAGE_K = 3.0


@dataclass(frozen=True)
class QualificationGates:
    """Preregistered pass thresholds for :func:`qualify_case`.

    Defaults are nominal-statistics anchors: per-component and joint
    coverage gates sit below their nominal 0.997 / 0.99 so a small trial
    count does not flunk a correct covariance on sampling noise, while
    still failing a covariance that is materially overconfident. The
    mean Mahalanobis distance is nominally the state dimension (6).
    Held-out RMS / outlier gates allow for estimate error inflating
    residuals the fit never saw.
    """

    all_converged: bool = True
    per_component_coverage_min: float = 0.90
    joint_coverage_min: float = 0.90
    mean_mahalanobis_sq_max: float = 10.0
    held_out_rms_max: float = 1.75
    held_out_outlier_rate_max: float = 0.10

    def __post_init__(self):
        for name in ("per_component_coverage_min", "joint_coverage_min",
                     "held_out_outlier_rate_max"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) \
                    or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ODContractError(f"QualificationGates.{name} must be a fraction in [0, 1], "
                                      f"got {value!r}")
        for name in ("mean_mahalanobis_sq_max", "held_out_rms_max"):
            value = getattr(self, name)
            if not isinstance(value, (int, float)) or isinstance(value, bool) \
                    or not math.isfinite(value) or value <= 0.0:
                raise ODContractError(f"QualificationGates.{name} must be positive, got {value!r}")

    def to_dict(self) -> dict:
        return {"all_converged": self.all_converged,
                "per_component_coverage_min": self.per_component_coverage_min,
                "joint_coverage_min": self.joint_coverage_min,
                "mean_mahalanobis_sq_max": self.mean_mahalanobis_sq_max,
                "held_out_rms_max": self.held_out_rms_max,
                "held_out_outlier_rate_max": self.held_out_outlier_rate_max}


DEFAULT_GATES = QualificationGates()


@dataclass(frozen=True)
class QualificationCase:
    """One preregistered qualification case: everything fixed before a run.

    ``sigmas`` is a tuple of ``(measurement_kind, sigma)`` pairs in
    generation order. ``stations`` are 3-vectors; the station at
    ``held_out_station_index`` contributes only held-out observations,
    so the fit must generalize to geometry it never saw. ``biases`` may
    only be fixed (non-estimable) -- see the module docstring.
    """

    case_id: str
    truth: tuple[float, ...]
    sigmas: tuple[tuple[str, float], ...]
    stations: tuple[tuple[float, float, float], ...]
    initial_offset: tuple[float, ...]
    held_out_station_index: int = 1
    biases: tuple[BiasModel, ...] = ()
    seed: int = 2402
    n_trials: int = 24
    dt_s: float = 60.0

    def __post_init__(self):
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ODContractError("QualificationCase.case_id must be a non-blank string")
        for name, vec in (("truth", self.truth), ("initial_offset", self.initial_offset)):
            if len(vec) != 6 or any(not math.isfinite(float(c)) for c in vec):
                raise ODContractError(f"QualificationCase.{name} must be 6 finite numbers, got {vec!r}")
            object.__setattr__(self, name, tuple(float(c) for c in vec))
        if not self.sigmas:
            raise ODContractError(f"case {self.case_id}: no measurement sigmas declared")
        seen = []
        for kind, sigma in self.sigmas:
            if kind not in MEASUREMENT_TYPES:
                raise ODContractError(f"case {self.case_id}: unknown measurement kind {kind!r}")
            if not math.isfinite(float(sigma)) or sigma <= 0.0:
                raise ODContractError(f"case {self.case_id}: sigma for {kind!r} must be positive")
            seen.append((kind, float(sigma)))
        if len({k for k, _ in seen}) != len(seen):
            raise ODContractError(f"case {self.case_id}: duplicate measurement kinds")
        object.__setattr__(self, "sigmas", tuple(seen))
        if len(self.stations) < 2:
            raise ODContractError(f"case {self.case_id}: need at least two stations "
                                  "(one to fit, one to hold out)")
        object.__setattr__(self, "stations",
                           tuple(tuple(float(c) for c in st) for st in self.stations))
        if any(len(st) != 3 for st in self.stations):
            raise ODContractError(f"case {self.case_id}: stations must be 3-vectors")
        if not 0 <= self.held_out_station_index < len(self.stations):
            raise ODContractError(f"case {self.case_id}: held_out_station_index "
                                  f"{self.held_out_station_index} out of range for "
                                  f"{len(self.stations)} stations")
        for bias in self.biases:
            if not isinstance(bias, BiasModel):
                raise ODContractError(f"case {self.case_id}: biases must be BiasModel, got {bias!r}")
            if bias.estimable:
                raise ODContractError(
                    f"case {self.case_id}: bias {bias.parameter_id!r} is estimable; "
                    "qualification needs fixed biases because artifacts carry no fitted bias values")
            if bias.measurement_kind not in {k for k, _ in seen}:
                raise ODContractError(f"case {self.case_id}: bias {bias.parameter_id!r} is for "
                                      f"{bias.measurement_kind!r}, which the case does not measure")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ODContractError(f"case {self.case_id}: seed must be an int, got {self.seed!r}")
        if not isinstance(self.n_trials, int) or isinstance(self.n_trials, bool) \
                or self.n_trials < 1:
            raise ODContractError(f"case {self.case_id}: n_trials must be a positive int, "
                                  f"got {self.n_trials!r}")
        if not math.isfinite(self.dt_s) or self.dt_s <= 0.0:
            raise ODContractError(f"case {self.case_id}: dt_s must be positive, got {self.dt_s!r}")

    @property
    def measurement_kinds(self) -> tuple[str, ...]:
        return tuple(kind for kind, _ in self.sigmas)

    def build_stage(self) -> EstimationStage:
        """The batch stage every trial of this case fits."""
        return EstimationStage(
            stage_id=self.case_id, kind="batch_least_squares", start_s=0.0,
            end_s=self.dt_s * (len(self.stations) - 1),
            measurement_kinds=self.measurement_kinds, biases=self.biases,
            outlier_threshold=3.0,
            initial_state=tuple(t + o for t, o in zip(self.truth, self.initial_offset)))


def _apply_fixed_biases(kind: str, value: float, biases) -> float:
    for bias in biases:
        if bias.measurement_kind != kind:
            continue
        if bias.kind == "scale_factor":
            value *= 1.0 + bias.initial_value
        else:  # constant, random_walk (fixed), clock_offset: additive
            value += bias.initial_value
    return value


def generate_split(case: QualificationCase, rng: random.Random) -> tuple[tuple[Observation, ...],
                                                                          tuple[Observation, ...]]:
    """One noisy realization split into (fit, held-out) observations.

    Noise is ``rng.gauss(0, sigma)`` per observation, drawn station-major
    in ``case.sigmas`` order, so a given seed reproduces a trial exactly.
    """
    if not isinstance(case, QualificationCase):
        raise ODContractError(f"generate_split needs a QualificationCase, got {case!r}")
    fit, held = [], []
    for i, station in enumerate(case.stations):
        for kind, sigma in case.sigmas:
            value = _apply_fixed_biases(
                kind, predict(kind, case.truth, station_position_m=station), case.biases)
            obs = Observation(observation_id=f"{case.case_id}-{i}-{kind}",
                              measurement_kind=kind, t_s=case.dt_s * i,
                              value=value + rng.gauss(0.0, sigma), sigma=sigma,
                              station_position_m=station)
            (held if i == case.held_out_station_index else fit).append(obs)
    return tuple(fit), tuple(held)


def mahalanobis_sq(state, truth, covariance) -> float:
    """``(state - truth)^T C^-1 (state - truth)`` via a Cholesky solve."""
    values = validate_covariance(covariance, 6, "covariance")
    if len(state) != 6 or len(truth) != 6:
        raise ODContractError(f"mahalanobis_sq needs 6-component state and truth, "
                              f"got {len(state)} and {len(truth)}")
    diff = [float(s) - float(t) for s, t in zip(state, truth)]
    lower = [[0.0] * 6 for _ in range(6)]
    for i in range(6):
        for j in range(i + 1):
            s = values[i * 6 + j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = math.sqrt(s) if i == j else s / lower[j][j]
    y = [0.0] * 6
    for i in range(6):
        y[i] = (diff[i] - sum(lower[i][k] * y[k] for k in range(i))) / lower[i][i]
    return sum(v * v for v in y)


@dataclass(frozen=True)
class TrialQualification:
    """One fit scored against truth and its held-out observations."""

    trial_index: int
    converged: bool
    state_error: tuple[float, ...]
    position_error_m: float
    velocity_error_m_s: float
    sigmas: tuple[float, ...]
    within_k_sigma: tuple[bool, ...]
    mahalanobis_sq: float
    held_out_chi_square: float
    held_out_n: int
    held_out_rms: float
    held_out_outlier_rate: float
    held_out_by_kind: tuple[tuple[str, int, float], ...]  # (kind, n, rms normalized)

    @property
    def in_joint_ellipsoid(self) -> bool:
        return self.mahalanobis_sq <= CHI2_6_99

    def to_dict(self) -> dict:
        return {"trial_index": self.trial_index, "converged": self.converged,
                "state_error": list(self.state_error),
                "position_error_m": self.position_error_m,
                "velocity_error_m_s": self.velocity_error_m_s,
                "sigmas": list(self.sigmas),
                "within_k_sigma": list(self.within_k_sigma),
                "mahalanobis_sq": self.mahalanobis_sq,
                "held_out_chi_square": self.held_out_chi_square,
                "held_out_n": self.held_out_n, "held_out_rms": self.held_out_rms,
                "held_out_outlier_rate": self.held_out_outlier_rate,
                "held_out_by_kind": [{"measurement_kind": k, "n": n, "rms": rms}
                                      for k, n, rms in self.held_out_by_kind]}


def evaluate_estimate(artifact: EstimationArtifact, truth, held_out) -> TrialQualification:
    """Score one artifact against ``truth`` and observations it did not fit.

    ``held_out`` must be non-empty observations in the artifact stage's
    window and kinds; held-out residuals use the stage's fixed biases at
    their declared values (estimable biases are refused -- see module
    docstring). ``trial_index`` is 0 here; :func:`qualify_case` renumbers.
    """
    if not isinstance(artifact, EstimationArtifact):
        raise ODContractError(f"evaluate_estimate needs an EstimationArtifact, got {artifact!r}")
    if len(truth) != 6 or any(not math.isfinite(float(c)) for c in truth):
        raise ODContractError(f"truth must be 6 finite numbers, got {truth!r}")
    held_out = tuple(held_out)
    if not held_out:
        raise ODContractError("evaluate_estimate needs at least one held-out observation")
    if any(b.estimable for b in artifact.stage.biases):
        raise ODContractError(
            "evaluate_estimate refuses estimable biases: artifacts carry no fitted bias values, "
            "so held-out residuals would use the initial values instead of the fitted ones")
    fit_ids = {r.observation_id for r in artifact.residuals}
    held_ids = [obs.observation_id for obs in held_out if isinstance(obs, Observation)]
    if fit_ids.intersection(held_ids):
        raise ODContractError("held-out observations overlap the fit")
    if len(set(held_ids)) != len(held_ids):
        raise ODContractError("duplicate held-out observation IDs")
    residuals = compute_residuals(held_out, artifact.state, stage=artifact.stage,
                                  biases=artifact.stage.biases)
    by_kind: dict[str, list[float]] = {}
    for r in residuals:
        by_kind.setdefault(r.measurement_kind, []).append(r.normalized_residual)
    sigmas = artifact.sigmas
    errors = tuple(float(s) - float(t) for s, t in zip(artifact.state, truth))
    return TrialQualification(
        trial_index=0, converged=artifact.converged, state_error=errors,
        position_error_m=math.sqrt(sum(e * e for e in errors[:3])),
        velocity_error_m_s=math.sqrt(sum(e * e for e in errors[3:])),
        sigmas=sigmas,
        within_k_sigma=tuple(abs(e) <= COVERAGE_K * s for e, s in zip(errors, sigmas)),
        mahalanobis_sq=mahalanobis_sq(artifact.state, truth, artifact.covariance),
        held_out_chi_square=sum(r.normalized_residual ** 2 for r in residuals),
        held_out_n=len(residuals),
        held_out_rms=math.sqrt(sum(r.normalized_residual ** 2 for r in residuals) / len(residuals)),
        held_out_outlier_rate=sum(1 for r in residuals if r.outlier) / len(residuals),
        held_out_by_kind=tuple(
            (kind, len(vals), math.sqrt(sum(v * v for v in vals) / len(vals)))
            for kind, vals in by_kind.items()))


@dataclass(frozen=True)
class QualificationCheck:
    name: str
    passed: bool
    value: float
    threshold: float
    description: str

    def to_dict(self) -> dict:
        return {"name": self.name, "passed": self.passed, "value": self.value,
                "threshold": self.threshold, "description": self.description}


@dataclass(frozen=True)
class CaseQualification:
    case_id: str
    seed: int
    n_trials: int
    gates: QualificationGates
    trials: tuple[TrialQualification, ...] = field(default=())
    position_error_rms_m: float = 0.0
    velocity_error_rms_m_s: float = 0.0
    per_component_coverage: tuple[float, ...] = ()
    joint_coverage: float = 0.0
    mean_mahalanobis_sq: float = 0.0
    held_out_rms: float = 0.0
    held_out_outlier_rate: float = 0.0
    held_out_by_kind: tuple[tuple[str, int, float], ...] = ()
    checks: tuple[QualificationCheck, ...] = ()

    @property
    def qualified(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)

    def to_dict(self) -> dict:
        return {"schema_version": QUALIFICATION_VERSION, "kind": "od-case-qualification",
                "case_id": self.case_id, "seed": self.seed, "n_trials": self.n_trials,
                "gates": self.gates.to_dict(), "qualified": self.qualified,
                "position_error_rms_m": self.position_error_rms_m,
                "velocity_error_rms_m_s": self.velocity_error_rms_m_s,
                "per_component_coverage": list(self.per_component_coverage),
                "joint_coverage": self.joint_coverage,
                "mean_mahalanobis_sq": self.mean_mahalanobis_sq,
                "held_out_rms": self.held_out_rms,
                "held_out_outlier_rate": self.held_out_outlier_rate,
                "held_out_by_kind": [{"measurement_kind": k, "n": n, "rms": rms}
                                      for k, n, rms in self.held_out_by_kind],
                "checks": [c.to_dict() for c in self.checks],
                "trials": [t.to_dict() for t in self.trials]}


def qualify_case(case: QualificationCase, *, seed: int | None = None,
                 n_trials: int | None = None,
                 gates: QualificationGates = DEFAULT_GATES) -> CaseQualification:
    """Fit ``case`` ``n_trials`` times (default: its preregistered count)
    and aggregate truth, held-out and coverage statistics against
    ``gates``. Deterministic for a given seed; a non-converged fit still
    counts (and fails the convergence gate) rather than being dropped."""
    if not isinstance(case, QualificationCase):
        raise ODContractError(f"qualify_case needs a QualificationCase, got {case!r}")
    if not isinstance(gates, QualificationGates):
        raise ODContractError(f"gates must be QualificationGates, got {gates!r}")
    seed = case.seed if seed is None else seed
    n_trials = case.n_trials if n_trials is None else n_trials
    if not isinstance(n_trials, int) or isinstance(n_trials, bool) or n_trials < 1:
        raise ODContractError(f"n_trials must be a positive int, got {n_trials!r}")
    rng = random.Random(seed)
    stage = case.build_stage()
    trials = []
    for index in range(n_trials):
        fit, held = generate_split(case, rng)
        artifact = estimate_batch(stage, fit, provenance=f"qualification:{case.case_id}")
        trials.append(replace(evaluate_estimate(artifact, case.truth, held),
                              trial_index=index))
    n = len(trials)
    held_out_n = sum(t.held_out_n for t in trials)
    held_out_chi2 = sum(t.held_out_chi_square for t in trials)
    # Per-kind RMS pooled over trials: sum chi-square contributions (rms^2 * n)
    # per kind, then divide by the pooled count for that kind.
    pooled_by_kind = []
    for kind in case.measurement_kinds:
        sq = sum(rms ** 2 * count for trial in trials
                 for k, count, rms in trial.held_out_by_kind if k == kind)
        count = sum(c for trial in trials for k, c, _ in trial.held_out_by_kind if k == kind)
        if count:
            pooled_by_kind.append((kind, count, math.sqrt(sq / count)))
    checks = (
        QualificationCheck("all_converged", all(t.converged for t in trials),
                           float(sum(t.converged for t in trials)), float(n),
                           "every trial's batch fit converged"),
        QualificationCheck("per_component_coverage",
                           all(c >= gates.per_component_coverage_min
                               for c in (sum(1 for t in trials if t.within_k_sigma[i]) / n
                                         for i in range(6))),
                           min(sum(1 for t in trials if t.within_k_sigma[i]) / n
                               for i in range(6)),
                           gates.per_component_coverage_min,
                           f"worst component's {COVERAGE_K:g}-sigma coverage"),
        QualificationCheck("joint_coverage",
                           sum(1 for t in trials if t.in_joint_ellipsoid) / n
                           >= gates.joint_coverage_min,
                           sum(1 for t in trials if t.in_joint_ellipsoid) / n,
                           gates.joint_coverage_min,
                           f"fraction inside the {CHI2_6_99:g} chi-square (6 dof) ellipsoid"),
        QualificationCheck("mean_mahalanobis_sq",
                           sum(t.mahalanobis_sq for t in trials) / n <= gates.mean_mahalanobis_sq_max,
                           sum(t.mahalanobis_sq for t in trials) / n,
                           gates.mean_mahalanobis_sq_max,
                           "mean Mahalanobis distance squared (nominally 6)"),
        QualificationCheck("held_out_rms",
                           math.sqrt(held_out_chi2 / held_out_n) <= gates.held_out_rms_max,
                           math.sqrt(held_out_chi2 / held_out_n), gates.held_out_rms_max,
                           "pooled RMS normalized held-out residual (nominally ~1)"),
        QualificationCheck("held_out_outlier_rate",
                           sum(t.held_out_outlier_rate * t.held_out_n for t in trials) / held_out_n
                           <= gates.held_out_outlier_rate_max,
                           sum(t.held_out_outlier_rate * t.held_out_n for t in trials) / held_out_n,
                           gates.held_out_outlier_rate_max,
                           "fraction of held-out residuals beyond the stage outlier threshold"),
    )
    return CaseQualification(
        case_id=case.case_id, seed=seed, n_trials=n, gates=gates, trials=tuple(trials),
        position_error_rms_m=math.sqrt(sum(t.position_error_m ** 2 for t in trials) / n),
        velocity_error_rms_m_s=math.sqrt(sum(t.velocity_error_m_s ** 2 for t in trials) / n),
        per_component_coverage=tuple(sum(1 for t in trials if t.within_k_sigma[i]) / n
                                     for i in range(6)),
        joint_coverage=sum(1 for t in trials if t.in_joint_ellipsoid) / n,
        mean_mahalanobis_sq=sum(t.mahalanobis_sq for t in trials) / n,
        held_out_rms=math.sqrt(held_out_chi2 / held_out_n),
        held_out_outlier_rate=sum(t.held_out_outlier_rate * t.held_out_n for t in trials) / held_out_n,
        held_out_by_kind=tuple(pooled_by_kind), checks=checks)


#: Preregistered station geometry: a 2,000 km baseline about the origin.
#: A 1 km baseline (the E24-01 reference) leaves velocity nearly
#: unobservable from range rates alone; 2,000 km spreads the lines of
#: sight enough that holding out one station still leaves a determined fit.
_STATIONS = ((0.0, 0.0, 0.0), (-2000000.0, 0.0, 0.0),
             (0.0, 2000000.0, 0.0), (0.0, 0.0, 2000000.0))


def preregistered_cases() -> tuple[QualificationCase, ...]:
    """The E24-02 qualification suite, fixed before any run.

    Three geometries / measurement mixes, all single-state batch fits
    with a fixed initial-guess offset and station 1 held out:

    * ``range-angle`` -- range, range rate, azimuth, elevation;
    * ``position-range-rate`` -- direct position components plus range
      rates from three station offsets;
    * ``pseudorange-angle-fixed-clock`` -- pseudorange with a fixed
      +25 m clock bias plus range rate and angles.
    """
    return (
        QualificationCase(
            case_id="range-angle", truth=(7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0),
            sigmas=(("range_m", 10.0), ("range_rate_m_s", 0.01),
                    ("azimuth_rad", 1e-5), ("elevation_rad", 1e-5)),
            stations=_STATIONS, initial_offset=(50.0, -30.0, 20.0, 2.0, -1.0, 0.5),
            seed=2402),
        QualificationCase(
            case_id="position-range-rate", truth=(6.5e6, 8.0e5, -4.0e5, -500.0, 7200.0, 300.0),
            sigmas=(("position_x_m", 5.0), ("position_y_m", 5.0),
                    ("position_z_m", 5.0), ("range_rate_m_s", 0.01)),
            stations=_STATIONS, initial_offset=(40.0, 20.0, -10.0, 1.0, -1.0, 0.5),
            seed=2403),
        QualificationCase(
            case_id="pseudorange-angle-fixed-clock",
            truth=(-5.0e6, 3.0e6, 2.0e6, 6000.0, -4000.0, 2000.0),
            sigmas=(("pseudorange_m", 10.0), ("range_rate_m_s", 0.01),
                    ("azimuth_rad", 1e-5), ("elevation_rad", 1e-5)),
            stations=_STATIONS, initial_offset=(50.0, -30.0, 20.0, 2.0, -1.0, 0.5),
            biases=(BiasModel("clock", "clock_offset", "pseudorange_m",
                              initial_value=25.0, estimable=False),),
            seed=2404),
    )


def qualify_all(cases: tuple[QualificationCase, ...] | None = None,
                **kwargs) -> tuple[CaseQualification, ...]:
    """Qualify every case in ``cases`` (default: the preregistered suite)."""
    return tuple(qualify_case(case, **kwargs) for case in (cases or preregistered_cases()))


def qualification_report(results) -> dict:
    """JSON-safe report over :func:`qualify_all` results."""
    results = tuple(results)
    return {"schema_version": QUALIFICATION_VERSION, "kind": "od-qualification-report",
            "qualified": bool(results) and all(r.qualified for r in results),
            "cases": [r.to_dict() for r in results]}


__all__ = ["CHI2_6_99", "COVERAGE_K", "DEFAULT_GATES", "QUALIFICATION_VERSION",
           "CaseQualification", "QualificationCase", "QualificationCheck",
           "QualificationGates", "TrialQualification", "evaluate_estimate",
           "generate_split", "mahalanobis_sq", "preregistered_cases", "qualify_all",
           "qualify_case", "qualification_report"]
