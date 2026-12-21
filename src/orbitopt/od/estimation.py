"""Measurement prediction, residuals and the batch least-squares fit (E24-01).

Pure-Python, stdlib only, like the contract layer: the geometry is the
analytic line-of-sight / spherical model the registry declares, and the
fit is weighted Gauss-Newton over the six Cartesian state components plus
any estimable biases. No dynamics are propagated -- a batch fit assumes
one state for the whole stage window, which is why every artifact
discloses ``dynamics_model`` as not modelled. Filters and the smoother
are registered stage kinds; their solvers land in later E24 tasks and
:meth:`estimate_batch` refuses them by name rather than approximating
them.
"""
from __future__ import annotations

import math

from .contracts import (BIAS_KINDS, MEASUREMENT_TYPES, NOT_MODELLED, ODContractError,
                        EstimationArtifact, EstimationStage, Observation, Residual,
                        validate_covariance)

_STATE_DIM = 6
_POSITION_INDEX = {"position_x_m": 0, "position_y_m": 1, "position_z_m": 2}
_VELOCITY_INDEX = {"velocity_x_m_s": 0, "velocity_y_m_s": 1, "velocity_z_m_s": 2}


def _rel(state, station_position_m, station_velocity_m_s):
    pos = tuple(state[i] - station_position_m[i] for i in range(3))
    vel = tuple(state[3 + i] - station_velocity_m_s[i] for i in range(3))
    return pos, vel


def _range(pos) -> float:
    r = math.sqrt(sum(c * c for c in pos))
    if r <= 0.0:
        raise ODContractError("zero range -- a coincident state and station have no line of sight")
    return r


def _los(pos) -> tuple[float, float, float]:
    r = _range(pos)
    return tuple(c / r for c in pos)


def predict(measurement_kind: str, state, station_position_m=(0.0, 0.0, 0.0),
            station_velocity_m_s=(0.0, 0.0, 0.0)) -> float:
    """The noise-free, bias-free prediction of one measurement kind from a
    six-component state (position, then velocity, in the state frame).
    Pseudorange predicts as range: the clock bias is a stage parameter,
    applied by :func:`compute_residuals` / the fitter, never hidden here."""
    if measurement_kind not in MEASUREMENT_TYPES:
        raise ODContractError(f"measurement kind {measurement_kind!r} not in {tuple(MEASUREMENT_TYPES)}")
    if len(state) != _STATE_DIM:
        raise ODContractError(f"state must have 6 components, got {len(state)}")
    pos, vel = _rel(state, station_position_m, station_velocity_m_s)
    if measurement_kind in ("range_m", "pseudorange_m"):
        return _range(pos)
    if measurement_kind == "range_rate_m_s":
        return sum(u * v for u, v in zip(_los(pos), vel))
    if measurement_kind == "azimuth_rad":
        d_xy = math.hypot(pos[0], pos[1])
        if d_xy <= 1e-12 * max(_range(pos), 1.0):
            raise ODContractError("azimuth is undefined for a line of sight along the frame Z axis")
        return math.atan2(pos[1], pos[0])
    if measurement_kind == "elevation_rad":
        return math.atan2(pos[2], math.hypot(pos[0], pos[1]))
    if measurement_kind in _POSITION_INDEX:
        return state[_POSITION_INDEX[measurement_kind]]
    return state[3 + _VELOCITY_INDEX[measurement_kind]]


def jacobian(measurement_kind: str, state, station_position_m=(0.0, 0.0, 0.0),
             station_velocity_m_s=(0.0, 0.0, 0.0)) -> tuple[float, ...]:
    """Derivative of :func:`predict` w.r.t. the six state components."""
    if measurement_kind not in MEASUREMENT_TYPES:
        raise ODContractError(f"measurement kind {measurement_kind!r} not in {tuple(MEASUREMENT_TYPES)}")
    pos, vel = _rel(state, station_position_m, station_velocity_m_s)
    if measurement_kind in ("range_m", "pseudorange_m"):
        return _los(pos) + (0.0, 0.0, 0.0)
    if measurement_kind == "range_rate_m_s":
        u = _los(pos)
        r = _range(pos)
        # d(u.v)/dr = (v - (u.v) u) / r ; d(u.v)/dv = u
        return tuple((v - sum(a * b for a, b in zip(u, vel)) * a) / r for a, v in zip(u, vel)) + u
    if measurement_kind == "azimuth_rad":
        d2 = pos[0] ** 2 + pos[1] ** 2
        if d2 <= 1e-24 * max(_range(pos) ** 2, 1.0):
            raise ODContractError("azimuth is undefined for a line of sight along the frame Z axis")
        return (-pos[1] / d2, pos[0] / d2, 0.0, 0.0, 0.0, 0.0)
    if measurement_kind == "elevation_rad":
        d = math.hypot(pos[0], pos[1])
        r2 = sum(c * c for c in pos)
        return (-pos[2] * pos[0] / (r2 * d), -pos[2] * pos[1] / (r2 * d), d / r2,
                0.0, 0.0, 0.0)
    if measurement_kind in _POSITION_INDEX:
        row = [0.0] * _STATE_DIM
        row[_POSITION_INDEX[measurement_kind]] = 1.0
        return tuple(row)
    row = [0.0] * _STATE_DIM
    row[3 + _VELOCITY_INDEX[measurement_kind]] = 1.0
    return tuple(row)


def _bias_value(bias, values: dict) -> float:
    return values.get(bias.parameter_id, bias.initial_value)


def _predict_with_biases(observation: Observation, state, biases, values: dict):
    """Predicted value and its derivatives w.r.t. state and each bias.

    Additive kinds (constant, random_walk, clock_offset) add their value;
    scale_factor multiplies the running prediction by ``1 + value``.
    Returns ``(predicted, state_jacobian, bias_derivatives)`` where
    ``bias_derivatives`` is aligned with ``biases`` (all stage biases).
    """
    value = predict(observation.measurement_kind, state,
                    observation.station_position_m, observation.station_velocity_m_s)
    jac = list(jacobian(observation.measurement_kind, state,
                        observation.station_position_m, observation.station_velocity_m_s))
    derivatives = [0.0] * len(biases)
    for k, bias in enumerate(biases):
        if bias.measurement_kind != observation.measurement_kind:
            continue
        v = _bias_value(bias, values)
        if bias.kind == "scale_factor":
            # The scale applies to all earlier bias contributions as well.
            for j in range(k):
                derivatives[j] *= 1.0 + v
            derivatives[k] = value
            value *= 1.0 + v
            jac = [c * (1.0 + v) for c in jac]
        else:  # constant, random_walk, clock_offset: additive offsets
            derivatives[k] = 1.0
            value += v
    return value, tuple(jac), tuple(derivatives)


def compute_residuals(observations, state, *, stage=None, biases=(), bias_values=None,
                      threshold: float = 3.0) -> tuple[Residual, ...]:
    """Observed minus predicted for every observation at ``state``.

    ``bias_values`` maps parameter_id -> value; biases default to their
    declared ``initial_value``. With ``stage`` given, observation kinds
    and frames are checked against it.
    """
    values = dict(bias_values or {})
    out = []
    for obs in observations:
        if not isinstance(obs, Observation):
            raise ODContractError(f"expected Observation, got {obs!r}")
        if stage is not None:
            if obs.measurement_kind not in stage.measurement_kinds:
                raise ODContractError(
                    f"observation {obs.observation_id}: kind {obs.measurement_kind!r} not in "
                    f"stage {stage.stage_id}'s measurement kinds")
            if obs.frame != stage.frame:
                raise ODContractError(
                    f"observation {obs.observation_id}: frame {obs.frame!r} != stage frame "
                    f"{stage.frame!r} (station and state vectors must share the stage frame)")
            if not stage.start_s <= obs.t_s <= stage.end_s:
                raise ODContractError(
                    f"observation {obs.observation_id}: t_s {obs.t_s} outside stage "
                    f"[{stage.start_s}, {stage.end_s}]")
        predicted, _, _ = _predict_with_biases(obs, state, tuple(biases), values)
        out.append(Residual(observation_id=obs.observation_id,
                            measurement_kind=obs.measurement_kind,
                            observed=obs.value, predicted=predicted, sigma=obs.sigma,
                            threshold=stage.outlier_threshold if stage is not None else threshold))
    return tuple(out)


# ------------------------------------------------------------------ linear algebra


def _solve(matrix, rhs):
    """Gaussian elimination with partial pivoting; singular -> ODContractError."""
    n = len(rhs)
    rows = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) <= 1e-14 * max(1.0, max(abs(v) for row in rows for v in row[:-1])):
            raise ODContractError("normal equations are singular -- the observations do not "
                                  "determine the state and biases")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        for r in range(col + 1, n):
            factor = rows[r][col] / rows[col][col]
            for c in range(col, n + 1):
                rows[r][c] -= factor * rows[col][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (rows[i][n] - sum(rows[i][j] * x[j] for j in range(i + 1, n))) / rows[i][i]
    return x


def _invert(matrix):
    """Matrix inverse by Gauss-Jordan; singular -> ODContractError."""
    n = len(matrix)
    rows = [list(matrix[i]) + [1.0 if j == i else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) <= 1e-14 * max(1.0, max(abs(v) for row in rows for v in row)):
            raise ODContractError("normal equations are singular -- the covariance is undefined")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        scale = rows[col][col]
        rows[col] = [v / scale for v in rows[col]]
        for r in range(n):
            if r != col and rows[r][col] != 0.0:
                factor = rows[r][col]
                rows[r] = [a - factor * b for a, b in zip(rows[r], rows[col])]
    return [row[n:] for row in rows]


def _normal_equations(observations, state, biases, estimable_biases, values: dict):
    """The weighted normal equations (A, g) at one parameter point.

    Predictions apply every bias in ``biases`` (fixed biases at their
    declared values); the parameter vector is the state plus only the
    estimable biases, so derivatives are picked out of the full set.
    """
    n = _STATE_DIM + len(estimable_biases)
    estimable_positions = [next(k for k, b in enumerate(biases) if b.parameter_id == e.parameter_id)
                           for e in estimable_biases]
    a = [[0.0] * n for _ in range(n)]
    g = [0.0] * n
    for obs in observations:
        predicted, state_jac, bias_derivs = _predict_with_biases(obs, state, biases, values)
        full = list(state_jac) + [bias_derivs[k] for k in estimable_positions]
        residual = obs.value - predicted
        w = 1.0 / (obs.sigma ** 2)
        for i in range(n):
            g[i] += w * full[i] * residual
            for j in range(n):
                a[i][j] += w * full[i] * full[j]
    return a, g


def estimate_batch(stage: EstimationStage, observations, *, initial_state=None,
                   provenance: str = "") -> EstimationArtifact:
    """Weighted Gauss-Newton fit of ``stage``'s state (and estimable biases)
    to ``observations``. The returned covariance is
    ``(H^T W H)^-1`` at the converged point -- the linearised posterior
    covariance of the batch fit, not a propagated one."""
    if not isinstance(stage, EstimationStage):
        raise ODContractError(f"estimate_batch needs an EstimationStage, got {stage!r}")
    if stage.kind != "batch_least_squares":
        raise ODContractError(
            f"estimate_batch implements batch_least_squares only; stage kind {stage.kind!r} "
            "is registered but its solver lands in a later E24 task")
    observations = tuple(observations)
    if not observations:
        raise ODContractError(f"stage {stage.stage_id}: no observations to fit")
    # Validate kinds/frames/window once, at the declared initial state.
    compute_residuals(observations, stage.initial_state, stage=stage)
    estimable = tuple(b for b in stage.biases if b.estimable)
    state = tuple(initial_state) if initial_state is not None else stage.initial_state
    if len(state) != _STATE_DIM:
        raise ODContractError(f"initial_state must have 6 components, got {len(state)}")
    values = {b.parameter_id: float(b.initial_value) for b in stage.biases}
    converged = False
    n_iterations = 0
    for _ in range(stage.max_iterations):
        a, g = _normal_equations(observations, state, stage.biases, estimable, values)
        step = _solve(a, g)
        state = tuple(s + d for s, d in zip(state, step[:_STATE_DIM]))
        for k, bias in enumerate(estimable):
            values[bias.parameter_id] += step[_STATE_DIM + k]
        n_iterations += 1
        parameters = state + tuple(values[b.parameter_id] for b in estimable)
        if max(abs(d) / (1.0 + abs(x)) for d, x in zip(step, parameters)) < stage.convergence_tolerance:
            converged = True
            break
    a, _ = _normal_equations(observations, state, stage.biases, estimable, values)
    cov = _invert(a)
    # Average the off-diagonals: the inverse of a symmetric matrix is
    # symmetric in exact arithmetic; this removes round-off only.
    covariance = tuple(
        float(cov[i][j] if i == j else 0.5 * (cov[i][j] + cov[j][i]))
        for i in range(_STATE_DIM) for j in range(_STATE_DIM))
    validate_covariance(covariance, _STATE_DIM, "batch-fit covariance")
    residuals = compute_residuals(observations, state, stage=stage,
                                  biases=stage.biases, bias_values=values)
    chi_square = sum(r.normalized_residual ** 2 for r in residuals)
    return EstimationArtifact(stage=stage, state=state, covariance=covariance,
                              residuals=residuals, chi_square=chi_square,
                              n_iterations=n_iterations, converged=converged,
                              not_modelled=NOT_MODELLED, provenance=provenance)


def reference_case():
    """A labelled reference batch: one truth state seen from four station
    offsets (range rates along four line-of-sight directions are what make
    the full velocity observable in a single-state batch fit), four
    noise-free observations per station, and a stage whose initial guess is
    offset from the truth. Fitting it must recover the truth; the panel
    and the tests share this one fixture instead of each inventing a
    geometry."""
    truth = (7.0e6, 0.0, 0.0, 0.0, 7500.0, 0.0)
    sigmas = {"range_m": 10.0, "range_rate_m_s": 0.01,
              "azimuth_rad": 1e-5, "elevation_rad": 1e-5}
    stations = ((0.0, 0.0, 0.0), (1000.0, 0.0, 0.0), (0.0, 1000.0, 0.0), (0.0, 0.0, 1000.0))
    observations = []
    for i, station in enumerate(stations):
        for kind in sigmas:
            observations.append(Observation(
                observation_id=f"ref-{i}-{kind}", measurement_kind=kind, t_s=60.0 * i,
                value=predict(kind, truth, station_position_m=station), sigma=sigmas[kind],
                station_position_m=station))
    stage = EstimationStage(
        stage_id="reference-batch", kind="batch_least_squares", frame="GCRS",
        timescale="TDB", start_s=0.0, end_s=180.0,
        measurement_kinds=tuple(sigmas), outlier_threshold=3.0,
        initial_state=(truth[0] + 50.0, -30.0, 20.0, 2.0, truth[4] - 1.0, 0.5))
    return stage, tuple(observations), truth
