"""Independent cislunar verification and offline replay (E18-05).

The E18-03 executor (:mod:`orbitopt.cislunar.execution`) propagates the
frozen E18-01 case with ``orbitopt.astro.cr3bp.CR3BPIntegrator``. This
module re-derives the same arc from the frozen case alone and grades the
executor's *preregistered* observables against it:

* **Preregistered.** The observable set and every tolerance come only from
  :func:`orbitopt.cislunar.reference_case.load_reference_case`; the expected
  values are the ``propagation`` observables of a sealed
  :class:`~orbitopt.cislunar.execution.ExecutionReport`, read before any
  independent propagation runs. Verification never loosens a tolerance and
  never invents a constant -- ``mu``, DU, the interval and the initial state
  (the frozen L4 state perturbed by the report's candidate ``dvx``/``dvy``)
  all come from the case and the report.
* **Independent.** The right-hand side, Jacobi constant, observable
  definitions and integrators below are written from the CR3BP definition
  here, in this module only. Nothing in the propagation path calls
  ``orbitopt.astro.cr3bp`` or ``orbitopt.astro.multibody`` dynamics, and no
  execution helper is reused. The tight leg is adaptive DOP853 at tolerances
  *tighter* than the executor's frozen ones; a second, coarser DOP853 leg
  and a fixed-step RK4 leg bracket the numerical error.
* **Numerical error vs model disagreement.** Per observable, ``difference``
  is ``|primary - tight independent|`` and ``numerical_uncertainty`` is the
  largest spread among the independent legs (coarse vs tight, RK4 vs tight).
  ``difference <= tolerance`` passes. ``tolerance < difference <=
  tolerance + numerical_uncertainty`` is *inconclusive*: the discrepancy is
  larger than the preregistered tolerance but small enough that numerical
  error alone could explain it. ``difference > tolerance +
  numerical_uncertainty`` is a *model disagreement* (failed): tightening the
  independent numerics does not explain it away. An observable that is
  undefined on either side (the entry flight-path angle at (near-)zero final
  speed, the L4 rest point) is inconclusive, never a pass.
* **Offline replay.** :func:`replay_verification` reads a written
  ``execution.json`` (digest checked), reloads the packaged frozen case, and
  re-runs the independent propagation. No network, no plan re-run, no
  candidate regeneration: the same two files always produce the same
  byte-identical ``verification.json``.

Verdicts aggregate the observables: any model disagreement -> ``failed``;
else any inconclusive -> ``inconclusive``; else ``passed``. A malformed,
digest-broken or case-mismatched input is refused with
:class:`VerificationError`, not graded.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

# ExecutionReport is deliberately never imported here: importing
# orbitopt.cislunar.execution pulls orbitopt.science.design (a ~50 s
# import) into every verify call. Reports are handled as plain dicts with
# their digest checked via canonical_digest, exactly as
# ExecutionReport.from_dict checks it.
EXECUTION_FILENAME = "execution.json"
from orbitopt.cislunar.reference_case import (
    CislunarReferenceCase,
    CislunarReferenceError,
    reference_case,
)
from orbitopt.optimization import canonical_digest

SCHEMA_VERSION = "1.0"
ARTIFACT_KIND = "cislunar_verification"
REPORT_FILENAME = "verification.json"

#: Moon mean radius (km), the perilune altitude datum. Same value the
#: executor uses; restated here so the independent observable does not
#: import execution code.
MOON_RADIUS_KM = 1737.4

VERDICTS = ("passed", "failed", "inconclusive")
CLASSIFICATIONS = ("passed", "inconclusive", "model_disagreement")


class VerificationError(ValueError):
    """A report, case or config the verifier refuses to grade."""


@dataclass(frozen=True)
class VerificationConfig:
    """Independent-leg settings. The tight leg is tighter than the executor's
    frozen DOP853 tolerances by default; the coarse leg is far looser, so the
    tight/coarse spread is a measured numerical-uncertainty estimate."""

    tight_method: str = "DOP853"
    tight_rtol: float = 1e-13
    tight_atol: float = 1e-15
    coarse_method: str = "DOP853"
    coarse_rtol: float = 1e-8
    coarse_atol: float = 1e-10
    rk4_step_tu: float = 0.01
    grid_n: int = 1001
    """Dense-output samples (endpoints included) for the perilune minimum."""
    fpa_speed_floor_vu: float = 1e-12
    """Final speeds at or below this (VU) have no defined flight-path angle."""

    def __post_init__(self):
        for name in ("tight_rtol", "tight_atol", "coarse_rtol", "coarse_atol",
                     "rk4_step_tu", "fpa_speed_floor_vu"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(float(value)) or float(value) <= 0.0:
                raise VerificationError(f"{name}: expected a finite number > 0, got {value!r}")
        if self.tight_method not in ("DOP853", "RK45") or self.coarse_method not in ("DOP853", "RK45"):
            raise VerificationError(
                f"tight_method/coarse_method must be DOP853 or RK45, got "
                f"{self.tight_method!r} / {self.coarse_method!r}")
        if not self.tight_rtol < self.coarse_rtol or self.tight_atol > self.coarse_atol:
            raise VerificationError(
                f"tight leg ({self.tight_rtol:g}/{self.tight_atol:g}) must be tighter "
                f"than the coarse leg ({self.coarse_rtol:g}/{self.coarse_atol:g})")
        if isinstance(self.grid_n, bool) or not isinstance(self.grid_n, int) or self.grid_n < 2:
            raise VerificationError(f"grid_n: expected an int >= 2, got {self.grid_n!r}")

    def to_dict(self) -> dict:
        return {"tight_method": self.tight_method, "tight_rtol": self.tight_rtol,
                "tight_atol": self.tight_atol, "coarse_method": self.coarse_method,
                "coarse_rtol": self.coarse_rtol, "coarse_atol": self.coarse_atol,
                "rk4_step_tu": self.rk4_step_tu, "grid_n": self.grid_n,
                "fpa_speed_floor_vu": self.fpa_speed_floor_vu}


@dataclass(frozen=True)
class VerificationReport:
    """One independent verification: per-observable evidence plus a verdict."""

    case_id: str
    execution_digest: str
    config: Mapping[str, Any]
    initial_state: tuple
    runs: Mapping[str, Any]
    observables: tuple[Mapping[str, Any], ...]
    verdict: str
    digest: str = ""

    def __post_init__(self):
        object.__setattr__(self, "initial_state", tuple(float(v) for v in self.initial_state))
        object.__setattr__(self, "observables", tuple(self.observables))
        if self.verdict not in VERDICTS:
            raise VerificationError(f"verdict {self.verdict!r} not in {VERDICTS}")
        if not self.digest:
            object.__setattr__(self, "digest", self.compute_digest())

    def compute_digest(self) -> str:
        body = self.to_dict()
        body.pop("digest", None)
        return canonical_digest(body)

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "artifact_kind": ARTIFACT_KIND,
                "case_id": self.case_id, "execution_digest": self.execution_digest,
                "config": dict(self.config), "initial_state": list(self.initial_state),
                "runs": dict(self.runs),
                "observables": [dict(o) for o in self.observables],
                "verdict": self.verdict, "digest": self.digest}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "VerificationReport":
        if data.get("schema_version") != SCHEMA_VERSION or data.get("artifact_kind") != ARTIFACT_KIND:
            raise VerificationError(
                f"verification report has schema_version={data.get('schema_version')!r} "
                f"artifact_kind={data.get('artifact_kind')!r}; expected {SCHEMA_VERSION!r} / "
                f"{ARTIFACT_KIND!r}")
        report = cls(case_id=data["case_id"], execution_digest=data["execution_digest"],
                     config=data["config"], initial_state=tuple(data["initial_state"]),
                     runs=data["runs"], observables=tuple(data["observables"]),
                     verdict=data["verdict"], digest=data.get("digest", ""))
        if report.digest != report.compute_digest():
            raise VerificationError("verification report digest does not match its content")
        return report


# ---------------------------------------------------------------------------
# Independent CR3BP dynamics -- written from the definition, not imported.
# Synodic canonical units: primaries at (-mu, 0, 0) and (1 - mu, 0, 0),
# rotating with unit angular velocity. x'' - 2y' = dOmega/dx,
# y'' + 2x' = dOmega/dy, z'' = dOmega/dz with
# Omega = (x^2 + y^2)/2 + mu(1 - mu)/2 + (1 - mu)/r1 + mu/r2.
# ---------------------------------------------------------------------------

def _distances(x: float, y: float, z: float, mu: float) -> tuple[float, float]:
    r1 = math.sqrt((x + mu) ** 2 + y * y + z * z)
    r2 = math.sqrt((x - 1.0 + mu) ** 2 + y * y + z * z)
    if r1 == 0.0 or r2 == 0.0:
        raise VerificationError("independent propagation reached a primary (singular field)")
    return r1, r2


def independent_rhs(mu: float):
    """The 6-derivative as a ``(t, state) -> derivative`` callable for solve_ivp."""

    def rhs(t: float, state: Sequence[float]) -> list[float]:
        x, y, z, vx, vy, vz = (float(v) for v in state)
        r1, r2 = _distances(x, y, z, mu)
        r1c, r2c = r1 ** 3, r2 ** 3
        return [vx, vy, vz,
                x + 2.0 * vy - (1.0 - mu) * (x + mu) / r1c - mu * (x - 1.0 + mu) / r2c,
                y - 2.0 * vx - (1.0 - mu) * y / r1c - mu * y / r2c,
                -(1.0 - mu) * z / r1c - mu * z / r2c]

    return rhs


def independent_jacobi_constant(state: Sequence[float], mu: float) -> float:
    """``C_J = 2*Omega - |v|^2`` with the ``mu(1-mu)/2`` constant in Omega
    (so ``C_J = 3`` at L4/L5), re-derived here."""
    x, y, z, vx, vy, vz = (float(v) for v in state)
    r1, r2 = _distances(x, y, z, mu)
    omega = 0.5 * (x * x + y * y) + 0.5 * mu * (1.0 - mu) + (1.0 - mu) / r1 + mu / r2
    return 2.0 * omega - (vx * vx + vy * vy + vz * vz)


def _independent_observables(case: CislunarReferenceCase, mu: float,
                             initial: Sequence[float], states: Sequence[Sequence[float]],
                             config: VerificationConfig) -> dict:
    """The frozen observables from an independently propagated state history.

    ``states`` is a dense history over the interval (endpoints included);
    the perilune minimum is taken over that history. The flight-path angle
    is the angle between the final velocity and the radial direction from
    the primary at ``(-mu, 0, 0)`` -- the executor's definition, reproduced
    from its observable's meaning -- and is undefined (``None``) at or below
    the declared speed floor.
    """
    final = tuple(float(v) for v in states[-1])
    r2_min_du = min(math.sqrt((float(s[0]) - 1.0 + mu) ** 2 + float(s[1]) ** 2 + float(s[2]) ** 2)
                    for s in states)
    speed = math.sqrt(sum(v * v for v in final[3:]))
    if speed <= config.fpa_speed_floor_vu:
        fpa = None
    else:
        rel = (final[0] + mu, final[1], final[2])
        norm = math.sqrt(sum(v * v for v in rel))
        if norm == 0.0:
            fpa = None
        else:
            radial = sum(final[3 + i] * rel[i] for i in range(3)) / (speed * norm)
            fpa = math.degrees(math.asin(max(-1.0, min(1.0, radial))))
    c_initial = independent_jacobi_constant(initial, mu)
    return {"final_state": list(final),
            "jacobi_constant": independent_jacobi_constant(final, mu),
            "perilune_altitude_km": r2_min_du * case.system.du_km - MOON_RADIUS_KM,
            "entry_fpa_deg": fpa,
            "jacobi_drift": max(abs(independent_jacobi_constant(s, mu) - c_initial)
                                for s in states)}


def _propagate_adaptive(mu: float, initial: Sequence[float], t_start: float, t_end: float,
                        config: VerificationConfig, *, method: str, rtol: float, atol: float):
    from scipy.integrate import solve_ivp

    grid = [t_start + (t_end - t_start) * i / config.grid_n for i in range(config.grid_n + 1)]
    grid[0], grid[-1] = t_start, t_end
    sol = solve_ivp(independent_rhs(mu), (t_start, t_end), list(initial), method=method,
                    rtol=rtol, atol=atol, dense_output=True)
    if not sol.success:
        raise VerificationError(f"independent {method} propagation failed: {sol.message}")
    states = tuple(tuple(float(v) for v in sol.sol(t)) for t in grid)
    return states, {"method": method, "rtol": rtol, "atol": atol,
                    "nfev": int(sol.nfev), "nodes": len(states)}


def _propagate_rk4(mu: float, initial: Sequence[float], t_start: float, t_end: float,
                   config: VerificationConfig):
    rhs = independent_rhs(mu)
    n = max(1, int(round((t_end - t_start) / config.rk4_step_tu)))
    h = (t_end - t_start) / n
    state, states, t = list(initial), [tuple(float(v) for v in initial)], t_start
    for _ in range(n):
        k1 = rhs(t, state)
        k2 = rhs(t + 0.5 * h, [state[j] + 0.5 * h * k1[j] for j in range(6)])
        k3 = rhs(t + 0.5 * h, [state[j] + 0.5 * h * k2[j] for j in range(6)])
        k4 = rhs(t + h, [state[j] + h * k3[j] for j in range(6)])
        state = [state[j] + h / 6.0 * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j])
                 for j in range(6)]
        t += h
        states.append(tuple(state))
    return tuple(states), {"method": "RK4", "step_tu": h, "n_steps": n, "nodes": len(states)}


def _difference(expected: Any, independent: Any) -> float | None:
    """Max-abs difference for vectors, abs difference for scalars; None when
    either side is undefined."""
    if expected is None or independent is None:
        return None
    if isinstance(expected, (list, tuple)) or isinstance(independent, (list, tuple)):
        if not (isinstance(expected, (list, tuple)) and isinstance(independent, (list, tuple))
                and len(expected) == len(independent)):
            raise VerificationError(
                f"observable shape mismatch: expected {expected!r}, independent {independent!r}")
        return max(abs(float(a) - float(b)) for a, b in zip(expected, independent))
    return abs(float(expected) - float(independent))


def _classify(difference: float | None, tolerance: float, uncertainty: float | None) -> str:
    if difference is None or uncertainty is None:
        return "inconclusive"
    if difference <= tolerance:
        return "passed"
    if difference <= tolerance + uncertainty:
        return "inconclusive"
    return "model_disagreement"


def _validate_expected(case: CislunarReferenceCase, expected: Mapping[str, Any]) -> None:
    for pin in case.observables:
        if pin.name not in expected:
            raise VerificationError(f"expected observables are missing preregistered {pin.name!r}")
        value = expected[pin.name]
        if value is None:
            continue  # undefined on the primary side: graded inconclusive, not refused
        if pin.name == "final_state":
            if not isinstance(value, (list, tuple)) or len(value) != 6 \
                    or any(isinstance(v, bool) or not isinstance(v, (int, float))
                           or not math.isfinite(float(v)) for v in value):
                raise VerificationError(f"expected final_state must be a finite 6-vector, got {value!r}")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise VerificationError(f"expected {pin.name!r} must be a finite number or None, got {value!r}")


def verify_observables(case: CislunarReferenceCase, initial_state: Sequence[float],
                       expected: Mapping[str, Any],
                       config: VerificationConfig | None = None) -> VerificationReport:
    """Grade preregistered ``expected`` observables against independent
    propagation from ``initial_state`` over the case interval.

    ``case`` is used only for pins (mu, DU, interval, observable set and
    tolerances); all dynamics are independent (see module docstring).
    """
    config = config or VerificationConfig()
    try:
        case.require_frame(case.initial_state.frame)
        case.require_epoch(case.interval.epoch_mjd2000)
    except CislunarReferenceError as exc:
        raise VerificationError(f"reference case refused: {exc}") from None
    if isinstance(initial_state, (str, bytes)) or len(initial_state) != 6 \
            or any(isinstance(v, bool) or not isinstance(v, (int, float))
                   or not math.isfinite(float(v)) for v in initial_state):
        raise VerificationError(f"initial_state must be a finite 6-vector, got {initial_state!r}")
    initial = tuple(float(v) for v in initial_state)
    _validate_expected(case, expected)

    mu = case.system.mu
    t_start, t_end = case.interval.t_start_tu, case.interval.t_end_tu
    tight_states, tight_run = _propagate_adaptive(
        mu, initial, t_start, t_end, config, method=config.tight_method,
        rtol=config.tight_rtol, atol=config.tight_atol)
    coarse_states, coarse_run = _propagate_adaptive(
        mu, initial, t_start, t_end, config, method=config.coarse_method,
        rtol=config.coarse_rtol, atol=config.coarse_atol)
    rk4_states, rk4_run = _propagate_rk4(mu, initial, t_start, t_end, config)
    tight_obs = _independent_observables(case, mu, initial, tight_states, config)
    coarse_obs = _independent_observables(case, mu, initial, coarse_states, config)
    rk4_obs = _independent_observables(case, mu, initial, rk4_states, config)
    runs = {"tight": tight_run, "coarse": coarse_run, "rk4": rk4_run,
            "tight_jacobi_drift": tight_obs["jacobi_drift"]}

    checks = []
    for pin in case.observables:
        diff = _difference(expected[pin.name], tight_obs[pin.name])
        spreads = [_difference(coarse_obs[pin.name], tight_obs[pin.name]),
                   _difference(rk4_obs[pin.name], tight_obs[pin.name])]
        uncertainty = max(spreads) if all(s is not None for s in spreads) else None
        classification = _classify(diff, pin.tolerance, uncertainty)
        checks.append({"name": pin.name, "unit": pin.unit, "tolerance": pin.tolerance,
                       "expected": expected[pin.name], "independent": tight_obs[pin.name],
                       "difference": diff, "numerical_uncertainty": uncertainty,
                       "classification": classification,
                       "passed": classification == "passed"})
    if any(c["classification"] == "model_disagreement" for c in checks):
        verdict = "failed"
    elif any(c["classification"] == "inconclusive" for c in checks):
        verdict = "inconclusive"
    else:
        verdict = "passed"
    return VerificationReport(case_id=case.case_id, execution_digest="",
                              config=config.to_dict(), initial_state=initial, runs=runs,
                              observables=tuple(checks), verdict=verdict)


def _check_execution_digest(data: Mapping[str, Any]) -> dict:
    """Validate a plain execution-report dict (schema + content digest)."""
    if data.get("schema_version") != "1.0" or data.get("artifact_kind") != "cislunar_execution":
        raise VerificationError(
            f"execution report has schema_version={data.get('schema_version')!r} "
            f"artifact_kind={data.get('artifact_kind')!r}; expected '1.0' / 'cislunar_execution'")
    if not isinstance(data.get("digest"), str) \
            or canonical_digest({k: v for k, v in data.items() if k != "digest"}) != data["digest"]:
        raise VerificationError("execution report digest does not match its content")
    return dict(data)


def _initial_from_report(case: CislunarReferenceCase, data: Mapping[str, Any]) -> tuple:
    try:
        dvx, dvy = data["candidate"]["x"]["dvx"], data["candidate"]["x"]["dvy"]
    except (KeyError, TypeError) as exc:
        raise VerificationError(f"execution report candidate has no dvx/dvy: {exc}") from None
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v))
           for v in (dvx, dvy)):
        raise VerificationError(f"candidate dvx/dvy must be finite numbers, got {dvx!r}/{dvy!r}")
    state = list(case.initial_state.state)
    state[3] += float(dvx)
    state[4] += float(dvy)
    return tuple(state)


def verify_execution(report: Any,
                     case: CislunarReferenceCase | None = None,
                     config: VerificationConfig | None = None) -> VerificationReport:
    """Verify a sealed E18-03 execution report against independent propagation.

    The report is read only for its candidate perturbation, its preregistered
    ``propagation`` observables and its digest; the case (packaged frozen
    case by default) supplies every pin and tolerance. Accepts an
    :class:`~orbitopt.cislunar.execution.ExecutionReport` or its plain dict
    form; either way the digest is re-checked before grading.
    """
    try:
        data = _check_execution_digest(report.to_dict()) if not isinstance(report, Mapping) \
            else _check_execution_digest(report)
    except VerificationError:
        raise
    except (AttributeError, KeyError, TypeError) as exc:
        raise VerificationError(f"execution report is malformed: {exc}") from None
    if case is None:
        try:
            case = reference_case()
        except CislunarReferenceError as exc:
            raise VerificationError(f"reference case refused: {exc}") from None
    try:
        case_id, prop = data["case_id"], data["propagation"]
    except KeyError as exc:
        raise VerificationError(f"execution report is missing {exc}") from None
    if case_id != case.case_id:
        raise VerificationError(
            f"execution report case_id {case_id!r} does not match the frozen "
            f"case {case.case_id!r}")
    if not isinstance(prop, Mapping) or "final_state" not in prop:
        raise VerificationError("execution report has no propagation observables")
    if prop.get("t_start_tu") != case.interval.t_start_tu or prop.get("t_end_tu") != case.interval.t_end_tu:
        raise VerificationError(
            f"execution report interval {prop.get('t_start_tu')!r}..{prop.get('t_end_tu')!r} "
            f"does not match the frozen interval {case.interval.t_start_tu}..{case.interval.t_end_tu}")
    verified = verify_observables(case, _initial_from_report(case, data), prop, config)
    # Seal the link to the report under test; the digest covers it.
    return VerificationReport(case_id=verified.case_id, execution_digest=data["digest"],
                              config=verified.config, initial_state=verified.initial_state,
                              runs=verified.runs, observables=verified.observables,
                              verdict=verified.verdict)


def write_verification_report(report: VerificationReport, out_dir: str | Path) -> Path:
    """Write ``verification.json`` (sorted keys, trailing newline) into ``out_dir``."""
    path = Path(out_dir) / REPORT_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    return path


def _load_execution(path: str | Path) -> dict:
    source = Path(path)
    if source.is_dir():
        source = source / EXECUTION_FILENAME
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise VerificationError(f"cannot read execution report {source}: {exc}") from None
    except ValueError as exc:
        raise VerificationError(f"{source}: not valid JSON: {exc}") from None
    if not isinstance(data, Mapping):
        raise VerificationError(f"execution report {source} is not a JSON object")
    try:
        return _check_execution_digest(data)
    except VerificationError as exc:
        raise VerificationError(f"execution report {source} refused: {exc}") from None


def replay_verification(execution: str | Path,
                        out_dir: str | Path | None = None,
                        config: VerificationConfig | None = None) -> VerificationReport:
    """Clean offline replay: re-verify a written execution report from disk.

    Reads only ``execution`` (a file, or a directory holding
    ``execution.json``) and the packaged frozen case, re-runs the independent
    propagation, and writes ``verification.json`` when ``out_dir`` is given.
    Deterministic: two replays of the same file are byte-identical.
    """
    report = verify_execution(_load_execution(execution), config=config)
    if out_dir is not None:
        write_verification_report(report, out_dir)
    return report


__all__ = [
    "ARTIFACT_KIND", "CLASSIFICATIONS", "MOON_RADIUS_KM", "REPORT_FILENAME",
    "SCHEMA_VERSION", "VERDICTS", "VerificationConfig", "VerificationError",
    "VerificationReport", "independent_jacobi_constant", "independent_rhs",
    "replay_verification", "verify_execution", "verify_observables",
    "write_verification_report",
]
