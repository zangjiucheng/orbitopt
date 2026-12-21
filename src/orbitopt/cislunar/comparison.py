"""Bounded robust design comparison (E18-06).

Compares two candidates from the same bounded E18-03 grid, on the frozen
E18-01 case:

* **nominal** -- the E18-03 enumeration winner: minimum squared distance to
  the declared target at zero execution error, subject to the Jacobi-drift
  constraint;
* **risk-aware** -- the grid candidate minimising the E16-style CVaR (tail
  average) of that objective over an explicit, bounded set of execution
  errors, with expectation (mean) and worst case (maximum) reported alongside.
  The scenario set is an E15 seeded space-filling design (``SamplingBudget``
  paid before it is drawn), mapped onto the declared perturbation box. The
  scores are computed with the executor's dynamics; they are a comparison,
  not a certificate.

Qualification is published only where matching independent evidence supports
it, fail-closed in the E16C-02 sense:

* every arm's nominal observables are re-graded by the independent E18-05
  verifier (``verify_observables``), and a risk-aware arm additionally at its
  worst-case scenario. A verification counts only when its ``case_id`` and
  ``initial_state`` match the case and the candidate (or scenario) it claims
  to grade, and only a ``passed`` verdict with every observable passed
  supports qualification -- ``inconclusive`` and ``failed`` never do;
* the robustness claim is scoped to the declared bounded grid and
  perturbation box (E16C-06 boundary): nothing here certifies the continuum
  between grid points or outside the box, and the scenario sampler's
  provenance (seeded E15 design, not IID draws) is recorded as such (E16C-05);
* a risk-aware arm is qualified only when it was feasible on every scenario
  (Jacobi drift within the execution limit). If no grid candidate is feasible
  on every scenario, there is no risk-aware arm at all.

The report is digest-sealed like the E18-03/E18-05 reports and carries no
timestamps, so the same case, configs and seed produce byte-identical output.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from orbitopt.astro.cr3bp import CR3BPIntegrator, CR3BPModel, jacobi_constant
from orbitopt.astro.multibody import system_from_preset
from orbitopt.cislunar.reference_case import (
    CislunarReferenceCase,
    CislunarReferenceError,
    reference_case,
)
from orbitopt.cislunar.execution import _integrator, _observables  # one definition, shared with E18-03
from orbitopt.cislunar.verification import VerificationConfig, verify_observables
from orbitopt.optimization import canonical_digest
from orbitopt.science.design import SamplingBudget
from orbitopt.science.errors import DesignError
from orbitopt.science.sampling import SAMPLERS, validate_sampler

SCHEMA_VERSION = "1.0"
ARTIFACT_KIND = "cislunar_comparison"
REPORT_FILENAME = "comparison.json"

#: Moon mean radius (km), the perilune datum; same value the executor uses.
MOON_RADIUS_KM = 1737.4
TARGET_OFFSET_DU = (0.001, 0.0015)
"""Declared target offset from the L4 position, in (x, y) DU (E18-03)."""

QUALIFICATION_STATUSES = ("qualified", "not_qualified")
ARM_KINDS = ("nominal", "risk_aware")


class ComparisonError(ValueError):
    """A config, candidate or verification the comparison refuses."""


@dataclass(frozen=True)
class ComparisonConfig:
    """Everything about a comparison that is not the reference case."""

    seed: int = 0
    scenario_n: int = 16
    """Bounded scenario count for the risk-aware scoring."""
    sampler: str = "lhs"
    """E15 space-filling sampler for the execution-error design."""
    perturbation_bounds: tuple[tuple[float, float], tuple[float, float]] = ((-0.001, 0.001), (-0.001, 0.001))
    """Execution-error box in (dvx, dvy) VU, added to a commanded perturbation."""
    cvar_alpha: float = 0.9
    """Tail level of the risk-aware score: mean of the worst ``1 - alpha`` share."""
    verify: bool = True
    """Whether to run the independent E18-05 verification for qualification."""

    def __post_init__(self):
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ComparisonError(f"seed: expected an int, got {self.seed!r}")
        if isinstance(self.scenario_n, bool) or not isinstance(self.scenario_n, int) or self.scenario_n < 2:
            raise ComparisonError(f"scenario_n: expected an int >= 2, got {self.scenario_n!r}")
        try:
            validate_sampler(self.sampler)
        except DesignError as exc:
            raise ComparisonError(str(exc)) from None
        if len(self.perturbation_bounds) != 2 or any(
                len(b) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in b)
                or not b[0] < b[1] for b in self.perturbation_bounds):
            raise ComparisonError(
                f"perturbation_bounds: expected two (lower, upper) pairs, got {self.perturbation_bounds!r}")
        if isinstance(self.cvar_alpha, bool) or not isinstance(self.cvar_alpha, (int, float)) \
                or not 0.0 < float(self.cvar_alpha) < 1.0:
            raise ComparisonError(f"cvar_alpha: expected a number in (0, 1), got {self.cvar_alpha!r}")
        if not isinstance(self.verify, bool):
            raise ComparisonError(f"verify: expected a bool, got {self.verify!r}")

    def to_dict(self) -> dict:
        return {"seed": self.seed, "scenario_n": self.scenario_n, "sampler": self.sampler,
                "perturbation_bounds": [list(b) for b in self.perturbation_bounds],
                "cvar_alpha": self.cvar_alpha, "verify": self.verify}


@dataclass(frozen=True)
class ComparisonReport:
    """One bounded comparison: every candidate scored, both arms, qualification."""

    case_id: str
    execution_config: Mapping[str, Any]
    comparison_config: Mapping[str, Any]
    execution_digest: str
    scenarios: tuple[Mapping[str, Any], ...]
    candidates: tuple[Mapping[str, Any], ...]
    arms: tuple[Mapping[str, Any], ...]
    comparison: Mapping[str, Any]
    digest: str = ""

    def __post_init__(self):
        object.__setattr__(self, "scenarios", tuple(self.scenarios))
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(self, "arms", tuple(self.arms))
        if self.digest:
            return
        object.__setattr__(self, "digest", self.compute_digest())

    def compute_digest(self) -> str:
        body = self.to_dict()
        body.pop("digest", None)
        return canonical_digest(body)

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "artifact_kind": ARTIFACT_KIND,
                "case_id": self.case_id, "execution_config": dict(self.execution_config),
                "comparison_config": dict(self.comparison_config),
                "execution_digest": self.execution_digest,
                "scenarios": [dict(s) for s in self.scenarios],
                "candidates": [dict(c) for c in self.candidates],
                "arms": [dict(a) for a in self.arms],
                "comparison": dict(self.comparison), "digest": self.digest}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ComparisonReport":
        if data.get("schema_version") != SCHEMA_VERSION or data.get("artifact_kind") != ARTIFACT_KIND:
            raise ComparisonError(
                f"comparison report has schema_version={data.get('schema_version')!r} "
                f"artifact_kind={data.get('artifact_kind')!r}; expected {SCHEMA_VERSION!r} / {ARTIFACT_KIND!r}")
        report = cls(case_id=data["case_id"], execution_config=data["execution_config"],
                     comparison_config=data["comparison_config"],
                     execution_digest=data["execution_digest"], scenarios=tuple(data["scenarios"]),
                     candidates=tuple(data["candidates"]), arms=tuple(data["arms"]),
                     comparison=data["comparison"], digest=data.get("digest", ""))
        if report.digest != report.compute_digest():
            raise ComparisonError("comparison report digest does not match its content")
        return report


# ---------------------------------------------------------------------------
# Executor-dynamics scoring (comparison only; qualification is independent)
# ---------------------------------------------------------------------------

def _model(case: CislunarReferenceCase) -> CR3BPModel:
    return CR3BPModel(system_from_preset(case.system.preset_id))


def _initial(case: CislunarReferenceCase, dvx: float, dvy: float) -> tuple:
    state = list(case.initial_state.state)
    state[3] += dvx
    state[4] += dvy
    return tuple(state)


def _target(case: CislunarReferenceCase) -> tuple[float, float]:
    x, y, *_ = case.initial_state.state
    return (x + TARGET_OFFSET_DU[0], y + TARGET_OFFSET_DU[1])


def _score(case: CislunarReferenceCase, model: CR3BPModel, integrator: CR3BPIntegrator,
           dvx: float, dvy: float) -> dict:
    """Objective and Jacobi drift for one (commanded + error) perturbation."""
    tx, ty = _target(case)
    initial = _initial(case, dvx, dvy)
    traj = integrator.propagate(model, initial, case.interval.t_start_tu, case.interval.t_end_tu)
    final = traj.states[-1]
    return {"dvx_vu": dvx, "dvy_vu": dvy,
            "squared_distance_du2": (final[0] - tx) ** 2 + (final[1] - ty) ** 2,
            "jacobi_drift": abs(jacobi_constant(final, model.mu) - jacobi_constant(initial, model.mu))}


def _cvar(values: Sequence[float], alpha: float) -> float:
    ordered = sorted(values)
    keep = max(1, math.ceil((1.0 - alpha) * len(ordered)))
    return sum(ordered[-keep:]) / keep


def _draw_scenarios(config: ComparisonConfig) -> tuple[tuple[float, float], ...]:
    # E15 discipline: pay for the design before drawing it.
    SamplingBudget(max_evaluations=config.scenario_n).reserve(config.scenario_n)
    points = SAMPLERS[config.sampler](config.scenario_n, 2, config.seed)
    return tuple(tuple(lo + u * (hi - lo) for u, (lo, hi) in zip(point, config.perturbation_bounds))
                 for point in points)


# ---------------------------------------------------------------------------
# Qualification (fail-closed; independent evidence only)
# ---------------------------------------------------------------------------

def qualify_arm(*, kind: str, case: CislunarReferenceCase, x: Mapping[str, Any],
                score: Mapping[str, Any], verifications: Sequence[Mapping[str, Any]],
                config: ComparisonConfig, grid: Sequence[float]) -> dict:
    """Decide qualification for one arm from its independent verifications.

    ``verifications`` are plain summaries of E18-05 reports (``case_id``,
    ``initial_state``, ``verdict``, ``digest``, per-observable ``passed``
    flags). Anything missing, mismatched or non-``passed`` is a reason, never
    a pass. The robustness claim for a risk-aware arm stays bounded to the
    declared grid and perturbation box.
    """
    if kind not in ARM_KINDS:
        raise ComparisonError(f"kind: expected one of {ARM_KINDS}, got {kind!r}")
    reasons: list[str] = []
    if kind == "risk_aware" and score.get("feasible_fraction") != 1.0:
        reasons.append("risk-aware candidate was not feasible on every scenario "
                       f"(feasible_fraction={score.get('feasible_fraction')!r})")
    if x.get("dvx") not in grid or x.get("dvy") not in grid:
        reasons.append(f"candidate {dict(x)} is not on the declared grid {list(grid)}")
    if not config.verify:
        reasons.append("independent verification was not run")
    expected_labels = ("nominal", "worst_case_scenario") if kind == "risk_aware" else ("nominal",)
    if tuple(v.get("label") for v in verifications) != expected_labels:
        reasons.append(f"expected independent verifications {expected_labels}, "
                       f"got {tuple(v.get('label') for v in verifications)}")
    for entry in verifications:
        label = entry.get("label")
        if entry.get("case_id") != case.case_id:
            reasons.append(f"{label}: verification case_id {entry.get('case_id')!r} "
                           f"does not match {case.case_id!r}")
        if not entry.get("digest"):
            reasons.append(f"{label}: verification has no digest")
        if entry.get("verdict") != "passed":
            reasons.append(f"{label}: independent verdict is {entry.get('verdict')!r}, not 'passed'")
        if not entry.get("observables"):
            reasons.append(f"{label}: verification graded no observables")
        elif any(not obs.get("passed") for obs in entry["observables"]):
            reasons.append(f"{label}: not every observable passed")
        reason = _initial_state_reason(case, x, label, entry.get("initial_state"), config)
        if reason:
            reasons.append(reason)
    closure = {
        "e16c_02_fail_closed": bool(verifications) and all(
            v.get("verdict") == "passed" and v.get("observables")
            and all(obs.get("passed") for obs in v["observables"]) for v in verifications),
        "e16c_06_bounded_support": bool(
            config.scenario_n >= 2 and all(b[0] < b[1] and math.isfinite(b[0]) and math.isfinite(b[1])
                                           for b in config.perturbation_bounds)),
        "e16c_05_sampling_provenance": f"seeded E15 {config.sampler} design (seed {config.seed}), "
                                       "not IID draws",
    }
    if not closure["e16c_06_bounded_support"]:
        reasons.append("perturbation box is not a finite bounded interval")
    if verifications and not closure["e16c_02_fail_closed"] and not reasons:
        reasons.append("fail-closed evidence check (E16c-02) did not hold")
    scope = ("bounded_grid_and_perturbation_set_only" if kind == "risk_aware"
             else "nominal_observables_only")
    return {"status": "qualified" if not reasons else "not_qualified", "kind": kind,
            "scope": scope, "robustness_claimed": kind == "risk_aware",
            "reasons": reasons, "closure": closure,
            "verdicts": {v.get("label"): v.get("verdict") for v in verifications}}


def _initial_state_reason(case: CislunarReferenceCase, x: Mapping[str, Any], label: Any,
                          state: Any, config: ComparisonConfig) -> str | None:
    """Why ``state`` is not the start state ``label`` should have graded, or ``None``.

    The nominal verification must grade the candidate itself; the
    worst-case one must grade the candidate plus an offset inside the
    declared perturbation box. Position and out-of-plane velocity are the
    frozen case's in both.
    """
    try:
        state = tuple(float(v) for v in state)
        dvx, dvy = float(x["dvx"]), float(x["dvy"])
    except (TypeError, ValueError, KeyError):
        return f"{label}: verification carries no usable initial_state"
    base = case.initial_state.state
    if len(state) != 6 or state[:3] != tuple(base[:3]) or state[5] != base[5]:
        return f"{label}: verification initial_state {list(state)} is not the frozen case's"
    if label == "nominal":
        if state != _initial(case, dvx, dvy):
            return f"{label}: verification graded {list(state)}, not the candidate {dict(x)}"
        return None
    eps = 1e-12
    offsets = (state[3] - base[3] - dvx, state[4] - base[4] - dvy)
    if not all(lo - eps <= o <= hi + eps for o, (lo, hi) in zip(offsets, config.perturbation_bounds)):
        return (f"{label}: verification graded an offset {list(offsets)} outside the "
                f"perturbation box {list(config.perturbation_bounds)}")
    return None


def _verify_one(case: CislunarReferenceCase, model: CR3BPModel, integrator: CR3BPIntegrator,
                label: str, dvx: float, dvy: float, config: VerificationConfig | None) -> dict:
    initial = _initial(case, dvx, dvy)
    traj = integrator.propagate(model, initial, case.interval.t_start_tu, case.interval.t_end_tu)
    report = verify_observables(case, initial, _observables(case, model, initial, traj), config)
    if report.case_id != case.case_id or tuple(report.initial_state) != initial:
        raise ComparisonError(f"{label}: verification does not match the candidate it grades")
    return {"label": label, "case_id": report.case_id, "digest": report.digest,
            "initial_state": list(report.initial_state), "verdict": report.verdict,
            "observables": [{"name": o["name"], "passed": bool(o["passed"]),
                             "classification": o["classification"]} for o in report.observables]}


# ---------------------------------------------------------------------------
# The comparison
# ---------------------------------------------------------------------------

def compare_candidates(case: CislunarReferenceCase | None = None,
                       execution_config: Any = None, comparison_config: ComparisonConfig | None = None,
                       verification_config: VerificationConfig | None = None) -> ComparisonReport:
    """Compare the nominal and risk-aware candidates on the frozen case.

    ``execution_config`` is an ``ExecutionConfig`` (its ``grid`` and
    ``jacobi_drift_limit`` bound both arms; its seed is not reused for the
    scenario design -- that is ``comparison_config.seed``). The nominal arm
    comes from ``run_execution`` so it is exactly the E18-03 winner.
    """
    from orbitopt.cislunar.execution import ExecutionConfig, run_execution

    if execution_config is None:
        execution_config = ExecutionConfig()
    if not isinstance(execution_config, ExecutionConfig):
        raise ComparisonError(f"execution_config: expected an ExecutionConfig, got {execution_config!r}")
    config = comparison_config or ComparisonConfig()
    if case is None:
        try:
            case = reference_case()
        except CislunarReferenceError as exc:
            raise ComparisonError(f"reference case refused: {exc}") from None

    execution = run_execution(config=execution_config, case=case)
    nominal_x = execution.candidate["x"]
    model = _model(case)
    integrator = _integrator(case)
    scenarios = _draw_scenarios(config)

    candidates: list[dict] = []
    for dvx in execution_config.grid:
        for dvy in execution_config.grid:
            nominal = _score(case, model, integrator, dvx, dvy)
            rows = [_score(case, model, integrator, dvx + ex, dvy + ey) for ex, ey in scenarios]
            objectives = [r["squared_distance_du2"] for r in rows]
            candidates.append({
                "dvx_vu": dvx, "dvy_vu": dvy,
                "nominal_objective": nominal["squared_distance_du2"],
                "nominal_jacobi_drift": nominal["jacobi_drift"],
                "nominal_feasible": bool(nominal["jacobi_drift"] <= execution_config.jacobi_drift_limit),
                "mean_objective": sum(objectives) / len(objectives),
                "worst_case_objective": max(objectives),
                "cvar_objective": _cvar(objectives, config.cvar_alpha),
                "cvar_alpha": config.cvar_alpha,
                "robust_score": _cvar(objectives, config.cvar_alpha),
                "scenario_jacobi_drift_max": max(r["jacobi_drift"] for r in rows),
                "feasible_fraction": sum(
                    r["jacobi_drift"] <= execution_config.jacobi_drift_limit for r in rows) / len(rows),
                "n_scenarios": len(scenarios),
            })
    by_x = {(c["dvx_vu"], c["dvy_vu"]): c for c in candidates}
    if (nominal_x["dvx"], nominal_x["dvy"]) not in by_x:
        raise ComparisonError("E18-03 winner is not on the comparison grid")

    feasible = [c for c in candidates if c["feasible_fraction"] == 1.0]
    risk_aware = min(feasible, key=lambda c: (c["robust_score"], c["worst_case_objective"],
                                              c["mean_objective"], c["dvx_vu"], c["dvy_vu"])) if feasible else None

    arms: list[dict] = []
    for kind, score in (("nominal", by_x[(nominal_x["dvx"], nominal_x["dvy"])]),
                        ("risk_aware", risk_aware)):
        if score is None:
            arms.append({"kind": kind, "x": None, "score": None, "verifications": [],
                         "qualification": {"status": "not_qualified", "kind": kind,
                                           "scope": "bounded_grid_and_perturbation_set_only",
                                           "robustness_claimed": True,
                                           "reasons": ["no grid candidate is feasible on every scenario"],
                                           "closure": {}, "verdicts": {}}})
            continue
        x = {"dvx": score["dvx_vu"], "dvy": score["dvy_vu"]}
        verifications: list[dict] = []
        if config.verify:
            verifications.append(_verify_one(case, model, integrator, "nominal",
                                             x["dvx"], x["dvy"], verification_config))
            if kind == "risk_aware":
                worst = max((_score(case, model, integrator, x["dvx"] + ex, x["dvy"] + ey)
                             for ex, ey in scenarios), key=lambda r: r["squared_distance_du2"])
                verifications.append(_verify_one(case, model, integrator, "worst_case_scenario",
                                                 worst["dvx_vu"], worst["dvy_vu"], verification_config))
        arms.append({"kind": kind, "x": x, "score": score, "verifications": verifications,
                     "qualification": qualify_arm(kind=kind, case=case, x=x, score=score,
                                                  verifications=verifications, config=config,
                                                  grid=execution_config.grid)})
    nominal_score = arms[0]["score"]
    risk_score = arms[1]["score"] if arms[1]["score"] is not None else None
    comparison = {
        "same_candidate": bool(risk_score is not None
                               and (risk_score["dvx_vu"], risk_score["dvy_vu"])
                               == (nominal_score["dvx_vu"], nominal_score["dvy_vu"])),
        "nominal_objective_delta_risk_minus_nominal":
            (risk_score["nominal_objective"] - nominal_score["nominal_objective"])
            if risk_score else None,
        "robust_score_delta_risk_minus_nominal":
            (risk_score["robust_score"] - nominal_score["robust_score"]) if risk_score else None,
        "price_of_robustness_nominal_objective":
            (risk_score["nominal_objective"] - nominal_score["nominal_objective"])
            if risk_score else None,
    }
    return ComparisonReport(
        case_id=case.case_id, execution_config=execution_config.to_dict(),
        comparison_config=config.to_dict(), execution_digest=execution.digest,
        scenarios=tuple({"error_dvx_vu": ex, "error_dvy_vu": ey} for ex, ey in scenarios),
        candidates=tuple(candidates), arms=tuple(arms), comparison=comparison)


def write_comparison_report(report: ComparisonReport, out_dir: str | Path) -> Path:
    """Write ``comparison.json`` (sorted keys, trailing newline) into ``out_dir``."""
    path = Path(out_dir) / REPORT_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    return path


__all__ = [
    "ARM_KINDS", "ARTIFACT_KIND", "MOON_RADIUS_KM", "QUALIFICATION_STATUSES",
    "REPORT_FILENAME", "SCHEMA_VERSION", "TARGET_OFFSET_DU", "ComparisonConfig",
    "ComparisonError", "ComparisonReport", "compare_candidates", "qualify_arm",
    "write_comparison_report",
]
