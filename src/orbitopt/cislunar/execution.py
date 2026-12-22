"""Deterministic cislunar execution (E18-03).

Composes the frozen E18-01 reference case and the E18-02 mission-plan IR
into one replayable run:

* **candidate generation** -- an E14 Optimization IR problem over a bounded
  discrete velocity-perturbation grid, solved by the deterministic
  ``orbitopt.enumeration`` solver through a tool that propagates the
  reference case. The objective is the squared distance of the final
  position from a declared target; the constraint bounds Jacobi drift.
* **propagation** -- the best candidate, propagated with the reference
  case's pinned integrator and tolerances, scored on its frozen observables.
* **model comparison** -- the same arc propagated by a second integrator
  (RK45) at the same tolerances; agreement is reported against the frozen
  observable tolerances, never asserted.
* **sensitivity sweep** -- an E15 space-filling design (Latin hypercube by
  default, seeded, paid for out of a :class:`SamplingBudget` before it is
  drawn) over the perturbation bounds, propagated and summarised.
* **reporting** -- a schema-versioned :class:`ExecutionReport` whose digest
  is a canonical hash of its content. No timestamps, no wall-clock fields:
  the same plan, case and config produce byte-identical output.

The core imports no Qt and no solver backend beyond what the registry
loads on demand. The CLI and the Workbench wrapper both call
:func:`run_execution`; neither re-implements a stage.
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
from orbitopt.mission.plan import (
    Binding,
    MissionPlan,
    OutputDecl,
    Stage,
    validate_plan,
)
from orbitopt.optimization import (
    Budget,
    Constraint,
    Objective,
    OptimizationProblem,
    Parameter,
    ToolCall,
    Variable,
    canonical_digest,
    default_registry,
    validate_problem,
)
from orbitopt.science.design import SamplingBudget
from orbitopt.science.errors import DesignError
from orbitopt.science.sampling import SAMPLERS, space_filling_metrics, validate_sampler

SCHEMA_VERSION = "1.0"
ARTIFACT_KIND = "cislunar_execution"
REPORT_FILENAME = "execution.json"

#: Moon mean radius (km), the altitude datum for ``perilune_altitude_km``.
#: Same value as ``orbitopt.scenes.builders.mission_timeline.MOON_RADIUS_KM``; kept here
#: so the execution core never imports the viz layer.
MOON_RADIUS_KM = 1737.4

#: Tool ids the executor supports, in stage order.
EXECUTOR_TOOLS = frozenset({
    "cislunar.candidates.v1", "cislunar.propagate.v1", "cislunar.compare.v1",
    "cislunar.sweep.v1", "cislunar.report.v1",
})
#: Stage kinds, in the order a plan must declare them.
STAGE_KINDS = ("candidate_generation", "propagation", "model_comparison",
               "sensitivity", "reporting")
DEFAULT_SOLVER_ID = "orbitopt.enumeration"
COMPARISON_METHOD = "RK45"
TARGET_OFFSET_DU = (0.001, 0.0015)
"""Declared target offset from the L4 position, in (x, y) DU."""


class ExecutionError(ValueError):
    """A plan, config or stage outcome the executor refuses."""


@dataclass(frozen=True)
class ExecutionConfig:
    """Everything about a run that is not the reference case or the plan."""

    seed: int = 0
    grid: tuple[float, ...] = (-0.002, -0.001, 0.0, 0.001, 0.002)
    """Velocity-perturbation choices (VU) for each of dvx, dvy."""
    sweep_n: int = 8
    sweep_sampler: str = "lhs"
    sweep_bounds: tuple[tuple[float, float], tuple[float, float]] = ((-0.002, 0.002), (-0.002, 0.002))
    solver_id: str = DEFAULT_SOLVER_ID
    jacobi_drift_limit: float = 1e-6
    """Hard constraint on |C_final - C_initial| for a candidate (dimensionless)."""

    def __post_init__(self):
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise ExecutionError(f"seed: expected an int, got {self.seed!r}")
        if not isinstance(self.grid, (tuple, list)) or not self.grid:
            raise ExecutionError("grid: expected a non-empty tuple of velocity choices")
        grid = tuple(float(v) for v in self.grid)
        if any(not math.isfinite(v) for v in grid) or len(set(grid)) != len(grid):
            raise ExecutionError(f"grid: choices must be finite and distinct, got {self.grid!r}")
        object.__setattr__(self, "grid", tuple(sorted(grid)))
        if not isinstance(self.sweep_n, int) or isinstance(self.sweep_n, bool) or self.sweep_n < 1:
            raise ExecutionError(f"sweep_n: expected a positive int, got {self.sweep_n!r}")
        try:
            validate_sampler(self.sweep_sampler)
        except DesignError as exc:
            raise ExecutionError(str(exc)) from None
        if len(self.sweep_bounds) != 2 or any(
                len(b) != 2 or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in b)
                or not b[0] < b[1] for b in self.sweep_bounds):
            raise ExecutionError(f"sweep_bounds: expected two (lower, upper) pairs, got {self.sweep_bounds!r}")
        if not self.jacobi_drift_limit > 0.0:
            raise ExecutionError(f"jacobi_drift_limit: must be > 0, got {self.jacobi_drift_limit!r}")
        if not self.solver_id:
            raise ExecutionError("solver_id: expected a non-empty string")

    def to_dict(self) -> dict:
        return {"seed": self.seed, "grid": list(self.grid), "sweep_n": self.sweep_n,
                "sweep_sampler": self.sweep_sampler,
                "sweep_bounds": [list(b) for b in self.sweep_bounds],
                "solver_id": self.solver_id, "jacobi_drift_limit": self.jacobi_drift_limit}


@dataclass(frozen=True)
class ExecutionReport:
    """One executed plan: every stage's evidence, plus a content digest."""

    case_id: str
    plan_id: str
    plan_digest: str
    config: Mapping[str, Any]
    stages: tuple[str, ...]
    candidate: Mapping[str, Any]
    propagation: Mapping[str, Any]
    model_comparison: Mapping[str, Any]
    sweep: Mapping[str, Any]
    checks: tuple[Mapping[str, Any], ...]
    digest: str = ""

    def __post_init__(self):
        object.__setattr__(self, "stages", tuple(self.stages))
        object.__setattr__(self, "checks", tuple(self.checks))
        if not self.digest:
            object.__setattr__(self, "digest", self.compute_digest())

    def compute_digest(self) -> str:
        body = self.to_dict()
        body.pop("digest", None)
        return canonical_digest(body)

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "artifact_kind": ARTIFACT_KIND,
                "case_id": self.case_id, "plan_id": self.plan_id, "plan_digest": self.plan_digest,
                "config": dict(self.config), "stages": list(self.stages),
                "candidate": dict(self.candidate), "propagation": dict(self.propagation),
                "model_comparison": dict(self.model_comparison), "sweep": dict(self.sweep),
                "checks": [dict(c) for c in self.checks], "digest": self.digest}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ExecutionReport":
        if data.get("schema_version") != SCHEMA_VERSION or data.get("artifact_kind") != ARTIFACT_KIND:
            raise ExecutionError(
                f"execution report has schema_version={data.get('schema_version')!r} "
                f"artifact_kind={data.get('artifact_kind')!r}; expected {SCHEMA_VERSION!r} / {ARTIFACT_KIND!r}")
        report = cls(case_id=data["case_id"], plan_id=data["plan_id"], plan_digest=data["plan_digest"],
                     config=data["config"], stages=tuple(data["stages"]), candidate=data["candidate"],
                     propagation=data["propagation"], model_comparison=data["model_comparison"],
                     sweep=data["sweep"], checks=tuple(data["checks"]), digest=data.get("digest", ""))
        if report.digest != report.compute_digest():
            raise ExecutionError("execution report digest does not match its content")
        return report


def build_default_plan(case_id: str = "e18-01-earth-moon-cr3bp-v1") -> MissionPlan:
    """The canonical five-stage plan the executor runs by default."""
    return MissionPlan(
        id="e18-03-cislunar-execution", version="1.0.0",
        stages=(
            Stage("candidates", "candidate_generation", tool_id="cislunar.candidates.v1",
                  outputs=(OutputDecl("candidate_state", "state_vector"),)),
            Stage("propagate", "propagation", tool_id="cislunar.propagate.v1", depends_on=("candidates",),
                  inputs=(Binding("initial", "state_vector", "stage", "candidates", "candidate_state"),),
                  outputs=(OutputDecl("trajectory", "trajectory"), OutputDecl("observables", "observables"))),
            Stage("compare", "model_comparison", tool_id="cislunar.compare.v1", depends_on=("propagate",),
                  inputs=(Binding("trajectory", "trajectory", "stage", "propagate", "trajectory"),),
                  outputs=(OutputDecl("comparison", "comparison"),)),
            Stage("sweep", "sensitivity", tool_id="cislunar.sweep.v1", depends_on=("propagate",),
                  inputs=(Binding("trajectory", "trajectory", "stage", "propagate", "trajectory"),),
                  outputs=(OutputDecl("sweep", "sweep"),)),
            Stage("report", "reporting", tool_id="cislunar.report.v1",
                  depends_on=("propagate", "compare", "sweep"),
                  inputs=(Binding("observables", "observables", "stage", "propagate", "observables"),
                          Binding("comparison", "comparison", "stage", "compare", "comparison"),
                          Binding("sweep", "sweep", "stage", "sweep", "sweep")),
                  outputs=(OutputDecl("report", "execution_report"),)),
        ),
        metadata={"reference_case_id": case_id},
    )


def validate_plan_for_execution(plan: MissionPlan) -> None:
    """Refuse a plan the executor cannot run: invalid, or not the five stages in order."""
    errors = validate_plan(plan, supported_tools=EXECUTOR_TOOLS)
    if errors:
        raise ExecutionError("invalid mission plan:\n" + "\n".join(f"  {e}" for e in errors))
    kinds = tuple(stage.kind for stage in plan.stages)
    if kinds != STAGE_KINDS:
        raise ExecutionError(f"plan stages must be {STAGE_KINDS} in order, got {kinds}")


def _model(case: CislunarReferenceCase) -> CR3BPModel:
    return CR3BPModel(system_from_preset(case.system.preset_id))


#: Evenly spaced output samples over the interval. Observables that are an
#: extremum over the arc (the perilune) are taken on this grid, not on the
#: solver's accepted steps, which can straddle the closest approach by tens
#: of km. ``t_eval`` does not change the solver's steps or the final state.
OBSERVABLE_NODES = 1001


def _integrator(case: CislunarReferenceCase, *, method: str | None = None,
                rtol: float | None = None, atol: float | None = None) -> CR3BPIntegrator:
    tol = case.tolerances
    return CR3BPIntegrator(method or tol.integrator_method, rtol=tol.integrator_rtol if rtol is None else rtol,
                           atol=tol.integrator_atol if atol is None else atol, nodes=OBSERVABLE_NODES)


def _perturbed(case: CislunarReferenceCase, dvx: float, dvy: float) -> tuple:
    state = list(case.initial_state.state)
    state[3] += dvx
    state[4] += dvy
    return tuple(state)


def _observables(case: CislunarReferenceCase, model: CR3BPModel, initial: Sequence[float],
                 trajectory) -> dict:
    final = tuple(float(v) for v in trajectory.states[-1])
    c_initial = jacobi_constant(initial, model.mu)
    c_final = jacobi_constant(final, model.mu)
    r2_min_du = min(model.primary_distances(tuple(state[:3]))[1] for state in trajectory.states)
    perilune_km = r2_min_du * case.system.du_km - MOON_RADIUS_KM
    speed = math.sqrt(sum(v * v for v in final[3:]))
    if speed == 0.0:
        fpa = None
    else:
        rel_pos = (final[0] + case.system.mu, final[1], final[2])
        norm = math.sqrt(sum(v * v for v in rel_pos))
        radial = sum(final[3 + i] * rel_pos[i] for i in range(3)) / (speed * norm)
        fpa = math.degrees(math.asin(max(-1.0, min(1.0, radial))))
    return {"final_state": list(final), "jacobi_constant": c_final,
            "jacobi_drift": abs(c_final - c_initial),
            "perilune_altitude_km": perilune_km, "entry_fpa_deg": fpa,
            "nodes": len(trajectory.times_tu), "method": trajectory.method,
            "t_start_tu": trajectory.times_tu[0], "t_end_tu": trajectory.times_tu[-1]}


def _target(case: CislunarReferenceCase) -> tuple[float, float]:
    x, y, *_ = case.initial_state.state
    return (x + TARGET_OFFSET_DU[0], y + TARGET_OFFSET_DU[1])


def build_candidate_problem(case: CislunarReferenceCase, config: ExecutionConfig) -> OptimizationProblem:
    """The bounded E14 subproblem: pick the grid perturbation closest to the target."""
    tx, ty = _target(case)
    problem = OptimizationProblem(
        id="e18-03-candidate-targeting", title="Cislunar candidate targeting",
        variables=(Variable("dvx", kind="discrete", choices=config.grid),
                   Variable("dvy", kind="discrete", choices=config.grid)),
        parameters=(Parameter("target_x", tx), Parameter("target_y", ty)),
        objectives=(Objective("squared_distance_du2",
                              ToolCall("cislunar.targeting.v1", {"dvx": "dvx", "dvy": "dvy"},
                                       {"target_x": tx, "target_y": ty}, output="squared_distance_du2")),),
        constraints=(Constraint("jacobi_drift",
                                ToolCall("cislunar.targeting.v1", {"dvx": "dvx", "dvy": "dvy"},
                                         {"target_x": tx, "target_y": ty}, output="jacobi_drift"),
                                "<=", config.jacobi_drift_limit),),
        budget=Budget(max_evaluations=len(config.grid) ** 2),
        metadata={"case_id": case.case_id},
    )
    if errors := validate_problem(problem):
        raise ExecutionError("candidate problem is invalid:\n" + "\n".join(f"  {e}" for e in errors))
    return problem


def _targeting_tool(case: CislunarReferenceCase, model: CR3BPModel, integrator: CR3BPIntegrator):
    cache: dict[tuple[float, float], dict] = {}

    def targeting(dvx: float, dvy: float, *, target_x: float, target_y: float) -> dict:
        key = (float(dvx), float(dvy))
        if key not in cache:
            initial = _perturbed(case, *key)
            traj = integrator.propagate(model, initial, case.interval.t_start_tu, case.interval.t_end_tu)
            final = traj.states[-1]
            cache[key] = {
                "squared_distance_du2": (final[0] - target_x) ** 2 + (final[1] - target_y) ** 2,
                "jacobi_drift": abs(jacobi_constant(final, model.mu) - jacobi_constant(initial, model.mu)),
            }
        return cache[key]

    return targeting


def _solve_candidates(case: CislunarReferenceCase, config: ExecutionConfig,
                      model: CR3BPModel, integrator: CR3BPIntegrator) -> dict:
    problem = build_candidate_problem(case, config)
    registry = default_registry()
    try:
        solver = registry.get(config.solver_id)
    except KeyError as exc:
        raise ExecutionError(f"unknown solver {config.solver_id!r}") from exc
    result = solver.solve(
        problem, budget=Budget(max_evaluations=len(config.grid) ** 2), seed=config.seed,
        tools={"cislunar.targeting.v1": _targeting_tool(case, model, integrator)})
    if result.termination.value == "error" or not result.x:
        raise ExecutionError(f"candidate solve failed: {result.message or result.termination.value}")
    if not (result.solver_converged and result.constraints_satisfied):
        raise ExecutionError(
            f"candidate solve is not converged/feasible: converged={result.solver_converged} "
            f"constraints_satisfied={result.constraints_satisfied} ({result.message})")
    return {"problem_id": problem.id, "problem_digest": problem.digest(), "solver_id": result.solver_id,
            "termination": result.termination.value, "solver_converged": result.solver_converged,
            "constraints_satisfied": result.constraints_satisfied, "evaluations": result.evaluations,
            "x": {name: float(value) for name, value in result.x.items()},
            "objective_values": {name: float(value) for name, value in result.objective_values.items()}}


def _run_sweep(case: CislunarReferenceCase, config: ExecutionConfig,
               model: CR3BPModel, integrator: CR3BPIntegrator) -> dict:
    # E15 discipline: pay for the design before drawing it.
    budget = SamplingBudget(max_evaluations=config.sweep_n).reserve(config.sweep_n)
    unit_points = SAMPLERS[config.sweep_sampler](config.sweep_n, 2, config.seed)
    rows = []
    for point in unit_points:
        dv = tuple(lo + u * (hi - lo) for u, (lo, hi) in zip(point, config.sweep_bounds))
        initial = _perturbed(case, *dv)
        traj = integrator.propagate(model, initial, case.interval.t_start_tu, case.interval.t_end_tu)
        obs = _observables(case, model, initial, traj)
        rows.append({"unit_point": list(point), "dvx_vu": dv[0], "dvy_vu": dv[1],
                     "final_state": obs["final_state"], "jacobi_constant": obs["jacobi_constant"],
                     "jacobi_drift": obs["jacobi_drift"],
                     "perilune_altitude_km": obs["perilune_altitude_km"],
                     "entry_fpa_deg": obs["entry_fpa_deg"]})
    metrics = space_filling_metrics(unit_points)
    drifts = [r["jacobi_drift"] for r in rows]
    displacements = [math.dist(r["final_state"][:3], case.initial_state.state[:3]) for r in rows]
    return {"sampler": config.sweep_sampler, "seed": config.seed, "n": len(rows),
            "budget": budget.to_dict(), "metrics": metrics.to_dict(), "rows": rows,
            "summary": {"jacobi_drift_min": min(drifts), "jacobi_drift_max": max(drifts),
                        "final_displacement_du_min": min(displacements),
                        "final_displacement_du_max": max(displacements),
                        "final_displacement_du_mean": sum(displacements) / len(displacements)}}


def run_execution(plan: MissionPlan | None = None, config: ExecutionConfig | None = None,
                  case: CislunarReferenceCase | None = None) -> ExecutionReport:
    """Run the five stages in plan order and return the sealed report.

    Deterministic: no clocks, no unseeded randomness. Two calls with the
    same arguments produce equal reports (and byte-identical files)."""
    config = config or ExecutionConfig()
    if case is None:
        try:
            case = reference_case()
        except CislunarReferenceError as exc:
            raise ExecutionError(f"reference case refused: {exc}") from None
    plan = plan or build_default_plan(case.case_id)
    validate_plan_for_execution(plan)
    order = plan.topological_order()
    if tuple(order) != tuple(s.id for s in plan.stages):
        raise ExecutionError(f"plan topological order {order} is not declaration order")

    model = _model(case)
    integrator = _integrator(case)
    candidate = _solve_candidates(case, config, model, integrator)
    initial = _perturbed(case, candidate["x"]["dvx"], candidate["x"]["dvy"])
    traj = integrator.propagate(model, initial, case.interval.t_start_tu, case.interval.t_end_tu)
    propagation = _observables(case, model, initial, traj)

    alt = _integrator(case, method=COMPARISON_METHOD)
    alt_traj = alt.propagate(model, initial, case.interval.t_start_tu, case.interval.t_end_tu)
    alt_obs = _observables(case, model, initial, alt_traj)
    final_tol = case.observable("final_state").tolerance
    jacobi_tol = case.observable("jacobi_constant").tolerance
    max_final_diff = max(abs(a - b) for a, b in zip(propagation["final_state"], alt_obs["final_state"]))
    model_comparison = {
        "reference": {"method": propagation["method"], "rtol": case.tolerances.integrator_rtol,
                      "atol": case.tolerances.integrator_atol},
        "comparison": {"method": COMPARISON_METHOD, "rtol": case.tolerances.integrator_rtol,
                       "atol": case.tolerances.integrator_atol},
        "max_final_state_diff": max_final_diff,
        "final_state_tolerance": final_tol,
        "jacobi_constant_diff": abs(propagation["jacobi_constant"] - alt_obs["jacobi_constant"]),
        "jacobi_constant_tolerance": jacobi_tol,
        "perilune_altitude_diff_km": abs(propagation["perilune_altitude_km"] - alt_obs["perilune_altitude_km"]),
        "within_tolerances": bool(max_final_diff <= final_tol
                                  and abs(propagation["jacobi_constant"] - alt_obs["jacobi_constant"]) <= jacobi_tol),
    }
    sweep = _run_sweep(case, config, model, integrator)

    def check(name, passed, observed, tolerance):
        return {"name": name, "passed": bool(passed), "observed": observed, "tolerance": tolerance}

    checks = (
        check("candidate_converged_and_feasible", candidate["solver_converged"] and candidate["constraints_satisfied"],
              candidate["termination"], None),
        check("propagation_jacobi_drift", propagation["jacobi_drift"] <= case.tolerances.jacobi_drift,
              propagation["jacobi_drift"], case.tolerances.jacobi_drift),
        check("model_comparison_within_tolerances", model_comparison["within_tolerances"],
              model_comparison["max_final_state_diff"], final_tol),
        check("sweep_jacobi_drift", sweep["summary"]["jacobi_drift_max"] <= case.tolerances.jacobi_drift,
              sweep["summary"]["jacobi_drift_max"], case.tolerances.jacobi_drift),
    )
    return ExecutionReport(case_id=case.case_id, plan_id=plan.id, plan_digest=plan.digest(),
                           config=config.to_dict(), stages=tuple(stage.id for stage in plan.stages),
                           candidate=candidate, propagation=propagation,
                           model_comparison=model_comparison, sweep=sweep, checks=checks)


def write_execution_report(report: ExecutionReport, out_dir: str | Path) -> Path:
    """Write ``execution.json`` (sorted keys, trailing newline) into ``out_dir``; return its path.

    E31-01: published atomically, so an interrupted write never leaves a
    truncated report behind a previous good one.
    """
    from orbitopt.runtime.execution import atomic_write_json

    return atomic_write_json(Path(out_dir) / REPORT_FILENAME, report.to_dict(),
                             indent=2, sort_keys=True, allow_nan=False)


__all__ = [
    "ARTIFACT_KIND", "COMPARISON_METHOD", "DEFAULT_SOLVER_ID", "EXECUTOR_TOOLS", "MOON_RADIUS_KM",
    "REPORT_FILENAME", "SCHEMA_VERSION", "STAGE_KINDS", "ExecutionConfig", "ExecutionError",
    "ExecutionReport", "build_candidate_problem", "build_default_plan", "run_execution",
    "validate_plan_for_execution", "write_execution_report",
]
