"""Multi-fidelity promotion: screen cheaply, promote the best, report only the top rung (E28-01).

A promotion run is a ladder of stages over one registered case. The first
stage evaluates a seeded Latin-hypercube design at the cheapest fidelity;
each later stage re-evaluates only the previous stage's best candidates
(``promote_to_next`` of them, by the objective) at a strictly higher
fidelity. The winner is the best *observation* at the final stage -- a
low-fidelity score steers the search, it never stands as the result.

Budgets are pinned before any evaluation runs, in two currencies that must
both hold:

* ``max_evaluations`` -- a count cap for the stage, and
* ``compute_budget`` -- a cap in the evaluator's own compute units, guarded
  by ``cost_ceiling_per_eval``: the next evaluation is refused before it
  runs when ``spent + ceiling`` would exceed the budget. The ceiling is
  therefore a promise the caller makes about the stage's inputs (for the
  orbital case, :func:`~orbitopt.science.cases.orbital_j2.compute_ceiling`
  over the window bounds); an evaluation that breaks it, or reports a
  different compute kind, raises :class:`PromotionError` rather than letting
  a stage overspend silently.

This module needs ``numpy``/``scipy`` for the design, like the surrogate
subpackage, so :mod:`orbitopt.science` re-exports it on demand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
from scipy.stats.qmc import LatinHypercube

from orbitopt.optimization import canonical_digest

from .contract import check_domain, coerce_input
from .cost import timed
from .errors import FidelityMismatchError, PromotionError, SurrogateError
from .registry import ExperimentCase
from .surrogates.design import DesignWindow, design_window

__all__ = ["PromotionExperiment", "PromotionPlan", "PromotionStage", "StageCandidate", "StageSpec",
           "output_value", "position_miss", "run_promotion"]


@dataclass(frozen=True)
class StageSpec:
    """One pinned stage: a fidelity, both budget caps, and how many candidates it forwards.

    ``promote_to_next`` is the number of this stage's best candidates the
    next stage re-evaluates; it must be ``None`` exactly on the last stage
    of a plan (enforced by :class:`PromotionPlan`).
    """

    fidelity: str
    max_evaluations: int
    compute_budget: float
    compute_kind: str
    cost_ceiling_per_eval: float
    promote_to_next: int | None = None

    def __post_init__(self):
        if not self.fidelity:
            raise PromotionError("a stage needs a fidelity")
        if not isinstance(self.max_evaluations, int) or isinstance(self.max_evaluations, bool) \
                or self.max_evaluations < 1:
            raise PromotionError(f"stage {self.fidelity}: max_evaluations must be a positive integer, "
                                 f"got {self.max_evaluations!r}")
        if not math.isfinite(self.compute_budget) or self.compute_budget <= 0.0:
            raise PromotionError(f"stage {self.fidelity}: compute_budget must be positive, got {self.compute_budget!r}")
        if not self.compute_kind:
            raise PromotionError(f"stage {self.fidelity}: compute_kind must name the evaluator's compute units")
        if not math.isfinite(self.cost_ceiling_per_eval) or self.cost_ceiling_per_eval <= 0.0:
            raise PromotionError(f"stage {self.fidelity}: cost_ceiling_per_eval must be positive, "
                                 f"got {self.cost_ceiling_per_eval!r}")
        if self.cost_ceiling_per_eval > self.compute_budget:
            raise PromotionError(f"stage {self.fidelity}: one evaluation at its ceiling "
                                 f"({self.cost_ceiling_per_eval}) exceeds its whole compute budget "
                                 f"({self.compute_budget}); the stage could buy nothing")
        if self.promote_to_next is not None and (not isinstance(self.promote_to_next, int)
                                                 or isinstance(self.promote_to_next, bool)
                                                 or self.promote_to_next < 1):
            raise PromotionError(f"stage {self.fidelity}: promote_to_next must be a positive integer or None, "
                                 f"got {self.promote_to_next!r}")

    def to_dict(self) -> dict:
        return {"fidelity": self.fidelity, "max_evaluations": self.max_evaluations,
                "compute_budget": self.compute_budget, "compute_kind": self.compute_kind,
                "cost_ceiling_per_eval": self.cost_ceiling_per_eval, "promote_to_next": self.promote_to_next}


@dataclass(frozen=True)
class PromotionPlan:
    """An ascending ladder of pinned stages.

    One stage is a direct evaluation at that fidelity (the fine-only control
    in the benchmark); two or more stages are a promotion, forwarding the
    previous stage's best candidates upward.
    """

    stages: tuple[StageSpec, ...]

    def __post_init__(self):
        if not self.stages:
            raise PromotionError("a promotion plan needs at least one stage")
        fidelities = [stage.fidelity for stage in self.stages]
        if len(set(fidelities)) != len(fidelities):
            raise PromotionError(f"promotion stages must use distinct fidelities, got {fidelities}")
        for stage, following in zip(self.stages, self.stages[1:]):
            if stage.promote_to_next is None:
                raise PromotionError(f"stage {stage.fidelity} is not last but forwards nothing")
            if stage.promote_to_next > stage.max_evaluations:
                raise PromotionError(f"stage {stage.fidelity} forwards {stage.promote_to_next} candidates "
                                     f"from at most {stage.max_evaluations} evaluations")
        if self.stages[-1].promote_to_next is not None:
            raise PromotionError(f"last stage {self.stages[-1].fidelity} must forward nothing "
                                 f"(promote_to_next=None)")

    @property
    def total_compute_budget(self) -> float:
        """The sum of the stages' compute budgets."""
        return float(sum(stage.compute_budget for stage in self.stages))

    @property
    def total_max_evaluations(self) -> int:
        """The sum of the stages' evaluation caps."""
        return int(sum(stage.max_evaluations for stage in self.stages))

    def to_dict(self) -> dict:
        return {"stages": [stage.to_dict() for stage in self.stages]}


@dataclass(frozen=True)
class StageCandidate:
    """One evaluation in one stage: where it was bought, what it scored, and whether it was forwarded."""

    inputs_si: tuple[float, ...]
    outputs: Mapping[str, float]
    objective: float
    wall_s: float
    compute_magnitude: float
    promoted: bool = False

    def to_dict(self) -> dict:
        return {"inputs_si": list(self.inputs_si), "outputs": dict(self.outputs), "objective": self.objective,
                "wall_s": self.wall_s, "compute_magnitude": self.compute_magnitude, "promoted": self.promoted}


@dataclass(frozen=True)
class PromotionStage:
    """One stage as it ran: its pinned spec, what it spent, and its candidates ranked by objective."""

    spec: StageSpec
    spent: float
    wall_s: float
    stop_reason: str
    candidates: tuple[StageCandidate, ...] = ()

    @property
    def fidelity(self) -> str:
        return self.spec.fidelity

    @property
    def evaluations(self) -> int:
        return len(self.candidates)

    @property
    def best(self) -> StageCandidate:
        """The stage's lowest-objective candidate; ``IndexError`` when the stage bought nothing."""
        return self.candidates[0]

    def to_dict(self) -> dict:
        return {"spec": self.spec.to_dict(), "spent": self.spent, "wall_s": self.wall_s,
                "evaluations": self.evaluations, "stop_reason": self.stop_reason,
                "candidates": [c.to_dict() for c in self.candidates]}


@dataclass(frozen=True)
class PromotionExperiment:
    """A finished promotion: the plan as pinned, the stages as they ran, and the top-rung winner."""

    model_id: str
    contract_digest: str
    window: DesignWindow
    seed: int
    objective_name: str
    plan: PromotionPlan
    stages: tuple[PromotionStage, ...]

    @property
    def winner(self) -> StageCandidate:
        """The best observation at the final (highest) fidelity -- never a lower rung's score."""
        return self.stages[-1].best

    @property
    def total_spent(self) -> float:
        return float(sum(stage.spent for stage in self.stages))

    @property
    def total_evaluations(self) -> int:
        return int(sum(stage.evaluations for stage in self.stages))

    def digest(self) -> str:
        """``sha256:`` digest of the experiment document, wall times excluded so reruns agree."""
        document = self.to_dict()
        document["winner"]["wall_s"] = 0.0
        for stage in document["stages"]:
            stage["wall_s"] = 0.0
            for candidate in stage["candidates"]:
                candidate["wall_s"] = 0.0
        return "sha256:" + canonical_digest(document)

    def to_dict(self) -> dict:
        return {"model_id": self.model_id, "contract_digest": self.contract_digest,
                "window": self.window.to_dict(), "seed": self.seed, "objective_name": self.objective_name,
                "plan": self.plan.to_dict(), "stages": [stage.to_dict() for stage in self.stages],
                "winner": self.winner.to_dict(), "total_spent": self.total_spent,
                "total_evaluations": self.total_evaluations}

    def markdown(self) -> str:
        """The stages as a table: pinned budget, actual spend, best score, and the winner."""
        lines = [f"### Promotion on `{self.model_id}` (objective: {self.objective_name}, seed {self.seed})", "",
                 "| stage | fidelity | pinned budget | spent | evaluations | best objective | stop |",
                 "|---|---|---|---|---|---|---|"]
        for index, stage in enumerate(self.stages):
            best = "—" if not stage.candidates else f"{stage.candidates[0].objective:.6g}"
            lines.append(f"| {index + 1} | `{stage.fidelity}` | {stage.spec.compute_budget:.0f} "
                         f"{stage.spec.compute_kind} (≤{stage.spec.max_evaluations} evals) | {stage.spent:.0f} "
                         f"| {stage.evaluations} | {best} | {stage.stop_reason} |")
        lines.append("")
        lines.append(f"Winner at `{self.stages[-1].fidelity}`: objective {self.winner.objective:.6g} at "
                     f"inputs {tuple(round(v, 6) for v in self.winner.inputs_si)} "
                     f"(total spend {self.total_spent:.0f}, {self.total_evaluations} evaluations).")
        return "\n".join(lines)


def position_miss(target_xyz: Sequence[float], names: Sequence[str] = ("final_x", "final_y", "final_z")
                  ) -> Callable[[Mapping[str, float]], float]:
    """Objective: Euclidean distance from the outputs' position to a fixed target point."""
    target = tuple(float(v) for v in target_xyz)
    if len(target) != len(names) or len(set(names)) != len(names):
        raise PromotionError(f"position_miss needs one target coordinate per output name, got {len(target)} "
                             f"coordinates for {names}")

    def objective(outputs: Mapping[str, float]) -> float:
        return math.sqrt(sum((float(outputs[name]) - t) ** 2 for name, t in zip(names, target)))

    objective.__name__ = "position_miss"
    return objective


def output_value(name: str) -> Callable[[Mapping[str, float]], float]:
    """Objective: the value of one named output, minimised."""

    def objective(outputs: Mapping[str, float]) -> float:
        return float(outputs[name])

    objective.__name__ = f"output_value({name})"
    return objective


def run_promotion(experiment: ExperimentCase, plan: PromotionPlan,
                  objective: Callable[[Mapping[str, float]], float], *, window: DesignWindow | None = None,
                  seed: int = 0, objective_name: str | None = None) -> PromotionExperiment:
    """Run ``plan`` on ``experiment``: screen at the cheapest stage, promote the best, report the top rung.

    ``objective`` maps an evaluation's outputs (declared units) to a score to
    minimise. The first stage draws a seeded Latin hypercube of up to
    ``max_evaluations`` points; later stages re-evaluate the previous stage's
    top ``promote_to_next`` candidates, in ranked order, and stop early when
    a stage's evaluation cap or compute ceiling reserve runs out.
    """
    model = experiment.contract
    if not isinstance(plan, PromotionPlan):
        raise PromotionError("run_promotion needs a PromotionPlan")
    positions = {name: index for index, name in enumerate(model.fidelities)}
    unknown = [stage.fidelity for stage in plan.stages if stage.fidelity not in positions]
    if unknown:
        raise FidelityMismatchError(f"{model.model_id} declares no fidelity {unknown[0]!r}; ladder: "
                                    f"{', '.join(model.fidelities)}")
    order = [positions[stage.fidelity] for stage in plan.stages]
    if any(later <= earlier for earlier, later in zip(order, order[1:])):
        raise PromotionError(f"promotion stages must ascend the ladder, got "
                             f"{[stage.fidelity for stage in plan.stages]}")
    if window is None:
        window = design_window(experiment, 0.25)
    elif window.model_id != model.model_id:
        raise SurrogateError(f"window is for {window.model_id}, the case is {model.model_id}")
    if objective_name is None:
        objective_name = getattr(objective, "__name__", "objective")

    stages: list[PromotionStage] = []
    pool: list[tuple[float, ...]] | None = None  # ranked inputs forwarded to the next stage
    for index, spec in enumerate(plan.stages):
        if index == 0:
            cube = LatinHypercube(d=window.dimension, seed=int(seed)).random(spec.max_evaluations)
            pool = [tuple(float(v) for v in row) for row in window.denormalize(cube)]
        assert pool is not None
        candidates: list[StageCandidate] = []
        spent = 0.0
        wall = 0.0
        stop_reason = "pool exhausted"
        for inputs_si in pool:
            if len(candidates) >= spec.max_evaluations:
                stop_reason = "evaluation cap"
                break
            if spent + spec.cost_ceiling_per_eval > spec.compute_budget + 1e-12:
                stop_reason = "compute budget"
                break
            given: dict[str, float] = {}
            for column, name in enumerate(window.names):
                value = float(inputs_si[column])
                field = model.field(name)
                if field.kind == "integer":
                    value = round(value / field.si_scale) * field.si_scale
                given[name] = coerce_input(field, value)
            inputs_si = tuple(given[name] for name in window.names)
            evaluation, seconds = timed(lambda: experiment.evaluate(dict(given), spec.fidelity))
            if evaluation.compute.kind != spec.compute_kind:
                raise PromotionError(f"stage {spec.fidelity}: evaluator reported compute kind "
                                     f"{evaluation.compute.kind!r}, the pinned budget is in "
                                     f"{spec.compute_kind!r}")
            magnitude = float(evaluation.compute.magnitude)
            if magnitude > spec.cost_ceiling_per_eval + 1e-12:
                raise PromotionError(f"stage {spec.fidelity}: evaluation cost {magnitude} exceeds its pinned "
                                     f"ceiling {spec.cost_ceiling_per_eval}; the ceiling does not cover "
                                     f"this window")
            try:
                score = float(objective(dict(evaluation.outputs)))
            except (KeyError, TypeError, ValueError) as exc:
                raise PromotionError(f"objective {objective_name!r} refused outputs {dict(evaluation.outputs)}: "
                                     f"{exc}") from None
            if not math.isfinite(score):
                raise PromotionError(f"objective {objective_name!r} returned a non-finite score {score!r}")
            spent += magnitude
            wall += seconds
            candidates.append(StageCandidate(inputs_si=inputs_si, outputs=dict(evaluation.outputs),
                                             objective=score, wall_s=seconds, compute_magnitude=magnitude))
        else:
            stop_reason = "pool exhausted"
        if not candidates:
            raise PromotionError(f"stage {spec.fidelity} bought no evaluations "
                                 f"({stop_reason}); nothing to promote or report")
        candidates.sort(key=lambda candidate: candidate.objective)  # stable: ties keep evaluation order
        if spec.promote_to_next is not None:
            forwarded = candidates[:spec.promote_to_next]
            promoted = {candidate.inputs_si for candidate in forwarded}
            candidates = tuple(
                StageCandidate(inputs_si=c.inputs_si, outputs=c.outputs, objective=c.objective,
                               wall_s=c.wall_s, compute_magnitude=c.compute_magnitude,
                               promoted=c.inputs_si in promoted)
                for c in candidates)
            pool = [candidate.inputs_si for candidate in forwarded]
        else:
            candidates = tuple(candidates)
            pool = None
        stages.append(PromotionStage(spec=spec, spent=spent, wall_s=wall, stop_reason=stop_reason,
                                     candidates=tuple(candidates)))
    return PromotionExperiment(model_id=model.model_id, contract_digest=model.digest, window=window,
                               seed=int(seed), objective_name=objective_name, plan=plan,
                               stages=tuple(stages))
