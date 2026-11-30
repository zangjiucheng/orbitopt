"""Initial designs for the science contract (E15-02): a space-filling plan, paid for before it is drawn.

An ``InitialDesign`` is a set of contract inputs spread over the input box of
one registered case, produced by a named sampler at a named seed, with its
space-filling metrics measured. Two rules make it usable as evidence rather
than as a hint.

*The budget is spent up front.* :func:`plan_initial_design` takes a
:class:`SamplingBudget` (or reads one off an E14C-05 evaluation meter) and
refuses the whole design before a single point is generated when the remaining
allowance cannot pay for all of it. A design is never partially affordable.

*The design is reproducible and bound to its contract.* A design replays from
``(sampler, n, dims, seed)``, records the contract digest it was planned
against, and is stored as a content-addressed artifact like a run record, so a
campaign can cite the design its points came from.

Mapping is deliberately plain: each bounded contract input is stretched over
its declared range by one coordinate of a point in the unit cube, integers are
rounded inside their bounds, and every point goes through the same unit and
domain boundary :func:`orbitopt.science.run_experiment` uses. Inputs with an
open bound are refused rather than given an invented range.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from typing import Any, Mapping

from orbitopt.agent.experiments.store import ArtifactStore
from orbitopt.optimization import canonical_digest, schema_errors

from .contract import check_domain, coerce_input, to_si
from .errors import (ContractError, DesignError, FidelityMismatchError, MalformedDesignError, ReferenceDisagreementError,
                     SamplingBudgetExceededError, UnitMismatchError, UnknownCaseError)
from .record import GivenInput, SimulationRun, provenance, run_experiment
from .registry import REGISTRY, ExperimentCase
from .sampling import SAMPLERS, SpaceFillingMetrics, space_filling_metrics, validate_sampler

DESIGN_SCHEMA_VERSION = "1.0"
DESIGN_SCHEMA = "scientific-design-1.0.json"
DESIGN_FORMAT = "orbitopt.science.design"

POINTS_PER_DIMENSION = 8
"""Default design size: this many points per input dimension, clamped between the bounds below."""
MIN_DEFAULT_POINTS = 16
MAX_DEFAULT_POINTS = 128

REFUSALS = (ContractError, UnitMismatchError, FidelityMismatchError, ReferenceDisagreementError)


def default_points(dims: int) -> int:
    """The point count a design uses when the caller names none: ``POINTS_PER_DIMENSION`` per dimension."""
    if not isinstance(dims, int) or isinstance(dims, bool) or dims < 1:
        raise DesignError(f"cannot size a design for {dims!r} dimensions", ["dims must be a positive integer"])
    return max(MIN_DEFAULT_POINTS, min(MAX_DEFAULT_POINTS, POINTS_PER_DIMENSION * dims))


@dataclass(frozen=True)
class SamplingBudget:
    """What a design may spend: ``max_evaluations`` model runs, of which ``spent`` are already gone.

    This is the science side of the E14C-05 evaluation budget: one model
    evaluation costs one design point, so a design that cannot be paid for in
    full is not planned at all. :meth:`from_meter` reads the same two numbers
    off an :class:`orbitopt.agent.runtime.loop.EvaluationMeter`.
    """

    max_evaluations: int
    spent: int = 0

    def __post_init__(self) -> None:
        for name, value in (("max_evaluations", self.max_evaluations), ("spent", self.spent)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise DesignError(f"a sampling budget needs a non-negative integer {name}", [f"{name} = {value!r}"])
        if self.spent > self.max_evaluations:
            raise DesignError("a sampling budget cannot have spent more than it allows",
                              [f"spent = {self.spent} > max_evaluations = {self.max_evaluations}"])

    @property
    def remaining(self) -> int:
        """Evaluations left for a design."""
        return self.max_evaluations - self.spent

    def reserve(self, points: int) -> "SamplingBudget":
        """The budget after paying for ``points`` evaluations; refuses when it cannot cover all of them.

        Nothing has been generated or run when this raises, which is the point:
        an unaffordable design is rejected before it is drawn.
        """
        if not isinstance(points, int) or isinstance(points, bool) or points < 1:
            raise DesignError(f"cannot reserve {points!r} evaluations", ["points must be a positive integer"])
        if points > self.remaining:
            raise SamplingBudgetExceededError(f"a design of {points} points does not fit the sampling budget",
                                             [f"{points} points requested",
                                              f"{self.remaining} of {self.max_evaluations} evaluations left"])
        return replace(self, spent=self.spent + points)

    def to_dict(self) -> dict:
        return {"max_evaluations": self.max_evaluations, "spent": self.spent, "remaining": self.remaining}

    @classmethod
    def from_meter(cls, meter: Any) -> "SamplingBudget":
        """The budget an evaluation meter states: its ``allowance`` and what it has ``count``.

        Anything with those two attributes works, so an E14C-05 meter and a test
        stub are the same caller here.
        """
        missing = [name for name in ("allowance", "count") if not hasattr(meter, name)]
        if missing:
            raise DesignError(f"{type(meter).__name__} is not an evaluation meter",
                              [f"no attribute {name!r}" for name in missing])
        try:
            return cls(max_evaluations=int(meter.allowance), spent=int(meter.count))
        except (TypeError, ValueError) as exc:
            raise DesignError(f"{type(meter).__name__} does not state an integer budget", [str(exc)]) from None


@dataclass(frozen=True)
class DesignPoint:
    """One design point: its coordinates in the unit cube and the contract inputs they map to."""

    unit_point: tuple[float, ...]
    inputs: tuple[GivenInput, ...]

    @property
    def by_name(self) -> dict[str, GivenInput]:
        """The mapped inputs keyed by contract field name."""
        return {given.name: given for given in self.inputs}

    def to_dict(self) -> dict:
        return {"unit_point": list(self.unit_point), "inputs": {g.name: g.to_dict() for g in self.inputs}}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DesignPoint":
        """One schema-valid point dict; no re-validation."""
        return cls(unit_point=tuple(data["unit_point"]),
                   inputs=tuple(GivenInput(name, **given) for name, given in data["inputs"].items()))


@dataclass(frozen=True)
class InitialDesign:
    """A planned initial design for one contract: its points, its metrics, and what it costs to run.

    ``contract_digest`` binds the design to the contract version whose bounds it
    was mapped onto, and :meth:`digest` hashes everything but ``provenance``, so
    two machines planning the same design agree on its identity.
    """

    model_id: str
    contract_digest: str
    sampler: str
    seed: int | None
    fidelity: str
    points: tuple[DesignPoint, ...]
    metrics: SpaceFillingMetrics
    budget: SamplingBudget
    points_charged: int
    provenance: Mapping[str, str]
    design_id: str | None = None

    @property
    def n(self) -> int:
        """Points in the design."""
        return len(self.points)

    @property
    def dims(self) -> int:
        """Input dimensions the design spans."""
        return len(self.points[0].unit_point) if self.points else 0

    @property
    def unit_points(self) -> tuple[tuple[float, ...], ...]:
        """The design's coordinates in the unit cube, in design order."""
        return tuple(point.unit_point for point in self.points)

    def to_dict(self) -> dict:
        return {"schemaVersion": DESIGN_SCHEMA_VERSION, "format": DESIGN_FORMAT, "model_id": self.model_id,
                "contract_digest": self.contract_digest, "sampler": self.sampler, "seed": self.seed,
                "fidelity": self.fidelity, "metrics": self.metrics.to_dict(), "budget": self.budget.to_dict(),
                "points_charged": self.points_charged, "provenance": dict(self.provenance),
                "points": [p.to_dict() for p in self.points]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], design_id: str | None = None) -> "InitialDesign":
        """Parse a schema-valid design dict; ``design_id`` is kept as read, not derived."""
        return cls(model_id=data["model_id"], contract_digest=data["contract_digest"], sampler=data["sampler"],
                   seed=data["seed"], fidelity=data["fidelity"],
                   points=tuple(DesignPoint.from_dict(p) for p in data["points"]),
                   metrics=SpaceFillingMetrics.from_dict(data["metrics"]),
                   budget=SamplingBudget(data["budget"]["max_evaluations"], data["budget"]["spent"]),
                   points_charged=data["points_charged"], provenance=dict(data["provenance"]), design_id=design_id)

    def digest(self) -> str:
        """``sha256:`` digest of the design's content at the IR's 12 significant digits, provenance excluded."""
        body = self.to_dict()
        body.pop("provenance")
        return "sha256:" + canonical_digest(body)

    def validate(self) -> list[str]:
        """Schema problems of the dict form, one line each; empty when the design is well-formed."""
        return [f"{e.path}: {e.message}" for e in schema_errors(self.to_dict(), DESIGN_SCHEMA)]


def plan_initial_design(experiment: ExperimentCase | str, sampler: str = "lhs", n: int | None = None, *,
                        seed: int | None = 0, budget: SamplingBudget | Any,
                        fidelity: str | None = None) -> InitialDesign:
    """Plan a space-filling initial design for one case, paying for it from ``budget`` first.

    ``experiment`` is a registered case or its model id; ``n`` defaults to
    :func:`default_points` for the contract's input dimension; ``budget`` is a
    :class:`SamplingBudget` or any evaluation meter with ``allowance`` and
    ``count``. The budget is reserved before the sampler runs, and the returned
    design records the budget it was drawn against and what it charged.
    """
    case = experiment if isinstance(experiment, ExperimentCase) else _case_of(experiment)
    validate_sampler(sampler)
    model = case.contract
    if fidelity is None:
        fidelity = model.fidelities[0]
    if fidelity not in model.fidelities:
        raise FidelityMismatchError(f"{model.model_id} declares no fidelity {fidelity!r}; ladder: "
                                    f"{', '.join(model.fidelities)}")
    dims = len(model.inputs)
    if n is None:
        n = default_points(dims)
    allowance = budget if isinstance(budget, SamplingBudget) else SamplingBudget.from_meter(budget)
    allowance.reserve(n)
    unit_points = SAMPLERS[sampler](n, dims, seed)
    return InitialDesign(model_id=model.model_id, contract_digest=model.digest, sampler=sampler, seed=seed,
                         fidelity=fidelity,
                         points=tuple(DesignPoint(p, _mapped_inputs(model, p)) for p in unit_points),
                         metrics=space_filling_metrics(unit_points), budget=allowance, points_charged=n,
                         provenance=provenance())


def store_design(design: InitialDesign, store: ArtifactStore) -> InitialDesign:
    """Validate and store ``design`` as an artifact, and return it with the artifact id.

    The id is the digest of the stored bytes, like a run record's; the design's
    own :meth:`~InitialDesign.digest` ignores provenance and so is the number to
    compare two designs with.
    """
    validate_sampler(design.sampler)
    problems = design.validate()
    if problems:
        raise MalformedDesignError("design does not match scientific-design-1.0", problems)
    blob = json.dumps(design.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return replace(design, design_id=store.put(blob))


def load_design(store: ArtifactStore, design_id: str) -> InitialDesign:
    """Read ``design_id`` back from the store (bytes verified) and parse it; ``MalformedDesignError`` when broken."""
    document = store.get_json(design_id)
    problems = [f"{e.path}: {e.message}" for e in schema_errors(document, DESIGN_SCHEMA)]
    if problems:
        raise MalformedDesignError(f"artifact {design_id} is not a scientific design", problems)
    return InitialDesign.from_dict(document, design_id=design_id)


@dataclass(frozen=True)
class DesignSweep:
    """What running a design produced: the runs it got away with, and the points the contract refused."""

    runs: tuple[SimulationRun, ...]
    refused: tuple[tuple[int, str], ...]

    @property
    def charged(self) -> int:
        """Evaluations actually spent: a point the contract refused cost nothing, because no model ran."""
        return len(self.runs)


def evaluate_design(design: InitialDesign, store: ArtifactStore, *, meter: Any = None,
                    verify: bool = False) -> DesignSweep:
    """Run every point of ``design`` through the experiment contract, charging one evaluation each.

    With a ``meter`` (an E14C-05 evaluation meter, or anything with
    ``allowance`` and ``count``) the next point is refused before it is
    attempted once the allowance is reached, and the runtime's own
    ``EvaluationBudgetExceeded`` comes back. A point the contract itself refuses
    is reported in ``refused`` and not counted.
    """
    case = _case_of(design.model_id)
    if case.contract.digest != design.contract_digest:
        raise DesignError(f"{design.model_id}: the registered contract no longer matches the design",
                          [f"design {design.contract_digest}", f"registry {case.contract.digest}"])
    if problems := design.validate():
        raise MalformedDesignError(f"design {design.design_id} does not match scientific-design-1.0", problems)
    runs: list[SimulationRun] = []
    refused: list[tuple[int, str]] = []
    for index, point in enumerate(design.points):
        if meter is not None and meter.count + 1 > meter.allowance:
            from orbitopt.agent.runtime.loop import EvaluationBudgetExceeded
            raise EvaluationBudgetExceeded(f"design point {index} is past the allowance of {meter.allowance}")
        try:
            run = run_experiment(case, store, {g.name: {"value": g.value, "unit": g.unit} for g in point.inputs},
                                 fidelity=design.fidelity, seed=design.seed if design.seed is not None else 0,
                                 verify=verify)
        except REFUSALS as exc:
            refused.append((index, f"{type(exc).__name__}: {exc}"))
            continue
        if meter is not None:
            meter.count += 1
        runs.append(run)
    return DesignSweep(tuple(runs), tuple(refused))


def _case_of(model_id: str) -> ExperimentCase:
    if model_id not in REGISTRY:
        raise UnknownCaseError(f"no scientific case registered with model id {model_id!r}; registered: "
                               f"{', '.join(sorted(REGISTRY)) or '(none)'}")
    return REGISTRY[model_id]


def _mapped_inputs(model: Any, unit_point: tuple[float, ...]) -> tuple[GivenInput, ...]:
    """Contract inputs for one unit-cube point: each closed-range field stretched over its declared range.

    An ``integer`` field takes the nearest integer inside its bounds. The value
    is recorded as given in the field's own unit and in SI, exactly as a
    hand-written run record would, and the domain check runs here so a mapping
    bug fails at the design rather than inside a solver.
    """
    if len(unit_point) != len(model.inputs):
        raise DesignError(f"{model.model_id}: a design point has {len(unit_point)} coordinates",
                          [f"the contract declares {len(model.inputs)} inputs"])
    given: list[GivenInput] = []
    for io, coordinate in zip(model.inputs, unit_point):
        if not (isinstance(coordinate, float) and math.isfinite(coordinate) and 0.0 <= coordinate < 1.0):
            raise DesignError(f"{model.model_id}: design coordinate {coordinate!r} is outside [0, 1)",
                              ["every coordinate must be a finite float in [0, 1)"])
        if io.lower is None or io.upper is None:
            raise DesignError(f"{model.model_id}: input {io.name} has no closed range to design over",
                              [f"lower = {io.lower!r}, upper = {io.upper!r}"])
        value = io.lower + coordinate * (io.upper - io.lower)
        if io.kind == "integer":
            value = min(max(round(value), math.ceil(io.lower)), math.floor(io.upper))
        si_value = coerce_input(io, to_si(io, float(value), io.unit))
        check_domain(io, si_value)
        given.append(GivenInput(io.name, float(value), io.unit, si_value))
    return tuple(given)
