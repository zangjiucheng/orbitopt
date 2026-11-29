"""The design box, the sampled dataset and the train/test split a surrogate is scored on (E15-03).

A surrogate is only meaningful over the region it was taught, so the region is
data, not an assumption. :class:`DesignWindow` is an axis-aligned box in SI,
:func:`design_window` derives it from a contract by placing it around the
contract's own canonical inputs, and :func:`sample_design` spends real
evaluations of the registered case inside it — one ``evaluate`` call per point,
wall clock measured, exactly as a run record does it.

The window rule is deliberately plain: centred on the reference's canonical
value per input, a half-width of ``fraction`` times that value (times the whole
declared range where the canonical value is zero), clamped to the contract's
declared bounds. A metamodel fitted over a rod 1 mm to 100 m long answers a
different question than one fitted near the reference point, and the fraction
records which question was asked.

:class:`SurrogateDataset` keeps rows by their *master index* — the position in
the original sample — so :func:`split_dataset` can hand a study a training pool
and an untouched test set whose recorded indices are provably disjoint, and a
reviewer can check that from the report alone.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
from scipy.stats import qmc

from ..contract import check_domain, coerce_input
from ..cost import timed
from ..errors import ContractError, FidelityMismatchError, SurrogateError
from ..registry import ExperimentCase

LHS_SAMPLER = "latin-hypercube"
"""The sampler :func:`sample_design` uses: a seeded Latin hypercube from ``scipy.stats.qmc``."""


@dataclass(frozen=True)
class DesignWindow:
    """A box in SI around which a surrogate is fitted, one interval per contract input.

    ``lower_si``/``upper_si`` are SI (the contract's declared unit is kept in
    ``unit`` for reporting only), ``integer`` records which inputs the contract
    declares integral so sampling can round them.
    """

    model_id: str
    names: tuple[str, ...]
    lower_si: tuple[float, ...]
    upper_si: tuple[float, ...]
    unit: tuple[str, ...]
    integer: tuple[bool, ...]

    def __post_init__(self):
        sides = (len(self.lower_si), len(self.upper_si), len(self.unit), len(self.integer))
        if not self.names:
            raise SurrogateError(f"design window {self.model_id} declares no inputs")
        if any(side != len(self.names) for side in sides):
            raise SurrogateError(f"design window {self.model_id} has {len(self.names)} names but "
                                 f"{sorted(set(sides))} bounds/units/flags")
        if len(set(self.names)) != len(self.names):
            raise SurrogateError(f"design window {self.model_id} repeats an input name")
        for name, low, high in zip(self.names, self.lower_si, self.upper_si):
            if not (math.isfinite(low) and math.isfinite(high)) or not low < high:
                raise SurrogateError(f"design window {self.model_id} input {name} has no valid interval "
                                     f"[{low}, {high}]")

    @property
    def dimension(self) -> int:
        """How many inputs the window spans."""
        return len(self.names)

    @property
    def center_si(self) -> np.ndarray:
        """The window's centre per input, in SI: the reference's canonical point by construction."""
        return 0.5 * (np.asarray(self.lower_si, dtype=float) + np.asarray(self.upper_si, dtype=float))

    def normalize(self, x_si: np.ndarray) -> np.ndarray:
        """SI rows mapped into the unit cube; ``(d,)`` or ``(n, d)`` in, ``(n, d)`` out."""
        x = np.atleast_2d(np.asarray(x_si, dtype=float))
        if x.shape[1] != self.dimension:
            raise SurrogateError(f"window {self.model_id} has {self.dimension} inputs, got rows of {x.shape[1]}")
        low = np.asarray(self.lower_si, dtype=float)
        high = np.asarray(self.upper_si, dtype=float)
        return (x - low) / (high - low)

    def denormalize(self, design: np.ndarray) -> np.ndarray:
        """Unit-cube rows mapped back to SI; ``(d,)`` or ``(n, d)`` in, ``(n, d)`` out."""
        u = np.atleast_2d(np.asarray(design, dtype=float))
        if u.shape[1] != self.dimension:
            raise SurrogateError(f"window {self.model_id} has {self.dimension} inputs, got rows of {u.shape[1]}")
        low = np.asarray(self.lower_si, dtype=float)
        high = np.asarray(self.upper_si, dtype=float)
        return low + u * (high - low)

    def to_dict(self) -> dict:
        return {"model_id": self.model_id, "inputs": [{"name": name, "lower_si": low, "upper_si": high,
                                                       "unit": unit, "integer": is_int} for name, low, high, unit,
                                                      is_int in zip(self.names, self.lower_si, self.upper_si,
                                                                     self.unit, self.integer)]}

    @classmethod
    def from_dict(cls, data: dict) -> "DesignWindow":
        """A window written by ``to_dict``; ``SurrogateError`` when the document has no inputs."""
        rows = data.get("inputs") or []
        return cls(model_id=data["model_id"], names=tuple(str(row["name"]) for row in rows),
                   lower_si=tuple(float(row["lower_si"]) for row in rows),
                   upper_si=tuple(float(row["upper_si"]) for row in rows),
                   unit=tuple(str(row.get("unit", "")) for row in rows),
                   integer=tuple(bool(row.get("integer", False)) for row in rows))


def design_window(experiment: ExperimentCase, fraction: float = 0.25) -> DesignWindow:
    """The box ``fraction`` of the way from each canonical input towards the contract's declared bounds.

    Each half-width is ``fraction * |canonical|``, or ``fraction`` of the whole
    declared range when the canonical value is zero, and the interval is then
    clamped to the bounds the contract declares. ``SurrogateError`` when a
    window would collapse to a point.
    """
    if not 0.0 < fraction <= 1.0:
        raise SurrogateError(f"window fraction must be in (0, 1], got {fraction!r}")
    model = experiment.contract
    contract_inputs = {f.name: f for f in model.inputs}
    lowers: list[float] = []
    uppers: list[float] = []
    for name, spec in model.reference.inputs.items():
        field = contract_inputs[name]
        centre = float(spec["value"]) * field.si_scale
        low_si, high_si = field.lower * field.si_scale, field.upper * field.si_scale
        span = fraction * (abs(centre) if centre != 0.0 else (high_si - low_si))
        lower = max(centre - span, low_si)
        upper = min(centre + span, high_si)
        if not lower < upper:
            raise SurrogateError(f"{model.model_id} input {name}: fraction {fraction} collapses its window to "
                                 f"[{lower}, {upper}]")
        lowers.append(lower)
        uppers.append(upper)
    ordered = [name for name in contract_inputs if name in model.reference.inputs]
    return DesignWindow(model_id=model.model_id, names=tuple(ordered), lower_si=tuple(lowers),
                        upper_si=tuple(uppers),
                        unit=tuple(str(model.reference.inputs[name].get("unit", contract_inputs[name].unit))
                                   for name in ordered),
                        integer=tuple(contract_inputs[name].kind == "integer" for name in ordered))


@dataclass(frozen=True)
class DatasetSource:
    """Where a surrogate dataset came from, and what the whole sample cost to get.

    ``evaluations``, ``wall_time_s`` and ``compute_magnitude`` describe the
    master sample: a subset cut from it keeps this provenance and reports its
    own row count in :attr:`SurrogateDataset.n`.
    """

    model_id: str
    fidelity: str
    output: str
    sampler: str
    seed: int
    evaluations: int
    wall_time_s: float
    compute_kind: str
    compute_magnitude: float

    def to_dict(self) -> dict:
        return {"model_id": self.model_id, "fidelity": self.fidelity, "output": self.output,
                "sampler": self.sampler, "seed": self.seed, "evaluations": self.evaluations,
                "wall_time_s": self.wall_time_s, "compute_kind": self.compute_kind,
                "compute_magnitude": self.compute_magnitude}


@dataclass(frozen=True, eq=False)
class SurrogateDataset:
    """One design/observation pair a surrogate is fitted to, with the window that gives its rows meaning.

    ``x_si`` is ``(n, d)`` in SI, ``y`` is ``(n,)`` in the output's declared unit,
    ``indices`` is each row's position in the sample it was cut from (so a
    training pool and a test set can be shown to be disjoint), and ``design`` is
    the same rows in the window's unit cube — which is the coordinate system
    every model fits in.
    """

    window: DesignWindow
    x_si: np.ndarray
    y: np.ndarray
    indices: tuple[int, ...]
    source: DatasetSource

    def __post_init__(self):
        x = np.atleast_2d(np.asarray(self.x_si, dtype=float))
        y = np.asarray(self.y, dtype=float).reshape(-1)
        if x.shape[0] != y.shape[0] or len(self.indices) != y.shape[0]:
            raise SurrogateError(f"dataset has {x.shape[0]} rows, {y.shape[0]} targets and "
                                 f"{len(self.indices)} indices")
        if x.shape[1] != self.window.dimension:
            raise SurrogateError(f"dataset rows have {x.shape[1]} inputs, its window has {self.window.dimension}")
        if y.size == 0:
            raise SurrogateError("a surrogate dataset needs at least one row")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise SurrogateError("a surrogate dataset holds a non-finite value")
        object.__setattr__(self, "x_si", x)
        object.__setattr__(self, "y", y)

    @property
    def n(self) -> int:
        """How many rows."""
        return int(self.y.size)

    @property
    def design(self) -> np.ndarray:
        """``x_si`` in the window's unit cube: what the models fit and predict in."""
        return self.window.normalize(self.x_si)

    def subset(self, positions: Sequence[int]) -> "SurrogateDataset":
        """The rows at these *positions in this dataset*, keeping window and source; indices follow them."""
        take = np.asarray(positions, dtype=int)
        if take.ndim != 1:
            raise SurrogateError("subset takes a flat list of row positions")
        if take.size == 0:
            raise SurrogateError("a surrogate dataset subset needs at least one row")
        if take.size != np.unique(take).size or np.any(take < 0) or np.any(take >= self.n):
            raise SurrogateError("subset positions must be distinct rows of this dataset")
        return replace(self, x_si=self.x_si[take], y=self.y[take],
                       indices=tuple(self.indices[int(position)] for position in take))

    def to_dict(self) -> dict:
        return {"window": self.window.to_dict(), "indices": list(self.indices), "n": self.n,
                "y_mean": float(np.mean(self.y)), "y_std": float(np.std(self.y)),
                "y_min": float(np.min(self.y)), "y_max": float(np.max(self.y)), "source": self.source.to_dict()}


def sample_design(experiment: ExperimentCase, window: DesignWindow, n: int, seed: int = 0,
                  fidelity: str | None = None, output: str | None = None) -> SurrogateDataset:
    """Evaluate ``experiment`` at ``n`` seeded Latin-hypercube points of ``window``; one row per evaluation.

    The rows are ordered as drawn, and every point passes the contract's domain
    check first. An input the contract declares integral is rounded to its
    declared unit before it is checked, and the *rounded* value is what the
    design stores: the row records the evaluation that was actually run, even
    when that puts it a fraction of a unit outside the window. ``fidelity``
    defaults to the lowest on the contract's ladder and ``output`` to the
    contract's first output. The dataset's ``source`` records the evaluations
    spent and the wall clock they took.
    """
    if n < 2:
        raise SurrogateError(f"a surrogate design needs at least 2 points, got {n}")
    model = experiment.contract
    if window.model_id != model.model_id:
        raise SurrogateError(f"window is for {window.model_id}, the case is {model.model_id}")
    if fidelity is None:
        fidelity = model.fidelities[0]
    if fidelity not in model.fidelities:
        raise FidelityMismatchError(f"{model.model_id} declares no fidelity {fidelity!r}; ladder: "
                                    f"{', '.join(model.fidelities)}")
    if output is None:
        output = model.outputs[0].name
    if output not in {f.name for f in model.outputs}:
        raise ContractError(f"{model.model_id} declares no output {output!r}")
    cube = qmc.LatinHypercube(d=window.dimension, seed=int(seed)).random(int(n))
    x_si = window.denormalize(cube)
    targets = np.empty(int(n))
    wall = 0.0
    compute = 0.0
    kind = "function_evaluations"
    for row in range(int(n)):
        given = {}
        for column, name in enumerate(window.names):
            field = model.field(name)
            value = float(x_si[row, column])
            if field.kind == "integer":
                value = round(value / field.si_scale) * field.si_scale
            value = coerce_input(field, value)
            check_domain(field, value)
            x_si[row, column] = value
            given[name] = value
        evaluation, seconds = timed(lambda: experiment.evaluate(dict(given), fidelity))
        targets[row] = float(evaluation.outputs[output])
        wall += seconds
        compute += float(evaluation.compute.magnitude)
        kind = evaluation.compute.kind
    return SurrogateDataset(window=window, x_si=x_si, y=targets, indices=tuple(range(int(n))),
                            source=DatasetSource(model_id=model.model_id, fidelity=fidelity, output=output,
                                                 sampler=LHS_SAMPLER, seed=int(seed), evaluations=int(n),
                                                 wall_time_s=wall, compute_kind=kind, compute_magnitude=compute))


def split_dataset(dataset: SurrogateDataset, test_fraction: float = 0.25,
                  seed: int = 0) -> tuple[SurrogateDataset, SurrogateDataset]:
    """Cut a dataset into a training pool and a held-out test set: disjoint rows, same window, same source.

    ``round(test_fraction * n)`` rows go to the test set, at least one, chosen by
    a seeded permutation; the two returned datasets keep the master indices they
    were given, so their ``indices`` are the audit of the split. The test set is
    never a fit input anywhere in a study — cross-validation happens inside the
    training pool only.
    """
    if not 0.0 < test_fraction < 1.0:
        raise SurrogateError(f"test fraction must be in (0, 1), got {test_fraction!r}")
    if dataset.n < 4:
        raise SurrogateError(f"cannot split {dataset.n} rows into a train pool and a test set")
    test_count = max(1, int(round(test_fraction * dataset.n)))
    if test_count >= dataset.n:
        raise SurrogateError(f"test fraction {test_fraction} leaves the training pool nothing")
    order = np.random.default_rng(seed).permutation(dataset.n)
    test_positions = np.sort(order[:test_count])
    train_positions = np.sort(order[test_count:])
    return (dataset.subset(train_positions), dataset.subset(test_positions))
