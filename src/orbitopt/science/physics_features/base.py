"""Physics-informed design features: the typed vocabulary (E15-04).

A metamodel is fitted in whatever coordinates it is handed, and raw SI inputs
are not always the coordinates a response surface handles well. The heat-wall
flux is linear in two combinations of five inputs; the Hohmann ``dv`` depends
on ``r1`` and ``r2`` almost entirely through their ratio; the trapezoid
quadrature of ``sin`` is the exact answer times a known discretisation factor.
Fit in those combinations and a two-parameter model is enough; fit in the raw
inputs and a degree-three polynomial is still guessing.

This module holds the vocabulary for stating such a choice and having it
checked, rather than three functions per case scattered through a benchmark:

=============================  ======================================================
:class:`PhysicsFeature`        One engineered column: what it is, its units, why it is
                               there, where the relation came from, and how to compute it.
:class:`ResponseTransform`     A scaling or shift applied to the *target* before fitting,
                               with the inverse to bring predictions back to output units.
:class:`PhysicsFeatureSet`     The features, transform and constraints registered for one
                               contract output, plus the raw window they were verified over.
:func:`featurize`              The feature-side twin of ``sample_design``: turn a raw
                               sampled dataset into an equally long feature dataset.
=============================  ======================================================

Two rules keep this honest. A feature is never fitted or selected against the
held-out rows, so the paired comparison in
:mod:`~orbitopt.science.physics_features.comparison` is a like-for-like
comparison at the same sample size; and every feature carries the physical
argument and the provenance behind it, which :func:`featurize`'s caller records
in the report, so a reader can disagree with a feature without reading code.

The response transform is deliberately restricted to a per-row scale and offset
computed from the *raw* inputs. That covers nondimensionalisation (divide the
``dv`` by the circular-transfer speed at ``r1``) and the reference-value shifts
manufactured solutions invite, while leaving the fitted model and the scoring
path in :mod:`orbitopt.science.surrogates` untouched: predictions are inverted
back to output units before anything is scored.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ..errors import PhysicsFeatureError, UnknownFeatureSetError
from ..surrogates.base import Prediction
from ..surrogates.design import DesignWindow, SurrogateDataset
from .consistency import PhysicalConstraint

FEATURE_KINDS = frozenset({"dimensionless-group", "conservation", "symmetry", "asymptotics", "scaling"})
"""The physical argument a feature rests on: a dimensionless group, a conserved balance, a symmetry, a
known asymptotic limit, or a scaling law. Every registered feature declares one of these."""

TARGET_KNOWLEDGE = ("none", "affine-encoding", "analytical-target")
"""How much of the target's closed form a feature is allowed to contain, least-informed first (E15C-06).

``"none"``: the feature is a physical quantity computable from the inputs alone, and a surrogate fitted
on it must still learn the response map. ``"affine-encoding"``: the feature is still physical, but the
exact target is a known affine function of the feature column, so a linear fit is an evaluation shortcut,
not a learned model. ``"analytical-target"``: the feature expression evaluates the closed-form/analytical
solution itself (an antiderivative, a reference-solution value). The level is a declaration; the
mechanical check that backs it is :func:`orbitopt.science.physics_features.leakage.audit_feature_set`.
"""

TRANSFORM_MODES = frozenset({"ratio", "difference"})
"""How a :class:`ResponseTransform` combines target, offset and scale: ``ratio`` is ``y / scale``,
``difference`` is ``(y - offset) / scale``."""

FEATURE_SETS: dict[str, "PhysicsFeatureSet"] = {}
"""model id -> the registered feature set, populated by :func:`register_feature_set`."""


def _required_text(value: str, field_name: str, who: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PhysicsFeatureError(f"{who} declares no {field_name}")
    return value.strip()


@dataclass(frozen=True)
class PhysicsFeature:
    """One engineered design column, with the physics that justifies it.

    ``apply`` takes the contract's inputs as a mapping in SI and returns the
    feature value; ``dimension`` is that value's dimension, in the contract's
    own unit vocabulary (``"1"`` for a dimensionless group), ``expression`` is
    the formula in the contract's input names, ``rationale`` is the physical
    argument and ``provenance`` where that argument comes from — a standard
    result, a derivation in the docs page, or a measurement on the case itself.
    ``kind`` names which of :data:`FEATURE_KINDS` the argument is.

    Features are fitted on normalized design coordinates like any other input,
    so ``expression`` and ``dimension`` are what make a report auditable: the
    numbers in the report are meaningless without them.

    ``target_knowledge`` is the feature's declared leakage level, one of
    :data:`TARGET_KNOWLEDGE` (E15C-06): how much of the target's closed form the
    expression itself contains. It is a declaration the author makes and the
    leakage audit verifies, not a hint — generalization evaluations refuse
    anything above ``"none"``.
    """

    name: str
    kind: str
    expression: str
    dimension: str
    rationale: str
    provenance: str
    apply: Callable[[Mapping[str, float]], float]
    target_knowledge: str = "none"

    def __post_init__(self):
        _required_text(self.name, "name", f"feature {self.name!r}")
        if self.kind not in FEATURE_KINDS:
            raise PhysicsFeatureError(f"feature {self.name!r} has kind {self.kind!r}, not one of "
                                      f"{', '.join(sorted(FEATURE_KINDS))}")
        if self.target_knowledge not in TARGET_KNOWLEDGE:
            raise PhysicsFeatureError(f"feature {self.name!r} declares target knowledge "
                                      f"{self.target_knowledge!r}, not one of {', '.join(TARGET_KNOWLEDGE)}")
        for field_name in ("expression", "dimension", "rationale", "provenance"):
            _required_text(getattr(self, field_name), field_name, f"feature {self.name!r}")
        if not callable(self.apply):
            raise PhysicsFeatureError(f"feature {self.name!r} has no callable apply")

    def __call__(self, inputs_si: Mapping[str, float]) -> float:
        """This feature's value at one design point given in SI."""
        value = float(self.apply(inputs_si))
        if not np.isfinite(value):
            raise PhysicsFeatureError(f"feature {self.name!r} is not finite at the given inputs")
        return value

    def to_dict(self) -> dict:
        """The feature's documentation, without the callable."""
        return {"name": self.name, "kind": self.kind, "expression": self.expression, "dimension": self.dimension,
                "rationale": self.rationale, "provenance": self.provenance,
                "target_knowledge": self.target_knowledge}


@dataclass(frozen=True)
class ResponseTransform:
    """What the model is actually fitted to, as a per-row rescaling of the contract's output.

    ``scale(inputs_si)`` and ``offset(inputs_si)`` are read from the raw inputs
    of the row being transformed, never from the target itself, so the transform
    is defined at a design point before any observation is seen. ``mode="ratio"``
    fits ``y / scale`` and inverts by multiplying; ``mode="difference"`` fits
    ``(y - offset) / scale``. Both invert the prediction *and* its standard
    deviation, so calibration stays measured in output units.
    """

    name: str
    expression: str
    dimension: str
    rationale: str
    provenance: str
    mode: str = "ratio"
    scale: Callable[[Mapping[str, float]], float] = lambda inputs_si: 1.0
    offset: Callable[[Mapping[str, float]], float] = lambda inputs_si: 0.0

    def __post_init__(self):
        for field_name in ("name", "expression", "dimension", "rationale", "provenance"):
            _required_text(getattr(self, field_name), field_name, f"response transform {self.name!r}")
        if self.mode not in TRANSFORM_MODES:
            raise PhysicsFeatureError(f"response transform {self.name!r} has mode {self.mode!r}, not one of "
                                      f"{', '.join(sorted(TRANSFORM_MODES))}")
        if not callable(self.scale) or not callable(self.offset):
            raise PhysicsFeatureError(f"response transform {self.name!r} has non-callable scale or offset")

    def factor(self, inputs_si: Mapping[str, float]) -> float:
        """The row's scale, which must be non-zero and finite."""
        factor = float(self.scale(inputs_si))
        if not np.isfinite(factor) or factor == 0.0:
            raise PhysicsFeatureError(f"response transform {self.name!r} has scale {factor!r} at the given inputs")
        return factor

    def shift(self, inputs_si: Mapping[str, float]) -> float:
        """The row's offset, used only in ``difference`` mode."""
        shift = float(self.offset(inputs_si))
        if not np.isfinite(shift):
            raise PhysicsFeatureError(f"response transform {self.name!r} has offset {shift!r} at the given inputs")
        return shift

    def forward(self, inputs_si: Mapping[str, float], value: float) -> float:
        """The target the model is fitted to, from one observed output value."""
        factor = self.factor(inputs_si)
        return (float(value) - self.shift(inputs_si)) / factor if self.mode == "difference" else float(value) / factor

    def inverse(self, inputs_si: Mapping[str, float], value: float) -> float:
        """An output value in the contract's unit, from one fitted target value."""
        factor = self.factor(inputs_si)
        return float(value) * factor + self.shift(inputs_si) if self.mode == "difference" else float(value) * factor

    def to_dict(self) -> dict:
        """The transform's documentation, without the callables."""
        return {"name": self.name, "mode": self.mode, "expression": self.expression, "dimension": self.dimension,
                "rationale": self.rationale, "provenance": self.provenance}


IDENTITY_RESPONSE = ResponseTransform(
    name="identity",
    expression="y",
    dimension="as declared",
    rationale="the contract's output as observed, neither scaled nor shifted",
    provenance="the contract's own output field",
)
"""The transform used when the physics goes into the inputs and the target is left alone."""


@dataclass(frozen=True)
class PhysicsFeatureSet:
    """The features, target transform and physical constraints registered for one contract output.

    ``window`` is the raw design box the set was derived and verified over: the
    features, their bounds and every constraint's domain of validity refer to it,
    and :func:`~orbitopt.science.physics_features.comparison.feature_study`
    refuses a window derived at a different fraction, because a feature argued
    near the canonical point is not argued anywhere else.
    """

    model_id: str
    output: str
    window_fraction: float
    features: tuple[PhysicsFeature, ...]
    constraints: tuple[PhysicalConstraint, ...]
    response: ResponseTransform = IDENTITY_RESPONSE
    notes: str = ""

    def __post_init__(self):
        _required_text(self.model_id, "model id", f"feature set for {self.output!r}")
        _required_text(self.output, "output", f"feature set {self.model_id}")
        if not self.features:
            raise PhysicsFeatureError(f"feature set {self.model_id} declares no features")
        names = tuple(feature.name for feature in self.features)
        if len(set(names)) != len(names):
            raise PhysicsFeatureError(f"feature set {self.model_id} repeats a feature name")
        if not 0.0 < self.window_fraction <= 1.0:
            raise PhysicsFeatureError(f"feature set {self.model_id} has window fraction {self.window_fraction!r}")

    @property
    def feature_names(self) -> tuple[str, ...]:
        """The engineered column names, in fitting order."""
        return tuple(feature.name for feature in self.features)

    @property
    def target_knowledge(self) -> str:
        """The worst target-knowledge level among the features: one leaking column poisons the set.

        A set's generalization safety is a property of its worst feature, not its
        average — the surrogate will use whichever column hands it the answer.
        """
        return max((feature.target_knowledge for feature in self.features), key=TARGET_KNOWLEDGE.index)

    @property
    def generalization_safe(self) -> bool:
        """Whether every feature is plain physical quantity, ``"none"`` — the precondition of a leakage audit.

        This is the *declaration*; :func:`orbitopt.science.physics_features.leakage.audit_feature_set`
        checks it mechanically, and the generalization study runs the audit before it fits anything.
        """
        return self.target_knowledge == "none"

    def inputs_si(self, row: Sequence[float] | np.ndarray, names: Sequence[str]) -> dict[str, float]:
        """A raw design row, as the SI mapping the features are defined on."""
        values = np.asarray(row, dtype=float).reshape(-1)
        if values.size != len(names):
            raise PhysicsFeatureError(f"{self.model_id} window has {len(names)} inputs, got a row of {values.size}")
        return {name: float(value) for name, value in zip(names, values)}

    def design_matrix(self, rows: np.ndarray, names: Sequence[str]) -> np.ndarray:
        """``(n, k)`` feature columns from ``(n, d)`` raw SI rows."""
        matrix = np.array([[feature(self.inputs_si(row, names)) for feature in self.features]
                           for row in np.atleast_2d(rows)], dtype=float)
        if not np.all(np.isfinite(matrix)):
            raise PhysicsFeatureError(f"{self.model_id} features are not finite over the given rows")
        return matrix

    def targets(self, rows: np.ndarray, y: np.ndarray, names: Sequence[str]) -> np.ndarray:
        """The fitted target for each raw row, under this set's response transform."""
        values = np.asarray(y, dtype=float).reshape(-1)
        rows_2d = np.atleast_2d(rows)
        if rows_2d.shape[0] != values.size:
            raise PhysicsFeatureError(f"{self.model_id}: {rows_2d.shape[0]} design rows but {values.size} targets")
        return np.array([self.response.forward(self.inputs_si(row, names), value)
                         for row, value in zip(rows_2d, values)], dtype=float)

    def invert_prediction(self, rows: np.ndarray, prediction: Prediction, names: Sequence[str]) -> Prediction:
        """Fitted-target predictions at these raw SI rows, back in the contract's declared output unit.

        The transform is per row, so mean and standard deviation both come back
        through it: the mean by this set's own inverse, the standard deviation by
        the row's scale alone (a shift moves an interval, it does not stretch it).
        A prediction that carries no uncertainty still carries none, so nothing
        downstream mistakes a point model for a calibrated one.
        """
        rows_2d = np.atleast_2d(rows)
        if rows_2d.shape[0] != prediction.mean.size:
            raise PhysicsFeatureError(f"{self.model_id}: {rows_2d.shape[0]} rows but a prediction of "
                                      f"{prediction.mean.size}")
        factors = np.array([self.response.factor(self.inputs_si(row, names)) for row in rows_2d], dtype=float)
        if self.response.mode == "difference":
            shifts = np.array([self.response.shift(self.inputs_si(row, names)) for row in rows_2d], dtype=float)
            mean = prediction.mean * factors + shifts
        else:
            mean = prediction.mean * factors
        std = None if prediction.std is None else prediction.std * np.abs(factors)
        return Prediction(mean=mean, std=std)

    def document(self) -> dict:
        """The set as it should appear in a report: features, transform, constraints, leakage level, notes."""
        return {"model_id": self.model_id, "output": self.output, "window_fraction": self.window_fraction,
                "response": self.response.to_dict(), "features": [feature.to_dict() for feature in self.features],
                "constraints": [constraint.to_dict() for constraint in self.constraints],
                "target_knowledge": self.target_knowledge, "generalization_safe": self.generalization_safe,
                "notes": self.notes}


def register_feature_set(feature_set: PhysicsFeatureSet) -> PhysicsFeatureSet:
    """Put a feature set in the registry under its model id; ``PhysicsFeatureError`` on a clash.

    One set per model id: a case gets its features from the physics of the
    output it is being modelled for, and two rival sets for the same output
    would make a report ambiguous.
    """
    if feature_set.model_id in FEATURE_SETS:
        raise PhysicsFeatureError(f"feature set for {feature_set.model_id!r} is already registered")
    FEATURE_SETS[feature_set.model_id] = feature_set
    return feature_set


def feature_set(model_id: str) -> PhysicsFeatureSet:
    """The registered feature set for ``model_id``; ``UnknownFeatureSetError`` when there is none."""
    registered = FEATURE_SETS.get(model_id)
    if registered is None:
        raise UnknownFeatureSetError(f"no physics feature set registered for {model_id!r}; registered: "
                                     f"{', '.join(sorted(FEATURE_SETS)) or '(none)'}")
    return registered


def list_feature_sets() -> tuple[str, ...]:
    """Every model id with a registered feature set, sorted."""
    return tuple(sorted(FEATURE_SETS))


def _probe_axes(window: DesignWindow, steps: int) -> list[np.ndarray]:
    """Deterministic axes probing the raw window, integral columns on their integer levels."""
    axes: list[np.ndarray] = []
    for low, high, is_integer in zip(window.lower_si, window.upper_si, window.integer):
        if is_integer:
            levels = np.arange(int(np.ceil(low)), int(np.floor(high)) + 1, dtype=float)
            axes.append(levels if levels.size else np.array([0.5 * (low + high)]))
        else:
            axes.append(np.linspace(low, high, steps))
    return axes


def feature_window(feature_set: PhysicsFeatureSet, raw_window: DesignWindow, raw_rows: np.ndarray,
                   steps: int = 9, pad: float = 0.02) -> DesignWindow:
    """A box containing every feature value the raw window can produce, padded by ``pad`` of its span.

    The bounds come from a deterministic grid over the raw window plus the rows
    actually sampled, so the same window and the same rows always give the same
    box and a feature that leaves it raises rather than quietly normalizing
    outside the fitted range. A degenerate feature (constant over the window) is
    given a unit span instead of a point, since the models need a non-zero width.
    """
    if raw_window.model_id != feature_set.model_id:
        raise PhysicsFeatureError(f"feature set is for {feature_set.model_id}, the window is "
                                  f"{raw_window.model_id}")
    if not steps >= 3:
        raise PhysicsFeatureError(f"the feature bound grid needs at least 3 points per axis, got {steps}")
    if not 0.0 <= pad < 0.5:
        raise PhysicsFeatureError(f"feature bound padding must be in [0, 0.5), got {pad!r}")
    axes = _probe_axes(raw_window, int(steps))
    grid = np.array(np.meshgrid(*axes, indexing="ij")).reshape(len(axes), -1).T
    columns = [feature_set.design_matrix(grid, raw_window.names)]
    if raw_rows.size:
        columns.append(feature_set.design_matrix(np.atleast_2d(raw_rows), raw_window.names))
    sampled = np.vstack(columns)
    centre = 0.5 * (np.min(sampled, axis=0) + np.max(sampled, axis=0))
    span = np.maximum(np.max(sampled, axis=0) - np.min(sampled, axis=0), 1e-12)
    half = 0.5 * span * (1.0 + 2.0 * pad)
    return DesignWindow(model_id=raw_window.model_id, names=feature_set.feature_names,
                        lower_si=tuple(float(value) for value in centre - half),
                        upper_si=tuple(float(value) for value in centre + half),
                        unit=tuple(feature.dimension for feature in feature_set.features),
                        integer=tuple(False for _ in feature_set.features))


def featurize(feature_set: PhysicsFeatureSet, raw: SurrogateDataset, steps: int = 9,
              pad: float = 0.02) -> SurrogateDataset:
    """The same rows, the same target values and the same provenance, in physics coordinates.

    Nothing new is sampled: the feature dataset has exactly the raw dataset's
    rows, master indices, evaluation count and wall clock, which is what makes a
    raw-versus-physics comparison a comparison at the same sample size. Only the
    design columns and the fitted target change, and the target only by this
    set's declared transform.
    """
    if raw.window.model_id != feature_set.model_id:
        raise PhysicsFeatureError(f"feature set is for {feature_set.model_id}, the dataset is "
                                  f"{raw.window.model_id}")
    if raw.window.names == feature_set.feature_names:
        raise PhysicsFeatureError("this dataset is already featurized")
    names = list(raw.window.names)
    columns = feature_set.design_matrix(raw.x_si, names)
    window = feature_window(feature_set, raw.window, raw.x_si, steps=steps, pad=pad)
    return replace(raw, window=window, x_si=columns, y=feature_set.targets(raw.x_si, raw.y, names))
