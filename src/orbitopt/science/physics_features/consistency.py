"""Physical constraints a surrogate's predictions have to answer to (E15-04).

Accuracy alone cannot tell a reader that a metamodel is physically wrong: a
model can sit inside its tolerance across a window and still predict heat
flowing the wrong way round a wall, or predict a Poisson centre value above the
maximum principle. This module states the checks that catch that, in the same
registry style as the features, and runs them against *predictions* rather than
against samples, so they apply to a fitted model and not to the simulator that
produced the data.

Every constraint generates its own **probes**: pairs (or single rows) of raw
design points inside the window it was registered over. A probe is a question
the physics can answer without the simulator — a wall balance, a monotone step,
a comparison against a known limit — and the check is whether the fitted model's
own answers add up.

===========================================  =============================================
:class:`MonotonicityConstraint`              Moving one input the physically expected way
                                             must not move the output the other way.
:class:`BoundConstraint`                     Every prediction inside a per-row interval the
                                             physics says it must be in.
:class:`ConservationBalanceConstraint`       Two designs related by a symmetry whose outputs
                                             must satisfy a stated balance.
:class:`ScaleInvarianceConstraint`           Scaling the inputs must scale the output by a
                                             known power (self-similarity).
:class:`AsymptoticConvergenceConstraint`     Refining a discretisation must move the output
                                             towards a known limit, not away.
===========================================  =============================================

A residual is measured in the output's own unit and compared against
``tolerance_absolute + tolerance_relative * scale``, where the scale is the
constraint's own yardstick (the interval width, the balance's magnitude, the
distance to the limit). A violation that the model's *own* 95 % interval spans
is counted separately: an honest model that says "I do not know here" is not the
failure mode this is looking for, and a report should tell those apart.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, ClassVar, Mapping, Sequence

import numpy as np
from scipy.stats import norm

from ..errors import PhysicsFeatureError
from ..surrogates.base import Prediction
from ..surrogates.design import DesignWindow

CONSTRAINT_KINDS = frozenset({"conservation", "monotonicity", "symmetry", "bound", "asymptotics"})
"""The kind of physical statement a constraint makes; one of these five, per constraint."""

INTERVAL_LEVEL = 0.95
"""The interval level a violation is judged against when deciding whether the model's own uncertainty
already explained it."""

_TOLERANCE_Z = float(norm.ppf(0.5 + INTERVAL_LEVEL / 2.0))


@dataclass(frozen=True)
class ConstraintProbe:
    """The two design points a constraint asks about, as raw SI rows, and how they are related.

    ``direction_sign`` records which way the constrained column moved from A to B
    (``+1`` up, ``-1`` down): a monotonicity claim has the opposite consequence
    for a step down than for a step up, and a probe that does not record its own
    direction cannot be scored. ``factor`` is the multiplier a self-similarity
    probe applied.
    """

    note: str
    row_a: np.ndarray
    row_b: np.ndarray | None = None
    factor: float = 1.0
    direction_sign: int = 1

    def inputs_a(self, names: Sequence[str]) -> dict[str, float]:
        """Probe point A as the SI mapping the constraint's callables expect."""
        return _inputs(self.row_a, names)

    def inputs_b(self, names: Sequence[str]) -> dict[str, float]:
        """Probe point B, or point A when the constraint is a per-row bound."""
        return _inputs(self.row_a if self.row_b is None else self.row_b, names)

    def rows(self) -> list[np.ndarray]:
        """The rows this probe needs predicted, in ``A, B`` order."""
        return [self.row_a] if self.row_b is None else [self.row_a, self.row_b]


def _inputs(row: np.ndarray, names: Sequence[str]) -> dict[str, float]:
    values = np.asarray(row, dtype=float).reshape(-1)
    if values.size != len(names):
        raise PhysicsFeatureError(f"a constraint probe row has {values.size} values, the window has {len(names)}")
    return {name: float(value) for name, value in zip(names, values)}


@dataclass(frozen=True)
class PhysicalConstraint:
    """Base of every constraint: what is claimed, why, and how much slack it allows.

    ``statement`` is the claim in one sentence, in the units the contract
    declares, and ``provenance`` is where that claim comes from. Subclasses say
    how probes are built and what the residual is; nothing else in this package
    needs to know which kind it is holding.
    """

    name: str
    statement: str
    provenance: str
    kind: str = ""
    tolerance_absolute: float = 0.0
    tolerance_relative: float = 0.0
    expected_kind: ClassVar[str | None] = None

    def __post_init__(self):
        expected = type(self).expected_kind
        kind = expected if expected is not None else self.kind
        object.__setattr__(self, "kind", kind)
        for field_name in ("name", "statement", "provenance"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise PhysicsFeatureError(f"constraint {self.name!r} declares no {field_name}")
        if kind not in CONSTRAINT_KINDS:
            raise PhysicsFeatureError(f"constraint {self.name!r} has kind {kind!r}, not one of "
                                      f"{', '.join(sorted(CONSTRAINT_KINDS))}")
        for field_name in ("tolerance_absolute", "tolerance_relative"):
            value = float(getattr(self, field_name))
            if not np.isfinite(value) or value < 0.0:
                raise PhysicsFeatureError(f"constraint {self.name!r} has {field_name} {value!r}")
            object.__setattr__(self, field_name, value)
        self.validate()

    def validate(self) -> None:
        """Hook for subclass fields; the base class has none of its own."""

    def probes(self, window: DesignWindow, base_rows: np.ndarray) -> tuple[ConstraintProbe, ...]:
        """The probe pairs this constraint asks, at the given raw SI rows inside ``window``."""
        raise NotImplementedError

    def residual(self, probe: ConstraintProbe, mean_a: float, mean_b: float, names: Sequence[str]) -> float:
        """How far the two predictions are from the claim, in the output's unit (zero means satisfied)."""
        raise NotImplementedError

    def scale(self, probe: ConstraintProbe, mean_a: float, mean_b: float, names: Sequence[str]) -> float:
        """The constraint's yardstick for the relative part of the tolerance."""
        return max(abs(mean_a), abs(mean_b), 1e-12)

    def to_dict(self) -> dict:
        """The constraint as it should appear in a report."""
        return {"name": self.name, "kind": self.kind, "statement": self.statement, "provenance": self.provenance,
                "tolerance_absolute": self.tolerance_absolute, "tolerance_relative": self.tolerance_relative}


@dataclass(frozen=True)
class MonotonicityConstraint(PhysicalConstraint):
    """Output must move in one direction as one input moves up, inside a stated domain.

    ``direction`` is the expected sign of the response to an increase in
    ``column`` (``+1`` or ``-1``). Probes step the column by ``delta_fraction``
    of the window's range, inwards when the row already sits near the upper
    edge, and are dropped when the row is too close to both edges for any step
    of that size to stay inside the window — the claim is only ever tested where
    the domain of validity is not in question. ``domain`` states that validity
    as a predicate on the design (an accumulated integral turns around where its
    integrand changes sign, say) and both endpoints of a probe must satisfy it.
    """

    column: str = ""
    direction: int = 1
    delta_fraction: float = 0.05
    domain: Callable[[Mapping[str, float]], bool] | None = None
    expected_kind: ClassVar[str] = "monotonicity"

    def validate(self) -> None:
        if not isinstance(self.column, str) or not self.column.strip():
            raise PhysicsFeatureError(f"monotonicity constraint {self.name!r} declares no column")
        if self.direction not in (1, -1):
            raise PhysicsFeatureError(f"monotonicity constraint {self.name!r} has direction {self.direction!r}")
        if not 0.0 < float(self.delta_fraction) < 1.0:
            raise PhysicsFeatureError(f"monotonicity constraint {self.name!r} has delta fraction "
                                      f"{self.delta_fraction!r}")
        if self.domain is not None and not callable(self.domain):
            raise PhysicsFeatureError(f"monotonicity constraint {self.name!r} has a non-callable domain")

    def probes(self, window: DesignWindow, base_rows: np.ndarray) -> tuple[ConstraintProbe, ...]:
        column = _index(window, self.column)
        low, high = window.lower_si[column], window.upper_si[column]
        step = float(self.delta_fraction) * (high - low)
        probes: list[ConstraintProbe] = []
        for position, row in enumerate(np.atleast_2d(base_rows)):
            for sign in (1.0, -1.0):
                moved = np.array(row, dtype=float)
                moved[column] = moved[column] + sign * step
                if not low <= moved[column] <= high:
                    continue
                pair = (_inputs(row, window.names), _inputs(moved, window.names))
                if self.domain is not None and not all(bool(self.domain(inputs)) for inputs in pair):
                    continue
                probes.append(ConstraintProbe(note=f"row {position}: {self.column} {'up' if sign > 0 else 'down'}",
                                              row_a=np.array(row, dtype=float), row_b=moved,
                                              direction_sign=int(sign)))
                break
        return tuple(probes)

    def residual(self, probe: ConstraintProbe, mean_a: float, mean_b: float, names: Sequence[str]) -> float:
        """How far the step went against the expected direction, in output units.

        The probe's own direction enters: a step *down* in a column the output
        falls with must raise the output, so the same signed difference that
        satisfies one probe violates its mirror, and scoring both with one sign
        would flag correct models on half their probes.
        """
        return max(0.0, -self.direction * probe.direction_sign * (mean_b - mean_a))


@dataclass(frozen=True)
class BoundConstraint(PhysicalConstraint):
    """Every prediction must sit inside a per-row interval the physics dictates.

    ``lower`` and ``upper`` take the probe row's SI inputs and return the
    interval, so a bound that tightens with the design (a discretisation error
    that shrinks with ``n``) is expressible. The relative tolerance is a
    fraction of the interval's own width.
    """

    lower: Callable[[Mapping[str, float]], float] = lambda inputs_si: float("nan")
    upper: Callable[[Mapping[str, float]], float] = lambda inputs_si: float("nan")
    expected_kind: ClassVar[str] = "bound"

    def probes(self, window: DesignWindow, base_rows: np.ndarray) -> tuple[ConstraintProbe, ...]:
        return tuple(ConstraintProbe(note=f"row {position}", row_a=np.array(row, dtype=float))
                     for position, row in enumerate(np.atleast_2d(base_rows)))

    def _interval(self, probe: ConstraintProbe, names: Sequence[str]) -> tuple[float, float]:
        inputs = probe.inputs_a(names)
        low, high = float(self.lower(inputs)), float(self.upper(inputs))
        if not (np.isfinite(low) and np.isfinite(high)) or low > high:
            raise PhysicsFeatureError(f"bound constraint {self.name!r} has interval [{low}, {high}] at this probe")
        return low, high

    def residual(self, probe: ConstraintProbe, mean_a: float, mean_b: float, names: Sequence[str]) -> float:
        low, high = self._interval(probe, names)
        return max(low - mean_a, mean_a - high, 0.0)

    def scale(self, probe: ConstraintProbe, mean_a: float, mean_b: float, names: Sequence[str]) -> float:
        low, high = self._interval(probe, names)
        return max(high - low, 1e-12)


@dataclass(frozen=True)
class ConservationBalanceConstraint(PhysicalConstraint):
    """Two designs related by a stated relation must give outputs that satisfy a balance.

    ``mirror`` maps one raw SI row to the related one (swapping the two wall
    temperatures, say); ``balance`` takes both designs' SI inputs, the two
    predictions and the input names, and returns the imbalance in output units;
    ``reference`` returns the balance's own magnitude, which is what the
    relative tolerance is a fraction of, or ``None`` to use the predictions'
    magnitude instead. This is how a conserved quantity is checked on a model
    that never computes it: the physics relates the two answers, and the model
    has to agree with itself.
    """

    mirror: Callable[[Mapping[str, float], Sequence[str]], Mapping[str, float]] = lambda inputs, names: inputs
    balance: Callable[[Mapping[str, float], Mapping[str, float], float, float], float] = (
        lambda a, b, mean_a, mean_b: mean_a + mean_b)
    reference: Callable[[Mapping[str, float], Mapping[str, float]], float] | None = None
    expected_kind: ClassVar[str] = "conservation"

    def probes(self, window: DesignWindow, base_rows: np.ndarray) -> tuple[ConstraintProbe, ...]:
        probes: list[ConstraintProbe] = []
        for position, row in enumerate(np.atleast_2d(base_rows)):
            inputs = _inputs(row, window.names)
            related = dict(self.mirror(inputs, window.names))
            if set(related) != set(window.names):
                raise PhysicsFeatureError(f"balance constraint {self.name!r} mirror changed the input set")
            moved = np.array([related[name] for name in window.names], dtype=float)
            if np.any(moved < np.asarray(window.lower_si)) or np.any(moved > np.asarray(window.upper_si)):
                continue
            probes.append(ConstraintProbe(note=f"row {position}: mirrored", row_a=np.array(row, dtype=float),
                                          row_b=moved))
        return tuple(probes)

    def residual(self, probe: ConstraintProbe, mean_a: float, mean_b: float, names: Sequence[str]) -> float:
        return abs(float(self.balance(probe.inputs_a(names), probe.inputs_b(names), mean_a, mean_b)))

    def scale(self, probe: ConstraintProbe, mean_a: float, mean_b: float, names: Sequence[str]) -> float:
        if self.reference is None:
            return max(abs(mean_a), abs(mean_b), 1e-12)
        return max(abs(float(self.reference(probe.inputs_a(names), probe.inputs_b(names)))), 1e-12)


@dataclass(frozen=True)
class ScaleInvarianceConstraint(PhysicalConstraint):
    """Scaling the listed inputs by ``factor`` must scale the output by ``factor ** power``.

    Self-similar physics — gravity plus two radii, no length of its own — makes
    this a hard check rather than a nice-to-have, and a metamodel fitted in raw
    radii will drift off it. The factor is the largest one that keeps the probe
    row inside the window, at least ``1 + min_factor_gain``, so the probe is as
    strong as the box allows.
    """

    columns: tuple[str, ...] = ()
    power: float = -0.5
    min_factor_gain: float = 0.02
    expected_kind: ClassVar[str] = "symmetry"

    def validate(self) -> None:
        if not self.columns:
            raise PhysicsFeatureError(f"scale constraint {self.name!r} lists no columns")
        if not np.isfinite(float(self.power)):
            raise PhysicsFeatureError(f"scale constraint {self.name!r} has power {self.power!r}")
        if not 0.0 < float(self.min_factor_gain) < 0.5:
            raise PhysicsFeatureError(f"scale constraint {self.name!r} has min factor gain {self.min_factor_gain!r}")

    def probes(self, window: DesignWindow, base_rows: np.ndarray) -> tuple[ConstraintProbe, ...]:
        indices = [_index(window, name) for name in self.columns]
        probes: list[ConstraintProbe] = []
        for position, row in enumerate(np.atleast_2d(base_rows)):
            ceilings = []
            for column in indices:
                value, high = float(row[column]), window.upper_si[column]
                if value > 0.0 and high > 0.0:
                    ceilings.append(high / value)
            if not ceilings:
                continue
            factor = min(ceilings)
            if factor <= 1.0 + self.min_factor_gain:
                continue
            moved = np.array(row, dtype=float)
            moved[indices] = moved[indices] * factor
            probes.append(ConstraintProbe(note=f"row {position}: scaled x{factor:.3f}",
                                          row_a=np.array(row, dtype=float), row_b=moved, factor=float(factor)))
        return tuple(probes)

    def residual(self, probe: ConstraintProbe, mean_a: float, mean_b: float, names: Sequence[str]) -> float:
        expected = probe.factor ** self.power * mean_a
        return abs(mean_b - expected)

    def scale(self, probe: ConstraintProbe, mean_a: float, mean_b: float, names: Sequence[str]) -> float:
        return max(abs(probe.factor ** self.power * mean_a), 1e-12)


@dataclass(frozen=True)
class AsymptoticConvergenceConstraint(PhysicalConstraint):
    """Refining ``column`` by ``step`` must move the prediction towards ``limit``, not away.

    ``limit`` is the known asymptotic value as a function of the *other* inputs
    (the exact integral, or ``1`` for the manufactured Poisson solution), and the
    residual is how much farther the finer design's prediction sits from it than
    the coarser one's does. ``step`` lets the claim carry a qualifier: a
    node-count parity that changes what the output samples is a different
    experiment, so the Poisson constraint steps by two and compares like with
    like.
    """

    column: str = ""
    limit: Callable[[Mapping[str, float]], float] = lambda inputs_si: 0.0
    step: float = 1.0
    expected_kind: ClassVar[str] = "asymptotics"

    def validate(self) -> None:
        if not isinstance(self.column, str) or not self.column.strip():
            raise PhysicsFeatureError(f"asymptotic constraint {self.name!r} declares no column")
        if not np.isfinite(float(self.step)) or self.step <= 0.0:
            raise PhysicsFeatureError(f"asymptotic constraint {self.name!r} has step {self.step!r}")

    def probes(self, window: DesignWindow, base_rows: np.ndarray) -> tuple[ConstraintProbe, ...]:
        column = _index(window, self.column)
        low, high = window.lower_si[column], window.upper_si[column]
        step = float(self.step)
        if window.integer[column]:
            step = max(1.0, round(step))
        probes: list[ConstraintProbe] = []
        for position, row in enumerate(np.atleast_2d(base_rows)):
            finer = np.array(row, dtype=float)
            finer[column] = float(row[column]) + step
            if not low <= finer[column] <= high:
                continue
            probes.append(ConstraintProbe(note=f"row {position}: {self.column} +{step:g}", row_a=np.array(row,
                                                                                                          dtype=float),
                                            row_b=finer))
        return tuple(probes)

    def residual(self, probe: ConstraintProbe, mean_a: float, mean_b: float, names: Sequence[str]) -> float:
        near_a = abs(mean_a - float(self.limit(probe.inputs_a(names))))
        near_b = abs(mean_b - float(self.limit(probe.inputs_b(names))))
        return max(0.0, near_b - near_a)

    def scale(self, probe: ConstraintProbe, mean_a: float, mean_b: float, names: Sequence[str]) -> float:
        return max(abs(mean_a - float(self.limit(probe.inputs_a(names)))), 1e-12)


def _index(window: DesignWindow, name: str) -> int:
    if name not in window.names:
        raise PhysicsFeatureError(f"window {window.model_id} has no input {name!r} to constrain")
    return int(window.names.index(name))


@dataclass(frozen=True)
class ConstraintCheck:
    """One constraint's verdict on one fitted model.

    ``violations`` counts probes whose residual exceeded the tolerance;
    ``explained`` is the subset the model's own ``INTERVAL_LEVEL`` interval spans,
    which is a model admitting it is unsure rather than a model being wrong.
    ``worst_probe`` names the probe so a reader can go and look at it.
    """

    name: str
    kind: str
    statement: str
    provenance: str
    probes: int
    violations: int
    explained: int
    worst_residual: float
    worst_probe: str
    tolerance_absolute: float
    tolerance_relative: float

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "statement": self.statement, "provenance": self.provenance,
                "probes": self.probes, "violations": self.violations, "explained_by_uncertainty": self.explained,
                "worst_residual": self.worst_residual, "worst_probe": self.worst_probe,
                "tolerance_absolute": self.tolerance_absolute, "tolerance_relative": self.tolerance_relative}


def check_constraint(constraint: PhysicalConstraint, window: DesignWindow, base_rows: np.ndarray,
                     predict: Callable[[np.ndarray], Prediction], names: Sequence[str]) -> ConstraintCheck:
    """Run one constraint against ``predict``, which answers raw SI rows in the output's unit."""
    probes = constraint.probes(window, base_rows)
    if not probes:
        return ConstraintCheck(name=constraint.name, kind=constraint.kind, statement=constraint.statement,
                               provenance=constraint.provenance, probes=0, violations=0, explained=0,
                               worst_residual=0.0, worst_probe="(no probe fits inside the window)",
                               tolerance_absolute=constraint.tolerance_absolute,
                               tolerance_relative=constraint.tolerance_relative)
    rows = np.vstack([row for probe in probes for row in probe.rows()])
    answer = predict(rows)
    mean = np.asarray(answer.mean, dtype=float).reshape(-1)
    std = None if answer.std is None else np.asarray(answer.std, dtype=float).reshape(-1)
    cursor = 0
    violations = 0
    explained = 0
    worst = 0.0
    worst_note = ""
    for probe in probes:
        size = len(probe.rows())
        mean_a = float(mean[cursor])
        mean_b = float(mean[cursor + 1]) if size == 2 else mean_a
        cursor += size
        residual = float(constraint.residual(probe, mean_a, mean_b, names))
        tolerance = constraint.tolerance_absolute + constraint.tolerance_relative * constraint.scale(
            probe, mean_a, mean_b, names)
        if residual > worst:
            worst, worst_note = residual, probe.note
        if residual > tolerance:
            violations += 1
            if std is not None:
                width = float(std[cursor - size] + (std[cursor - 1] if size == 2 else 0.0))
                if residual <= _TOLERANCE_Z * width:
                    explained += 1
    return ConstraintCheck(name=constraint.name, kind=constraint.kind, statement=constraint.statement,
                           provenance=constraint.provenance, probes=len(probes), violations=violations,
                           explained=explained, worst_residual=worst, worst_probe=worst_note,
                           tolerance_absolute=constraint.tolerance_absolute,
                           tolerance_relative=constraint.tolerance_relative)


def check_constraints(constraints: Sequence[PhysicalConstraint], window: DesignWindow, base_rows: np.ndarray,
                      predict: Callable[[np.ndarray], Prediction], names: Sequence[str]) -> tuple[ConstraintCheck,
                                                                                                   ...]:
    """Every constraint's verdict on one model, in registration order."""
    return tuple(check_constraint(constraint, window, base_rows, predict, names) for constraint in constraints)
