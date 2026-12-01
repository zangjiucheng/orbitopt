"""Generalization and out-of-distribution extrapolation for leakage-free feature sets (E15C-06).

E15-04 measured physics features by cross-validation *inside* the window they
were derived over. That measures interpolation, and on the manufactured cases it
measured interpolation of a closed form the features themselves encode — both
weaknesses are fixed upstream (the leakage audit refuses encoded targets; this
module refuses to score inside the box only), and this module answers the
question that actually matters for a metamodel programme: *does the feature set
still help when you fit inside a window and score outside it?*

A study fits once — inside the set's registered window — and scores on several
test regimes: the same window (an interpolation baseline), the full declared box
(corner extrapolation in every input at once), and one shifted window per input
whose face touches that input's declared bound while every other input stays in
the training range (one-axis extrapolation). Both arms fit the same rows, predict
the same regime rows, and are scored in the output's unit; physical constraints
are asked of both arms *on the regime rows*, which is where an extrapolating
model fails first and where a raw-arm violation rate that a physics arm does not
share is the interesting number.

Nothing here fits without passing the leakage gate first: the study runs
:func:`~orbitopt.science.physics_features.leakage.generalization_feature_set`
before its first sample, so a set that encodes its target's closed form is
refused with its measured affine residual in the message, not evaluated quietly.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from orbitopt.optimization import canonical_digest

from ..errors import ContractError, PhysicsFeatureError, SurrogateError
from ..registry import ExperimentCase
from ..surrogates.base import FittedSurrogate, Prediction, Surrogate, regression_metrics
from ..surrogates.design import DesignWindow, SurrogateDataset, design_window, sample_design
from ..surrogates.study import default_models
from .base import PhysicsFeatureSet, featurize, feature_set
from .consistency import check_constraints
from .leakage import LEAKAGE_RESIDUAL_RELATIVE, LeakageAudit, audit_feature_set

GENERALIZATION_SCHEMA_VERSION = "1.0"
"""The ``schemaVersion`` of a generalization study document."""

GENERALIZATION_FORMAT = "orbitopt-physics-generalization-1.0"
"""The ``format`` tag of a generalization study document."""

INTERPOLATION = "interpolation"
EXTRAPOLATION = "extrapolation"
"""``RegimeResult.kind``: scored inside the training window, or outside it."""


@dataclass(frozen=True)
class RegimeResult:
    """One test regime of a generalization study: both arms' error and violation counts on the regime's rows."""

    name: str
    kind: str
    description: str
    window: DesignWindow
    n_rows: int
    raw_rmse: float
    raw_mae: float
    physics_rmse: float
    physics_mae: float
    per_model: tuple[tuple[str, float, float], ...]
    constraint_probes: tuple[int, int]
    constraint_violations: tuple[int, int]
    unexplained_violations: tuple[int, int]
    failure: str = ""

    @property
    def rmse_ratio(self) -> float | None:
        """physics over raw on this regime, when raw has any error to divide by."""
        return self.physics_rmse / self.raw_rmse if self.raw_rmse > 0.0 else None

    def to_dict(self) -> dict:
        return {"name": self.name, "kind": self.kind, "description": self.description,
                "window": self.window.to_dict(), "n_rows": self.n_rows,
                "raw": {"rmse": self.raw_rmse, "mae": self.raw_mae,
                        "constraint_probes": self.constraint_probes[0],
                        "constraint_violations": self.constraint_violations[0],
                        "unexplained_violations": self.unexplained_violations[0]},
                "physics": {"rmse": self.physics_rmse, "mae": self.physics_mae,
                            "constraint_probes": self.constraint_probes[1],
                            "constraint_violations": self.constraint_violations[1],
                            "unexplained_violations": self.unexplained_violations[1]},
                "rmse_ratio": self.rmse_ratio, "failure": self.failure or None,
                "per_model": [{"model": label, "raw_rmse": raw, "physics_rmse": physics}
                              for label, raw, physics in self.per_model]}


@dataclass(frozen=True)
class GeneralizationStudy:
    """One leakage-free case, fitted inside its window, scored across regimes that leave it.

    ``leakage`` is the audit that admitted the study; the document carries it so
    a reader never has to trust the prose that this was a clean evaluation.
    """

    model_id: str
    title: str
    output: str
    unit: str
    fidelity: str
    train_n: int
    test_n: int
    seed: int
    document: Mapping[str, Any]
    leakage: LeakageAudit
    regimes: tuple[RegimeResult, ...]
    wall_time_s: float

    @property
    def train_window(self) -> DesignWindow:
        """The window every arm was fitted inside — the first regime, the interpolation baseline."""
        return self.regimes[0].window

    def to_dict(self) -> dict:
        return {"schemaVersion": GENERALIZATION_SCHEMA_VERSION, "format": GENERALIZATION_FORMAT,
                "model_id": self.model_id, "title": self.title, "output": self.output, "unit": self.unit,
                "fidelity": self.fidelity, "train_n": self.train_n, "test_n": self.test_n, "seed": self.seed,
                "train_window": self.train_window.to_dict(), "physics": dict(self.document),
                "leakage_audit": self.leakage.to_dict(),
                "unit_of_independence": "one regime scored by one model: every number below is a "
                                        "fitted-model mean over that roster and violations summed over constraints",
                "regimes": [regime.to_dict() for regime in self.regimes], "wall_time_s": self.wall_time_s}

    def json(self, indent: int | None = 2) -> str:
        """``to_dict`` as JSON text, non-finite floats written as ``null``."""
        return json.dumps(_jsonable(self.to_dict()), indent=indent, allow_nan=False)

    def digest(self) -> str:
        """A ``sha256:`` digest over the study, so a report can pin it by content; wall time is not content."""
        document = self.to_dict()
        document.pop("wall_time_s", None)
        return "sha256:" + canonical_digest(_jsonable(document))

    def markdown(self) -> str:
        """The study as one report table: regime by regime, error and violations for both arms."""
        lines = [f"### {self.title} — `{self.model_id}`", "",
                 f"Fitted inside a fraction {self.document['window_fraction']:g} window of the declared box "
                 f"({self.train_n} designs, `{self.fidelity}`, seed {self.seed}); scored on {self.test_n} fresh "
                 f"designs per regime. Leakage audit: affine residual {self.leakage.residual_relative:.3f} of the "
                 f"target spread against a ceiling of {self.leakage.threshold:g} — admissible.", "",
                 "| regime | kind | raw RMSE | physics RMSE | phys/raw | raw violations | physics violations |",
                 "| --- | --- | --- | --- | --- | --- | --- |"]
        skipped = []
        for regime in self.regimes:
            if regime.failure:
                skipped.append(f"{regime.name}: {regime.failure}")
                lines.append(f"| {regime.name} | {regime.kind} | n/a | n/a | — | n/a | n/a |")
                continue
            ratio = "—" if regime.rmse_ratio is None else f"{regime.rmse_ratio:.3f}"
            lines.append(f"| {regime.name} | {regime.kind} | {regime.raw_rmse:.4g} | {regime.physics_rmse:.4g} | "
                         f"{ratio} | {regime.constraint_violations[0]} / {regime.constraint_probes[0]} | "
                         f"{regime.constraint_violations[1]} / {regime.constraint_probes[1]} |")
        lines.append("")
        for note in skipped:
            lines.append(f"Not scorable — {note}.")
        if skipped:
            lines.append("")
        return "\n".join(lines)


def _declared_box(experiment: ExperimentCase) -> DesignWindow:
    """The contract's own input box as a design window: the full-declared-box regime."""
    model = experiment.contract
    fields = [model.field(name) for name in [f.name for f in model.inputs]]
    return DesignWindow(model_id=model.model_id, names=tuple(f.name for f in fields),
                        lower_si=tuple(f.lower * f.si_scale for f in fields),
                        upper_si=tuple(f.upper * f.si_scale for f in fields),
                        unit=tuple(f.unit for f in fields),
                        integer=tuple(f.kind == "integer" for f in fields))


def _shift_window(base: DesignWindow, axis: int, low: float, high: float) -> DesignWindow:
    """``base`` with one axis re-ranged; other axes stay exactly where the training window had them."""
    lowers = list(base.lower_si)
    uppers = list(base.upper_si)
    lowers[axis], uppers[axis] = low, high
    return DesignWindow(model_id=base.model_id, names=base.names, lower_si=tuple(lowers), upper_si=tuple(uppers),
                        unit=base.unit, integer=base.integer)


def _regimes(train: DesignWindow, declared: DesignWindow) -> list[tuple[str, str, str, DesignWindow]]:
    """The study's scoring regimes: interpolation baseline, full box, one shifted window per axis."""
    regimes = [("train-window", INTERPOLATION,
                "the training window itself: the interpolation baseline the extrapolation rows are read against",
                train),
               ("full-box", EXTRAPOLATION,
                "the contract's full declared box: every input beyond the training face at once, corners included",
                declared)]
    for axis, name in enumerate(train.names):
        low_face = train.lower_si[axis] - max(train.upper_si[axis] - train.lower_si[axis], 0.0)
        for side, low, high, label in (("low", max(low_face, declared.lower_si[axis]),
                                       train.lower_si[axis], "downwards"),
                                       ("high", train.upper_si[axis],
                                        min(train.upper_si[axis] + (train.upper_si[axis] - train.lower_si[axis]),
                                            declared.upper_si[axis]), "upwards")):
            if high - low <= 0.0:
                continue
            regimes.append((f"shift-{name}-{side}", EXTRAPOLATION,
                            f"a {name} band one training width wide, touching the declared {'upper' if side == 'high' else 'lower'} "
                            f"bound and extrapolating {label}, all other inputs held inside the training range",
                            _shift_window(train, axis, low, high)))
    return regimes


def _score_regime(experiment: ExperimentCase, features: PhysicsFeatureSet, train_ds: SurrogateDataset,
                  models: Sequence[Surrogate], window: DesignWindow, seed: int, fidelity: str | None,
                  test_n: int) -> RegimeResult:
    """Sample one regime, score both pre-fitted arms on it, and probe both arms' physics there."""
    test = sample_design(experiment, window, test_n, seed=seed, fidelity=fidelity, output=features.output)
    raw_x = test.x_si
    names = list(train_ds.window.names)
    physics_ds = featurize(features, train_ds)
    per_model: list[tuple[str, float, float]] = []
    rmse = {0: [], 1: []}
    mae = {0: [], 1: []}
    probes = [0, 0]
    violations = [0, 0]
    unexplained = [0, 0]
    for model in models:
        raw_fit = model.fit(train_ds)
        phys_fit = model.fit(physics_ds)
        for arm, fitted in ((0, raw_fit), (1, phys_fit)):
            guess = _predict_arm(features, fitted, raw_x, names, arm)
            metrics = regression_metrics(test.y, guess.mean)
            rmse[arm].append(metrics.rmse)
            mae[arm].append(metrics.mae)
            checks = check_constraints(features.constraints, window, raw_x,
                                       lambda rows, _f=fitted, _a=arm: _predict_arm(features, _f, rows, names, _a),
                                       names)
            probes[arm] += sum(check.probes for check in checks)
            violations[arm] += sum(check.violations for check in checks)
            unexplained[arm] += sum(check.violations - check.explained for check in checks)
        raw_model_rmse, phys_model_rmse = rmse[0][-1], rmse[1][-1]
        per_model.append((model.label, raw_model_rmse, phys_model_rmse))
    return RegimeResult(name="", kind="", description="", window=window, n_rows=test.n,
                        raw_rmse=float(np.mean(rmse[0])), raw_mae=float(np.mean(mae[0])),
                        physics_rmse=float(np.mean(rmse[1])), physics_mae=float(np.mean(mae[1])),
                        per_model=tuple(per_model), constraint_probes=(probes[0], probes[1]),
                        constraint_violations=(violations[0], violations[1]),
                        unexplained_violations=(unexplained[0], unexplained[1]))


def _predict_arm(features: PhysicsFeatureSet, fitted: FittedSurrogate, rows: np.ndarray, names: Sequence[str],
                 arm: int) -> Prediction:
    """Predict raw SI rows in output units through the arm: 0 is the raw arm, 1 the featurized one."""
    if arm == 0:
        return fitted.predict_si(rows)
    return features.invert_prediction(rows, fitted.predict_si(features.design_matrix(rows, names)), names)


def extrapolation_study(experiment: ExperimentCase, models: Sequence[Surrogate] | None = None, n: int = 64,
                        test_n: int = 48, seed: int = 0, fidelity: str | None = None,
                        threshold: float = LEAKAGE_RESIDUAL_RELATIVE) -> GeneralizationStudy:
    """Fit inside the registered window, score across regimes that leave it — only for leakage-free sets.

    The gate runs before any model is fitted: the training rows are sampled, the
    set is audited on them, and an inadmissible set raises
    ``PhysicsFeatureError`` naming its declared level or its measured affine
    residual. ``fidelity`` defaults to the contract's lowest checkable one; both
    arms see the same training rows and the same regime rows, one sample each.
    """
    started = time.perf_counter()
    features = feature_set(experiment.contract.model_id)
    roster = tuple(default_models() if models is None else models)
    if not roster:
        raise PhysicsFeatureError("a generalization study needs at least one model")
    if n < 8 or test_n < 4:
        raise SurrogateError(f"a generalization study needs at least 8 training and 4 test rows, got {n}, {test_n}")
    if not 0.0 <= threshold < 1.0:
        raise PhysicsFeatureError(f"the leakage threshold must be in [0, 1), got {threshold!r}")
    train = design_window(experiment, features.window_fraction)
    train_ds = sample_design(experiment, train, n, seed=int(seed), fidelity=fidelity, output=features.output)
    audit = audit_feature_set(features, train_ds.x_si, train_ds.y, list(train.names), threshold=threshold)
    if not audit.generalization_admissible:
        raise PhysicsFeatureError(f"generalization evaluation refused: {audit.refusal_reason}")
    declared = _declared_box(experiment)
    regimes: list[RegimeResult] = []
    for index, (name, kind, description, window) in enumerate(_regimes(train, declared)):
        try:
            scored = _score_regime(experiment, features, train_ds, roster, window, int(seed) + 1000 + index,
                                   fidelity, test_n)
        except ContractError as exc:
            scored, reason = None, str(exc)
        result = RegimeResult(name=name, kind=kind, description=description, window=window,
                              n_rows=scored.n_rows if scored else 0,
                              raw_rmse=scored.raw_rmse if scored else float("nan"),
                              raw_mae=scored.raw_mae if scored else float("nan"),
                              physics_rmse=scored.physics_rmse if scored else float("nan"),
                              physics_mae=scored.physics_mae if scored else float("nan"),
                              per_model=scored.per_model if scored else (),
                              constraint_probes=scored.constraint_probes if scored else (0, 0),
                              constraint_violations=scored.constraint_violations if scored else (0, 0),
                              unexplained_violations=scored.unexplained_violations if scored else (0, 0),
                              failure="" if scored else reason)
        regimes.append(result)
    return GeneralizationStudy(model_id=features.model_id, title=experiment.contract.title, output=features.output,
                               unit=experiment.contract.field(features.output).unit,
                               fidelity=train_ds.source.fidelity, train_n=int(n), test_n=int(test_n),
                               seed=int(seed), document=features.document(), leakage=audit,
                               regimes=tuple(regimes), wall_time_s=time.perf_counter() - started)


def _jsonable(data: Any) -> Any:
    """Plain JSON types: tuples to lists, numpy scalars to floats, non-finite floats to ``None``."""
    if isinstance(data, Mapping):
        return {str(key): _jsonable(value) for key, value in data.items()}
    if isinstance(data, (tuple, list, np.ndarray)):
        return [_jsonable(value) for value in (data.tolist() if isinstance(data, np.ndarray) else data)]
    if isinstance(data, bool):
        return data
    if isinstance(data, (np.floating, float)):
        value = float(data)
        return value if math.isfinite(value) else None
    if isinstance(data, np.integer):
        return int(data)
    return data
