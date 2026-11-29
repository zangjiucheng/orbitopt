"""Read models of the Science workspace: the E15-03 record, a seeded replay, slices and an acquisition.

Everything here is Qt-free and, apart from :func:`replay`, needs no numpy:
the numbers the Science tab shows are read straight out of the committed E15-03
registry report, so what is displayed *is* the experiment record, not a
re-telling of it. :func:`replay` is the honesty layer: it re-runs the recorded
study with its recorded parameters and compares every reproduced number
against the record's — timings excepted — so the tab can say *reproduced the
record* or name the paths where the two disagree.

Two separations the tab must keep visible, because the contract (E15-01) and
the registry (E15-03) make them the whole point:

* a **real evaluation** is one the simulator itself produced — a design point,
  a slice of the truth curve — and a **surrogate prediction** is a fitted
  metamodel's mean with its own uncertainty, never the truth;
* the **reference solution** is independent of both, and every comparison
  names which of the three it is quoting.

The acquisition is expected improvement on the replayed fit (minimising the
recorded output), computed here in the view: E15-05 owns the active-learning
loop, not a picture of what the surrogate would ask next.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping

__all__ = ["CaseRecord", "CaseSlice", "DesignRow", "ReferenceRow", "ReplayParams", "ReplayedCase", "ScoreRow",
           "SliceRow", "case_records", "load_record", "replay", "report_path", "slice_view"]

RECORD_FORMAT = "orbitopt-e15-03-surrogate-registry-1.0"
"""The ``format`` tag of the committed registry report this tab reads."""

RECORD_RELPATH = ("docs", "benchmarks", "e15_03_surrogate_registry.json")
"""Where the report sits inside the repository."""

_TIMING_KEYS = ("wall_time_s", "fit_seconds")
"""Measured times a replay cannot reproduce; stripped wherever they appear before comparing."""

_REPORT_ONLY_KEYS = ("digest", "markdown", "study_seconds")
"""Keys the bench added around ``study.to_dict()``; a replay has no reason to echo them."""


class ScienceRecordError(Exception):
    """The committed experiment record is missing or is not the report this tab reads."""


def report_path(start: Path | None = None) -> Path:
    """The committed E15-03 report, found by walking up from ``start`` (the package by default).

    ``FileNotFoundError`` (as ``ScienceRecordError``) when no ancestor holds it.
    """
    here = (start or Path(__file__).resolve()).parent
    for base in [here, *here.parents]:
        candidate = base.joinpath(*RECORD_RELPATH)
        if candidate.is_file():
            return candidate
    raise ScienceRecordError(f"no {'/'.join(RECORD_RELPATH)} at or above {here}")


def load_record(path: Path | None = None) -> dict:
    """The committed report document; ``ScienceRecordError`` when missing or of another format."""
    document = json.loads((path or report_path()).read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("format") != RECORD_FORMAT:
        raise ScienceRecordError(f"{path or '<default>'} is not a {RECORD_FORMAT} report")
    if not document.get("studies"):
        raise ScienceRecordError(f"{path or '<default>'} holds no studies")
    return document


def _comparable(document: Any) -> Any:
    """The study document minus every measured-time and bench-only key, wherever they sit."""
    if isinstance(document, Mapping):
        return {k: _comparable(v) for k, v in document.items()
                if k not in _REPORT_ONLY_KEYS and k not in _TIMING_KEYS}
    if isinstance(document, (list, tuple)):
        return [_comparable(v) for v in document]
    return document


def _diff(a: Any, b: Any, path: str = "") -> Iterator[str]:
    """The paths where two comparable study documents disagree, outermost first, differences named."""
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        for key in sorted(set(a) | set(b)):
            yield from _diff(a.get(key), b.get(key), f"{path}.{key}" if path else str(key))
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        for index, (left, right) in enumerate(zip(a, b)):
            yield from _diff(left, right, f"{path}[{index}]")
    elif a != b:
        yield f"{path or '<root>'}: record {a!r}, replay {b!r}"


@dataclass(frozen=True)
class ReplayParams:
    """What the bench recorded for one case, and what replaying it must therefore use."""

    n: int
    folds: int
    seed: int
    window_fraction: float
    test_fraction: float


@dataclass(frozen=True)
class ReferenceRow:
    """One model's reference comparison, exactly as the record wrote it, in the output's declared unit."""

    model: str
    surrogate_mean: float | None
    surrogate_std: float | None
    simulator: float | None
    reference: float | None
    difference: float | None
    tolerance: float | None
    passed: bool | None
    model_passed: bool | None


@dataclass(frozen=True)
class ScoreRow:
    """One model's scorecard as the record wrote it; ``None`` means the record says *not measured*."""

    model: str
    cv_rmse: float | None
    cv_r2: float | None
    test_rmse: float | None
    test_r2: float | None
    coverage_95: float | None
    z_std: float | None
    fit_seconds: float | None
    failure: str | None


def _number(row: Mapping[str, Any] | None, *keys: str) -> float | None:
    node: Any = row
    for key in keys:
        if not isinstance(node, Mapping) or node.get(key) is None:
            return None
        node = node[key]
    return float(node)


def _coverage(calibration: Mapping[str, Any] | None) -> float | None:
    coverage = (calibration or {}).get("coverage") or {}
    for key in ("0.95", 0.95):
        if key in coverage:
            return float(coverage[key])
    return None


@dataclass(frozen=True)
class CaseRecord:
    """One case's study inside the committed report, read as the record wrote it.

    The displayed tables come from ``study``; :func:`replay` produces the
    numbers ``replay`` recomputed and the verdict that the two agree.
    """

    study: Mapping[str, Any]
    meta: Mapping[str, Any]

    @property
    def model_id(self) -> str:
        return str(self.study["model_id"])

    @property
    def title(self) -> str:
        return str(self.study.get("title", self.model_id))

    @property
    def fidelity(self) -> str:
        return str(self.study["fidelity"])

    @property
    def output(self) -> str:
        return str(self.study["output"])

    @property
    def unit(self) -> str:
        return str(self.study["unit"])

    @property
    def digest(self) -> str:
        return str(self.study.get("digest", "—"))

    @property
    def input_names(self) -> tuple[str, ...]:
        return tuple(str(row["name"]) for row in self.study["window"]["inputs"])

    @property
    def params(self) -> ReplayParams:
        return ReplayParams(n=int(self.study["dataset"]["n"]), folds=int(self.study["folds"]),
                            seed=int(self.study["seed"]), window_fraction=float(self.study["window_fraction"]),
                            test_fraction=float(self.study["test_fraction"]))

    @property
    def source(self) -> Mapping[str, Any]:
        """Where the design came from and what it cost: evaluations, wall clock, sampler, seed."""
        return dict(self.study["source"])

    def scorecard(self) -> tuple[ScoreRow, ...]:
        return tuple(ScoreRow(
            model=str(row.get("label") or row.get("name") or "?"),
            cv_rmse=_number(row, "cross_validation", "pooled", "rmse"),
            cv_r2=_number(row, "cross_validation", "pooled", "r2"),
            test_rmse=_number(row, "test", "rmse"), test_r2=_number(row, "test", "r2"),
            coverage_95=_coverage(row.get("test_calibration")),
            z_std=_number(row, "test_calibration", "z_std"),
            fit_seconds=_number(row, "fit_seconds"), failure=row.get("failure")) for row in self.study["models"])

    def reference_rows(self) -> tuple[ReferenceRow, ...]:
        rows = []
        for row in self.study["models"]:
            comparison = row.get("reference")
            rows.append(ReferenceRow(
                model=str(row.get("label") or row.get("name") or "?"),
                surrogate_mean=_number(comparison, "surrogate_mean"),
                surrogate_std=_number(comparison, "surrogate_std"),
                simulator=_number(comparison, "model_value"),
                reference=_number(comparison, "reference_value"),
                difference=_number(comparison, "surrogate_difference"),
                tolerance=_number(comparison, "model_tolerance"),
                passed=(comparison or {}).get("surrogate_passed"),
                model_passed=(comparison or {}).get("model_passed")))
        return tuple(rows)


def case_records(report: Mapping[str, Any]) -> tuple[CaseRecord, ...]:
    """One :class:`CaseRecord` per study in the report, in the report's order."""
    return tuple(CaseRecord(study=row, meta=report.get("run", {})) for row in report["studies"])


# --------------------------------------------------------------------------------------------- the replay

@dataclass(frozen=True)
class DesignRow:
    """One design point: a *real* evaluation of the simulator there, and which side of the split it fell on."""

    index: int
    x_si: tuple[float, ...]
    y: float
    split: str


@dataclass(frozen=True)
class SliceRow:
    """One point of a one-input slice: the real simulator's answer, the surrogate's, and the acquisition."""

    x_si: float
    truth: float
    mean: float
    std: float | None
    acq: float


@dataclass(frozen=True)
class ReplayedCase:
    """One recorded case as the replay re-ran it: the study, its design, and the verdict against the record.

    ``digest``/``matches_record``/``mismatch_paths`` compare every number the
    replay can reproduce against the record's — measured times excepted.
    ``design`` and the study are the real evaluations the replay itself spent;
    the scorecard and reference tables keep coming from ``record``.
    """

    record: CaseRecord
    study: Any
    train: Any
    design: tuple[DesignRow, ...]
    digest: str
    record_digest: str
    matches_record: bool
    mismatch_paths: tuple[str, ...]
    y_stats: Mapping[str, float]
    train_count: int
    test_count: int
    wall_time_s: float


@dataclass(frozen=True)
class CaseSlice:
    """One input swept across the design window with everything else at the window centre."""

    input: str
    unit: str
    si_scale: float
    model_label: str
    rows: tuple[SliceRow, ...]


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _expected_improvement(mean: float, std: float | None, best: float) -> float:
    """Expected improvement of a normal prediction against the best observed value (minimising).

    A prediction that claims no uncertainty has no exploration value, so the
    acquisition reads zero there rather than a made-up number.
    """
    if std is None or std <= 0.0:
        return 0.0
    z = (best - mean) / std
    return (best - mean) * _phi(z) + std * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _replay_document(study: Any) -> dict:
    """``study.to_dict()`` reduced to plain JSON the record's comparable document can meet."""
    import numpy as np

    def plain(value: Any) -> Any:
        if isinstance(value, Mapping):
            return {str(k): plain(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)):
            return [plain(v) for v in value]
        if isinstance(value, np.ndarray):
            return [plain(v) for v in value.tolist()]
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        return value

    return plain(study.to_dict())


def replay(record: CaseRecord) -> ReplayedCase:
    """Re-run ``record``'s study exactly as the record ran it: its parameters, its seed, its roster.

    The expensive half of the tab (a study's cross-validation fits each model
    ``folds + 1`` times); :func:`slice_view` then stays cheap so switching the
    sliced input or the plotted model does not cost another study.
    """
    import numpy as np
    import orbitopt.science as sci
    from orbitopt.optimization import canonical_digest
    from orbitopt.science.surrogates import default_models, surrogate_study

    study = surrogate_study(sci.case(record.model_id), models=default_models(), n=record.params.n,
                            folds=record.params.folds, seed=record.params.seed,
                            window_fraction=record.params.window_fraction,
                            test_fraction=record.params.test_fraction)
    replay_document = _comparable(_replay_document(study))
    replay_digest = "sha256:" + canonical_digest(replay_document)
    record_digest = "sha256:" + canonical_digest(_comparable(dict(record.study)))
    mismatch = () if replay_digest == record_digest else tuple(
        _diff(_comparable(dict(record.study)), replay_document))
    # ``record.study["digest"]`` hashes the document the bench wrote, times included;
    # this pair hashes both sides in the same comparable form, so they can meet.

    dataset = study.dataset
    first = study.models[0]
    train_set = set(first.train_indices)
    train = dataset.subset([pos for pos, index in enumerate(dataset.indices) if index in train_set])
    design = tuple(DesignRow(index=index, x_si=tuple(float(value) for value in dataset.x_si[pos]),
                             y=float(dataset.y[pos]), split="train" if index in train_set else "test")
                   for pos, index in enumerate(dataset.indices))
    return ReplayedCase(
        record=record, study=study, train=train, design=design, digest=replay_digest,
        record_digest=record_digest, matches_record=replay_digest == record_digest, mismatch_paths=mismatch,
        y_stats={"mean": float(np.mean(dataset.y)), "std": float(np.std(dataset.y)),
                 "min": float(np.min(dataset.y)), "max": float(np.max(dataset.y))},
        train_count=len(first.train_indices), test_count=len(first.test_indices),
        wall_time_s=float(study.wall_time_s))


def slice_view(replayed: ReplayedCase, *, input_name: str | None = None, model_index: int = 0,
               grid: int = 81) -> CaseSlice:
    """Sweep one input across the window: the simulator's truth, the fitted model's mean and interval, its EI.

    The truth row is a real evaluation of the case at that point — the same
    evaluator the design rows came from — and the mean and interval come from
    refitting the record's roster model on the replayed training pool. The
    acquisition is expected improvement against the best training value.
    """
    import numpy as np
    import orbitopt.science as sci
    from orbitopt.science.surrogates import default_models

    window = replayed.study.window
    names = list(window.names)
    column = names.index(input_name) if input_name else 0
    xs = np.linspace(window.lower_si[column], window.upper_si[column], int(grid))
    points = np.tile(window.center_si, (int(grid), 1))
    points[:, column] = xs
    experiment = sci.case(replayed.record.model_id)
    truth = [float(experiment.evaluate({name: float(row[i]) for i, name in enumerate(names)},
                                       replayed.study.fidelity).outputs[replayed.study.output])
             for row in points]
    model = default_models()[int(model_index)]
    prediction = model.fit(replayed.train).predict_si(points)
    stds = None if prediction.std is None else [float(v) for v in prediction.std]
    best = float(np.min(replayed.train.y))
    rows = tuple(SliceRow(x_si=float(x), truth=float(t), mean=float(mu),
                          std=None if stds is None else stds[i],
                          acq=_expected_improvement(float(mu), None if stds is None else stds[i], best))
                 for i, (x, t, mu) in enumerate(zip(xs, truth, prediction.mean)))
    field = experiment.contract.field(names[column])
    unit_spec = experiment.contract.reference.inputs[names[column]]
    unit = str(unit_spec.get("unit", field.unit))
    return CaseSlice(input=names[column], unit=unit, si_scale=float(sci.to_si(field, 1.0, unit)),
                     model_label=model.label, rows=rows)
