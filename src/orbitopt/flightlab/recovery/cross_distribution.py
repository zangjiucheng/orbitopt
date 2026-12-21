"""R02-08 (task #623): cross-distribution calibration acceptance gate.

Resolves the two TBDs in the task before any gate is run:

* **Which distributions count as cross-distribution.** A distribution is
  cross-distribution relative to a declared reference distribution when
  its generating process differs from the reference's -- a different
  family, or the same family with different parameters -- and the
  difference is declared along one of the shift axes frozen here
  (``mean``, ``variance``, ``tail``, ``correlation``, or ``family``).
  A resample of the reference distribution, or a shift left undeclared,
  does not count. An acceptance suite must cover every required axis
  (``REQUIRED_SHIFT_AXES``, the four shift kinds E16C-07 already grades)
  with at least one cross-distribution; a suite that only probes one
  kind of shift is not a cross-distribution suite.
* **Gate metric and threshold (frozen).** Per distribution, the
  expected calibration error (ECE) of
  :func:`~orbitopt.flightlab.recovery.calibration.calibration_report`
  over the default calibration bins, with the confidence level and
  minimum bin size pinned below. A cross-distribution passes when it
  has at least ``MIN_N_PER_DISTRIBUTION`` pairs and its ECE is at most
  ``ECE_THRESHOLD``. A distribution with too few pairs fails, never
  passes by default, and a malformed pair raises (boundary check in
  ``calibration_report``).

The gate is a pure function of the declared distributions and the
(prediction, outcome) pairs. It records pass/fail per distribution --
in-distribution entries included, marked ``gate_applies: False`` --
so a risk-acceptance decision can see which shifts were actually
graded, not just an aggregate. E27 risk methods consume this verdict;
they do not re-derive the threshold.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

from orbitopt.flightlab.recovery.calibration import (
    DEFAULT_CALIBRATION_BINS,
    calibration_report,
)

__all__ = [
    "ECE_THRESHOLD",
    "GATE_ID",
    "GATE_VERSION",
    "MIN_N_PER_DISTRIBUTION",
    "REQUIRED_SHIFT_AXES",
    "SHIFT_AXES",
    "DistributionSpec",
    "distribution_spec",
    "evaluate_cross_distribution_gate",
    "frozen_protocol",
    "gate_passed",
]

GATE_ID = "r02-08-cross-distribution-calibration"
GATE_VERSION = "1.0"

#: Shift axes a distribution may differ from the reference along.
SHIFT_AXES: tuple[str, ...] = ("mean", "variance", "tail", "correlation", "family")
#: Every axis an acceptance suite must cover at least once.
REQUIRED_SHIFT_AXES: tuple[str, ...] = ("mean", "variance", "tail", "correlation")
#: Declared shift axis for the reference distribution itself.
REFERENCE_SHIFT_AXIS = "none"

#: Frozen gate metric and threshold.
ECE_THRESHOLD = 0.05
MIN_N_PER_DISTRIBUTION = 50
_CALIBRATION_LEVEL = 0.95
_CALIBRATION_MIN_BIN_N = 5


@dataclass(frozen=True)
class DistributionSpec:
    """A named generating distribution, declared against a reference.

    ``parameters`` is a canonical sorted tuple of ``(name, value)``
    pairs; two specs are the same distribution iff their ``family``
    and ``parameters`` agree. ``shift_axis`` records *how* this
    distribution differs from the reference (``"none"`` only for the
    reference itself).
    """

    name: str
    family: str
    shift_axis: str
    parameters: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError(f"distribution name must be a non-empty string, got {self.name!r}")
        if not self.family or not isinstance(self.family, str):
            raise ValueError(f"distribution {self.name!r} family must be a non-empty string")
        if self.shift_axis not in (*SHIFT_AXES, REFERENCE_SHIFT_AXIS):
            raise ValueError(
                f"distribution {self.name!r} shift_axis must be one of "
                f"{(*SHIFT_AXES, REFERENCE_SHIFT_AXIS)}, got {self.shift_axis!r}")
        raw_params = self.parameters or ()
        if isinstance(raw_params, Mapping):
            items = list(raw_params.items())
        else:
            items = list(raw_params)
        seen: set[str] = set()
        canonical: list[tuple[str, float]] = []
        for item in items:
            if isinstance(item, (str, bytes)) or not hasattr(item, "__len__") or len(item) != 2:
                raise ValueError(
                    f"distribution {self.name!r} parameter must be a (key, value) pair, got {item!r}")
            k, v = str(item[0]), float(item[1])
            if not math.isfinite(v):
                raise ValueError(
                    f"distribution {self.name!r} parameter {k!r} must be finite, got {item[1]!r}")
            if k in seen:
                raise ValueError(f"distribution {self.name!r} has duplicate parameter {k!r}")
            seen.add(k)
            canonical.append((k, v))
        object.__setattr__(self, "parameters", tuple(sorted(canonical)))


def distribution_spec(name: str, family: str, shift_axis: str,
                      parameters: Mapping[str, float] | None = None) -> DistributionSpec:
    """Build a validated :class:`DistributionSpec`.

    Boundary guard: ``shift_axis`` must be a frozen axis (or ``"none"``
    for the reference). The reference's parameters define the baseline
    that cross-distributions are compared against.
    """
    if not name or not isinstance(name, str):
        raise ValueError(f"distribution name must be a non-empty string, got {name!r}")
    if not family or not isinstance(family, str):
        raise ValueError(f"distribution {name!r} family must be a non-empty string")
    if shift_axis not in (*SHIFT_AXES, REFERENCE_SHIFT_AXIS):
        raise ValueError(
            f"distribution {name!r} shift_axis must be one of "
            f"{(*SHIFT_AXES, REFERENCE_SHIFT_AXIS)}, got {shift_axis!r}")
    params = tuple(sorted((str(k), float(v)) for k, v in (parameters or {}).items()))
    return DistributionSpec(name=name, family=family, shift_axis=shift_axis,
                            parameters=params)


def _as_spec(value: DistributionSpec | Mapping[str, Any]) -> DistributionSpec:
    if isinstance(value, DistributionSpec):
        return value
    if not isinstance(value, Mapping):
        raise ValueError(f"distribution spec must be a mapping or DistributionSpec, got {value!r}")
    return distribution_spec(
        str(value.get("name", "")), str(value.get("family", "")),
        str(value.get("shift_axis", "")), value.get("parameters") or {})


def frozen_protocol() -> dict[str, Any]:
    """The frozen gate definition, with a self-consistency digest.

    The digest is over every constant the verdict depends on, so a
    report can prove it was judged by this protocol and not a tuned
    variant of it.
    """
    protocol: dict[str, Any] = {
        "id": GATE_ID,
        "version": GATE_VERSION,
        "frozen": True,
        "metric": "ece",
        "metric_definition": (
            "size-weighted mean absolute gap between observed and mean "
            "predicted probability over DEFAULT_CALIBRATION_BINS, as "
            "computed by calibration_report"),
        "ece_threshold": ECE_THRESHOLD,
        "min_n_per_distribution": MIN_N_PER_DISTRIBUTION,
        "bin_edges": [float(e) for e in DEFAULT_CALIBRATION_BINS],
        "confidence_level": _CALIBRATION_LEVEL,
        "min_bin_n": _CALIBRATION_MIN_BIN_N,
        "shift_axes": list(SHIFT_AXES),
        "required_shift_axes": list(REQUIRED_SHIFT_AXES),
        "rule": ("every cross-distribution passes (n >= min and ece <= "
                 "threshold) and every required shift axis is covered by "
                 "at least one cross-distribution; insufficient data fails"),
    }
    digest = "sha256:" + hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    return {**protocol, "digest": digest}


def _check_against_reference(spec: DistributionSpec, reference: DistributionSpec) -> None:
    """A shift declaration must agree with the actual family/parameters."""
    same = (spec.family, spec.parameters) == (reference.family, reference.parameters)
    if spec.shift_axis == REFERENCE_SHIFT_AXIS and not same:
        raise ValueError(
            f"distribution {spec.name!r} differs from reference "
            f"{reference.name!r} (family/parameters) but declares shift_axis 'none'")
    if spec.shift_axis != REFERENCE_SHIFT_AXIS and same:
        raise ValueError(
            f"distribution {spec.name!r} declares shift_axis {spec.shift_axis!r} "
            f"but is the same family/parameters as reference {reference.name!r}")


def evaluate_cross_distribution_gate(
        pairs_by_distribution: Mapping[str, Iterable[Sequence[float]]],
        distributions: Mapping[str, DistributionSpec | Mapping[str, Any]],
        reference: str) -> dict[str, Any]:
    """Grade (prediction, outcome) pairs per distribution against the gate.

    Returns a JSON-serializable report: the frozen protocol, one record
    per declared distribution (pass/fail and reasons for cross
    distributions; metric-only, ``gate_applies: False``, for the
    reference), the covered required axes, and the overall verdict.
    """
    if not pairs_by_distribution:
        raise ValueError("cross-distribution gate needs at least one distribution")
    if reference not in distributions:
        raise ValueError(f"reference distribution {reference!r} not declared")
    specs = {name: _as_spec(value) for name, value in distributions.items()}
    for name, spec in specs.items():
        if spec.name != name:
            raise ValueError(
                f"distribution key {name!r} does not match spec.name {spec.name!r}")
    if set(specs) != set(pairs_by_distribution):
        raise ValueError(
            f"pairs and distributions must name the same distributions, got "
            f"{sorted(pairs_by_distribution)} vs {sorted(specs)}")
    ref = specs[reference]
    if ref.shift_axis != REFERENCE_SHIFT_AXIS:
        raise ValueError(f"reference distribution {reference!r} must declare "
                         f"shift_axis 'none', got {ref.shift_axis!r}")
    for spec in specs.values():
        _check_against_reference(spec, ref)

    records: list[dict[str, Any]] = []
    covered: set[str] = set()
    failures: list[str] = []
    for name in sorted(specs):
        spec = specs[name]
        pairs = list(pairs_by_distribution[name])
        is_cross = spec.shift_axis != REFERENCE_SHIFT_AXIS
        record: dict[str, Any] = {
            "name": name,
            "family": spec.family,
            "shift_axis": spec.shift_axis,
            "parameters": dict(spec.parameters),
            "kind": "cross_distribution" if is_cross else "in_distribution",
            "gate_applies": is_cross,
            "n": len(pairs),
            "ece": None,
            "brier_score": None,
            "pass": None,
            "reasons": [],
        }
        if not pairs:
            record["reasons"] = ["no pairs supplied"]
            if is_cross:
                record["pass"] = False
                failures.append(f"{name}: no pairs supplied")
            records.append(record)
            continue
        report = calibration_report(pairs, DEFAULT_CALIBRATION_BINS,
                                    _CALIBRATION_LEVEL, _CALIBRATION_MIN_BIN_N)
        record["ece"] = report["ece"]
        record["brier_score"] = report["brier"]["score"]
        if not is_cross:
            records.append(record)
            continue
        covered.add(spec.shift_axis)
        reasons = []
        if record["n"] < MIN_N_PER_DISTRIBUTION:
            reasons.append(
                f"n={record['n']} below minimum {MIN_N_PER_DISTRIBUTION}")
        if report["ece"] > ECE_THRESHOLD:
            reasons.append(
                f"ece={report['ece']:.6f} above threshold {ECE_THRESHOLD}")
        record["reasons"] = reasons
        record["pass"] = not reasons
        if reasons:
            failures.append(f"{name}: " + "; ".join(reasons))
        records.append(record)

    missing = [axis for axis in REQUIRED_SHIFT_AXES if axis not in covered]
    if missing:
        failures.append(
            "required shift axes not covered by any cross-distribution: "
            + ", ".join(missing))

    return {
        "protocol": frozen_protocol(),
        "reference": reference,
        "per_distribution": records,
        "required_shift_axes_covered": sorted(covered & set(REQUIRED_SHIFT_AXES)),
        "required_shift_axes_missing": missing,
        "failures": failures,
        "pass": not failures,
    }


def gate_passed(report: Mapping[str, Any]) -> bool:
    """Whether a gate report's overall verdict is a pass."""
    return bool(report.get("pass"))
