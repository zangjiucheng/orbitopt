"""The Experiment Artifact Standard: versioned, strict-JSON campaign artifacts (E15C-07).

A benchmark campaign artifact — the E15-10 campaign document and every successor —
is strict RFC 8259 JSON. No bare ``NaN``, ``Infinity`` or ``-Infinity`` token ever
reaches a file: ``dumps_strict`` serialises with ``allow_nan=False`` (after
mapping any non-finite float to ``null``), and ``loads_strict`` refuses to parse
a document that carries one. Science Workspace, experiment databases and
cross-language SDKs all parse artifacts with standard parsers, so a producer
that emits Python's non-standard tokens writes files those consumers reject.

An unmeasured statistic is ``null`` paired with an explicit typed status, never
a ``NaN`` carrying an unspoken reason. The status vocabulary is
``ARTIFACT_STATUSES``: ``ok`` (measured), ``not_run`` (the experiment that would
produce it did not run), ``fit_failed`` (the fit behind it did not converge),
``undefined`` (mathematically undefined on the data at hand, e.g. an interval
over zero rows). An object holding nullable statistics declares its own
``status``, so ``null`` is always read together with its reason.

Artifacts carry a ``schemaVersion`` and validate against a packaged schema
before they are written, the same way ``SimulationRun.to_dict`` validates
against ``scientific-run-1.0.json``. The first instance of the schema,
``experiment-artifact-1.0.json``, describes the campaign format written by
``benchmarks/bench_e15_10_campaign.py``. ``tests/test_e15c_07_artifact_standard.py``
holds the CI line: every JSON file under ``benchmarks/results/`` must pass
``loads_strict``, so a newly generated artifact that violates the standard
fails the build where it lands.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from orbitopt.optimization import schema_errors

from .errors import ScienceError

__all__ = ["ARTIFACT_SCHEMA", "ARTIFACT_SCHEMA_VERSION", "ARTIFACT_STATUSES", "ArtifactFormatError",
           "CAMPAIGN_FORMAT", "CAMPAIGN_SCHEMAS", "dumps_strict", "ensure_strict", "loads_strict", "read_artifact",
           "to_strict", "validate_artifact", "write_artifact"]

ARTIFACT_SCHEMA_VERSION = "1.0"
ARTIFACT_SCHEMA = "experiment-artifact-1.0.json"
"""The Experiment Artifact Schema every campaign artifact validates against before it is written."""

CAMPAIGN_FORMAT = "orbitopt-e15-10-campaign-1.1"
"""The artifact format the E15-10 campaign writes: 1.1 is the first strict-JSON, status-paired shape."""

CAMPAIGN_SCHEMAS = {ARTIFACT_SCHEMA_VERSION: ARTIFACT_SCHEMA}
"""The artifact schema for each ``schemaVersion`` that still parses; writers emit the newest."""

ARTIFACT_STATUSES = ("ok", "not_run", "fit_failed", "undefined")
"""The statistic status enum: why a statistic is a number or ``null`` — see the module docstring."""


class ArtifactFormatError(ScienceError, ValueError):
    """An artifact breaks the standard: a non-standard JSON token, or a schema violation.

    ``problems`` lists what validation found, one line each.
    """

    def __init__(self, message: str, problems: list[str] | None = None):
        problems = list(problems or [])
        tail = ": " + "; ".join(problems[:5]) + (f" (+{len(problems) - 5} more)" if len(problems) > 5 else "")
        super().__init__(message + tail)
        self.problems = tuple(problems)


def _refuse_constant(name: str):
    raise ArtifactFormatError(f"non-standard JSON constant {name!r}: a strict artifact carries null, paired "
                              "with a status, for every unmeasured statistic (E15C-07)")


def loads_strict(text: str) -> Any:
    """Parse artifact JSON; ``ArtifactFormatError`` on ``NaN``/``Infinity``/``-Infinity`` tokens."""
    return json.loads(text, parse_constant=_refuse_constant)


def to_strict(value: Any) -> Any:
    """Deep-convert a document to strict JSON types: numpy scalars/arrays unwrap, non-finite floats -> None."""
    if isinstance(value, dict):
        return {str(k): to_strict(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_strict(v) for v in value]
    if hasattr(value, "tolist"):  # numpy array / scalar
        return to_strict(value.tolist())
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return str(value)


def _non_finite_paths(value: Any, path: str = "") -> list[str]:
    if isinstance(value, dict):
        return [p for k, v in value.items() for p in _non_finite_paths(v, f"{path}/{k}")]
    if isinstance(value, list):
        return [p for i, v in enumerate(value) for p in _non_finite_paths(v, f"{path}[{i}]")]
    if isinstance(value, float) and not math.isfinite(value):
        return [path or "/"]
    return []


def ensure_strict(document: Any) -> None:
    """Raise ``ArtifactFormatError`` unless every float in the document is finite.

    ``to_strict`` maps non-finite floats to ``null`` because a producer may
    deliberately carry an unmeasured statistic that way — but at an artifact
    boundary a stray ``NaN`` is a bug the schema cannot see (JSON Schema reads
    ``NaN`` as a number), so writing one must fail loudly, not be laundered
    into an unexplained ``null``.
    """
    paths = _non_finite_paths(document)
    if paths:
        raise ArtifactFormatError("document carries non-finite floats; record null paired with a status instead "
                                  "(E15C-07)", paths)


def dumps_strict(document: Any, **kwargs) -> str:
    """The document as strict JSON text: ``to_strict`` first, then ``json.dumps(allow_nan=False)``.

    ``allow_nan=False`` is the enforcement line — after ``to_strict`` no
    non-finite float should remain, and one that slipped through (inside a
    custom ``default`` say) raises instead of writing a token RFC 8259 forbids.
    """
    return json.dumps(to_strict(document), allow_nan=False, **kwargs)


def validate_artifact(document: Any, schema_name: str = ARTIFACT_SCHEMA) -> None:
    """Raise ``ArtifactFormatError`` unless the document matches the named packaged schema."""
    errors = schema_errors(document, schema_name)
    if errors:
        raise ArtifactFormatError(f"artifact does not match {schema_name}",
                                  [f"{e.path}: {e.message}" for e in errors])


def write_artifact(path: str | Path, document: Any, schema_name: str = ARTIFACT_SCHEMA) -> Path:
    """Validate (schema + finite floats), then write as strict JSON; a violation leaves any old file intact.

    E31-01: the write itself is atomic, so an interrupted write also
    leaves any old file intact.
    """
    validate_artifact(document, schema_name)
    ensure_strict(document)
    from orbitopt.runtime.execution import atomic_write_text

    return atomic_write_text(path, dumps_strict(document, indent=2) + "\n")


def read_artifact(path: str | Path) -> Any:
    """Read an artifact back with the strict parser; ``ArtifactFormatError`` on non-standard JSON."""
    return loads_strict(Path(path).read_text(encoding="utf-8"))
