"""E15C-07: every committed experiment artifact is strict RFC 8259 JSON, and the campaign
artifact matches the Experiment Artifact Schema with every null statistic status-paired.

This is the CI line the standard promises: a newly generated artifact that
carries a bare ``NaN``/``Infinity`` token, or violates the schema, fails here.
It reads only the committed files under ``benchmarks/results/`` plus the
serializer's own behaviour — no campaign re-run, no provider, seconds to run.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from orbitopt.optimization import schema_errors
from orbitopt.science import artifact as A

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "benchmarks" / "results"
CAMPAIGN = RESULTS / "e15" / "e15_10_campaign.json"


def _result_jsons() -> list[Path]:
    files = sorted(RESULTS.rglob("*.json"))
    assert files, "no benchmark result JSON found — the check would silently pass on nothing"
    return files


def test_every_benchmark_result_json_is_strict_rfc8259():
    """No artifact under benchmarks/results/ may carry a non-standard JSON constant."""
    bad = {}
    for path in _result_jsons():
        try:
            A.loads_strict(path.read_text(encoding="utf-8"))
        except A.ArtifactFormatError as exc:
            bad[str(path.relative_to(REPO))] = str(exc)
    assert not bad, "non-strict JSON in: " + "; ".join(f"{k} ({v})" for k, v in bad.items())


def test_committed_campaign_validates_against_the_artifact_schema():
    problems = schema_errors(A.read_artifact(CAMPAIGN), A.ARTIFACT_SCHEMA)
    assert problems == [], "campaign violates experiment-artifact-1.0: " + "; ".join(
        f"{e.path}: {e.message}" for e in problems[:5])


def test_campaign_null_statistics_are_paired_with_a_status():
    document = A.read_artifact(CAMPAIGN)
    assert document["format"] == A.CAMPAIGN_FORMAT
    assert document["schemaVersion"] == A.ARTIFACT_SCHEMA_VERSION
    for test in document["statistics"]["tests"]:
        assert test["status"] in A.ARTIFACT_STATUSES
        if test["status"] != "ok":
            assert test["median_diff"] is None and test["mean_diff"] is None
            assert test["ci_median_diff"] is None
    for by_arm in document["summaries"].values():
        for summary in by_arm.values():
            assert summary["status"] in A.ARTIFACT_STATUSES
            if summary["status"] != "ok":
                assert summary["hit_rate"] is None and summary["hit_ci"] is None


def test_campaign_holds_no_non_finite_float_anywhere():
    seen = []

    def walk(value, path):
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, f"{path}/{k}")
        elif isinstance(value, list):
            for i, v in enumerate(value):
                walk(v, f"{path}[{i}]")
        elif isinstance(value, float) and not math.isfinite(value):
            seen.append(path)

    walk(A.read_artifact(CAMPAIGN), "")
    assert seen == []


# ---------------------------------------------------------------------------- the serializer layer
def test_dumps_strict_writes_null_for_every_non_finite_float():
    text = A.dumps_strict({"nan": float("nan"), "inf": float("inf"), "neg": float("-inf"), "ok": 1.5},
                          sort_keys=True)
    assert text == '{"inf": null, "nan": null, "neg": null, "ok": 1.5}'
    for token in ("NaN", "Infinity"):
        assert token not in text


def test_non_finite_floats_never_become_a_bare_token():
    """to_strict maps them to null and dumps_strict passes allow_nan=False to json as the backstop,
    so no serialization path can emit NaN/Infinity; a stray one at an artifact boundary is a bug
    and ensure_strict says so."""
    assert "NaN" not in A.dumps_strict({"a": float("nan"), "b": [float("inf")], "c": float("-inf")})
    assert A.loads_strict(A.dumps_strict({"a": float("nan")})) == {"a": None}
    with pytest.raises(A.ArtifactFormatError):
        A.ensure_strict({"rows": [{"regret": float("inf")}]})


def test_loads_strict_refuses_bare_constants():
    for text in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}', '{"x": [1, NaN]}'):
        with pytest.raises(A.ArtifactFormatError):
            A.loads_strict(text)
    assert A.loads_strict('{"x": [null, 1.5]}') == {"x": [None, 1.5]}


def test_write_artifact_refuses_schema_violations(tmp_path):
    """A generated campaign that breaks the standard cannot be written, and cannot clobber the old file."""
    document = A.read_artifact(CAMPAIGN)

    def break_(mutate):
        broken = json.loads(json.dumps(document))
        mutate(broken)
        return broken

    out = tmp_path / "campaign.json"
    out.write_text("previous artifact")
    cases = [
        break_(lambda d: d["statistics"]["tests"][0].__setitem__("status", "maybe")),
        break_(lambda d: d["statistics"]["tests"][0].update({"status": "ok", "median_diff": None})),
        break_(lambda d: d["summaries"]["10"]["llm-al"].__setitem__("hit_ci", [float("nan"), float("nan")])),
        break_(lambda d: d.__setitem__("optimum", float("nan"))),  # a NaN the schema alone cannot see
        break_(lambda d: d.pop("schemaVersion")),
    ]
    for broken in cases:
        with pytest.raises(A.ArtifactFormatError):
            A.write_artifact(out, broken)
        assert out.read_text() == "previous artifact"


def test_migrated_campaign_is_what_the_standard_serializer_emits(tmp_path):
    """The committed file is byte-identical to a fresh dumps_strict of its own content: the
    migration went through the standard writer, and a future write reproduces it."""
    out = tmp_path / "campaign.json"
    A.write_artifact(out, A.read_artifact(CAMPAIGN))
    assert out.read_bytes() == CAMPAIGN.read_bytes()
