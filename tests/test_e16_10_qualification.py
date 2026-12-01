"""E16-10 qualification: the committed campaign is strict, schema-clean, digest-consistent and reproducible.

The scientific verdict lives in the benchmark script and the report; these tests
pin the artifacts: the campaign document parses with the strict reader, satisfies
its packaged schema, every E16-08 audit it references is on disk with a matching
digest, the frozen protocol digest is self-consistent, and one recorded audit
regenerates to the same verifier cube and certificates.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from orbitopt.optimization.problem import schema_errors  # noqa: E402
from orbitopt.optimization.verification import file_digest  # noqa: E402
from orbitopt.science.artifact import loads_strict, validate_artifact  # noqa: E402

CAMPAIGN = REPO / "benchmarks" / "results" / "e16-10" / "e16_10_qualification.json"
SCHEMA_NAME = "e16-10-qualification-1.0.json"


def _load_bench():
    path = REPO / "benchmarks" / "bench_e16_10_robust_qualification.py"
    spec = importlib.util.spec_from_file_location("bench_e16_10", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO / "benchmarks"))
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def document() -> dict:
    assert CAMPAIGN.is_file(), f"run benchmarks/bench_e16_10_robust_qualification.py first: {CAMPAIGN}"
    return loads_strict(CAMPAIGN.read_text(encoding="utf-8"))


def test_campaign_passes_its_schema(document):
    assert document["format"] == "orbitopt-e16-10-qualification-1.0"
    assert not [(e.path, e.message) for e in schema_errors(document, SCHEMA_NAME)]
    validate_artifact(document, SCHEMA_NAME)


def test_protocol_digest_is_self_consistent(document):
    protocol = dict(document["protocol"])
    recorded = protocol.pop("digest")
    recomputed = "sha256:" + hashlib.sha256(
        json.dumps(protocol, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]
    assert recomputed == recorded


def test_every_audit_artifact_is_present_and_digests(document):
    seen = set()
    for row in document["rows"]:
        for kind in ("baseline", "solver"):
            for audit in row[kind]["audits"]:
                path = REPO / audit["path"]
                assert path.is_file(), audit["path"]
                assert file_digest(path.read_bytes()) == audit["artifact_digest"]
                seen.add(audit["path"])
    assert len(seen) == 4 * len(document["rows"])


def test_verdict_block_counts_match_the_rows(document):
    tally = document["verdict"]["arm_verdicts"]["solver/nominal"]
    assert sum(tally.values()) == len(document["rows"])
    headline = [t for t in document["tests"] if t["family"] == "headline"]
    assert document["verdict"]["headline_tests"] == len(headline)
    assert document["verdict"]["headline_significant"] == sum(
        1 for t in headline if t["p_holm"] is not None and t["p_holm"] <= document["protocol"]["alpha"])


def test_a_recorded_audit_regenerates_identically(document):
    bench = _load_bench()
    from orbitopt.optimization import StatisticalOptions, verify_solution

    row = next(r for r in document["rows"] if r["problem_id"] == "portfolio" and r["seed"] == 0)
    recorded = next(a for a in row["solver"]["audits"] if a["regime"] == "nominal")
    spec = bench.BY_ID["portfolio"]
    options = StatisticalOptions(n_samples=document["protocol"]["verifier"]["n_samples"],
                                 method=document["protocol"]["verifier"]["method"],
                                 confidence=document["protocol"]["verifier"]["confidence"],
                                 seed=document["protocol"]["verifier"]["seed_base"] + row["seed"])
    report = verify_solution(spec.build("nominal"), bench.CandidateSolution(
        x=dict(row["solver"]["x"]), solver_id=row["solver"]["solver_id"]), options=options)
    doc = report.to_dict()
    assert doc["status"] == recorded["verdict"]
    assert doc["sampling"]["cube_digest"] == recorded["cube_digest"]
    assert int(doc["sampling"].get("evaluation_failures") or 0) == recorded["evaluation_failures"]
    if recorded["objective"] is not None:
        fresh = doc["certificates"]["expected_objective"].get("estimate")
        assert fresh is not None and abs(fresh - recorded["objective"]) <= 1e-9 * max(1.0, abs(fresh))
    else:
        assert doc["certificates"]["expected_objective"]["status"] == recorded["objective_status"]
    if recorded["worstcase"] is not None:
        scores = [entry["adversary_score"] for key, entry in doc["certificates"].items()
                  if key.startswith("worst_case:objective/") and isinstance(entry.get("adversary_score"), (int, float))]
        assert scores and abs(max(scores) - recorded["worstcase"]) <= 1e-9 * max(1.0, max(scores))
