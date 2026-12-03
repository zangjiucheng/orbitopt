"""E17-10 multibody qualification: the committed artifact is strict, schema-clean,
digest-consistent and gate-locked.

The scientific verdict lives in the benchmark script and the report. These tests
pin the artifacts (strict parse, packaged schema, digests, verdict counts, frozen
gates and their justification, a tampered document is refused) and regenerate
gates from the library: a live C1/C2 pass, a C5 reference orbit solved by both
the library and the script's independent corrector, and proofs that the C5 gates
fail when the library's constant is wrong or the catalog has a duplicate label or
a planar member in a spatial family.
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

from orbitopt.optimization.problem import schema_errors
from orbitopt.science.artifact import (
    ArtifactFormatError,
    ensure_strict,
    loads_strict,
    to_strict,
    validate_artifact,
)

CAMPAIGN = REPO / "benchmarks" / "results" / "e17-10" / "e17_10_qualification.json"
REPORT = REPO / "docs" / "benchmarks" / "e17_10_multibody_qualification.md"
SCHEMA_NAME = "e17-10-qualification-1.0.json"


@pytest.fixture(scope="module")
def bench():
    return _load_bench()


def _load_bench():
    path = REPO / "benchmarks" / "bench_e17_10_multibody_qualification.py"
    spec = importlib.util.spec_from_file_location("bench_e17_10", path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO / "benchmarks"))
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _digest(payload) -> str:
    canon = json.dumps(to_strict(payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


@pytest.fixture(scope="module")
def document() -> dict:
    assert CAMPAIGN.is_file(), f"run benchmarks/bench_e17_10_multibody_qualification.py first: {CAMPAIGN}"
    return loads_strict(CAMPAIGN.read_text(encoding="utf-8"))


def test_campaign_passes_its_schema(document):
    assert document["format"] == "orbitopt-e17-10-qualification-1.0"
    assert not [(e.path, e.message) for e in schema_errors(document, SCHEMA_NAME)]
    validate_artifact(document, SCHEMA_NAME)


def test_campaign_verdict_is_pass(document):
    assert document["verdict"]["status"] == "PASS"
    assert document["verdict"]["failed_checks"] == []
    assert document["verdict"]["n_failed_rows"] == 0


def test_protocol_digest_is_self_consistent(document):
    protocol = dict(document["protocol"])
    recorded = protocol.pop("digest")
    assert recorded == _digest(protocol)


def test_check_and_artifact_digests_recompute(document):
    by_check: dict[str, list] = {}
    for row in document["rows"]:
        by_check.setdefault(row["check"], []).append(row)
    for check in document["checks"]:
        assert check["digest"] == _digest(by_check[check["id"]])
        assert check["n_rows"] == len(by_check[check["id"]])
        assert check["passed"] == all(r["passed"] for r in by_check[check["id"]])
    outer = {k: document[k] for k in
             ("protocol", "environment", "system", "checks", "rows", "verdict")}
    assert document["artifact_digest"] == _digest(outer)


def test_verdict_block_counts_match_the_rows(document):
    assert document["verdict"]["n_rows"] == len(document["rows"])
    assert document["verdict"]["n_failed_rows"] == sum(
        1 for r in document["rows"] if not r["passed"])
    assert {c["id"] for c in document["checks"]} == {
        "C1", "C2", "C3", "C4", "C5", "C6"}


def test_every_recorded_row_satisfies_its_gate(document):
    for row in document["rows"]:
        assert row["passed"] is True, row
        if row["metric"] == "observed_error_vs_tolerance_slope":
            assert row["value"] >= row["gate"]
        else:
            assert row["value"] <= row["gate"]
        assert ensure_strict(row) is None
        assert row["reference"] in ("independent", "analytic", "criterion"), row


def test_script_frozen_protocol_matches_the_recorded_protocol(document, bench):
    recorded = document["protocol"]
    assert bench.GATES == recorded["gates"]
    assert bench.GATE_JUSTIFICATION == recorded["gate_justification"]
    assert set(bench.GATE_JUSTIFICATION) == set(bench.GATES)
    assert "published_libration" not in recorded
    assert bench.ANALYTIC_JACOBI == recorded["analytic_jacobi"]
    assert list(bench.C6_RTOLS) == recorded["c6_rungs"]
    assert [list(r) for r in bench.TOLERANCE_RUNGS] == recorded["tolerance_rungs"]
    for key in ("name", "version", "system", "mu", "reference_basis"):
        assert bench.PROTOCOL[key] == recorded[key]


def test_the_record_names_its_commit_and_does_not_call_the_catalog_a_reference(document):
    assert len(document["environment"]["git_sha"].split("-")[0]) == 40
    assert document["protocol"]["analytic_jacobi"] == {"L4": 3.0, "L5": 3.0}
    text = REPORT.read_text(encoding="utf-8")
    for stale in ("independent-reference dataset", "DE441", "DES-216", "machine tolerance"):
        assert stale not in text


def test_field_and_libration_gates_regenerate_from_the_library(bench):
    rows = bench.check_c1() + bench.check_c2()
    assert rows and all(r["passed"] for r in rows), [r for r in rows if not r["passed"]]


def test_reference_orbit_gate_regenerates_from_the_library(bench):
    rows = bench.c5_reference_orbit_rows("L2 halo z0=0.15", "xz", 0.15, (1.146, -0.220, 3.16))
    assert len(rows) == 4
    assert all(r["passed"] and r["reference"] == "independent" for r in rows), rows


def test_reference_orbit_gate_fails_when_the_library_constant_is_wrong(bench, monkeypatch):
    class OffByOnePpm(bench.CR3BPModel):
        mu = property(lambda self: bench.MU * (1.0 + 1.0e-6))

    monkeypatch.setattr(bench, "MODEL", OffByOnePpm(system=bench.SYSTEM))
    rows = bench.c5_reference_orbit_rows("L2 halo z0=0.15", "xz", 0.15, (1.146, -0.220, 3.16))
    assert not all(r["passed"] for r in rows)


def test_catalog_gates_fail_on_duplicates_and_planar_members(bench, monkeypatch):
    planar = bench.CATALOG["L1-planar-Lyapunov"][:1]
    halo = bench.CATALOG["L1-halo-N"][:1]
    monkeypatch.setattr(bench, "CATALOG", {"L1-halo-N": halo + halo + planar})
    rows = {r["metric"]: r for r in bench.c5_catalog_rows()}
    assert rows["max_closure_inf_independent"]["passed"]
    assert rows["duplicate_labels"]["value"] == 1 and not rows["duplicate_labels"]["passed"]
    flat = rows[f"members_with_abs_z0_below_{bench.SPATIAL_Z_MIN:g}"]
    assert flat["value"] == 1 and not flat["passed"]


def test_tampered_document_is_refused(document):
    tampered = json.loads(json.dumps(document))
    tampered["rows"][0]["value"] = 1.0e-3
    row = tampered["rows"][0]
    assert row["value"] > row["gate"] and row["passed"] is True
    outer = {k: tampered[k] for k in
             ("protocol", "environment", "system", "checks", "rows", "verdict")}
    assert tampered["artifact_digest"] != _digest(outer)
    with_nan = json.loads(json.dumps(document))
    with_nan["rows"][1]["value"] = float("nan")
    with pytest.raises(ArtifactFormatError):
        ensure_strict(with_nan)


def test_report_exists_and_matches_the_artifact_status(document):
    assert REPORT.is_file(), "publish docs/benchmarks/e17_10_multibody_qualification.md"
    text = REPORT.read_text(encoding="utf-8")
    assert document["verdict"]["status"] in text
    assert "E17-10" in text
