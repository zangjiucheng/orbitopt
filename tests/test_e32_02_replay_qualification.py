"""E32-02: qualify supported workflow replay.

A sealed Earth-Mars bundle (E19-04) is replayed in a clean directory and
the independent verdict is sealed under the E32-01 contract. Frozen
historical runs are verified, never rewritten.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys

import pytest

import orbitopt.evidence.replay as replay_module
from orbitopt.astro.transfer import Epoch, TransferCandidate
from orbitopt.astro.workflow import (
    ReplayCheck, WorkflowReplayResult, approve_workflow_plan, build_workflow,
    run_workflow, workflow_bundle, write_workflow_bundle,
)
from orbitopt.evidence import (
    EvidenceError, ReplayError, check_qualification, freeze_run,
    get_supported_workflow, qualify_frozen_run, qualify_replay,
    require_replay_qualification, verifier_identity,
    verifier_implementation_digest, verify_frozen_run, verify_seal,
)
from orbitopt.evidence.replay import schema_path as replay_schema_path


def _candidate(cid="cand-1", **overrides):
    kwargs = dict(candidate_id=cid, request_id="earth-mars",
                  departure_epoch=Epoch.from_iso_utc("2026-09-01"), tof_days=200.0,
                  departure_vinf_km_s=3.6, arrival_vinf_km_s=2.9,
                  delta_v_km_s=0.1, arrival_periapsis_km=3889.5)
    kwargs.update(overrides)
    return TransferCandidate(**kwargs)


def _bundle(tmp_path, name="bundle.json"):
    draft = build_workflow({"destination": "mars", "require_high_fidelity": False,
                            "max_promoted": 2})
    approved = approve_workflow_plan(draft.plan, "reviewer", "2026-12-21T00:00:00Z",
                                     expected_digest=draft.plan.digest())
    report = run_workflow(draft.request, approved,
                          candidates=[_candidate("c1"), _candidate("c2", departure_vinf_km_s=3.9)],
                          policy=draft.policy)
    path = tmp_path / name
    write_workflow_bundle(report, approved, draft.request, path)
    return path, report


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Registry and verifier identity
# ---------------------------------------------------------------------------

def test_only_workflows_with_replay_and_independent_reference_are_supported():
    assert get_supported_workflow("earth-mars-workflow").bundle_kind == "earth_mars_workflow_bundle"
    for bad in ("venus-workflow", "", None, 42):
        with pytest.raises(ReplayError) as exc:
            get_supported_workflow(bad)
        assert exc.value.category == "unsupported_workflow"


def test_verifier_identity_is_pinned_to_implementation_bytes():
    identity = verifier_identity()
    assert identity.name == "orbitopt.evidence.replay" and identity.version == "1.0.0"
    assert identity.implementation_digest == verifier_implementation_digest()
    assert verifier_implementation_digest() == verifier_implementation_digest()


# ---------------------------------------------------------------------------
# Clean-environment qualification
# ---------------------------------------------------------------------------

def test_clean_replay_qualifies_and_seals_independent_verdict(tmp_path):
    path, report = _bundle(tmp_path)
    before = _sha(path)
    result = qualify_replay(path, out_dir=tmp_path / "out")
    assert result.verdict == "passed" and result.qualified and result.blockers == ()
    assert result.plan_digest and len(result.plan_digest) == 64
    assert result.request_id == "earth-mars"
    assert result.qualification_reproduced is False  # screening/independent only, honestly
    assert _sha(path) == before  # source never written
    assert verify_seal(result.seal) == result.seal
    assert result.seal.verifier.name == "orbitopt.evidence.replay"
    assert result.seal.inputs[0].digest == _sha(path)
    decision = check_qualification([result.seal], required_claim_ids=[result.claim_id],
                                   required_verifiers=["orbitopt.evidence.replay"])
    assert decision.qualified
    assert (tmp_path / "out" / "evidence-seal.json").exists()
    assert (tmp_path / "out" / "replay-qualification.json").exists()


def test_clean_replay_is_deterministic_across_clean_directories(tmp_path):
    path, _ = _bundle(tmp_path)
    first = qualify_replay(path, clean_dir=tmp_path / "clean-a")
    second = qualify_replay(path, clean_dir=tmp_path / "clean-b")
    assert first.seal.digest == second.seal.digest
    assert first.claim_id == second.claim_id
    assert (tmp_path / "clean-a" / "bundle.json").read_bytes() == path.read_bytes()


def test_nonempty_clean_dir_is_refused(tmp_path):
    path, _ = _bundle(tmp_path)
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "stale.txt").write_text("from a previous run")
    with pytest.raises(ReplayError, match="not empty"):
        qualify_replay(path, clean_dir=clean)


def test_tampered_bundle_seals_a_failed_verdict_not_an_exception(tmp_path):
    path, _ = _bundle(tmp_path)
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["report"]["screening"]["screened"][0]["cost"] += 1.0
    path.write_text(json.dumps(doc), encoding="utf-8")
    result = qualify_replay(path)
    assert result.verdict == "failed" and not result.qualified
    assert result.blockers
    assert result.seal.verdict == "failed"
    assert not check_qualification([result.seal]).qualified
    with pytest.raises(EvidenceError, match="replay qualification blocked"):
        require_replay_qualification(path)


def test_unparseable_bundle_seals_failed_verdict(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text(json.dumps({"schema_version": "1.0", "artifact_kind": "earth_mars_workflow_bundle"}),
                    encoding="utf-8")
    result = qualify_replay(path)
    assert result.verdict == "failed" and not result.qualified
    assert result.plan_digest is None


def test_missing_source_is_refused(tmp_path):
    with pytest.raises(ReplayError, match="cannot read"):
        qualify_replay(tmp_path / "absent.json")


def test_missing_required_checks_block_qualification(tmp_path, monkeypatch):
    path, _ = _bundle(tmp_path)
    monkeypatch.setattr(
        replay_module, "replay_workflow_bundle",
        lambda _source: WorkflowReplayResult(
            request_id="earth-mars", plan_id="earth-mars", plan_digest="0" * 64,
            checks=(ReplayCheck("plan_digest", True, "only check"),)))
    result = qualify_replay(path)
    assert result.verdict == "failed" and not result.qualified
    assert any("missing required check" in b for b in result.blockers)


def test_qualification_document_matches_json_schema(tmp_path):
    import jsonschema
    path, _ = _bundle(tmp_path)
    result = qualify_replay(path)
    schema = json.loads(replay_schema_path("replay-qualification-1.0.json").read_text(encoding="utf-8"))
    jsonschema.validate(result.to_document(), schema)


# ---------------------------------------------------------------------------
# Frozen historical runs
# ---------------------------------------------------------------------------

def test_freeze_is_idempotent_and_refuses_differing_overwrite(tmp_path):
    path, _ = _bundle(tmp_path)
    frozen = freeze_run(path, tmp_path / "frozen")
    assert verify_frozen_run(tmp_path / "frozen") == frozen
    assert freeze_run(path, tmp_path / "frozen") == frozen
    other, _ = _bundle(tmp_path, name="other.json")
    # different max_promoted is not exercised here; use a byte-different copy
    doc = json.loads(other.read_text(encoding="utf-8"))
    doc["report"]["screening"]["screened"][0]["cost"] += 1.0
    other.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ReplayError) as exc:
        freeze_run(other, tmp_path / "frozen")
    assert exc.value.category == "frozen_mismatch"


def test_qualify_frozen_preserves_frozen_bytes(tmp_path):
    path, _ = _bundle(tmp_path)
    freeze_run(path, tmp_path / "frozen")
    before = {p.name: _sha(p) for p in sorted((tmp_path / "frozen").iterdir())}
    result = qualify_frozen_run(tmp_path / "frozen", out_dir=tmp_path / "out")
    assert result.qualified
    assert {p.name: _sha(p) for p in sorted((tmp_path / "frozen").iterdir())} == before


def test_tampered_frozen_run_is_refused(tmp_path):
    path, _ = _bundle(tmp_path)
    freeze_run(path, tmp_path / "frozen")
    doc = json.loads((tmp_path / "frozen" / "bundle.json").read_text(encoding="utf-8"))
    doc["report"]["screening"]["screened"][0]["cost"] += 1.0
    (tmp_path / "frozen" / "bundle.json").write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ReplayError, match="digest/size"):
        verify_frozen_run(tmp_path / "frozen")
    with pytest.raises(ReplayError):
        qualify_frozen_run(tmp_path / "frozen")


def test_frozen_manifest_matches_json_schema(tmp_path):
    import jsonschema
    path, _ = _bundle(tmp_path)
    freeze_run(path, tmp_path / "frozen")
    doc = json.loads((tmp_path / "frozen" / "frozen-manifest.json").read_text(encoding="utf-8"))
    schema = json.loads(replay_schema_path("frozen-workflow-run-1.0.json").read_text(encoding="utf-8"))
    jsonschema.validate(doc, schema)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_qualify_freeze_and_qualify_frozen(tmp_path):
    import os
    existing_pp = os.environ.get("PYTHONPATH", "")
    pp = f"src{os.pathsep}{existing_pp}" if existing_pp else "src"
    env = dict(os.environ, PYTHONPATH=pp)

    def cli(*args, expect=0):
        result = subprocess.run([sys.executable, "-m", "orbitopt", "evidence", *args],
                                capture_output=True, text=True, env=env)
        assert result.returncode == expect, result.stdout + result.stderr
        return result

    path, _ = _bundle(tmp_path)
    out = cli("qualify-replay", "--bundle", str(path), "-o", str(tmp_path / "out"))
    assert "qualified=True" in out.stdout
    cli("freeze-run", "--bundle", str(path), "-o", str(tmp_path / "frozen"))
    out = cli("qualify-frozen", "--frozen", str(tmp_path / "frozen"), "-o", str(tmp_path / "out2"))
    assert "qualified=True" in out.stdout

    tampered = copy.deepcopy(json.loads(path.read_text(encoding="utf-8")))
    tampered["report"]["screening"]["screened"][0]["cost"] += 1.0
    bad = tmp_path / "tampered.json"
    bad.write_text(json.dumps(tampered), encoding="utf-8")
    cli("qualify-replay", "--bundle", str(bad), "-o", str(tmp_path / "out-bad"), expect=1)
    cli("qualify-replay", "--bundle", str(path), "--workflow-id", "venus-workflow",
        "-o", str(tmp_path / "out-venus"), expect=2)


@pytest.mark.parametrize("where", ["out_dir_is_frozen", "out_dir_inside", "clean_dir_inside"])
def test_qualifying_a_frozen_run_never_writes_into_it(tmp_path, where):
    bundle, _ = _bundle(tmp_path)
    frozen_dir = tmp_path / "frozen"
    freeze_run(bundle, frozen_dir)
    kwargs = {"out_dir_is_frozen": {"out_dir": frozen_dir},
              "out_dir_inside": {"out_dir": frozen_dir / "evidence"},
              "clean_dir_inside": {"clean_dir": frozen_dir / "clean"}}[where]
    with pytest.raises(ReplayError) as excinfo:
        qualify_frozen_run(frozen_dir, **kwargs)
    assert excinfo.value.category == "frozen_mismatch"
    assert sorted(p.name for p in frozen_dir.iterdir()) == ["bundle.json", "frozen-manifest.json"]
    verify_frozen_run(frozen_dir)  # still intact
    # The direct replay entry point protects the frozen directory too.
    with pytest.raises(ReplayError):
        qualify_replay(frozen_dir / "bundle.json", out_dir=frozen_dir)
    verify_frozen_run(frozen_dir)
