"""E32-01: evidence sealing requirements -- claims bound to verifier
versions, inputs and digests; missing or tampered evidence blocks
qualification."""
from __future__ import annotations

import hashlib
import json

import pytest

from orbitopt.evidence import (
    EvidenceError, EvidenceSeal, InputBinding, VerifierIdentity,
    check_qualification, is_digest, load_seal, require_qualification,
    schema_path, seal_claim, verify_seal, write_seal,
)
from orbitopt.evidence.sealing import REQUIRED_SEAL_FIELDS


def _d(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


VERIFIER = {"name": "example-verifier", "version": "2.1.0",
            "implementation_digest": _d("verifier-impl-2.1.0")}
INPUTS = [{"name": "case.json", "digest": _d("case"), "kind": "reference"},
          {"name": "execution.json", "digest": _d("execution"), "kind": "artifact"}]


def _seal(claim_id="claim-1", verdict="passed", **kwargs):
    return seal_claim(claim_id, "the arc reproduces within tolerance", verdict,
                      kwargs.get("verifier", VERIFIER),
                      kwargs.get("inputs", INPUTS))


# ---------------------------------------------------------------------------
# Sealing: round-trip, binding, digest
# ---------------------------------------------------------------------------

def test_seal_round_trips_and_is_key_order_independent():
    seal = _seal()
    assert seal.digest and is_digest(seal.digest)
    assert EvidenceSeal.from_dict(seal.to_dict()) == seal
    shuffled = dict(reversed(list(seal.to_dict().items())))
    assert verify_seal(shuffled) == seal


def test_seal_claim_accepts_typed_objects_and_dicts():
    seal = seal_claim("c", "s", "passed",
                      VerifierIdentity(**VERIFIER),
                      [InputBinding(name="in", digest=_d("in"))])
    assert seal.inputs[0].kind == "input"
    assert seal.verifier.version == "2.1.0"


def test_seal_digest_covers_every_field():
    seal = _seal()
    for field, tampered in [
        ("statement", "a different claim"), ("verdict", "failed"),
        ("claim_id", "claim-2"), ("verifier.version", "2.1.1"),
        ("inputs.digest", _d("other")), ("extra_field", "stray"),
    ]:
        data = json.loads(json.dumps(seal.to_dict()))
        if field.startswith("verifier."):
            data["verifier"][field.split(".")[1]] = tampered
        elif field.startswith("inputs."):
            data["inputs"][0][field.split(".")[1]] = tampered
        else:
            data[field] = tampered
        with pytest.raises(EvidenceError, match="digest does not match"):
            verify_seal(data)


def test_same_claim_verifier_inputs_seal_identically():
    assert _seal().to_dict() == _seal().to_dict()


@pytest.mark.parametrize("field", REQUIRED_SEAL_FIELDS)
def test_missing_seal_field_is_refused(field):
    data = _seal().to_dict()
    del data[field]
    with pytest.raises(EvidenceError):
        verify_seal(data)


@pytest.mark.parametrize("bad", ["", "abc", "sha256:xyz", "A" * 64, "g" * 64, None, 42])
def test_malformed_digests_rejected(bad):
    assert not is_digest(bad)
    with pytest.raises(EvidenceError):
        seal_claim("c", "s", "passed", {**VERIFIER, "implementation_digest": bad}, INPUTS)


def test_sha256_prefixed_digests_accepted():
    seal = seal_claim("c", "s", "passed",
                      {**VERIFIER, "implementation_digest": "sha256:" + _d("impl")},
                      [{"name": "in", "digest": "sha256:" + _d("in")}])
    assert verify_seal(seal.to_dict()) == seal


@pytest.mark.parametrize("kwargs", [
    {"verdict": "unknown"}, {"inputs": []},
    {"inputs": [INPUTS[0], INPUTS[0]]},  # duplicate input name
    {"verifier": {**VERIFIER, "version": ""}},
])
def test_unbound_or_malformed_claims_rejected_at_sealing(kwargs):
    with pytest.raises(EvidenceError):
        _seal(**kwargs)


def test_wrong_schema_or_kind_refused():
    for field in ("schema_version", "artifact_kind"):
        data = _seal().to_dict()
        data[field] = "9.9"
        with pytest.raises(EvidenceError, match="schema_version"):
            verify_seal(data)


def test_sealed_document_matches_json_schema():
    import jsonschema
    schema = json.loads(schema_path().read_text(encoding="utf-8"))
    jsonschema.validate(_seal().to_dict(), schema)


# ---------------------------------------------------------------------------
# Qualification gate: fail-closed
# ---------------------------------------------------------------------------

def test_gate_qualifies_passing_sealed_evidence():
    decision = check_qualification([_seal()], required_claim_ids=["claim-1"],
                                   required_verifiers=["example-verifier"])
    assert decision.qualified and decision.blockers == ()
    assert decision.verified_claim_ids == ("claim-1",)
    assert require_qualification([_seal()]).qualified


def test_gate_blocks_with_no_evidence():
    decision = check_qualification([])
    assert not decision.qualified
    assert "no evidence seals supplied" in decision.blockers
    with pytest.raises(EvidenceError, match="qualification blocked"):
        require_qualification([])


@pytest.mark.parametrize("verdict", ["failed", "inconclusive"])
def test_gate_blocks_non_passing_verdicts(verdict):
    decision = check_qualification([_seal(verdict=verdict)])
    assert not decision.qualified
    assert any("not 'passed'" in b for b in decision.blockers)


def test_gate_blocks_tampered_seal_but_keeps_good_evidence_counted():
    tampered = _seal("claim-2").to_dict()
    tampered["statement"] = "rewritten after sealing"
    decision = check_qualification([_seal(), tampered], required_claim_ids=["claim-1"])
    assert not decision.qualified
    assert decision.verified_claim_ids == ("claim-1",)


def test_gate_blocks_missing_required_claim_or_verifier():
    decision = check_qualification([_seal()], required_claim_ids=["claim-absent"],
                                   required_verifiers=["absent-verifier"])
    assert not decision.qualified
    assert any("claim-absent" in b for b in decision.blockers)
    assert any("absent-verifier" in b for b in decision.blockers)


def test_gate_blocks_duplicate_claim():
    decision = check_qualification([_seal(), _seal()])
    assert not decision.qualified
    assert any("duplicate" in b for b in decision.blockers)


def test_gate_accepts_dict_and_object_seals_mixed():
    assert check_qualification([_seal().to_dict(), _seal("claim-2")]).qualified


# ---------------------------------------------------------------------------
# File IO
# ---------------------------------------------------------------------------

def test_write_load_round_trip_is_byte_identical(tmp_path):
    seal = _seal()
    path = write_seal(seal, tmp_path / "run")
    assert path.name == "evidence-seal.json"
    assert load_seal(path) == seal
    assert load_seal(tmp_path / "run") == seal
    assert path.read_bytes() == write_seal(seal, tmp_path / "again").read_bytes()


def test_load_seal_refuses_tampered_file(tmp_path):
    path = write_seal(_seal(), tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["inputs"][0]["digest"] = _d("swapped")
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(EvidenceError, match="refused"):
        load_seal(path)


@pytest.mark.parametrize("field", ["required_claim_ids", "required_verifiers"])
def test_a_bare_string_requirement_is_refused_not_split_into_characters(field):
    with pytest.raises(EvidenceError, match="single string"):
        check_qualification([_seal()], **{field: "claim-1"})


def test_non_json_seal_content_is_a_blocker_not_a_crash():
    doc = _seal().to_dict()
    doc["inputs"] = [{"name": "a", "digest": "0" * 64, "kind": "input", "extra": {1, 2}}]
    decision = check_qualification([doc])
    assert not decision.qualified
    assert "not canonical JSON" in decision.blockers[0]
