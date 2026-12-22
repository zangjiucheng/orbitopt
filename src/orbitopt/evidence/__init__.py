"""Sealed evidence and the fail-closed qualification gate (E32-01).

See :mod:`orbitopt.evidence.sealing`: a claim supports qualification only
when sealed to a verifier identity and input digests, and missing or
tampered evidence blocks qualification.
"""
from .sealing import (
    ARTIFACT_KIND, INPUT_KINDS, REQUIRED_SEAL_FIELDS,
    SCHEMA_FILE, SCHEMA_VERSION, SEAL_FILENAME, VERDICTS,
    EvidenceError, EvidenceSeal, InputBinding, QualificationDecision,
    VerifierIdentity, check_qualification, is_digest, load_seal,
    require_qualification, schema_path, seal_claim, verify_seal, write_seal,
)

__all__ = [
    "ARTIFACT_KIND", "EvidenceError", "EvidenceSeal", "INPUT_KINDS",
    "InputBinding", "QualificationDecision", "REQUIRED_SEAL_FIELDS",
    "SCHEMA_FILE", "SCHEMA_VERSION", "SEAL_FILENAME", "VERDICTS",
    "VerifierIdentity", "check_qualification", "is_digest", "load_seal",
    "require_qualification", "schema_path", "seal_claim", "verify_seal", "write_seal",
]
