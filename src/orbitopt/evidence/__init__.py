"""Sealed evidence and the fail-closed qualification gate (E32-01).

See :mod:`orbitopt.evidence.sealing`: a claim supports qualification only
when sealed to a verifier identity and input digests, and missing or
tampered evidence blocks qualification.
"""
from .replay import (
    FROZEN_BUNDLE_NAME, FROZEN_KIND, FROZEN_MANIFEST_FILENAME,
    FROZEN_SCHEMA_FILE, QUALIFICATION_FILENAME, QUALIFICATION_KIND,
    SUPPORTED_WORKFLOWS, FrozenRun, ReplayError, ReplayQualification,
    SupportedWorkflow, file_digest, freeze_run, get_supported_workflow,
    qualify_frozen_run, qualify_replay, require_replay_qualification,
    verifier_identity, verifier_implementation_digest, verify_frozen_run,
)
from .sealing import (
    ARTIFACT_KIND, INPUT_KINDS, REQUIRED_SEAL_FIELDS,
    SCHEMA_FILE, SCHEMA_VERSION, SEAL_FILENAME, VERDICTS,
    EvidenceError, EvidenceSeal, InputBinding, QualificationDecision,
    VerifierIdentity, check_qualification, is_digest, load_seal,
    require_qualification, schema_path, seal_claim, verify_seal, write_seal,
)

__all__ = [
    "ARTIFACT_KIND", "EvidenceError", "EvidenceSeal", "FROZEN_BUNDLE_NAME",
    "FROZEN_KIND", "FROZEN_MANIFEST_FILENAME", "FROZEN_SCHEMA_FILE",
    "INPUT_KINDS", "InputBinding", "QUALIFICATION_FILENAME",
    "QUALIFICATION_KIND", "QualificationDecision", "REQUIRED_SEAL_FIELDS",
    "SCHEMA_FILE", "SCHEMA_VERSION", "SEAL_FILENAME", "SUPPORTED_WORKFLOWS",
    "VERDICTS", "FrozenRun", "ReplayError", "ReplayQualification",
    "SupportedWorkflow", "VerifierIdentity", "check_qualification",
    "file_digest", "freeze_run", "get_supported_workflow",
    "is_digest", "load_seal", "qualify_frozen_run", "qualify_replay",
    "require_qualification", "require_replay_qualification", "schema_path",
    "seal_claim", "verifier_identity", "verifier_implementation_digest",
    "verify_frozen_run", "verify_seal", "write_seal",
]
