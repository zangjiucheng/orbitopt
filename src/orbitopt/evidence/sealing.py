"""Evidence sealing and the qualification gate (E32-01).

A scientific claim may only support qualification when it is *sealed*: bound,
in one digest-covered document, to

* the **verifier identity** -- name, version and implementation digest, so a
  verdict can never be silently re-attributed to a different verifier build;
* the **inputs** -- every input, artifact or reference the verdict depends
  on, each by name and SHA-256 digest, so a verdict cannot be replayed
  against different inputs under the same claim; and
* the **claim itself** -- a claim id, a statement and a verdict.

The seal's ``digest`` is :func:`orbitopt.optimization.problem.canonical_digest`
over the whole document except the digest field itself, so *any* field --
including one a reader does not care about -- is tamper-evident. Loading a
seal re-checks the digest before the seal is trusted, and the qualification
gate is fail-closed: missing evidence, a malformed or tampered seal, a
non-``passed`` verdict, a duplicate claim, or a required claim/verifier with
no passing seal all block qualification. There is no path from unsealed or
unverifiable evidence to ``qualified``.

This module defines the contract only. Producers seal their verdicts with
:func:`seal_claim`; consumers gate on them with :func:`check_qualification`
or the raising :func:`require_qualification`. It carries no wall-clock
time, so the same claim, verifier and inputs always seal to the same bytes.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from orbitopt.optimization.problem import canonical_digest

SCHEMA_VERSION = "1.0"
ARTIFACT_KIND = "evidence_seal"
SEAL_FILENAME = "evidence-seal.json"
SCHEMA_FILE = "evidence-seal-1.0.json"

VERDICTS = ("passed", "failed", "inconclusive")
"""Verdict vocabulary, shared with :mod:`orbitopt.verify.report` rollups."""

INPUT_KINDS = ("input", "artifact", "reference")
"""What an :class:`InputBinding` names: a run input, a produced artifact,
or a frozen reference the verdict was graded against."""

REQUIRED_SEAL_FIELDS = (
    "schema_version", "artifact_kind", "claim_id", "statement", "verdict",
    "verifier", "inputs", "digest",
)
"""Every field a seal document must carry; absence of any one blocks loading."""

_DIGEST_RE = re.compile(r"^(?:sha256:)?[0-9a-f]{64}$")


class EvidenceError(ValueError):
    """Evidence that is missing, malformed, tampered with, or not qualifying."""


def is_digest(value: Any) -> bool:
    """Whether ``value`` is a SHA-256 digest: 64 lowercase hex chars, with an
    optional ``sha256:`` prefix (the :mod:`orbitopt.runtime.execution` spelling)."""
    return isinstance(value, str) and _DIGEST_RE.match(value) is not None


def _require_nonempty_str(field: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvidenceError(f"{field}: expected a non-empty string, got {value!r}")
    return value


def _require_digest(field: str, value: Any) -> str:
    if not is_digest(value):
        raise EvidenceError(
            f"{field}: expected a SHA-256 digest (64 hex chars, optional 'sha256:' "
            f"prefix), got {value!r}")
    return value


def _missing(data: Mapping[str, Any], fields: Sequence[str], what: str) -> None:
    absent = [f for f in fields if f not in data]
    if absent:
        raise EvidenceError(f"{what} is missing required field(s): {', '.join(absent)}")


# ---------------------------------------------------------------------------
# Verifier identity and input bindings
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VerifierIdentity:
    """Who produced a verdict, pinned tightly enough to re-run it."""

    name: str
    version: str
    implementation_digest: str
    """SHA-256 digest of the verifier implementation (code + frozen config)
    that produced the verdict; a version string alone is not a binding."""

    def __post_init__(self):
        _require_nonempty_str("verifier.name", self.name)
        _require_nonempty_str("verifier.version", self.version)
        _require_digest("verifier.implementation_digest", self.implementation_digest)

    def to_dict(self) -> dict:
        return {"name": self.name, "version": self.version,
                "implementation_digest": self.implementation_digest}

    @classmethod
    def from_dict(cls, data: Any) -> "VerifierIdentity":
        if not isinstance(data, Mapping):
            raise EvidenceError(f"verifier must be an object, got {data!r}")
        _missing(data, ("name", "version", "implementation_digest"), "verifier")
        return cls(name=data["name"], version=data["version"],
                   implementation_digest=data["implementation_digest"])


@dataclass(frozen=True)
class InputBinding:
    """One input a verdict depends on, identified by name and digest only."""

    name: str
    digest: str
    kind: str = "input"

    def __post_init__(self):
        _require_nonempty_str("input.name", self.name)
        _require_digest("input.digest", self.digest)
        if self.kind not in INPUT_KINDS:
            raise EvidenceError(f"input.kind {self.kind!r} not in {INPUT_KINDS}")

    def to_dict(self) -> dict:
        return {"name": self.name, "digest": self.digest, "kind": self.kind}

    @classmethod
    def from_dict(cls, data: Any) -> "InputBinding":
        if not isinstance(data, Mapping):
            raise EvidenceError(f"input binding must be an object, got {data!r}")
        _missing(data, ("name", "digest"), "input binding")
        return cls(name=data["name"], digest=data["digest"], kind=data.get("kind", "input"))


def _coerce_verifier(value: VerifierIdentity | Mapping[str, Any]) -> VerifierIdentity:
    return value if isinstance(value, VerifierIdentity) else VerifierIdentity.from_dict(value)


def _coerce_input(value: InputBinding | Mapping[str, Any]) -> InputBinding:
    return value if isinstance(value, InputBinding) else InputBinding.from_dict(value)


# ---------------------------------------------------------------------------
# The seal
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvidenceSeal:
    """One claim, sealed to its verifier and inputs. Digest-covered end to end."""

    claim_id: str
    statement: str
    verdict: str
    verifier: VerifierIdentity
    inputs: tuple[InputBinding, ...]
    digest: str = ""

    def __post_init__(self):
        _require_nonempty_str("claim_id", self.claim_id)
        _require_nonempty_str("statement", self.statement)
        if self.verdict not in VERDICTS:
            raise EvidenceError(f"verdict {self.verdict!r} not in {VERDICTS}")
        if not isinstance(self.verifier, VerifierIdentity):
            raise EvidenceError(f"verifier must be a VerifierIdentity, got {self.verifier!r}")
        inputs = tuple(self.inputs)
        if not inputs:
            raise EvidenceError(
                "inputs: a seal with no inputs is unbound; name at least one input by digest")
        if any(not isinstance(i, InputBinding) for i in inputs):
            raise EvidenceError("inputs: every input must be an InputBinding")
        names = [i.name for i in inputs]
        if len(set(names)) != len(names):
            raise EvidenceError(f"inputs: duplicate input name(s) in {names}")
        object.__setattr__(self, "inputs", inputs)
        if self.digest:
            _require_digest("digest", self.digest)
        else:
            object.__setattr__(self, "digest", self.compute_digest())

    def compute_digest(self) -> str:
        body = self.to_dict()
        body.pop("digest", None)
        return canonical_digest(body)

    def to_dict(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "artifact_kind": ARTIFACT_KIND,
                "claim_id": self.claim_id, "statement": self.statement,
                "verdict": self.verdict, "verifier": self.verifier.to_dict(),
                "inputs": [i.to_dict() for i in self.inputs], "digest": self.digest}

    @classmethod
    def from_dict(cls, data: Any) -> "EvidenceSeal":
        if not isinstance(data, Mapping):
            raise EvidenceError(f"evidence seal must be a JSON object, got {data!r}")
        _missing(data, REQUIRED_SEAL_FIELDS, "evidence seal")
        if data.get("schema_version") != SCHEMA_VERSION or data.get("artifact_kind") != ARTIFACT_KIND:
            raise EvidenceError(
                f"evidence seal has schema_version={data.get('schema_version')!r} "
                f"artifact_kind={data.get('artifact_kind')!r}; expected {SCHEMA_VERSION!r} / "
                f"{ARTIFACT_KIND!r}")
        if not isinstance(data.get("inputs"), (list, tuple)) or not data["inputs"]:
            raise EvidenceError("evidence seal inputs must be a non-empty list")
        # Digest over the *whole* document, so no field -- known or stray --
        # escapes sealing; only then parse the typed fields.
        try:
            content_digest = canonical_digest({k: v for k, v in data.items() if k != "digest"})
        except (TypeError, ValueError) as exc:  # non-JSON content cannot be sealed evidence
            raise EvidenceError(f"evidence seal content is not canonical JSON: {exc}") from None
        if not is_digest(data["digest"]) or content_digest != data["digest"]:
            raise EvidenceError("evidence seal digest does not match its content (missing or tampered evidence)")
        seal = cls(claim_id=data["claim_id"], statement=data["statement"], verdict=data["verdict"],
                   verifier=_coerce_verifier(data["verifier"]),
                   inputs=tuple(_coerce_input(i) for i in data["inputs"]),
                   digest=data["digest"])
        if seal.digest != seal.compute_digest():
            raise EvidenceError("evidence seal digest does not match its content (missing or tampered evidence)")
        return seal


def seal_claim(claim_id: str, statement: str, verdict: str,
               verifier: VerifierIdentity | Mapping[str, Any],
               inputs: Iterable[InputBinding | Mapping[str, Any]]) -> EvidenceSeal:
    """Seal one claim. ``verifier`` and each input may be given as a mapping
    (``{"name", "version", "implementation_digest"}`` /
    ``{"name", "digest", "kind"?}``) so producers at JSON boundaries need no
    imports from this module."""
    return EvidenceSeal(claim_id=claim_id, statement=statement, verdict=verdict,
                        verifier=_coerce_verifier(verifier),
                        inputs=tuple(_coerce_input(i) for i in inputs))


def verify_seal(data: EvidenceSeal | Mapping[str, Any]) -> EvidenceSeal:
    """Return ``data`` as a trusted :class:`EvidenceSeal`, or raise
    :class:`EvidenceError`. An existing seal is re-digested; a mapping goes
    through :meth:`EvidenceSeal.from_dict`. Never returns a seal whose
    digest does not cover its content."""
    if isinstance(data, EvidenceSeal):
        if not is_digest(data.digest) or data.digest != data.compute_digest():
            raise EvidenceError("evidence seal digest does not match its content (missing or tampered evidence)")
        return data
    return EvidenceSeal.from_dict(data)


# ---------------------------------------------------------------------------
# Qualification gate (fail-closed)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QualificationDecision:
    """Gate outcome. ``qualified`` is true only when ``blockers`` is empty."""

    qualified: bool
    blockers: tuple[str, ...]
    verified_claim_ids: tuple[str, ...]
    """Claim ids of seals that verified and passed -- the only evidence the
    gate counts toward a requirement."""

    def to_dict(self) -> dict:
        return {"qualified": self.qualified, "blockers": list(self.blockers),
                "verified_claim_ids": list(self.verified_claim_ids)}


def _require_name_list(field: str, values: Iterable[str]) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        # A bare string would silently become one requirement per character.
        raise EvidenceError(f"{field}: expected a list of names, got the single string {values!r}")
    names = tuple(values)
    for name in names:
        _require_nonempty_str(f"{field} entry", name)
    if len(set(names)) != len(names):
        raise EvidenceError(f"{field}: duplicate entries in {names}")
    return names


def check_qualification(
    seals: Iterable[EvidenceSeal | Mapping[str, Any]],
    *,
    required_claim_ids: Iterable[str] = (),
    required_verifiers: Iterable[str] = (),
) -> QualificationDecision:
    """Gate qualification on sealed evidence. Qualification requires every
    supplied seal to verify, every verified seal to have verdict
    ``passed``, no claim sealed twice, and every required claim id and
    verifier name to be covered by a passing seal. Any other outcome is
    blocked with a reason per problem -- this function reports, it does not
    raise for bad evidence; :func:`require_qualification` raises instead."""
    required_claims = _require_name_list("required_claim_ids", required_claim_ids)
    required_verifier_names = _require_name_list("required_verifiers", required_verifiers)
    try:
        seal_list = list(seals)
    except TypeError:
        raise EvidenceError(f"seals must be an iterable of seals or seal dicts, got {seals!r}") from None
    if not seal_list:
        return QualificationDecision(False, ("no evidence seals supplied",), ())

    blockers: list[str] = []
    passed: list[EvidenceSeal] = []
    seen: set[str] = set()
    for index, item in enumerate(seal_list):
        try:
            seal = verify_seal(item)
        except EvidenceError as exc:
            blockers.append(f"seal {index}: {exc}")
            continue
        if seal.claim_id in seen:
            blockers.append(f"duplicate seal for claim_id {seal.claim_id!r}")
            continue
        seen.add(seal.claim_id)
        if seal.verdict != "passed":
            blockers.append(f"claim {seal.claim_id!r}: verdict {seal.verdict!r} is not 'passed'")
            continue
        passed.append(seal)

    passed_claims = {s.claim_id for s in passed}
    for claim_id in required_claims:
        if claim_id not in passed_claims:
            blockers.append(f"required claim {claim_id!r} has no passing sealed evidence")
    passed_verifiers = {s.verifier.name for s in passed}
    for name in required_verifier_names:
        if name not in passed_verifiers:
            blockers.append(f"required verifier {name!r} has no passing sealed evidence")
    return QualificationDecision(
        qualified=not blockers, blockers=tuple(blockers),
        verified_claim_ids=tuple(s.claim_id for s in passed))


def require_qualification(
    seals: Iterable[EvidenceSeal | Mapping[str, Any]],
    *,
    required_claim_ids: Iterable[str] = (),
    required_verifiers: Iterable[str] = (),
) -> QualificationDecision:
    """Like :func:`check_qualification`, but raise :class:`EvidenceError`
    listing every blocker when evidence is missing or tampered with. Call
    this at the qualification boundary; a qualification that cannot prove
    its evidence must not proceed."""
    decision = check_qualification(seals, required_claim_ids=required_claim_ids,
                                   required_verifiers=required_verifiers)
    if not decision.qualified:
        raise EvidenceError("qualification blocked: " + "; ".join(decision.blockers))
    return decision


# ---------------------------------------------------------------------------
# File IO (deterministic, digest-checked on load)
# ---------------------------------------------------------------------------

def write_seal(seal: EvidenceSeal, out_dir: str | Path) -> Path:
    """Write ``evidence-seal.json`` (sorted keys, trailing newline) into
    ``out_dir``. Same seal, same bytes."""
    verify_seal(seal)
    path = Path(out_dir) / SEAL_FILENAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(seal.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    return path


def load_seal(path: str | Path) -> EvidenceSeal:
    """Read and verify a seal written by :func:`write_seal` (a file, or a
    directory holding ``evidence-seal.json``). Any read, JSON, structural or
    digest problem raises :class:`EvidenceError` -- a bad seal is refused,
    never repaired or graded."""
    source = Path(path)
    if source.is_dir():
        source = source / SEAL_FILENAME
    try:
        data = json.loads(source.read_text(encoding="utf-8"))
    except OSError as exc:
        raise EvidenceError(f"cannot read evidence seal {source}: {exc}") from None
    except ValueError as exc:
        raise EvidenceError(f"{source}: not valid JSON: {exc}") from None
    if not isinstance(data, Mapping):
        raise EvidenceError(f"evidence seal {source} is not a JSON object")
    try:
        return verify_seal(data)
    except EvidenceError as exc:
        raise EvidenceError(f"evidence seal {source} refused: {exc}") from None


def schema_path() -> Path:
    return Path(str(resources.files("orbitopt").joinpath("schemas", SCHEMA_FILE)))


__all__ = [
    "ARTIFACT_KIND", "EvidenceError", "EvidenceSeal", "INPUT_KINDS",
    "InputBinding", "QualificationDecision", "REQUIRED_SEAL_FIELDS",
    "SCHEMA_FILE", "SCHEMA_VERSION", "SEAL_FILENAME", "VERDICTS",
    "VerifierIdentity", "check_qualification", "is_digest", "load_seal",
    "require_qualification", "schema_path", "seal_claim", "verify_seal", "write_seal",
]
