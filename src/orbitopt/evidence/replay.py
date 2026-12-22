"""Qualify supported workflow replay (E32-02).

E32-01 sealed *claims*. This module qualifies *replays*: it takes a sealed
workflow bundle, replays it in a clean directory (a copy, never the source),
re-derives the required artifacts and the independent-reference verdicts
with the workflow's own offline replay, and seals the outcome as an
:class:`~orbitopt.evidence.sealing.EvidenceSeal` bound to the bundle digest
and to the verifier implementation digest. The E32-01 gate then decides
qualification; this module never invents a second verdict vocabulary.

Supported means *already* replayable. The registry below admits only
workflows that ship a sealed bundle, an offline replay and an independent
reference check; anything else is ``unsupported_workflow`` and is refused
rather than guessed at. Today that is the Earth-Mars workflow (E19-04).

Honesty about scope: the E19-04 replay re-derives screening and the
independent-reference comparison, but does not re-run evaluator-based
qualification. A qualification document therefore records
``qualification_reproduced`` from the replay result itself and its seal
statement says the same; a qualification that was only sealed is never
reported as reproduced.

Frozen historical runs are preserved, not rewritten: :func:`freeze_run`
copies a bundle plus a digest manifest into a frozen directory and refuses
to overwrite differing bytes; :func:`qualify_frozen_run` verifies the
manifest, qualifies a clean copy, and re-verifies the frozen directory
unchanged afterwards. Nothing here writes into a source or frozen directory
except the explicit freeze destination.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

from orbitopt.astro.workflow import (
    WORKFLOW_BUNDLE_KIND,
    ReplayCheck,
    WorkflowError,
    replay_workflow_bundle,
)
from orbitopt.evidence.sealing import (
    EvidenceError,
    EvidenceSeal,
    VerifierIdentity,
    check_qualification,
    seal_claim,
    write_seal,
)
from orbitopt.optimization.problem import canonical_digest

SCHEMA_VERSION = "1.0"
QUALIFICATION_KIND = "replay_qualification"
QUALIFICATION_FILENAME = "replay-qualification.json"
FROZEN_KIND = "frozen_workflow_run"
FROZEN_MANIFEST_FILENAME = "frozen-manifest.json"
FROZEN_BUNDLE_NAME = "bundle.json"
SCHEMA_FILE = "replay-qualification-1.0.json"
FROZEN_SCHEMA_FILE = "frozen-workflow-run-1.0.json"

VERIFIER_NAME = "orbitopt.evidence.replay"
VERIFIER_VERSION = "1.0.0"

#: Files whose bytes pin the verifier: this module plus the workflow replay
#: and the independent-reference chain it re-runs. A change to any of them
#: changes the implementation digest, so old seals stop matching new builds.
_VERIFIER_FILES = (
    "evidence/replay.py",
    "astro/workflow.py",
    "astro/qualification.py",
    "astro/screening.py",
    "astro/transfer.py",
)

_BASE_REQUIRED_CHECKS = (
    "plan_digest", "request_binding", "inputs_match_screened",
    "screening_rederived", "qualification_sealed",
)
_INDEPENDENT_PREFIX = "independent_reference:"


class ReplayError(ValueError):
    """Replay qualification refused.

    ``category`` is machine-readable: ``unsupported_workflow`` (no registry
    entry), ``invalid_bundle`` (source unreadable or unparseable), or
    ``frozen_mismatch`` (frozen bytes, manifest or directory changed).
    A *failed* replay of a parseable bundle is not an exception: it is a
    sealed ``failed`` verdict.
    """

    def __init__(self, message: str, category: str = "invalid_bundle"):
        super().__init__(message)
        self.category = category


@dataclass(frozen=True)
class SupportedWorkflow:
    """A workflow admitted to replay qualification, and what it must prove."""

    workflow_id: str
    version: str
    bundle_kind: str
    required_checks: tuple[str, ...] = _BASE_REQUIRED_CHECKS
    """Check names every replay must carry (prefixes allowed)."""

    def __post_init__(self):
        for field in ("workflow_id", "version", "bundle_kind"):
            value = getattr(self, field)
            if not isinstance(value, str) or not value.strip():
                raise ReplayError(f"SupportedWorkflow.{field} must be a non-empty string")
        if not self.required_checks:
            raise ReplayError("SupportedWorkflow.required_checks must not be empty")


SUPPORTED_WORKFLOWS: Mapping[str, SupportedWorkflow] = {
    "earth-mars-workflow": SupportedWorkflow(
        "earth-mars-workflow", "1.0", WORKFLOW_BUNDLE_KIND),
}
"""The only workflows with a sealed bundle, offline replay and independent
reference today. Adding one is a qualification decision, not a registry edit
by default: it needs its own replay and independent checks first."""


def get_supported_workflow(workflow_id: str) -> SupportedWorkflow:
    if not isinstance(workflow_id, str) or workflow_id not in SUPPORTED_WORKFLOWS:
        raise ReplayError(
            f"workflow {workflow_id!r} is not a supported replay workflow "
            f"(supported: {sorted(SUPPORTED_WORKFLOWS)})",
            category="unsupported_workflow")
    return SUPPORTED_WORKFLOWS[workflow_id]


# ---------------------------------------------------------------------------
# Digests
# ---------------------------------------------------------------------------

def file_digest(path: str | Path) -> str:
    """SHA-256 hex digest of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _package_root() -> Path:
    return Path(__file__).resolve().parents[1]  # .../src/orbitopt


def verifier_implementation_digest() -> str:
    """Digest of the verifier implementation files, in a fixed order."""
    entries = []
    for rel in _VERIFIER_FILES:
        path = _package_root() / rel
        try:
            digest = file_digest(path)
        except OSError as exc:
            raise ReplayError(f"verifier implementation file {rel} unreadable: {exc}") from None
        entries.append({"path": rel, "digest": digest})
    return canonical_digest(entries)


def verifier_identity() -> VerifierIdentity:
    return VerifierIdentity(VERIFIER_NAME, VERIFIER_VERSION,
                            verifier_implementation_digest())


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Replay qualification
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ReplayQualification:
    """One clean-environment replay, sealed. ``qualified`` needs no blockers
    and a ``passed`` verdict; both come from the sealed evidence, not trust."""

    workflow_id: str
    workflow_version: str
    claim_id: str
    bundle_digest: str
    plan_digest: str | None
    request_id: str | None
    verdict: str
    qualified: bool
    qualification_reproduced: bool
    blockers: tuple[str, ...]
    checks: tuple[ReplayCheck, ...]
    seal: EvidenceSeal
    seal_path: str | None = None
    report_path: str | None = None

    def __post_init__(self):
        object.__setattr__(self, "blockers", tuple(self.blockers))
        object.__setattr__(self, "checks", tuple(self.checks))

    @property
    def passed(self) -> bool:
        return self.verdict == "passed"

    def to_document(self) -> dict:
        body = {
            "schema_version": SCHEMA_VERSION,
            "artifact_kind": QUALIFICATION_KIND,
            "workflow_id": self.workflow_id,
            "workflow_version": self.workflow_version,
            "claim_id": self.claim_id,
            "bundle_digest": self.bundle_digest,
            "plan_digest": self.plan_digest,
            "request_id": self.request_id,
            "verdict": self.verdict,
            "qualified": self.qualified,
            "qualification_reproduced": self.qualification_reproduced,
            "blockers": list(self.blockers),
            "checks": [c.to_document() for c in self.checks],
            "seal": self.seal.to_dict(),
            "seal_digest": self.seal.digest,
        }
        return body


def _missing_required_checks(workflow: SupportedWorkflow, checks: Iterable[ReplayCheck]) -> tuple[str, ...]:
    present = {c.name for c in checks}
    missing = [name for name in workflow.required_checks
               if name not in present and not any(p.startswith(name) for p in present)]
    if not any(name.startswith(_INDEPENDENT_PREFIX) for name in present):
        missing.append(_INDEPENDENT_PREFIX.rstrip(":") + " (at least one promoted candidate)")
    return tuple(missing)


def _write_report(result: "ReplayQualification", out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / QUALIFICATION_FILENAME
    path.write_text(json.dumps(result.to_document(), indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    return path


def _refuse_inside(frozen_dir: Path, target: str | Path | None, label: str) -> None:
    """Refuse an output/scratch location in (or equal to) a frozen directory.

    Writing there would add files the manifest does not list, so the frozen
    run would fail verification from then on -- evidence destroyed by the
    act of qualifying it.
    """
    if target is None:
        return
    frozen = frozen_dir.resolve()
    resolved = Path(target).resolve()
    if resolved == frozen or frozen in resolved.parents:
        raise ReplayError(f"{label} {target} is inside the frozen run {frozen_dir}; "
                          "frozen historical runs are never written to", category="frozen_mismatch")


def qualify_replay(bundle: str | Path, *, workflow_id: str = "earth-mars-workflow",
                   out_dir: str | Path | None = None,
                   clean_dir: str | Path | None = None,
                   require_qualification: bool = False) -> ReplayQualification:
    """Replay ``bundle`` in a clean directory and seal the independent verdict.

    The source file is only read: its digest is taken before and after, and
    a change blocks qualification. The replay runs on a copy in
    ``clean_dir`` (a fresh temporary directory by default; a supplied
    directory must be empty). When ``out_dir`` is given, the seal and the
    qualification report are written there. ``require_qualification=True``
    raises via the E32-01 gate when the sealed verdict does not qualify.
    """
    workflow = get_supported_workflow(workflow_id)
    source = Path(bundle)
    if (source.parent / FROZEN_MANIFEST_FILENAME).exists():
        _refuse_inside(source.parent, out_dir, "out_dir")
        _refuse_inside(source.parent, clean_dir, "clean_dir")
    try:
        source_bytes = source.read_bytes()
    except OSError as exc:
        raise ReplayError(f"cannot read workflow bundle {source}: {exc}") from None
    bundle_digest = _sha256_bytes(source_bytes)
    claim_id = f"replay:{workflow_id}:{bundle_digest}"

    own_clean_dir = clean_dir is None
    clean = Path(tempfile.mkdtemp(prefix="orbitopt-clean-replay-")) if own_clean_dir else Path(clean_dir)
    try:
        if not own_clean_dir:
            if clean.exists() and any(clean.iterdir()):
                raise ReplayError(
                    f"clean_dir {clean} is not empty; a clean replay needs a fresh directory",
                    category="invalid_bundle")
            clean.mkdir(parents=True, exist_ok=True)
        clean_copy = clean / FROZEN_BUNDLE_NAME
        clean_copy.write_bytes(source_bytes)
        if file_digest(clean_copy) != bundle_digest:
            raise ReplayError("clean copy digest does not match source bundle", category="invalid_bundle")

        blockers: list[str] = []
        checks: tuple[ReplayCheck, ...] = ()
        plan_digest: str | None = None
        request_id: str | None = None
        qualification_reproduced = False
        try:
            result = replay_workflow_bundle(clean_copy)
        except WorkflowError as exc:
            if exc.category == "invalid_bundle":
                blockers.append(f"bundle did not replay: {exc}")
            else:
                raise ReplayError(f"bundle did not replay: {exc}", category=exc.category) from None
        else:
            checks = tuple(result.checks)
            plan_digest, request_id = result.plan_digest, result.request_id
            qualification_reproduced = bool(result.qualification_replayed)
            if result.verdict != "passed":
                failed = [c.name for c in checks if not c.passed]
                blockers.append(f"replay verdict {result.verdict!r}: failing check(s) {failed}")
            missing = _missing_required_checks(workflow, checks)
            if missing:
                blockers.append(f"replay is missing required check(s): {list(missing)}")

        if file_digest(source) != bundle_digest:
            blockers.append("source bundle changed during replay; the verdict does not bind it")

        verdict = "passed" if not blockers else "failed"
        qualified = verdict == "passed"
        statement = (
            f"{workflow.workflow_id} {workflow.version} replay of bundle {bundle_digest} "
            f"reproduced screening and independent-reference verdicts in a clean environment "
            f"(qualification_replayed={qualification_reproduced})"
        )
        seal = seal_claim(
            claim_id, statement, verdict, verifier_identity(),
            [{"name": "workflow-bundle", "digest": bundle_digest, "kind": "artifact"}])

        seal_path: str | None = None
        report_path: str | None = None
        qualification = ReplayQualification(
            workflow_id=workflow.workflow_id, workflow_version=workflow.version,
            claim_id=claim_id, bundle_digest=bundle_digest, plan_digest=plan_digest,
            request_id=request_id, verdict=verdict, qualified=qualified,
            qualification_reproduced=qualification_reproduced,
            blockers=tuple(blockers), checks=checks, seal=seal)
        if out_dir is not None:
            seal_path = str(write_seal(seal, Path(out_dir)))
            qualification = ReplayQualification(
                **{**qualification.__dict__, "seal_path": seal_path})
            report_path = str(_write_report(qualification, Path(out_dir)))
            qualification = ReplayQualification(
                **{**qualification.__dict__, "report_path": report_path})
        if require_qualification:
            decision = check_qualification([seal], required_claim_ids=[claim_id],
                                           required_verifiers=[VERIFIER_NAME])
            if not decision.qualified:
                raise EvidenceError("replay qualification blocked: " + "; ".join(decision.blockers))
        return qualification
    finally:
        if own_clean_dir:
            shutil.rmtree(clean, ignore_errors=True)


def require_replay_qualification(*args, **kwargs) -> ReplayQualification:
    """Like :func:`qualify_replay`, but raise when the replay does not qualify."""
    kwargs["require_qualification"] = True
    return qualify_replay(*args, **kwargs)


# ---------------------------------------------------------------------------
# Frozen historical runs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FrozenRun:
    """A frozen bundle plus its manifest entry. Frozen bytes are never edited."""

    workflow_id: str
    bundle_name: str
    bundle_digest: str
    size: int
    manifest_digest: str

    def to_document(self) -> dict:
        return {"workflow_id": self.workflow_id, "bundle_name": self.bundle_name,
                "bundle_digest": self.bundle_digest, "size": self.size,
                "manifest_digest": self.manifest_digest}


def _manifest_document(workflow_id: str, entries: list[dict]) -> dict:
    doc = {"schema_version": SCHEMA_VERSION, "artifact_kind": FROZEN_KIND,
           "workflow_id": workflow_id, "entries": entries}
    doc["digest"] = canonical_digest(doc)
    return doc


def _load_manifest(frozen_dir: Path) -> dict:
    manifest_path = frozen_dir / FROZEN_MANIFEST_FILENAME
    try:
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ReplayError(f"cannot read frozen manifest {manifest_path}: {exc}",
                          category="frozen_mismatch") from None
    except ValueError as exc:
        raise ReplayError(f"frozen manifest {manifest_path} is not valid JSON: {exc}",
                          category="frozen_mismatch") from None
    if not isinstance(doc, Mapping) or doc.get("schema_version") != SCHEMA_VERSION \
            or doc.get("artifact_kind") != FROZEN_KIND or not isinstance(doc.get("entries"), list) \
            or not isinstance(doc.get("digest"), str) \
            or canonical_digest({k: v for k, v in doc.items() if k != "digest"}) != doc["digest"]:
        raise ReplayError("frozen manifest digest does not match its content (missing or tampered)",
                          category="frozen_mismatch")
    return doc


def _verify_entries(frozen_dir: Path, doc: Mapping) -> FrozenRun:
    entries = doc["entries"]
    if len(entries) != 1:
        raise ReplayError(f"frozen manifest must list exactly one bundle, got {len(entries)}",
                          category="frozen_mismatch")
    entry = entries[0]
    if not isinstance(entry, Mapping) or entry.get("name") != FROZEN_BUNDLE_NAME:
        raise ReplayError(f"frozen manifest entry is not {FROZEN_BUNDLE_NAME!r}",
                          category="frozen_mismatch")
    path = frozen_dir / FROZEN_BUNDLE_NAME
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ReplayError(f"frozen bundle {path} unreadable: {exc}", category="frozen_mismatch") from None
    if len(data) != entry.get("size") or _sha256_bytes(data) != entry.get("digest"):
        raise ReplayError("frozen bundle digest/size does not match its manifest",
                          category="frozen_mismatch")
    extra = sorted(p.name for p in frozen_dir.iterdir()
                   if p.name not in {FROZEN_BUNDLE_NAME, FROZEN_MANIFEST_FILENAME})
    if extra:
        raise ReplayError(f"frozen directory holds unexpected file(s): {extra}",
                          category="frozen_mismatch")
    return FrozenRun(workflow_id=str(doc.get("workflow_id", "")), bundle_name=FROZEN_BUNDLE_NAME,
                     bundle_digest=str(entry["digest"]), size=int(entry["size"]),
                     manifest_digest=str(doc["digest"]))


def freeze_run(source: str | Path, frozen_dir: str | Path, *,
               workflow_id: str = "earth-mars-workflow") -> FrozenRun:
    """Freeze ``source`` into ``frozen_dir``: bundle bytes plus a digest manifest.

    Idempotent for identical bytes; refusing to overwrite differing bytes is
    the point -- a frozen historical run is evidence, not scratch space.
    The source is only read.
    """
    get_supported_workflow(workflow_id)
    src = Path(source)
    try:
        data = src.read_bytes()
    except OSError as exc:
        raise ReplayError(f"cannot read workflow bundle {src}: {exc}") from None
    dest_dir = Path(frozen_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = dest_dir / FROZEN_MANIFEST_FILENAME
    if manifest_path.exists():
        existing = _verify_entries(dest_dir, _load_manifest(dest_dir))
        if existing.bundle_digest == _sha256_bytes(data) and existing.workflow_id == workflow_id:
            return existing
        raise ReplayError(
            f"frozen run in {dest_dir} already holds different bytes for {workflow_id!r}; "
            "frozen historical runs are never overwritten", category="frozen_mismatch")
    if (dest_dir / FROZEN_BUNDLE_NAME).exists():
        raise ReplayError(f"{dest_dir / FROZEN_BUNDLE_NAME} exists without a manifest; refusing to freeze over it",
                          category="frozen_mismatch")
    doc = _manifest_document(workflow_id, [{"name": FROZEN_BUNDLE_NAME,
                                            "digest": _sha256_bytes(data), "size": len(data)}])
    (dest_dir / FROZEN_BUNDLE_NAME).write_bytes(data)
    manifest_path.write_text(json.dumps(doc, indent=2, sort_keys=True, allow_nan=False) + "\n",
                             encoding="utf-8")
    return FrozenRun(workflow_id=workflow_id, bundle_name=FROZEN_BUNDLE_NAME,
                     bundle_digest=doc["entries"][0]["digest"], size=len(data),
                     manifest_digest=doc["digest"])


def verify_frozen_run(frozen_dir: str | Path) -> FrozenRun:
    """Verify a frozen directory against its manifest. Raises on any drift."""
    return _verify_entries(Path(frozen_dir), _load_manifest(Path(frozen_dir)))


def qualify_frozen_run(frozen_dir: str | Path, *, out_dir: str | Path | None = None,
                       clean_dir: str | Path | None = None,
                       require_qualification: bool = False) -> ReplayQualification:
    """Qualify a frozen run: verify the manifest, replay a clean copy, then
    verify the frozen directory is byte-identical to how it was found."""
    frozen_dir = Path(frozen_dir)
    _refuse_inside(frozen_dir, out_dir, "out_dir")
    _refuse_inside(frozen_dir, clean_dir, "clean_dir")
    frozen = verify_frozen_run(frozen_dir)
    result = qualify_replay(frozen_dir / FROZEN_BUNDLE_NAME, workflow_id=frozen.workflow_id,
                            out_dir=out_dir, clean_dir=clean_dir,
                            require_qualification=require_qualification)
    if verify_frozen_run(frozen_dir) != frozen:
        raise ReplayError("frozen run changed during qualification", category="frozen_mismatch")
    return result


def schema_path(name: str = SCHEMA_FILE) -> Path:
    return Path(__file__).resolve().parents[1] / "schemas" / name


__all__ = [
    "FROZEN_BUNDLE_NAME", "FROZEN_KIND", "FROZEN_MANIFEST_FILENAME",
    "FROZEN_SCHEMA_FILE", "QUALIFICATION_FILENAME", "QUALIFICATION_KIND",
    "SCHEMA_FILE", "SCHEMA_VERSION", "SUPPORTED_WORKFLOWS", "VERIFIER_NAME",
    "VERIFIER_VERSION", "FrozenRun", "ReplayError", "ReplayQualification",
    "SupportedWorkflow", "file_digest", "freeze_run", "get_supported_workflow",
    "qualify_frozen_run", "qualify_replay", "require_replay_qualification",
    "schema_path", "verifier_identity", "verifier_implementation_digest",
    "verify_frozen_run",
]
