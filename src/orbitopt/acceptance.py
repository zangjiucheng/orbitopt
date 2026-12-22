"""OrbitOpt 1.0 release acceptance (E33-02).

One gate over the three claims E33-01 shipped against, run with no
code written by the user and no network:

1. a new user completes the guided Workbench flow (example, compile,
   confirm, solve, verify, replay) on the offline mock provider, and
   the no-code Earth-Mars workflow (form, review, approval, run on
   injected candidates);
2. verdicts are shown honestly: an unverified run reads ``UNVERIFIED``
   with ``not_assessed`` claims in its scientific report, a failed
   guard grade reads ``failed`` in the report, a failed compile reads
   ``failed``, and a tampered sealed bundle seals a ``failed`` verdict
   that the qualification gate blocks -- while an ``inconclusive``
   seal verifies but never qualifies;
3. a sealed run replays offline in a clean environment and a frozen
   run qualifies byte-identically afterwards.

Each check runs in isolation and a check that raises is recorded as
failed with the error, never hidden: one broken workflow cannot mask
the others. The report is digest-bound with
:func:`orbitopt.optimization.problem.canonical_digest`, so a later
reader can tell whether the evidence changed after the run.

Imports of the Workbench and solver stack are lazy, inside the checks
that need them, so importing this module stays light.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from orbitopt.optimization.problem import canonical_digest

SCHEMA_VERSION = "1.0"
ARTIFACT_KIND = "release_acceptance"
FORMAT = "orbitopt.release-acceptance/1"
ACCEPTANCE_FILENAME = "release-acceptance.json"

__all__ = ["ACCEPTANCE_FILENAME", "ARTIFACT_KIND", "FORMAT", "SCHEMA_VERSION",
           "AcceptanceCheck", "ReleaseAcceptanceReport", "run_release_acceptance",
           "write_acceptance_report"]


@dataclass(frozen=True)
class AcceptanceCheck:
    """One acceptance claim: whether it held, what was seen, and the evidence."""

    check_id: str
    title: str
    passed: bool
    detail: str
    evidence: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict:
        return {"id": self.check_id, "title": self.title, "passed": self.passed,
                "detail": self.detail, "evidence": [[k, v] for k, v in self.evidence]}


@dataclass(frozen=True)
class ReleaseAcceptanceReport:
    """The acceptance outcome. ``passed`` holds only when every check passed."""

    checks: tuple[AcceptanceCheck, ...]
    digest: str = ""

    def __post_init__(self):
        object.__setattr__(self, "checks", tuple(self.checks))
        if not self.digest:
            object.__setattr__(self, "digest", self.compute_digest())

    @property
    def passed(self) -> bool:
        return bool(self.checks) and all(c.passed for c in self.checks)

    def compute_digest(self) -> str:
        body = self.to_document()
        body.pop("digest", None)
        return canonical_digest(body)

    def to_document(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "artifact_kind": ARTIFACT_KIND,
                "format": FORMAT, "passed": self.passed,
                "checks": [c.to_dict() for c in self.checks], "digest": self.digest}


# --------------------------------------------------------------------------- helpers

class AcceptanceFailure(AssertionError):
    """An acceptance claim did not hold."""


def _require(condition: object, message: object) -> None:
    """Fail the current check unless ``condition`` holds.

    The checks deliberately avoid bare ``assert``: under ``python -O`` every
    assert is stripped, and a release gate that cannot fail is no gate.
    """
    if not condition:
        raise AcceptanceFailure(str(message))


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _candidate(cid="cand-1", **overrides):
    from orbitopt.astro.transfer import Epoch, TransferCandidate

    kwargs = dict(candidate_id=cid, request_id="earth-mars",
                  departure_epoch=Epoch.from_iso_utc("2026-09-01"), tof_days=200.0,
                  departure_vinf_km_s=3.6, arrival_vinf_km_s=2.9,
                  delta_v_km_s=0.1, arrival_periapsis_km=3889.5)
    kwargs.update(overrides)
    return TransferCandidate(**kwargs)


def _earth_mars_bundle(root: Path) -> tuple[Path, object, object]:
    """Form -> review -> approval -> run on injected candidates, sealed to disk."""
    from orbitopt.astro.workflow import (
        approve_workflow_plan,
        build_workflow,
        review_workflow_plan,
        run_workflow,
        write_workflow_bundle,
    )

    draft = build_workflow({"destination": "mars", "require_high_fidelity": False,
                            "max_promoted": 2})
    _require(draft.request.origin == "earth" and draft.request.destination == "mars",
             'the form must build an Earth-Mars request')
    _require(review_workflow_plan(draft.plan).ok, 'review_workflow_plan(draft.plan).ok')
    approved = approve_workflow_plan(draft.plan, "reviewer", "2026-12-21T00:00:00Z",
                                     expected_digest=draft.plan.digest())
    report = run_workflow(draft.request, approved,
                          candidates=[_candidate("c1"), _candidate("c2", departure_vinf_km_s=3.9),
                                      _candidate("bad", departure_vinf_km_s=9.0)],
                          policy=draft.policy)
    path = root / "bundle.json"
    write_workflow_bundle(report, approved, draft.request, path)
    return path, report, draft


def _run_guided(root: Path, example: str, kinds: tuple[str, ...]):
    """Drive a bundled example through the sequence engine, no Qt, offline mock."""
    from orbitopt.viz.optimize.session import StudioSession
    from orbitopt.viz.workbench.sequence import Next, SequenceRunner, Step

    session = StudioSession(root=root / "runs", environ={}, scratch=root / "scratch")
    session.select_example(example)
    runner = SequenceRunner(session, root=root / "work",
                            sequence=tuple(Step(kind) for kind in kinds))
    _require(runner.run_inline() == Next("confirm", "gate"), "confirm must gate before any solve")
    _require(runner.run_inline(approve=True) == Next(None, "done"), "approved run must finish")
    return session, runner


# --------------------------------------------------------------------------- checks

def _guided_workflow(root: Path) -> AcceptanceCheck:
    from orbitopt.viz.workbench.report import build_report
    from orbitopt.viz.workbench.sequence import REPLAY, State

    session, runner = _run_guided(
        root, "halfplane", ("compile", "confirm", "solve.agent", "verify.guard", "replay"))
    _require(getattr(session.provider, "real", False) is False, "guided flow must use the offline mock")
    _require({view.state for view in runner.states().values()} == {State.DONE},
             'every guided stage must finish DONE')
    status = runner.global_status()
    _require(status.label == "VERIFIED", status.text)
    _require(runner.outputs[REPLAY].status == "EQUAL", 'runner.outputs[REPLAY].status == "EQUAL"')
    report = build_report(session, runner)
    _require(report.verdicts and all(v.source == "independent guard re-grade" for v in report.verdicts),
             'guard verdicts must be present and sourced to the independent re-grade')
    _require(report.budgets and report.replay.available, 'report.budgets and report.replay.available')
    return AcceptanceCheck(
        "guided_workflow_verified_and_replayed",
        "New user completes the guided Workbench flow without code and replays it",
        True, f"halfplane verified {status.passed}/{status.total} claims; replay EQUAL",
        (("example", "halfplane"), ("provider_real", "no"), ("global_status", status.text)))


def _earth_mars(root: Path) -> AcceptanceCheck:
    from orbitopt.astro.workflow import replay_workflow_bundle

    path, report, _draft = _earth_mars_bundle(root)
    _require([p.candidate.candidate_id for p in report.promoted] == ["c1", "c2"],
             'the workflow must promote c1 and c2')
    _require(report.mode == "candidates" and report.qualification is None and report.passed,
             'the run must be candidates-only, unqualified and passed')
    _require(replay_workflow_bundle(path).verdict == "passed", 'replay_workflow_bundle(path).verdict == "passed"')
    return AcceptanceCheck(
        "earth_mars_no_code_workflow",
        "New user completes the Earth-Mars workflow from a form, on injected data only",
        True, "form -> review -> approval -> run promoted c1, c2; sealed bundle replays passed",
        (("request_id", report.request_id), ("mode", report.mode),
         ("bundle_digest", _sha256(path))))


def _inconclusive(root: Path) -> AcceptanceCheck:
    from orbitopt.evidence.sealing import (
        VerifierIdentity,
        check_qualification,
        seal_claim,
        verify_seal,
    )
    from orbitopt.viz.workbench.report import build_report

    session, runner = _run_guided(root, "fc001", ("compile", "confirm", "solve.agent", "verify.guard"))
    status = runner.global_status()
    _require(status.label == "UNVERIFIED", status.text)
    report = build_report(session, runner)
    outcomes = {v.outcome for v in report.verdicts}
    _require("not_assessed" in outcomes, outcomes)  # the workbench's inconclusive: not graded, never a pass
    _require(len([v for v in report.verdicts if v.outcome == "passed"]) < len(report.verdicts),
             'an unverified run must not read all-passed')

    seal = seal_claim("acceptance:inconclusive", "a claim the evidence cannot decide", "inconclusive",
                      VerifierIdentity("orbitopt.acceptance", "1.0.0", "0" * 64),
                      [{"name": "acceptance-input", "digest": "a" * 64, "kind": "input"}])
    _require(verify_seal(seal) == seal, 'verify_seal(seal) == seal')
    decision = check_qualification([seal])
    _require(not decision.qualified and any("inconclusive" in b for b in decision.blockers), decision.blockers)
    return AcceptanceCheck(
        "inconclusive_verdict_visible",
        "Inconclusive verdicts are shown and never qualify",
        True, "fc001 reads UNVERIFIED with not_assessed claims; inconclusive seal verifies but blocks",
        (("global_status", status.text),
         ("verdict_outcomes", ",".join(sorted(outcomes)))))


def _failed(root: Path) -> AcceptanceCheck:
    from orbitopt.viz.optimize.session import StudioSession
    from orbitopt.viz.workbench.report import build_report
    from orbitopt.viz.workbench.sequence import (
        CLAIMS,
        Next,
        SequenceRunner,
        State,
    )

    # A real failed stage: the offline mock has no reply for an unknown statement.
    session = StudioSession(root=root / "runs", environ={}, scratch=root / "scratch")
    session.set_prompt("Maximise the profit of my bakery.")
    runner = SequenceRunner(session, root=root / "work")
    _require(runner.run_inline() == Next("compile", "failed"), 'runner.run_inline() == Next("compile", "failed")')
    _require(runner.states()["compile"].state is State.FAILED, 'runner.states()["compile"].state is State.FAILED')

    # The report shows a failed guard grade as failed, sourced, never rounded up.
    guard = SimpleNamespace(statuses={c: "failed" for c in CLAIMS},
                            reasons={c: "refuted by the guard" for c in CLAIMS})
    report = build_report(_fake_session(), _fake_runner(guard))
    _require(report.verdicts and all(v.outcome == "failed" for v in report.verdicts),
             'a failed guard grade must read failed for every claim')
    _require(all(v.source == "independent guard re-grade" for v in report.verdicts),
             'failed verdicts must be sourced to the independent re-grade')

    # A tampered sealed bundle seals a failed verdict that the gate blocks.
    from orbitopt.evidence import check_qualification, qualify_replay

    path, _report, _draft = _earth_mars_bundle(root)
    doc = json.loads(path.read_text(encoding="utf-8"))
    doc["report"]["screening"]["screened"][0]["cost"] += 1.0
    path.write_text(json.dumps(doc), encoding="utf-8")
    result = qualify_replay(path)
    _require(result.verdict == "failed" and not result.qualified and result.seal.verdict == "failed",
             'a tampered bundle must seal a failed, unqualified verdict')
    _require(not check_qualification([result.seal]).qualified, 'not check_qualification([result.seal]).qualified')
    return AcceptanceCheck(
        "failed_verdict_visible",
        "Failed verdicts are shown and block qualification",
        True, "unknown statement fails compile; failed guard grade shows in the report; "
              "tampered bundle seals failed",
        (("compile_state", "failed"), ("report_verdicts", "failed"),
         ("tampered_replay_verdict", "failed")))


def _fake_session():
    return SimpleNamespace(
        prompt="", example=None,
        provider=SimpleNamespace(label="Offline mock (no network)", kind="mock", real=False, model=None),
        planner="rule", seed=0, phase="idle",
        draft=None, confirmed=None, limits=None,
        compile_view=None, replay_result=None, result=None,
        run_view=lambda: None)


def _fake_runner(guard):
    from orbitopt.viz.workbench.sequence import REPORT

    return SimpleNamespace(
        outputs={REPORT: guard}, uncertainty=None,
        sequence=[SimpleNamespace(kind="compile"), SimpleNamespace(kind="confirm"),
                  SimpleNamespace(kind="solve.agent"), SimpleNamespace(kind="verify.guard")],
        states=dict, next=lambda: SimpleNamespace(kind=None, action="done"),
        global_status=lambda: SimpleNamespace(label="FAILED", passed=0, total=4, text="FAILED", stale=False))


def _sealed_replay(root: Path) -> AcceptanceCheck:
    from orbitopt.evidence import (
        freeze_run,
        qualify_frozen_run,
        verify_frozen_run,
        verify_seal,
    )

    path, _report, _draft = _earth_mars_bundle(root)
    frozen_dir = root / "frozen"
    freeze_run(path, frozen_dir)
    before = {p.name: _sha256(p) for p in sorted(frozen_dir.iterdir())}
    result = qualify_frozen_run(frozen_dir, out_dir=root / "out")
    _require(result.qualified and result.verdict == "passed", 'result.qualified and result.verdict == "passed"')
    _require(verify_seal(result.seal) == result.seal, 'verify_seal(result.seal) == result.seal')
    _require(result.qualification_reproduced is False,
             'qualification_reproduced must be reported honestly as false')  # screening/independent only, honestly
    _require({p.name: _sha256(p) for p in sorted(frozen_dir.iterdir())} == before,
             'the frozen directory must stay byte-identical')
    _require(verify_frozen_run(frozen_dir).bundle_digest == _sha256(frozen_dir / "bundle.json"),
             'the frozen manifest must still bind the frozen bundle')
    return AcceptanceCheck(
        "sealed_run_replayed_offline_frozen",
        "Sealed runs replay offline in a clean environment and frozen runs stay byte-identical",
        True, "frozen Earth-Mars bundle qualified in a clean copy; frozen bytes unchanged",
        (("bundle_digest", result.bundle_digest), ("claim_id", result.claim_id),
         ("qualification_reproduced", "false")))


_CHECKS: tuple[tuple[str, str, Callable[[Path], AcceptanceCheck]], ...] = (
    ("guided_workflow_verified_and_replayed",
     "New user completes the guided Workbench flow without code and replays it", _guided_workflow),
    ("earth_mars_no_code_workflow",
     "New user completes the Earth-Mars workflow from a form, on injected data only", _earth_mars),
    ("inconclusive_verdict_visible",
     "Inconclusive verdicts are shown and never qualify", _inconclusive),
    ("failed_verdict_visible",
     "Failed verdicts are shown and block qualification", _failed),
    ("sealed_run_replayed_offline_frozen",
     "Sealed runs replay offline in a clean environment and frozen runs stay byte-identical",
     _sealed_replay),
)


def run_release_acceptance(root: str | Path | None = None) -> ReleaseAcceptanceReport:
    """Run every acceptance check under ``root`` (a fresh temp dir by default)."""
    own_root = root is None
    work = Path(tempfile.mkdtemp(prefix="orbitopt-release-acceptance-")) if own_root else Path(root)
    work.mkdir(parents=True, exist_ok=True)
    try:
        checks = []
        for check_id, title, check_fn in _CHECKS:
            try:
                result = check_fn(work / check_id)
            except Exception as exc:  # noqa: BLE001 -- a failed check is evidence, not a crash
                result = AcceptanceCheck(check_id, title, False, f"{type(exc).__name__}: {exc}", ())
            else:
                result = AcceptanceCheck(result.check_id, title, result.passed, result.detail, result.evidence)
            checks.append(result)
        return ReleaseAcceptanceReport(checks=tuple(checks))
    finally:
        if own_root:
            import shutil

            shutil.rmtree(work, ignore_errors=True)


def write_acceptance_report(report: ReleaseAcceptanceReport, path: str | Path) -> dict:
    """Write ``report`` as JSON; return the document written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = report.to_document()
    path.write_text(json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
    return doc
