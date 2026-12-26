"""The workbench's stage registry and sequence engine (M2 of the modular workspace). No Qt.

A project runs an ordered **sequence** of stages over its **resources**. Every
input and output is a named *slot*: a resource (``statement``, ``problem``,
``uncertainty``, ...) or what a stage writes (``confirmed``, ``run``,
``report``, ...). :data:`STAGES` declares, per stage kind, the slots it needs
and writes, its gate and the job that wraps existing code, so a new variant
is a table row.

State is never stored. :func:`derive_states` reads :class:`Facts` (each
present resource's digest, each stage's last record with the digests it ran
on, and which stage a worker runs) and walks the sequence once, applying the
ordered rules of :data:`STATE_RULES`. ``stale`` means a slot a stage read has
a different digest now, or comes from a stage that is itself stale.

:class:`SequenceRunner` turns those states into work. ``start`` hands out a
:class:`StageJob` whose ``work`` runs on any thread; ``finished`` (or
``failed``) applies the result on the owner's thread and records the slots
it wrote. Only the owner's thread touches the runner. The jobs drive
``StudioSession`` for compile, confirm and the agent solve, and call
``backend``, ``studio``, the guard and the statistical verifier for the rest.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from itertools import count
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Protocol, Sequence

from orbitopt.viz.optimize import backend
from orbitopt.viz.optimize.session import Phase, StudioSession

Report = Callable[[Any], None]
Cancelled = Callable[[], bool]

# ------------------------------------------------------------------------------------------------- slots
STATEMENT, PROBLEM, UNCERTAINTY = "statement", "problem", "uncertainty"
SOLVER, LIMITS, CONNECTION = "solver", "limits", "connection"
RESOURCES = (STATEMENT, PROBLEM, UNCERTAINTY, SOLVER, LIMITS, CONNECTION)
BASE_RESOURCES = frozenset({STATEMENT, PROBLEM, SOLVER, LIMITS, CONNECTION})
"""The resources every project declares (possibly empty). ``uncertainty`` is the optional one."""
CONFIRMED, RUN, ROBUST_RUN, REPORT, STATISTICAL, REPLAY = (
    "confirmed", "run", "run.robust", "report", "statistical", "replay")
CLAIMS = ("solver_converged", "constraints_satisfied", "independently_verified", "optimality_certified")


class Gate(str, Enum):
    NONE = "none"
    HUMAN = "human"      # a run stops before this stage until the user approves it


@dataclass(frozen=True)
class StageKind:
    kind: str
    title: str
    needs: tuple[str, ...]
    writes: tuple[str, ...]
    gate: Gate
    wraps: str                                                   # the existing code the job calls
    job: Optional[Callable[["SequenceRunner"], "StageJob"]]      # None: declared, not runnable yet


@dataclass(frozen=True)
class Step:
    """One entry of a project's sequence, as ``project.json#/sequence`` stores it."""

    kind: str
    enabled: bool = True


class InvalidSequence(ValueError):
    def __init__(self, errors: Sequence[str]):
        self.errors = tuple(errors)
        super().__init__("; ".join(self.errors))


class StageUnavailable(RuntimeError):
    """A stage cannot start now: not runnable in its state, gated, or not implemented yet."""


# ------------------------------------------------------------------------------------------------ state
class State(str, Enum):
    IDLE = "idle"
    READY = "ready"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    STALE = "stale"


@dataclass(frozen=True)
class StageRecord:
    """The last run of a stage: the slot digests it read and wrote, and whether its job succeeded."""

    inputs: Mapping[str, str]
    outputs: Mapping[str, str] = field(default_factory=dict)
    ok: bool = True
    note: str = ""


@dataclass(frozen=True)
class Facts:
    """Everything a stage's state follows from. ``resources`` maps each present resource to its digest."""

    resources: Mapping[str, str]
    records: Mapping[str, StageRecord] = field(default_factory=dict)
    running: str | None = None


@dataclass(frozen=True)
class _Seen:
    enabled: bool
    running: bool
    record: StageRecord | None
    moved: bool                  # a read slot changed, or comes from a stale or missing producer
    missing: tuple[str, ...]     # needs with no current, fresh digest


STATE_RULES: tuple[tuple[State, Callable[[_Seen], bool]], ...] = (
    (State.IDLE, lambda s: not s.enabled),
    (State.RUNNING, lambda s: s.running),
    (State.STALE, lambda s: s.record is not None and s.moved),
    (State.FAILED, lambda s: s.record is not None and not s.record.ok),
    (State.DONE, lambda s: s.record is not None),
    (State.READY, lambda s: not s.missing),
    (State.IDLE, lambda s: True),
)
"""The first rule that holds names the state. ``StudioSession.TRANSITIONS`` moves a phase on events; here the
events (start, finish, fail, an edit) change facts and the state is re-derived, so nothing can drift."""
STARTABLE = frozenset({State.READY, State.STALE, State.FAILED})


@dataclass(frozen=True)
class StageView:
    kind: str
    state: State
    missing: tuple[str, ...] = ()

    @property
    def startable(self) -> bool:
        return self.state in STARTABLE and not self.missing


def derive_states(sequence: Sequence[Step], facts: Facts) -> dict[str, StageView]:
    """Every step's state, in sequence order. A disabled step is idle and provides nothing."""
    current: dict[str, str] = dict(facts.resources)
    fresh = {slot: True for slot in current}
    out: dict[str, StageView] = {}
    for step in sequence:
        spec = STAGES[step.kind]
        record = facts.records.get(step.kind)
        missing = tuple(n for n in spec.needs if n not in current or not fresh[n])
        moved = record is not None and (bool(missing) or any(record.inputs.get(n) != current[n] for n in spec.needs))
        seen = _Seen(step.enabled, facts.running == step.kind, record, moved, missing)
        state = next(s for s, holds in STATE_RULES if holds(seen))
        out[step.kind] = StageView(step.kind, state, missing)
        if not step.enabled:
            continue
        for slot in spec.writes:
            if slot in RESOURCES:       # a resource keeps its own digest whatever its producer did
                continue
            if record is not None and record.ok and state in (State.DONE, State.STALE):
                current[slot], fresh[slot] = record.outputs.get(slot, ""), state is State.DONE
            else:
                current.pop(slot, None)
                fresh.pop(slot, None)
    return out


@dataclass(frozen=True)
class Next:
    """What a Run would do now. ``action``: run, gate (needs the user), running, blocked, unavailable, done."""

    kind: str | None
    action: str


def next_step(sequence: Sequence[Step], facts: Facts) -> Next:
    """The first enabled stage that is not done, and whether a Run may start it.

    An idle stage whose outputs are all resources the project already has is
    skipped: a hand-written problem needs no compile.
    """
    states = derive_states(sequence, facts)
    for step in sequence:
        view = states[step.kind]
        spec = STAGES[step.kind]
        if not step.enabled or view.state is State.DONE:
            continue
        if view.state is State.IDLE and spec.writes and all(w in facts.resources for w in spec.writes):
            continue
        if view.state is State.RUNNING:
            return Next(step.kind, "running")
        if not view.startable or facts.running is not None:
            return Next(step.kind, "blocked")
        if spec.job is None:
            return Next(step.kind, "unavailable")
        return Next(step.kind, "gate" if spec.gate is Gate.HUMAN else "run")
    return Next(None, "done")


# ------------------------------------------------------------------------------------------- validation
def sequence_errors(sequence: Sequence[Step], resources: Sequence[str] | frozenset = BASE_RESOURCES) -> tuple[str, ...]:
    """Why the sequence is illegal over the declared ``resources``; empty when it is legal.

    Each enabled stage must find every slot it needs in a resource or in an
    earlier enabled stage, so a reordering that reads before it writes, or a
    disabled confirm in front of a solve, is refused.
    """
    errors: list[str] = []
    provided, seen = set(resources), set()
    for n, step in enumerate(sequence, start=1):
        spec = STAGES.get(step.kind)
        if spec is None:
            errors.append(f"step {n}: unknown stage kind {step.kind!r}")
            continue
        if step.kind in seen:
            errors.append(f"step {n}: {step.kind} appears twice")
            continue
        seen.add(step.kind)
        if not step.enabled:
            continue
        missing = [slot for slot in spec.needs if slot not in provided]
        if missing:
            errors.append(f"step {n}: {step.kind} needs {', '.join(missing)}, which no resource or earlier "
                          "enabled stage provides")
        provided.update(spec.writes)
    return tuple(errors)


def validate(sequence: Sequence[Step], resources: Sequence[str] | frozenset = BASE_RESOURCES) -> tuple[Step, ...]:
    errors = sequence_errors(sequence, resources)
    if errors:
        raise InvalidSequence(errors)
    return tuple(sequence)


def robust_variant(sequence: Sequence[Step]) -> tuple[Step, ...]:
    """``solve.agent`` swapped for ``solve.robust-pair``, and ``verify.statistical`` after the guard."""
    out = [Step("solve.robust-pair", s.enabled) if s.kind == "solve.agent" else s for s in sequence]
    if not any(s.kind == "verify.statistical" for s in out):
        kinds = [s.kind for s in out]
        anchor = "verify.guard" if "verify.guard" in kinds else "solve.robust-pair"
        out.insert(kinds.index(anchor) + 1 if anchor in kinds else len(out), Step("verify.statistical"))
    return tuple(out)


def offer(sequence: Sequence[Step], resources: Sequence[str] | frozenset) -> tuple[Step, ...] | None:
    """The robust variant to offer once the project has an Uncertainty resource, else ``None``."""
    if UNCERTAINTY not in resources or any(s.kind == "solve.robust-pair" for s in sequence):
        return None
    variant = robust_variant(sequence)
    return None if sequence_errors(variant, resources) else variant


# ----------------------------------------------------------------------------------- the project protocol
class RunEntryLike(Protocol):
    """One ``project.json#/runs`` entry, as far as the sequence reads it."""

    @property
    def format(self) -> str: ...
    @property
    def problem_digest(self) -> str | None: ...
    @property
    def manifest_digest(self) -> str | None: ...
    @property
    def verdict(self) -> str | None: ...


class ProjectLike(Protocol):
    """What the sequence reads from an M1 ``Project``."""

    @property
    def problem_digest(self) -> str | None: ...       # problem.json as it is now; None when absent or invalid
    @property
    def runs(self) -> Sequence[RunEntryLike]: ...     # oldest first

    def has(self, resource: str) -> bool: ...          # one of RESOURCES


SOLVE_OF_FORMAT = {backend.EXPERIMENT_FORMAT: "solve.agent", "orbitopt.studio.robust/1": "solve.robust-pair"}


def facts_from_project(project: ProjectLike, *, running: str | None = None) -> Facts:
    """The facts of a project read from disk: no session, so the last run of each kind stands for its stages.

    A run of a problem means that problem was confirmed and solved; a run with
    a stored verdict was graded. A project that holds a problem has no compile
    left to do. Editing ``problem.json`` afterwards makes them all stale.
    """
    resources = {r: "present" for r in RESOURCES if r != PROBLEM and project.has(r)}
    if project.problem_digest:
        resources[PROBLEM] = project.problem_digest
    records: dict[str, StageRecord] = {}
    if PROBLEM in resources and STATEMENT in resources:
        records["compile"] = StageRecord({STATEMENT: "present", CONNECTION: resources.get(CONNECTION, "")},
                                         {PROBLEM: resources[PROBLEM]})
    for entry in project.runs:
        kind = SOLVE_OF_FORMAT.get(entry.format)
        if kind is None or not entry.problem_digest:
            continue
        digest, manifest = entry.problem_digest, entry.manifest_digest or ""
        records["confirm"] = StageRecord({PROBLEM: digest}, {CONFIRMED: digest})
        needs = {n: resources.get(n, "") for n in STAGES[kind].needs}
        records[kind] = StageRecord({**needs, CONFIRMED: digest}, {s: manifest for s in STAGES[kind].writes})
        if entry.verdict:
            records["verify.guard"] = StageRecord({RUN: manifest}, {REPORT: entry.verdict})
    return Facts(resources, records, running)


# ---------------------------------------------------------------------------------------- global status
@dataclass(frozen=True)
class GuardView:
    """The guard's grade of one finished run: verdict and the four claims' outcomes, as plain strings."""

    verdict: str                          # passed, failed, not_assessed, tampered
    statuses: Mapping[str, str]           # claim -> passed, failed, not_assessed
    reasons: Mapping[str, str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class GlobalStatus:
    label: str                            # VERIFIED, UNVERIFIED, FAILED, TAMPERED, NOT RUN
    passed: int
    total: int
    unmet: tuple[str, ...]                # each claim that did not pass, with its outcome
    claim: str | None                     # the strongest claim word the statuses support
    stale: bool = False                   # the run solved a problem or uncertainty that is no longer the project's

    @property
    def text(self) -> str:
        if self.label == "NOT RUN":
            return self.label
        return f"{self.label} {self.passed}/{self.total}" + (f" ({', '.join(self.unmet)})" if self.unmet else "")


_SHORT = {"solver_converged": "convergence", "constraints_satisfied": "constraints",
          "independently_verified": "independent check", "optimality_certified": "optimality"}


def global_status(guard: GuardView | None, *, stale: bool = False) -> GlobalStatus:
    """The title-bar chip. Counts only claims the guard passed; a missing claim is not assessed.

    VERIFIED needs the guard's verdict ``passed`` *and* a converged solver on a
    feasible point: a policy that does not require convergence can pass a run
    the chip still will not call verified.
    """
    from orbitopt.optimization.verification.semantics import claim_from_statuses

    if guard is None:
        return GlobalStatus("NOT RUN", 0, len(CLAIMS), (), None, stale)
    outcomes = {c: guard.statuses.get(c, "not_assessed") for c in CLAIMS}
    unmet = tuple(f"{_SHORT[c]} {outcomes[c].replace('_', ' ')}" for c in CLAIMS if outcomes[c] != "passed")
    sound = outcomes["solver_converged"] == outcomes["constraints_satisfied"] == "passed"
    label = {"passed": "VERIFIED" if sound else "UNVERIFIED", "failed": "FAILED",
             "tampered": "TAMPERED"}.get(guard.verdict, "UNVERIFIED")
    claim = claim_from_statuses(outcomes)
    if label in ("FAILED", "TAMPERED"):        # a condemned result claims no more than its best point
        claim = claim_from_statuses({})
    return GlobalStatus(label, sum(o == "passed" for o in outcomes.values()), len(CLAIMS), unmet,
                        None if claim is None else claim.label, stale)


# ----------------------------------------------------------------------------------------------- jobs
@dataclass(frozen=True)
class StageOutcome:
    ok: bool
    outputs: Mapping[str, str]            # slot -> digest of what the stage wrote
    value: Any = None                     # what later stages and the views read (a RunHandle, a GuardView, ...)
    note: str = ""


@dataclass
class StageJob:
    """``work`` runs on any thread; ``finish`` applies its result on the owner's thread."""

    kind: str
    work: Callable[[Report, Cancelled], Any]
    finish: Callable[[Any], StageOutcome]
    cancel: threading.Event = field(default_factory=threading.Event)

    def __call__(self, report: Report = lambda _u: None) -> Any:
        return self.work(report, self.cancel.is_set)


@dataclass(frozen=True)
class RunHandle:
    """A finished solve on disk: an Optimize experiment (``agent``) or a robust pair (``robust``)."""

    kind: str
    path: Path
    manifest_digest: str
    problem_digest: str


@dataclass(frozen=True)
class RobustSetup:
    """The Uncertainty resource as the robust pair runs it: a ``viz.robust.config`` spec and the run sizes."""

    spec: Mapping[str, Any]
    name: str = "robust"
    samples: int = 384
    saltelli: int = 64
    budget: int = 200000
    seed: int = 0
    audit_samples: int = 512


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, default=str, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _no_work(_report: Report, _cancelled: Cancelled) -> None:
    return None


def _session_job(runner: "SequenceRunner", kind: str, session_job, finish: Callable[[Any], StageOutcome]) -> StageJob:
    def done(result: Any) -> StageOutcome:
        runner.session.job_finished(session_job, result)
        return finish(result)

    return StageJob(kind, session_job.work, done, session_job.cancel)


def _compile_job(runner: "SequenceRunner") -> StageJob:
    session = runner.session

    def finish(_result: Any) -> StageOutcome:
        if session.phase is Phase.EDITING and session.draft is not None and session.draft.valid:
            return StageOutcome(True, {PROBLEM: session.draft.digest}, session.draft.doc)
        view = session.compile_view
        return StageOutcome(False, {}, view, f"compile: {view.outcome if view else 'no result'}")

    return _session_job(runner, "compile", session.compile(), finish)


def _confirm_job(runner: "SequenceRunner") -> StageJob:
    session = runner.session

    def finish(_result: Any) -> StageOutcome:
        if session.phase is not Phase.EDITING:     # a solved problem unfreezes before it is confirmed again
            session.edit_draft()
        session.confirm()
        digest = session.confirmed.digest()
        return StageOutcome(True, {CONFIRMED: digest}, digest)

    return StageJob("confirm", _no_work, finish)


def _solve_agent_job(runner: "SequenceRunner") -> StageJob:
    session = runner.session
    confirmed = session.confirmed.digest() if session.confirmed is not None else ""

    def finish(result: backend.RunResult) -> StageOutcome:
        handle = RunHandle("agent", result.experiment_dir, result.manifest_digest, confirmed)
        status = result.trace["outcome"]["status"]
        ok = session.phase is Phase.FINISHED
        return StageOutcome(ok, {RUN: result.manifest_digest}, handle, "" if ok else f"the run ended {status}")

    return _session_job(runner, "solve.agent", session.run(), finish)


def _solve_direct_job(_runner: "SequenceRunner") -> StageJob:
    raise StageUnavailable("solve.direct is not yet runnable: it lands with the solver setup form (M5)")


def _free_name(root: Path, name: str) -> str:
    """``<name>-<UTC stamp>``, a folder ``root`` does not hold yet: a pair never overwrites an earlier one."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    names = (f"{name}{f'-{n}' if n > 1 else ''}-{stamp}" for n in count(1))
    return next(n for n in names if not (root / n).exists())


def _solve_robust_job(runner: "SequenceRunner") -> StageJob:
    setup = runner.uncertainty
    if setup is None or runner.session.confirmed is None:
        raise StageUnavailable("the robust pair needs a confirmed problem and an Uncertainty resource")
    problem_doc, confirmed = runner.session.confirmed.to_dict(), runner.session.confirmed.digest()

    def work(report: Report, _cancelled: Cancelled) -> dict:
        from orbitopt.viz.robust import studio

        return studio.run_experiment(runner.root, _free_name(runner.root, setup.name), problem_doc, setup.spec,
                                     samples=setup.samples, saltelli=setup.saltelli, seed=setup.seed, budget=setup.budget, progress=report)

    def finish(view: dict) -> StageOutcome:
        digest = view["robust"]["manifest_digest"]
        handle = RunHandle("robust", Path(view["directory"]), digest, confirmed)
        return StageOutcome(True, {RUN: digest, ROBUST_RUN: digest}, handle)

    return StageJob("solve.robust-pair", work, finish)


def _guard_agent(run: RunHandle) -> GuardView:
    from orbitopt.agent.commands import tools_for
    from orbitopt.agent.runtime import check_run
    from orbitopt.optimization import parse_problem

    run_dir = run.path / backend.RUN_SUBDIR
    try:
        tools = tools_for(parse_problem(json.loads((run_dir / "problem.json").read_text(encoding="utf-8"))))
    except Exception:  # noqa: BLE001 -- an unreadable problem is check_run's own finding
        tools = None
    check = check_run(run_dir, tools=tools, expected_manifest_digest=run.manifest_digest, alternates="rerun")
    if check.report is None:
        return GuardView("not_assessed", {}, {}, check.integrity or ("the run sealed no result",))
    report = check.report
    return GuardView("tampered" if check.integrity else report.verdict.value,
                     {n: s.outcome.value for n, s in report.statuses.items()},
                     {n: s.reason for n, s in report.statuses.items()}, check.integrity)


def _guard_robust(run: RunHandle) -> GuardView:
    from orbitopt.viz.robust import studio

    side = studio.load_experiment(run.path)["robust"]
    grades = side.get("grades") or {}
    return GuardView(side["verdict"], {n: g["outcome"] for n, g in grades.items()},
                     {n: g["reason"] for n, g in grades.items()}, (side.get("verdict_note", ""),))


def _guard_job(runner: "SequenceRunner") -> StageJob:
    run: RunHandle = runner.outputs[RUN]

    def work(_report: Report, _cancelled: Cancelled) -> GuardView:
        return (_guard_robust if run.kind == "robust" else _guard_agent)(run)

    def finish(view: GuardView) -> StageOutcome:
        return StageOutcome(True, {REPORT: _digest(asdict(view))}, view)

    return StageJob("verify.guard", work, finish)


STATISTICAL_FILE = "statistical-verification.json"


def _statistical_job(runner: "SequenceRunner") -> StageJob:
    run: RunHandle = runner.outputs[ROBUST_RUN]
    setup = runner.uncertainty or RobustSetup({})

    def work(_report: Report, _cancelled: Cancelled) -> tuple[str, dict]:
        from orbitopt.optimization.statistical_verification import StatisticalOptions, verify_solution

        document = json.loads((run.path / "robust.json").read_text(encoding="utf-8"))["document"]
        result = json.loads((run.path / "robust" / "result.json").read_text(encoding="utf-8"))
        report = verify_solution(document, result, options=StatisticalOptions(n_samples=setup.audit_samples,
                                                                              seed=setup.seed + 20261201))
        return report.write_artifact(run.path / STATISTICAL_FILE), report.to_dict()

    def finish(value: tuple[str, dict]) -> StageOutcome:
        digest, document = value
        return StageOutcome(True, {STATISTICAL: digest}, document)

    return StageJob("verify.statistical", work, finish)


def _replay_job(runner: "SequenceRunner") -> StageJob:
    run: RunHandle = runner.outputs[RUN]

    def work(report: Report, cancelled: Cancelled) -> tuple[bool, Any]:
        if run.kind == "robust":
            from orbitopt.viz.robust import studio

            result = studio.replay_experiment(run.path)
            return bool(result["consistent"]), result
        result = backend.replay_work(run.path, expected_manifest_digest=run.manifest_digest)(report, cancelled)
        return result.equal, result

    def finish(value: tuple[bool, Any]) -> StageOutcome:
        equal, result = value
        return StageOutcome(True, {REPLAY: "equal" if equal else "diverged"}, result)

    return StageJob("replay", work, finish)


STAGES: dict[str, StageKind] = {s.kind: s for s in (
    StageKind("compile", "Compile", (STATEMENT, CONNECTION), (PROBLEM,), Gate.NONE,
              "backend.compile_work", _compile_job),
    StageKind("confirm", "Confirm", (PROBLEM,), (CONFIRMED,), Gate.HUMAN, "StudioSession.confirm", _confirm_job),
    StageKind("solve.agent", "Solve (agent)", (CONFIRMED, SOLVER, LIMITS), (RUN,), Gate.NONE,
              "backend.run_work", _solve_agent_job),
    StageKind("solve.direct", "Solve (direct)", (CONFIRMED, SOLVER), (RUN,), Gate.NONE,
              "SolverRegistry.solve_with + seal_run (not yet)", None),
    StageKind("solve.robust-pair", "Solve (robust pair)", (CONFIRMED, UNCERTAINTY), (RUN, ROBUST_RUN), Gate.NONE,
              "studio.run_experiment", _solve_robust_job),
    StageKind("verify.guard", "Verify", (RUN,), (REPORT,), Gate.NONE,
              "check_run -> verify_run (agent), load_experiment -> verify_robust_artifact (robust)", _guard_job),
    StageKind("verify.statistical", "Statistical audit", (ROBUST_RUN,), (STATISTICAL,), Gate.NONE,
              "statistical_verification.verify_solution", _statistical_job),
    StageKind("replay", "Replay", (RUN,), (REPLAY,), Gate.NONE,
              "backend.replay_work (agent), studio.replay_experiment (robust)", _replay_job),
)}
DEFAULT_SEQUENCE = tuple(Step(k) for k in ("compile", "confirm", "solve.agent", "verify.guard"))


# --------------------------------------------------------------------------------------------- runner
class SequenceRunner:
    """Runs a sequence over one ``StudioSession`` (Statement, Problem, Connection, Solver) and an optional
    Uncertainty resource. Touch it from one thread; run ``StageJob.work`` anywhere."""

    def __init__(self, session: StudioSession, *, root: Path, sequence: Sequence[Step] = DEFAULT_SEQUENCE,
                 uncertainty: RobustSetup | None = None):
        self.session, self.root, self.uncertainty = session, Path(root), uncertainty
        self.sequence = validate(sequence, self.declared)
        self.records: dict[str, StageRecord] = {}
        self.outputs: dict[str, Any] = {}
        self.job: StageJob | None = None
        self._started: Mapping[str, str] = {}

    @property
    def declared(self) -> frozenset[str]:
        return BASE_RESOURCES | ({UNCERTAINTY} if self.uncertainty is not None else frozenset())

    def set_sequence(self, sequence: Sequence[Step]) -> None:
        self.sequence = validate(sequence, self.declared)

    def resources(self) -> dict[str, str]:
        s = self.session
        out = {CONNECTION: _digest(s.provider.describe()), SOLVER: _digest({"planner": s.planner, "seed": s.seed}),
               LIMITS: _digest(None)}
        if s.prompt.strip():
            out[STATEMENT] = _digest(s.prompt)
        if s.draft is not None and s.draft.valid:
            out[PROBLEM] = s.draft.digest
        if self.uncertainty is not None:
            out[UNCERTAINTY] = _digest(asdict(self.uncertainty))
        return out

    def facts(self) -> Facts:
        records = dict(self.records)
        # the session unfroze the problem (Edit, New); a replay also drops it, but shows it read-only
        if "confirm" in records and self.session.confirmed is None and self.session.phase is not Phase.REPLAY:
            records["confirm"] = replace(records["confirm"], inputs={PROBLEM: ""})
        return Facts(self.resources(), records, None if self.job is None else self.job.kind)

    def states(self) -> dict[str, StageView]:
        return derive_states(self.sequence, self.facts())

    def next(self) -> Next:
        return next_step(self.sequence, self.facts())

    def start(self, kind: str, *, approve: bool = False) -> StageJob:
        """Start ``kind``; a human-gated stage starts only with ``approve``. Raises ``StageUnavailable``."""
        spec = STAGES[kind]
        view = self.states().get(kind)
        if view is None or not view.startable or self.job is not None:
            raise StageUnavailable(f"{kind} cannot start: it is {view.state.value if view else 'not in the sequence'}"
                                   + (f", missing {', '.join(view.missing)}" if view and view.missing else ""))
        if spec.gate is Gate.HUMAN and not approve:
            raise StageUnavailable(f"{kind} waits for the user")
        if spec.job is None:
            raise StageUnavailable(f"{kind} is declared but not runnable yet ({spec.wraps})")
        inputs = self._inputs(kind)
        try:
            job = spec.job(self)
        except Exception as exc:  # noqa: BLE001 -- a job that cannot be built (a session refusal) failed its stage
            self._record(kind, inputs, StageOutcome(False, {}, None, f"{type(exc).__name__}: {exc}"))
            raise StageUnavailable(f"{kind} failed to start: {exc}") from exc
        self.job, self._started = job, inputs
        return job

    def _inputs(self, kind: str) -> dict[str, str]:
        resources, records = self.resources(), self.records
        current = dict(resources)
        for step in self.sequence:
            if step.kind == kind:
                break
            record = records.get(step.kind)
            if step.enabled and record is not None and record.ok:
                current.update({k: v for k, v in record.outputs.items() if k not in RESOURCES})
        return {n: current.get(n, "") for n in STAGES[kind].needs}

    def finished(self, job: StageJob, result: Any) -> StageOutcome:
        if job is not self.job:
            raise StageUnavailable(f"{job.kind} is not the running job")
        try:
            outcome = job.finish(result)
        except Exception as exc:  # noqa: BLE001 -- applying a result can fail; the stage then failed
            outcome = StageOutcome(False, {}, None, f"{type(exc).__name__}: {exc}")
        self._record(job.kind, self._started, outcome)
        return outcome

    def failed(self, job: StageJob, message: str) -> StageOutcome:
        """The worker raised. A session job is handed back to the session so its phase moves on too."""
        if job is not self.job:
            raise StageUnavailable(f"{job.kind} is not the running job")
        if job.kind in ("compile", "solve.agent") and self.session.job is not None:
            self.session.job_failed(self.session.job, message)
        outcome = StageOutcome(False, {}, None, message)
        self._record(job.kind, self._started, outcome)
        return outcome

    def replay_job(self) -> StageJob:
        """Replay the last run outside the sequence. ``replayed`` takes the result; no stage's state moves."""
        return _replay_job(self)

    def replayed(self, job: StageJob, result: Any) -> StageOutcome:
        outcome = job.finish(result)
        self.outputs[REPLAY] = outcome
        return outcome

    def adopt(self, run: RunHandle) -> None:
        """Take over a robust pair from disk: the session holds its problem confirmed and ``uncertainty`` is its
        setup, so the stages up to the guard, which grades the bytes here, read as done. A stored statistical
        audit counts too; one that does not read raises ``ValueError`` and its stage stays open."""
        resources, digest = self.resources(), run.manifest_digest
        report = _guard_robust(run)
        self.records = {
            "confirm": StageRecord({PROBLEM: run.problem_digest}, {CONFIRMED: run.problem_digest}),
            "solve.robust-pair": StageRecord({CONFIRMED: run.problem_digest, UNCERTAINTY: resources[UNCERTAINTY]},
                                             {RUN: digest, ROBUST_RUN: digest}),
            "verify.guard": StageRecord({RUN: digest}, {REPORT: _digest(asdict(report))})}
        self.outputs = {RUN: run, ROBUST_RUN: run, REPORT: report}
        if (run.path / STATISTICAL_FILE).is_file():
            from orbitopt.optimization.statistical_verification import read_verification_artifact

            document = read_verification_artifact(run.path / STATISTICAL_FILE)
            self.records["verify.statistical"] = StageRecord({ROBUST_RUN: digest}, {STATISTICAL: _digest(document)})
            self.outputs[STATISTICAL] = document

    def _record(self, kind: str, inputs: Mapping[str, str], outcome: StageOutcome) -> None:
        self.records[kind] = StageRecord(dict(inputs), dict(outcome.outputs), outcome.ok, outcome.note)
        if outcome.ok:
            if RUN in outcome.outputs:
                self.outputs.pop(REPLAY, None)       # it replayed the run before this one
            for slot in outcome.outputs:
                self.outputs[slot] = outcome.value
        self.job = None

    def run_inline(self, *, approve: bool = False) -> Next:
        """Run stages in order on this thread until a gate, a failure, or the end. ``approve`` passes the first
        human gate. Each stage runs at most once per call."""
        ran: set[str] = set()
        while True:
            step = self.next()
            if step.action == "gate" and approve:
                approve = False
            elif step.action != "run" or step.kind in ran:
                return step
            ran.add(step.kind)
            try:
                job = self.start(step.kind, approve=True)
            except StageUnavailable:
                return Next(step.kind, "failed")
            try:
                result = job()
            except Exception as exc:  # noqa: BLE001 -- the worker raised: the stage failed, the run stops
                self.failed(job, f"{type(exc).__name__}: {exc}")
                return Next(step.kind, "failed")
            if not self.finished(job, result).ok:
                return Next(step.kind, "failed")

    def global_status(self) -> GlobalStatus:
        guard = self.outputs.get(REPORT)
        run: RunHandle | None = self.outputs.get(RUN)
        problem = self.resources().get(PROBLEM)
        stale = guard is not None and run is not None and problem != run.problem_digest
        if run is not None and run.kind == "robust":
            solve = self.records["solve.robust-pair"]        # a failed one ran after the pair on screen
            stale = stale or not solve.ok or solve.inputs[UNCERTAINTY] != self.resources().get(UNCERTAINTY)
        return global_status(guard, stale=stale)
