"""M2 workbench sequence engine, without a window: the stage table, the validator, the state derivation, the
confirm gate, the default and robust sequences run inline on the offline mock, and the global status."""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

import pytest

pytest.importorskip("scipy")

from orbitopt.viz.optimize import backend  # noqa: E402
from orbitopt.viz.optimize.session import StudioSession  # noqa: E402
from orbitopt.viz.workbench import sequence as sq  # noqa: E402
from orbitopt.viz.workbench.sequence import (BASE_RESOURCES, CLAIMS, DEFAULT_SEQUENCE, STAGES, Facts,  # noqa: E402
                                             GuardView, RobustSetup, SequenceRunner, StageRecord, StageUnavailable,
                                             State, Step, global_status)

REPO = Path(__file__).resolve().parents[1]
KINDS = ("compile", "confirm", "solve.agent", "solve.direct", "solve.robust-pair", "verify.guard",
         "verify.statistical", "replay")


def steps(*kinds: str) -> tuple[Step, ...]:
    return tuple(Step(k[1:], False) if k.startswith("-") else Step(k) for k in kinds)


# ------------------------------------------------------------------------------------------- the stage table
def test_the_table_declares_every_kind_and_every_need_has_a_source():
    assert tuple(STAGES) == KINDS
    written = {slot for spec in STAGES.values() for slot in spec.writes}
    for spec in STAGES.values():
        assert set(spec.needs) <= set(sq.RESOURCES) | written, spec.kind
        assert spec.wraps
    assert [k for k, s in STAGES.items() if s.gate is sq.Gate.HUMAN] == ["confirm"]
    assert STAGES["solve.direct"].job is None and all(s.job for k, s in STAGES.items() if k != "solve.direct")
    assert sq.SOLVE_OF_FORMAT[backend.EXPERIMENT_FORMAT] == "solve.agent"
    from orbitopt.viz.robust import studio
    assert sq.SOLVE_OF_FORMAT[studio.EXPERIMENT_FORMAT] == "solve.robust-pair"


# ----------------------------------------------------------------------------------------------- validation
ROBUST = BASE_RESOURCES | {sq.UNCERTAINTY}


@pytest.mark.parametrize("sequence,available", [
    (DEFAULT_SEQUENCE, BASE_RESOURCES),
    (steps("-compile", "confirm", "solve.agent", "verify.guard"), BASE_RESOURCES),          # hand-written problem
    (steps("compile", "confirm", "solve.agent", "verify.guard", "replay"), BASE_RESOURCES),
    (steps("compile", "confirm", "solve.agent", "-verify.guard"), BASE_RESOURCES),
    (steps("confirm", "solve.direct", "verify.guard"), BASE_RESOURCES),                     # declared, not yet live
    (steps("compile", "confirm", "solve.robust-pair", "verify.guard", "verify.statistical"), ROBUST),
])
def test_legal_sequences_validate(sequence, available):
    assert sq.sequence_errors(sequence, available) == ()
    assert sq.validate(sequence, available) == tuple(sequence)


@pytest.mark.parametrize("sequence,available,why", [
    (steps("compile", "confirm", "verify.guard", "solve.agent"), BASE_RESOURCES, "verify.guard needs run"),
    (steps("compile", "solve.agent", "confirm"), BASE_RESOURCES, "solve.agent needs confirmed"),
    (steps("compile", "-confirm", "solve.agent"), BASE_RESOURCES, "solve.agent needs confirmed"),
    (steps("confirm", "solve.robust-pair"), BASE_RESOURCES, "needs uncertainty"),
    (steps("confirm", "solve.agent", "verify.statistical"), ROBUST, "verify.statistical needs run.robust"),
    (steps("confirm", "-solve.agent", "replay"), BASE_RESOURCES, "replay needs run"),
    (steps("confirm", "confirm"), BASE_RESOURCES, "appears twice"),
    (steps("confirm", "optimise.harder"), BASE_RESOURCES, "unknown stage kind"),
])
def test_illegal_sequences_are_rejected(sequence, available, why):
    errors = sq.sequence_errors(sequence, available)
    assert len(errors) == 1 and why in errors[0], errors
    with pytest.raises(sq.InvalidSequence, match=why):
        sq.validate(sequence, available)


def test_an_uncertainty_resource_offers_the_robust_variant():
    assert sq.offer(DEFAULT_SEQUENCE, BASE_RESOURCES) is None
    variant = sq.offer(DEFAULT_SEQUENCE, ROBUST)
    assert [s.kind for s in variant] == ["compile", "confirm", "solve.robust-pair", "verify.guard",
                                         "verify.statistical"]
    assert sq.offer(variant, ROBUST) is None                                  # already robust
    assert sq.sequence_errors(variant, BASE_RESOURCES)                        # and illegal without the resource


# ------------------------------------------------------------------------------------------ state derivation
P1, P2 = "sha256:problem-1", "sha256:problem-2"
BASE = {sq.CONNECTION: "c", sq.SOLVER: "s", sq.LIMITS: "l"}
STATEMENT = {**BASE, sq.STATEMENT: "t"}
COMPILED = StageRecord({sq.STATEMENT: "t", sq.CONNECTION: "c"}, {sq.PROBLEM: P1})
CONFIRMED = StageRecord({sq.PROBLEM: P1}, {sq.CONFIRMED: P1})
SOLVED = StageRecord({sq.CONFIRMED: P1, sq.SOLVER: "s", sq.LIMITS: "l"}, {sq.RUN: "m1"})
GRADED = StageRecord({sq.RUN: "m1"}, {sq.REPORT: "r1"})
ALL_DONE = {"compile": COMPILED, "confirm": CONFIRMED, "solve.agent": SOLVED, "verify.guard": GRADED}
I, R, G, D, F, S = State.IDLE, State.READY, State.RUNNING, State.DONE, State.FAILED, State.STALE


@pytest.mark.parametrize("name,facts,expected,next_action", [
    ("empty project", Facts(BASE), (I, I, I, I), ("compile", "blocked")),
    ("statement written", Facts(STATEMENT), (R, I, I, I), ("compile", "run")),
    ("compiling", Facts(STATEMENT, {}, "compile"), (G, I, I, I), ("compile", "running")),
    ("compile asked questions", Facts(STATEMENT, {"compile": StageRecord(COMPILED.inputs, {}, ok=False)}),
     (F, I, I, I), ("compile", "run")),
    ("compiled: the human gate", Facts({**STATEMENT, sq.PROBLEM: P1}, {"compile": COMPILED}),
     (D, R, I, I), ("confirm", "gate")),
    ("hand-written problem, no statement", Facts({**BASE, sq.PROBLEM: P1}), (I, R, I, I), ("confirm", "gate")),
    ("confirmed", Facts({**STATEMENT, sq.PROBLEM: P1}, {"compile": COMPILED, "confirm": CONFIRMED}),
     (D, D, R, I), ("solve.agent", "run")),
    ("solving", Facts({**STATEMENT, sq.PROBLEM: P1}, {"compile": COMPILED, "confirm": CONFIRMED}, "solve.agent"),
     (D, D, G, I), ("solve.agent", "running")),
    ("solve failed", Facts({**STATEMENT, sq.PROBLEM: P1}, {"compile": COMPILED, "confirm": CONFIRMED,
                                                           "solve.agent": StageRecord(SOLVED.inputs, {}, ok=False)}),
     (D, D, F, I), ("solve.agent", "run")),
    ("all done", Facts({**STATEMENT, sq.PROBLEM: P1}, ALL_DONE), (D, D, D, D), (None, "done")),
    ("problem edited after the run", Facts({**STATEMENT, sq.PROBLEM: P2}, ALL_DONE), (D, S, S, S),
     ("confirm", "gate")),
    ("problem invalid mid-edit", Facts(STATEMENT, ALL_DONE), (D, S, S, S), ("confirm", "blocked")),
    ("solver setup changed", Facts({**STATEMENT, sq.PROBLEM: P1, sq.SOLVER: "s2"}, ALL_DONE), (D, D, S, S),
     ("solve.agent", "run")),
    ("statement edited", Facts({**STATEMENT, sq.STATEMENT: "t2", sq.PROBLEM: P1}, ALL_DONE), (S, D, D, D),
     ("compile", "run")),
])
def test_state_table(name, facts, expected, next_action):
    views = sq.derive_states(DEFAULT_SEQUENCE, facts)
    assert tuple(views[s.kind].state for s in DEFAULT_SEQUENCE) == expected, name
    assert (sq.next_step(DEFAULT_SEQUENCE, facts).kind, sq.next_step(DEFAULT_SEQUENCE, facts).action) == next_action


def test_a_disabled_stage_is_idle_and_provides_nothing():
    sequence = steps("compile", "confirm", "solve.agent", "-verify.guard", "replay")
    views = sq.derive_states(sequence, Facts({**STATEMENT, sq.PROBLEM: P1}, ALL_DONE))
    assert views["verify.guard"].state is I and views["replay"].state is R


def test_solve_direct_is_declared_but_a_run_stops_there():
    sequence = steps("confirm", "solve.direct", "verify.guard")
    facts = Facts({**BASE, sq.PROBLEM: P1}, {"confirm": CONFIRMED})
    assert sq.derive_states(sequence, facts)["solve.direct"].state is R
    assert sq.next_step(sequence, facts) == sq.Next("solve.direct", "unavailable")


# -------------------------------------------------------------------------------------- facts from a project
@dataclass(frozen=True)
class FakeRun:
    format: str
    problem_digest: str | None
    manifest_digest: str | None
    verdict: str | None


@dataclass
class FakeProject:
    problem_digest: str | None
    present: frozenset = frozenset({sq.STATEMENT, sq.PROBLEM, sq.CONNECTION, sq.SOLVER, sq.LIMITS})
    runs: list = field(default_factory=list)

    def has(self, resource: str) -> bool:
        return resource in self.present


def test_a_loaded_project_is_done_until_its_problem_changes():
    run = FakeRun(backend.EXPERIMENT_FORMAT, P1, "sha256:m", "passed")
    project = FakeProject(P1, runs=[run])
    states = sq.derive_states(DEFAULT_SEQUENCE, sq.facts_from_project(project))
    assert {k: v.state for k, v in states.items()} == dict.fromkeys(states, D)
    project.problem_digest = P2
    states = sq.derive_states(DEFAULT_SEQUENCE, sq.facts_from_project(project))
    assert [states[s.kind].state for s in DEFAULT_SEQUENCE] == [D, S, S, S]
    fresh = sq.derive_states(DEFAULT_SEQUENCE, sq.facts_from_project(FakeProject(None, runs=[])))
    assert fresh["compile"].state is R and fresh["confirm"].state is I


# ------------------------------------------------------------------------------------------- global status
def test_global_status_counts_only_what_passed():
    assert global_status(None).text == "NOT RUN"
    full = global_status(GuardView("passed", dict.fromkeys(CLAIMS, "passed")))
    assert full.text == "VERIFIED 4/4" and full.claim == "Global Optimality Certified"
    three = global_status(GuardView("passed", {**dict.fromkeys(CLAIMS[:3], "passed")}))   # optimality missing
    assert three.text == "VERIFIED 3/4 (optimality not assessed)" and three.claim == "Independent Agreement"


@pytest.mark.parametrize("verdict", ["passed", "failed", "not_assessed", "tampered", "something new"])
def test_no_combination_of_claims_rounds_up(verdict):
    for outcomes in itertools.product(("passed", "failed", "not_assessed", None), repeat=4):
        statuses = {c: o for c, o in zip(CLAIMS, outcomes) if o is not None}
        status = global_status(GuardView(verdict, statuses))
        assert status.passed == sum(o == "passed" for o in outcomes)
        assert len(status.unmet) == 4 - status.passed
        if status.label == "VERIFIED":
            assert verdict == "passed" and outcomes[0] == outcomes[1] == "passed"


def test_a_guard_pass_on_a_non_converged_result_is_not_verified():
    lenient = GuardView("passed", {"solver_converged": "failed", "constraints_satisfied": "passed",
                                   "independently_verified": "passed", "optimality_certified": "not_assessed"})
    status = global_status(lenient)
    assert status.label == "UNVERIFIED" and "convergence failed" in status.text


# --------------------------------------------------------------------------------------- running a sequence
@pytest.fixture
def session(tmp_path):
    return StudioSession(root=tmp_path / "runs", environ={}, scratch=tmp_path / "scratch")


def test_the_confirm_gate_stops_a_run_until_the_user_approves(session, tmp_path):
    runner = SequenceRunner(session, root=tmp_path / "robust")
    assert runner.run_inline() == sq.Next("compile", "blocked")                # no statement yet
    session.select_example("halfplane")
    assert runner.run_inline() == sq.Next("confirm", "gate")
    assert runner.states()["compile"].state is D and runner.states()["confirm"].state is R
    with pytest.raises(StageUnavailable, match="waits for the user"):
        runner.start("confirm")
    with pytest.raises(StageUnavailable, match="cannot start"):
        runner.start("solve.agent")
    assert session.confirmed is None and runner.global_status().text == "NOT RUN"


def test_the_default_sequence_runs_inline_to_a_verified_result(session, tmp_path):
    runner = SequenceRunner(session, root=tmp_path / "robust",
                            sequence=steps("compile", "confirm", "solve.agent", "verify.guard", "replay"))
    session.select_example("halfplane")
    assert runner.run_inline() == sq.Next("confirm", "gate")
    assert runner.run_inline(approve=True) == sq.Next(None, "done")
    assert {v.state for v in runner.states().values()} == {D}
    guard = runner.outputs[sq.REPORT]
    status = runner.global_status()
    assert status.label == "VERIFIED" and not status.stale
    assert status.passed == sum(guard.statuses[c] == "passed" for c in CLAIMS) >= 3
    run = runner.outputs[sq.RUN]
    assert run.kind == "agent" and (run.path / "studio.json").is_file()
    assert runner.outputs[sq.REPLAY].status == "EQUAL"

    session.edit_draft()                                       # the user changes the problem after the run
    session.set_cell("variables", 0, "upper", "8")
    states = runner.states()
    assert [states[k].state for k in ("compile", "confirm", "solve.agent", "verify.guard", "replay")] == \
           [D, S, S, S, S]
    assert runner.global_status().stale
    assert runner.run_inline() == sq.Next("confirm", "gate")
    assert runner.run_inline(approve=True) == sq.Next(None, "done")
    assert not runner.global_status().stale and runner.outputs[sq.RUN].path != run.path


def test_an_unverified_best_reads_unverified(session, tmp_path):
    runner = SequenceRunner(session, root=tmp_path / "robust")
    session.select_example("fc001")                         # no upper bounds: no alternate solver can check it
    runner.run_inline()
    assert runner.run_inline(approve=True) == sq.Next(None, "done")
    status = runner.global_status()
    assert status.label == "UNVERIFIED" and "independent check not assessed" in status.text


def test_a_failing_stage_stops_the_run_and_reads_failed(session, tmp_path):
    runner = SequenceRunner(session, root=tmp_path / "robust")
    session.set_prompt("Maximise the profit of my bakery.")       # the offline mock has no reply for this
    assert runner.run_inline() == sq.Next("compile", "failed")
    assert runner.states()["compile"].state is F and "bundled examples" in runner.records["compile"].note


def _robust_example():
    return json.loads(resources.files("orbitopt").joinpath("data", "robust", "two-supplier-sourcing.json")
                      .read_text(encoding="utf-8"))


def _robust_session(session):
    """The robust example as a Statement the offline mock compiles, and its uncertainty as a run spec."""
    doc = _robust_example()
    problem = doc["problem"]

    def pick(item, keys):
        return {**{k: item[k] for k in keys}, "source": "user"}

    draft = {"title": problem["title"],
             "variables": [pick(v, ("name", "kind", "lower", "upper", "unit")) for v in problem["variables"]],
             "parameters": [pick(p, ("name", "value", "unit")) for p in problem["parameters"]],
             "objectives": [pick(o, ("name", "expression", "sense", "unit")) for o in problem["objectives"]],
             "constraints": [pick(c, ("name", "expression", "sense", "rhs", "unit")) for c in problem["constraints"]]}
    # the deterministic statement only: the uncertainty is its own resource, and the compiler rightly asks about
    # stochastic wording such as the description's
    session.set_prompt("Buy at least 10 t of feedstock from a spot supplier (up to 6 t at 3.0 per t) and a "
                       "contract supplier (up to 8 t at 3.2 per t) at the least cost.")
    session.load_mock_replies([backend._compiler_reply(problem=draft)])
    return {"criterion": "expectation", "uncertain": doc["uncertainty"]["parameters"]}


def test_the_robust_variant_runs_inline_with_a_statistical_audit(session, tmp_path):
    from orbitopt.optimization.statistical_verification import VERIFICATION_VERDICTS, read_verification_artifact

    spec = _robust_session(session)
    setup = RobustSetup(spec, name="two-supplier", samples=64, saltelli=16, audit_samples=64)
    runner = SequenceRunner(session, root=tmp_path / "robust",
                            sequence=sq.offer(DEFAULT_SEQUENCE, BASE_RESOURCES | {sq.UNCERTAINTY}),
                            uncertainty=setup)
    assert runner.run_inline() == sq.Next("confirm", "gate")
    assert runner.run_inline(approve=True) == sq.Next(None, "done")
    assert {v.state for v in runner.states().values()} == {D}
    run = runner.outputs[sq.ROBUST_RUN]
    assert run.kind == "robust" and (run.path / "robust.json").is_file()
    status = runner.global_status()
    assert status.label == "VERIFIED" and status.passed == sum(
        runner.outputs[sq.REPORT].statuses.get(c) == "passed" for c in CLAIMS)
    artifact = read_verification_artifact(run.path / sq.STATISTICAL_FILE)
    assert artifact["status"] in VERIFICATION_VERDICTS
    assert artifact["status"] == runner.outputs[sq.STATISTICAL]["status"]


def test_a_robust_run_that_did_not_converge_is_never_verified(session, tmp_path):
    spec = _robust_session(session)
    setup = RobustSetup(spec, name="starved", samples=64, saltelli=16, budget=3000, audit_samples=64)
    runner = SequenceRunner(session, root=tmp_path / "robust",
                            sequence=steps("compile", "confirm", "solve.robust-pair", "verify.guard"),
                            uncertainty=setup)
    runner.run_inline()
    assert runner.run_inline(approve=True) == sq.Next(None, "done")
    guard = runner.outputs[sq.REPORT]
    assert guard.statuses["solver_converged"] != "passed"
    status = runner.global_status()
    assert status.label != "VERIFIED" and "convergence" in status.text


# ----------------------------------------------------------------------------------------------- no Qt
def test_the_engine_imports_no_qt():
    code = ("import sys; import orbitopt.viz.workbench.sequence\n"
            "print(sorted(m for m in sys.modules if m.split('.')[0] in ('PySide6', 'shiboken6')))\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO, timeout=120,
                         env={**os.environ, "PYTHONPATH": str(REPO / "src")})
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "[]"
