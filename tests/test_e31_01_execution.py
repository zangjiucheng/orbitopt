"""E31-01: the local execution seam (task #583).

Covers the guarantees callers used to re-implement (badly) with bare
``write_text`` / ``subprocess.run``: atomic publication under interrupted
writes, cancellation, artifact identity, idempotent retries, replay of a
verified artifact, resumption from a killed (``running``) attempt and from
checkpoints, and crossenv plan resume.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from orbitopt.runtime.execution import (CancelledError, CancellationToken, ExecutionError,
                                JobRecord, JobStatus, artifact_id, atomic_write_bytes,
                                atomic_write_json, atomic_write_text, canonical_digest,
                                load_record, run_command, run_job, verify_job)

REPO = Path(__file__).resolve().parents[1]


class TestAtomicWrites:
    def test_roundtrip_and_overwrite(self, tmp_path):
        p = atomic_write_text(tmp_path / "a.json", "one")
        assert p.read_text() == "one"
        atomic_write_text(p, "two")
        assert p.read_text() == "two"

    def test_interrupted_write_preserves_previous_destination(self, tmp_path):
        p = atomic_write_text(tmp_path / "a.txt", "good")
        def crash(tmp, dest):
            assert tmp.read_bytes() == b"partial"  # temp was fully written
            raise OSError("simulated crash before replace")
        with pytest.raises(OSError, match="simulated crash"):
            atomic_write_bytes(p, b"partial", _fault_hook=crash)
        assert p.read_text() == "good"
        assert [x for x in tmp_path.iterdir() if ".tmp-" in x.name] == []

    def test_failed_replace_leaves_no_temp_and_preserves_destination(self, tmp_path, monkeypatch):
        p = atomic_write_text(tmp_path / "a.txt", "good")
        real_replace = os.replace
        def boom(src, dst):
            raise OSError("replace failed")
        monkeypatch.setattr(os, "replace", boom)
        try:
            with pytest.raises(OSError, match="replace failed"):
                atomic_write_text(p, "new")
        finally:
            monkeypatch.setattr(os, "replace", real_replace)
        assert p.read_text() == "good"
        assert [x for x in tmp_path.iterdir() if ".tmp-" in x.name] == []

    def test_interrupted_first_write_leaves_no_destination(self, tmp_path):
        def crash(tmp, dest):
            raise OSError("crash")
        with pytest.raises(OSError):
            atomic_write_bytes(tmp_path / "new.bin", b"x", _fault_hook=crash)
        assert not (tmp_path / "new.bin").exists()
        assert list(tmp_path.iterdir()) == []

    def test_atomic_write_json(self, tmp_path):
        p = atomic_write_json(tmp_path / "d" / "doc.json", {"b": 1, "a": 2}, indent=1, sort_keys=True)
        assert json.loads(p.read_text()) == {"a": 2, "b": 1}

    def test_atomic_write_json_rejects_non_finite_floats(self, tmp_path):
        p = atomic_write_json(tmp_path / "doc.json", {"ok": 1})
        with pytest.raises(ValueError):
            atomic_write_json(p, {"bad": float("nan")})
        assert json.loads(p.read_text()) == {"ok": 1}


class TestIdentity:
    def test_artifact_id_is_deterministic_and_keyed(self):
        a = artifact_id(kind="k", schema_version="1.0", idempotency_key="job-1")
        assert a == artifact_id(kind="k", schema_version="1.0", idempotency_key="job-1")
        assert a != artifact_id(kind="k", schema_version="1.0", idempotency_key="job-2")
        assert a != artifact_id(kind="k", schema_version="2.0", idempotency_key="job-1")
        assert a != artifact_id(kind="k", schema_version="1.0", idempotency_key="job-1",
                               input_digest="sha256:abc")
        assert a.startswith("sha256:")

    def test_canonical_digest_ignores_mapping_order(self):
        assert canonical_digest({"b": [1, 2], "a": 1}) == canonical_digest({"a": 1, "b": (1, 2)})


class TestRunJob:
    def test_success_persists_completed_record_and_artifact(self, tmp_path):
        rec = run_job(lambda ctx: {"answer": 42}, workdir=tmp_path, idempotency_key="k1")
        assert rec.status is JobStatus.COMPLETED and rec.attempt == 1
        assert json.loads((tmp_path / "artifact.json").read_text()) == {"answer": 42}
        assert verify_job(tmp_path)["valid"] is True
        assert load_record(tmp_path) == rec

    def test_replay_does_not_rerun_verified_artifact(self, tmp_path):
        calls = []
        def work(ctx):
            calls.append(ctx.attempt)
            return f"run-{len(calls)}"
        run_job(work, workdir=tmp_path, idempotency_key="k1")
        rec = run_job(work, workdir=tmp_path, idempotency_key="k1")
        assert calls == [1] and rec.attempt == 1
        assert (tmp_path / "artifact.json").read_text() == "run-1"

    def test_tampered_artifact_is_rerun_and_repaired(self, tmp_path):
        calls = []
        run_job(lambda ctx: calls.append(1) or {"v": 1}, workdir=tmp_path, idempotency_key="k1")
        (tmp_path / "artifact.json").write_text('{"v": 999}')
        assert verify_job(tmp_path)["valid"] is False
        rec = run_job(lambda ctx: calls.append(2) or {"v": 1}, workdir=tmp_path, idempotency_key="k1")
        assert calls == [1, 2] and rec.attempt == 2 and verify_job(tmp_path)["valid"] is True

    def test_missing_artifact_is_rerun(self, tmp_path):
        run_job(lambda ctx: "x", workdir=tmp_path, idempotency_key="k1")
        (tmp_path / "artifact.json").unlink()
        assert run_job(lambda ctx: "y", workdir=tmp_path, idempotency_key="k1").attempt == 2

    def test_failed_job_retries_idempotently(self, tmp_path):
        attempts = []
        def work(ctx):
            attempts.append(ctx.attempt)
            if len(attempts) == 1:
                raise RuntimeError("transient")
            return "ok"
        with pytest.raises(RuntimeError, match="transient"):
            run_job(work, workdir=tmp_path, idempotency_key="k1")
        assert load_record(tmp_path).status is JobStatus.FAILED
        rec = run_job(work, workdir=tmp_path, idempotency_key="k1")
        assert attempts == [1, 2] and rec.status is JobStatus.COMPLETED

    def test_interrupted_running_record_resumes(self, tmp_path):
        # Simulate a process killed after the running commit point: a
        # record stuck in `running`, no artifact.
        aid = artifact_id(kind="job", schema_version="1.0", idempotency_key="k1")
        rec = JobRecord(artifact_id=aid, kind="job", schema_version="1.0",
                        idempotency_key="k1", artifact_name="artifact.json", attempt=1)
        rec = rec.transition(JobStatus.RUNNING)
        atomic_write_json(tmp_path / "execution-record.json", rec.to_dict(), indent=1, sort_keys=True)
        out = run_job(lambda ctx: "recovered", workdir=tmp_path, idempotency_key="k1")
        assert out.attempt == 2 and out.status is JobStatus.COMPLETED
        assert (tmp_path / "artifact.json").read_text() == "recovered"

    def test_checkpoint_resumes_after_failure(self, tmp_path):
        def work(ctx):
            done = ctx.load_checkpoint("phase-1")
            if done is None:
                ctx.checkpoint("phase-1", {"half": True})
                raise RuntimeError("died after checkpoint")
            return {"resumed_from": done}
        with pytest.raises(RuntimeError):
            run_job(work, workdir=tmp_path, idempotency_key="k1")
        rec = run_job(work, workdir=tmp_path, idempotency_key="k1")
        assert rec.attempt == 2
        assert json.loads((tmp_path / "artifact.json").read_text()) == {"resumed_from": {"half": True}}

    def test_different_key_in_same_workdir_is_refused(self, tmp_path):
        run_job(lambda ctx: "x", workdir=tmp_path, idempotency_key="k1")
        with pytest.raises(ExecutionError, match="one job identity"):
            run_job(lambda ctx: "y", workdir=tmp_path, idempotency_key="k2")

    def test_different_artifact_name_in_same_workdir_is_refused(self, tmp_path):
        run_job(lambda ctx: "x", workdir=tmp_path, idempotency_key="k1", artifact_name="a.json")
        with pytest.raises(ExecutionError, match="artifact_name"):
            run_job(lambda ctx: "y", workdir=tmp_path, idempotency_key="k1", artifact_name="b.json")
        assert verify_job(tmp_path)["valid"] is True

    @pytest.mark.parametrize("bad_name", [
        "", ".", "..", "../escape.json", "/etc/passwd", "sub/a.json",
        "sub\\a.json", "bad\x00.json", "execution-record.json",
    ])
    def test_invalid_artifact_name_is_refused(self, tmp_path, bad_name):
        with pytest.raises(ExecutionError, match="artifact_name"):
            run_job(lambda ctx: "x", workdir=tmp_path, idempotency_key="k1", artifact_name=bad_name)

    def test_corrupted_or_tampered_records_raise_execution_error(self, tmp_path):
        for payload in ("[]", "null", '{"kind": "orbitopt.execution.record", "schema_version": "1.0"}'):
            (tmp_path / "execution-record.json").write_text(payload, encoding="utf-8")
            with pytest.raises(ExecutionError):
                load_record(tmp_path)
        rec = run_job(lambda ctx: "x", workdir=tmp_path / "good", idempotency_key="k1")
        doc = rec.to_dict()
        doc["idempotency_key"] = "tampered"  # artifact_id no longer matches fields
        (tmp_path / "good" / "execution-record.json").write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(ExecutionError, match="artifact_id"):
            load_record(tmp_path / "good")
        doc2 = rec.to_dict()
        doc2["attempt"] = True  # bool is not a valid attempt int
        (tmp_path / "good" / "execution-record.json").write_text(json.dumps(doc2), encoding="utf-8")
        with pytest.raises(ExecutionError, match="attempt"):
            load_record(tmp_path / "good")

    def test_non_finite_json_result_is_refused(self, tmp_path):
        with pytest.raises(ValueError):
            run_job(lambda ctx: {"x": float("nan")}, workdir=tmp_path, idempotency_key="nan-1")
        assert load_record(tmp_path).status is JobStatus.FAILED
        assert not (tmp_path / "artifact.json").exists()

    def test_corrupted_checkpoint_raises_execution_error(self, tmp_path):
        ckpt_dir = tmp_path / "checkpoints"
        ckpt_dir.mkdir(parents=True)
        (ckpt_dir / "bad.json").write_text("{corrupt", encoding="utf-8")
        with pytest.raises(ExecutionError, match="unreadable checkpoint"):
            run_job(lambda ctx: ctx.load_checkpoint("bad"), workdir=tmp_path, idempotency_key="k1")


class TestCancellation:
    def test_cancel_before_start_records_cancelled(self, tmp_path):
        token = CancellationToken()
        token.cancel()
        with pytest.raises(CancelledError):
            run_job(lambda ctx: "x", workdir=tmp_path, idempotency_key="k1", token=token)
        assert load_record(tmp_path).status is JobStatus.CANCELLED
        assert not (tmp_path / "artifact.json").exists()
        # Re-attempting an already-cancelled job with a cancelled token still raises CancelledError.
        with pytest.raises(CancelledError):
            run_job(lambda ctx: "x", workdir=tmp_path, idempotency_key="k1", token=token)
        assert load_record(tmp_path).status is JobStatus.CANCELLED

    def test_cancel_before_rerun_of_tampered_completed_job(self, tmp_path):
        run_job(lambda ctx: "good", workdir=tmp_path, idempotency_key="k1")
        (tmp_path / "artifact.json").write_text("tampered", encoding="utf-8")
        token = CancellationToken()
        token.cancel()
        with pytest.raises(CancelledError):
            run_job(lambda ctx: "repaired", workdir=tmp_path, idempotency_key="k1", token=token)
        assert load_record(tmp_path).status is JobStatus.CANCELLED

    def test_work_checking_token_is_cancelled_without_artifact(self, tmp_path):
        token = CancellationToken()
        def work(ctx):
            token.cancel()
            ctx.raise_if_cancelled()
            return "never"
        with pytest.raises(CancelledError):
            run_job(work, workdir=tmp_path, idempotency_key="k1", token=token)
        assert load_record(tmp_path).status is JobStatus.CANCELLED
        assert not (tmp_path / "artifact.json").exists()

    def test_threading_event_accepted_as_cancel_event(self):
        event = threading.Event()
        event.set()
        proc = run_command([sys.executable, "-c", "import time; time.sleep(30)"],
                           cancel_event=event, terminate_grace=2)
        assert proc.returncode == 130

    def test_run_command_cancels_long_child(self):
        event = threading.Event()
        timer = threading.Timer(0.3, event.set)
        started = time.monotonic()
        timer.start()
        try:
            proc = run_command([sys.executable, "-c", "import time; time.sleep(30)"],
                               cancel_event=event, terminate_grace=2)
        finally:
            timer.cancel()
        assert proc.returncode == 130
        assert time.monotonic() - started < 10

    def test_run_command_timeout(self):
        proc = run_command([sys.executable, "-c", "import time; time.sleep(30)"],
                           timeout=0.3, terminate_grace=2)
        assert proc.returncode == 124

    def test_run_command_normal_exit(self):
        proc = run_command([sys.executable, "-c", "print('hi')"])
        assert proc.returncode == 0 and proc.stdout.strip() == "hi"

    def test_run_command_precancelled_does_not_spawn_child(self, tmp_path):
        marker = tmp_path / "spawned.txt"
        event = threading.Event()
        event.set()
        proc = run_command(
            [sys.executable, "-c", f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')"],
            cancel_event=event,
        )
        assert proc.returncode == 130
        assert not marker.exists()

    def test_run_command_kills_process_group_with_grandchild(self):
        event = threading.Event()
        timer = threading.Timer(0.25, event.set)
        script = (
            "import subprocess, sys, time; "
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
            "time.sleep(30)"
        )
        started = time.monotonic()
        timer.start()
        try:
            proc = run_command([sys.executable, "-c", script],
                               cancel_event=event, terminate_grace=1.5)
        finally:
            timer.cancel()
        assert proc.returncode == 130
        assert time.monotonic() - started < 5.0

    def test_run_command_rejects_invalid_timing_params(self):
        with pytest.raises(ExecutionError):
            run_command([sys.executable, "-c", "pass"], poll_interval=0)
        with pytest.raises(ExecutionError):
            run_command([sys.executable, "-c", "pass"], timeout=-1)
        with pytest.raises(ExecutionError):
            run_command([sys.executable, "-c", "pass"], terminate_grace=float("nan"))


class TestCrossenvResume:
    """A plan re-run reuses stages whose sealed exchange still verifies."""

    def _seal_stage(self, out: Path, stage_id: str, *, runner: str = "ascent", env_label: str = "a"):
        from orbitopt.crossenv.envelope import write_envelope
        from orbitopt.crossenv.stages import _write_json

        stage_dir = out / stage_id
        exchange = stage_dir / "exchange"
        exchange.mkdir(parents=True, exist_ok=True)
        _write_json(exchange / "reports" / "report.json",
                    {"kind": "orbitopt.crossenv.report", "schema_version": "1.0", "report": {}})
        write_envelope(exchange, stage=stage_id, runner=runner, env_label=env_label,
                       payloads=[{"name": "report", "type": "report", "schema_version": "1.0",
                                  "report_kind": "orbitopt.crossenv.report",
                                  "path": "reports/report.json", "digest_kind": "file"}])
        _write_json(stage_dir / "stage-report.json",
                    {"kind": "orbitopt.crossenv.stage-report", "schema_version": "1.0",
                     "stage": stage_id, "runner": runner, "env": env_label,
                     "status": "completed", "mission_ok": True, "summary": "ok",
                     "failed_checks": [], "payloads": ["report"]})

    def _plan_file(self, tmp_path):
        import yaml
        doc = {"kind": "orbitopt.crossenv.plan", "schema_version": "1.0",
               "mission": {"id": "t"},
               "scenario": "src/orbitopt/data/mission_two_stage_leo_recovery.yaml",
               "environments": {"a": sys.executable},
               "stages": [{"id": "s1", "runner": "ascent", "env": "a"},
                          {"id": "s2", "runner": "recovery", "env": "a", "consumes": ["s1"]}]}
        path = tmp_path / "plan.yaml"
        path.write_text(yaml.safe_dump(doc), encoding="utf-8")
        return path

    def test_verified_stage_is_resumed_not_rerun(self, tmp_path, monkeypatch):
        import orbitopt.crossenv.orchestrator as orch
        from orbitopt.crossenv import qualification

        out = tmp_path / "out"
        self._seal_stage(out, "s1")
        calls = []
        def fake_run(plan, stage, out_dir, resolved, **kw):
            calls.append(stage.id)
            self._seal_stage(Path(out_dir), stage.id)
            return subprocess.CompletedProcess([], 0, "", "")
        monkeypatch.setattr(orch, "run_stage_subprocess", fake_run)
        monkeypatch.setattr(qualification, "joint_qualification",
                            lambda **kw: {"verdict": "passed", "problems": [],
                                          "physical_mission_verdict": "passed",
                                          "qualification": {"independently_verified": True}})
        report = orch.run_plan(self._plan_file(tmp_path), out=out, verbose=False)
        assert calls == ["s2"], "verified s1 must be resumed, only s2 runs"
        assert report["stages"][0].get("resumed") is True
        assert report["stages"][0]["status"] == "completed"
        assert json.loads((out / "crossenv.mission-report.json").read_text())["overall"]["status"] == "ok"

    def test_tampered_stage_is_not_resumed(self, tmp_path, monkeypatch):
        import orbitopt.crossenv.orchestrator as orch
        from orbitopt.crossenv import qualification

        out = tmp_path / "out"
        self._seal_stage(out, "s1")
        (out / "s1" / "exchange" / "reports" / "report.json").write_text('{"tampered": true}')
        calls = []
        def fake_run(plan, stage, out_dir, resolved, **kw):
            calls.append(stage.id)
            self._seal_stage(Path(out_dir), stage.id)
            return subprocess.CompletedProcess([], 0, "", "")
        monkeypatch.setattr(orch, "run_stage_subprocess", fake_run)
        monkeypatch.setattr(qualification, "joint_qualification",
                            lambda **kw: {"verdict": "passed", "problems": [],
                                          "physical_mission_verdict": "passed",
                                          "qualification": {"independently_verified": True}})
        orch.run_plan(self._plan_file(tmp_path), out=out, verbose=False)
        assert calls == ["s1", "s2"]

    def test_cancelled_plan_marks_remaining_stages(self, tmp_path, monkeypatch):
        import orbitopt.crossenv.orchestrator as orch
        from orbitopt.crossenv import qualification

        monkeypatch.setattr(orch, "run_stage_subprocess",
                            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not run")))
        monkeypatch.setattr(qualification, "joint_qualification",
                            lambda **kw: {"verdict": "failed", "problems": ["cancelled"],
                                          "physical_mission_verdict": "failed",
                                          "qualification": {"independently_verified": False}})
        event = threading.Event()
        event.set()
        report = orch.run_plan(self._plan_file(tmp_path), out=tmp_path / "out",
                               verbose=False, cancel_event=event)
        assert [s["status"] for s in report["stages"]] == ["cancelled", "cancelled"]
        assert report["overall"]["status"] == "failed"

    def test_downstream_stage_is_not_resumed_when_upstream_reruns(self, tmp_path, monkeypatch):
        import orbitopt.crossenv.orchestrator as orch
        from orbitopt.crossenv import qualification

        out = tmp_path / "out"
        self._seal_stage(out, "s1", runner="ascent", env_label="a")
        self._seal_stage(out, "s2", runner="recovery", env_label="a")
        # Tamper s1; s2 is untouched on disk, but consumes s1 so s2 MUST also re-run.
        (out / "s1" / "exchange" / "reports" / "report.json").write_text('{"tampered": true}')
        calls = []
        def fake_run(plan, stage, out_dir, resolved, **kw):
            calls.append(stage.id)
            self._seal_stage(Path(out_dir), stage.id, runner=stage.runner, env_label=stage.env)
            return subprocess.CompletedProcess([], 0, "", "")
        monkeypatch.setattr(orch, "run_stage_subprocess", fake_run)
        monkeypatch.setattr(qualification, "joint_qualification",
                            lambda **kw: {"verdict": "passed", "problems": [],
                                          "physical_mission_verdict": "passed",
                                          "qualification": {"independently_verified": True}})
        orch.run_plan(self._plan_file(tmp_path), out=out, verbose=False)
        assert calls == ["s1", "s2"]

    def test_runner_mismatch_and_corrupt_stage_report_are_not_resumed(self, tmp_path, monkeypatch):
        import orbitopt.crossenv.orchestrator as orch
        from orbitopt.crossenv import qualification

        out = tmp_path / "out"
        self._seal_stage(out, "s1", runner="recovery", env_label="a")  # plan expects ascent
        calls = []
        def fake_run(plan, stage, out_dir, resolved, **kw):
            calls.append(stage.id)
            self._seal_stage(Path(out_dir), stage.id, runner=stage.runner, env_label=stage.env)
            return subprocess.CompletedProcess([], 0, "", "")
        monkeypatch.setattr(orch, "run_stage_subprocess", fake_run)
        monkeypatch.setattr(qualification, "joint_qualification",
                            lambda **kw: {"verdict": "passed", "problems": [],
                                          "physical_mission_verdict": "passed",
                                          "qualification": {"independently_verified": True}})
        orch.run_plan(self._plan_file(tmp_path), out=out, verbose=False)
        assert calls == ["s1", "s2"]

        # Corrupt stage-report.json on s1 must trigger clean rerun instead of JSONDecodeError crash.
        (out / "s1" / "stage-report.json").write_text("{broken", encoding="utf-8")
        calls.clear()
        orch.run_plan(self._plan_file(tmp_path), out=out, verbose=False)
        assert calls == ["s1", "s2"]

    def test_failed_rerun_does_not_inherit_stale_exchange(self, tmp_path, monkeypatch):
        import orbitopt.crossenv.orchestrator as orch
        from orbitopt.crossenv import qualification

        out = tmp_path / "out"
        self._seal_stage(out, "s1", runner="ascent", env_label="a")
        def failing_run(plan, stage, out_dir, resolved, **kw):
            return subprocess.CompletedProcess([], 2, "", "boom")
        monkeypatch.setattr(orch, "run_stage_subprocess", failing_run)
        monkeypatch.setattr(qualification, "joint_qualification",
                            lambda **kw: {"verdict": "failed", "problems": ["stage failed"],
                                          "physical_mission_verdict": "failed",
                                          "qualification": {"independently_verified": False}})
        report = orch.run_plan(self._plan_file(tmp_path), out=out, verbose=False, resume=False)
        assert report["stages"][0]["status"] == "failed"
        assert "exchange_digest" not in report["stages"][0]
        assert report["overall"]["status"] == "failed"

    def test_midflight_cancel_marks_stage_cancelled(self, tmp_path, monkeypatch):
        import orbitopt.crossenv.orchestrator as orch
        from orbitopt.crossenv import qualification

        event = threading.Event()
        def cancel_midflight(plan, stage, out_dir, resolved, **kw):
            event.set()
            return subprocess.CompletedProcess([], 130, "", "cancelled")
        monkeypatch.setattr(orch, "run_stage_subprocess", cancel_midflight)
        monkeypatch.setattr(qualification, "joint_qualification",
                            lambda **kw: {"verdict": "failed", "problems": ["cancelled"],
                                          "physical_mission_verdict": "failed",
                                          "qualification": {"independently_verified": False}})
        report = orch.run_plan(self._plan_file(tmp_path), out=tmp_path / "out",
                               verbose=False, cancel_event=event)
        assert [s["status"] for s in report["stages"]] == ["cancelled", "cancelled"]
        assert report["overall"]["status"] == "failed"

    def test_read_envelope_rejects_path_traversal(self, tmp_path):
        from orbitopt.crossenv.envelope import CrossEnvError, read_envelope

        out = tmp_path / "out"
        self._seal_stage(out, "s1")
        manifest = out / "s1" / "exchange" / "exchange.json"
        doc = json.loads(manifest.read_text(encoding="utf-8"))
        doc["payloads"][0]["path"] = "reports/../../escape.json"
        manifest.write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(CrossEnvError, match="stay inside"):
            read_envelope(out / "s1" / "exchange")
