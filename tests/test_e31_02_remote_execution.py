"""E31-02: remote execution only when demand is established (task #584).

The gate is the point: capacity math and demand assessment are pure and
deterministic; qualification (parity, retry, idempotent replay,
cancellation) runs through a real subprocess transport reusing the E31-01
seam on the worker side, and is refused -- with a retained negative
report -- when demand is not justified.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

import orbitopt

from orbitopt.runtime.execution import (
    CancelledError, CancellationToken, ExecutionError, JobStatus,
    content_digest, load_record, run_job,
)
from orbitopt.runtime.execution_remote import (
    CapacityReport, DemandCriteria, RemoteExecutionError, RemoteRequest, RemoteResult,
    RemoteTransportError, SubprocessTransport, _verify_remote_result, assess_demand,
    make_work, measure_local_capacity, qualify_remote, run_remote_job,
)


def _justified_assessment():
    cap = CapacityReport(service_times=(0.1, 0.1, 0.1), workers_available=2, arrival_rate=20.0)
    assessment = assess_demand(cap, queue_wait_s=[0.2, 0.3, 0.25])
    assert assessment.justified
    return assessment


class TestCapacityAndDemand:
    def test_capacity_math(self):
        cap = CapacityReport(service_times=(0.1, 0.2, 0.3), workers_available=2, arrival_rate=10.0)
        assert cap.mean_service_s == pytest.approx(0.2)
        assert cap.p95_service_s == pytest.approx(0.29)
        assert cap.throughput_jobs_per_s == pytest.approx(10.0)
        assert cap.utilization == pytest.approx(1.0)
        assert cap.required_workers() == 3  # ceil(10 * 0.2 / 0.8)
        assert cap.backlog_rate == pytest.approx(0.0)

    def test_backlog_rate_when_arrivals_exceed_service(self):
        cap = CapacityReport(service_times=(0.5,), workers_available=1, arrival_rate=4.0)
        assert cap.backlog_rate == pytest.approx(2.0)  # 4 in, 2/s served

    def test_low_utilization_is_not_justified(self):
        cap = CapacityReport(service_times=(0.1,), workers_available=8, arrival_rate=1.0)
        assessment = assess_demand(cap, queue_wait_s=[1.0])
        assert not assessment.justified
        assert any("utilization" in r for r in assessment.reasons)

    def test_no_queue_wait_samples_is_not_justified_even_when_saturated(self):
        cap = CapacityReport(service_times=(0.1,), workers_available=1, arrival_rate=20.0)
        assert not assess_demand(cap).justified

    def test_short_queue_waits_are_not_justified(self):
        cap = CapacityReport(service_times=(1.0,), workers_available=1, arrival_rate=2.0)
        assert not assess_demand(cap, queue_wait_s=[0.01]).justified

    def test_criteria_out_of_range_rejected(self):
        with pytest.raises(Exception):
            DemandCriteria(min_utilization=1.5)

    def test_measure_local_capacity_times_real_runs(self):
        cap = measure_local_capacity(jobs=2, workers_available=4, arrival_rate=0.0, n=10_000)
        assert len(cap.service_times) == 2 and all(t > 0 for t in cap.service_times)
        assert cap.workers_available == 4

    def test_nan_inf_negative_and_zero_workers_are_refused(self):
        with pytest.raises(ExecutionError):
            CapacityReport(service_times=(float("nan"),), workers_available=1, arrival_rate=1.0)
        with pytest.raises(ExecutionError):
            CapacityReport(service_times=(float("inf"),), workers_available=1, arrival_rate=1.0)
        with pytest.raises(ExecutionError):
            CapacityReport(service_times=(0.1,), workers_available=1, arrival_rate=float("nan"))
        with pytest.raises(ExecutionError):
            CapacityReport(service_times=(0.1,), workers_available=1, arrival_rate=float("inf"))
        with pytest.raises(ExecutionError):
            measure_local_capacity(jobs=1, workers_available=0, n=10)
        cap = CapacityReport(service_times=(0.1,), workers_available=1, arrival_rate=10.0)
        for bad_wait in ([float("nan")], [float("inf")], [-0.5], [True]):
            with pytest.raises(ExecutionError):
                assess_demand(cap, queue_wait_s=bad_wait)
        with pytest.raises(ExecutionError):
            make_work("sleep", {"seconds": float("nan")})
        with pytest.raises(ExecutionError):
            make_work("sleep", {"seconds": True})


class TestRemoteJob:
    def test_parity_with_local_run(self, tmp_path):
        req = RemoteRequest(spec="sum-squares", params={"n": 1000}, idempotency_key="parity-1")
        local = run_job(make_work(req.spec, req.params), workdir=tmp_path / "local",
                        idempotency_key=req.idempotency_key, kind=req.kind,
                        schema_version=req.schema_version, artifact_name=req.artifact_name,
                        input_digest=req.input_digest)
        remote = run_remote_job(req, SubprocessTransport(tmp_path / "worker"),
                                sleeper=lambda _: None)
        assert remote.record["artifact_id"] == local.artifact_id
        assert remote.record["artifact_digest"] == local.artifact_digest
        assert remote.artifact_bytes == (tmp_path / "local" / "artifact.json").read_bytes()

    def test_retry_on_transient_submit_failure_reuses_key_and_runs_once(self, tmp_path):
        class Flaky:
            def __init__(self, inner):
                self.inner, self.failures, self.submissions = inner, 2, 0
            def submit(self, request):
                self.submissions += 1
                if self.submissions <= self.failures:
                    raise RemoteTransportError("transient")
                return self.inner.submit(request)
            def wait(self, handle, **kw):
                return self.inner.wait(handle, **kw)
            def cancel(self, handle):
                return self.inner.cancel(handle)

        req = RemoteRequest(spec="sum-squares", params={"n": 10}, idempotency_key="retry-1")
        flaky = Flaky(SubprocessTransport(tmp_path / "worker"))
        result = run_remote_job(req, flaky, max_attempts=3, sleeper=lambda _: None)
        assert flaky.submissions == 3 and result.record["attempt"] == 1

    def test_resubmit_of_completed_key_replays(self, tmp_path):
        req = RemoteRequest(spec="sum-squares", params={"n": 10}, idempotency_key="replay-1")
        transport = SubprocessTransport(tmp_path / "worker")
        first = run_remote_job(req, transport, sleeper=lambda _: None)
        second = run_remote_job(req, transport, sleeper=lambda _: None)
        assert second.record["attempt"] == 1
        assert second.artifact_bytes == first.artifact_bytes

    def test_exhausted_retries_propagate_transport_error(self, tmp_path):
        class AlwaysDown:
            def submit(self, request):
                raise RemoteTransportError("down")
            def wait(self, handle, **kw):  # pragma: no cover
                raise AssertionError("unreachable")
            def cancel(self, handle):  # pragma: no cover
                pass

        with pytest.raises(RemoteTransportError):
            run_remote_job(RemoteRequest(spec="sum-squares", params={"n": 1},
                                         idempotency_key="down-1"),
                           AlwaysDown(), max_attempts=2, sleeper=lambda _: None)

    def test_cancellation_publishes_no_artifact(self, tmp_path):
        worker_root = tmp_path / "worker"
        req = RemoteRequest(spec="sleep", params={"seconds": 30.0}, idempotency_key="cancel-1")
        token = CancellationToken()
        timer = threading.Timer(0.3, token.cancel)
        started = time.monotonic()
        timer.start()
        try:
            with pytest.raises(CancelledError):
                run_remote_job(req, SubprocessTransport(worker_root), token=token)
        finally:
            timer.cancel()
        assert time.monotonic() - started < 10
        workdir = worker_root / req.artifact_id.removeprefix("sha256:")
        assert not (workdir / "artifact.json").exists()
        rec = load_record(workdir)
        if rec is not None:
            assert rec.status is JobStatus.CANCELLED
            assert [p for p in workdir.iterdir() if p.name.startswith(".staging-")] == []

    def test_cancellation_after_worker_starts_records_cancelled_and_cleans_staging(self, tmp_path):
        worker_root = tmp_path / "worker"
        req = RemoteRequest(spec="sleep", params={"seconds": 30.0}, idempotency_key="cancel-started-1")
        workdir = worker_root / req.artifact_id.removeprefix("sha256:")
        token = CancellationToken()

        def cancel_once_running():
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                if (workdir / "execution-record.json").is_file():
                    break
                time.sleep(0.02)
            token.cancel()

        watcher = threading.Thread(target=cancel_once_running, daemon=True)
        started = time.monotonic()
        watcher.start()
        try:
            with pytest.raises(CancelledError):
                run_remote_job(req, SubprocessTransport(worker_root), token=token)
        finally:
            watcher.join(timeout=5.0)
        assert time.monotonic() - started < 10.0
        assert not (workdir / "artifact.json").exists()
        rec = load_record(workdir)
        assert rec is not None and rec.status is JobStatus.CANCELLED
        assert [p for p in workdir.iterdir() if p.name.startswith(".staging-")] == []

    @pytest.mark.parametrize("bad_name", [
        "", ".", "..", "../escape.json", "/tmp/escape.json", "a/b.json", "execution-record.json",
    ])
    def test_remote_request_rejects_invalid_artifact_name(self, bad_name):
        with pytest.raises(ExecutionError, match="artifact_name"):
            RemoteRequest(spec="sum-squares", params={"n": 1}, idempotency_key="bad-1",
                          artifact_name=bad_name)

    def test_worker_main_rejects_path_traversal_payload(self, tmp_path):
        bad_req = {
            "spec": "sum-squares", "params": {"n": 1}, "idempotency_key": "evil-1",
            "artifact_name": "../../escape.json",
        }
        proc = subprocess.run(
            [sys.executable, "-m", "orbitopt.runtime.execution_remote", "--worker", str(tmp_path / "w")],
            input=json.dumps(bad_req) + "\n", capture_output=True, text=True, check=True,
        )
        reply = json.loads(proc.stdout.strip().splitlines()[-1])
        assert reply["status"] == "failed"
        assert "artifact_name" in reply["error"]
        assert not (tmp_path / "escape.json").exists()

    @pytest.mark.skipif(os.name != "posix", reason="the stand-in interpreter is a shell script")
    @pytest.mark.parametrize("prior", [None, "/elsewhere"])
    def test_worker_process_can_import_this_orbitopt(self, tmp_path, monkeypatch, prior):
        # Without it the worker runs whichever orbitopt is installed, or none.
        if prior is None:
            monkeypatch.delenv("PYTHONPATH", raising=False)
        else:
            monkeypatch.setenv("PYTHONPATH", prior)
        fake_python = tmp_path / "python"
        fake_python.write_text('#!/bin/sh\ncat > /dev/null\nprintf %s "$PYTHONPATH"\n', encoding="utf-8")
        fake_python.chmod(0o755)
        proc = SubprocessTransport(tmp_path / "w", python=str(fake_python)).submit(
            RemoteRequest(spec="sum-squares", params={"n": 1}, idempotency_key="path-1"))
        with proc:  # submit() already closed stdin, so communicate() would raise
            out = proc.stdout.read()
        src_dir = str(Path(orbitopt.__file__).resolve().parents[1])
        assert out.split(os.pathsep) == [src_dir] + ([prior] if prior else [])

    def test_subprocess_transport_does_not_deadlock_on_large_output(self, tmp_path):
        # Emit >128 KiB (>64 KiB Linux pipe buffer) on stdout to prove wait() drains concurrently.
        payload = b"x" * 150_000
        script = (
            "import base64, json; "
            f"data = b'x' * {len(payload)}; "
            "print(json.dumps({'status': 'completed', 'artifact_b64': base64.b64encode(data).decode('ascii')}))"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", script],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        transport = SubprocessTransport(tmp_path / "worker")
        started = time.monotonic()
        res = transport.wait(proc)
        assert time.monotonic() - started < 10.0
        assert res.status == "completed" and res.artifact_bytes == payload

    def test_empty_artifact_roundtrips_and_verifies(self, tmp_path):
        req = RemoteRequest(spec="sum-squares", params={"n": 0}, idempotency_key="empty-1")
        rec = run_job(lambda ctx: b"", workdir=tmp_path / "local",
                      idempotency_key=req.idempotency_key, kind=req.kind,
                      schema_version=req.schema_version, artifact_name=req.artifact_name,
                      input_digest=req.input_digest)
        wire = {"status": "completed", "record": rec.to_dict(),
                "artifact_b64": base64.b64encode(b"").decode("ascii")}
        parsed = RemoteResult.from_dict(wire)
        assert parsed.artifact_bytes == b""
        _verify_remote_result(req, parsed)

    def test_retry_cleans_up_failed_wait_handle_and_respects_cancelled_status(self):
        cancelled_handles: list[str] = []

        class FlakyWaitTransport:
            def __init__(self):
                self.calls = 0

            def submit(self, request):
                self.calls += 1
                return f"handle-{self.calls}"

            def wait(self, handle, **kw):
                if self.calls == 1:
                    raise RemoteTransportError("dropped connection")
                return RemoteResult(status="cancelled", error="cancelled remotely")

            def cancel(self, handle):
                cancelled_handles.append(handle)

        req = RemoteRequest(spec="sum-squares", params={"n": 1}, idempotency_key="rw-1")
        with pytest.raises(CancelledError, match="cancelled remotely"):
            run_remote_job(req, FlakyWaitTransport(), max_attempts=3, sleeper=lambda _: None)
        assert cancelled_handles == ["handle-1"]

    def test_verify_remote_result_rejects_mismatched_artifact_name_or_digest(self, tmp_path):
        req = RemoteRequest(spec="sum-squares", params={"n": 2}, idempotency_key="v-1",
                            artifact_name="expected.json")
        rec = run_job(lambda ctx: b"ok", workdir=tmp_path / "local",
                      idempotency_key=req.idempotency_key, kind=req.kind,
                      schema_version=req.schema_version, artifact_name="other.json",
                      input_digest=req.input_digest)
        with pytest.raises(RemoteExecutionError, match="identity/status mismatch"):
            _verify_remote_result(req, RemoteResult(status="completed", record=rec.to_dict(),
                                                    artifact_bytes=b"ok"))
        rec2 = run_job(lambda ctx: b"ok", workdir=tmp_path / "local2",
                       idempotency_key=req.idempotency_key, kind=req.kind,
                       schema_version=req.schema_version, artifact_name="expected.json",
                       input_digest=req.input_digest)
        with pytest.raises(RemoteExecutionError, match="digest mismatch"):
            _verify_remote_result(req, RemoteResult(status="completed", record=rec2.to_dict(),
                                                    artifact_bytes=b"tampered"))


class TestQualification:
    def test_not_justified_retains_negative_report_without_running_checks(self, tmp_path):
        cap = CapacityReport(service_times=(0.1,), workers_available=8, arrival_rate=0.0)
        report = qualify_remote(transport=SubprocessTransport(tmp_path / "worker"),
                                assessment=assess_demand(cap))
        assert report.verdict == "not_justified" and not report.qualified
        assert all(c["skipped"] for c in report.checks) and len(report.checks) == 4
        assert report.to_dict()["checks"]  # serializable twice
        report.to_dict()

    def test_justified_demand_qualifies_all_checks(self, tmp_path):
        worker_root = tmp_path / "worker"
        report = qualify_remote(transport=SubprocessTransport(worker_root),
                                assessment=_justified_assessment(), worker_root=worker_root)
        assert report.verdict == "qualified", report.checks
        assert {c["name"] for c in report.checks} == {
            "parity", "retry", "idempotent_replay", "cancellation"}
        assert report.digests["local_artifact_digest"] == report.digests["remote_artifact_digest"]

    def test_qualify_preserves_custom_assessment_criteria_and_infers_worker_root(self, tmp_path):
        criteria = DemandCriteria(min_utilization=0.5, min_wait_fraction_of_service=0.25,
                                  target_utilization=0.7)
        cap = CapacityReport(service_times=(0.1,), workers_available=2, arrival_rate=12.0)
        assessment = assess_demand(cap, queue_wait_s=[0.1], criteria=criteria)
        assert assessment.justified
        report = qualify_remote(transport=SubprocessTransport(tmp_path / "worker"),
                                assessment=assessment)
        assert report.qualified
        assert report.criteria == assessment.criteria


class TestExecutionCLI:
    def test_cli_assess_and_qualify_with_queue_wait_and_error_exit(self, tmp_path):
        # Unjustified (no queue-wait samples)
        p_assess = subprocess.run(
            [sys.executable, "-m", "orbitopt", "execution", "assess",
             "--jobs", "1", "--workers", "1", "--arrival-rate", "0", "--json"],
            capture_output=True, text=True, check=True,
        )
        doc_no = json.loads(p_assess.stdout)
        assert doc_no["justified"] is False

        # Justified with high arrival-rate and queue-wait samples
        p_yes = subprocess.run(
            [sys.executable, "-m", "orbitopt", "execution", "assess",
             "--jobs", "1", "--workers", "1", "--arrival-rate", "100000",
             "--queue-wait", "5.0", "--json"],
            capture_output=True, text=True, check=True,
        )
        assert json.loads(p_yes.stdout)["justified"] is True

        # Qualify refused when not justified: exit 1 and SKIP printed in human mode
        p_skip = subprocess.run(
            [sys.executable, "-m", "orbitopt", "execution", "qualify",
             "--jobs", "1", "--workers", "1", "--arrival-rate", "0"],
            capture_output=True, text=True,
        )
        assert p_skip.returncode == 1
        assert "SKIP parity" in p_skip.stdout

        # Qualify succeeds when justified
        out_json = tmp_path / "qual.json"
        p_ok = subprocess.run(
            [sys.executable, "-m", "orbitopt", "execution", "qualify",
             "--jobs", "1", "--workers", "1", "--arrival-rate", "100000",
             "--queue-wait", "5.0", "--worker-root", str(tmp_path / "w"),
             "-o", str(out_json), "--json"],
            capture_output=True, text=True,
        )
        assert p_ok.returncode == 0, p_ok.stderr + p_ok.stdout
        assert json.loads(p_ok.stdout)["verdict"] == "qualified"
        assert json.loads(out_json.read_text(encoding="utf-8"))["qualified"] is True

        # Invalid args produce clean exit code 2
        p_bad = subprocess.run(
            [sys.executable, "-m", "orbitopt", "execution", "assess", "--jobs", "0"],
            capture_output=True, text=True,
        )
        assert p_bad.returncode == 2
        assert "error:" in p_bad.stderr
