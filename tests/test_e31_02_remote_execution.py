"""E31-02: remote execution only when demand is established (task #584).

The gate is the point: capacity math and demand assessment are pure and
deterministic; qualification (parity, retry, idempotent replay,
cancellation) runs through a real subprocess transport reusing the E31-01
seam on the worker side, and is refused -- with a retained negative
report -- when demand is not justified.
"""

from __future__ import annotations

import threading
import time

import pytest

from orbitopt.execution import CancelledError, CancellationToken, run_job
from orbitopt.execution_remote import (
    CapacityReport, DemandCriteria, RemoteRequest, RemoteTransportError,
    SubprocessTransport, assess_demand, make_work, measure_local_capacity,
    qualify_remote, run_remote_job)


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
        assert not (worker_root / req.artifact_id.removeprefix("sha256:") / "artifact.json").exists()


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
