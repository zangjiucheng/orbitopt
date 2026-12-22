"""E31-02: validate remote execution only when demand is established.

The epic requires *demonstrated* demand for remote workers, so this module
is a gate first and a remote executor second:

* **Capacity / queue measurement.** :func:`measure_local_capacity` runs a
  deterministic job through the E31-01 seam and times it;
  :class:`CapacityReport` turns service times into a fluid throughput /
  utilization / required-workers estimate (no queueing-theory claims: when
  arrivals exceed service, the backlog grows at the difference).
  :func:`assess_demand` applies frozen :class:`DemandCriteria` -- high
  utilization *and* observed queue wait -- and reports ``justified`` only
  when both hold. No demand samples means not justified.
* **Remote executor over a transport seam.** :func:`run_remote_job`
  serializes a :class:`RemoteRequest` to a transport, retries only
  transient transport failures with the *same* idempotency key (the worker
  replays a verified artifact instead of re-running), and cancels the
  in-flight handle when its token fires. :class:`SubprocessTransport` is a
  real process-boundary transport: the worker runs the same
  :func:`orbitopt.runtime.execution.run_job` in its own work directory, and the
  caller re-hashes the returned bytes against the record before trusting
  them. A network transport implements the same three methods.
* **Qualification.** :func:`qualify_remote` runs parity, retry, idempotent
  replay and cancellation checks against the local seam, but only when the
  demand assessment justified it. Otherwise it returns a retained
  ``not_justified`` report with the checks skipped -- a negative result,
  not a silent skip.

Stdlib only, like :mod:`orbitopt.runtime.execution`.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field, replace
from importlib import resources
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

from orbitopt.runtime.execution import (
    CancelledError, CancellationToken, ExecutionError, JobRecord, JobStatus,
    _close_pipes, _terminate_process, _validate_artifact_name,
    artifact_id, atomic_write_json, canonical_digest, content_digest, run_job,
)

__all__ = [
    "CapacityReport", "DemandAssessment", "DemandCriteria", "QualificationReport",
    "RemoteExecutionError", "RemoteRequest", "RemoteResult", "RemoteTransport",
    "RemoteTransportError", "SubprocessTransport", "assess_demand",
    "make_work", "measure_local_capacity", "qualify_remote", "run_remote_job",
    "worker_main",
]

WORKER_KIND = "remote-job"
WORKER_SCHEMA_VERSION = "1.0"
DIGEST_PREFIX = "sha256:"


class RemoteTransportError(RuntimeError):
    """Transient transport failure (submit/wait); safe to retry same key."""


class RemoteExecutionError(ExecutionError):
    """The worker ran the job and it failed, or its result did not verify."""


# ---------------------------------------------------------------------------
# Capacity and demand
# ---------------------------------------------------------------------------

def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        raise ExecutionError("percentile of no samples")
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (len(sorted_values) - 1)
    lo, hi = math.floor(rank), math.ceil(rank)
    return sorted_values[lo] if lo == hi else sorted_values[lo] * (hi - rank) + sorted_values[hi] * (rank - lo)


@dataclass(frozen=True)
class DemandCriteria:
    """Frozen before qualification. Justified requires utilization at or
    above ``min_utilization`` *and* a p95 queue wait of at least
    ``min_wait_fraction_of_service`` times the mean service time."""
    min_utilization: float = 0.8
    min_wait_fraction_of_service: float = 0.5
    target_utilization: float = 0.8

    def __post_init__(self):
        for name in ("min_utilization", "min_wait_fraction_of_service", "target_utilization"):
            val = getattr(self, name)
            if (isinstance(val, bool) or not isinstance(val, (int, float))
                    or not math.isfinite(val) or not 0.0 < val <= 1.0):
                raise ExecutionError(f"{name} must be finite and in (0, 1], got {val!r}")


@dataclass(frozen=True)
class CapacityReport:
    service_times: tuple[float, ...]
    workers_available: int
    arrival_rate: float  # jobs per second offered to the local pool

    def __post_init__(self):
        if not self.service_times:
            raise ExecutionError("service_times must be non-empty and positive")
        cleaned = []
        for t in self.service_times:
            if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 0:
                raise ExecutionError("service_times must be non-empty, finite, and positive")
            cleaned.append(float(t))
        object.__setattr__(self, "service_times", tuple(cleaned))
        if (isinstance(self.workers_available, bool)
                or not isinstance(self.workers_available, int)
                or self.workers_available < 1):
            raise ExecutionError("workers_available >= 1 and arrival_rate >= 0 required")
        if (isinstance(self.arrival_rate, bool)
                or not isinstance(self.arrival_rate, (int, float))
                or not math.isfinite(self.arrival_rate)
                or self.arrival_rate < 0):
            raise ExecutionError("workers_available >= 1 and arrival_rate >= 0 required")

    @property
    def mean_service_s(self) -> float:
        return sum(self.service_times) / len(self.service_times)

    @property
    def p50_service_s(self) -> float:
        return _percentile(sorted(self.service_times), 50)

    @property
    def p95_service_s(self) -> float:
        return _percentile(sorted(self.service_times), 95)

    @property
    def throughput_jobs_per_s(self) -> float:
        """Fluid upper bound: every worker busy, no overhead."""
        return self.workers_available / self.mean_service_s

    @property
    def utilization(self) -> float:
        return self.arrival_rate * self.mean_service_s / self.workers_available

    def required_workers(self, *, target_utilization: float = 0.8) -> int:
        if (isinstance(target_utilization, bool)
                or not isinstance(target_utilization, (int, float))
                or not math.isfinite(target_utilization)
                or not 0.0 < target_utilization <= 1.0):
            raise ExecutionError("target_utilization must be finite and in (0, 1]")
        if self.arrival_rate == 0:
            return 0
        return max(1, math.ceil(self.arrival_rate * self.mean_service_s / target_utilization))

    @property
    def backlog_rate(self) -> float:
        """Jobs/s accumulating when arrivals exceed fluid service."""
        return max(0.0, self.arrival_rate - self.throughput_jobs_per_s)

    def to_dict(self) -> dict:
        return {"service_times_s": list(self.service_times), "workers_available": self.workers_available,
                "arrival_rate_jobs_per_s": self.arrival_rate, "mean_service_s": self.mean_service_s,
                "p50_service_s": self.p50_service_s, "p95_service_s": self.p95_service_s,
                "throughput_jobs_per_s": self.throughput_jobs_per_s,
                "utilization": self.utilization, "backlog_rate_jobs_per_s": self.backlog_rate}


@dataclass(frozen=True)
class DemandAssessment:
    justified: bool
    reasons: tuple[str, ...]
    capacity: dict
    criteria: dict

    def to_dict(self) -> dict:
        return {"justified": self.justified, "reasons": list(self.reasons),
                "capacity": self.capacity, "criteria": self.criteria}


def assess_demand(capacity: CapacityReport, queue_wait_s: list[float] | tuple[float, ...] = (),
                  *, criteria: DemandCriteria | None = None) -> DemandAssessment:
    criteria = criteria or DemandCriteria()
    reasons: list[str] = []
    if capacity.utilization < criteria.min_utilization:
        reasons.append(f"utilization {capacity.utilization:.3f} < {criteria.min_utilization} "
                       f"({capacity.arrival_rate:g} jobs/s x {capacity.mean_service_s:.3f}s service "
                       f"/ {capacity.workers_available} workers)")
    if not queue_wait_s:
        reasons.append("no queue-wait samples: queue need is unmeasured")
    else:
        waits: list[float] = []
        for w in queue_wait_s:
            if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0:
                raise ExecutionError(f"queue_wait_s samples must be finite and >= 0, got {w!r}")
            waits.append(float(w))
        p95_wait = _percentile(sorted(waits), 95)
        floor = criteria.min_wait_fraction_of_service * capacity.mean_service_s
        if p95_wait < floor:
            reasons.append(f"p95 queue wait {p95_wait:.3f}s < {criteria.min_wait_fraction_of_service:g} "
                           f"x mean service ({floor:.3f}s)")
    return DemandAssessment(
        justified=not reasons, reasons=tuple(reasons), capacity=capacity.to_dict(),
        criteria={"min_utilization": criteria.min_utilization,
                  "min_wait_fraction_of_service": criteria.min_wait_fraction_of_service,
                  "target_utilization": criteria.target_utilization})


def _sum_squares_work(ctx, *, n: int = 200_000):
    total = 0
    for i in range(n):
        total += i * i
    return {"n": n, "sum": total}


def measure_local_capacity(work: Callable[[Any], Any] | None = None, *, jobs: int = 4,
                           workers_available: int | None = None,
                           arrival_rate: float = 0.0, n: int = 200_000) -> CapacityReport:
    """Time ``jobs`` runs of ``work`` (default: a deterministic sum-of-squares)
    through :func:`run_job`, each in its own work directory."""
    if isinstance(jobs, bool) or not isinstance(jobs, int) or jobs < 1:
        raise ExecutionError("jobs must be >= 1")
    work = work or (lambda ctx: _sum_squares_work(ctx, n=n))
    if workers_available is None:
        workers_available = os.cpu_count() or 1
    times: list[float] = []
    with tempfile.TemporaryDirectory(prefix="orbitopt-capacity-") as tmp:
        for idx in range(jobs):
            started = time.perf_counter()
            run_job(work, workdir=Path(tmp) / f"job-{idx}", idempotency_key=f"capacity-{idx}")
            times.append(time.perf_counter() - started)
    return CapacityReport(service_times=tuple(times), workers_available=workers_available,
                          arrival_rate=arrival_rate)


# ---------------------------------------------------------------------------
# Serializable work specs (shared by local and worker sides)
# ---------------------------------------------------------------------------

def make_work(spec: str, params: Mapping[str, Any]):
    """Build the ``run_job`` callable for a named, JSON-serializable spec."""
    if spec == "sum-squares":
        n = params.get("n", 1000)
        if not isinstance(n, int) or isinstance(n, bool) or n < 0:
            raise ExecutionError(f"sum-squares requires a non-negative int 'n', got {n!r}")
        return lambda ctx: {"n": n, "sum": sum(i * i for i in range(n))}
    if spec == "sleep":
        raw_seconds = params.get("seconds", 0.1)
        if isinstance(raw_seconds, bool) or not isinstance(raw_seconds, (int, float)):
            raise ExecutionError(f"sleep requires finite seconds >= 0, got {raw_seconds!r}")
        seconds = float(raw_seconds)
        if not math.isfinite(seconds) or seconds < 0:
            raise ExecutionError("sleep requires finite seconds >= 0")
        def _sleep(ctx):
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                ctx.raise_if_cancelled()
                time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
            ctx.raise_if_cancelled()
            return {"slept_s": seconds}
        return _sleep
    raise ExecutionError(f"unknown remote work spec {spec!r}")


# ---------------------------------------------------------------------------
# Remote transport seam
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RemoteRequest:
    spec: str
    params: Mapping[str, Any]
    idempotency_key: str
    kind: str = WORKER_KIND
    schema_version: str = WORKER_SCHEMA_VERSION
    artifact_name: str = "artifact.json"
    input_digest: str | None = None

    def __post_init__(self):
        if not isinstance(self.spec, str) or not self.spec:
            raise ExecutionError("RemoteRequest requires non-empty string spec")
        if not isinstance(self.idempotency_key, str) or not self.idempotency_key:
            raise ExecutionError("RemoteRequest requires non-empty string idempotency_key")
        if not isinstance(self.kind, str) or not self.kind:
            raise ExecutionError("RemoteRequest requires non-empty string kind")
        if not isinstance(self.schema_version, str) or not self.schema_version:
            raise ExecutionError("RemoteRequest requires non-empty string schema_version")
        if not isinstance(self.params, Mapping):
            raise ExecutionError("RemoteRequest params must be a mapping")
        _validate_artifact_name(self.artifact_name)
        if self.input_digest is None:
            object.__setattr__(self, "input_digest",
                               canonical_digest({"spec": self.spec, "params": dict(self.params)}))
        elif not isinstance(self.input_digest, str) or not self.input_digest:
            raise ExecutionError("RemoteRequest input_digest must be a non-empty string or None")

    @property
    def artifact_id(self) -> str:
        return artifact_id(kind=self.kind, schema_version=self.schema_version,
                           idempotency_key=self.idempotency_key, input_digest=self.input_digest)

    def to_dict(self) -> dict:
        return {"spec": self.spec, "params": dict(self.params),
                "idempotency_key": self.idempotency_key, "kind": self.kind,
                "schema_version": self.schema_version, "artifact_name": self.artifact_name,
                "input_digest": self.input_digest, "artifact_id": self.artifact_id}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RemoteRequest":
        if not isinstance(data, Mapping):
            raise ExecutionError(f"RemoteRequest must be a mapping, got {type(data).__name__}")
        params = data.get("params")
        if not isinstance(params, Mapping):
            raise ExecutionError("RemoteRequest params must be a mapping")
        return cls(spec=data["spec"], params=dict(params),
                   idempotency_key=data["idempotency_key"], kind=data.get("kind", WORKER_KIND),
                   schema_version=data.get("schema_version", WORKER_SCHEMA_VERSION),
                   artifact_name=data.get("artifact_name", "artifact.json"),
                   input_digest=data.get("input_digest"))


@dataclass(frozen=True)
class RemoteResult:
    status: str  # completed | failed | cancelled
    record: dict | None = None
    artifact_bytes: bytes | None = None
    error: str | None = None


class RemoteTransport(Protocol):
    def submit(self, request: RemoteRequest) -> Any: ...
    def wait(self, handle: Any, *, token: CancellationToken | None = None,
             poll_interval: float = 0.05) -> RemoteResult: ...
    def cancel(self, handle: Any) -> None: ...


class SubprocessTransport:
    """Process-boundary transport. The worker is this module in ``--worker``
    mode: it runs :func:`run_job` in ``worker_root/<artifact_id>`` so a
    duplicate submission replays the verified artifact instead of re-running."""

    def __init__(self, worker_root, *, python: str | None = None, terminate_grace: float = 2.0):
        if (isinstance(terminate_grace, bool)
                or not isinstance(terminate_grace, (int, float))
                or not math.isfinite(terminate_grace)
                or terminate_grace < 0):
            raise ExecutionError(f"terminate_grace must be finite and >= 0, got {terminate_grace!r}")
        self.worker_root = Path(worker_root)
        self.python = python or sys.executable
        self.terminate_grace = float(terminate_grace)

    def submit(self, request: RemoteRequest) -> subprocess.Popen:
        self.worker_root.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        src_dir = Path(str(resources.files("orbitopt"))).resolve().parent
        prior = env.get("PYTHONPATH")
        parts = prior.split(os.pathsep) if prior else []
        if str(src_dir) not in parts:
            env["PYTHONPATH"] = str(src_dir) + (os.pathsep + prior if prior else "")
        popen_kw: dict[str, Any] = {
            "stdin": subprocess.PIPE, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
            "text": True, "env": env,
        }
        if os.name == "posix":
            popen_kw["start_new_session"] = True
        proc = subprocess.Popen(
            [self.python, "-m", "orbitopt.runtime.execution_remote", "--worker", str(self.worker_root)],
            **popen_kw)
        try:
            assert proc.stdin is not None
            proc.stdin.write(json.dumps(request.to_dict(), allow_nan=False) + "\n")
            proc.stdin.close()
        except OSError as exc:
            self.cancel(proc)
            raise RemoteTransportError(f"worker stdin closed: {exc}") from exc
        return proc

    def wait(self, handle: subprocess.Popen, *, token: CancellationToken | None = None,
             poll_interval: float = 0.05) -> RemoteResult:
        if (isinstance(poll_interval, bool)
                or not isinstance(poll_interval, (int, float))
                or not math.isfinite(poll_interval)
                or poll_interval <= 0):
            raise ExecutionError(f"poll_interval must be finite and > 0, got {poll_interval!r}")
        out_chunks: list[str] = []
        err_chunks: list[str] = []

        def _drain(stream, sink):
            if stream is None:
                return
            try:
                while True:
                    chunk = stream.read(4096)
                    if not chunk:
                        break
                    sink.append(chunk)
            except (ValueError, OSError):
                pass

        readers = [
            threading.Thread(target=_drain, args=(handle.stdout, out_chunks), daemon=True),
            threading.Thread(target=_drain, args=(handle.stderr, err_chunks), daemon=True),
        ]
        for r in readers:
            r.start()
        try:
            while handle.poll() is None:
                if token is not None and token.is_cancelled:
                    self.cancel(handle)
                    raise CancelledError("remote execution cancelled")
                if token is not None:
                    token.wait(poll_interval)
                else:
                    time.sleep(poll_interval)
        except BaseException:
            self.cancel(handle)
            raise
        finally:
            for r in readers:
                r.join(timeout=self.terminate_grace)
            _close_pipes(handle)
        out = "".join(out_chunks)
        err = "".join(err_chunks)
        lines = [ln for ln in out.splitlines() if ln.strip()]
        if not lines:
            raise RemoteTransportError(
                f"worker exited {handle.returncode} with no response: {err.strip()[:200]}")
        try:
            return RemoteResult.from_dict(json.loads(lines[-1]))
        except (json.JSONDecodeError, KeyError, ValueError, TypeError) as exc:
            raise RemoteTransportError(f"unparseable worker response: {exc}") from exc

    def cancel(self, handle: subprocess.Popen) -> None:
        _terminate_process(handle, self.terminate_grace, new_session=(os.name == "posix"))
        _close_pipes(handle)


# RemoteResult.from_dict needs base64 round-trip for artifact bytes.
def _result_from_dict(data: Mapping[str, Any]) -> RemoteResult:
    if not isinstance(data, Mapping):
        raise ValueError(f"remote result must be a mapping, got {type(data).__name__}")
    status = data["status"]
    if not isinstance(status, str):
        raise ValueError(f"remote result status must be a string, got {status!r}")
    raw = data.get("artifact_b64")
    if raw is None:
        artifact_bytes = None
    else:
        if not isinstance(raw, str):
            raise ValueError("artifact_b64 must be a base64 string")
        try:
            artifact_bytes = base64.b64decode(raw.encode("ascii"), validate=True)
        except (binascii.Error, UnicodeEncodeError) as exc:
            raise ValueError(f"invalid base64 artifact_b64: {exc}") from exc
    return RemoteResult(status=status, record=data.get("record"),
                        artifact_bytes=artifact_bytes,
                        error=data.get("error"))


RemoteResult.from_dict = staticmethod(_result_from_dict)  # type: ignore[attr-defined]


def run_remote_job(request: RemoteRequest, transport: RemoteTransport, *,
                   max_attempts: int = 3, backoff_s: float = 0.1,
                   sleeper: Callable[[float], None] = time.sleep,
                   token: CancellationToken | None = None,
                   poll_interval: float = 0.05) -> RemoteResult:
    """Submit ``request`` once per attempt, retrying only transport failures
    with the same idempotency key. Cancelling ``token`` cancels the
    in-flight handle and raises :class:`CancelledError` (no retry)."""
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts < 1:
        raise ExecutionError("max_attempts must be >= 1")
    if (isinstance(backoff_s, bool) or not isinstance(backoff_s, (int, float))
            or not math.isfinite(backoff_s) or backoff_s < 0):
        raise ExecutionError(f"backoff_s must be finite and >= 0, got {backoff_s!r}")
    if (isinstance(poll_interval, bool) or not isinstance(poll_interval, (int, float))
            or not math.isfinite(poll_interval) or poll_interval <= 0):
        raise ExecutionError(f"poll_interval must be finite and > 0, got {poll_interval!r}")
    last_exc: RemoteTransportError | None = None
    for attempt in range(max_attempts):
        if token is not None and token.is_cancelled:
            raise CancelledError("remote execution cancelled before submit")
        handle = None
        try:
            handle = transport.submit(request)
            result = transport.wait(handle, token=token, poll_interval=poll_interval)
        except CancelledError:
            if handle is not None:
                transport.cancel(handle)
            raise
        except RemoteTransportError as exc:
            if handle is not None:
                try:
                    transport.cancel(handle)
                except Exception:  # noqa: BLE001 -- best-effort cleanup before retry
                    pass
            last_exc = exc
            if attempt + 1 < max_attempts:
                delay = backoff_s * (2 ** attempt)
                if sleeper is time.sleep and token is not None:
                    token.wait(delay)
                    token.raise_if_cancelled()
                else:
                    sleeper(delay)
            continue
        if result.status == "completed":
            _verify_remote_result(request, result)
            return result
        if result.status == "cancelled":
            raise CancelledError(result.error or "remote execution cancelled")
        raise RemoteExecutionError(f"remote work failed: {result.error or result.status}")
    raise last_exc  # type: ignore[misc]  # every attempt raised RemoteTransportError


def _verify_remote_result(request: RemoteRequest, result: RemoteResult) -> None:
    if result.record is None or result.artifact_bytes is None:
        raise RemoteExecutionError("completed remote result without record/artifact")
    try:
        record = JobRecord.from_dict(result.record)
    except (KeyError, ValueError, TypeError, AttributeError) as exc:
        raise RemoteExecutionError(f"invalid remote record: {exc}") from exc
    if (record.artifact_id != request.artifact_id
            or record.artifact_name != request.artifact_name
            or record.kind != request.kind
            or record.schema_version != request.schema_version
            or record.idempotency_key != request.idempotency_key
            or record.input_digest != request.input_digest
            or record.status is not JobStatus.COMPLETED):
        raise RemoteExecutionError("remote record identity/status mismatch")
    if content_digest(result.artifact_bytes) != record.artifact_digest:
        raise RemoteExecutionError("remote artifact digest mismatch")


def worker_main(argv: list[str]) -> int:
    """``python -m orbitopt.runtime.execution_remote --worker WORKER_ROOT``: read one
    JSON request on stdin, run it via :func:`run_job`, print one JSON response."""
    if len(argv) != 2 or argv[0] != "--worker":
        print("usage: python -m orbitopt.runtime.execution_remote --worker WORKER_ROOT", file=sys.stderr)
        return 2
    line = sys.stdin.readline()
    if not line.strip():
        print(json.dumps({"status": "failed", "error": "empty request"}))
        return 0
    token = CancellationToken()
    prev_handler = None
    if hasattr(signal, "SIGTERM"):
        try:
            prev_handler = signal.signal(signal.SIGTERM, lambda _signum, _frame: token.cancel())
        except ValueError:
            prev_handler = None
    try:
        request = RemoteRequest.from_dict(json.loads(line))
        workdir = Path(argv[1]) / request.artifact_id.removeprefix(DIGEST_PREFIX)
        record = run_job(make_work(request.spec, request.params),
                         workdir=workdir,
                         idempotency_key=request.idempotency_key, kind=request.kind,
                         schema_version=request.schema_version,
                         artifact_name=request.artifact_name,
                         input_digest=request.input_digest,
                         token=token)
        artifact = (workdir / request.artifact_name).read_bytes()
        print(json.dumps({"status": "completed", "record": record.to_dict(),
                          "artifact_b64": base64.b64encode(artifact).decode("ascii")}))
    except CancelledError as exc:
        print(json.dumps({"status": "cancelled", "error": str(exc)}))
    except Exception as exc:  # noqa: BLE001 -- report, do not crash the boundary
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}))
    finally:
        if prev_handler is not None and hasattr(signal, "SIGTERM"):
            try:
                signal.signal(signal.SIGTERM, prev_handler)
            except ValueError:
                pass
    return 0



# ---------------------------------------------------------------------------
# Qualification
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class QualificationReport:
    verdict: str  # qualified | not_justified | failed
    checks: tuple[dict, ...]
    criteria: dict
    assessment: dict
    digests: dict = field(default_factory=dict)

    @property
    def qualified(self) -> bool:
        return self.verdict == "qualified"

    def to_dict(self) -> dict:
        return {"verdict": self.verdict, "qualified": self.qualified,
                "checks": list(self.checks), "criteria": self.criteria,
                "assessment": self.assessment, "digests": self.digests}


class _FlakySubmitTransport:
    """Fails the first ``failures`` submits, then delegates. Test/qualification
    helper proving retries reuse the key and the worker runs once."""

    def __init__(self, inner: RemoteTransport, failures: int):
        self.inner, self.failures, self.submissions = inner, failures, 0

    def submit(self, request):
        self.submissions += 1
        if self.submissions <= self.failures:
            raise RemoteTransportError("simulated transient submit failure")
        return self.inner.submit(request)

    def wait(self, handle, **kw):
        return self.inner.wait(handle, **kw)

    def cancel(self, handle):
        return self.inner.cancel(handle)


def qualify_remote(*, transport: RemoteTransport, assessment: DemandAssessment,
                   criteria: DemandCriteria | None = None,
                   worker_root=None) -> QualificationReport:
    """Qualify remote parity / retries / replay / cancellation vs local runs.

    Refuses to run the checks when ``assessment.justified`` is False and
    retains that negative result instead."""
    if criteria is None:
        crit_dict = dict(assessment.criteria)
    else:
        crit_dict = {"min_utilization": criteria.min_utilization,
                     "min_wait_fraction_of_service": criteria.min_wait_fraction_of_service,
                     "target_utilization": criteria.target_utilization}
    effective_root = worker_root if worker_root is not None else getattr(transport, "worker_root", None)
    if not assessment.justified:
        return QualificationReport(
            verdict="not_justified",
            checks=tuple({"name": name, "passed": False, "skipped": True,
                          "detail": "demand not justified: " + "; ".join(assessment.reasons)}
                         for name in ("parity", "retry", "idempotent_replay", "cancellation")),
            criteria=crit_dict, assessment=assessment.to_dict())
    checks: list[dict] = []
    digests: dict[str, str] = {}
    with tempfile.TemporaryDirectory(prefix="orbitopt-qualify-") as tmp:
        # Parity: same spec/params/key locally and remotely.
        req = RemoteRequest(spec="sum-squares", params={"n": 1000}, idempotency_key="qualify-parity")
        try:
            local = run_job(make_work(req.spec, req.params), workdir=Path(tmp) / "local",
                            idempotency_key=req.idempotency_key, kind=req.kind,
                            schema_version=req.schema_version, artifact_name=req.artifact_name,
                            input_digest=req.input_digest)
            remote = run_remote_job(req, transport, sleeper=lambda _: None)
            local_bytes = (Path(tmp) / "local" / req.artifact_name).read_bytes()
            ok = (local.artifact_id == remote.record["artifact_id"]
                  and local.artifact_digest == remote.record["artifact_digest"]
                  and local_bytes == remote.artifact_bytes)
            checks.append({"name": "parity", "passed": ok,
                           "detail": "local and remote artifact_id/digest/bytes identical"
                                     if ok else "local vs remote artifact mismatch"})
            digests = {"local_artifact_digest": local.artifact_digest or "",
                       "remote_artifact_digest": remote.record.get("artifact_digest") or ""}
        except Exception as exc:  # noqa: BLE001
            checks.append({"name": "parity", "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
        # Retry: two transient submit failures, then success, one worker run.
        req2 = RemoteRequest(spec="sum-squares", params={"n": 500}, idempotency_key="qualify-retry")
        retry_result = None
        try:
            flaky = _FlakySubmitTransport(transport, failures=2)
            retry_result = run_remote_job(req2, flaky, max_attempts=3, sleeper=lambda _: None)
            ok = flaky.submissions == 3 and retry_result.record["attempt"] == 1
            checks.append({"name": "retry", "passed": ok,
                           "detail": f"submissions={flaky.submissions} attempt={retry_result.record['attempt']}"})
        except Exception as exc:  # noqa: BLE001
            checks.append({"name": "retry", "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
        # Idempotent replay: resubmitting a completed key must not re-run.
        try:
            again = run_remote_job(req2, transport, sleeper=lambda _: None)
            ok = (retry_result is not None and again.record["attempt"] == 1
                  and again.record["artifact_digest"] == retry_result.record["artifact_digest"])
            checks.append({"name": "idempotent_replay", "passed": ok,
                           "detail": f"attempt={again.record['attempt']} after resubmit"})
        except Exception as exc:  # noqa: BLE001
            checks.append({"name": "idempotent_replay", "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
        # Cancellation: a long remote job cancelled via token publishes nothing.
        req3 = RemoteRequest(spec="sleep", params={"seconds": 30.0}, idempotency_key="qualify-cancel")
        token = CancellationToken()
        timer = threading.Timer(0.3, token.cancel)
        started = time.monotonic()
        try:
            timer.start()
            run_remote_job(req3, transport, token=token)
            checks.append({"name": "cancellation", "passed": False, "detail": "cancelled job returned"})
        except CancelledError:
            no_artifact = True
            if effective_root is not None:
                no_artifact = not (Path(effective_root) / req3.artifact_id.removeprefix(DIGEST_PREFIX)
                                   / req3.artifact_name).exists()
            checks.append({"name": "cancellation",
                           "passed": no_artifact and time.monotonic() - started < 10,
                           "detail": f"cancelled in {time.monotonic() - started:.2f}s, "
                                     f"no artifact published={no_artifact}"})
        except Exception as exc:  # noqa: BLE001
            checks.append({"name": "cancellation", "passed": False, "detail": f"{type(exc).__name__}: {exc}"})
        finally:
            timer.cancel()
    return QualificationReport(
        verdict="qualified" if all(c["passed"] for c in checks) else "failed",
        checks=tuple(checks), criteria=crit_dict, assessment=assessment.to_dict(), digests=digests)


if __name__ == "__main__":
    raise SystemExit(worker_main(sys.argv[1:]))
