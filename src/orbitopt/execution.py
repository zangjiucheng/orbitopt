"""The local execution seam (E31-01).

One stdlib-only place for the guarantees every local job needs, so callers
stop re-implementing them with bare ``write_text`` / ``subprocess.run``:

* **Cancellation** -- :class:`CancellationToken`, checked at stage
  boundaries and by the work itself; :func:`run_command` terminates a
  subprocess whose token fires.
* **Atomic publication** -- :func:`atomic_write_bytes` / ``_text`` /
  ``_json`` write to a temp file in the destination directory, fsync it,
  then ``os.replace``. A crash or failure before the replace leaves any
  previous destination byte-identical and no temp file behind.
* **Artifact identity** -- :func:`artifact_id` is a deterministic
  ``sha256:`` over the canonical (sorted-key, compact) form of the kind,
  schema version, idempotency key and optional input digest. Same inputs,
  same identity, on every machine.
* **Idempotent retries / resumption / replay** -- :func:`run_job` persists
  a :class:`JobRecord` (pending -> running -> completed / failed /
  cancelled) next to the artifact. A completed record whose artifact still
  hashes to the recorded digest is replayed without calling the work
  again; a missing, tampered or interrupted (``running``) record re-runs
  and converges to the same artifact. Work checkpoints with
  :meth:`ExecutionContext.checkpoint` survive a retry, so long jobs resume
  instead of restarting from scratch.

The record file is the commit point: the artifact is published first, the
completed record second. A crash between the two leaves a ``running``
record, which the next attempt treats as interrupted and re-runs -- the
artifact is overwritten atomically, never half-written.

A work directory holds exactly one job identity; reusing a directory for a
different idempotency key raises :class:`ExecutionError`.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field, replace
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Mapping

RECORD_FILENAME = "execution-record.json"
RECORD_KIND = "orbitopt.execution.record"
RECORD_SCHEMA_VERSION = "1.0"
DIGEST_PREFIX = "sha256:"


class ExecutionError(ValueError):
    """A violated execution-seam invariant: bad record, wrong work directory,
    unsupported work result, or a cancelled/failed job."""


class CancelledError(RuntimeError):
    """The job was cancelled. The runner persists a ``cancelled`` record
    before re-raising it; no artifact is published."""


def _is_set(flag) -> bool:
    if flag is None:
        return False
    if hasattr(flag, "is_cancelled"):
        return bool(flag.is_cancelled)
    if hasattr(flag, "is_set"):
        return bool(flag.is_set())
    return bool(flag)


class CancellationToken:
    """Thread-safe cancellation flag handed to work via the context."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def raise_if_cancelled(self) -> None:
        if self._event.is_set():
            raise CancelledError("execution cancelled")

    def wait(self, timeout: float | None = None) -> bool:
        """True if cancelled within ``timeout`` seconds."""
        return self._event.wait(timeout)


# ---------------------------------------------------------------------------
# Digests and artifact identity
# ---------------------------------------------------------------------------

def content_digest(data: bytes | str | Path) -> str:
    """``sha256:<hex>`` over bytes (str is UTF-8 encoded, Path is read)."""
    if isinstance(data, Path):
        h = hashlib.sha256()
        with open(data, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return DIGEST_PREFIX + h.hexdigest()
    if isinstance(data, str):
        data = data.encode("utf-8")
    return DIGEST_PREFIX + hashlib.sha256(data).hexdigest()


def canonical_digest(obj: Any) -> str:
    """``sha256:<hex>`` over canonical JSON: sorted keys, compact separators.

    Mapping order and list-vs-tuple spelling do not matter; non-finite
    floats raise (``allow_nan=False``) instead of writing a non-standard
    token into an identity.
    """
    return DIGEST_PREFIX + hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def artifact_id(*, kind: str, schema_version: str, idempotency_key: str,
                input_digest: str | None = None) -> str:
    """Deterministic identity for one job's artifact.

    Retries with the same key (and the same inputs, when ``input_digest``
    is given) produce the same id, so a completed artifact is recognised
    and replayed instead of recomputed.
    """
    if not kind or not schema_version or not idempotency_key:
        raise ExecutionError("artifact_id requires non-empty kind, schema_version "
                             "and idempotency_key")
    return canonical_digest({
        "kind": str(kind), "schema_version": str(schema_version),
        "idempotency_key": str(idempotency_key), "input_digest": input_digest,
    })


# ---------------------------------------------------------------------------
# Atomic writes
# ---------------------------------------------------------------------------

def _fsync_dir(directory: Path) -> None:
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(path, data: bytes, *, _fault_hook=None) -> Path:
    """Write ``data`` to ``path`` atomically: temp file in the same
    directory, fsync, then ``os.replace``.

    On any failure before the replace -- including a crash simulated by
    ``_fault_hook`` (called with ``(temp_path, dest_path)`` after the temp
    file is durable, before the replace) -- the previous destination, if
    any, is untouched and the temp file is removed.
    """
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp-{os.getpid()}-{uuid.uuid4().hex}"
    try:
        with open(tmp, "xb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if _fault_hook is not None:
            _fault_hook(tmp, dest)
        os.replace(tmp, dest)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _fsync_dir(dest.parent)
    return dest


def atomic_write_text(path, text: str, *, encoding: str = "utf-8", **kw) -> Path:
    return atomic_write_bytes(path, text.encode(encoding), **kw)


def atomic_write_json(path, doc: Any, **dump_kwargs) -> Path:
    dump_kwargs.setdefault("ensure_ascii", False)
    dump_kwargs.setdefault("allow_nan", False)
    text = json.dumps(doc, **dump_kwargs) + "\n"
    return atomic_write_text(path, text)


# ---------------------------------------------------------------------------
# Job records and the runner
# ---------------------------------------------------------------------------

class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


#: Legal transitions. ``running`` -> ``running`` is a retry of an
#: interrupted attempt; terminal states re-enter ``running`` on retry.
_TRANSITIONS = {
    JobStatus.PENDING: {JobStatus.RUNNING, JobStatus.CANCELLED},
    JobStatus.RUNNING: {JobStatus.RUNNING, JobStatus.COMPLETED, JobStatus.FAILED,
                        JobStatus.CANCELLED},
    JobStatus.COMPLETED: {JobStatus.RUNNING, JobStatus.CANCELLED},
    JobStatus.FAILED: {JobStatus.RUNNING, JobStatus.CANCELLED},
    JobStatus.CANCELLED: {JobStatus.RUNNING, JobStatus.CANCELLED},
}


def _validate_plain_filename(name: Any, *, label: str) -> str:
    if (not isinstance(name, str) or not name or "/" in name or "\\" in name
            or "\x00" in name or name in (".", "..")):
        raise ExecutionError(f"invalid {label} {name!r}: a plain file name only")
    return name


def _validate_artifact_name(name: Any) -> str:
    valid = _validate_plain_filename(name, label="artifact_name")
    if valid == RECORD_FILENAME:
        raise ExecutionError(
            f"invalid artifact_name {name!r}: collides with {RECORD_FILENAME!r}")
    return valid


def _validate_checkpoint_name(name: Any) -> str:
    return _validate_plain_filename(name, label="checkpoint name")


@dataclass(frozen=True)
class JobRecord:
    artifact_id: str
    kind: str
    schema_version: str
    idempotency_key: str
    artifact_name: str
    status: JobStatus = JobStatus.PENDING
    attempt: int = 0
    input_digest: str | None = None
    artifact_digest: str | None = None
    error: str | None = None
    history: tuple[dict, ...] = ()

    def __post_init__(self):
        if not isinstance(self.kind, str) or not self.kind:
            raise ExecutionError("JobRecord requires non-empty string kind")
        if not isinstance(self.schema_version, str) or not self.schema_version:
            raise ExecutionError("JobRecord requires non-empty string schema_version")
        if not isinstance(self.idempotency_key, str) or not self.idempotency_key:
            raise ExecutionError("JobRecord requires non-empty string idempotency_key")
        _validate_artifact_name(self.artifact_name)
        if not isinstance(self.attempt, int) or isinstance(self.attempt, bool) or self.attempt < 0:
            raise ExecutionError(f"JobRecord attempt must be a non-negative int, got {self.attempt!r}")
        if self.input_digest is not None and not isinstance(self.input_digest, str):
            raise ExecutionError("JobRecord input_digest must be a string or None")
        expected_id = artifact_id(kind=self.kind, schema_version=self.schema_version,
                                  idempotency_key=self.idempotency_key,
                                  input_digest=self.input_digest)
        if self.artifact_id != expected_id:
            raise ExecutionError(
                f"JobRecord artifact_id {self.artifact_id!r} does not match expected {expected_id!r}")
        object.__setattr__(self, "status", JobStatus(self.status))
        if not isinstance(self.history, (list, tuple)) or any(not isinstance(h, Mapping) for h in self.history):
            raise ExecutionError("JobRecord history must be a sequence of mappings")
        object.__setattr__(self, "history", tuple(dict(h) for h in self.history))

    def transition(self, status: JobStatus, *, artifact_digest=None, error=None) -> "JobRecord":
        status = JobStatus(status)
        if status not in _TRANSITIONS[self.status]:
            raise ExecutionError(f"illegal job transition {self.status.value} -> {status.value}")
        entry = {"attempt": self.attempt, "status": self.status.value,
                 "artifact_digest": self.artifact_digest, "error": self.error}
        return replace(self, status=status,
                       artifact_digest=artifact_digest if status is JobStatus.COMPLETED else None,
                       error=error if status in (JobStatus.FAILED, JobStatus.CANCELLED) else None,
                       history=(*self.history, entry))

    def to_dict(self) -> dict:
        return {"kind": RECORD_KIND, "schema_version": RECORD_SCHEMA_VERSION,
                "artifact_id": self.artifact_id, "job_kind": self.kind,
                "schema_version_of_job": self.schema_version,
                "idempotency_key": self.idempotency_key,
                "artifact_name": self.artifact_name, "status": self.status.value,
                "attempt": self.attempt, "input_digest": self.input_digest,
                "artifact_digest": self.artifact_digest, "error": self.error,
                "history": [dict(h) for h in self.history]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "JobRecord":
        if not isinstance(data, Mapping):
            raise ExecutionError(f"execution record must be a mapping, got {type(data).__name__}")
        if data.get("kind") != RECORD_KIND or data.get("schema_version") != RECORD_SCHEMA_VERSION:
            raise ExecutionError(f"not a {RECORD_KIND} v{RECORD_SCHEMA_VERSION} record "
                                 f"(kind={data.get('kind')!r}, "
                                 f"schema_version={data.get('schema_version')!r})")
        attempt = data["attempt"]
        if not isinstance(attempt, int) or isinstance(attempt, bool):
            raise ExecutionError(f"attempt must be an int, got {attempt!r}")
        history = data.get("history", ())
        if not isinstance(history, (list, tuple)):
            raise ExecutionError("history must be a list")
        return cls(artifact_id=data["artifact_id"], kind=data["job_kind"],
                   schema_version=data["schema_version_of_job"],
                   idempotency_key=data["idempotency_key"],
                   artifact_name=data["artifact_name"], status=data["status"],
                   attempt=attempt, input_digest=data.get("input_digest"),
                   artifact_digest=data.get("artifact_digest"), error=data.get("error"),
                   history=tuple(history))


def record_path(workdir) -> Path:
    return Path(workdir) / RECORD_FILENAME


def load_record(workdir) -> JobRecord | None:
    path = record_path(workdir)
    if not path.is_file():
        return None
    try:
        return JobRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (json.JSONDecodeError, KeyError, ValueError, TypeError, AttributeError) as exc:
        raise ExecutionError(f"unreadable execution record {str(path)!r}: {exc}") from exc


def _save_record(workdir: Path, record: JobRecord) -> None:
    atomic_write_json(record_path(workdir), record.to_dict(), indent=1, sort_keys=True)


class ExecutionContext:
    """What work receives: staging area, token, identity, checkpoints."""

    def __init__(self, *, workdir: Path, staging_dir: Path, token: CancellationToken,
                 record: JobRecord):
        self.workdir = workdir
        self.staging_dir = staging_dir
        self.token = token
        self.record = record
        self.artifact_id = record.artifact_id
        self.attempt = record.attempt

    def raise_if_cancelled(self) -> None:
        self.token.raise_if_cancelled()

    def checkpoint(self, name: str, data: Any) -> Path:
        """Persist ``data`` atomically under ``workdir/checkpoints/`` so a
        later attempt can resume from it instead of redoing the work."""
        path = self.workdir / "checkpoints" / f"{_validate_checkpoint_name(name)}.json"
        return atomic_write_json(path, data, indent=1, sort_keys=True)

    def load_checkpoint(self, name: str) -> Any | None:
        path = self.workdir / "checkpoints" / f"{_validate_checkpoint_name(name)}.json"
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ExecutionError(f"unreadable checkpoint {str(path)!r}: {exc}") from exc


def _result_bytes(result) -> bytes:
    if isinstance(result, bytes):
        return result
    if isinstance(result, str):
        return result.encode("utf-8")
    if isinstance(result, Path):
        return result.read_bytes()
    if isinstance(result, Mapping) or isinstance(result, (list, tuple)):
        return (json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False,
                           allow_nan=False) + "\n").encode("utf-8")
    raise ExecutionError(f"work must return bytes, str, a Path, or a JSON document, "
                         f"got {type(result).__name__}")


def run_job(work: Callable[[ExecutionContext], Any], *, workdir, idempotency_key: str,
            kind: str = "job", schema_version: str = "1.0", artifact_name: str = "artifact.json",
            input_digest: str | None = None, token: CancellationToken | None = None) -> JobRecord:
    """Run ``work`` once, idempotently, in ``workdir``.

    A completed record whose artifact still hashes to its recorded digest
    is replayed: ``work`` is not called. Anything else -- no record, a
    failed or cancelled record, a ``running`` record left by a killed
    process, or a completed record whose artifact is missing/tampered --
    runs the work as the next attempt, converging to the same artifact.
    The work receives an :class:`ExecutionContext`; return bytes, a str, a
    Path, or a JSON document, and it is published atomically as
    ``artifact_name`` before the completed record is saved.
    """
    artifact_name = _validate_artifact_name(artifact_name)
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    aid = artifact_id(kind=kind, schema_version=schema_version,
                      idempotency_key=idempotency_key, input_digest=input_digest)
    token = token if token is not None else CancellationToken()
    existing = load_record(workdir)
    if existing is not None and existing.artifact_id != aid:
        raise ExecutionError(f"{str(workdir)!r} already holds job {existing.artifact_id} "
                             f"(key {existing.idempotency_key!r}); a work directory holds one "
                             "job identity -- use a different directory")
    if existing is not None and existing.artifact_name != artifact_name:
        raise ExecutionError(f"{str(workdir)!r} already holds artifact_name "
                             f"{existing.artifact_name!r}, not {artifact_name!r}")
    artifact_path = workdir / artifact_name

    if existing is not None and existing.status is JobStatus.COMPLETED:
        if artifact_path.is_file() and existing.artifact_digest \
                and content_digest(artifact_path) == existing.artifact_digest:
            return existing  # replay: verified artifact, no re-run

    attempt = (existing.attempt if existing else 0) + 1
    base = existing or JobRecord(artifact_id=aid, kind=kind, schema_version=schema_version,
                                 idempotency_key=idempotency_key, artifact_name=artifact_name,
                                 input_digest=input_digest)
    if token.is_cancelled:
        record = base.transition(JobStatus.CANCELLED, error="cancelled before start")
        _save_record(workdir, record)
        raise CancelledError("execution cancelled before start")
    record = replace(base, attempt=attempt)
    record = record.transition(JobStatus.RUNNING)
    _save_record(workdir, record)  # commit point: a kill here leaves resumable state

    staging = workdir / f".staging-{attempt}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    ctx = ExecutionContext(workdir=workdir, staging_dir=staging, token=token, record=record)
    try:
        token.raise_if_cancelled()
        payload = _result_bytes(work(ctx))
        token.raise_if_cancelled()
        atomic_write_bytes(artifact_path, payload)
    except CancelledError:
        _save_record(workdir, record.transition(JobStatus.CANCELLED, error="cancelled"))
        raise
    except Exception as exc:  # noqa: BLE001 -- record, then propagate the work's failure
        _save_record(workdir, record.transition(JobStatus.FAILED,
                                                error=f"{type(exc).__name__}: {exc}"))
        raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    completed = record.transition(JobStatus.COMPLETED, artifact_digest=content_digest(payload))
    _save_record(workdir, completed)
    return completed


def replay_job(work, **kwargs) -> JobRecord:
    """Alias for :func:`run_job`: a verified completed artifact is returned
    without re-running ``work``; otherwise the job runs (and converges)."""
    return run_job(work, **kwargs)


def verify_job(workdir) -> dict:
    """Re-hash the artifact against its record. ``valid`` is True only for
    a completed record whose artifact file exists and digests match."""
    record = load_record(workdir)
    if record is None:
        return {"valid": False, "status": None, "artifact_id": None, "reason": "no record"}
    path = Path(workdir) / record.artifact_name
    digest = content_digest(path) if path.is_file() else None
    ok = (record.status is JobStatus.COMPLETED and digest is not None
          and digest == record.artifact_digest)
    return {"valid": ok, "status": record.status.value, "artifact_id": record.artifact_id,
            "artifact_name": record.artifact_name, "artifact_digest": record.artifact_digest,
            "actual_digest": digest, "attempt": record.attempt,
            "reason": None if ok else ("artifact missing" if digest is None
                                       else "status is not completed" if record.status is not JobStatus.COMPLETED
                                       else "artifact digest mismatch")}


# ---------------------------------------------------------------------------
# Cancellable subprocesses
# ---------------------------------------------------------------------------

def _terminate_process(proc: subprocess.Popen, terminate_grace: float,
                       *, new_session: bool = False) -> None:
    if proc.poll() is not None:
        return
    if new_session and os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError, OSError):
            proc.terminate()
    else:
        proc.terminate()
    try:
        proc.wait(timeout=terminate_grace)
    except subprocess.TimeoutExpired:
        if new_session and os.name == "posix":
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                proc.kill()
        else:
            proc.kill()
        proc.wait()


def _close_pipes(proc: subprocess.Popen) -> None:
    for stream in (proc.stdin, proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def run_command(cmd, *, cwd=None, env=None, cancel_event=None, timeout: float | None = None,
                poll_interval: float = 0.05, terminate_grace: float = 5.0) -> subprocess.CompletedProcess:
    """``subprocess.run`` with cancellation and a timeout that actually
    stop the child.

    Returns a ``CompletedProcess``. On cancellation the child is
    terminated (killed after ``terminate_grace``) and the result carries
    returncode 130; on timeout, 124. ``cancel_event`` may be a
    :class:`CancellationToken`, a ``threading.Event``, or any object with
    ``is_set()`` / ``is_cancelled``.
    """
    if not math.isfinite(poll_interval) or poll_interval <= 0:
        raise ExecutionError(f"poll_interval must be finite and > 0, got {poll_interval!r}")
    if not math.isfinite(terminate_grace) or terminate_grace < 0:
        raise ExecutionError(f"terminate_grace must be finite and >= 0, got {terminate_grace!r}")
    if timeout is not None and (not math.isfinite(timeout) or timeout < 0):
        raise ExecutionError(f"timeout must be finite and >= 0, got {timeout!r}")

    argv = [str(c) for c in cmd]
    if _is_set(cancel_event):
        return subprocess.CompletedProcess(
            argv, 130, "", "\norbitopt.execution: subprocess terminated (cancelled)\n")

    new_session = os.name == "posix"
    popen_kw: dict[str, Any] = {
        "cwd": cwd, "env": env,
        "stdout": subprocess.PIPE, "stderr": subprocess.PIPE, "text": True,
    }
    if new_session:
        popen_kw["start_new_session"] = True
    proc = subprocess.Popen(argv, **popen_kw)
    out_chunks: list[str] = []
    err_chunks: list[str] = []

    def _drain(stream, sink):
        try:
            while True:
                chunk = stream.read(4096)
                if not chunk:
                    break
                sink.append(chunk)
        except (ValueError, OSError):
            pass

    readers = [threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True),
               threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)]
    for r in readers:
        r.start()
    deadline = None if timeout is None else time.monotonic() + timeout
    forced: int | None = None
    try:
        while proc.poll() is None:
            if _is_set(cancel_event):
                forced = 130
                break
            if deadline is not None and time.monotonic() >= deadline:
                forced = 124
                break
            step = poll_interval
            if deadline is not None:
                step = min(step, max(0.0, deadline - time.monotonic()))
            if cancel_event is not None and hasattr(cancel_event, "wait"):
                cancel_event.wait(step)
            else:
                time.sleep(step)
        if forced is not None:
            _terminate_process(proc, terminate_grace, new_session=new_session)
            returncode = forced
        else:
            returncode = proc.returncode
    except BaseException:
        _terminate_process(proc, terminate_grace, new_session=new_session)
        raise
    finally:
        for r in readers:
            r.join(timeout=terminate_grace)
        _close_pipes(proc)
    stdout = "".join(out_chunks)
    stderr = "".join(err_chunks)
    if forced is not None:
        stderr += f"\norbitopt.execution: subprocess terminated ({'cancelled' if forced == 130 else 'timeout'})\n"
    return subprocess.CompletedProcess(proc.args, returncode, stdout, stderr)


__all__ = [
    "RECORD_FILENAME", "RECORD_KIND", "RECORD_SCHEMA_VERSION", "DIGEST_PREFIX",
    "CancelledError", "CancellationToken", "ExecutionContext", "ExecutionError",
    "JobRecord", "JobStatus", "artifact_id", "atomic_write_bytes", "atomic_write_json",
    "atomic_write_text", "canonical_digest", "content_digest", "load_record", "record_path",
    "replay_job", "run_command", "run_job", "verify_job",
]
