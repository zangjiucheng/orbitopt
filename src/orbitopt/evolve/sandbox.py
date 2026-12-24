"""Run an untrusted candidate program and score its answer in this trusted process.

The candidate is Python source that defines ``solve(problem)`` and returns a decision vector. It runs alone in a
locked-down interpreter that sees the standard library and one empty scratch directory::

    result = run_candidate(source, problem, Limits(cpu_s=5))
    if result.score is not None: ...

The two processes exchange one JSON object per line. The child sends ``ready``, ``evaluate`` and ``answer``; only the
``x`` of a message is read, and in a traced run the ``idle`` of the answer (see ``coverage.py``). This process gates every vector, counts evaluations, kills the child on the first broken
rule, and computes the final score itself after the child is dead.

The caller chooses ``problem.seed``. The same source, problem and seed give the same answer on one machine, because
string hashes are fixed and the global ``random`` generator starts from the seed. A program can still break this: with
the clock, ``os.urandom``, an unseeded ``random.Random()``, the order of a set of objects hashed by address, or by
running close to a time or memory limit.

macOS uses ``sandbox-exec`` with a deny-default profile and a watchdog for memory and CPU time. Linux (x86-64) uses Landlock, seccomp
and rlimits, which need no privileges, no user namespace and no extra package. If the isolation cannot be set up,
:class:`IsolationUnavailable` is raised and the candidate source never leaves this process.

Known gaps: on Linux a candidate can see that a path exists, with its size and times, but not its content. On macOS
memory and CPU time are sampled every ``POLL_S``, so a fast candidate overshoots the memory limit before it dies, and
a sleeping candidate outlives this process if this process is killed with SIGKILL. A kernel exploit is out of scope.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
from dataclasses import dataclass, fields
from pathlib import Path

from .coverage import Block, parse_report
from .problem import Problem, Reason, Rejection, Score, gate

POLL_S = 0.01
MAX_FILES = 256
CHILD_ENVIRONMENT = {"PYTHONHASHSEED": "0"}

# (deny default) does not cover process-info on macOS. Without the explicit rule a candidate can read this process's
# environment through the KERN_PROCARGS2 sysctl.
MACOS_PROFILE = """
(version 1)
(deny default)
(deny process-info*)
(allow process-exec* (literal (param "EXE")))
(allow signal (target self))
(allow sysctl-read (sysctl-name "kern.osrelease" "kern.ostype" "kern.osversion" "kern.version" "kern.hostname"
                                "hw.machine" "hw.pagesize" "hw.pagesize_compat" "hw.ncpu" "hw.logicalcpu"))
(allow file-read* (literal "/") (literal "/dev/null") (literal "/dev/urandom") (literal (param "EXE"))
                  (subpath "/usr/lib") (subpath "/System/Library") (subpath (param "STDLIB")))
(allow file-read* (require-all (subpath (param "LIBRARIES")) (regex #"\\.dylib$")))
(deny file-read* (subpath (param "SITE_PACKAGES")))
(allow file-read* (subpath (param "WORK")))
(allow file-write-create (require-all (subpath (param "WORK")) (vnode-type REGULAR-FILE)))
(allow file-write-data file-write-unlink (require-all (subpath (param "WORK")) (require-not (literal (param "WORK")))))
"""


class IsolationUnavailable(RuntimeError):
    """This machine cannot isolate a candidate, so nothing was run."""


@dataclass(frozen=True)
class Limits:
    """The candidate always gets exactly one process. ``wall_s`` includes the time spent in ``problem.score``."""

    cpu_s: int = 10
    wall_s: float = 30.0
    memory_bytes: int = 512 << 20
    disk_bytes: int = 16 << 20
    output_bytes: int = 64 << 10
    message_bytes: int = 64 << 10

    def __post_init__(self):
        for field in fields(self):
            if not getattr(self, field.name) > 0:
                raise ValueError(f"{field.name} must be positive")
        if type(self.cpu_s) is not int:
            raise ValueError("cpu_s must be a whole number of seconds")


@dataclass(frozen=True)
class RunResult:
    """``x`` and ``score`` are set exactly when ``reason`` is ``SCORED``. ``log`` is untrusted candidate output.
    ``idle`` is what a traced run claims about blocks that it did not reach, None without a well-formed claim."""

    reason: Reason
    detail: str
    x: tuple[float, ...] | None
    score: Score | None
    evaluations: int
    cpu_s: float
    wall_s: float
    log: str
    idle: frozenset[Block] | None = None


def run_candidate(source: str, problem: Problem, limits: Limits = Limits(), seed: int = 0,
                  trace: bool = False) -> RunResult:
    """``trace`` also asks which blocks of the program ran. It slows the program down a little, so scores come from
    runs without it."""
    root = Path(tempfile.mkdtemp(prefix="orbitopt-evolve-")).resolve()
    try:
        work, canary = root / "work", root / "canary"
        work.mkdir()
        canary.write_text("outside the sandbox")
        config = {"work": str(work), "canary": str(canary), "cpu_s": limits.cpu_s, "disk_bytes": limits.disk_bytes,
                  "memory_bytes": limits.memory_bytes, **_interpreter()}
        with _Child(_command(config), work, limits) as child:
            return _converse(child, config, source, problem, seed, trace)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def _converse(child: _Child, config: dict, source: str, problem: Problem, seed: int,
              trace: bool) -> RunResult:
    x, score, evaluations, idle = None, None, 0, None
    try:
        child.send(config)
        try:
            ready = child.receive()
        except Rejection:
            ready = None
        if ready != {"type": "ready"}:
            child.close()
            if child.verdict[0] in (Reason.NO_ANSWER, Reason.CANDIDATE_ERROR):
                raise IsolationUnavailable(f"the sandbox did not start: {child.log.strip() or child.exit_code}")
            raise Rejection(*child.verdict)
        if sys.platform == "darwin" and _macos_usage(child.pid) is None:
            raise IsolationUnavailable("cannot measure the candidate's memory and CPU time")
        child.send({"source": source, "lower": problem.lower, "upper": problem.upper, "budget": problem.budget,
                    "seed": seed, "trace": trace})
        while True:
            message = child.receive()
            kind = message.get("type") if type(message) is dict else None
            if kind not in ("evaluate", "answer") or "x" not in message:
                raise Rejection(Reason.MALFORMED_MESSAGE, "expected an evaluate or answer object with an x")
            if kind == "evaluate" and evaluations >= problem.budget:
                raise Rejection(Reason.BUDGET_EXCEEDED, f"asked for more than {problem.budget} evaluations")
            vector = gate(problem, message["x"])
            if kind == "answer":
                break
            evaluations += 1
            result = problem.score(vector)
            child.send({"objective": result.objective, "valid": result.valid, "reason": result.reason,
                        "violations": result.violations})
        child.close(Reason.SCORED)
        if child.verdict[0] is Reason.SCORED:
            x, score = vector, problem.score(vector)
            idle = parse_report(message.get("idle"), source) if trace else None
    except Rejection as rejection:
        child.close(rejection.reason, rejection.detail)
    reason, detail = child.verdict
    return RunResult(reason, detail, x, score, evaluations, child.cpu_s, child.wall_s, child.log, idle)


class _Child:
    """One sandboxed process. The first call to ``stop`` decides the verdict, whichever thread makes it."""

    def __init__(self, command: list[str], work: Path, limits: Limits):
        self.verdict: tuple[Reason, str] | None = None
        self.log = ""
        self.cpu_s = self.wall_s = 0.0
        self.exit_code: int | None = None
        self._work, self._limits = work, limits
        self._lock, self._closing = threading.Lock(), threading.Event()
        self._received = b""
        self._started = time.monotonic()
        self._process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, bufsize=0, cwd=work, env=CHILD_ENVIRONMENT,
                                         start_new_session=True)
        self.pid = self._process.pid
        self._watcher = threading.Thread(target=self._watch, daemon=True)
        self._logger = threading.Thread(target=self._drain_log, daemon=True)
        self._watcher.start()
        self._logger.start()

    def __enter__(self) -> _Child:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def send(self, message: dict) -> None:
        data = memoryview(json.dumps(message, allow_nan=False).encode() + b"\n")
        try:
            while data:
                data = data[self._process.stdin.write(data):]
        except BrokenPipeError:
            pass  # the child is gone; the next receive says why

    def receive(self):
        limit = self._limits.message_bytes
        while b"\n" not in self._received:
            if len(self._received) > limit:
                raise Rejection(Reason.MESSAGE_TOO_LARGE, f"a message is longer than {limit} bytes")
            chunk = os.read(self._process.stdout.fileno(), 65536)
            if not chunk:
                raise Rejection(Reason.NO_ANSWER, "the candidate ended without an answer")
            self._received += chunk
        line, _, self._received = self._received.partition(b"\n")
        if len(line) > limit:
            raise Rejection(Reason.MESSAGE_TOO_LARGE, f"a message is longer than {limit} bytes")
        try:
            return json.loads(line)
        except (ValueError, RecursionError) as error:
            raise Rejection(Reason.MALFORMED_MESSAGE, f"not JSON: {type(error).__name__}") from None

    def stop(self, reason: Reason, detail: str = "") -> None:
        with self._lock:
            if self.verdict is None:
                self.verdict = (reason, detail)
        self._kill()

    def close(self, reason: Reason = Reason.NO_ANSWER, detail: str = "") -> None:
        """Kill the process group and reap it. The leader is reaped last, so its pid cannot be reused before that."""
        if self.exit_code is not None:
            return
        self.stop(reason, detail)
        self._closing.set()
        self._watcher.join()
        self._logger.join()
        _, status, usage = os.wait4(self.pid, 0)
        self.exit_code = self._process.returncode = os.waitstatus_to_exitcode(status)
        self.wall_s = time.monotonic() - self._started
        self.cpu_s = usage.ru_utime + usage.ru_stime
        for pipe in (self._process.stdin, self._process.stdout, self._process.stderr):
            pipe.close()
        if self.verdict[0] is Reason.NO_ANSWER:
            if self.exit_code == -signal.SIGXCPU or self.cpu_s >= self._limits.cpu_s:
                self.verdict = (Reason.CPU_LIMIT, f"used more than {self._limits.cpu_s} s of CPU time")
            elif self.exit_code not in (0, -signal.SIGKILL):
                last_line = self.log.strip().rpartition("\n")[2]
                self.verdict = (Reason.CANDIDATE_ERROR, last_line or f"exit code {self.exit_code}")

    def _kill(self) -> None:
        try:
            os.killpg(self.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass  # macOS reports EPERM for a group that holds only a zombie

    def _drain_log(self) -> None:
        kept, limit = b"", self._limits.output_bytes
        while chunk := os.read(self._process.stderr.fileno(), 65536):
            if len(kept) + len(chunk) > limit:
                self.stop(Reason.OUTPUT_LIMIT, f"printed more than {limit} bytes")
            kept = (kept + chunk)[:limit]
        self.log = kept.decode("utf-8", "replace")

    def _watch(self) -> None:
        try:
            while not self._closing.wait(POLL_S):
                if broken := self._broken_limit():
                    return self.stop(*broken)
        finally:
            self._kill()  # a watchdog that stops for any reason, a bug included, takes the child with it

    def _broken_limit(self) -> tuple[Reason, str] | None:
        limits = self._limits
        if time.monotonic() - self._started > limits.wall_s:
            return Reason.WALL_LIMIT, f"ran longer than {limits.wall_s} s"
        if sys.platform == "darwin" and (usage := _macos_usage(self.pid)):
            cpu_s, memory_bytes = usage
            if cpu_s > limits.cpu_s:
                return Reason.CPU_LIMIT, f"used more than {limits.cpu_s} s of CPU time"
            if memory_bytes > limits.memory_bytes:
                return Reason.MEMORY_LIMIT, f"used more than {limits.memory_bytes} bytes of memory"
        sizes = _file_sizes(self._work)
        if len(sizes) > MAX_FILES or sum(sizes) > limits.disk_bytes:
            return Reason.DISK_LIMIT, f"wrote more than {limits.disk_bytes} bytes or {MAX_FILES} files"
        return None


def _file_sizes(directory: Path) -> list[int]:
    sizes = []
    with os.scandir(directory) as entries:
        for entry in entries:
            try:
                sizes.append(entry.stat(follow_symlinks=False).st_size)
            except FileNotFoundError:
                pass
            if len(sizes) > MAX_FILES:
                break
    return sizes


def _macos_usage(pid: int) -> tuple[float, int] | None:
    """CPU seconds and physical memory in bytes, compressed pages included. macOS enforces neither for us: RLIMIT_AS
    does nothing, and a process that ignores SIGXCPU runs on past the hard RLIMIT_CPU."""
    system = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    usage = (ctypes.c_uint64 * 12)()  # struct rusage_info_v0: a 16-byte uuid, then 64-bit counters
    if system.proc_pid_rusage(pid, 0, ctypes.byref(usage)) != 0:
        return None
    timebase = (ctypes.c_uint32 * 2)()
    system.mach_timebase_info(ctypes.byref(timebase))
    return (usage[2] + usage[3]) * timebase[0] / timebase[1] / 1e9, usage[9]


def _interpreter() -> dict:
    """The base interpreter's own files, not a virtual environment's."""
    executable = os.path.realpath(getattr(sys, "_base_executable", None) or sys.executable)
    stdlib = os.path.realpath(sysconfig.get_path("stdlib"))
    return {"executable": executable, "stdlib": stdlib, "libraries": os.path.dirname(stdlib)}


def _command(config: dict) -> list[str]:
    # Not -I: it ignores PYTHONHASHSEED. The rest of -I is covered by CHILD_ENVIRONMENT being the whole environment,
    # by -S, which also drops the user's site directory, and by _child.py taking the current directory off sys.path.
    python = [config["executable"], "-S", "-B", "-u", "-X", "utf8", "-c",
              Path(__file__).with_name("_child.py").read_text(encoding="utf-8")]
    if sys.platform == "linux" and platform.machine() == "x86_64":
        return python
    if sys.platform == "darwin" and os.access("/usr/bin/sandbox-exec", os.X_OK):
        parameters = {"EXE": config["executable"], "STDLIB": config["stdlib"], "LIBRARIES": config["libraries"],
                      "SITE_PACKAGES": config["stdlib"] + "/site-packages", "WORK": config["work"]}
        return ["/usr/bin/sandbox-exec", *(part for name, value in parameters.items()
                                           for part in ("-D", f"{name}={value}")), "-p", MACOS_PROFILE, *python]
    raise IsolationUnavailable(f"no sandbox for {sys.platform} on {platform.machine()}")
