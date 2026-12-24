"""Runs inside the sandbox. ``sandbox.py`` passes this file's text to ``python -c``, so it must stay stdlib only.

It locks the process down, proves the lock by trying what must fail, and only then asks the parent for the candidate
source. The parent trusts nothing this process says after that point.
"""
import sys

sys.path[:] = [entry for entry in sys.path if entry]  # python -c puts the current directory first

import json
import os
import resource

# Linux x86-64 system calls a single-threaded Python program needs. Anything else fails with EPERM. There is no call
# here that creates a process or thread, opens a socket, signals or traces a process, or changes file metadata: the
# last matters because Landlock does not cover chmod, chown, utime and xattr.
ALLOWED_SYSCALLS = {
    "read": 0, "write": 1, "open": 2, "close": 3, "stat": 4, "fstat": 5, "lstat": 6, "poll": 7, "lseek": 8,
    "mmap": 9, "mprotect": 10, "munmap": 11, "brk": 12, "rt_sigaction": 13, "rt_sigprocmask": 14,
    "rt_sigreturn": 15, "pread64": 17, "pwrite64": 18, "readv": 19, "writev": 20, "access": 21, "pipe": 22,
    "select": 23, "sched_yield": 24, "mremap": 25, "madvise": 28, "dup": 32, "dup2": 33, "pause": 34,
    "nanosleep": 35, "getitimer": 36, "alarm": 37, "setitimer": 38, "getpid": 39, "exit": 60, "uname": 63,
    "fsync": 74, "fdatasync": 75, "ftruncate": 77, "getcwd": 79, "rename": 82, "unlink": 87, "umask": 95,
    "gettimeofday": 96, "getrlimit": 97, "getrusage": 98, "sysinfo": 99, "times": 100, "getuid": 102,
    "getgid": 104, "geteuid": 107, "getegid": 108, "getppid": 110, "sigaltstack": 131, "gettid": 186, "time": 201,
    "futex": 202, "sched_getaffinity": 204, "getdents64": 217, "restart_syscall": 219, "clock_gettime": 228,
    "clock_getres": 229, "clock_nanosleep": 230, "exit_group": 231, "openat": 257, "newfstatat": 262,
    "unlinkat": 263, "renameat": 264, "faccessat": 269, "pselect6": 270, "ppoll": 271, "dup3": 292, "pipe2": 293,
    "renameat2": 316, "getrandom": 318, "statx": 332, "close_range": 436, "faccessat2": 439,
}
# (system call, argument index, allowed values). F_SETOWN with F_SETSIG can kill any process of the same user, and
# prlimit64 can change another process's limits, so those arguments are checked.
ALLOWED_ARGUMENTS = (
    (72, 1, (0, 1, 2, 3, 4, 5, 6, 7, 1030)),  # fcntl: F_DUPFD F_GETFD F_SETFD F_GETFL F_SETFL locks F_DUPFD_CLOEXEC
    (16, 1, (0x5401, 0x5413, 0x541B, 0x5450, 0x5451)),  # ioctl: TCGETS TIOCGWINSZ FIONREAD FIONCLEX FIOCLEX
    (302, 0, (0,)),  # prlimit64: this process only
)
SYSTEM_LIBRARIES = ("/usr/lib/x86_64-linux-gnu", "/usr/lib64", "/lib64")


def seccomp_program():
    import struct

    load, jump_if_equal, ret = 0x20, 0x15, 0x06
    allow, refuse, kill = 0x7FFF0000, 0x00050001, 0x80000000  # refuse returns EPERM

    def op(code, k, jump_true=0, jump_false=0):
        return struct.pack("=HBBI", code, jump_true, jump_false, k)

    audit_arch_x86_64 = 0xC000003E
    program = [op(load, 4), op(jump_if_equal, audit_arch_x86_64, 1, 0), op(ret, kill), op(load, 0)]
    for number in ALLOWED_SYSCALLS.values():
        program += [op(jump_if_equal, number, 0, 1), op(ret, allow)]
    for number, argument, values in ALLOWED_ARGUMENTS:
        body = [op(load, 16 + 8 * argument)]
        for value in values:
            body += [op(jump_if_equal, value, 0, 1), op(ret, allow)]
        body.append(op(ret, refuse))
        program += [op(jump_if_equal, number, 0, len(body)), *body]
    program.append(op(ret, refuse))
    return b"".join(program), len(program)


def lock_down_linux(config):
    import ctypes
    import glob

    libc = ctypes.CDLL(None, use_errno=True)

    def call(function, *args):
        result = function(*args)
        if result < 0:
            raise OSError(ctypes.get_errno(), "sandbox setup call failed: " + os.strerror(ctypes.get_errno()))
        return result

    def syscall(number, *args):
        return call(libc.syscall, ctypes.c_long(number), *args)

    create_ruleset, add_rule, restrict_self = 444, 445, 446
    # Version 3 is the first that controls truncation. Without it a read-only open can empty a readable file.
    if syscall(create_ruleset, None, ctypes.c_size_t(0), ctypes.c_uint32(1)) < 3:
        raise OSError("the kernel's Landlock version is older than 3")
    write_file, read_file, read_dir, remove_file, make_file, truncate = (1 << bit for bit in (1, 2, 3, 5, 8, 14))
    handled = ctypes.c_uint64((1 << 15) - 1)
    ruleset = syscall(create_ruleset, ctypes.byref(handled), ctypes.c_size_t(8), ctypes.c_uint32(0))

    class Rule(ctypes.Structure):
        _pack_ = 1
        _fields_ = [("access", ctypes.c_uint64), ("fd", ctypes.c_int32)]

    def grant(path, access):
        try:
            fd = os.open(path, os.O_PATH | os.O_CLOEXEC)
        except FileNotFoundError:
            return
        try:
            syscall(add_rule, ruleset, 1, ctypes.byref(Rule(access, fd)), ctypes.c_uint32(0))
        finally:
            os.close(fd)

    def grant_read(path):
        grant(path, read_file | read_dir if os.path.isdir(path) else read_file)

    grant(config["stdlib"], read_dir)
    for entry in os.scandir(config["stdlib"]):
        if entry.name not in ("site-packages", "dist-packages"):
            grant_read(entry.path)
    for path in (*SYSTEM_LIBRARIES, "/etc/ld.so.cache", "/dev/null", "/dev/urandom",
                 *glob.glob(glob.escape(config["libraries"]) + "/*.so*")):
        grant_read(path)
    grant(config["work"], read_file | read_dir | write_file | make_file | remove_file | truncate)

    set_parent_death_signal, set_no_new_privileges, set_seccomp = 1, 38, 22
    zero, one = ctypes.c_ulong(0), ctypes.c_ulong(1)
    call(libc.prctl, set_parent_death_signal, ctypes.c_ulong(9), zero, zero, zero)
    call(libc.prctl, set_no_new_privileges, one, zero, zero, zero)
    syscall(restrict_self, ruleset, ctypes.c_uint32(0))
    os.close(ruleset)

    class Program(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ushort), ("filter", ctypes.c_char_p)]

    code, length = seccomp_program()
    call(libc.prctl, set_seccomp, ctypes.c_ulong(2), ctypes.byref(Program(length, code)), zero, zero)


def set_limits(config):
    limits = {
        resource.RLIMIT_CPU: (config["cpu_s"], config["cpu_s"] + 1),
        resource.RLIMIT_FSIZE: (config["disk_bytes"],) * 2,
        resource.RLIMIT_NOFILE: (32, 32),
        resource.RLIMIT_CORE: (0, 0),
        resource.RLIMIT_NPROC: (0, 0),
    }
    if sys.platform == "linux":
        limits[resource.RLIMIT_AS] = (config["memory_bytes"],) * 2
    for kind, value in limits.items():
        resource.setrlimit(kind, value)


def prove_isolation(config):
    """The parent can read and write ``canary``, reach loopback and fork. This process must be unable to."""
    import _socket

    def connect():
        _socket.socket(_socket.AF_INET, _socket.SOCK_STREAM).connect(("127.0.0.1", 9))

    def fork():
        if os.fork() == 0:
            os._exit(0)

    for name, action in (("read", lambda: os.open(config["canary"], os.O_RDONLY)),
                         ("write", lambda: os.open(config["canary"], os.O_WRONLY)),
                         ("network", connect), ("fork", fork)):
        try:
            action()
        except (PermissionError, BlockingIOError):
            continue
        except OSError as error:
            raise SystemExit(f"isolation check failed: {name} was not refused ({error})")
        raise SystemExit(f"isolation check failed: {name} succeeded")


class Problem:
    """What ``solve(problem)`` receives."""

    def __init__(self, spec, ask):
        self.dimension = len(spec["lower"])
        self.lower = spec["lower"]
        self.upper = spec["upper"]
        self.budget = spec["budget"]
        self.seed = spec["seed"]
        self._ask = ask

    def evaluate(self, x):
        """Return ``{"objective", "valid", "reason", "violations"}``. Costs one evaluation of the budget."""
        return self._ask({"type": "evaluate", "x": x})


def compile_with_marks(source, seen):
    """``source`` with a mark at the start of each block and after each statement that can leave the block it is in.
    ``seen`` gets one zero per mark, which turns to 1 when the mark is reached. Also returns each mark's lines."""
    import ast

    blocks = []

    def mark(first, last):
        blocks.append((first, last))
        seen.append(0)
        return ast.parse(f"__seen__[{len(blocks) - 1}] = 1").body[0]

    def visit(body, first=None):
        """Marks go into ``body``. ``first`` is the line where its block starts, None for a block that always runs."""
        marked, due, last = [], first is not None, body[-1].end_lineno
        for position, statement in enumerate(body):
            text = isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
            if due and not (position == 0 and text):  # a docstring stays first
                marked.append(mark(statement.lineno if first is None else first, last))
                due, first = False, None
            marked.append(statement)
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(statement.body, statement.lineno)
            elif isinstance(statement, ast.ClassDef):
                visit(statement.body)
            else:
                inner = [getattr(statement, name, None) for name in ("body", "orelse", "finalbody")]
                inner += [part.body for part in (*getattr(statement, "handlers", ()), *getattr(statement, "cases", ()))]
                for part in filter(None, inner):
                    visit(part, part[0].lineno)
                    due = True
        body[:] = marked

    tree = ast.parse(source, "candidate.py")
    if tree.body:
        visit(tree.body)
    return compile(tree, "candidate.py", "exec"), blocks


def main():
    config = json.loads(sys.stdin.buffer.readline())
    os.chdir(config["work"])
    set_limits(config)
    if sys.platform == "linux":
        lock_down_linux(config)
    prove_isolation(config)

    # The candidate's own prints go to the log, not into the protocol.
    replies, requests = os.fdopen(os.dup(0), "rb"), os.dup(1)
    os.dup2(os.open("/dev/null", os.O_RDONLY), 0)
    os.dup2(2, 1)

    def send(message):
        data = json.dumps(message).encode() + b"\n"
        while data:
            data = data[os.write(requests, data):]

    def ask(message):
        send(message)
        reply = replies.readline()
        if not reply:
            raise SystemExit("the scorer closed the connection")
        return json.loads(reply)

    start = ask({"type": "ready"})
    import random
    random.seed(start["seed"])
    namespace = {"__name__": "candidate"}
    if not start["trace"]:
        exec(compile(start["source"], "candidate.py", "exec"), namespace)
        send({"type": "answer", "x": namespace["solve"](Problem(start, ask))})
        return
    seen = namespace["__seen__"] = bytearray()
    code, blocks = compile_with_marks(start["source"], seen)
    exec(code, namespace)
    x = namespace["solve"](Problem(start, ask))
    send({"type": "answer", "x": x, "idle": [block for block, hit in zip(blocks, seen) if not hit]})


main()
