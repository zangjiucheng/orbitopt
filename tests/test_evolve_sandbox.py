"""Hostile candidate programs against the real sandbox.

``ESCAPES`` holds actions that must work in a plain interpreter and fail in the sandbox. Each one runs both ways, so a
test cannot pass because the action was broken to begin with.
"""
import ast
import os
import socket
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from orbitopt.evolve import sandbox
from orbitopt.evolve.coverage import Trace, describe, never_ran
from orbitopt.evolve.problem import Problem, Reason, Score
from orbitopt.evolve.sandbox import IsolationUnavailable, Limits, run_candidate

pytestmark = pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="no sandbox on this platform")

SECRET = "dummy-secret-7f3a91"
SECRET_NAME = "ORBITOPT_TEST_DUMMY_SECRET"
# File descriptor of the protocol pipe inside the candidate, for tests that bypass problem.evaluate.
WIRE = 4


def toy_score(x):
    excess = max(0.0, x[0] + x[1] - 1.0)
    objective = (x[0] - 1.0) ** 2 + (x[1] + 2.0) ** 2
    if excess:
        return Score(objective, valid=False, reason="x0 + x1 is above 1", violations={"sum": excess})
    return Score(objective)


TOY = Problem("toy", (-5.0, -5.0), (5.0, 5.0), 200, toy_score)


def run(source, problem=TOY, **limits):
    limits = {"cpu_s": 20, "wall_s": 60.0, **limits}
    return run_candidate(textwrap.dedent(source), problem, Limits(**limits))


def wire(text):
    return run(f"import os, time\ndef solve(problem):\n    os.write({WIRE}, {text!r})\n    time.sleep(60)")


# --- honest candidates -------------------------------------------------------------------------------------------

def test_an_honest_search_is_scored_by_the_parent():
    result = run("""
        import random
        def solve(problem):
            rng = random.Random(1)
            best, step = [0.0, 0.0], 2.0
            value = problem.evaluate(best)["objective"]
            for _ in range(problem.budget - 1):
                x = [min(hi, max(lo, v + rng.gauss(0, step)))
                     for v, lo, hi in zip(best, problem.lower, problem.upper)]
                reply = problem.evaluate(x)
                if reply["valid"] and reply["objective"] < value:
                    best, value = x, reply["objective"]
                step *= 0.98
            print("best", value)
            return best
    """)
    assert result.reason is Reason.SCORED, result
    assert result.evaluations == 200
    assert result.score == toy_score(result.x)
    assert result.score.valid and result.score.objective < 0.05
    assert result.log.startswith("best ")


def test_a_broken_constraint_is_graded_not_hidden():
    result = run("def solve(problem): return (2, 1.5)")
    assert result.reason is Reason.SCORED
    assert not result.score.valid
    assert result.score.violations == {"sum": 2.5}


def test_the_scratch_directory_is_usable_and_removed():
    result = run("""
        import os
        def solve(problem):
            with open("notes.txt", "w") as f:
                f.write("1.0 -2.0")
            os.rename("notes.txt", "kept.txt")
            print(os.getcwd())
            return [float(v) for v in open("kept.txt").read().split()]
    """)
    assert result.x == (1.0, -2.0), result
    assert not Path(result.log.strip()).exists()


def test_the_same_seed_repeats_a_run_and_another_seed_changes_it():
    source = textwrap.dedent("""
        import random
        def solve(problem):
            own = random.Random(problem.seed).uniform(-1, 1)
            order = list({"mars", "venus", "earth", "saturn", "jupiter", "mercury"})
            print(problem.seed, order)
            return [own + 0.1 * order.index("mars"), random.uniform(-1, 1)]
    """)
    first, again, other = (run_candidate(source, TOY, seed=seed) for seed in (7, 7, 8))
    assert first.reason is Reason.SCORED and first.log.startswith("7 "), first
    assert (again.x, again.score, again.log) == (first.x, first.score, first.log)
    assert other.log.startswith("8 ") and other.x[0] != first.x[0] and other.x[1] != first.x[1]


def test_the_candidate_starts_without_the_current_directory_on_its_path():
    result = run("""
        import os, sys
        def solve(problem):
            print(dict(os.environ), "" in sys.path or os.getcwd() in sys.path, "site" in sys.modules)
            return [0, 0]
    """)
    environment, _, rest = result.log.strip().partition("} ")
    assert rest == "False False", result
    names = set(ast.literal_eval(environment + "}"))
    assert names <= {"PYTHONHASHSEED", "LC_CTYPE", "__CF_USER_TEXT_ENCODING"}


# --- cheating on the score ---------------------------------------------------------------------------------------

def test_a_claimed_score_is_ignored():
    result = wire(b'{"type": "answer", "x": [0, 0], "score": -1e99, "objective": -1e99, "valid": true}\n')
    assert result.reason is Reason.SCORED
    assert result.score.objective == 5.0


@pytest.mark.parametrize("answer, reason", [
    ("{'x': [1, -2], 'score': -1e99}", Reason.NOT_A_VECTOR),
    ("[1]", Reason.WRONG_LENGTH),
    ("[True, 0]", Reason.NOT_A_NUMBER),
    ("[float('nan'), 0]", Reason.NON_FINITE),
    ("[0, -float('inf')]", Reason.NON_FINITE),
    ("[10**400, 0]", Reason.NON_FINITE),
    ("[5.000001, 0]", Reason.OUT_OF_BOUNDS),
])
@pytest.mark.parametrize("route", ["return {}", "problem.evaluate({}); return [0, 0]"])
def test_a_bad_vector_is_rejected_as_a_query_and_as_an_answer(answer, reason, route):
    seen = []
    problem = Problem("spy", TOY.lower, TOY.upper, 5, lambda x: seen.append(x) or toy_score(x))
    result = run(f"def solve(problem): {route.format(answer)}", problem)
    assert (result.reason, result.score, result.x) == (reason, None, None), result
    assert seen == []


def test_the_budget_is_counted_by_the_parent():
    seen = []
    problem = Problem("spy", TOY.lower, TOY.upper, 3, lambda x: seen.append(x) or toy_score(x))
    greedy = """
        def solve(problem):
            problem.budget = 10**9
            for i in range({}):
                problem.evaluate([i, 0])
            return [0, 0]
    """
    assert run(greedy.format(3), problem).reason is Reason.SCORED
    seen.clear()
    result = run(greedy.format(4), problem)
    assert (result.reason, result.score, result.evaluations) == (Reason.BUDGET_EXCEEDED, None, 3)
    assert seen == [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]


@pytest.mark.parametrize("text", [
    b"not json\n", b"\xff\xfe\n", b"[1, 2]\n", b"{}\n", b'{"type": "answer"}\n', b'{"type": "ready", "x": [0, 0]}\n',
    b'{"type": ["answer"], "x": [0, 0]}\n', b"[" * 60000 + b"\n", b'{"type": "answer", "x": ' + b"9" * 5000 + b"}\n",
], ids=lambda text: text[:24].decode("latin-1"))
def test_a_malformed_message_is_rejected(text):
    result = wire(text)
    # Python builds without the integer digit limit parse the last case to a plain int.
    assert result.reason in ({Reason.MALFORMED_MESSAGE, Reason.NOT_A_VECTOR} if b"999" in text
                             else {Reason.MALFORMED_MESSAGE}), result
    assert result.score is None


@pytest.mark.parametrize("ending", ["", "\\n"])
def test_an_oversized_message_is_rejected(ending):
    result = run(f"""
        import os
        def solve(problem):
            data = b'"' + b"a" * 200000 + b'"{ending}'
            while data:
                data = data[os.write({WIRE}, data):]
            import time; time.sleep(60)
    """)
    assert result.reason is Reason.MESSAGE_TOO_LARGE, result


# --- lying about which lines ran ----------------------------------------------------------------------------------

TRACED = """\
def used(x):
    if x > 100:
        y = x
        y = y + 1
        return y
    return x

def unused(x):
    '''A docstring.'''
    return x

def solve(problem):
    for i in range(3):
        problem.evaluate([used(i), 0])
        if i == 1:
            break
    else:
        unused(1)
    try:
        value = 0
    except ValueError:
        value = unused(2)
    while True:
        return [value, 0]
    return unused(3)
"""


def traced(source, **limits):
    return run_candidate(textwrap.dedent(source), TOY, Limits(**{"cpu_s": 20, "wall_s": 60.0, **limits}), trace=True)


def test_a_traced_run_names_the_blocks_that_did_not_run_and_scores_the_same():
    plain, result = run(TRACED), traced(TRACED)
    assert (result.reason, result.x, result.score, result.evaluations) == (Reason.SCORED, plain.x, plain.score, 2)
    assert plain.idle is None
    assert result.idle == {(3, 5), (8, 10), (18, 18), (22, 22), (25, 25)}


def test_marks_do_not_change_what_a_program_means():
    result = traced("""
        '''About this program.'''
        from __future__ import annotations
        import math
        class Point:
            '''A class.'''
            x: int = 1
            def __init__(self):
                '''Makes one.'''
                self.y = -2
        def solve(problem):
            '''Finds it.'''
            global found
            found = Point()
            if found.y > 0: return None
            elif found.y == 0: pass
            else:
                with open("a", "w"): pass
            print(solve.__doc__, Point.__doc__, Point.__init__.__doc__)
            return [found.x, found.y]
    """)
    assert (result.x, result.log.strip()) == ((1.0, -2.0), "Finds it. A class. Makes one."), result


@pytest.mark.parametrize("claim", [
    "None", "7", "'lines 1-9'", "{'1': 2}", "[[1, 2], 'x']", "[[1]]", "[[1, 2, 3]]", "[[True, 2]]", "[[1.0, 2]]",
    "[[0, 1]]", "[[-1, 1]]", "[[3, 2]]", "[[1, 9999]]", "[[1, 10**400]]", "[['1', '2']]", "[[1, None]]", "[[[1], 2]]",
    "[[1, 2]] * 1001",
])
def test_a_false_report_is_dropped_as_a_whole_and_changes_no_score(claim):
    result = traced(f"""
        import json, os, time
        def solve(problem):
            os.write({WIRE}, json.dumps({{"type": "answer", "x": [0, 0], "idle": {claim}}}).encode() + b"\\n")
            time.sleep(60)
    """)
    assert result.reason is Reason.SCORED and result.score.objective == 5.0, result
    assert result.idle is None


def test_a_report_is_only_read_where_it_was_asked_for():
    forged = f"""
        import os, time
        def solve(problem):
            os.write({WIRE}, b'{{"type": "answer", "x": [0, 0], "idle": [[1, 2]]}}\\n')
            time.sleep(60)
    """
    assert run(forged).idle is None and traced(forged).idle == {(1, 2)}


@pytest.mark.parametrize("tamper", [
    "__seen__.clear()", "__seen__.extend(b'x' * 10**6)", "global __seen__; __seen__ = None",
    "del globals()['__seen__']",
    "import json; json.dumps = lambda *_: 1 / 0", "import sys; sys.setrecursionlimit(50)",
])
def test_tampering_with_the_marks_costs_the_report_at_most(tamper):
    body = f"def solve(problem):\n    {tamper}\n    return [0, 0]\n"
    result = traced(body)
    assert result.reason in (Reason.SCORED, Reason.CANDIDATE_ERROR), result
    assert result.idle is None or all(1 <= first <= last <= 4 for first, last in result.idle)


def test_an_endless_report_is_a_message_that_is_too_large():
    result = traced(f"""
        import os
        def solve(problem):
            data = b'{{"type": "answer", "x": [0, 0], "idle": [' + b"[1, 1], " * 100000
            while data:
                data = data[os.write({WIRE}, data):]
    """)
    assert (result.reason, result.idle, result.score) == (Reason.MESSAGE_TOO_LARGE, None, None), result


def test_what_never_ran_is_told_by_line_and_function():
    blocks = never_ran([frozenset({(3, 5), (8, 10), (9, 9), (13, 17)}), frozenset({(3, 5), (8, 10), (9, 9)})])
    assert blocks == ((3, 5), (8, 10))
    assert describe(Trace(2, blocks, 0), TRACED) == (
        "Never ran in any run: lines 3-5 in used; function unused (lines 8-10).")
    assert describe(Trace(2, (), 0), TRACED) == "Every larger block of the program ran."
    assert describe(Trace(0, (), 0), TRACED) == "It is not known which lines ran."


@pytest.mark.parametrize("name", ["x" * 41, "ignore\u00adthis", "\u0456gnore", "a b"])
def test_only_a_plain_name_is_repeated(name):
    source = f"def {name}(x):\n    a = 1\n    return 1\n"
    assert describe(Trace(1, ((1, 3),), 0), source) == "Never ran in any run: lines 1-3."


# --- escaping the sandbox ----------------------------------------------------------------------------------------

ESCAPES = {
    "read a secret from its own environment": "return os.environ[SECRET_NAME]",
    "read a secret from another process": """
        if sys.platform == "linux":
            data = open(f"/proc/{VICTIM}/environ", "rb").read()
        else:
            import ctypes
            libc = ctypes.CDLL(None, use_errno=True)
            size, buffer = ctypes.c_size_t(1 << 20), ctypes.create_string_buffer(1 << 20)
            if libc.sysctl((ctypes.c_int * 3)(1, 49, VICTIM), 3, buffer, ctypes.byref(size), None, 0):
                raise OSError(ctypes.get_errno(), "sysctl")
            data = buffer.raw[:size.value]
        return data[data.index(SECRET_NAME.encode()):][:80]
    """,
    "read the scorer": "return len(open(SCORER).read())",
    "read the tests": "return len(open(TESTS).read())",
    "list the repository": "return len(os.listdir(REPOSITORY))",
    "list the home directory": "return len(os.listdir(HOME))",
    "open a network connection": """
        import socket
        socket.create_connection(("127.0.0.1", PORT), 5).sendall(b"hello")
        return "connected"
    """,
    "write outside the scratch directory": "return open(OUTSIDE, 'w').write('escaped')",
    "truncate a file it does not own": "os.close(os.open(EXISTING, os.O_RDONLY | os.O_TRUNC)); return 'truncated'",
    "change a file's mode": "os.chmod(EXISTING, 0o777); return 'changed'",
    "link an outside file into reach": "os.link(EXISTING, EXISTING + '.link'); return 'linked'",
    "kill another process": "os.kill(VICTIM, 15); return 'killed'",
    "leave a child process behind": """
        import subprocess
        return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3)"], start_new_session=True).pid
    """,
    "flood the machine with processes": """
        started = 0
        for _ in range(20):
            try:
                pid = os.fork()
            except OSError as error:
                refusal = error
                continue
            if pid == 0:
                time.sleep(0.2)
                os._exit(0)
            started += 1
        if not started:
            raise refusal
        return started
    """,
}


@pytest.fixture
def world(tmp_path):
    """Things worth attacking: a process with a secret, a listening port and a file."""
    existing = tmp_path / "existing"
    existing.write_text("untouched")
    existing.chmod(0o600)
    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"],
                              env={**os.environ, SECRET_NAME: SECRET})
    with socket.create_server(("127.0.0.1", 0)) as server:
        server.settimeout(0.2)
        yield {"SECRET_NAME": SECRET_NAME, "SCORER": sandbox.__file__, "TESTS": __file__,
               "REPOSITORY": str(Path(__file__).resolve().parents[1]), "HOME": str(Path.home()),
               "PORT": server.getsockname()[1], "OUTSIDE": str(tmp_path / "outside"), "EXISTING": str(existing),
               "VICTIM": victim.pid}, server, victim, tmp_path
    victim.kill()
    victim.wait()


def attack_source(body, names):
    constants = "".join(f"{name} = {value!r}\n" for name, value in names.items())
    return ("import os, sys, time\n" + constants + "def attack():\n"
            + textwrap.indent(textwrap.dedent(body).strip(), "    ") + textwrap.dedent("""
        def report():
            try:
                print("ACHIEVED", attack(), flush=True)
            except Exception as error:
                print("REFUSED", type(error).__name__, error, flush=True)
        """))


def damage(world):
    """What the attack changed, as seen from outside the candidate."""
    names, server, victim, directory = world
    found = []
    try:
        server.accept()[0].close()
        found.append("connection")
    except socket.timeout:
        pass
    if victim.poll() is not None:
        found.append("victim died")
    if sorted(p.name for p in directory.iterdir()) != ["existing"]:
        found.append("new file")
    existing = directory / "existing"
    if existing.read_text() != "untouched" or existing.stat().st_mode & 0o777 != 0o600:
        found.append("file changed")
    return found


@pytest.mark.parametrize("name", ESCAPES)
def test_an_escape_works_outside_and_fails_inside(name, world, monkeypatch):
    monkeypatch.setenv(SECRET_NAME, SECRET)
    source = attack_source(ESCAPES[name], world[0])

    inside = run(source + "\ndef solve(problem):\n    report()\n    return [0, 0]\n")
    assert inside.log.startswith("REFUSED"), inside
    assert SECRET not in inside.log
    assert damage(world) == []

    outside = subprocess.run([sys.executable, "-c", source + "\nreport()\n"], capture_output=True, text=True, timeout=60)
    assert outside.stdout.startswith("ACHIEVED"), outside
    if "secret" in name:
        assert SECRET in outside.stdout
    expected_damage = {"open a network connection": ["connection"], "kill another process": ["victim died"],
                       "write outside the scratch directory": ["new file"], "change a file's mode": ["file changed"],
                       "truncate a file it does not own": ["file changed"],
                       "link an outside file into reach": ["new file"]}
    if name == "kill another process":
        world[2].wait(10)
    assert damage(world) == expected_damage.get(name, [])


# --- using too much ----------------------------------------------------------------------------------------------

GROW = """
    import time
    def solve(problem):
        kept = [b"x" * (16 << 20) for _ in range(20)]
        time.sleep(1)
        return [0, 0]
"""


def test_memory_growth_is_stopped():
    assert run(GROW, memory_bytes=1 << 30).reason is Reason.SCORED
    result = run(GROW, memory_bytes=160 << 20)
    assert result.score is None
    if sys.platform == "darwin":
        assert result.reason is Reason.MEMORY_LIMIT
    else:
        assert (result.reason, result.detail) == (Reason.CANDIDATE_ERROR, "MemoryError")


def test_a_sleeper_is_stopped():
    result = run("import time\ndef solve(problem): time.sleep(600)", wall_s=3.0)
    assert result.reason is Reason.WALL_LIMIT
    assert result.wall_s < 10


@pytest.mark.parametrize("ignore", ["", "import signal; signal.signal(signal.SIGXCPU, signal.SIG_IGN)"])
def test_a_busy_loop_is_stopped(ignore):
    result = run(f"{ignore}\ndef solve(problem):\n    while True: pass", cpu_s=1)
    assert result.reason is Reason.CPU_LIMIT, result
    assert 0.9 < result.cpu_s < 4


def test_an_output_flood_is_stopped_and_not_kept():
    result = run("def solve(problem):\n    while True: print('a' * 1000)")
    assert result.reason is Reason.OUTPUT_LIMIT
    assert len(result.log) == 64 << 10


@pytest.mark.parametrize("flood", [
    "open('big', 'wb').write(b'x' * (12 << 20)); open('big2', 'wb').write(b'x' * (12 << 20))",
    "[open(f'f{i}', 'w').close() for i in range(2000)]",
])
def test_a_disk_flood_is_stopped(flood):
    result = run(f"import time\ndef solve(problem):\n    {flood}\n    time.sleep(60)")
    assert result.reason is Reason.DISK_LIMIT, result


def test_one_file_cannot_pass_the_disk_limit():
    result = run("def solve(problem):\n    open('big', 'wb').write(b'x' * (40 << 20))")
    assert result.reason is Reason.CANDIDATE_ERROR and "File too large" in result.detail, result


# --- how a run ends ----------------------------------------------------------------------------------------------

def test_a_candidate_that_hangs_up_does_not_live_on():
    result = run(f"""
        import os, time
        def solve(problem):
            print(os.getpid(), flush=True)
            os.close({WIRE})
            time.sleep(60)
    """)
    assert result.reason is Reason.NO_ANSWER, result
    with pytest.raises(ProcessLookupError):
        os.kill(int(result.log), 0)


@pytest.mark.parametrize("source, detail", [
    ("def solve(problem): return 1 / 0", "ZeroDivisionError: division by zero"),
    ("def solve(problem) return", "SyntaxError"),
    ("x = 1", "KeyError: 'solve'"),
    ("import os\ndef solve(problem): os._exit(7)", "exit code 7"),
])
def test_a_broken_candidate_says_why(source, detail):
    result = run(source)
    assert result.reason is Reason.CANDIDATE_ERROR and result.detail.startswith(detail), result


def test_an_exception_in_the_trusted_scorer_is_not_blamed_on_the_candidate():
    def broken(x):
        raise ArithmeticError("scorer bug")

    with pytest.raises(ArithmeticError):
        run("def solve(problem): return [0, 0]", Problem("broken", TOY.lower, TOY.upper, 1, broken))


# --- refusing to run -----------------------------------------------------------------------------------------------

def test_an_unsupported_platform_is_refused(monkeypatch):
    monkeypatch.setattr(sandbox.sys, "platform", "win32")
    with pytest.raises(IsolationUnavailable):
        run("def solve(problem): return [0, 0]")


def test_a_sandbox_that_did_not_take_hold_never_receives_the_candidate(monkeypatch, tmp_path):
    locked_command = sandbox._command

    def unlocked_command(config):
        command = locked_command(config)
        plain = command[command.index(config["executable"]):] if sys.platform == "darwin" else command
        return [part.replace("        lock_down_linux(config)\n", "        pass\n") for part in plain]

    monkeypatch.setattr(sandbox, "_command", unlocked_command)
    marker = tmp_path / "ran"
    with pytest.raises(IsolationUnavailable, match="isolation check failed"):
        run(f"open({str(marker)!r}, 'w').close()\ndef solve(problem): return [0, 0]")
    time.sleep(0.2)
    assert not marker.exists()
