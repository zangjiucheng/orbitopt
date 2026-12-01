"""E14C-09: the campaign's code digest covers what a scored run reads, and nothing it does not.

``e14_common.CODE_GLOBS`` names the files the freeze digests. The scope test runs one seed of every scoring shard
kind (every arm, the fault matrix, the formulation suite) on three instances in pipeline-smoke mode, with an audit
hook in the runner and in every walled cell's interpreter, and fails on any file under the repository that the run
read and the digest leaves out. Mock providers stand in for a model; no network call is made.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

import e14_common as C  # noqa: E402

# cqp-projection-d2 reaches the guard's alternate solver through E-adaptive, so a campaign registry that let
# scipy.bayesian_optimization back in would read orbitopt.science and fail here; lp-wyndor-d2 and mo-two-centres-d2
# cover the LP and multi-objective paths.
INSTANCES = ["cqp-projection-d2", "lp-wyndor-d2", "mo-two-centres-d2"]

HOOK = '''
import os, sys
_log, _root = os.environ.get("E14_SCOPE_LOG"), os.environ.get("E14_SCOPE_ROOT")
if _log and _root:
    _fh, _seen = open(_log, "a", buffering=1), set()

    def _hook(event, args):
        if event != "open" or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        mode = args[1] if len(args) > 1 and isinstance(args[1], str) else "r"
        flags = args[2] if len(args) > 2 and isinstance(args[2], int) else 0
        if any(c in mode for c in "wax+") or flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            return
        path = os.path.realpath(os.fsdecode(args[0]))
        if not path.startswith(_root) or path in _seen:
            return
        frame = sys._getframe(1)
        while frame is not None:  # the digest reads every file in scope; those reads are not the run's
            if frame.f_code.co_name == "file_sha256":
                return
            frame = frame.f_back
        _seen.add(path)
        _fh.write(f"{os.getpid()} {path}\\n")

    sys.addaudithook(_hook)
'''


INSTALL_METADATA = (".egg-info", ".dist-info")
"""``pip install -e .`` writes ``src/orbitopt.egg-info``, where the runtime reads its version. That is the install's
metadata (gitignored), not a file of the tree the digest seals, so the scope check skips it."""


def source_of(path: Path) -> Path:
    """A cached ``__pycache__/<name>.cpython-XY.pyc`` stands for the source file it was compiled from."""
    if "__pycache__" in path.parts:
        return path.parent.parent / re.sub(r"\.cpython-\d+(\.opt-\d)?\.pyc$", ".py", path.name)
    return path


@pytest.fixture(scope="module")
def reads(tmp_path_factory):
    work = tmp_path_factory.mktemp("scope")
    (work / "hook").mkdir()
    (work / "hook" / "sitecustomize.py").write_text(HOOK)
    log = work / "reads.log"
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLM_")}
    env.update(E14_SCOPE_LOG=str(log), E14_SCOPE_ROOT=str(C.REPO.resolve()), OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join([str(work / "hook"), str(C.REPO / "src")]))
    bench = [sys.executable, str(BENCH / "bench_e14_end_to_end.py")]
    freeze = ["--freeze-path", str(work / "freeze.json")]
    subprocess.run(bench + ["freeze"] + freeze, env=env, cwd=C.REPO, check=True, capture_output=True)
    subprocess.run(bench + ["run", "--mode", "pipeline-smoke", "--out", str(work / "out"), "--all", "--split",
                            "scoring", "--instances", ",".join(INSTANCES), "--seeds", "0"] + freeze,
                   env=env, cwd=C.REPO, check=True, capture_output=True)
    pids, files = set(), set()
    for line in log.read_text().splitlines():
        pid, _, raw = line.partition(" ")
        path = source_of(Path(raw))
        if path.is_file() and not any(part.endswith(INSTALL_METADATA) for part in path.parts):
            pids.add(pid)
            files.add(path.resolve().relative_to(C.REPO.resolve()).as_posix())
    return pids, files


def scope(root: Path = C.REPO) -> set[str]:
    return {p.resolve().relative_to(root.resolve()).as_posix() for p in C.code_files(root)}


def test_a_scored_run_reads_no_repository_file_outside_the_code_digest(reads):
    pids, files = reads
    assert len(pids) > 1, "the hook saw no walled cell: the measurement would miss what the cells read"
    assert "src/orbitopt/agent/runtime/loop.py" in files
    outside = sorted(files - scope())
    assert not outside, f"read by a scored run but not in e14_common.CODE_GLOBS: {outside}"


def digest_of(root: Path) -> str:
    C.code_digest.cache_clear()
    try:
        return C.code_digest(root)
    finally:
        C.code_digest.cache_clear()


def write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def test_only_a_change_inside_the_scope_moves_the_code_digest(tmp_path):
    for rel in ("benchmarks/e14_common.py", "src/orbitopt/optimization/problem.py", "src/orbitopt/gnc/filter.py",
                "src/orbitopt/schemas/gnc-contracts-1.0.json", "src/orbitopt/schemas/optimization-problem-1.1.json"):
        write(tmp_path, rel, "1\n")
    frozen = digest_of(tmp_path)

    write(tmp_path, "src/orbitopt/gnc/filter.py", "2\n")
    write(tmp_path, "src/orbitopt/rendezvous/new_module.py", "x = 1\n")
    write(tmp_path, "src/orbitopt/viz/panel.py", "x = 1\n")
    write(tmp_path, "src/orbitopt/science/new_module.py", "x = 1\n")
    write(tmp_path, "src/orbitopt/schemas/gnc-contracts-1.0.json", "2\n")
    write(tmp_path, "src/orbitopt/data/scenes/manifest.json", "{}\n")
    assert digest_of(tmp_path) == frozen

    for rel in ("src/orbitopt/optimization/problem.py", "src/orbitopt/optimization/solvers/new_module.py",
                "src/orbitopt/schemas/optimization-problem-1.1.json", "benchmarks/e14_common.py"):
        write(tmp_path, rel, "changed\n")
        moved = digest_of(tmp_path)
        assert moved != frozen, rel
        frozen = moved
