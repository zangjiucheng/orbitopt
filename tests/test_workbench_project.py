"""M1 of the modular workbench: the Qt-free project model (orbitopt.project/1).

The runs are real: an Optimize experiment of the bundled half-plane example on the offline mock, and a Robust
pair of the bundled two-supplier example, both written by the existing code and wrapped here.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from importlib import resources
from pathlib import Path

import pytest

pytest.importorskip("scipy")

from orbitopt.viz.optimize import backend  # noqa: E402
from orbitopt.viz.optimize.session import StudioSession  # noqa: E402
from orbitopt.viz.robust import studio  # noqa: E402
from orbitopt.viz.workbench import project as P  # noqa: E402

HEX = "0123456789abcdef" * 4


@pytest.fixture(scope="module")
def experiment_run(tmp_path_factory) -> Path:
    """An orbitopt.studio.experiment/1 folder: the half-plane example compiled and solved on the mock."""
    tmp = tmp_path_factory.mktemp("experiment")
    session = StudioSession(root=tmp / "runs", environ={}, scratch=tmp / "scratch")
    session.select_example("halfplane")

    def finish(job):
        session.job_finished(job, job(lambda update: session.job_progress(job, update)))

    finish(session.compile())
    session.confirm()
    finish(session.run())
    return session.result.experiment_dir


@pytest.fixture(scope="module")
def robust_run(tmp_path_factory) -> Path:
    """An orbitopt.studio.robust/1 folder: the bundled two-supplier example's expectation pair."""
    example = json.loads(resources.files("orbitopt").joinpath("data", "robust", "two-supplier-sourcing.json")
                         .read_text(encoding="utf-8"))
    spec = {"criterion": "expectation",
            "uncertain": [{"name": p["name"], "distribution": p["distribution"]}
                          for p in example["uncertainty"]["parameters"]]}
    view = studio.run_experiment(tmp_path_factory.mktemp("robust"), "two-supplier sourcing", example["problem"],
                                 spec, samples=32, saltelli=8, seed=0)
    return Path(view["directory"])


@pytest.fixture(scope="module")
def wrapped(experiment_run, robust_run, tmp_path_factory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("projects")
    return {"experiment": P.wrap_run(experiment_run, root / "agent"), "robust": P.wrap_run(robust_run, root / "pair")}


def full_project(folder: Path) -> P.Project:
    """Every field set to a non-default value, over a real problem file."""
    problem = json.loads(resources.files("orbitopt").joinpath("data", "robust", "two-supplier-sourcing.json")
                         .read_text(encoding="utf-8"))["problem"]
    (folder / "problem.json").write_text(json.dumps(problem))
    from orbitopt.optimization import parse_problem

    return P.Project(
        name="Two suppliers", problem=P.ProblemRef("problem.json", parse_problem(problem).digest()),
        statement=P.Statement("prompt.txt", "compile.cassette.jsonl"), uncertainty=P.Uncertainty("uncertainty.json"),
        connection=P.Connection("openai_compat", "some-model"),
        solver=P.Solver("agent", "adaptive", ("scipy.slsqp", "scipy.lbfgsb"), 7),
        limits=P.Limits(20, 400, 60.5, 200_000), sequence=P.AGENT_SEQUENCE[:2] + (P.Stage("solve.agent", False),),
        runs=(P.RunRecord("runs/a", P.EXPERIMENT_FORMAT, "sha256:" + HEX, HEX, "verified"),
              P.RunRecord("runs/b", P.ROBUST_FORMAT, None, None, None)))


# ------------------------------------------------------------------------------------------------- round trip
def test_save_then_load_gives_the_same_project_and_the_same_bytes(tmp_path):
    original = full_project(tmp_path)
    path = P.save(original, tmp_path)
    first = path.read_bytes()
    loaded = P.load(tmp_path)
    assert loaded == original
    P.save(loaded, tmp_path)
    assert path.read_bytes() == first
    assert json.loads(first)["format"] == "orbitopt.project/1"


def test_load_rederives_the_problem_digest_from_the_problem_file(tmp_path):
    P.save(P.mark_stale(full_project(tmp_path), HEX), tmp_path)
    assert P.load(tmp_path).problem_digest == full_project(tmp_path).problem_digest != HEX
    (tmp_path / "problem.json").write_text("{not json")
    assert P.load(tmp_path).problem_digest is None


# ----------------------------------------------------------------------------------------------- validation
def _break(doc: dict, change) -> dict:
    change(doc)
    return doc


BROKEN = {
    "api key at the top": lambda d: d.update(api_key="sk-secret"),
    "api key in the connection": lambda d: d["connection"].update(api_key="sk-secret"),
    "key variable in the connection": lambda d: d["connection"].update(api_key_env="LLM_API_KEY"),
    "absolute problem path": lambda d: d["problem"].update(path="/etc/problem.json"),
    "absolute run dir": lambda d: d["runs"][0].update(dir="/tmp/runs/a"),
    "dot-dot run dir": lambda d: d["runs"][0].update(dir="runs/../../elsewhere"),
    "dot-dot statement": lambda d: d["statement"].update(path="../prompt.txt"),
    "dot-dot that stays inside": lambda d: d["runs"][0].update(dir="runs/../runs/a"),
    "dot part": lambda d: d["problem"].update(path="./problem.json"),
    "windows drive": lambda d: d["uncertainty"].update(path="C:/uncertainty.json"),
    "backslash": lambda d: d["runs"][0].update(dir="runs\\a"),
    "short problem digest": lambda d: d["problem"].update(digest="abc123"),
    "prefixed problem digest": lambda d: d["runs"][0].update(problem_digest="sha256:" + HEX),
    "bare manifest digest": lambda d: d["runs"][0].update(manifest_digest=HEX),
    "unknown run format": lambda d: d["runs"][0].update(format="orbitopt.agent.run/1"),
    "unknown stage": lambda d: d["sequence"].append({"kind": "launch", "enabled": True}),
    "wrong format": lambda d: d.update(format="orbitopt.project/2"),
}


@pytest.mark.parametrize("change", BROKEN.values(), ids=BROKEN.keys())
def test_load_refuses_a_broken_project(tmp_path, change):
    P.save(full_project(tmp_path), tmp_path)
    doc = json.loads((tmp_path / P.PROJECT_FILE).read_text())
    (tmp_path / P.PROJECT_FILE).write_text(json.dumps(_break(doc, change)))
    with pytest.raises(P.ProjectError) as caught:
        P.load(tmp_path)
    assert caught.value.errors


def test_a_symlink_that_leaves_the_folder_is_refused(tmp_path):
    folder = tmp_path / "project"
    folder.mkdir()
    (folder / "runs").symlink_to(tmp_path)
    project = full_project(folder)
    with pytest.raises(P.ProjectError, match="outside the project folder"):
        P.save(project, folder)


def test_save_refuses_what_load_would_refuse(tmp_path):
    from dataclasses import replace

    with pytest.raises(P.ProjectError):
        P.save(replace(full_project(tmp_path), problem=P.ProblemRef("/abs/problem.json")), tmp_path)
    assert not (tmp_path / P.PROJECT_FILE).exists()


# ------------------------------------------------------------------------------------------------ staleness
def test_a_run_goes_stale_when_the_problem_changes_after_it(wrapped, tmp_path):
    folder = tmp_path / "copy"
    shutil.copytree(wrapped["experiment"], folder)
    project = P.load(folder)
    (run,) = project.runs
    assert project.run_state(run) == P.CURRENT
    problem = json.loads((folder / "problem.json").read_text())
    problem["variables"][0]["upper"] = 5.0
    (folder / "problem.json").write_text(json.dumps(problem))
    edited = P.load(folder)
    assert edited.problem_digest not in (None, run.problem_digest)
    assert edited.run_state(run) == P.STALE
    assert project.run_state(run) == P.CURRENT and P.mark_stale(project, HEX).run_state(run) == P.STALE


def test_a_loaded_project_is_what_the_sequence_reads(wrapped, tmp_path):
    """``Project.has`` closes the ``sequence.ProjectLike`` protocol: a wrapped run reads done stage by stage, and
    editing problem.json afterwards turns every stage after compile stale."""
    from orbitopt.viz.workbench import sequence as sq

    folder = tmp_path / "copy"
    shutil.copytree(wrapped["experiment"], folder)
    project = P.load(folder)
    assert [r for r in sq.RESOURCES if project.has(r)] == ["statement", "problem", "solver", "limits", "connection"]
    robust = P.load(wrapped["robust"])
    assert robust.has("uncertainty") and not robust.has("statement")
    assert not P.Project("empty").has("problem")
    with pytest.raises(ValueError, match="unknown resource"):
        project.has("surrogate")
    states = sq.derive_states(project.sequence, sq.facts_from_project(project))
    assert {v.state for v in states.values()} == {sq.State.DONE}
    problem = json.loads((folder / "problem.json").read_text())
    problem["variables"][0]["upper"] = 5.0
    (folder / "problem.json").write_text(json.dumps(problem))
    states = sq.derive_states(project.sequence, sq.facts_from_project(P.load(folder)))
    assert [states[s.kind].state for s in project.sequence] == [sq.State.DONE] + [sq.State.STALE] * 3


def test_a_missing_digest_reads_unverified_never_current_or_equal(tmp_path):
    run = P.RunRecord("runs/x", P.EXPERIMENT_FORMAT, None, None, None)
    project = P.Project("p", problem=P.ProblemRef(digest=None), runs=(run,))
    assert project.run_state(run) == P.UNVERIFIED
    assert P.check_run(tmp_path, run) == P.UNVERIFIED
    assert P.Project("q").run_state(P.RunRecord("r", P.EXPERIMENT_FORMAT, None, HEX, None)) == P.STALE


# --------------------------------------------------------------------------------------------------- wrapping
def test_wrapping_an_experiment_keeps_its_run_digest_verdict_and_statement(experiment_run, wrapped):
    folder = wrapped["experiment"]
    project = P.load(folder)
    meta = json.loads((experiment_run / backend.EXPERIMENT_FILE).read_text())
    (run,) = project.runs
    assert run == P.RunRecord(f"runs/{experiment_run.name}", P.EXPERIMENT_FORMAT, meta["manifest_digest"],
                              meta["confirmed_digest"], "verified")
    assert project.run_state(run) == P.CURRENT and P.check_run(folder, run) == P.EQUAL
    assert project.connection == P.Connection("mock", None)
    assert project.solver.mode == "agent" and project.sequence == P.AGENT_SEQUENCE
    assert (folder / "prompt.txt").read_text() == backend.example("halfplane").prompt
    assert project.statement == P.Statement("prompt.txt", backend.COMPILE_CASSETTE)
    assert (folder / backend.COMPILE_CASSETTE).read_bytes() == (experiment_run / backend.COMPILE_CASSETTE).read_bytes()
    assert "key" not in json.dumps(json.loads((folder / P.PROJECT_FILE).read_text())["connection"])


def test_wrapping_a_robust_pair_keeps_its_problem_and_uncertainty(robust_run, wrapped):
    folder = wrapped["robust"]
    project = P.load(folder)
    record = json.loads((robust_run / "robust.json").read_text())
    (run,) = project.runs
    assert (run.dir, run.format, run.verdict) == (f"runs/{robust_run.name}", P.ROBUST_FORMAT, "passed")
    assert project.run_state(run) == P.CURRENT and P.check_run(folder, run) == P.EQUAL
    assert json.loads((folder / "problem.json").read_text()) == record["document"]["problem"]
    assert json.loads((folder / "uncertainty.json").read_text()) == record["document"]["uncertainty"]
    assert project.uncertainty == P.Uncertainty("uncertainty.json") and project.statement is None
    assert project.solver.mode == "robust-pair" and project.sequence == P.ROBUST_SEQUENCE
    assert studio.load_experiment(folder / run.dir)["robust"]["verdict"] == "passed"


def test_wrapping_refuses_a_folder_that_is_not_a_run_and_writes_nothing(tmp_path, experiment_run):
    with pytest.raises(P.ProjectError):
        P.wrap_run(experiment_run / "run", tmp_path / "p")      # a bare agent run, not a studio experiment
    assert not (tmp_path / "p").exists()
    P.wrap_run(experiment_run, tmp_path / "q")
    with pytest.raises(P.ProjectError, match="already holds a project"):
        P.wrap_run(experiment_run, tmp_path / "q")


def test_a_run_whose_bytes_changed_before_wrapping_stays_diverged(tmp_path, experiment_run):
    source = tmp_path / "tampered"
    shutil.copytree(experiment_run, source)
    manifest = source / "run" / "manifest.json"
    manifest.write_bytes(manifest.read_bytes().replace(b"}", b" }", 1))
    folder = P.wrap_run(source, tmp_path / "p")
    (run,) = P.load(folder).runs
    assert P.check_run(folder, run) == P.DIVERGED


# ------------------------------------------------------------------------------------------------- moving runs
def test_a_copied_project_keeps_every_digest_and_a_changed_byte_diverges(wrapped, tmp_path):
    for kind, folder in wrapped.items():
        moved = tmp_path / kind / "elsewhere"
        shutil.copytree(folder, moved)
        project = P.load(moved)
        assert project == P.load(folder)
        assert [P.check_run(moved, r) for r in project.runs] == [P.EQUAL]
        assert [project.run_state(r) for r in project.runs] == [P.CURRENT]
        pinned = moved / project.runs[0].dir / ("run/manifest.json" if kind == "experiment" else "validation.json")
        pinned.write_bytes(pinned.read_bytes() + b"\n")
        assert P.check_run(moved, project.runs[0]) == P.DIVERGED


def test_add_run_records_a_run_once_and_refuses_one_outside_the_folder(wrapped, tmp_path):
    folder = tmp_path / "copy"
    shutil.copytree(wrapped["robust"], folder)
    project = P.load(folder)
    again = P.add_run(project, folder, project.runs[0].dir)
    assert again.runs == project.runs
    shutil.copytree(folder / project.runs[0].dir, folder / "runs" / "second")
    both = P.add_run(project, folder, folder / "runs" / "second")
    assert [r.dir for r in both.runs] == [project.runs[0].dir, "runs/second"]
    with pytest.raises(P.ProjectError, match="not inside"):
        P.add_run(project, folder, tmp_path)


# ---------------------------------------------------------------------------------------------- untitled home
def test_untitled_projects_go_under_the_runs_root_else_home(tmp_path, monkeypatch):
    monkeypatch.setenv(backend.ENV_ROOT, str(tmp_path / "root"))
    first = P.untitled_location()
    assert first.parent == tmp_path / "root" and first.name.startswith("untitled-") and not first.exists()
    first.mkdir(parents=True)
    assert P.untitled_location() != first
    monkeypatch.delenv(backend.ENV_ROOT)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert P.untitled_location().parent == tmp_path / "home" / "orbitopt" / "projects"


def test_the_project_model_imports_no_qt():
    code = "import sys, orbitopt.viz.workbench.project; print(any(m.startswith('PySide6') for m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
