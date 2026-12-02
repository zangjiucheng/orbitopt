"""A workbench project: one folder, one ``project.json`` (``orbitopt.project/1``), the run folders under it.

::

    my-project/
        project.json             this module's document: references and settings, never results or a key
        problem.json             optimization-problem-1.1
        prompt.txt               optional statement, with compile.cassette.jsonl
        uncertainty.json         optional, the uncertainty section of an uncertain-1.0 wrapper
        runs/<id>/               orbitopt.studio.experiment/1 or orbitopt.studio.robust/1, unchanged

Every path in ``project.json`` is relative to the folder and stays inside it,
so a copied folder keeps working. A run record pins the run with a manifest
digest (``check_run``) and names the problem digest it solved, so a run whose
problem changed since reads ``stale`` (``Project.run_state``). Staleness is
derived, never stored, and a missing digest reads ``unverified``, never equal.

The run formats are read with their own code: ``studio.json`` and the trace
by ``viz.optimize.backend`` and the agent runtime, ``robust.json`` by
``viz.robust.studio.load_experiment``. Nothing here imports Qt.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Mapping, Sequence

from orbitopt.viz.optimize import backend
from orbitopt.viz.robust import studio

PROJECT_FORMAT = "orbitopt.project/1"
PROJECT_FILE = "project.json"
SCHEMA = "workbench-project-1.0.json"
EXPERIMENT_FORMAT = backend.EXPERIMENT_FORMAT
ROBUST_FORMAT = studio.EXPERIMENT_FORMAT
RUNS_DIR = "runs"
CURRENT, STALE, UNVERIFIED = "current", "stale", "unverified"
EQUAL, DIVERGED = backend.EQUAL, backend.DIVERGED
ROBUST_PINNED = ("robust.json", "validation.json", "deterministic/manifest.json", "robust/manifest.json")
"""The files a robust run's manifest digest covers: its record, its validation block and both sealed manifests."""


class ProjectError(ValueError):
    """A project folder or document that cannot be used, with every reason in ``errors``."""

    def __init__(self, errors: Sequence[str]):
        self.errors = tuple(errors)
        super().__init__("; ".join(self.errors))


@dataclass(frozen=True)
class ProblemRef:
    path: str = "problem.json"
    digest: str | None = None


@dataclass(frozen=True)
class Statement:
    path: str = "prompt.txt"
    cassette: str | None = None


@dataclass(frozen=True)
class Uncertainty:
    path: str = "uncertainty.json"


@dataclass(frozen=True)
class Connection:
    """The provider kind and model last used. The key stays in ``LLM_API_KEY``; there is no field for it."""

    kind: str = "mock"
    model: str | None = None


@dataclass(frozen=True)
class Solver:
    mode: str = "agent"
    planner: str | None = "rule"
    allowed: tuple[str, ...] | None = None
    seed: int = 0


@dataclass(frozen=True)
class Limits:
    """Overrides of ``agent.runtime.Limits``; ``None`` takes the runtime's default for the problem."""

    max_iterations: int | None = None
    max_evaluations: int | None = None
    max_wall_s: float | None = None
    max_tokens: int | None = None


@dataclass(frozen=True)
class Stage:
    kind: str
    enabled: bool = True


@dataclass(frozen=True)
class RunRecord:
    """One run folder of the project. ``verdict`` is the run's own word for it (see ``read_run``)."""

    dir: str
    format: str
    manifest_digest: str | None
    problem_digest: str | None
    verdict: str | None


AGENT_SEQUENCE = (Stage("compile"), Stage("confirm"), Stage("solve.agent"), Stage("verify.guard"))
ROBUST_SEQUENCE = (Stage("compile", False), Stage("confirm"), Stage("solve.robust-pair"), Stage("verify.guard"))


@dataclass(frozen=True)
class Project:
    name: str
    problem: ProblemRef = ProblemRef()
    statement: Statement | None = None
    uncertainty: Uncertainty | None = None
    connection: Connection = Connection()
    solver: Solver = Solver()
    limits: Limits = Limits()
    sequence: tuple[Stage, ...] = AGENT_SEQUENCE
    runs: tuple[RunRecord, ...] = ()

    @property
    def problem_digest(self) -> str | None:
        """The digest of the problem the project holds now; ``None`` while it holds no valid problem."""
        return self.problem.digest

    def has(self, resource: str) -> bool:
        """Whether the project holds ``resource`` (a ``sequence.RESOURCES`` name), as ``sequence.ProjectLike`` reads
        it: the statement and the uncertainty when declared, the problem when its file read as a valid problem
        (``load`` derives the digest from the bytes), and the solver, limits and connection always."""
        held = {"statement": self.statement is not None, "problem": self.problem.digest is not None,
                "uncertainty": self.uncertainty is not None, "solver": True, "limits": True, "connection": True}
        if resource not in held:
            raise ValueError(f"unknown resource {resource!r}")
        return held[resource]

    def run_state(self, run: RunRecord) -> str:
        """``current`` when ``run`` solved the project's problem, ``stale`` when the problem changed since,
        ``unverified`` when the run names no problem digest."""
        if run.problem_digest is None:
            return UNVERIFIED
        return CURRENT if run.problem_digest == self.problem.digest else STALE

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps({"format": PROJECT_FORMAT, **asdict(self)}))

    @classmethod
    def from_dict(cls, doc: Mapping[str, Any]) -> "Project":
        """Inverse of ``to_dict`` for a schema-valid document; use ``load`` for a folder from disk."""
        def optional(kind, value):
            return None if value is None else kind(**value)

        solver = dict(doc["solver"])
        allowed = solver["allowed"]
        solver["allowed"] = None if allowed is None else tuple(allowed)
        return cls(name=doc["name"], problem=ProblemRef(**doc["problem"]),
                   statement=optional(Statement, doc["statement"]),
                   uncertainty=optional(Uncertainty, doc["uncertainty"]),
                   connection=Connection(**doc["connection"]), solver=Solver(**solver), limits=Limits(**doc["limits"]),
                   sequence=tuple(Stage(**s) for s in doc["sequence"]), runs=tuple(RunRecord(**r) for r in doc["runs"]))


def mark_stale(project: Project, problem_digest: str | None) -> Project:
    """The project after its problem changed to ``problem_digest``: every run on another digest reads stale."""
    return replace(project, problem=replace(project.problem, digest=problem_digest))


# ------------------------------------------------------------------------------------------------- load and save
def load(folder: str | Path) -> Project:
    """Read and check ``folder/project.json``; the problem digest is re-derived from the problem file's bytes."""
    folder = Path(folder)
    try:
        doc = json.loads((folder / PROJECT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProjectError([f"{PROJECT_FILE}: {exc}"]) from None
    _check(doc, folder)
    project = Project.from_dict(doc)
    return mark_stale(project, _problem_digest(folder / project.problem.path))


def save(project: Project, folder: str | Path) -> Path:
    """Write ``folder/project.json`` as sorted, indented JSON (the same project gives the same bytes)."""
    folder = Path(folder)
    doc = project.to_dict()
    _check(doc, folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / PROJECT_FILE
    _write_json(path, doc)
    return path


def _check(doc: Any, folder: Path) -> None:
    """The schema, then what a schema cannot say: every path stays inside ``folder``."""
    from orbitopt.optimization import schema_errors

    errors = [f"{e.path}: {e.message}" for e in schema_errors(doc, SCHEMA)]
    if not errors:
        named = [("/problem/path", doc["problem"]["path"])]
        statement = doc["statement"]
        if statement is not None:
            named += [("/statement/path", statement["path"]), ("/statement/cassette", statement["cassette"])]
        if doc["uncertainty"] is not None:
            named.append(("/uncertainty/path", doc["uncertainty"]["path"]))
        named += [(f"/runs/{n}/dir", run["dir"]) for n, run in enumerate(doc["runs"])]
        errors = [f"{where}: {why}" for where, path in named if path is not None
                  for why in [_path_error(folder, path)] if why]
    if errors:
        raise ProjectError(errors)


def _path_error(folder: Path, path: str) -> str | None:
    """Why ``path`` may not name a file of the project folder, or ``None`` when it may."""
    if "\\" in path or ":" in path or PurePosixPath(path).is_absolute():
        return f"{path!r} is not a relative POSIX path"
    if any(part in ("", ".", "..") for part in path.split("/")):
        return f"{path!r} has an empty, '.' or '..' part"
    root = folder.resolve()
    if not (root / path).resolve().is_relative_to(root):
        return f"{path!r} resolves outside the project folder"
    return None


def _problem_digest(path: Path) -> str | None:
    from orbitopt.optimization import parse_problem

    try:
        return parse_problem(json.loads(path.read_text(encoding="utf-8"))).digest()
    except (OSError, ValueError):   # InvalidProblemError is a ValueError
        return None


def _write_json(path: Path, doc: Any) -> None:
    text = json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


# ---------------------------------------------------------------------------------------------------------- runs
def add_run(project: Project, folder: str | Path, run_dir: str | Path) -> Project:
    """The project with the run at ``run_dir`` (inside ``folder``) recorded; recording a listed run again
    refreshes its record in place."""
    folder = Path(folder)
    run_dir = Path(run_dir) if Path(run_dir).is_absolute() else folder / run_dir
    try:
        rel = run_dir.resolve().relative_to(folder.resolve()).as_posix()
    except ValueError:
        raise ProjectError([f"{run_dir} is not inside the project folder {folder}"]) from None
    record = read_run(folder / rel, rel)
    runs = tuple(record if r.dir == rel else r for r in project.runs)
    return replace(project, runs=runs if record in runs else runs + (record,))


def read_run(run_dir: Path, rel: str) -> RunRecord:
    """The record of one run folder, read by its format's own code.

    An experiment's manifest digest is the one ``studio.json`` recorded when the run was saved (so a run whose
    bytes changed since keeps reading diverged), its verdict the trace's outcome status. A robust pair's
    manifest digest is taken now over ``ROBUST_PINNED``; its verdict is ``passed`` only when both sides pass,
    otherwise the robust side's failing verdict, else the deterministic one's.
    """
    fmt = run_format(run_dir)
    if fmt == EXPERIMENT_FORMAT:
        from orbitopt.agent.runtime import load_trace

        meta = _studio_meta(run_dir)
        try:
            verdict = load_trace(run_dir / meta["run"])["outcome"]["status"]
        except (OSError, ValueError, KeyError):
            verdict = None
        return RunRecord(rel, fmt, meta.get("manifest_digest"), meta.get("confirmed_digest"), verdict)
    from orbitopt.optimization import parse_uncertain_problem

    try:
        view = studio.load_experiment(run_dir)
        if view.get("verification_only"):
            raise ProjectError([f"{run_dir} is a verification-only import: it holds no robust pair"])
        problem_digest = parse_uncertain_problem(view["document"]).problem_digest()
        manifest_digest = _manifest_digest(run_dir, fmt)
    except ProjectError:
        raise
    except (OSError, ValueError, KeyError) as exc:
        raise ProjectError([f"{run_dir}: {exc}"]) from None
    verdict = next((v for v in (view["robust"]["verdict"], view["verification"]["verdict"]) if v != "passed"),
                   "passed")
    return RunRecord(rel, fmt, manifest_digest, problem_digest, verdict)


def run_format(run_dir: Path) -> str:
    """The format of the run folder ``run_dir``, from its own record file; ``ProjectError`` for anything else."""
    for name, fmt in ((backend.EXPERIMENT_FILE, EXPERIMENT_FORMAT), ("robust.json", ROBUST_FORMAT)):
        try:
            found = json.loads((run_dir / name).read_text(encoding="utf-8")).get("format")
        except (OSError, ValueError, AttributeError):
            continue
        if found == fmt:
            return fmt
    raise ProjectError([f"{run_dir} is neither an {EXPERIMENT_FORMAT} nor an {ROBUST_FORMAT} run folder"])


def check_run(folder: str | Path, run: RunRecord) -> str:
    """``equal`` when the run folder still holds the bytes ``run.manifest_digest`` pins, ``diverged`` when it
    does not, ``unverified`` when the record pins nothing. A deeper check is the format's replay."""
    if run.manifest_digest is None:
        return UNVERIFIED
    try:
        got = _manifest_digest(Path(folder) / run.dir, run.format)
    except (OSError, ValueError, ProjectError):
        return DIVERGED
    return EQUAL if got == run.manifest_digest else DIVERGED


def _studio_meta(run_dir: Path) -> dict[str, Any]:
    meta = json.loads((run_dir / backend.EXPERIMENT_FILE).read_text(encoding="utf-8"))
    meta.setdefault("run", backend.RUN_SUBDIR)
    why = _path_error(run_dir, str(meta["run"]))
    if why:
        raise ProjectError([f"{run_dir / backend.EXPERIMENT_FILE}: run {why}"])
    return meta


def _manifest_digest(run_dir: Path, fmt: str) -> str:
    from orbitopt.optimization.verification import canonical_json, file_digest

    if fmt == EXPERIMENT_FORMAT:
        from orbitopt.agent.runtime.persistence import MANIFEST

        return file_digest((run_dir / _studio_meta(run_dir)["run"] / MANIFEST).read_bytes())
    return file_digest(canonical_json({name: file_digest((run_dir / name).read_bytes()) for name in ROBUST_PINNED}))


# ------------------------------------------------------------------------------------------------- new projects
def untitled_location() -> Path:
    """A free folder for an untitled project: ``$ORBITOPT_OPTIMIZATION_RUNS/untitled-<UTC stamp>``, else
    ``~/orbitopt/projects/untitled-<UTC stamp>``. Nothing is created."""
    override = os.environ.get(backend.ENV_ROOT, "").strip()
    root = Path(override).expanduser() if override else Path.home() / "orbitopt" / "projects"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    for n in range(1, 10_000):
        path = root / (f"untitled-{stamp}" + (f"-{n}" if n > 1 else ""))
        if not path.exists():
            return path
    raise RuntimeError(f"cannot find a free untitled project folder under {root}")


def wrap_run(run_dir: str | Path, project_dir: str | Path | None = None) -> Path:
    """Turn a bare experiment or robust run folder into a project and return the project folder.

    The run is read (and refused) before anything is written, then copied unchanged to
    ``<project>/runs/<its name>``; its problem, and the prompt, cassette or uncertainty section it carries,
    become the project's resources. ``project_dir`` defaults to ``untitled_location()`` and must not hold a
    project already.
    """
    run_dir = Path(run_dir)
    folder = Path(project_dir) if project_dir is not None else untitled_location()
    if (folder / PROJECT_FILE).exists():
        raise ProjectError([f"{folder} already holds a project"])
    rel = f"{RUNS_DIR}/{run_dir.name}"
    why = _path_error(folder, rel)
    if why:
        raise ProjectError([why])
    record = read_run(run_dir, rel)
    folder.mkdir(parents=True, exist_ok=True)
    wrap = _wrap_experiment if record.format == EXPERIMENT_FORMAT else _wrap_robust
    project = replace(wrap(folder, run_dir), runs=(record,))
    shutil.copytree(run_dir, folder / rel)
    save(project, folder)
    return folder


def _wrap_experiment(folder: Path, run: Path) -> Project:
    meta = _studio_meta(run)
    problem = json.loads((run / meta["run"] / "problem.json").read_text(encoding="utf-8"))
    _write_json(folder / ProblemRef.path, problem)
    statement = None
    if meta.get("prompt"):
        (folder / Statement.path).write_text(meta["prompt"], encoding="utf-8")
        cassette = None
        if (run / backend.COMPILE_CASSETTE).is_file():
            shutil.copyfile(run / backend.COMPILE_CASSETTE, folder / backend.COMPILE_CASSETTE)
            cassette = backend.COMPILE_CASSETTE
        statement = Statement(cassette=cassette)
    provider = meta.get("provider") or {}
    return Project(name=problem.get("title") or run.name, statement=statement,
                   problem=ProblemRef(digest=_problem_digest(folder / ProblemRef.path)),
                   connection=Connection(str(provider.get("kind") or "mock"), provider.get("model")),
                   solver=Solver("agent", meta.get("planner", "rule"), None, int(meta.get("seed", 0))),
                   sequence=tuple(replace(s, enabled=bool(meta.get("rounds"))) if s.kind == "compile" else s
                                  for s in AGENT_SEQUENCE))


def _wrap_robust(folder: Path, run: Path) -> Project:
    record = json.loads((run / "robust.json").read_text(encoding="utf-8"))
    _write_json(folder / ProblemRef.path, record["document"]["problem"])
    _write_json(folder / Uncertainty.path, record["document"]["uncertainty"])
    return Project(name=record.get("name") or run.name, uncertainty=Uncertainty(),
                   problem=ProblemRef(digest=_problem_digest(folder / ProblemRef.path)),
                   solver=Solver("robust-pair", None, None, int(record.get("seed") or 0)), sequence=ROBUST_SEQUENCE)
