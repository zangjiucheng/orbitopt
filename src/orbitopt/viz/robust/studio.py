"""Robust Studio jobs and replayable history: a deterministic-vs-robust pair per experiment (E16-09).

One experiment directory holds:

* ``robust.json``      -- the run record: the wrapped IR 1.0 document, the
  spec, the two solver ids, the seed and sample count, and the labels.
* ``deterministic/``   -- the nominal baseline as an E15C-07 sealed run,
  sealed with an ``AlternateSolverCheck`` when a second compatible solver
  exists, so ``verify_run`` grades it independently on every load.
* ``robust/``          -- the robust answer in the same strict layout, with
  the wrapper digest as its problem digest; ``verify_robust_artifact``
  re-grades it from bytes (the deterministic guard is defined for
  deterministic problems, so wrapper-digest artifacts carry their own
  verifier).
* ``validation.json``  -- common-random-number samples of the output
  objective at both designs, the parameter nominals, Saltelli first-order
  indices and the standardized gradient: everything the distribution, Pareto,
  worst-case and sensitivity panels render, so they show stored bytes and
  never re-evaluate a model.

Solving goes through the shared registry: the deterministic baseline by the
user's (or the best-compatible) solver, the robust run by the solver
``config.solver_choice`` names for the document's operators. A criterion no
merged solver scores refuses with the solver's own message, never a silent
fallback.
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import shutil
from pathlib import Path
from typing import Any, Callable, Mapping

from . import config as _config

EXPERIMENT_FORMAT = "orbitopt.studio.robust/1"
VALIDATION_FORMAT = "orbitopt.studio.validation/1"
DEFAULT_SAMPLES = 384
DEFAULT_SALTELLI = 64
DEFAULT_BUDGET = 200000
"""Model evaluations per solve. A sampling solver spends one per sample at every point it tries: at its
256 samples ``orbitopt.risk`` needs about 27000 for CVaR on the bundled example and about 130000 for a
chance constraint on a two-variable covering problem."""
REPLAY_TOL = 1e-6
ROBUST_REQUIRED = ("solver_converged", "constraints_satisfied")
"""What the robust side must earn to read ``passed``: the solver converged on a design its own uncertainty
model records as feasible. ``independently_verified`` and ``optimality_certified`` are graded and shown as
their own badges, never folded into this verdict."""


def run_experiment(root: str | Path, name: str, problem_doc: Mapping[str, Any], spec: Mapping[str, Any], *,
                  tools: Mapping[str, Callable[..., Any]] | None = None, samples: int = DEFAULT_SAMPLES,
                  saltelli: int = DEFAULT_SALTELLI, seed: int = 0, deterministic_solver: str | None = None,
                  budget: int = DEFAULT_BUDGET, progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Solve the pair, validate both designs on common samples, and seal the experiment; returns its view.

    ``spec`` is a :mod:`orbitopt.viz.robust.config` run spec; refusals
    (an invalid section, a criterion no merged solver implements) raise before
    anything is written.
    """
    say = progress or (lambda _note: None)
    from ...optimization.problem import Budget
    from ...optimization.uncertainty import parse_uncertain_problem

    document = _config.wrapped_document(problem_doc, spec)
    wrapper = parse_uncertain_problem(document)
    inner = wrapper.problem
    registry = _registry()
    det_id = deterministic_solver or registry.compatible(inner)[0].capability.solver_id
    robust_id = _config.solver_choice(document)

    say(f"solving the deterministic baseline with {det_id}")
    det = registry.solve_with(inner, det_id, budget=Budget(max_evaluations=int(budget)), seed=int(seed),
                              tools=tools)
    say(f"solving the robust problem with {robust_id}")
    try:
        rob = registry.solve_with(wrapper, robust_id, budget=Budget(max_evaluations=int(budget)), seed=int(seed),
                                  tools=tools)
    except ValueError as exc:
        raise ValueError(f"{robust_id} refuses this problem: {exc}") from None
    for solver_id, answer in ((det_id, det), (robust_id, rob)):
        if answer.termination.value == "error":
            raise ValueError(f"{solver_id} refuses this problem: {answer.message}")
    det, rob = _opt_result(det), _opt_result(rob)

    say("validating both designs on common samples")
    objective = _objective_name(inner)
    validation = validate_pair(wrapper, det, rob, tools=tools, n=int(samples), saltelli_n=int(saltelli),
                               seed=int(seed), objective=objective)

    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    directory = Path(root) / _slug(name)
    directory.mkdir(parents=True, exist_ok=True)
    record = {"format": EXPERIMENT_FORMAT, "name": name, "created": stamp, "seed": int(seed),
              "samples": int(samples), "budget": int(budget), "deterministic_solver": det_id,
              "robust_solver": robust_id, "spec": json.loads(json.dumps(_plain(spec))),
              "document": json.loads(json.dumps(_plain(document)))}
    (directory / "robust.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    _seal_pair(directory, inner, det, rob, wrapper, registry, budget, seed)
    (directory / "validation.json").write_text(json.dumps(_plain(validation), indent=1, sort_keys=True) + "\n")
    say("sealed")
    return load_experiment(directory)


def validate_pair(wrapper: Any, det: Any, rob: Any, *, tools: Mapping[str, Callable[..., Any]] | None,
                  n: int, saltelli_n: int, seed: int, objective: str) -> dict[str, Any]:
    """Sample both designs on one unit cube and store every input the workspace panels render."""
    from ...uncertainty import unit_cube

    names = list(wrapper.xi_names)
    inner = wrapper.problem
    xi = _XiKernel(wrapper)
    rows = xi.values(unit_cube(int(n), max(len(names), 1), int(seed), "sobol")) if names else None
    design_values = {side: _evaluate_rows(inner, x, names, rows, tools) if x else []
                     for side, x in (("deterministic", det.x), ("robust", rob.x))}
    sd = xi.sd_map(wrapper) if names else {}
    designs = {}
    for side, x in (("deterministic", dict(det.x)), ("robust", dict(rob.x))):
        if not x:   # a starved solver proposed no design: nothing to score, seal the failure anyway
            designs[side] = {"x": {}, "values": [], "nominal_objective": None,
                             "mean": None, "var95": None, "cvar95": None}
            continue
        values = design_values[side]
        nominal = float(inner.evaluate(x, tools).objectives[objective])
        summary = _quick_summary(values)
        designs[side] = {"x": {k: float(v) for k, v in x.items()}, "values": [float(v) for v in values],
                         "nominal_objective": nominal, "mean": summary["mean"], "var95": summary["var95"],
                         "cvar95": summary["cvar95"]}
    salt = _saltelli(inner, dict(rob.x), names, xi, tools, int(saltelli_n), seed + 1) if names and rob.x else None
    gradient = _standard_gradient(inner, dict(rob.x), names, sd, tools) if names and rob.x else {}
    return {"format": VALIDATION_FORMAT, "objective": objective, "sense": _sense(inner),
            "names": names, "seed": int(seed), "method": "sobol-common-random-numbers", "n": int(n),
            "xi": [[float(v) for v in row] for row in rows.tolist()] if rows is not None else [],
            "nominals": {name: _nominal(inner, name) for name in names},
            "designs": designs, "saltelli": salt, "gradient": gradient}


def load_experiment(directory: str | Path) -> dict[str, Any]:
    """The view of a stored experiment: record, both sealed sides re-graded, validation read back."""
    directory = Path(directory)
    record = json.loads((directory / "robust.json").read_text())
    if record.get("format") != EXPERIMENT_FORMAT:
        raise ValueError(f"{directory} is not a robust experiment (format {record.get('format')!r})")
    if record.get("verification_only"):
        report = _grade_sealed(directory / "deterministic", None)
        return {"directory": str(directory), "name": record["name"], "created": record.get("created"),
                "verification_only": True, "document": None, "criteria": [], "sense": "minimize",
                "objective": "", "nominals": {}, "validation": {},
                "deterministic": report, "robust": {"verdict": "not part of this import"},
                "verification": {"verdict": report["verdict"], "statuses": report["statuses"]}}
    from ...optimization.uncertainty import parse_uncertain_problem

    wrapper = parse_uncertain_problem(record["document"])
    validation_path = directory / "validation.json"
    validation = json.loads(validation_path.read_text()) if validation_path.exists() else {}
    view = {"directory": str(directory), "name": record["name"], "created": record.get("created"),
            "seed": record.get("seed"), "budget": record.get("budget"),
            "deterministic_solver": record.get("deterministic_solver"),
            "robust_solver": record.get("robust_solver"), "document": record["document"],
            "criteria": _config.criteria_of(record["document"]), "sense": _sense(wrapper.problem),
            "objective": _objective_name(wrapper.problem),
            "nominals": {p.name: float(p.value) for p in wrapper.problem.parameters},
            "validation": validation,
            "deterministic": _grade_sealed(directory / "deterministic", wrapper.problem),
            "robust": verify_robust_artifact(directory / "robust", wrapper.digest())}
    for side in ("deterministic", "robust"):
        design = (validation.get("designs") or {}).get(side, {})
        view[side]["nominal_objective"] = design.get("nominal_objective")
        view[side]["robust_objective"] = design.get("cvar95")
    view["verification"] = _grade_report(directory / "deterministic", wrapper.problem)
    return view


def replay_experiment(directory: str | Path, *, tools: Mapping[str, Callable[..., Any]] | None = None,
                      budget: int | None = None) -> dict[str, Any]:
    """Re-solve a stored experiment from its record and compare against the stored answers.

    Equality is checked on ``x``, objective values and termination within
    ``REPLAY_TOL``: the same seed and options must find the same answer, so a
    divergence means the solver or the model underneath moved.
    """
    from ...optimization.problem import Budget
    from ...optimization.uncertainty import parse_uncertain_problem

    view = load_experiment(directory)
    wrapper = parse_uncertain_problem(view["document"])
    registry = _registry()
    spend = Budget(max_evaluations=int(budget or view.get("budget") or DEFAULT_BUDGET))
    out: dict[str, Any] = {"consistent": True, "sides": {}}
    for side, solver_id, target in (("deterministic", view["deterministic_solver"], wrapper.problem),
                                    ("robust", view["robust_solver"], wrapper)):
        result = registry.solve_with(target, solver_id, budget=spend, seed=int(view["seed"] or 0), tools=tools)
        stored = view[side]
        dx = max((abs(float(result.x[k]) - float(v)) / max(1.0, abs(float(v)))
                  for k, v in stored["x"].items()), default=0.0)
        do = max((abs(float(got) - float(stored["objective_values"].get(k, got))) / max(1.0, abs(float(got)))
                  for k, got in result.objective_values.items()), default=0.0)
        same = dx <= REPLAY_TOL and do <= REPLAY_TOL and result.termination.value == stored["termination"]
        out["sides"][side] = {"solver_id": solver_id, "dx": dx, "d_objective": do,
                              "termination": result.termination.value,
                              "stored_termination": stored["termination"], "equal": same}
        out["consistent"] = out["consistent"] and same
    out["problem_digest"] = wrapper.digest()
    return out


def export_experiment(directory: str | Path, destination: str | Path) -> str:
    """Copy a whole experiment out; the copy re-loads and re-grades identically."""
    directory, destination = Path(directory), Path(destination)
    load_experiment(directory)
    if destination.exists():
        raise FileExistsError(f"{destination} already exists")
    shutil.copytree(directory, destination)
    return str(destination)


def import_experiment(path: str | Path, root: str | Path) -> dict[str, Any]:
    """Import an exported experiment directory into the history after grading it strictly.

    The copy keeps the E15C-07 sealed runs inside untouched: what leaves the
    studio re-enters it through the same byte-level checks, and a tampered or
    truncated directory is refused with the guard's own findings. The outcome
    reads ``{directory, name, verdict, view}`` — the same contract
    ``import_sealed_run`` returns, and the contract the page's import handler
    renders — so an import that graded failed or tampered is reported as such
    instead of being silently accepted.
    """
    path = Path(path)
    view = load_experiment(path)
    destination = Path(root) / _slug(view["name"] + "-imported")
    suffix = 0
    while destination.exists():
        suffix += 1
        destination = Path(root) / _slug(f"{view['name']}-imported-{suffix}")
    shutil.copytree(path, destination)
    view = load_experiment(destination)
    verdicts = [view["deterministic"]["verdict"], view["robust"]["verdict"]]
    verdict = ("passed" if all(v == "passed" for v in verdicts)
               else "tampered" if "tampered" in verdicts
               else "failed" if "failed" in verdicts else "not_assessed")
    return {"directory": str(destination), "name": view["name"], "verdict": verdict, "view": view}


def import_sealed_run(run_dir: str | Path, root: str | Path) -> dict[str, Any]:
    """Import a bare E15C-07 sealed run: grade it with the guard, list it as a verification-only history item."""
    run_dir, root = Path(run_dir), Path(root)
    report = _grade_report(run_dir, None)
    if report["verdict"] == "failed":
        raise ValueError(f"the sealed run failed grading: {[f['message'] for f in report['findings']][:4]}")
    destination = root / _slug(run_dir.name + "-sealed-import")
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(run_dir, destination / "deterministic", dirs_exist_ok=True)
    (destination / "robust.json").write_text(json.dumps(
        {"format": EXPERIMENT_FORMAT, "name": run_dir.name + " (sealed import)",
         "created": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
         "verification_only": True, "verdict": report["verdict"]}, indent=1, sort_keys=True) + "\n")
    return {"directory": str(destination), "name": run_dir.name, "verdict": report["verdict"],
            "report": report}


def verify_robust_artifact(run_dir: str | Path, wrapper_digest: str | None = None) -> dict[str, Any]:
    """Re-grade a robust sealed run from its bytes: digests re-computed, then the guard's verdict rule.

    The deterministic guard is defined over deterministic problems, so the
    wrapper-digest artifact gets its own equivalent check here: every file
    digest, the manifest's own digest and both pinned digests — a modified or
    truncated directory reports ``tampered``, never ``passed``. An intact run
    is then graded by ``decide`` over ``ROBUST_REQUIRED``: a solver that did
    not converge, or a recorded worst-case cost its design does not score at
    its own recorded scenario, never reads ``passed``. ``grades`` holds all
    four statuses so the badges show each claim apart.
    """
    from ...optimization.result import OptimizationResult
    from ...optimization.uncertainty import parse_uncertain_problem
    from ...optimization.verification.artifact import MANIFEST, RUN_FORMAT, file_digest

    run_dir = Path(run_dir)

    def verdict(note: str) -> dict[str, Any]:
        return {"verdict": "tampered", "verdict_note": note, "manifest_digest": "", "solver_id": "",
                "termination": "unknown", "message": note, "x": {}, "objective_values": {},
                "constraint_residuals": {}, "statuses": {}, "evidence": []}

    try:
        manifest_bytes = (run_dir / MANIFEST).read_bytes()
        manifest = json.loads(manifest_bytes)
        docs = {}
        for name, digest in manifest["files"].items():
            data = (run_dir / name).read_bytes()
            if file_digest(data) != digest:
                return verdict(f"{name} does not match its manifest digest")
            docs[name] = json.loads(data)
    except Exception as exc:
        return verdict(f"the sealed run is incomplete: {exc!r}")
    if manifest.get("format") != RUN_FORMAT:
        return verdict(f"unknown run format {manifest.get('format')!r}")
    if wrapper_digest is not None and manifest.get("problem_digest") != wrapper_digest:
        return verdict("the manifest's problem digest does not name this experiment's uncertainty model")
    try:
        wrapper = parse_uncertain_problem(docs["problem.json"])
        parsed = OptimizationResult.from_dict(docs["result.json"])
    except Exception as exc:
        return verdict(f"the sealed documents do not parse: {exc!r}")
    from ...optimization.verification.evidence import result_digest
    from ...optimization.verification.report import Outcome, decide

    if manifest.get("result_digest") != result_digest(parsed):
        return verdict("result.json does not match the manifest's result digest")
    grades, findings = _robust_grades(wrapper, parsed)
    outcome = decide(grades, ROBUST_REQUIRED, tuple(findings))
    note = "; ".join([f.message for f in findings if f.fatal] +
                     [grades[name].reason for name in ROBUST_REQUIRED if grades[name].outcome is not Outcome.PASSED])
    return {"verdict": outcome.value, "manifest_digest": file_digest(manifest_bytes),
            "verdict_note": note or "artifact digests recomputed; the robust solver converged on a design it "
                                    "records as feasible, and its worst-case cost re-evaluates",
            "grades": {name: {"outcome": s.outcome.value, "reason": s.reason} for name, s in grades.items()},
            "solver_id": parsed.solver_id,
            "termination": parsed.termination.value, "message": parsed.message,
            "x": dict(parsed.x), "objective_values": dict(parsed.objective_values),
            "constraint_residuals": dict(parsed.constraint_residuals),
            "statuses": {"constraints_satisfied": bool(parsed.constraints_satisfied),
                         "independently_verified": bool(parsed.independently_verified),
                         "optimality_certified": bool(parsed.optimality_certified),
                         "solver_converged": bool(parsed.solver_converged)},
            "evidence": parsed.to_dict()["evidence"]}


def _robust_grades(wrapper: Any, result: Any) -> tuple[dict[str, Any], list[Any]]:
    """The four statuses of a robust result, and the findings behind them, as the guard would word them.

    ``solver_converged`` comes from the termination alone. The other three are
    the robust solver's claims: an unclaimed one is not assessed, and an
    optimality certificate on a run that did not converge contradicts itself.
    The recorded worst-case cost is re-evaluated at its recorded scenario.
    """
    from ...optimization.result import Termination
    from ...optimization.verification.report import Finding, FindingCode, Outcome, StatusOutcome

    findings: list[Finding] = []
    converged = result.termination is Termination.CONVERGED
    if converged:
        grades = {"solver_converged": StatusOutcome(Outcome.PASSED, "the solver reports termination 'converged'")}
    else:
        reason = f"not converged: termination is {result.termination.value!r}"
        if result.termination is Termination.MAX_EVALUATIONS:
            reason += f" after {result.evaluations} evaluations; raise the solver budget and run again"
        findings.append(Finding(FindingCode.NOT_CONVERGED, "/termination", reason))
        grades = {"solver_converged": StatusOutcome(Outcome.FAILED, reason)}
    for name in ("constraints_satisfied", "independently_verified", "optimality_certified"):
        if not getattr(result, name):
            grades[name] = StatusOutcome(Outcome.NOT_ASSESSED, f"the robust solver does not claim {name}")
        elif name == "optimality_certified" and not converged:
            message = "an optimality certificate on a run that did not converge"
            findings.append(Finding(FindingCode.CLAIM_CONTRADICTED, "/optimality_certified", message))
            grades[name] = StatusOutcome(Outcome.FAILED, message)
        else:
            grades[name] = StatusOutcome(Outcome.PASSED, f"claimed by {result.solver_id}")
    findings.extend(_unattained_cost(wrapper, result))
    violated = _violated_certain_constraints(wrapper, result)
    if violated:
        findings.extend(violated)
        grades["constraints_satisfied"] = StatusOutcome(Outcome.FAILED, violated[0].message)
    return grades, findings


def _violated_certain_constraints(wrapper: Any, result: Any) -> list[Any]:
    """A fatal finding for each constraint no uncertain parameter reaches that the design violates.

    Such a constraint has one residual under every law and every scenario, so
    it is re-evaluated at the design itself rather than taken from the robust
    solver's feasibility claim.
    """
    from ...optimization.solvers.stochastic import reads_uncertainty
    from ...optimization.verification.report import Finding, FindingCode

    inner, xi = wrapper.problem, set(wrapper.xi_names)
    certain = [c for c in inner.constraints if not reads_uncertainty(c) & xi]
    if not certain or not result.x:
        return []
    try:
        residuals = inner.evaluate(dict(result.x)).residuals
    except Exception as exc:
        return [Finding(FindingCode.NOT_EVALUABLE, "/x", f"cannot re-evaluate the design: {exc!r}")]
    tol = inner.verification.constraint_tol
    return [Finding(FindingCode.CONSTRAINT_VIOLATION, f"/constraint_residuals/{c.name}",
                    f"the design violates {c.name!r}, which no uncertain parameter reaches, by "
                    f"{c.violation(float(residuals[c.name])):.6g}")
            for c in certain if c.violation(float(residuals[c.name])) > c.allowance(tol)]


def _unattained_cost(wrapper: Any, result: Any) -> list[Any]:
    """A fatal finding when the recorded worst-case cost is not what the design scores at its recorded scenario."""
    import dataclasses

    from ...optimization.verification.report import Finding, FindingCode

    name = _objective_name(wrapper.problem)
    scenario = next((dict((item.data or {}).get("scenarios", {}).get(f"objective/{name}") or {})
                     for item in result.evidence if item.kind == "analytical"), None)
    claimed = result.objective_values.get(name)
    if not scenario or claimed is None or not result.x:
        return []
    inner = wrapper.problem
    variant = dataclasses.replace(inner, parameters=tuple(
        dataclasses.replace(p, value=float(scenario[p.name])) if p.name in scenario else p for p in inner.parameters))
    try:
        scored = float(variant.evaluate(dict(result.x)).objectives[name])
    except Exception as exc:
        return [Finding(FindingCode.NOT_EVALUABLE, f"/objective_values/{name}", f"cannot re-evaluate: {exc!r}")]
    if abs(float(claimed) - scored) > inner.verification.objective_rtol * max(1.0, abs(scored)):
        return [Finding(FindingCode.OBJECTIVE_MISMATCH, f"/objective_values/{name}",
                        f"the recorded worst-case {name} {float(claimed):.6g} is not what the design scores at its "
                        f"recorded scenario ({scored:.6g})")]
    return []


def canonical_bytes(document: Mapping[str, Any]) -> bytes:
    """The exact canonical bytes a manifest digest is taken over, for a stored result dict."""
    from ...optimization.result import stable
    from ...optimization.verification.artifact import canonical_json

    return canonical_json(stable(dict(document)))


def _opt_result(res: Any) -> Any:
    """Present any solver's answer with the one result shape the artifact seal expects."""
    if hasattr(res, "front"):
        return res
    from ...optimization.result import OptimizationResult

    evidence = res.evidence if isinstance(res.evidence, tuple) else (res.evidence,) if res.evidence else ()
    return OptimizationResult(problem_digest=res.problem_digest, solver_id=res.solver_id,
                              termination=res.termination, solver_converged=res.solver_converged,
                              constraints_satisfied=res.constraints_satisfied, x=dict(res.x),
                              objective_values=dict(res.objective_values),
                              constraint_residuals=dict(res.constraint_residuals),
                              evaluations=res.evaluations, iterations=res.iterations,
                              wall_time_s=res.wall_time_s, message=res.message, evidence=evidence)


def _registry():
    from ...optimization.solvers.registry import default_registry

    return default_registry()


def _seal_pair(directory: Path, inner: Any, det: Any, rob: Any, wrapper: Any, registry: Any, budget: int,
               seed: int) -> None:
    from ...optimization.problem import Budget
    from ...optimization.verification.artifact import seal_run
    from ...optimization.verification.evidence import AlternateSolverCheck, result_digest

    evidence = []
    alternates = [s for s in registry.compatible(inner) if s.capability.solver_id != det.solver_id]
    if alternates:
        alt = alternates[0].capability.solver_id
        evidence.append(AlternateSolverCheck(id=f"studio-alternate-{alt}", problem_digest=inner.digest(),
                                             result_digest=result_digest(det), solver_id=alt,
                                             solver=lambda p, alt_id=alt: registry.solve_with(
                                                 p, alt_id, budget=Budget(max_evaluations=int(budget)),
                                                 seed=int(seed))))
    seal_run(inner, det, evidence, directory / "deterministic")
    seal_run(wrapper, rob, [], directory / "robust")


def _grade_sealed(run_dir: Path, problem: Any) -> dict[str, Any]:
    """The deterministic side of a view: ``verify_run`` grades it, and only on a pass is the result trusted."""
    from ...optimization.result import OptimizationResult
    from ...optimization.verification.artifact import MANIFEST, file_digest

    report = _grade_report(run_dir, problem)
    manifest_digest = ""
    try:
        manifest_digest = file_digest((run_dir / MANIFEST).read_bytes())
    except OSError:
        pass
    base = {"verdict": report["verdict"], "manifest_digest": manifest_digest,
            "verdict_note": "; ".join(f["message"] for f in report["findings"][:3]) or
                            "graded by verify_run against the experiment's own problem",
            "solver_id": "", "termination": "unknown", "message": "", "x": {}, "objective_values": {},
            "constraint_residuals": {}, "statuses": {}, "evidence": []}
    if report["verdict"] != "passed":
        return base
    try:
        parsed = OptimizationResult.from_dict(json.loads((run_dir / "result.json").read_bytes()))
    except Exception as exc:
        base["verdict"] = "tampered"
        base["verdict_note"] = f"result.json does not parse after a passing guard: {exc!r}"
        return base
    base.update({"solver_id": parsed.solver_id, "termination": parsed.termination.value,
                 "message": parsed.message, "x": dict(parsed.x),
                 "objective_values": dict(parsed.objective_values),
                 "constraint_residuals": dict(parsed.constraint_residuals),
                 "statuses": {"constraints_satisfied": bool(parsed.constraints_satisfied),
                              "independently_verified": bool(parsed.independently_verified),
                              "optimality_certified": bool(parsed.optimality_certified),
                              "solver_converged": bool(parsed.solver_converged)},
                 "evidence": parsed.to_dict()["evidence"]})
    return base


def _grade_report(run_dir: Path, problem: Any) -> dict[str, Any]:
    from ...optimization.problem import Budget
    from ...optimization.verification import verify_run

    registry = _registry()
    alternates = {solver_id: (lambda p, sid=solver_id: registry.solve_with(
        p, sid, budget=Budget(max_evaluations=DEFAULT_BUDGET)))
        for solver_id in _alternate_ids(run_dir)}
    try:
        return verify_run(run_dir, problem=problem, alternate_solvers=alternates).to_dict()
    except Exception as exc:
        return {"verdict": "tampered", "statuses": {}, "findings": [{"message": repr(exc)}]}


def _alternate_ids(run_dir: Path) -> list[str]:
    try:
        items = json.loads((run_dir / "evidence.json").read_bytes())["evidence"]
    except Exception:
        return []
    return sorted({item["solver_id"] for item in items
                   if item.get("kind") == "alternate_solver" and item.get("solver_id")})


class _XiKernel:
    """Declared-unit xi sampling for an ``UncertainProblem``, with the E16-02 kernel behind it."""

    def __init__(self, wrapper: Any):
        from ...uncertainty import Empirical, LogNormal, Normal, RandomVariable, TruncatedNormal, \
            UncertaintyRegistry, Uniform

        self.names = list(wrapper.xi_names)
        parameters = {p.name: p for p in wrapper.problem.parameters}
        registry, exponential = UncertaintyRegistry(), {}
        for item in wrapper.uncertainty.parameters:
            parameter, law = parameters[item.name], item.distribution
            if law is None:
                raise ValueError(f"uncertain parameter {item.name!r} carries no law to sample")
            if law.kind == "exponential":
                exponential[item.name] = float(law.rate)
                continue
            build = {"uniform": lambda: Uniform(lower=law.lower, upper=law.upper),
                     "normal": lambda: Normal(mu=law.mean, sigma=law.sd),
                     "truncated-normal": lambda: TruncatedNormal(mu=law.mean, sigma=law.sd, lower=law.lower,
                                                                 upper=law.upper),
                     "lognormal": lambda: LogNormal(mu=math.log(law.median), sigma=law.sigma_log),
                     "empirical": lambda: Empirical(values=law.samples, weights=law.weights)}.get(law.kind)
            if build is None:
                raise ValueError(f"law kind {law.kind!r} cannot be sampled by the studio")
            registry.register_variable(RandomVariable(name=item.name, unit=parameter.unit, distribution=build()))
        self.registry, self.exponential = registry, exponential

    def values(self, uniforms: Any) -> Any:
        import numpy as np

        if uniforms is None:
            return None
        if not self.exponential:
            return self.registry.sample_uniforms(self.names, uniforms)
        columns = []
        for i, name in enumerate(self.names):
            rate = self.exponential.get(name)
            columns.append(-np.log1p(-uniforms[:, i]) / rate if rate is not None
                           else self.registry.sample_uniforms([name], uniforms[:, i:i + 1])[:, 0])
        return np.column_stack(columns)

    def sd_map(self, wrapper: Any) -> dict[str, float]:
        """One scale per axis for the standardized gradient: the law's sd, or a support-based proxy."""
        out = {}
        for item in wrapper.uncertainty.parameters:
            law = item.distribution
            if law.kind in ("normal", "truncated-normal"):
                out[item.name] = float(law.sd)
            elif law.kind == "uniform":
                out[item.name] = abs(float(law.upper) - float(law.lower)) / math.sqrt(12.0)
            elif law.kind == "lognormal":
                out[item.name] = float(law.median) * (math.exp(float(law.sigma_log) ** 2) - 1.0) ** 0.5
            elif law.kind == "empirical":
                samples = [float(s) for s in law.samples or [] if s is not None]
                mean = sum(samples) / max(len(samples), 1)
                out[item.name] = (sum((s - mean) ** 2 for s in samples) / max(len(samples) - 1, 1)) ** 0.5
            elif law.kind == "exponential":
                out[item.name] = 1.0 / float(law.rate)
            else:
                out[item.name] = 1.0
        return out


def _evaluate_rows(inner: Any, x: Mapping[str, float], names: list[str], rows: Any, tools) -> list[float]:
    import dataclasses

    if rows is None:
        return []
    objective = _objective_name(inner)
    parameters = {p.name: p for p in inner.parameters}
    values = []
    for row in rows:
        variant = dataclasses.replace(
            inner, parameters=[dataclasses.replace(parameters[name], value=float(value))
                               for name, value in zip(names, row)])
        values.append(float(variant.evaluate(x, tools).objectives[objective]))
    return values


def _saltelli(inner: Any, x: Mapping[str, float], names: list[str], xi: _XiKernel, tools,
              n: int, seed: int) -> dict[str, Any] | None:
    import numpy as np

    from ...uncertainty import unit_cube

    dims = len(names)
    if dims > 8:
        return None
    cube = unit_cube(2 * int(n), dims, int(seed), "sobol")
    a, b = cube[:int(n)], cube[int(n):]
    ya = _evaluate_rows(inner, x, names, xi.values(a), tools)
    yb = _evaluate_rows(inner, x, names, xi.values(b), tools)
    var = float(np.var(np.asarray(ya + yb)))
    first = {}
    for j, name in enumerate(names):
        swapped = a.copy()
        swapped[:, j] = b[:, j]
        y_ab = np.asarray(_evaluate_rows(inner, x, names, xi.values(swapped), tools))
        y_b = np.asarray(yb)
        first[name] = float(max(0.0, float(np.mean(y_b * (y_ab - np.asarray(ya)))) / var)) if var > 0 else 0.0
    return {"n": int(n), "first_order": first}


def _standard_gradient(inner: Any, x: Mapping[str, float], names: list[str], sd: Mapping[str, float],
                       tools) -> dict[str, float]:
    import dataclasses

    objective = _objective_name(inner)
    out = {}
    for name in names:
        base = float(next(p for p in inner.parameters if p.name == name).value)
        scale = float(sd.get(name, 1.0)) or 1.0
        step = max(abs(base) * 1e-2, abs(scale) * 1e-2, 1e-9)
        partials = []
        for sign in (+1.0, -1.0):
            variant = dataclasses.replace(
                inner, parameters=[dataclasses.replace(p, value=base + sign * step)
                                   if p.name == name else p for p in inner.parameters])
            partials.append(float(variant.evaluate(x, tools).objectives[objective]))
        out[name] = (partials[0] - partials[1]) / (2.0 * step) * scale
    return out


def _quick_summary(values: list[float]) -> dict[str, float]:
    import numpy as np

    data = np.asarray([float(v) for v in values if math.isfinite(v)], dtype=float)
    if data.size == 0:
        return {"mean": float("nan"), "var95": float("nan"), "cvar95": float("nan")}
    data.sort()
    var95 = float(np.quantile(data, 0.95))
    tail = data[data >= var95]
    return {"mean": float(data.mean()), "var95": var95,
            "cvar95": float(tail.mean()) if tail.size else var95}


def _nominal(inner: Any, name: str) -> float:
    return float(next(p for p in inner.parameters if p.name == name).value)


def _objective_name(inner: Any) -> str:
    first = inner.objectives[0].name
    return first if isinstance(first, str) else str(first)


def _sense(inner: Any) -> str:
    return getattr(getattr(inner.objectives[0], "sense", "minimize"), "value", "minimize")


def _slug(name: str) -> str:
    keep = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in str(name).strip())
    return keep.strip("-.") or "experiment"


def _plain(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    value = getattr(obj, "value", None)
    return value if isinstance(value, (int, float, str)) else obj
