"""Scientific report for the Workbench: inputs, assumptions, budgets, outputs, verdicts, limitations, replay.

This module is pure and Qt-free. :func:`build_report` reads only duck-typed
attributes from a session and a sequence runner, so the same builder serves
the real :class:`~orbitopt.viz.optimize.session.StudioSession` and
:class:`~orbitopt.viz.workbench.sequence.SequenceRunner` and plain fakes in
tests, and it never imports either of them.

Honesty rules the builder keeps:

* a verdict is shown only with its source. Guard verdicts come from the
  independent re-grade (``runner.outputs[REPORT]``); run-view statuses are
  shown with ``RunView.report_source`` verbatim, which names the screen or
  final verification they actually came from, never as an independent check;
* limitations are derived from what is missing, never written as success:
  an offline provider, a guard that has not run, an optimality claim that
  did not pass, no uncertainty resource, a replay that has not been done,
  unsupported compile entries, and project limits that were never set;
* an empty section is ``not run / none recorded`` downstream, never a blank
  that could be read as a pass.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .sequence import CLAIMS, REPLAY, REPORT, RUN, STAGES, STATISTICAL

__all__ = ["BudgetRow", "ReplayInfo", "ScientificReport", "VerdictRow", "build_report", "report_html",
           "write_report"]

FORMAT = "orbitopt.workbench.report/1"
_LIMIT_FIELDS = ("max_iterations", "max_evaluations", "max_wall_s", "max_tokens")


@dataclass(frozen=True)
class BudgetRow:
    label: str
    used: Any
    limit: Any
    unit: str = ""


@dataclass(frozen=True)
class VerdictRow:
    claim: str
    outcome: str
    reason: str
    source: str


@dataclass(frozen=True)
class ReplayInfo:
    available: bool
    status: str
    digest_checked: bool
    detail: str


@dataclass(frozen=True)
class ScientificReport:
    format: str = FORMAT
    project: str = ""
    inputs: tuple[tuple[str, str], ...] = ()
    assumptions: tuple[str, ...] = ()
    budgets: tuple[BudgetRow, ...] = ()
    outputs: tuple[str, ...] = ()
    verdicts: tuple[VerdictRow, ...] = ()
    limitations: tuple[str, ...] = ()
    replay: ReplayInfo = ReplayInfo(False, "not run", False, "No run to replay.")
    meta: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready form: pairs become lists, rows become dicts."""
        return {
            "format": self.format,
            "project": self.project,
            "inputs": [[label, value] for label, value in self.inputs],
            "assumptions": list(self.assumptions),
            "budgets": [{"label": b.label, "used": b.used, "limit": b.limit, "unit": b.unit}
                        for b in self.budgets],
            "outputs": list(self.outputs),
            "verdicts": [{"claim": v.claim, "outcome": v.outcome, "reason": v.reason, "source": v.source}
                         for v in self.verdicts],
            "limitations": list(self.limitations),
            "replay": {"available": self.replay.available, "status": self.replay.status,
                       "digest_checked": self.replay.digest_checked, "detail": self.replay.detail},
            "meta": [[label, value] for label, value in self.meta],
        }


# ------------------------------------------------------------------------------------------- extraction helpers


def _get(obj: Any, name: str, default: Any = None) -> Any:
    return getattr(obj, name, default)


def _text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    text = getattr(value, "value", value)  # enums read as their value
    return str(text) if text is not None else default


def _digest_of(obj: Any) -> str | None:
    if obj is None:
        return None
    digest = getattr(obj, "digest", None)
    if callable(digest):
        try:
            digest = digest()
        except Exception:  # noqa: BLE001 -- a digest that cannot be computed is not shown
            return None
    return None if digest is None else str(digest)


def _project_limits(project: Any) -> Mapping[str, Any] | None:
    """The project's own limits as a mapping, only when at least one field is set."""
    limits = _get(project, "limits") if project is not None else None
    if limits is None:
        return None
    if isinstance(limits, Mapping):
        values = dict(limits)
    else:
        values = {f: _get(limits, f) for f in _LIMIT_FIELDS}
    return values if any(v is not None for v in values.values()) else None


def _limits_text(session: Any, project: Any) -> str:
    project_limits = _project_limits(project)
    if project_limits is not None:
        return ", ".join(f"{f}={_text(v)}" for f, v in project_limits.items() if v is not None)
    runtime = _get(session, "limits")
    if isinstance(runtime, Mapping) and runtime:
        return "runtime: " + ", ".join(f"{k}={_text(v)}" for k, v in runtime.items())
    return "runtime defaults, no project limits set"


def _format_assumption(entry: Any) -> str:
    if isinstance(entry, Mapping):
        if "field" in entry and "value" in entry:
            return f"{entry['field']}: {entry['value']}"
        return json.dumps(entry, sort_keys=True, default=str)
    return str(entry)


def _format_unsupported(entry: Any) -> str:
    if isinstance(entry, Mapping):
        for key in ("reason", "text", "message", "feature"):
            if entry.get(key):
                return str(entry[key])
        return json.dumps(entry, sort_keys=True, default=str)
    return str(entry)


def _num(value: Any) -> str:
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{value:g}"
    return str(value)


def _best_text(best: Any) -> str:
    if best is None:
        return "no best point recorded"
    if isinstance(best, Mapping):
        parts = []
        for key in ("solver_id", "x", "objective_values", "termination"):
            if best.get(key) is not None:
                parts.append(f"{key}={json.dumps(best[key], sort_keys=True, default=str)}")
        return "; ".join(parts) if parts else json.dumps(best, sort_keys=True, default=str)
    return str(best)


def _run_view(session: Any) -> Any | None:
    view_fn = _get(session, "run_view")
    if not callable(view_fn):
        return None
    try:
        return view_fn()
    except Exception:  # noqa: BLE001 -- a view that cannot be built is reported as no run, not a crash
        return None


def _states(runner: Any) -> Mapping[str, Any]:
    states_fn = _get(runner, "states")
    if not callable(states_fn):
        return {}
    try:
        states = states_fn()
    except Exception:  # noqa: BLE001
        return {}
    return states if isinstance(states, Mapping) else {}


def _next_step(runner: Any) -> str:
    next_fn = _get(runner, "next")
    if not callable(next_fn):
        return "unknown"
    try:
        step = next_fn()
    except Exception:  # noqa: BLE001
        return "unknown"
    kind, action = _get(step, "kind"), _get(step, "action")
    if not kind:
        return "done"
    title = _text(_get(STAGES.get(kind), "title"), kind) if isinstance(STAGES, Mapping) else kind
    return f"{title} ({kind}): {action}" if action else title


def _global_status(runner: Any) -> Any | None:
    status_fn = _get(runner, "global_status")
    if not callable(status_fn):
        return None
    try:
        return status_fn()
    except Exception:  # noqa: BLE001
        return None


def _guard(runner: Any) -> Any | None:
    outputs = _get(runner, "outputs")
    if isinstance(outputs, Mapping):
        return outputs.get(REPORT)
    getter = _get(outputs, "get")
    if callable(getter):
        try:
            return getter(REPORT)
        except Exception:  # noqa: BLE001
            return None
    return None


def _robust_run(runner: Any) -> Any | None:
    """The runner's last run when it is a robust pair (a ``sequence.RunHandle``)."""
    outputs = _get(runner, "outputs")
    run = outputs.get(RUN) if isinstance(outputs, Mapping) else None
    return run if _get(run, "kind") == "robust" else None


def _replay_info(session: Any, runner: Any = None) -> ReplayInfo:
    robust = _robust_run(runner)
    if robust is not None:
        replayed = runner.outputs.get(REPLAY)
        if replayed is None:
            return ReplayInfo(True, "not run", False, "Replay available: solve both sides again from the record.")
        status = replayed.outputs[REPLAY].upper()
        return ReplayInfo(True, status, False, f"{robust.path.name}: {status}; both sides solved again from the record")
    result = _get(session, "replay_result")
    if result is None:
        if _get(session, "result") is not None:
            return ReplayInfo(True, "not run", False,
                              "Replay available: re-run the finished run with no model call; not yet checked.")
        return ReplayInfo(False, "not run", False, "No run to replay.")
    status = _text(_get(result, "status"), "not run")
    checked = bool(_get(result, "digest_checked", False))
    path = _get(result, "path")
    parts = _get(result, "parts") or ()
    where = Path(path).name if path is not None else "replay"
    detail = f"{where}: {status}; manifest digest {'checked' if checked else 'not checked'}"
    if parts:
        detail += "; " + ", ".join(f"{_text(_get(p, 'name'))} {_text(_get(p, 'status'))}".strip() for p in parts)
    return ReplayInfo(True, status, checked, detail)


# ------------------------------------------------------------------------------------------- the builder


def build_report(session: Any, runner: Any, project: Any = None, *, folder: Any = None) -> ScientificReport:
    """Build the report from a session, its sequence runner, and (optionally) the project.

    Every read is duck-typed attribute access, so a session or runner need
    only carry the fields the Workbench uses. Missing pieces become honest
    limitations, never defaults presented as results.
    """
    if isinstance(project, str):
        project_name, project = project, None
    else:
        project_name = _text(_get(project, "name"), "") if project is not None else ""
    if not project_name and folder is not None:
        project_name = Path(folder).name

    provider = _get(session, "provider")
    real = _get(provider, "real", False)
    if not real:
        real = bool(_get(session, "real_provider", False))
    example = _get(session, "example")

    inputs: list[tuple[str, str]] = []
    if project_name:
        inputs.append(("Project", project_name))
    if folder is not None:
        inputs.append(("Folder", str(folder)))
    prompt = _text(_get(session, "prompt"), "")
    inputs.append(("Statement", prompt.strip() or "not given"))
    inputs.append(("Example", _text(_get(example, "key"), "") if example is not None else "none"))
    draft_digest = _digest_of(_get(session, "draft"))
    confirmed_digest = _digest_of(_get(session, "confirmed"))
    inputs.append(("Draft digest", draft_digest or "not run"))
    inputs.append(("Confirmed digest", confirmed_digest or "not confirmed"))
    inputs.append(("Phase", _text(_get(session, "phase"), "unknown")))
    inputs.append(("Provider", _text(_get(provider, "label"), "unknown")))
    inputs.append(("Provider kind", _text(_get(provider, "kind"), "unknown")))
    inputs.append(("Provider real", "yes" if real else "no"))
    inputs.append(("Planner", _text(_get(session, "planner"), "unknown")))
    inputs.append(("Seed", _text(_get(session, "seed"), "")))
    inputs.append(("Limits", _limits_text(session, project)))
    solver = _get(project, "solver") if project is not None else None
    if solver is not None:
        inputs.append(("Project solver",
                       (f"{_text(_get(solver, 'mode'), 'agent')} · planner {_text(_get(solver, 'planner'), 'unknown')}"
                        f" · seed {_text(_get(solver, 'seed'))}")))
    runs = _get(project, "runs") if project is not None else None
    if runs is not None:
        inputs.append(("Project runs recorded", str(len(runs))))

    compile_view = _get(session, "compile_view")
    assumptions: list[str] = []
    unsupported: list[str] = []
    if compile_view is not None:
        assumptions.extend(_format_assumption(a) for a in _get(compile_view, "assumptions") or ())
        raw_unsupported = _get(compile_view, "unsupported")
        if isinstance(raw_unsupported, Mapping):
            unsupported.extend(_format_unsupported(v) for v in raw_unsupported.values())
        elif raw_unsupported:
            unsupported.append(_format_unsupported(raw_unsupported))

    view = _run_view(session)
    budgets: list[BudgetRow] = []
    outputs: list[str] = []
    if view is not None:
        for meter in _get(view, "meters") or ():
            budgets.append(BudgetRow(_text(_get(meter, "label"), "meter"), _get(meter, "used"),
                                     _get(meter, "limit"), _text(_get(meter, "unit"), "")))
        status = _text(_get(view, "status"), "")
        if status:
            outputs.append(f"Run status: {status}")
        stop_reason = _text(_get(view, "stop_reason"), "")
        if stop_reason:
            outputs.append(f"Stop reason: {stop_reason}")
        rows = _get(view, "rows") or ()
        outputs.append(f"Iterations: {len(rows)}")
        if _get(view, "objective_name"):
            outputs.append(f"Objective: {_text(_get(view, 'objective_name'))} ({_text(_get(view, 'sense'), 'minimize')})")
        best_label = _text(_get(view, "best_label"), "")
        if best_label:
            outputs.append(f"Best label: {best_label}")
        if _get(view, "best") is not None:
            outputs.append(f"Best point: {_best_text(_get(view, 'best'))}")
        view_verdict = _text(_get(view, "verdict"), "")
        if view_verdict:
            outputs.append(f"Run view verdict: {view_verdict}")
        for event in _get(view, "budget") or ():
            outputs.append(f"Budget event: {json.dumps(event, sort_keys=True, default=str)}")
    elif _robust_run(runner) is not None:
        outputs.append(f"Robust pair recorded: {_robust_run(runner).path}")
        audit = runner.outputs.get(STATISTICAL)
        if audit is not None:
            outputs.append(f"Statistical audit: {audit['status'].replace('_', ' ')}")
    elif _get(session, "result") is not None:
        outputs.append(f"Run recorded: {_text(getattr(_get(session, 'result'), 'experiment_dir', ''))}")
    for kind, stage in _states(runner).items():
        outputs.append(f"Stage {kind}: {_text(_get(stage, 'state'), 'unknown')}")

    verdicts: list[VerdictRow] = []
    guard = _guard(runner)
    if guard is not None:
        statuses = _get(guard, "statuses") or {}
        reasons = _get(guard, "reasons") or {}
        if not isinstance(statuses, Mapping):
            statuses = {}
        if not isinstance(reasons, Mapping):
            reasons = {}
        verdicts.extend(VerdictRow(claim, _text(statuses.get(claim), "not_assessed"),
                                   _text(reasons.get(claim), ""), "independent guard re-grade") for claim in CLAIMS)
    elif view is not None:
        source = _text(_get(view, "report_source"), "run view")
        verdicts.extend(VerdictRow(_text(_get(line, "name")), _text(_get(line, "outcome"), "not run"),
                                   _text(_get(line, "reason"), ""), source)
                        for line in _get(view, "statuses") or ())

    limitations: list[str] = []
    if not real:
        limitations.append("Offline mock provider: compile uses scripted replies and no model is called.")
    if guard is None:
        limitations.append("Independent verdict not run: the Verify (guard) stage has not graded this run.")
    if any(v.claim == "optimality_certified" and v.outcome != "passed" for v in verdicts):
        outcome = next(v.outcome for v in verdicts if v.claim == "optimality_certified")
        limitations.append(f"Global optimality not certified: optimality_certified is {outcome}.")
    if runner is not None and _get(runner, "uncertainty") is None:
        limitations.append("No robust pair or statistical audit in this sequence: no uncertainty resource is set.")
    replay = _replay_info(session, runner)
    replay_result = _get(session, "replay_result")
    if _robust_run(runner) is not None:
        if replay.status != "EQUAL":
            limitations.append("Replay diverged: solving both sides again found another answer."
                               if replay.status == "DIVERGED" else
                               "Replay not yet checked: no replay result is recorded.")
    elif replay_result is None:
        limitations.append("Replay not yet checked: no replay result is recorded.")
    else:
        replay_status = _text(_get(replay_result, "status"), "")
        if replay_status == "DIVERGED":
            limitations.append("Replay diverged: re-running the recorded run did not reproduce it.")
        elif replay_status == "UNVERIFIED":
            limitations.append("Replay matched only the run's own manifest: no digest pinned outside the run "
                               "was checked, so the match is not independent evidence.")
    limitations.extend(f"Unsupported compile entry: {entry}" for entry in unsupported)
    if _project_limits(project) is None:
        limitations.append("Project sets no limits: runtime defaults apply.")
    if view is None and _get(session, "result") is None and _robust_run(runner) is None:
        limitations.append("No run recorded: no run outputs until a run finishes.")
    if view is not None and _get(view, "budget"):
        limitations.append("A budget limit cut the run short: see the budget events under Outputs.")
    draft = _get(session, "draft")
    if draft is not None and _get(draft, "valid", True) is False:
        limitations.append("Draft problem is not valid: it cannot be confirmed or run.")
    status = _global_status(runner)
    if status is not None and _get(status, "stale"):
        limitations.append("Global status is stale: the problem or its uncertainty changed since this run.")

    meta: list[tuple[str, str]] = []
    meta.append(("Next step", _next_step(runner)))
    if status is not None:
        meta.append(("Global status", _text(_get(status, "text"), _text(_get(status, "label"), ""))))
    sequence = _get(runner, "sequence") if runner is not None else None
    if sequence:
        meta.append(("Sequence", ", ".join(_text(_get(step, "kind"), str(step)) for step in sequence)))
    meta.append(("Runner uncertainty", "set" if runner is not None and _get(runner, "uncertainty") is not None else "none"))
    meta.append(("Replay available", "yes" if replay.available else "no"))

    return ScientificReport(project=project_name, inputs=tuple(inputs), assumptions=tuple(assumptions),
                            budgets=tuple(budgets), outputs=tuple(outputs), verdicts=tuple(verdicts),
                            limitations=tuple(limitations), replay=replay, meta=tuple(meta))


# ------------------------------------------------------------------------------------------- export


def _esc(value: Any) -> str:
    return html.escape("—" if value is None else str(value))


def _section(title: str, body: str) -> str:
    return f"<h2>{_esc(title)}</h2>\n{body or '<p>not run / none recorded</p>'}"


def report_html(doc: Any) -> str:
    """A readable, self-contained HTML page for :meth:`ScientificReport.to_dict`'s output."""
    if not isinstance(doc, Mapping):
        doc = doc.to_dict()
    inputs = "".join(f"<tr><th>{_esc(k)}</th><td>{_esc(v)}</td></tr>" for k, v in doc.get("inputs", []))
    assumptions = "<ul>" + "".join(f"<li>{_esc(a)}</li>" for a in doc.get("assumptions", [])) + "</ul>" \
        if doc.get("assumptions") else ""
    budgets = "".join(f"<tr><td>{_esc(b['label'])}</td><td>{_esc(_num(b['used']))}</td>"
                      f"<td>{_esc(_num(b['limit']))}</td><td>{_esc(b.get('unit', ''))}</td></tr>"
                      for b in doc.get("budgets", []))
    outputs = "<ul>" + "".join(f"<li>{_esc(o)}</li>" for o in doc.get("outputs", [])) + "</ul>" \
        if doc.get("outputs") else ""
    verdicts = "".join(f"<tr><td>{_esc(v['claim'])}</td><td>{_esc(v['outcome'])}</td>"
                       f"<td>{_esc(v['reason'])}</td><td>{_esc(v['source'])}</td></tr>"
                       for v in doc.get("verdicts", []))
    limitations = "<ul>" + "".join(f"<li>{_esc(l)}</li>" for l in doc.get("limitations", [])) + "</ul>" \
        if doc.get("limitations") else ""
    replay = doc.get("replay") or {}
    replay_body = (f"<p>Available: {_esc('yes' if replay.get('available') else 'no')} · "
                   f"Status: {_esc(replay.get('status'))} · "
                   f"Manifest digest checked: {_esc('yes' if replay.get('digest_checked') else 'no')}</p>"
                   f"<p>{_esc(replay.get('detail'))}</p>") if replay else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Scientific report — {_esc(doc.get('project'))}</title>
<style>
body {{ font-family: -apple-system, "Segoe UI", sans-serif; margin: 2rem; color: #111; background: #fff; }}
table {{ border-collapse: collapse; margin: 0.5rem 0 1.5rem; }}
td, th {{ border: 1px solid #ccc; padding: 4px 8px; text-align: left; vertical-align: top; }}
</style></head><body>
<h1>Scientific report</h1>
<p>Format: {_esc(doc.get('format'))} · Project: {_esc(doc.get('project'))}</p>
{_section('Inputs', f'<table>{inputs}</table>' if inputs else '')}
{_section('Assumptions', assumptions)}
{_section('Budgets', f"<table><tr><th>Budget</th><th>Used</th><th>Limit</th><th>Unit</th></tr>{budgets}</table>" if budgets else '')}
{_section('Outputs', outputs)}
{_section('Independent verdicts', f"<table><tr><th>Claim</th><th>Outcome</th><th>Reason</th><th>Source</th></tr>{verdicts}</table>" if verdicts else '')}
{_section('Limitations', limitations)}
{_section('Replay', replay_body)}
</body></html>
"""


def write_report(report: Any, json_path: Any, html_path: Any) -> dict[str, Any]:
    """Write ``report`` as JSON and HTML; return the JSON document written."""
    doc = report.to_dict() if not isinstance(report, Mapping) else report
    json_path, html_path = Path(json_path), Path(html_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    html_path.write_text(report_html(doc), encoding="utf-8")
    return doc
