"""Workbench surface for E18-03 deterministic cislunar execution.

Qt-free, like the rest of the workbench core: this module only translates
between the workbench and :func:`orbitopt.cislunar.execution.run_execution`,
the same function the CLI runs. A Workbench run and a CLI run with the same
plan and config therefore produce the same report digest, and
:func:`load_report` re-reads a written report with its digest checked.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from orbitopt.cislunar.execution import (
    REPORT_FILENAME,
    ExecutionConfig,
    ExecutionReport,
    run_execution,
    write_execution_report,
)

__all__ = ["load_report", "run_cislunar", "view_report"]


def run_cislunar(plan: Any = None, config: ExecutionConfig | None = None,
                 out_dir: str | Path | None = None) -> ExecutionReport:
    """Run the executor (optionally writing ``execution.json``); the CLI's run, verbatim."""
    report = run_execution(plan=plan, config=config)
    if out_dir is not None:
        write_execution_report(report, out_dir)
    return report


def load_report(out_dir: str | Path) -> ExecutionReport:
    """Read ``execution.json`` from ``out_dir`` and verify its digest."""
    import json

    path = Path(out_dir) / REPORT_FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from None
    except ValueError as exc:
        raise ValueError(f"{path}: not valid JSON: {exc}") from None
    return ExecutionReport.from_dict(data)


def view_report(report: ExecutionReport | Mapping[str, Any]) -> dict:
    """The dict a Workbench panel renders: the report itself, plus pass/fail rollups.

    Accepts a report or its plain dict form (e.g. a loaded JSON document), so
    a panel never has to know which side of the serialisation it is on.
    """
    data = report.to_dict() if isinstance(report, ExecutionReport) else dict(report)
    checks = data.get("checks", [])
    data["passed"] = bool(checks) and all(c.get("passed") for c in checks)
    data["failed_checks"] = [c.get("name") for c in checks if not c.get("passed")]
    return data
