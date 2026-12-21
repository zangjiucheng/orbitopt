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
from orbitopt.cislunar.comparison import (
    ComparisonConfig,
    ComparisonReport,
    compare_candidates,
    write_comparison_report,
)
from orbitopt.cislunar.comparison import REPORT_FILENAME as COMPARISON_FILENAME
from orbitopt.cislunar.verification import (
    REPORT_FILENAME as VERIFICATION_FILENAME,
    VerificationReport,
    replay_verification,
)

__all__ = ["compare_cislunar", "load_comparison_report", "load_report",
           "load_verification_report", "run_cislunar", "verify_cislunar",
           "view_comparison_report", "view_report", "view_verification_report"]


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


def verify_cislunar(execution: Any, out_dir: str | Path | None = None) -> VerificationReport:
    """Independently verify a written execution report (the CLI's verify, verbatim)."""
    return replay_verification(execution, out_dir)


def load_verification_report(out_dir: str | Path) -> VerificationReport:
    """Read ``verification.json`` from ``out_dir`` and verify its digest."""
    import json

    path = Path(out_dir) / VERIFICATION_FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from None
    except ValueError as exc:
        raise ValueError(f"{path}: not valid JSON: {exc}") from None
    return VerificationReport.from_dict(data)


def view_verification_report(report: VerificationReport | Mapping[str, Any]) -> dict:
    """The dict a Workbench panel renders for a verification report."""
    data = report.to_dict() if isinstance(report, VerificationReport) else dict(report)
    data["passed"] = data.get("verdict") == "passed"
    data["failed_observables"] = [c.get("name") for c in data.get("observables", [])
                                  if c.get("classification") == "model_disagreement"]
    data["inconclusive_observables"] = [c.get("name") for c in data.get("observables", [])
                                        if c.get("classification") == "inconclusive"]
    return data


def compare_cislunar(config: ComparisonConfig | None = None,
                     out_dir: str | Path | None = None) -> ComparisonReport:
    """Compare nominal and risk-aware candidates (the CLI's compare, verbatim)."""
    report = compare_candidates(comparison_config=config)
    if out_dir is not None:
        write_comparison_report(report, out_dir)
    return report


def load_comparison_report(out_dir: str | Path) -> ComparisonReport:
    """Read ``comparison.json`` from ``out_dir`` and verify its digest."""
    import json

    path = Path(out_dir) / COMPARISON_FILENAME
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"cannot read {path}: {exc}") from None
    except ValueError as exc:
        raise ValueError(f"{path}: not valid JSON: {exc}") from None
    return ComparisonReport.from_dict(data)


def view_comparison_report(report: ComparisonReport | Mapping[str, Any]) -> dict:
    """The dict a Workbench panel renders for a comparison report."""
    data = report.to_dict() if isinstance(report, ComparisonReport) else dict(report)
    data["qualified_arms"] = [a.get("kind") for a in data.get("arms", [])
                              if a.get("qualification", {}).get("status") == "qualified"]
    data["all_qualified"] = bool(data.get("arms")) and len(data["qualified_arms"]) == len(data["arms"])
    return data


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
