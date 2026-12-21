"""Workbench surface for E23-02 coupled digital-twin runs.

Qt-free, like the rest of the workbench core: this module only translates
between the workbench and :func:`orbitopt.digital_twin.composition.run_coupled_workflow`
/ :func:`orbitopt.digital_twin.qualification.qualify_coupled_workflow`, the
same functions any other caller runs. A Workbench run and a direct run of
the same workflow and config therefore produce the same report digest,
and :func:`load_coupled_report` re-reads a written report with its digest
re-checked.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from orbitopt.digital_twin.composition import (CoupledRunConfig, CoupledRunReport,
                                               load_coupled_report as _load,
                                               run_coupled_workflow,
                                               write_coupled_report)
from orbitopt.digital_twin.contracts import CoupledWorkflow
from orbitopt.digital_twin.qualification import (CoupledQualificationReport,
                                                 qualify_coupled_workflow)

__all__ = ["load_coupled_report", "qualify_coupled", "run_coupled",
           "view_coupled_report", "view_qualification_report"]


def run_coupled(workflow: CoupledWorkflow, config: CoupledRunConfig | None = None,
                out_dir: str | Path | None = None) -> CoupledRunReport:
    """Run the coupled workflow (optionally writing its report); the core run, verbatim."""
    report = run_coupled_workflow(workflow, config)
    if out_dir is not None:
        write_coupled_report(report, out_dir)
    return report


def load_coupled_report(out_dir: str | Path) -> CoupledRunReport:
    """Read ``coupled-run.json`` from ``out_dir`` and verify its digest."""
    return _load(out_dir)


def qualify_coupled(workflow: CoupledWorkflow,
                    config: CoupledRunConfig | None = None) -> CoupledQualificationReport:
    """Qualify a coupled workflow against independent references."""
    return qualify_coupled_workflow(workflow, config)


def view_coupled_report(report: CoupledRunReport | Mapping[str, Any]) -> dict:
    """The dict a Workbench panel renders for a coupled run report."""
    data = report.to_dict() if isinstance(report, CoupledRunReport) else dict(report)
    data["stage_ids"] = sorted(data.get("stage_artifacts", {}))
    data["sample_counts"] = {
        stage_id: (len(artifact.get("samples", artifact.get("history", {}).get("samples", [])))
                   if "series" not in artifact else len(artifact["series"]["t_s"]))
        for stage_id, artifact in data.get("stage_artifacts", {}).items()}
    data["manifest_stages"] = sorted(data.get("manifest", {}).get("stage_artifacts", {}))
    data["manifest_binds"] = data["stage_ids"] == data["manifest_stages"]
    return data


def view_qualification_report(report: CoupledQualificationReport | Mapping[str, Any]) -> dict:
    """The dict a Workbench panel renders for a qualification report."""
    data = report.to_dict() if isinstance(report, CoupledQualificationReport) else dict(report)
    data["passed"] = bool(data.get("checks")) and all(c.get("passed") for c in data.get("checks", []))
    data["failed_checks"] = [c.get("name") for c in data.get("checks", []) if not c.get("passed")]
    return data
