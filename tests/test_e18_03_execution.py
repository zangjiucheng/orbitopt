"""E18-03: deterministic cislunar execution.

Candidate generation through the E14 IR, frozen-tolerance propagation,
DOP853/RK45 model comparison, an E15 seeded sweep, byte-identical reports,
and Workbench/CLI parity over the same core function.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from orbitopt.cislunar import reference_case
from orbitopt.cislunar.execution import (
    ExecutionConfig,
    ExecutionError,
    ExecutionReport,
    build_candidate_problem,
    build_default_plan,
    run_execution,
    validate_plan_for_execution,
    write_execution_report,
)
from orbitopt.optimization import validate_problem
from orbitopt.viz.workbench import cislunar as wb

ROOT = Path(__file__).resolve().parents[1]


def test_default_plan_validates_and_candidate_problem_is_valid_ir():
    plan = build_default_plan()
    validate_plan_for_execution(plan)  # must not raise
    problem = build_candidate_problem(reference_case(), ExecutionConfig())
    assert validate_problem(problem) == []
    assert problem.budget.max_evaluations == 25  # 5x5 discrete grid


def test_execution_is_deterministic_and_checks_pass():
    first, second = run_execution(), run_execution()
    assert first == second
    assert first.digest == second.digest
    assert all(c["passed"] for c in first.checks)
    assert first.candidate["solver_id"] == "orbitopt.enumeration"
    assert first.candidate["evaluations"] == 25
    assert first.propagation["method"] == "DOP853"
    assert first.propagation["jacobi_drift"] <= 1e-12
    assert first.model_comparison["within_tolerances"]
    assert first.model_comparison["max_final_state_diff"] <= 1e-9
    assert first.sweep["n"] == 8 and first.sweep["sampler"] == "lhs"
    assert first.sweep["budget"] == {"max_evaluations": 8, "spent": 8, "remaining": 0}
    assert first.sweep["summary"]["jacobi_drift_max"] <= 1e-12


def test_written_reports_are_byte_identical_and_reload(tmp_path):
    one, two = tmp_path / "one", tmp_path / "two"
    write_execution_report(run_execution(), one)
    write_execution_report(run_execution(), two)
    assert (one / "execution.json").read_bytes() == (two / "execution.json").read_bytes()
    loaded = wb.load_report(one)
    assert loaded.digest == run_execution().digest
    assert wb.view_report(loaded)["passed"] is True
    assert wb.view_report(loaded.to_dict())["failed_checks"] == []


def test_bad_config_and_bad_plan_are_refused():
    with pytest.raises(ExecutionError):
        ExecutionConfig(grid=())
    with pytest.raises(ExecutionError):
        ExecutionConfig(sweep_sampler="not-a-sampler")
    with pytest.raises(ExecutionError):
        run_execution(plan=build_default_plan(), config=ExecutionConfig(solver_id="no.such.solver"))


def test_workbench_and_cli_parity(tmp_path):
    workbench = wb.run_cislunar(out_dir=tmp_path / "wb")
    cli_dir = tmp_path / "cli"
    proc = subprocess.run(
        [sys.executable, "-m", "orbitopt", "cislunar", "run", "-o", str(cli_dir), "--json"],
        cwd=ROOT, capture_output=True, text=True, check=True)
    cli_report = json.loads(proc.stdout)
    assert cli_report == workbench.to_dict()
    assert (cli_dir / "execution.json").read_bytes() == (tmp_path / "wb" / "execution.json").read_bytes()
    assert ExecutionReport.from_dict(cli_report).digest == workbench.digest


def test_cli_rejects_bad_seed_and_wrong_stage_order(tmp_path):
    proc = subprocess.run([sys.executable, "-m", "orbitopt", "cislunar", "run",
                           "-o", str(tmp_path / "x"), "--sweep-n", "0"],
                          cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 2
    import dataclasses
    reversed_plan = dataclasses.replace(build_default_plan(),
                                         stages=tuple(reversed(build_default_plan().stages)))
    with pytest.raises(ExecutionError):
        validate_plan_for_execution(reversed_plan)
