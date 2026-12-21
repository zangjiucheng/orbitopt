"""E18-05: independent cislunar verification and offline replay.

Preregistered observables graded against a from-scratch independent
propagator, numerical-error vs model-disagreement classification, and
clean offline replay from a written execution.json -- with a failed case
(resealed but tampered primary observable) and inconclusive cases
(undefined flight-path angle at the L4 rest point; loose independent
tolerances whose uncertainty swallows the discrepancy).
"""

import dataclasses
import json
import subprocess
import sys
from pathlib import Path

import pytest

from orbitopt.cislunar import reference_case, run_execution, write_execution_report
from orbitopt.cislunar.execution import ExecutionReport
from orbitopt.cislunar.verification import (
    VerificationConfig,
    VerificationError,
    VerificationReport,
    replay_verification,
    verify_execution,
    verify_observables,
    write_verification_report,
)
from orbitopt.viz.workbench import cislunar as wb

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def execution_report():
    return run_execution()


@pytest.fixture(scope="module")
def verified(execution_report):
    return verify_execution(execution_report)


def test_default_verification_passes_with_numerical_uncertainty(execution_report, verified):
    assert verified.verdict == "passed"
    assert verified.execution_digest == execution_report.digest
    assert verified.digest == verified.compute_digest()
    assert [c["name"] for c in verified.observables] == [
        "final_state", "jacobi_constant", "perilune_altitude_km", "entry_fpa_deg"]
    for check in verified.observables:
        assert check["classification"] == "passed", check
        assert check["difference"] <= check["tolerance"], check
        # The independent legs bracket the numerical error, and it is
        # recorded -- not asserted away.
        assert check["numerical_uncertainty"] is not None
        assert check["numerical_uncertainty"] >= 0.0
    assert verified.runs["tight"]["method"] == "DOP853"
    assert verified.runs["tight"]["rtol"] < 1e-12  # tighter than the executor's frozen tol
    assert verified.runs["rk4"]["method"] == "RK4"
    assert verified.runs["tight_jacobi_drift"] <= 1e-12


def test_verification_is_deterministic(execution_report):
    assert verify_execution(execution_report) == verify_execution(execution_report)


def test_independent_path_reuses_no_executor_dynamics():
    import ast

    tree = ast.parse((ROOT / "src/orbitopt/cislunar/verification.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
    # Propagation must not import the executor's dynamics at all. The only
    # execution import is a lazy, TYPE_CHECKING-only ExecutionReport parse.
    assert not any(m.startswith("orbitopt.astro") for m in imported), imported
    assert "orbitopt.cislunar.execution" not in imported


def test_tampered_primary_observable_is_a_model_disagreement(execution_report):
    tampered_prop = dict(execution_report.propagation)
    tampered_prop["final_state"] = [v + 2e-6 for v in tampered_prop["final_state"]]
    tampered = dataclasses.replace(
        execution_report, propagation=tampered_prop, digest="")
    assert tampered.digest == tampered.compute_digest()  # resealed: the seal is not the check
    result = verify_execution(tampered)
    assert result.verdict == "failed"
    by_name = {c["name"]: c for c in result.observables}
    assert by_name["final_state"]["classification"] == "model_disagreement"
    assert by_name["final_state"]["difference"] > 1e-6
    assert by_name["final_state"]["numerical_uncertainty"] < 1e-9
    assert all(c["passed"] for name, c in by_name.items() if name != "final_state")


def test_undefined_flight_path_angle_is_inconclusive_not_a_pass():
    case = reference_case()
    # L4 rest point: final speed is zero, so entry_fpa_deg is undefined on
    # both sides; perilune is 1.0 DU from the Moon (r2 = 1 at L4).
    expected = {"final_state": list(case.initial_state.state), "jacobi_constant": 3.0,
                "perilune_altitude_km": case.system.du_km - 1737.4, "entry_fpa_deg": None}
    result = verify_observables(case, case.initial_state.state, expected)
    assert result.verdict == "inconclusive"
    by_name = {c["name"]: c for c in result.observables}
    assert by_name["entry_fpa_deg"]["classification"] == "inconclusive"
    assert by_name["entry_fpa_deg"]["independent"] is None
    assert by_name["final_state"]["passed"] and by_name["jacobi_constant"]["passed"]


def test_loose_independent_tolerances_yield_inconclusive(execution_report):
    loose = VerificationConfig(tight_method="RK45", tight_rtol=1e-6, tight_atol=1e-8,
                               coarse_method="RK45", coarse_rtol=1e-4, coarse_atol=1e-6)
    result = verify_execution(execution_report, config=loose)
    assert result.verdict == "inconclusive"
    by_name = {c["name"]: c for c in result.observables}
    # final_state now exceeds tolerance but inside its measured uncertainty.
    assert by_name["final_state"]["difference"] > by_name["final_state"]["tolerance"]
    assert by_name["final_state"]["difference"] <= \
        by_name["final_state"]["tolerance"] + by_name["final_state"]["numerical_uncertainty"]
    assert by_name["final_state"]["classification"] == "inconclusive"


def test_bad_config_and_case_mismatch_are_refused(execution_report):
    with pytest.raises(VerificationError):
        VerificationConfig(tight_rtol=1e-6, coarse_rtol=1e-8)
    with pytest.raises(VerificationError):
        verify_execution(dataclasses.replace(execution_report, case_id="other-case", digest=""))
    with pytest.raises(VerificationError):
        verify_execution(execution_report, config=VerificationConfig(rk4_step_tu=0.0))


def test_replay_is_offline_deterministic_and_digest_checked(execution_report, tmp_path):
    src = tmp_path / "src"
    write_execution_report(execution_report, src)
    one, two = tmp_path / "one", tmp_path / "two"
    first = replay_verification(src / "execution.json", one)
    second = replay_verification(src, two)  # directory form
    assert first == second
    assert (one / "verification.json").read_bytes() == (two / "verification.json").read_bytes()
    assert first.verdict == "passed"
    loaded = wb.load_verification_report(one)
    assert loaded.digest == first.digest
    assert wb.view_verification_report(loaded)["passed"] is True
    assert wb.verify_cislunar(src, tmp_path / "wb").digest == first.digest
    # A file whose digest no longer matches its content is refused, not graded.
    broken = dict(json.loads((src / "execution.json").read_text(encoding="utf-8")))
    broken["propagation"] = dict(broken["propagation"], jacobi_constant=2.5)
    broken_path = tmp_path / "broken.json"
    broken_path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(VerificationError):
        replay_verification(broken_path)
    with pytest.raises(VerificationError):
        VerificationReport.from_dict(
            dict(first.to_dict(), verdict="passed", digest="0" * 64))


def test_written_verification_report_round_trips(tmp_path, verified):
    path = write_verification_report(verified, tmp_path)
    assert path.name == "verification.json"
    assert VerificationReport.from_dict(
        json.loads(path.read_text(encoding="utf-8"))) == verified


def test_cli_verify_parity_and_exit_codes(execution_report, tmp_path):
    src = tmp_path / "src"
    write_execution_report(execution_report, src)
    out = tmp_path / "cli"
    proc = subprocess.run(
        [sys.executable, "-m", "orbitopt", "cislunar", "verify", "-o", str(out),
         "--execution", str(src), "--json"],
        cwd=ROOT, capture_output=True, text=True, check=True)
    assert json.loads(proc.stdout) == wb.verify_cislunar(src).to_dict()
    wb.verify_cislunar(src, tmp_path / "wb")
    assert (out / "verification.json").read_bytes() == \
        (tmp_path / "wb" / "verification.json").read_bytes()
    # Failed verdict exits 1 (tampered, resealed report).
    tampered_prop = dict(execution_report.propagation)
    tampered_prop["final_state"] = [v + 2e-6 for v in tampered_prop["final_state"]]
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(
        dataclasses.replace(execution_report, propagation=tampered_prop, digest="").to_dict()),
        encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "orbitopt", "cislunar", "verify", "-o", str(tmp_path / "bad"),
         "--execution", str(tampered_path)],
        cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 1
    assert "verdict failed" in proc.stdout
    # Missing execution file is a refusal (exit 2), not a verdict.
    proc = subprocess.run(
        [sys.executable, "-m", "orbitopt", "cislunar", "verify", "-o", str(tmp_path / "none"),
         "--execution", str(tmp_path / "nope.json")],
        cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 2
