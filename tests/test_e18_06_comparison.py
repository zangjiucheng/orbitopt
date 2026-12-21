"""E18-06: bounded robust design comparison.

Nominal (E18-03 enumeration winner) vs risk-aware (CVaR over a bounded,
seeded E15 scenario set) on the same grid; qualification only where the
independent E18-05 verification matches the candidate and passes, scoped to
the bounded grid/box (E16C closure, fail-closed).
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from orbitopt.cislunar import reference_case
from orbitopt.cislunar.comparison import (
    ComparisonConfig,
    ComparisonError,
    ComparisonReport,
    compare_candidates,
    qualify_arm,
    write_comparison_report,
)
from orbitopt.cislunar.execution import ExecutionConfig
from orbitopt.viz.workbench import cislunar as wb

ROOT = Path(__file__).resolve().parents[1]
COMMITTED = ROOT / "benchmarks" / "results" / "e18-06" / "comparison.json"

SMALL = dict(execution_config=ExecutionConfig(grid=(-0.001, 0.0, 0.001)),
             comparison_config=ComparisonConfig(seed=0, scenario_n=4))


@pytest.fixture(scope="module")
def report():
    return compare_candidates(**SMALL)


def test_nominal_arm_matches_e18_03_winner_and_risk_aware_is_cvar_argmin(report):
    nominal, risk = report.arms
    assert nominal["kind"] == "nominal" and risk["kind"] == "risk_aware"
    assert nominal["x"] == {"dvx": -0.001, "dvy": 0.001}  # E18-03 winner on this grid
    assert len(report.candidates) == 9
    feasible = [c for c in report.candidates if c["feasible_fraction"] == 1.0]
    assert feasible
    best = min(feasible, key=lambda c: (c["robust_score"], c["worst_case_objective"],
                                        c["mean_objective"], c["dvx_vu"], c["dvy_vu"]))
    assert risk["x"] == {"dvx": best["dvx_vu"], "dvy": best["dvy_vu"]}
    assert risk["score"]["robust_score"] == best["robust_score"] == best["cvar_objective"]
    assert risk["score"]["cvar_alpha"] == 0.9
    # Risk-aware is never worse than nominal on its own score.
    assert risk["score"]["robust_score"] <= nominal["score"]["robust_score"]
    assert report.comparison["same_candidate"] == (
        (risk["x"]["dvx"], risk["x"]["dvy"]) == (nominal["x"]["dvx"], nominal["x"]["dvy"]))
    assert len(report.scenarios) == 4
    for scenario in report.scenarios:
        assert -0.001 <= scenario["error_dvx_vu"] <= 0.001
        assert -0.001 <= scenario["error_dvy_vu"] <= 0.001


def test_qualification_requires_matching_passed_independent_verification(report):
    nominal, risk = report.arms
    for arm in (nominal, risk):
        assert arm["qualification"]["status"] == "qualified", arm["qualification"]
        assert arm["qualification"]["reasons"] == []
        assert arm["qualification"]["closure"]["e16c_02_fail_closed"] is True
        assert arm["qualification"]["closure"]["e16c_06_bounded_support"] is True
    assert [v["label"] for v in nominal["verifications"]] == ["nominal"]
    assert [v["label"] for v in risk["verifications"]] == ["nominal", "worst_case_scenario"]
    assert all(v["verdict"] == "passed" and v["digest"] for arm in report.arms
               for v in arm["verifications"])
    assert nominal["qualification"]["scope"] == "nominal_observables_only"
    assert risk["qualification"]["scope"] == "bounded_grid_and_perturbation_set_only"


def test_comparison_is_deterministic_and_round_trips(report, tmp_path):
    assert compare_candidates(**SMALL) == report
    path = write_comparison_report(report, tmp_path)
    assert path.name == "comparison.json"
    loaded = wb.load_comparison_report(tmp_path)
    assert loaded == report
    assert wb.view_comparison_report(loaded)["all_qualified"] is True
    with pytest.raises(ComparisonError):
        ComparisonReport.from_dict(dict(report.to_dict(), digest="0" * 64))


def test_qualify_arm_fails_closed_on_inconclusive_mismatch_and_missing(report):
    case = reference_case()
    nominal = report.arms[0]
    base = dict(kind="nominal", case=case, x=nominal["x"], score=nominal["score"],
                config=ComparisonConfig(), grid=(-0.001, 0.0, 0.001))
    # Inconclusive independent evidence never qualifies.
    inconclusive = [{"label": "nominal", "case_id": case.case_id, "digest": "d",
                     "verdict": "inconclusive", "observables": [{"passed": True}]}]
    assert qualify_arm(**base, verifications=inconclusive)["status"] == "not_qualified"
    # Evidence for another case never qualifies, even when passed.
    wrong_case = [dict(nominal["verifications"][0], case_id="other-case")]
    assert qualify_arm(**base, verifications=wrong_case)["status"] == "not_qualified"
    # No verification at all, and verification disabled, both fail closed.
    assert qualify_arm(**base, verifications=[])["status"] == "not_qualified"
    assert qualify_arm(**{**base, "config": ComparisonConfig(verify=False)},
                       verifications=nominal["verifications"])["status"] == "not_qualified"
    # A risk-aware arm missing its worst-case verification fails closed.
    risk = report.arms[1]
    assert qualify_arm(kind="risk_aware", case=case, x=risk["x"], score=risk["score"],
                       verifications=risk["verifications"][:1], config=ComparisonConfig(),
                       grid=(-0.001, 0.0, 0.001))["status"] == "not_qualified"


def test_bad_config_is_refused():
    with pytest.raises(ComparisonError):
        ComparisonConfig(scenario_n=1)
    with pytest.raises(ComparisonError):
        ComparisonConfig(perturbation_bounds=((0.0, 0.0), (-0.001, 0.001)))
    with pytest.raises(ComparisonError):
        ComparisonConfig(sampler="not-a-sampler")
    with pytest.raises(ComparisonError):
        ComparisonConfig(cvar_alpha=1.0)


def test_workbench_and_cli_parity(tmp_path):
    workbench = wb.compare_cislunar(ComparisonConfig(seed=0, scenario_n=4), tmp_path / "wb")
    cli_dir = tmp_path / "cli"
    proc = subprocess.run(
        [sys.executable, "-m", "orbitopt", "cislunar", "compare", "-o", str(cli_dir),
         "--scenario-n", "4", "--json"], cwd=ROOT, capture_output=True, text=True, check=True)
    assert json.loads(proc.stdout) == workbench.to_dict()
    assert (cli_dir / "comparison.json").read_bytes() == (tmp_path / "wb" / "comparison.json").read_bytes()
    assert proc.returncode == 0
    bad = subprocess.run([sys.executable, "-m", "orbitopt", "cislunar", "compare",
                          "-o", str(tmp_path / "bad"), "--scenario-n", "1"],
                         cwd=ROOT, capture_output=True, text=True)
    assert bad.returncode == 2


def test_committed_benchmark_artifact_is_digest_consistent():
    assert COMMITTED.is_file(), "run benchmarks/bench_e18_06_robust_comparison.py first"
    loaded = ComparisonReport.from_dict(json.loads(COMMITTED.read_text(encoding="utf-8")))
    assert loaded.case_id == reference_case().case_id
    assert loaded.digest == loaded.compute_digest()
    assert len(loaded.candidates) == 25 and len(loaded.scenarios) == 16
    assert all(a["qualification"]["status"] == "qualified" for a in loaded.arms)
