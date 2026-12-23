"""R02-08 (task #623): cross-distribution calibration acceptance gate.

Pins the frozen definition resolved from the task's TBDs: a
cross-distribution differs from the reference along a declared shift
axis, every required axis must be covered, and the single frozen
metric is ECE <= 0.05 with at least 50 pairs per distribution. The
committed bench report is regenerated and compared, and the
overconfident negative control must fail per distribution.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orbitopt.flightlab.recovery.cross_distribution import (  # noqa: E402
    ECE_THRESHOLD,
    MIN_N_PER_DISTRIBUTION,
    REQUIRED_SHIFT_AXES,
    DistributionSpec,
    distribution_spec,
    evaluate_cross_distribution_gate,
    frozen_protocol,
    gate_passed,
)

REPO = Path(__file__).resolve().parents[1]
REPORT = REPO / "benchmarks" / "results" / "r02-08-cross-distribution" / "report.json"


def _specs() -> dict[str, DistributionSpec]:
    return {
        "ref": DistributionSpec("ref", "gaussian", "none", (("mean", 0.0), ("sd", 1.0))),
        "mean": DistributionSpec("mean", "gaussian", "mean", (("mean", 0.4), ("sd", 1.0))),
        "variance": DistributionSpec("variance", "gaussian", "variance",
                                     (("mean", 0.0), ("sd", 1.6))),
        "tail": DistributionSpec("tail", "gaussian-mixture", "tail",
                                 (("mean", 0.0), ("sd", 1.0), ("tail_sd", 3.0))),
        "correlation": DistributionSpec("correlation", "bivariate-gaussian",
                                        "correlation", (("rho", 0.7),)),
    }


def _pairs(pred: float, landed: int, n: int) -> list[tuple[float, float]]:
    return [(pred, float(landed))] * n


def _calibrated_pairs() -> dict[str, list[tuple[float, float]]]:
    # Predictions match outcomes in aggregate within each bin: ECE 0.
    return {name: _pairs(0.5, 1, 25) + _pairs(0.5, 0, 25) for name in _specs()}


def test_frozen_metric_threshold_and_axes():
    assert ECE_THRESHOLD == 0.05
    assert MIN_N_PER_DISTRIBUTION == 50
    assert REQUIRED_SHIFT_AXES == ("mean", "variance", "tail", "correlation")
    protocol = frozen_protocol()
    assert protocol["frozen"] is True and protocol["metric"] == "ece"
    assert protocol["ece_threshold"] == 0.05
    assert protocol["digest"] == "sha256:" + hashlib.sha256(
        json.dumps({k: v for k, v in protocol.items() if k != "digest"},
                   sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]


def test_calibrated_suite_passes_and_records_every_distribution():
    report = evaluate_cross_distribution_gate(_calibrated_pairs(), _specs(), "ref")
    assert report["pass"] and gate_passed(report)
    assert report["required_shift_axes_missing"] == []
    by_name = {r["name"]: r for r in report["per_distribution"]}
    assert set(by_name) == set(_specs())
    assert by_name["ref"]["kind"] == "in_distribution"
    assert by_name["ref"]["gate_applies"] is False and by_name["ref"]["pass"] is None
    for name, row in by_name.items():
        if name != "ref":
            assert row["pass"] is True and row["ece"] == pytest.approx(0.0)


def test_overconfident_cross_distribution_fails_but_reference_is_not_graded():
    pairs = _calibrated_pairs()
    pairs["mean"] = _pairs(0.9, 1, 5) + _pairs(0.9, 0, 45)  # observed 0.1 vs pred 0.9
    report = evaluate_cross_distribution_gate(pairs, _specs(), "ref")
    assert not report["pass"]
    by_name = {r["name"]: r for r in report["per_distribution"]}
    assert by_name["mean"]["pass"] is False
    assert by_name["mean"]["ece"] == pytest.approx(0.8)
    assert any("mean" in f for f in report["failures"])
    assert by_name["variance"]["pass"] is True  # other distributions still recorded


def test_insufficient_data_fails_rather_than_passing_by_default():
    pairs = _calibrated_pairs()
    pairs["tail"] = _pairs(0.5, 1, 10) + _pairs(0.5, 0, 10)
    report = evaluate_cross_distribution_gate(pairs, _specs(), "ref")
    by_name = {r["name"]: r for r in report["per_distribution"]}
    assert by_name["tail"]["pass"] is False
    assert any("below minimum" in reason for reason in by_name["tail"]["reasons"])
    assert not report["pass"]


def test_missing_required_axis_fails_the_suite():
    specs, pairs = _specs(), _calibrated_pairs()
    del specs["correlation"], pairs["correlation"]
    report = evaluate_cross_distribution_gate(pairs, specs, "ref")
    assert not report["pass"]
    assert report["required_shift_axes_missing"] == ["correlation"]


def test_undeclared_or_contradictory_shift_is_rejected():
    specs, pairs = _specs(), _calibrated_pairs()
    specs["mean"] = DistributionSpec("mean", "gaussian", "none",
                                     (("mean", 0.4), ("sd", 1.0)))
    with pytest.raises(ValueError, match="declares shift_axis 'none'"):
        evaluate_cross_distribution_gate(pairs, specs, "ref")
    specs["mean"] = DistributionSpec("mean", "gaussian", "mean",
                                     (("mean", 0.0), ("sd", 1.0)))
    with pytest.raises(ValueError, match="same family/parameters"):
        evaluate_cross_distribution_gate(pairs, specs, "ref")
    with pytest.raises(ValueError, match="shift_axis"):
        distribution_spec("x", "gaussian", "seasonal")


def test_mapping_specs_are_parsed_and_mismatched_names_rejected():
    specs = {name: {"name": name, "family": s.family, "shift_axis": s.shift_axis,
                    "parameters": dict(s.parameters)} for name, s in _specs().items()}
    assert evaluate_cross_distribution_gate(_calibrated_pairs(), specs, "ref")["pass"]
    with pytest.raises(ValueError, match="must name the same"):
        evaluate_cross_distribution_gate({"ref": _pairs(0.5, 1, 50)}, specs, "ref")


def test_empty_distribution_fails_and_malformed_pairs_raise():
    pairs = _calibrated_pairs()
    pairs["variance"] = []
    report = evaluate_cross_distribution_gate(pairs, _specs(), "ref")
    by_name = {r["name"]: r for r in report["per_distribution"]}
    assert by_name["variance"]["pass"] is False and by_name["variance"]["ece"] is None
    pairs["variance"] = [(1.5, 1.0)] * 60
    with pytest.raises(ValueError, match="outside"):
        evaluate_cross_distribution_gate(pairs, _specs(), "ref")


def _load_bench():
    path = REPO / "benchmarks" / "bench_r02_08_cross_distribution_calibration.py"
    spec = importlib.util.spec_from_file_location("bench_r02_08", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _same_up_to_rounding(a, b) -> bool:
    """Equal, except that floats may differ in their last digits between CPU architectures."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_up_to_rounding(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same_up_to_rounding, a, b))
    if type(a) is float and type(b) is float:
        return a == pytest.approx(b, rel=1e-12, abs=0.0)
    return type(a) is type(b) and a == b


def test_committed_report_regenerates_and_negative_control_fails(tmp_path):
    assert REPORT.is_file(), "run benchmarks/bench_r02_08_cross_distribution_calibration.py first"
    committed = json.loads(REPORT.read_text(encoding="utf-8"))
    fresh = _load_bench().run(tmp_path / "report.json")
    regenerated = json.loads(json.dumps(fresh["evaluations"]))
    assert _same_up_to_rounding(regenerated, committed["evaluations"])
    assert fresh["protocol"] == committed["protocol"]
    assert committed["evaluations"]["calibrated"]["pass"] is True
    over = committed["evaluations"]["overconfident"]
    assert over["pass"] is False
    assert all(r["pass"] is False for r in over["per_distribution"]
               if r["gate_applies"])
    for row in committed["evaluations"]["calibrated"]["per_distribution"]:
        if row["gate_applies"]:
            assert row["pass"] is True and row["ece"] <= ECE_THRESHOLD


def test_direct_distribution_spec_validates_and_canonicalizes_parameters():
    import orbitopt.flightlab.recovery as recovery

    with pytest.raises(ValueError, match="shift_axis"):
        DistributionSpec("bad", "gaussian", "bogus", (("mean", 1.0),))
    with pytest.raises(ValueError, match="finite"):
        DistributionSpec("bad", "gaussian", "mean", (("mean", float("nan")),))
    with pytest.raises(ValueError, match="duplicate"):
        DistributionSpec("bad", "gaussian", "mean", (("mean", 0.0), ("mean", 1.0)))

    # Unsorted parameters identical to reference must not slip past the duplicate guard.
    specs, pairs = _specs(), _calibrated_pairs()
    specs["mean"] = DistributionSpec("mean", "gaussian", "mean", (("sd", 1.0), ("mean", 0.0)))
    with pytest.raises(ValueError, match="same family/parameters"):
        evaluate_cross_distribution_gate(pairs, specs, "ref")

    # Dict key must match spec.name.
    specs = _specs()
    specs["mean"] = DistributionSpec("other", "gaussian", "mean", (("mean", 0.4), ("sd", 1.0)))
    with pytest.raises(ValueError, match="does not match spec.name"):
        evaluate_cross_distribution_gate(pairs, specs, "ref")

    # Package __all__ exports the cross-distribution public API.
    for sym in ("DistributionSpec", "evaluate_cross_distribution_gate", "frozen_protocol", "gate_passed"):
        assert sym in recovery.__all__
