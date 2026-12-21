"""R02-07 (task #622): frozen-protocol surrogate generalization experiment.

The bench is experiment-only: its protocol is frozen in code (five cases at
most, one window fraction, one roster, one metric set) and failures are
recorded, not raised. These tests pin the cap, the regime construction and
the interpolation-vs-extrapolation aggregation; the committed report is
checked for shape, not for numbers, which are machine-dependent.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BENCH_PATH = REPO / "benchmarks" / "bench_r02_07_surrogate_generalization.py"
REPORT = REPO / "benchmarks" / "results" / "r02-07-surrogate-generalization" / "report.json"


def load_bench():
    spec = importlib.util.spec_from_file_location("bench_r02_07", BENCH_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = load_bench()


def _window(lower, upper):
    from orbitopt.science.surrogates.design import DesignWindow

    names = tuple(f"v{i}" for i in range(len(lower)))
    return DesignWindow(model_id="test", names=names, lower_si=tuple(lower),
                        upper_si=tuple(upper), unit=tuple("1" for _ in names),
                        integer=tuple(False for _ in names))


def test_protocol_is_capped_at_five_cases():
    assert len(bench.CASES) == bench.MAX_CASES == 5
    assert len({case[0] for case in bench.CASES}) == 5
    assert bench.select_cases(None) == bench.CASES
    assert [case[0] for case in bench.select_cases(("e15.poisson-unit-square",))] == ["e15.poisson-unit-square"]


def test_select_cases_refuses_non_frozen_cases():
    with pytest.raises(ValueError, match="not one of the frozen"):
        bench.select_cases(("e15.heat-1d-steady",))  # a real case, but not in the frozen five
    assert bench.select_cases(()) == bench.CASES  # no selection means the whole frozen set


def test_protocol_digest_is_stable_and_covers_sizes():
    assert bench.protocol_digest() == bench.protocol_digest()
    assert bench.protocol_digest().startswith("sha256:")
    changed = bench.frozen_protocol()
    changed["default_sizes"]["train_n"] = 999
    assert bench.protocol_digest(changed) != bench.protocol_digest()


def test_regimes_are_interpolation_then_extrapolation_inside_the_declared_box():
    train, declared = _window((1.0, 10.0), (3.0, 14.0)), _window((0.0, 8.0), (5.0, 20.0))
    regimes = bench.build_regimes(train, declared)
    assert regimes[0]["name"] == "train-window" and regimes[0]["kind"] == bench.INTERPOLATION
    assert regimes[1]["name"] == "full-box" and regimes[1]["kind"] == bench.EXTRAPOLATION
    assert len(regimes) == 2 + 2 * len(train.names)
    for regime in regimes[2:]:
        window = regime["window"]
        assert all(declared.lower_si[i] <= window.lower_si[i] < window.upper_si[i] <= declared.upper_si[i]
                   for i in range(window.dimension))
        assert regime["kind"] == bench.EXTRAPOLATION


def test_regimes_skip_a_shift_that_collapses_against_the_declared_box():
    # Training window already touches the declared box on every side.
    regimes = bench.build_regimes(_window((0.0,), (5.0,)), _window((0.0,), (5.0,)))
    assert [regime["name"] for regime in regimes] == ["train-window", "full-box"]


def _study(regimes, fit_failures=()):
    return {"model_id": "test", "fidelity": "f", "seed": 1, "fit_failures": list(fit_failures),
            "regimes": [{"name": name, "kind": kind,
                         "pooled": ({"rmse": rmse, "mae": mae} if rmse is not None else None),
                         "failures": [] if rmse is not None else [{"stage": "sample", "error": "boom"}]}
                        for name, kind, rmse, mae in regimes]}


def test_summarise_separates_interpolation_from_extrapolation_and_counts_failures():
    studies = [_study([("train-window", bench.INTERPOLATION, 1.0, 0.5),
                       ("full-box", bench.EXTRAPOLATION, 3.0, 1.5),
                       ("shift-x-high", bench.EXTRAPOLATION, None, None)])]
    summary = bench.summarise_case(studies)
    assert summary["interpolation_rmse_median"] == 1.0
    assert summary["extrapolation_rmse_median"] == 3.0
    assert summary["degradation_rmse_ratio"] == 3.0
    assert (summary["regimes_scored"], summary["regimes_failed"]) == (2, 1)


def test_collect_failures_surfaces_regime_and_fit_failures():
    studies = [_study([("train-window", bench.INTERPOLATION, None, None)],
                      fit_failures=[{"model": "m", "stage": "fit", "error": "nope"}])]
    failures = bench.collect_failures(
        studies, [{"model_id": "e15.fin-radiative", "stage": "measure_ladder", "error": "timeout"}])
    assert {failure["stage"] for failure in failures} == {"measure_ladder", "fit", "sample"}
    assert failures[0]["model_id"] == "e15.fin-radiative"
    assert failures[1]["model_id"] == "test" and failures[2]["regime"] == "train-window"


def test_report_renders_failed_ladder_entries_without_crashing():
    protocol = bench.frozen_protocol()
    document = {
        "format": bench.FORMAT,
        "frozen_protocol": protocol,
        "protocol_digest": bench.protocol_digest(protocol),
        "run": {"quick": True, "n_cases": 1, "sizes": {"train_n": 16, "test_n": 12, "seed_offsets": [0]},
                "cases": [list(bench.CASES[0])], "total_seconds": 1.0, "python": "3.12",
                "numpy": "2.0", "scipy": "1.15", "revision": "abc1234"},
        "ladder": [{"model_id": bench.CASES[0][0], "fidelity": bench.CASES[0][1],
                    "wall_s_per_eval": None, "expensive": None}],
        "studies": [],
        "summary": [],
        "failures": [{"model_id": bench.CASES[0][0], "seed": None, "regime": None,
                      "stage": "measure_ladder", "error": "boom"}],
    }
    md = bench.report(document)
    assert f"| `{bench.CASES[0][0]}` | `{bench.CASES[0][1]}` | n/a | n/a |" in md


def test_committed_report_matches_the_frozen_protocol():
    if not REPORT.exists():
        pytest.skip("regenerate with benchmarks/bench_r02_07_surrogate_generalization.py")
    document = json.loads(REPORT.read_text())
    assert document["format"] == bench.FORMAT
    assert document["protocol_digest"] == bench.protocol_digest()
    assert len(document["run"]["cases"]) <= bench.MAX_CASES
    for study in document["studies"]:
        kinds = {regime["kind"] for regime in study["regimes"]}
        assert bench.INTERPOLATION in kinds and bench.EXTRAPOLATION in kinds
        for regime in study["regimes"]:
            if regime["pooled"] is not None:
                assert regime["pooled"]["rmse"] >= 0.0
    # A failure is only acceptable on the record, never silently dropped.
    assert document["failures"] or all(regime["pooled"] is not None
                                       for study in document["studies"] for regime in study["regimes"])
