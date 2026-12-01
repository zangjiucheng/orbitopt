"""E15-09 Science workspace: the record reads verbatim, the replay reproduces it, surrogate and truth stay apart.

The committed record's simulator evaluations replay on any machine, but its
fitted numbers do not: a Gaussian process's marginal-likelihood fit lands a few
percent apart across BLAS and numpy builds. So the replay is held to a record
the bench measures here with the committed parameters, and to the committed
record's real evaluations. The four cases are replayed once; the widget test
drives the panel with the same local record.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("scipy")

from orbitopt.viz.optimize import science  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "docs" / "benchmarks" / "e15_03_surrogate_registry.json"
CASE_IDS = ("e15.heat-1d-steady", "e15.quadrature-sine", "e15.poisson-unit-square", "e15.surrogate-hohmann-dv")


@pytest.fixture(scope="module")
def report() -> dict:
    return science.load_record(RECORD)


@pytest.fixture(scope="module")
def records(report) -> tuple:
    return science.case_records(report)


@pytest.fixture(scope="module")
def local_record(report, tmp_path_factory) -> Path:
    """The committed record re-measured on this machine by the bench, with the committed parameters."""
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import bench_e15_03_surrogate_registry as bench

    run = report["run"]
    studies, _ = bench.run(tuple(run["cases"]), run["n"], run["folds"], run["seed"], run["window_fraction"],
                           run["test_fraction"])
    path = tmp_path_factory.mktemp("e15_03") / RECORD.name
    path.write_text(json.dumps({"format": report["format"], "run": run, "studies": studies}, indent=1,
                               sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def local_records(local_record) -> tuple:
    return science.case_records(science.load_record(local_record))


@pytest.fixture(scope="module")
def replayed(local_records) -> dict:
    return {record.model_id: science.replay(record) for record in local_records}


def test_record_lists_the_four_e1501_cases(records):
    assert [r.model_id for r in records] == list(CASE_IDS)
    for record in records:
        assert record.params.n == 40 and record.params.folds == 5
        assert record.params.window_fraction == 0.25 and record.params.test_fraction == 0.25
        assert record.digest.startswith("sha256:")


def _exact(value, raw_value):
    if raw_value is None:
        assert value is None
    else:
        assert value == pytest.approx(raw_value)


def test_scorecard_and_reference_are_the_record_verbatim(report, records):
    for study, record in zip(report["studies"], records):
        for raw, row in zip(study["models"], record.scorecard()):
            assert row.model == (raw.get("label") or raw.get("name"))
            assert row.failure == raw.get("failure")
            pooled = (raw.get("cross_validation") or {}).get("pooled") or {}
            _exact(row.cv_rmse, pooled.get("rmse"))
            _exact(row.cv_r2, pooled.get("r2"))
            _exact(row.test_r2, raw["test"].get("r2"))
            _exact(row.fit_seconds, raw.get("fit_seconds"))
        for raw, row in zip(study["models"], record.reference_rows()):
            comparison = raw.get("reference")
            if not comparison:
                assert row.reference is None
                continue
            assert row.surrogate_mean == pytest.approx(comparison["surrogate_mean"])
            assert row.simulator == pytest.approx(comparison["model_value"])
            assert row.reference == pytest.approx(comparison["reference_value"])
            assert row.difference == pytest.approx(comparison["surrogate_difference"])
            assert row.tolerance == pytest.approx(comparison["model_tolerance"])
            assert row.passed is comparison["surrogate_passed"]


@pytest.mark.parametrize("model_id", CASE_IDS)
def test_replay_reproduces_the_record(replayed, model_id):
    case = replayed[model_id]
    assert case.matches_record, case.mismatch_paths[:4]
    assert case.digest == case.record_digest  # replay and record hashed in the same comparable form


@pytest.mark.parametrize("model_id", CASE_IDS)
def test_replay_spends_the_committed_records_real_evaluations(records, replayed, model_id):
    committed = next(r for r in records if r.model_id == model_id).study["dataset"]
    case = replayed[model_id]
    assert [row.index for row in case.design] == committed["indices"]
    for stat in ("mean", "std", "min", "max"):
        assert case.y_stats[stat] == pytest.approx(committed[f"y_{stat}"], rel=1e-9)


def test_replay_design_is_real_evaluations_split_train_test(replayed):
    for case in replayed.values():
        assert len(case.design) == case.record.params.n
        assert case.train_count == 30 and case.test_count == 10
        assert sum(row.split == "train" for row in case.design) == case.train_count
        assert sum(row.split == "test" for row in case.design) == case.test_count
        assert all(math.isfinite(row.y) and len(row.x_si) == len(case.record.input_names)
                   for row in case.design)


def test_slice_separates_surrogate_from_truth(replayed):
    case = replayed["e15.surrogate-hohmann-dv"]
    sliced = science.slice_view(case, input_name="r2", model_index=2)
    assert sliced.input == "r2" and sliced.unit == "km" and sliced.si_scale == 1000.0
    assert len(sliced.rows) == 81
    assert sliced.rows[0].x_si < sliced.rows[-1].x_si
    assert sliced.model_label == "poly-ols(degree=2)"
    for row in sliced.rows:
        assert row.truth != row.mean or row.std is not None  # model output is a separate column, never the truth
        assert row.acq >= 0.0
    gp = science.slice_view(case, input_name="r2", model_index=0)
    assert all(row.std is not None and row.std > 0.0 for row in gp.rows)  # the gp claims uncertainty everywhere


def test_expected_improvement_reads_zero_without_uncertainty():
    assert science._expected_improvement(1.0, None, 2.0) == 0.0
    assert science._expected_improvement(1.0, 0.0, 2.0) == 0.0
    # at the incumbent, EI is exactly std / sqrt(2 pi)
    assert science._expected_improvement(2.0, 1.0, 2.0) == pytest.approx(1.0 / math.sqrt(2 * math.pi))


def test_widget_replays_its_case_and_shows_surrogate_apart_from_truth(local_record, local_records):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    import time

    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from orbitopt.viz.optimize.science_view import SciencePanel

    panel = SciencePanel(local_record)
    assert panel._thread is None  # a panel nobody has seen spends nothing
    assert panel.acq_chart.maximumHeight() < 60  # no slice yet: a one-line note, not a plot-sized void
    panel.show()  # showing it fires the first case's replay, like opening the tab does
    record = local_records[0]
    assert [panel.score_table.item(i, 0).text() for i in range(5)] == [r.model for r in record.scorecard()]
    assert panel.score_table.item(0, 1).text() == f"{record.scorecard()[0].cv_rmse:.4g}"
    assert panel.reference_table.rowCount() == 5
    deadline = time.monotonic() + 180
    while panel._replayed is None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.05)
    assert panel.badge._label.text() == "REPRODUCED RECORD"  # the replay compared itself against the record
    assert "record sha256:" in panel.digest_label.text() and "replay sha256:" in panel.digest_label.text()
    assert panel._replayed is not None and panel._replayed.matches_record
    panel.resize(1280, 1100)
    app.processEvents()
    image = panel.chart.grab().toImage()
    seen = {image.pixel(x, y) for x in range(0, image.width(), 7) for y in range(0, image.height(), 7)}
    assert image.width() > 100 and len(seen) > 8  # the chart painted more than one color
    panel.input_combo.setCurrentIndex(1 % panel.input_combo.count())
    app.processEvents()
    assert panel.acq_chart._slice.input == panel.input_combo.currentText()
    # a replay that differs: one line with both digests, the count and the first field; every value on hover
    import dataclasses

    differs = dataclasses.replace(panel._replayed, matches_record=False,
                                  mismatch_paths=("a.b: record 1, replay 2", "c: record 3, replay 4"))
    panel._on_replayed((panel.record, differs))
    line = panel.digest_label.text()
    assert "\n" not in line and "record sha256:" in line and "2 differences, first a.b" in line
    assert "a.b: record 1, replay 2" in panel.digest_label.toolTip()
    assert "c: record 3, replay 4" in panel.digest_label.toolTip()
    assert panel.badge._label.text() == "RECORD DIFFERS"
    panel.shutdown()
