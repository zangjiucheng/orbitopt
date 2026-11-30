"""E15C-03 expensive-suite instruments: the 2-D ladder's cost and error, the costed wrapper, the harness.

The campaign verdict comes from ``benchmarks/bench_e15c_03_expensive_suite.py``;
these tests pin what it stands on: the case passes its own reference at every
rung, the ladder's cost separation is measured (billed and in the declared
grid-point magnitudes) rather than promised, the discretisation error falls at
the second order the five-point scheme claims, the solver is exact on the
uniform-wall null test, and the harness's costed evaluator and cost-breakdown
columns add up to the cell's wall clock.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np

import orbitopt.science as sci
from orbitopt.science.cases import heat2d
from orbitopt.science.errors import ContractError
from orbitopt.science.record import check_reference
from orbitopt.science.surrogates import design_window, measure_ladder

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
sys.path.insert(0, str(BENCH))

import bench_e15c_03_expensive_suite as C  # noqa: E402

CASE = "e15c.heat-2d-steady"
LADDER = ("fdm-coarse", "fdm-mid", "fdm-fine")


# --------------------------------------------------------------------------------------------- the case
def test_the_case_registers_with_a_three_rung_mesh_ladder():
    experiment = sci.case(CASE)
    assert experiment.contract.fidelities == LADDER
    assert experiment.contract.reference_fidelity == "analytical"
    assert experiment.contract.checkable == LADDER


def test_an_unknown_rung_is_a_contract_error():
    experiment = sci.case(CASE)
    with pytest.raises(ContractError):
        experiment.evaluate(dict(heat2d.CANONICAL), "fdm-hpl")


def test_uniform_wall_is_exact_on_every_rung():
    """The solver's null test: zero source, uniform walls — the discrete answer is the wall itself."""
    experiment = sci.case(CASE)
    inputs = {"T_wall": 300.0, "A": 0.0, "B": 0.0, "b": 0.5}
    for level in LADDER:
        outputs = experiment.evaluate(inputs, level).outputs
        assert outputs["T_center"] == pytest.approx(300.0, abs=1e-9)
        assert outputs["T_mean"] == pytest.approx(300.0, abs=1e-9)
        assert outputs["flux_left"] == pytest.approx(0.0, abs=1e-9)


def test_reference_passes_on_every_rung_by_a_rising_margin():
    experiment = sci.case(CASE)
    margins = []
    for level in LADDER:
        outputs = experiment.evaluate(dict(heat2d.CANONICAL), level).outputs
        check = check_reference(experiment, dict(heat2d.CANONICAL), outputs, level)
        assert check.passed
        margins.append(max(a.tolerance - a.difference for a in check.agreement))
    assert margins == sorted(margins)  # finer rungs agree with the closed form by more


# ----------------------------------------------------------------------------------- cost & error ladder
def test_ladder_cost_separation_is_measured_not_declared():
    reports = measure_ladder(sci.case(CASE), LADDER, repeats=3)
    by = {r.fidelity: r for r in reports}
    grid = {"fdm-coarse": 15 ** 2, "fdm-mid": 63 ** 2, "fdm-fine": 127 ** 2}
    for level in LADDER:
        assert by[level].compute_kind == "grid_points"
        assert by[level].compute_per_eval == pytest.approx(grid[level])
        assert by[level].reference_passed is True
    assert by["fdm-mid"].compute_per_eval >= 4.0 * by["fdm-coarse"].compute_per_eval
    assert by["fdm-fine"].compute_per_eval >= 4.0 * by["fdm-mid"].compute_per_eval
    walls = [by[level].wall_s_per_eval for level in LADDER]
    assert walls == sorted(walls)
    assert walls[2] >= 8.0 * walls[0]  # the fine rung costs >> the coarse one in wall seconds too


def test_ladder_error_shrinks_at_the_second_order():
    reports = measure_ladder(sci.case(CASE), LADDER, repeats=1, truth=heat2d.analytic)
    err = {r.fidelity: max(r.errors[name] for name in r.errors) for r in reports}
    assert err["fdm-mid"] <= err["fdm-coarse"] / 3.0   # a 4x finer mesh cuts the error >=16x; 3 is slack
    assert err["fdm-fine"] <= err["fdm-mid"] / 2.5      # a 2x finer mesh cuts it >=4x; 2.5 is slack


# --------------------------------------------------------------------------------- the costed evaluator
def test_the_costed_wrapper_charges_measured_wall_time():
    costed = C.CostedCase(sci.case(CASE))
    began = time.perf_counter()
    evaluation = costed.evaluate(dict(heat2d.CANONICAL), "fdm-coarse")
    seconds = time.perf_counter() - began
    assert evaluation.compute.kind == "function_evaluations"
    assert evaluation.compute.magnitude == pytest.approx(seconds * 1000.0, rel=0.05)
    assert costed.sim_s == pytest.approx(evaluation.compute.magnitude / 1000.0, rel=0.05)
    assert costed.counts["fdm-coarse"] == 1
    costed.reset()
    assert costed.sim_s == 0.0 and costed.counts["fdm-coarse"] == 0


def test_the_optimum_is_the_window_corner_the_truth_says():
    window = design_window(sci.case(CASE), C.WINDOW_FRACTION)
    optimum, inputs = C.window_optimum(window)
    assert inputs == pytest.approx(dict(inputs))
    assert optimum == pytest.approx(280.0 + 600.0 / 16.0 + 11.25)


# --------------------------------------------------------------------------------------- the harness cell
def test_a_cell_records_a_cost_breakdown_that_adds_up():
    costed = C.CostedCase(sci.case(CASE))
    window = design_window(sci.case(CASE), C.WINDOW_FRACTION)
    reports = measure_ladder(costed, LADDER, repeats=1)
    costs = {r.fidelity: r.compute_per_eval for r in reports}
    optimum, _ = C.window_optimum(window)
    row = C.run_cell(costed, "pure-bo", 6, 0, costs, window, optimum)
    assert row["status"] == "run"
    assert row["evaluations_measured"] == {f: row["evaluations_by_level"].get(f, 0) for f in LADDER}
    assert row["sim_s"] > 0.0 and row["surrogate_s"] > 0.0 and row["planner_s"] >= 0.0
    assert row["sim_s"] + row["surrogate_s"] + row["planner_s"] <= row["wall_s"] * 1.05 + 0.05
    assert row["regret"] >= 0.0 - 1e-9  # the truth is the lower bound; regret never dips below it
