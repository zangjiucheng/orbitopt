"""E14C-02 semantic equivalence: a wrong problem with the owner's numbers must not pass.

v3's numeric coverage check accepted ``x <= 10, y <= 20`` compiled as ``x <= 20, y <= 10``
because it only asked whether each stated number reappeared somewhere. These tests pin the
three-layer answer — binding-aware gate, ``revision_diff`` structure, probe equivalence —
over the adversarial benchmark in ``benchmarks/e14c02_adversarial.py`` (false pass = 0 per
class, reported with n and CI in ``benchmarks/results/e14c-02/adversarial.json``) and the
false-rejection half: unmutated correct models must stay covered and self-equivalent.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from orbitopt.agent.compiler.authorization import (extract_statements, split_prompt,
                                                   uncovered_statements)
from orbitopt.agent.equivalence import opaque_tools, semantically_equivalent
from orbitopt.optimization import OptimizationProblem, parse_problem

REPO = Path(__file__).resolve().parents[1]
CLASSES = ("variable_swap", "direction_flip", "unit_error", "objective_swap", "constraint_to_explanation")


def _rounded(value):
    """``value`` with every float at 12 significant digits: SciPy releases differ in the last bit of beta.ppf."""
    if isinstance(value, float):
        return float(f"{value:.12g}")
    if isinstance(value, dict):
        return {k: _rounded(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_rounded(v) for v in value]
    return value


def _load_bench():
    spec = importlib.util.spec_from_file_location("e14c02_adversarial", REPO / "benchmarks" / "e14c02_adversarial.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def bench():
    return _load_bench()


@pytest.fixture(scope="module")
def report(bench):
    return bench.run_all()


def _problem(variables, objective="x", constraints=(), objectives=None):
    from orbitopt.optimization import Constraint, Objective, Variable
    return OptimizationProblem(
        id="p", title="",
        variables=tuple(Variable(name, unit=unit, lower=lower, upper=upper) for name, unit, lower, upper in variables),
        objectives=objectives or (Objective("f", objective, unit=""),),
        constraints=tuple(Constraint(name, expr, sense, rhs, unit) for name, expr, sense, rhs, unit in constraints))


class TestBindingAwareCoverage:
    def test_the_v3_gap_swapped_binding_is_uncovered(self):
        stated = extract_statements("x <= 10 and y <= 20")
        assert [(s.direction, s.value, s.variable) for s in stated] == [("<=", 10.0, "x"), ("<=", 20.0, "y")]
        swapped = _problem([("x", "", 0.0, 20.0), ("y", "", 0.0, 10.0)], "x")
        assert [s.text for s in uncovered_statements(stated, swapped)] == ["<= 10", "<= 20"]

    def test_the_correct_binding_is_covered(self):
        stated = extract_statements("x <= 10 and y <= 20")
        assert uncovered_statements(stated, _problem([("x", "", 0.0, 10.0), ("y", "", 0.0, 20.0)], "x")) == []

    def test_binding_works_in_chinese(self):
        stated = extract_statements("x 不超过 10，y 不超过 20")
        assert [(s.direction, s.value, s.variable) for s in stated] == [("<=", 10.0, "x"), ("<=", 20.0, "y")]
        assert uncovered_statements(stated, _problem([("x", "", 0.0, 20.0), ("y", "", 0.0, 10.0)], "x"))

    def test_an_unnamed_statement_still_falls_back_to_number_presence(self):
        # nothing names the quantity, so a rename cannot false-reject: every number is present.
        stated = extract_statements("at most 10 and at most 20")
        assert all(s.variable is None for s in stated)
        assert uncovered_statements(stated, _problem([("a", "", 0.0, 20.0), ("b", "", 0.0, 10.0)], "a")) == []

    def test_a_renamed_variable_falls_back_instead_of_false_rejecting(self):
        stated = extract_statements("x <= 10 and y <= 20")
        renamed = _problem([("a", "", 0.0, 20.0), ("b", "", 0.0, 10.0)], "a")
        assert uncovered_statements(stated, renamed) == []

    def test_a_constraint_number_cannot_cover_a_variable_bound_of_the_same_name_pool(self):
        # the covering number must be bound to x: a same-direction 10 hiding in a y-constraint is not coverage.
        stated = extract_statements("x <= 10")
        wrong = _problem([("x", "", 0.0, 9.0), ("y", "", 0.0, 5.0)], "x",
                         [("yc", "y", "<=", 10.0, "")])
        assert [s.text for s in uncovered_statements(stated, wrong)] == ["<= 10"]
        right = _problem([("x", "", 0.0, 10.0), ("y", "", 0.0, 5.0)], "x")
        assert uncovered_statements(stated, right) == []


class TestDetectionStack:
    @pytest.mark.parametrize("cls", CLASSES)
    def test_every_adversarial_class_is_detected(self, report, cls):
        cls_report = report["classes"][cls]
        assert cls_report["n"] >= 10, f"{cls}: too few samples to conclude anything"
        assert cls_report["misses"] == [], f"{cls}: false passes {cls_report['misses']}"
        assert cls_report["ci95_miss_rate"][1] < 0.35, f"{cls}: upper CI bound {cls_report['ci95_miss_rate'][1]:.3f}"

    def test_the_structural_layer_catches_every_swap(self, report):
        for case in report["cases"]:
            if case["class"] == "variable_swap":
                assert "changed_domain" in case["structural_diffs"], case["id"]

    def test_objective_and_dropped_constraint_cases_are_caught_structurally(self, report):
        for case in report["cases"]:
            if case["class"] in ("objective_swap", "constraint_to_explanation"):
                assert case["layers"]["structural"], case["id"]
                assert case["detected"], case["id"]


class TestFalseRejection:
    def test_unmutated_references_stay_covered_by_the_gate(self, report):
        assert report["false_reject"]["gate_false_rejects"] == []

    def test_unmutated_references_are_self_equivalent_under_the_probe(self, report):
        assert report["false_reject"]["probe_false_rejects"] == []

    def test_the_compiled_pipeline_rejects_a_swapped_reply(self):
        # an adversarial scripted reply (bounds swapped against the prompt) must not reach "compile".
        from orbitopt.agent.compiler import compile_problem
        from orbitopt.agent.providers import MockProvider
        prompt = ("minimize the total dv t; t = v1 + v2, where v1 must be at most 6 km/s and "
                  "v2 at most 3.5 km/s, both nonnegative")
        swapped = {"status": "compiled", "problem": {"title": "", "variables": [
            {"name": "v1", "kind": "continuous", "lower": 0.0, "upper": 3.5, "unit": "km/s", "source": "user"},
            {"name": "v2", "kind": "continuous", "lower": 0.0, "upper": 6.0, "unit": "km/s", "source": "user"}],
            "parameters": [], "objectives": [{"name": "cost", "expression": "v1 + v2", "sense": "minimize",
                                              "unit": "km/s", "source": "user"}], "constraints": []},
            "questions": [], "assumptions": [], "unsupported_reason": None, "authorized_changes": [],
            "tradeoff_quote": None}
        outcome = compile_problem(prompt, MockProvider([json.dumps(swapped)] * 6))  # keeps insisting after repair
        assert outcome.outcome == "compile_failed"
        assert any(getattr(e, "code", None) == "uncovered_statement" for e in outcome.errors)


class TestBenchmarkHonesty:
    def test_correct_synthetic_references_pass_every_layer_themselves(self, bench, report):
        # every synthetic adversarial case must be consistent: the unmutated reference passes all layers,
        # otherwise a "detection" could be an artifact of a broken case.
        for case in bench.synthetic_cases():
            ref = parse_problem(case["reference_ir"])
            owner = split_prompt(case["prompt"]).owner
            assert uncovered_statements(extract_statements(owner), ref, case["explanations"], []) == [], case["id"]
            assert semantically_equivalent(ref, ref, tools=opaque_tools(ref), samples=128, seed=1).equivalent, \
                case["id"]

    def test_report_json_is_committed_and_current(self, bench, report):
        path = REPO / "benchmarks" / "results" / "e14c-02" / "adversarial.json"
        committed = json.loads(path.read_text(encoding="utf-8"))
        assert _rounded(committed["classes"]) == _rounded(report["classes"])
        for cls in CLASSES:
            assert committed["classes"][cls]["misses"] == []
