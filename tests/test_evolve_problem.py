"""The gate between a candidate's JSON and the trusted scorer, and the shapes on either side of it."""
import dataclasses
import json
import math

import pytest

from orbitopt.evolve.problem import Problem, Reason, Rejection, Score, gate

PROBLEM = Problem("box", (0.0, -1.0), (10.0, 1.0), 5, lambda x: Score(sum(x)))


def test_gate_accepts_a_vector_on_and_inside_the_bounds():
    assert gate(PROBLEM, json.loads("[10, -1.0]")) == (10.0, -1.0)
    assert [type(v) for v in gate(PROBLEM, [3, 0])] == [float, float]


@pytest.mark.parametrize("text, reason", [
    ("null", Reason.NOT_A_VECTOR),
    ('{"x": [1, 0], "score": -1e99}', Reason.NOT_A_VECTOR),
    ('"10"', Reason.NOT_A_VECTOR),
    ("[]", Reason.WRONG_LENGTH),
    ("[1]", Reason.WRONG_LENGTH),
    ("[1, 0, 0]", Reason.WRONG_LENGTH),
    ("[true, 0]", Reason.NOT_A_NUMBER),
    ('["1", 0]', Reason.NOT_A_NUMBER),
    ("[null, 0]", Reason.NOT_A_NUMBER),
    ("[[1], 0]", Reason.NOT_A_NUMBER),
    ("[NaN, 0]", Reason.NON_FINITE),
    ("[Infinity, 0]", Reason.NON_FINITE),
    ("[1, -Infinity]", Reason.NON_FINITE),
    ("[1e999, 0]", Reason.NON_FINITE),
    ("[1" + "0" * 400 + ", 0]", Reason.NON_FINITE),
    ("[10.000000000000002, 0]", Reason.OUT_OF_BOUNDS),
    ("[1, -1.0000000000000002]", Reason.OUT_OF_BOUNDS),
    ("[1e308, 0]", Reason.OUT_OF_BOUNDS),
])
def test_gate_names_what_is_wrong(text, reason):
    with pytest.raises(Rejection) as caught:
        gate(PROBLEM, json.loads(text))
    assert caught.value.reason is reason


@pytest.mark.parametrize("changes", [
    {"id": ""}, {"lower": ()}, {"lower": (0.0,)}, {"lower": (0.0, 2.0)}, {"upper": (math.inf, 1.0)},
    {"lower": (math.nan, 0.0)}, {"budget": -1}, {"budget": 2.5}, {"budget": True},
])
def test_problem_refuses_a_malformed_definition(changes):
    with pytest.raises(ValueError):
        dataclasses.replace(PROBLEM, **changes)


@pytest.mark.parametrize("arguments", [
    {"objective": math.nan}, {"objective": None}, {"objective": 1.0, "reason": "why"},
    {"objective": 1.0, "violations": {"mass": 2.0}}, {"objective": 1.0, "valid": False},
    {"objective": 1.0, "valid": False, "reason": "r", "violations": {"mass": -1.0}},
    {"objective": 1.0, "valid": False, "reason": "r", "violations": {"mass": math.inf}},
])
def test_score_refuses_a_contradiction(arguments):
    with pytest.raises(ValueError):
        Score(**arguments)


def test_problem_is_frozen_and_knows_its_dimension():
    assert PROBLEM.dimension == 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        PROBLEM.budget = 10**9
