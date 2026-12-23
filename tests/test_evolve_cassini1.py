"""The Cassini1 scorer against ESA's published solutions, and the independent check against broken trajectories."""
from __future__ import annotations

import random
import sys
from dataclasses import replace

import pytest

from orbitopt.evolve.problem import Reason
from orbitopt.evolve.problems import cassini1
from orbitopt.evolve.sandbox import run_candidate

# https://act.esa.int/projects/gtop/cassini1/: objective in km/s and decision vector, as printed there.
STICKEL_2006 = (-789.8117, 158.302027105278, 449.385873819743, 54.7489684339665, 1024.36205846918, 4552.30796805542)
PINNA_IZZO_2005 = (-790.08992, 158.55349, 449.38586, 54.76621, 1024.01505, 4552.70303)
ADDIS_2005 = (-789.936, 160.99, 449.386, 53.1756, 1042.15, 4577.26)

# A Jupiter pericentre far inside ESA's limit and three allowed ones.
LOW_AT_JUPITER = (-789.8117, 158.302027105278, 449.385873819743, 54.7489684339665, 1200.0, 4552.30796805542)


def random_vectors(count: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.uniform(low, high) for low, high in zip(*cassini1.BOUNDS)] for _ in range(count)]


@pytest.mark.parametrize("x, published_km_s, tolerance_m_s", [
    # Four decimals in km/s leave +-0.05 m/s. That is all the room the two best solutions need.
    (STICKEL_2006, 4.9307, 0.05),
    (PINNA_IZZO_2005, 4.9340, 0.05),
    # The launch date has three decimals here, and half a unit of the last one moves the score by 0.13 m/s.
    (ADDIS_2005, 5.0088, 0.05 + 0.13),
])
def test_reproduces_esa_published_values_without_violation(x, published_km_s, tolerance_m_s):
    result = cassini1.evaluate(x)
    assert result.total_dv_m_s == pytest.approx(1000.0 * published_km_s, abs=tolerance_m_s)
    assert result.gtop_objective_m_s == result.total_dv_m_s
    assert result.feasible and result.flyby_radius_violation_km == (0.0, 0.0, 0.0, 0.0)


@pytest.mark.parametrize("x, objective", [
    ((-377.098, 304.461, 394.222, 378.707, 1583.838, 5611.625), 598403.416036275),
    ((-970.995, 202.28, 449.042, 270.121, 1841.441, 1566.03), 201363.99591899206),
    ((-530.931, 121.232, 301.192, 242.358, 420.983, 2083.649), 114371.2608961899),
    ((-720.518, 369.048, 383.318, 89.054, 1675.435, 1693.837), 222283.1560061983),
    ((-382.547, 76.879, 100.657, 352.42, 735.13, 2077.406), 213973.1611243648),
    ((-17.579, 352.791, 207.043, 385.747, 1262.758, 4389.152), 277453.7080528709),
])
def test_scores_are_those_of_the_scorer_before_it_covered_other_problems(x, objective):
    assert cassini1.score(x).objective == pytest.approx(objective, rel=1e-8)


def test_breakdown_adds_up():
    result = cassini1.evaluate(STICKEL_2006)
    assert result.total_dv_m_s == pytest.approx(
        result.launch_dv_m_s + sum(result.flyby_dv_m_s) + result.insertion_dv_m_s, rel=1e-15)
    # The published trajectory burns at launch, at both Venus flybys and at Saturn; Earth and Jupiter are free.
    assert min(result.launch_dv_m_s, *result.flyby_dv_m_s[:2], result.insertion_dv_m_s) > 400.0
    assert max(result.flyby_dv_m_s[2:]) < 0.1


@pytest.mark.parametrize("days", [1e-3, 0.1, 5.0])
def test_moving_away_from_the_best_known_solution_costs_more(days):
    best = cassini1.evaluate(STICKEL_2006).gtop_objective_m_s
    rng = random.Random(0)
    for _ in range(100):
        nearby = [value + rng.gauss(0.0, days) for value in STICKEL_2006]
        assert cassini1.evaluate(nearby).gtop_objective_m_s > best


def test_low_flyby_is_reported_and_kept_out_of_the_delta_v():
    result = cassini1.evaluate(LOW_AT_JUPITER)
    radius = result.flyby_radius_km[3]
    assert radius < 671492.0
    assert not result.feasible
    assert result.flyby_radius_violation_km[3] == pytest.approx(671492.0 - radius)
    burns = result.launch_dv_m_s + sum(result.flyby_dv_m_s) + result.insertion_dv_m_s
    assert result.total_dv_m_s == pytest.approx(burns, rel=1e-15)
    # ESA's rates: 0.01 km/s per km at Venus and Earth, 0.001 at Jupiter.
    penalty = 10.0 * sum(result.flyby_radius_violation_km[:3]) + result.flyby_radius_violation_km[3]
    assert result.gtop_objective_m_s == pytest.approx(result.total_dv_m_s + penalty)


@pytest.mark.parametrize("x", [
    STICKEL_2006[:5],
    (*STICKEL_2006, 1.0),
    (float("nan"), *STICKEL_2006[1:]),
    (0.001, *STICKEL_2006[1:]),
    (*STICKEL_2006[:5], 999.0),
])
def test_rejects_vectors_the_problem_does_not_define(x):
    with pytest.raises(ValueError):
        cassini1.evaluate(x)


def test_every_corner_of_the_box_gets_a_finite_score():
    lower, upper = cassini1.BOUNDS
    for mask in range(64):
        x = [upper[i] if mask >> i & 1 else lower[i] for i in range(6)]
        assert 4000.0 < cassini1.evaluate(x).gtop_objective_m_s < float("inf")


# Newton's method cycled on a flyby of these. In the first two, Venus to Venus takes one Venus year, so the
# spacecraft leaves Venus far slower than it arrived.
NEWTON_CYCLED = [
    (-79.48835832207067, 393.62430464426114, 224.62293786874767, 146.41999570883922, 1440.520213720697,
     1211.2919203110032),
    (-933.86630804824, 202.87904312922947, 224.5937447260534, 276.72290785885536, 732.2672770174456,
     5146.040703125013),
    # Found by a search, with a Venus to Venus leg of half a Venus year.
    (-496.19302190595454, 299.21553040575037, 113.11790216829147, 266.3127679895369, 968.2540778814318,
     5792.2735563854385),
]


@pytest.fixture
def check():
    pytest.importorskip("scipy")
    from orbitopt.evolve.problems.cassini1_check import check
    return check


@pytest.mark.parametrize("x", [STICKEL_2006, PINNA_IZZO_2005, ADDIS_2005, LOW_AT_JUPITER, *NEWTON_CYCLED,
                               *random_vectors(20, seed=3)])
def test_independent_check_agrees_with_the_scorer(check, x):
    assert check(x, cassini1.evaluate(x)).failures == ()


@pytest.mark.parametrize("index", range(5))
@pytest.mark.parametrize("field", ["departure_velocity", "arrival_velocity"])
def test_check_catches_a_leg_off_by_one_metre_per_second(check, index, field):
    result = cassini1.evaluate(STICKEL_2006)
    velocity = getattr(result.legs[index], field)
    bad_leg = replace(result.legs[index], **{field: (velocity[0] + 1e-3, *velocity[1:])})
    legs = (*result.legs[:index], bad_leg, *result.legs[index + 1:])
    report = check(STICKEL_2006, replace(result, legs=legs))
    assert not report.passed
    assert any(failure.startswith(f"leg {index + 1} ") for failure in report.failures)


def test_check_catches_a_leg_flown_for_the_wrong_time(check):
    later = (*STICKEL_2006[:5], STICKEL_2006[5] + 0.01)
    report = check(later, cassini1.evaluate(STICKEL_2006))
    assert any(failure.startswith("leg 5 ") for failure in report.failures)


@pytest.mark.parametrize("changes, blamed", [
    ({"launch_dv_m_s": 0.0}, "launch"),
    ({"insertion_dv_m_s": 400.0}, "insertion"),
    ({"flyby_dv_m_s": (0.0, 0.0, 0.0, 0.0)}, "flyby 1"),
    ({"flyby_radius_km": (7000.0, 8881.507806, 6778.103978, 833991.014647)}, "flyby 1"),
])
def test_check_catches_a_misstated_event(check, changes, blamed):
    report = check(STICKEL_2006, replace(cassini1.evaluate(STICKEL_2006), **changes))
    assert any(failure.startswith(blamed) for failure in report.failures)


def test_score_grades_a_low_flyby_instead_of_hiding_it():
    good, low = cassini1.score(STICKEL_2006), cassini1.score(LOW_AT_JUPITER)
    assert good.valid and good.objective == pytest.approx(4930.7, abs=0.05)
    assert not low.valid
    result = cassini1.evaluate(LOW_AT_JUPITER)
    assert low.objective == result.gtop_objective_m_s > result.total_dv_m_s
    assert low.violations["flyby_4_jupiter_radius_m"] == pytest.approx(1000.0 * result.flyby_radius_violation_km[3])


RANDOM_SEARCH = """
import random

def solve(problem):
    rng = random.Random(1)
    best, best_x = float("inf"), None
    for _ in range(problem.budget):
        x = [rng.uniform(lo, hi) for lo, hi in zip(problem.lower, problem.upper)]
        objective = problem.evaluate(x)["objective"]
        if objective < best:
            best, best_x = objective, x
    return best_x
"""


@pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="no sandbox on this platform")
def test_a_sandboxed_program_is_scored_on_cassini1():
    result = run_candidate(RANDOM_SEARCH, cassini1.problem(budget=300))
    assert result.reason is Reason.SCORED, result.detail
    assert result.evaluations == 300
    assert result.score == cassini1.score(result.x)
    rng = random.Random(1)
    lower, upper = cassini1.BOUNDS
    scores = [cassini1.score([rng.uniform(lo, hi) for lo, hi in zip(lower, upper)]) for _ in range(300)]
    assert result.score.objective == min(score.objective for score in scores)
