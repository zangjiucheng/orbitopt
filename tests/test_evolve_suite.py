"""The gravity-assist suite: separate groups, scores that hold up, and best-known values that can be reproduced."""
from __future__ import annotations

import itertools
import json
import math
import random
import re
from dataclasses import replace
from pathlib import Path

import pytest

from orbitopt.evolve.problems import suite
from orbitopt.evolve.problems.cassini1 import CASSINI1
from orbitopt.evolve.problems.gravity_assist import AU_KM, planet_state

GROUPS = {"training": (suite.TRAINING, suite.training, suite.TRAINING_BEST_KNOWN_M_S),
          "held-out": (suite.HELD_OUT, suite.held_out, suite.HELD_OUT_BEST_KNOWN_M_S)}
MEMBERS = {member.id: member for member in (*suite.FIRST_TRAINING, *suite.SECOND_TRAINING, *suite.FIRST_HELD_OUT,
                                            *suite.HELD_OUT)}
BEST_KNOWN = suite.BEST_KNOWN_M_S


def results(name: str) -> dict:
    folder = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "evolve-suite"
    return json.loads((folder / name).read_text(encoding="utf-8"))


SOLUTIONS = {**results("references.json")["problems"], **results("references-2.json")["problems"]}


def random_vectors(member, count: int, seed: int) -> list[list[float]]:
    rng = random.Random(seed)
    return [[rng.uniform(low, high) for low, high in zip(*member.bounds)] for _ in range(count)]


@pytest.mark.parametrize("group", GROUPS)
def test_a_group_gives_problems_and_a_best_known_value_for_each(group):
    members, problems, best_known = GROUPS[group]
    made = problems(budget=123)
    assert [problem.id for problem in made] == [member.id for member in members] == list(best_known)
    assert all(problem.budget == 123 for problem in made)
    assert all((problem.lower, problem.upper) == member.bounds for problem, member in zip(made, members))
    assert all(value > 0.0 for value in best_known.values())


def test_training_and_held_out_share_no_sequence_and_no_launch_date():
    assert len(suite.TRAINING) == 14 and len(suite.HELD_OUT) == 8
    assert len({member.sequence for member in (*MEMBERS.values(), CASSINI1)}) == len(MEMBERS) + 1 == len(BEST_KNOWN) + 1
    groups = (*suite.FIRST_TRAINING, *suite.SECOND_TRAINING), suite.FIRST_HELD_OUT, suite.HELD_OUT, (CASSINI1,)
    for ours, theirs in itertools.combinations(groups, 2):
        for one, other in itertools.product(ours, theirs):
            assert one.launch_window[1] < other.launch_window[0] or other.launch_window[1] < one.launch_window[0]


def test_the_problems_are_the_ones_the_written_rule_accepts():
    from benchmarks import evolve_suite_draw

    chosen, verdicts = evolve_suite_draw.choose(SOLUTIONS, results("difficulty.json"))
    assert chosen == {"training": list(suite.TRAINING), "held-out-2": list(suite.HELD_OUT)}
    assert "unknown" not in verdicts.values()


def test_no_run_of_a_standard_optimizer_or_of_the_baseline_beats_a_reference():
    for name in ("baselines.json", "baselines-2.json"):
        for problem, by_method in results(name)["best_valid_m_s_by_seed_then_calls"].items():
            known = BEST_KNOWN.get(problem, 4930.7)
            values = [value for runs in by_method.values() for run in runs for value in run if value is not None]
            assert min(values) > known - 0.01  # the values are rounded
    assert max(quality for runs in results("difficulty.json").values() for quality in runs) <= 1.0


@pytest.mark.parametrize("member", MEMBERS.values(), ids=MEMBERS)
def test_every_vector_inside_the_bounds_gets_a_finite_score(member):
    corners = itertools.product(*zip(*member.bounds))
    for x in (*corners, *random_vectors(member, 500, seed=1)):
        score = member.score(x)
        assert 0.0 < score.objective < math.inf
        assert score.valid == (not any(score.violations.values()))


@pytest.mark.parametrize("member", MEMBERS.values(), ids=MEMBERS)
def test_no_vector_is_scored_outside_the_bounds(member):
    lower, upper = member.bounds
    for x in ([*lower[:-1], upper[-1] + 1.0], [lower[0] - 1.0, *lower[1:]], [math.nan, *lower[1:]], lower[1:]):
        with pytest.raises(ValueError):
            member.evaluate(x)


@pytest.fixture
def check():
    pytest.importorskip("scipy")
    from orbitopt.evolve.problems.gravity_assist_check import check
    return check


@pytest.mark.parametrize("member", MEMBERS.values(), ids=MEMBERS)
def test_independent_check_agrees_with_the_scorer(check, member):
    for x in random_vectors(member, 5, seed=2):
        assert check(member, x, member.evaluate(x)).failures == ()


@pytest.mark.parametrize("identifier", BEST_KNOWN)
def test_best_known_solution_reproduces_its_value_and_passes_the_check(check, identifier):
    member, x = MEMBERS[identifier], SOLUTIONS[identifier]["x"]
    score = member.score(x)
    assert score.valid
    # macOS and Linux agree to about 2e-10.
    assert score.objective == pytest.approx(BEST_KNOWN[identifier], rel=1e-8)
    assert check(member, x, member.evaluate(x)).failures == ()


@pytest.mark.parametrize("identifier", BEST_KNOWN)
def test_moving_away_from_a_best_known_solution_costs_more(identifier):
    member, x = MEMBERS[identifier], SOLUTIONS[identifier]["x"]
    rng = random.Random(0)
    for days in (0.1, 5.0):
        for _ in range(100):
            nearby = [min(max(value + rng.gauss(0.0, days), low), high)
                      for value, low, high in zip(x, *member.bounds)]
            assert member.score(nearby).objective > BEST_KNOWN[identifier]


@pytest.mark.parametrize("field", ["departure_velocity", "arrival_velocity"])
@pytest.mark.parametrize("member", [suite.TRAINING[-1], suite.HELD_OUT[-1]], ids=lambda member: member.id)
def test_check_catches_a_leg_off_by_one_metre_per_second(check, member, field):
    x = SOLUTIONS[member.id]["x"]
    result = member.evaluate(x)
    for index, leg in enumerate(result.legs):
        velocity = getattr(leg, field)
        bad_leg = replace(leg, **{field: (velocity[0] + 1e-3, *velocity[1:])})
        report = check(member, x, replace(result, legs=(*result.legs[:index], bad_leg, *result.legs[index + 1:])))
        assert any(failure.startswith(f"leg {index + 1} ") for failure in report.failures)


def test_check_uses_the_limits_and_arrival_orbit_it_is_given(check):
    member = suite.HELD_OUT[0]
    x = SOLUTIONS[member.id]["x"]
    result = member.evaluate(x)
    higher = replace(member, flyby_min_radius_km=tuple(radius + 1.0 for radius in result.flyby_radius_km))
    assert any("too low" in failure for failure in check(higher, x, result).failures)
    rounder = replace(member, arrival_eccentricity=0.5 * member.arrival_eccentricity)
    assert any(failure.startswith("insertion") for failure in check(rounder, x, result).failures)


@pytest.mark.parametrize("planet, mjd2000, position_au", [
    # ERFA's plan94 (Simon et al. 1994) turned to the ecliptic of date with ecm06. The problem's ephemeris is 12
    # hours late by definition, so these are for half a day after ``mjd2000``.
    ("mercury", 1000.0, (0.34960252174282097, 0.019383424112550725, -0.0305225225166541)),
    ("mercury", 12000.0, (0.3038156735124943, 0.13126286490492237, -0.017415010849501533)),
    ("mars", 1000.0, (-1.5540176443844802, 0.5980701376552526, 0.0507309556408555)),
    ("mars", 12000.0, (-1.59179775289564, 0.4855013731558395, 0.0493842593477348)),
])
def test_mercury_and_mars_are_where_a_modern_ephemeris_puts_them(planet, mjd2000, position_au):
    position, _ = planet_state(planet, mjd2000)
    miss_au = math.dist([value / AU_KM for value in position], position_au)
    assert miss_au < 1e-3 * math.hypot(*position_au)


@pytest.mark.parametrize("changes", [
    {"sequence": ("earth", "pluto")},
    {"sequence": CASSINI1.sequence[:-1]},
    {"leg_days": ((0.0, 400.0), *CASSINI1.leg_days[1:])},
    {"flyby_min_radius_km": CASSINI1.flyby_min_radius_km[:-1]},
    {"arrival_eccentricity": 1.0},
])
def test_a_definition_that_does_not_fit_together_is_refused(changes):
    with pytest.raises(ValueError):
        replace(CASSINI1, **changes)


def test_command_line_suite_starts_from_differential_evolution(tmp_path):
    from orbitopt.evolve.sandbox import run_candidate
    from orbitopt.evolve.suites import BASELINES, SUITES

    train, holdout = SUITES["gravity-assist"]()
    assert [problem.id for problem in train.problems] == [tour.id for tour in suite.TRAINING]
    assert [problem.id for problem in holdout.problems] == [tour.id for tour in suite.HELD_OUT]
    assert [problem.dimension for problem in train.must_finish] == [2, 3]
    source = BASELINES["gravity-assist"].read_text(encoding="utf-8")
    for problem in train.must_finish:
        result = run_candidate(source, problem, seed=5)
        assert result.score.valid and result.evaluations == problem.budget
    for budget in (1, 50, 2000):  # less than a population, about one, many
        problem = suite.training(budget)[0]
        result = run_candidate(source, problem, seed=5)
        assert result.reason.value == "scored", result.detail
        assert result.evaluations == budget


def test_no_prompt_names_a_problem_a_planet_a_date_or_a_reference(tmp_path):
    """The whole loop on the real suite, with a small budget and a model that answers from a list."""
    from orbitopt.agent.providers import MockProvider
    from orbitopt.evolve.loop import Caps, Settings, evolve
    from orbitopt.evolve.proposer import LLMProposer
    from orbitopt.evolve.suites import BASELINES, SUITES

    train, holdout = (group.with_budget_share(0.01) for group in SUITES["gravity-assist"]())
    source = BASELINES["gravity-assist"].read_text(encoding="utf-8")
    lowest = "def solve(problem):\n    problem.evaluate(problem.lower)\n    return problem.lower\n"
    provider = MockProvider([f"```python\n{program}```" for program in (source + "# 1\n", lowest, source + "# 2\n")])
    evolve(tmp_path / "run", train, holdout, LLMProposer(provider), source,
           Settings(Caps(3, 10**7, 10**5, 3, 10**6), runs=1, retests=0, fresh_share=0.5), workers=4)

    prompts = "\n".join(message.content for request in provider.requests for message in request.messages)
    assert len(provider.requests) == 3 and "from scratch" in prompts and "break a constraint" in prompts
    assert f"Problem {len(train.problems)} (" in prompts
    words = set(re.findall(r"[a-z]+", prompts.lower()))
    assert not words & {"mercury", "venus", "earth", "mars", "jupiter", "saturn", "planet", "launch", "holdout", "held",
                        *(member.id.rpartition("-")[2] for member in MEMBERS.values())}
    numbers = set(re.findall(r"\d+(?:\.\d+)?", prompts))
    for member in MEMBERS.values():
        assert member.id not in prompts
        secrets = (*member.launch_window, member.arrival_pericentre_km, round(BEST_KNOWN[member.id]))
        assert not numbers & {text for value in secrets if value >= 1000 for text in (f"{value:.0f}", f"{value:.1f}")}
