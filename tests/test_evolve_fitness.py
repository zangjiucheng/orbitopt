"""What a program's fitness rewards, which programs survive, and what counts as a usable model reply."""
import math
import random
import sys

import pytest

from orbitopt.evolve.database import Outcome, Program
from orbitopt.evolve.fitness import Grade, Run, Suite, grade, quality
from orbitopt.evolve.islands import Islands
from orbitopt.evolve.problem import Problem, Score
from orbitopt.evolve.proposer import MutationProposer, Unusable, extract_program
from orbitopt.evolve.sandbox import Limits

needs_sandbox = pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="no sandbox on this platform")


def broken(amount, objective=1.0):
    return Score(objective, valid=False, reason="too low", violations={"radius": amount})


def graded(**qualities):
    """A grade from the qualities of the runs on each problem."""
    return Grade(tuple(Run(problem, seed, "scored", "", True, 1.0, 0.0, value, 1, (0.0,))
                       for problem, values in qualities.items() for seed, value in enumerate(values)))


def program(index, island, **qualities):
    parents = (0,) if index else ()
    return Program(index, island, parents, 1, Outcome.GRADED, {}, f"# {index}\n", full=graded(**qualities))


# --- fitness -----------------------------------------------------------------------------------------------------

def test_quality_orders_every_kind_of_result():
    worst_to_best = [Score(None, valid=False, reason="no trajectory"), broken(1e9), broken(10.0), broken(1e-6),
                     Score(1e12), Score(300.0), Score(101.0), Score(100.0), Score(90.0)]
    values = [quality(score, 100.0) for score in worst_to_best]
    assert values == sorted(set(values))
    assert values[0] == 0.0 and values[-2] == 1.0


def test_a_low_objective_cannot_buy_back_a_broken_constraint():
    assert quality(broken(5.0, objective=-1e30), 100.0) == quality(broken(5.0, objective=1e30), 100.0) < 0.1


@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e6])
def test_quality_does_not_depend_on_the_size_of_the_objective(scale):
    assert quality(Score(150.0 * scale), 100.0 * scale) == pytest.approx(quality(Score(150.0), 100.0))


def test_beating_the_reference_counts_but_not_without_end():
    assert quality(Score(-1e30), 100.0) == pytest.approx(1.9)
    assert quality(Score(-110.0), -100.0) == pytest.approx(1.09)  # a negative reference improves downwards too


def test_one_lucky_run_does_not_raise_the_fitness_and_steady_progress_does():
    steady = graded(a=[0.4, 0.4, 0.4]).fitness
    assert graded(a=[0.4, 0.4, 1.9]).fitness == steady
    assert graded(a=[0.4, 1.9]).fitness == steady
    assert graded(a=[0.4, 0.5, 0.5]).fitness > steady


def test_one_problem_of_two_is_worth_half():
    assert graded(a=[1.0] * 3, b=[0.0] * 3).fitness == pytest.approx(0.5)


@pytest.mark.parametrize("references", [{}, {"p": 0.0}, {"p": math.nan}, {"p": 1.0, "q": 1.0}])
def test_a_suite_refuses_unusable_references(references):
    with pytest.raises(ValueError):
        Suite((Problem("p", (0.0,), (1.0,), 1, lambda x: Score(1.0)),), references)


@needs_sandbox
def test_a_scorer_that_raises_costs_the_run_and_not_the_loop():
    def fragile(x):
        if x[0] > 0.5:
            raise ArithmeticError("/secret/path did not converge")
        return Score(1.0 + x[0])

    suite = Suite((Problem("p", (0.0,), (1.0,), 3, fragile),), {"p": 1.0})
    result, log = grade("def solve(problem): return [problem.seed]", suite, {"p": [0, 1]}, Limits(cpu_s=5, wall_s=20))
    assert [(run.reason, run.quality) for run in result.runs] == [("scored", 1.0), ("scorer_error", 0.0)]
    assert "/secret" not in result.runs[1].detail and "/secret" in log


@needs_sandbox
@pytest.mark.parametrize("body, detail", [
    ("return missing", "NameError at line 3"),
    ("raise RuntimeError('/Users/me/secret')", "RuntimeError at line 3"),
    ("raise type('Leak_Users_me', (Exception,), {})", "it ended with an error at line 3"),
])
def test_a_crash_is_described_without_the_words_of_the_program(body, detail):
    suite = Suite((Problem("p", (0.0,), (1.0,), 3, lambda x: Score(1.0)),), {"p": 1.0})
    result, _ = grade(f"# one\ndef solve(problem):\n    {body}\n", suite, {"p": [0]}, Limits(cpu_s=5, wall_s=20))
    assert (result.runs[0].reason, result.runs[0].detail) == ("candidate_error", detail)


# --- survival ----------------------------------------------------------------------------------------------------

def test_an_island_keeps_its_best_and_drops_copies():
    islands = Islands(count=1, size=2, migrate_every=100)
    programs = [program(0, None, a=[0.1], b=[0.1]), program(1, 0, a=[0.8], b=[0.2]), program(2, 0, a=[0.8], b=[0.2]),
                program(3, 0, a=[0.2], b=[0.7])]
    assert [member.index for member in islands.populate(programs)[0]] == [1, 3]


def test_the_best_program_reaches_the_other_islands_only_by_migration():
    programs = [program(0, None, a=[0.1]), program(1, 0, a=[0.9]), program(2, 1, a=[0.2]), program(3, 2, a=[0.3])]
    apart = Islands(count=3, migrate_every=4).populate(programs)
    assert [members[0].index for members in apart] == [1, 2, 3]
    assert all(0 in [member.index for member in members] for members in apart)
    assert [members[0].index for members in Islands(count=3, migrate_every=3).populate(programs)] == [1, 1, 3]


def test_parents_are_drawn_from_the_island_whose_turn_it_is_and_favour_the_better():
    islands = Islands(count=2, migrate_every=100)
    programs = [program(0, None, a=[0.1]), program(1, 0, a=[0.9]), program(2, 1, a=[0.2])]
    chosen = [islands.parent(programs, seed).index for seed in range(200)]  # program 3 belongs to island 0
    assert set(chosen) == {0, 1} and chosen.count(1) > 120


# --- proposals ---------------------------------------------------------------------------------------------------

PROGRAM = "def solve(problem):\n    return problem.lower\n"


def test_the_one_fenced_program_is_taken_and_the_prose_is_not():
    assert extract_program(f"Here it is.\n```python\n{PROGRAM}```\nGood luck.") == PROGRAM
    assert extract_program(f"```python\r\n{PROGRAM}\n\n```".replace("\n", "\r\n")) == PROGRAM


@pytest.mark.parametrize("reply, reason", [
    (None, "no_code_block"),
    ("", "no_code_block"),
    (PROGRAM, "no_code_block"),
    (f"```python\n{PROGRAM}", "unclosed_code_block"),
    (f"```python\n{PROGRAM}```\n```python\n{PROGRAM}```", "several_code_blocks"),
    (f"```sh\n{PROGRAM}```", "not_a_python_block"),
    ("```python\ndef answer(problem): return []\n```", "no_solve_function"),
    ("```python\n# def solve(problem)\n```", "no_solve_function"),
    (f"```python\n{PROGRAM}{'#' * 70000}\n```", "program_too_long"),
])
def test_any_other_reply_is_unusable(reply, reason):
    with pytest.raises(Unusable) as caught:
        extract_program(reply)
    assert caught.value.reason == reason


def test_mutation_changes_numbers_and_nothing_else():
    source = 'STEP, N = 0.5, 10\ndef solve(problem):\n    return "7", problem.lower  # 3\n'
    proposer, seen = MutationProposer(), set()
    for seed in range(20):
        proposal = proposer.propose(source, "", Limits(), seed)
        assert proposal == proposer.propose(source, "", Limits(), seed)
        first, rest = proposal.source.split("\n", 1)
        assert rest == source.split("\n", 1)[1] and first.startswith("STEP, N = ") and first != "STEP, N = 0.5, 10"
        seen.add(first)
    assert len(seen) > 10
    assert proposer.propose(PROGRAM, "", Limits(), random.randrange(9)).failure == "no_number_to_change"
