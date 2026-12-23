"""The first program of a run: random starts, each followed by a random walk that only accepts improvements.

It is read as text and runs in the sandbox only. It is plain on purpose, so that there is something to improve.
"""
import random

FIRST_STEP = 0.3
GROW = 1.5
SHRINK = 0.95
LAST_STEP = 0.001


def solve(problem):
    rng = random.Random(problem.seed)
    box = list(zip(problem.lower, problem.upper))

    def cost(x):
        reply = problem.evaluate(x)
        objective = reply["objective"]
        return not reply["valid"], float("inf") if objective is None else objective

    best_x = [rng.uniform(low, high) for low, high in box]
    best, left = None, problem.budget
    while left > 0:
        x = [rng.uniform(low, high) for low, high in box]
        here, step = cost(x), FIRST_STEP
        left -= 1
        while True:
            if best is None or here < best:
                best_x, best = x, here
            if left == 0 or step < LAST_STEP:
                break
            trial = [min(high, max(low, v + rng.gauss(0.0, step) * (high - low))) for v, (low, high) in zip(x, box)]
            value = cost(trial)
            left -= 1
            if value < here:
                x, here, step = trial, value, step * GROW
            else:
                step *= SHRINK
    return best_x
