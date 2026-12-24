"""The first program of a gravity-assist run: textbook differential evolution, best/1/bin.

Population, dither and crossover are SciPy's defaults. It is read as text and runs in the sandbox only.
"""
import random

POPULATION_PER_DIMENSION = 15
LOWEST_SCALE = 0.5
HIGHEST_SCALE = 1.0
CROSSOVER = 0.7


def solve(problem):
    rng = random.Random(problem.seed)
    box = list(zip(problem.lower, problem.upper))

    def cost(x):
        reply = problem.evaluate(x)
        objective = reply["objective"]
        return not reply["valid"], float("inf") if objective is None else objective

    size = max(4, min(problem.budget, POPULATION_PER_DIMENSION * problem.dimension))
    members = [[rng.uniform(low, high) for low, high in box] for _ in range(size)]
    costs = []
    for member in members[:problem.budget]:
        costs.append(cost(member))
    left = problem.budget - len(costs)
    best = min(range(len(costs)), key=costs.__getitem__) if costs else 0
    while left > 0:
        scale = rng.uniform(LOWEST_SCALE, HIGHEST_SCALE)
        for i in range(size):
            if left == 0:
                break
            a, b = rng.sample([j for j in range(size) if j != i], 2)
            always = rng.randrange(problem.dimension)
            trial = list(members[i])
            for k, (low, high) in enumerate(box):
                if k == always or rng.random() < CROSSOVER:
                    value = members[best][k] + scale * (members[a][k] - members[b][k])
                    trial[k] = value if low <= value <= high else rng.uniform(low, high)
            value = cost(trial)
            left -= 1
            if value <= costs[i]:
                members[i], costs[i] = trial, value
                if value < costs[best]:
                    best = i
    return members[best]
