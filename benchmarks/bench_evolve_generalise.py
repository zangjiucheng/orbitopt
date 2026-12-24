#!/usr/bin/env python3
"""Does the larger training set rank programs more like unseen problems do than the first six problems did?

``grade`` runs every distinct program of a finished run on one group of problems, all with the same fresh seeds.
``compare`` reads those grades. The unseen problems are the first held-out set, whose results have been looked at
already. The second held-out set is not a choice here, so no evolved program can meet it through this script.

Decided before the first grade was made:

* A program's score on a group is the search's own: the median over seeds, then the mean over problems. Programs that
  the run rejected are left out.
* The main number is Spearman's rank correlation with the score on the first held-out set, for the first training set
  and for the present one, and the difference of the two.
* Two kinds of uncertainty are kept apart. ``seeds`` resamples the seeds and asks what another measurement on the same
  problems would give. ``problems`` also resamples the problems of every group and asks about other problems of the
  same kind.
* The same numbers are given for the upper half of the programs by the held-out score, where a search makes its
  choices, and for as many runs per program as the first set used: 6 problems with 15 seeds against 14 with 6.

    export PYTHONPATH=$PWD/src OMP_NUM_THREADS=1
    python benchmarks/bench_evolve_generalise.py grade RUN_DIR --group first-held-out --seeds 60 --out held.json
    python benchmarks/bench_evolve_generalise.py compare held.json first.json second.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from statistics import mean, median_low
from typing import Sequence

from orbitopt.evolve.database import Database, Outcome
from orbitopt.evolve.fitness import Suite, derive_seed, grade
from orbitopt.evolve.problems import suite
from orbitopt.evolve.sandbox import Limits
from orbitopt.evolve.suites import GRAVITY_ASSIST_BUDGET
from orbitopt.evolve.workers import Workers

BEST_KNOWN = {**suite.TRAINING_BEST_KNOWN_M_S, **suite.FIRST_HELD_OUT_BEST_KNOWN_M_S}
GROUPS = {"first-training": suite.FIRST_TRAINING, "second-training": suite.SECOND_TRAINING,
          "first-held-out": suite.FIRST_HELD_OUT}
RESAMPLES = 2000

Grades = dict[str, dict[str, list[float]]]
"""Program index to problem id to the quality of each run, in the order of the seeds."""


def grade_all(run_dir: Path, group: str, seeds: int, workers: int) -> dict:
    distinct = {program.source: program for program in reversed(Database(run_dir).programs)
                if program.source and program.outcome in (Outcome.GRADED, Outcome.SCREENED_OUT)}
    problems = Suite(tuple(member.problem(GRAVITY_ASSIST_BUDGET) for member in GROUPS[group]),
                     {member.id: BEST_KNOWN[member.id] for member in GROUPS[group]})
    chosen = {problem.id: [derive_seed("generalise", problem.id, k) for k in range(seeds)]
              for problem in problems.problems}
    table: Grades = {}
    rejected = {}
    with Workers(workers) as pool:
        for program in sorted(distinct.values(), key=lambda program: program.index):
            result, _ = grade(program.source, problems, chosen, Limits(), pool.run_all)
            table[str(program.index)] = {id_: [round(run.quality, 3) for run in result.runs if run.problem == id_]
                                         for id_ in chosen}
            rejected[str(program.index)] = sum(run.rejected for run in result.runs)
            print(program.index, f"{result.fitness:.4f}", rejected[str(program.index)], "rejected", flush=True)
    return {"group": group, "seeds": seeds, "rejected_runs": rejected, "qualities": table}


def scores(table: Grades, programs: Sequence[str], picks: dict[str, Sequence[int]] | None = None,
           problems: Sequence[str] | None = None) -> list[float]:
    problems = problems or list(table[programs[0]])
    result = []
    for program in programs:
        by_problem = {id_: median_low([table[program][id_][k] for k in picks[id_]] if picks else table[program][id_])
                      for id_ in set(problems)}
        result.append(mean(by_problem[id_] for id_ in problems))
    return result


def _ranks(values: Sequence[float]) -> list[float]:
    order = sorted(values)
    first = {value: order.index(value) for value in set(values)}
    return [first[value] + 0.5 * (order.count(value) - 1) for value in values]


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = _ranks(a), _ranks(b)
    middle = 0.5 * (len(a) - 1)
    covariance = sum((x - middle) * (y - middle) for x, y in zip(a, b))
    spread = (sum((x - middle) ** 2 for x in a) * sum((y - middle) ** 2 for y in b)) ** 0.5
    return covariance / spread if spread else 0.0


def compare(held: dict, first: dict, second: dict) -> list[dict]:
    held_table, first_table = held["qualities"], first["qualities"]
    programs = list(held_table)
    present = {program: {member.id: {**first_table[program], **second["qualities"][program]}[member.id]
                         for member in suite.TRAINING} for program in programs}
    full = scores(held_table, programs)
    upper = [program for _, program in sorted(zip(full, programs), reverse=True)[:(len(programs) + 1) // 2]]
    count = held["seeds"]
    rows = []
    for among, some in (("all programs", programs), ("upper half", upper)):
        for label, few, many in (("all seeds", count, count), ("equal cost", 15, 6)):
            for resampled in ("seeds", "problems"):
                dice = random.Random(f"{among}/{label}/{resampled}")
                draws = []
                for _ in range(RESAMPLES):
                    picks = {id_: dice.choices(range(count), k=size) for table, size in (
                        (held_table, count), (first_table, few)) for id_ in table[some[0]]}
                    more = {id_: dice.choices(range(count), k=many) for id_ in present[some[0]]}
                    chosen = [list(table[some[0]]) for table in (held_table, first_table, present)]
                    if resampled == "problems":
                        chosen = [dice.choices(ids, k=len(ids)) for ids in chosen]
                    target = scores(held_table, some, picks, chosen[0])
                    old = spearman(target, scores(first_table, some, picks, chosen[1]))
                    new = spearman(target, scores(present, some, more, chosen[2]))
                    draws.append((old, new, new - old))
                summary = {}
                for name, values in zip(("first", "present", "difference"), map(sorted, zip(*draws))):
                    summary[name] = [round(values[int(share * (RESAMPLES - 1))], 3) for share in (0.5, 0.025, 0.975)]
                rows.append({"programs": f"{among} ({len(some)})", "runs": label, "resampled": resampled, **summary})
    target, old, new = full, scores(first_table, programs), scores(present, programs)
    rows.append({"programs": f"all programs ({len(programs)})", "runs": "all seeds", "resampled": "nothing",
                 "first": spearman(target, old), "present": spearman(target, new)})
    baseline = target[programs.index("0")]
    for name, training in (("first", old), ("present", new)):
        best = max(range(len(programs)), key=training.__getitem__)
        rows.append({"best by": name, "program": programs[best], "training": round(training[best], 4),
                     "held-out gain over the baseline": round(target[best] - baseline, 4),
                     "its held-out rank": 1 + sum(value > target[best] for value in target)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("grade")
    command.add_argument("run_dir", type=Path)
    command.add_argument("--group", choices=list(GROUPS), required=True)
    command.add_argument("--seeds", type=int, required=True)
    command.add_argument("--workers", type=int, default=1)
    command.add_argument("--out", type=Path, required=True)
    command = commands.add_parser("compare")
    for name in ("held_out", "first", "second"):
        command.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "grade":
        data = grade_all(args.run_dir, args.group, args.seeds, args.workers)
        args.out.write_text(json.dumps(data, allow_nan=False) + "\n", encoding="utf-8")
    else:
        files = [json.loads(path.read_text(encoding="utf-8")) for path in (args.held_out, args.first, args.second)]
        for row in compare(*files):
            print(json.dumps(row))


if __name__ == "__main__":
    main()
