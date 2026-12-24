"""What the ``orbitopt evolve`` commands do, without argument parsing or printing."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .calls import CASSETTE, spent
from .database import Database, Program, RunError, read_lines
from .fitness import Suite
from .islands import ranked
from .loop import BASELINE, Settings, evolve, replay, require_same_suites
from .proposer import LLMProposer, MutationProposer, Proposer
from .suites import BASELINES, SUITES
from .workers import default_count


def run(directory: str | Path, suite: str, settings: Settings, *, baseline: str | Path | None = None,
        provider: dict | None = None, workers: int | None = None) -> dict:
    """Start a run in a new directory and return its report. ``provider`` holds the arguments of
    ``orbitopt.agent.commands.build_provider``; without it no model is asked. ``workers`` is the number of runs graded
    at a time, by default ``workers.default_count()``."""
    if Database(directory).config is not None:
        raise RunError(f"{directory} already holds a run; use `orbitopt evolve resume`")
    if provider and (settings.caps.llm_calls < 1 or settings.caps.llm_tokens < 1):
        raise RunError("a model provider needs a cap on calls and on tokens")
    if provider and provider["mock_replies"]:
        provider = {**provider, "mock_replies": str(Path(provider["mock_replies"]).resolve())}
    launched_with = {"suite": suite, "provider": provider}
    source = Path(baseline or BASELINES.get(suite, BASELINE)).read_text(encoding="utf-8").rstrip() + "\n"
    evolve(directory, *_suites(suite), _proposer(provider, directory), source, settings, launched_with,
           _count(workers))
    return report(directory)


def resume(directory: str | Path, workers: int | None = None) -> dict:
    """Finish an interrupted run with the settings and caps it was started with."""
    config, database = _config(directory), Database(directory)
    database.require_current_format()
    launched_with = config["launched_with"]
    suites = _suites(launched_with["suite"])
    require_same_suites(database, *suites)
    evolve(directory, *suites, _proposer(launched_with["provider"], directory),
           config["baseline"], Settings.from_dict(config["settings"]), launched_with,
           _count(workers))
    return report(directory)


def replay_run(source: str | Path, directory: str | Path, workers: int | None = None) -> dict:
    """Repeat a finished run from its cassette and report the copy, with what differs under ``differences``."""
    differences = replay(source, directory, *_suites(_config(source)["launched_with"]["suite"]),
                         workers=_count(workers))
    return {**report(directory), "differences": differences}


def report(directory: str | Path) -> dict:
    """Baseline against best, how the best came about, failures by reason, and what the run spent."""
    database, config = Database(directory), _config(directory)
    programs, holdout, caps = database.programs, database.holdout_grades, config["settings"]["caps"]
    llm = spent(database.directory)
    graded = ranked(programs)

    def row(program: Program) -> dict:
        final = holdout.get(program.index)
        return {"program": program.index, "generation": program.generation, "training": program.fitness,
                "training_by_problem": program.pooled.by_problem,
                "training_runs_per_problem": len(program.pooled.runs) // len(program.pooled.by_problem),
                "holdout": final and final.fitness,
                "holdout_by_problem": final and final.by_problem}

    lineage = graded[:1]
    while lineage and lineage[0].parents:
        lineage.insert(0, programs[lineage[0].parents[0]])
    return {
        "run_dir": str(directory),
        "suite": (config["launched_with"] or {}).get("suite"),
        "proposer": config["proposer"],
        "replay_of": config["replay_of"],
        "finished": database.holdout is not None,
        "running": database.is_running(),
        "stopped_by": database.holdout and database.holdout["stopped_by"],
        "baseline": row(programs[0]) if programs else None,
        "best": row(graded[0]) if graded else None,
        "best_source": graded[0].source if graded else None,
        "finalists": [row(programs[index]) for index in holdout],
        "lineage": [{"program": program.index, "training": program.fitness, "proposal": program.proposal}
                    for program in lineage],
        "outcomes": dict(Counter(program.outcome.value for program in programs).most_common()),
        "failures": dict(Counter(program.failure for program in programs if program.failure).most_common()),
        "rejected_runs_of_graded_programs": dict(Counter(
            run.reason for program in graded for run in program.full.runs if run.rejected).most_common()),
        "spend": {
            "programs": [max(0, len(programs) - 1), caps["programs"]],
            "scorer_calls": [sum(program.scorer_calls for program in programs)
                             + sum(grade.scorer_calls for grade in holdout.values()), caps["scorer_calls"]],
            "wall_s": [sum(program.observed["elapsed_s"] for program in programs)
                       + sum(line["observed"]["elapsed_s"] for line in database.retests)
                       + (database.holdout or {}).get("elapsed_s", 0.0), caps["wall_s"]],
            "llm_calls": [llm.calls, caps["llm_calls"]],
            "llm_tokens": [llm.tokens, caps["llm_tokens"]],
            "llm_calls_without_a_reply": llm.lost,
        },
    }


def _count(workers: int | None) -> int:
    return default_count() if workers is None else workers


def _config(directory: str | Path) -> dict:
    config = Database(directory).config
    if config is None:
        raise RunError(f"{directory} holds no run")
    return config


def _suites(name: str) -> tuple[Suite, Suite]:
    if name not in SUITES:
        raise RunError(f"unknown suite {name!r}; there is {', '.join(sorted(SUITES))}")
    return SUITES[name]()


def _proposer(provider: dict | None, directory: str | Path) -> Proposer:
    if provider is None:
        return MutationProposer()
    if provider["kind"] == "mock":
        from orbitopt.agent.providers import MockProvider

        if not provider["mock_replies"]:
            raise RunError("the mock provider needs a file with replies")
        replies = json.loads(Path(provider["mock_replies"]).read_text(encoding="utf-8"))
        already_served = len(read_lines(Path(directory) / CASSETTE)[1:])
        return LLMProposer(MockProvider(replies[already_served:]))
    from orbitopt.agent.commands import build_provider

    return LLMProposer(build_provider(**provider))
