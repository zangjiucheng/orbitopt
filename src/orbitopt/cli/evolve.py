"""``evolve``: search for better search programs, continue an interrupted search, and report one."""
from __future__ import annotations

import json


def _cmd_evolve(args):
    """`orbitopt evolve run|resume|report`. Exit 0 done, 1 a replay differs, 2 the request itself is wrong."""
    import sys

    from orbitopt.evolve import commands
    from orbitopt.evolve.calls import AccountRefused
    from orbitopt.evolve.sandbox import IsolationUnavailable
    from orbitopt.optimization.commands import CommandError

    try:
        if args.evolve_command == "report":
            summary = commands.report(args.run_dir)
        elif args.evolve_command == "resume":
            summary = commands.resume(args.run_dir, args.workers)
        elif args.replay is not None:
            summary = commands.replay_run(args.replay, args.output, args.workers)
        else:
            summary = _start(args, commands)
        if getattr(args, "best_source", None) and summary["best_source"]:
            from pathlib import Path
            Path(args.best_source).write_text(summary["best_source"], encoding="utf-8")
    except (ValueError, OSError, CommandError, AccountRefused, IsolationUnavailable) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
    print(json.dumps(summary, indent=2) if args.json else _text(summary))
    raise SystemExit(1 if summary.get("differences") else 0)


def _start(args, commands):
    from orbitopt.evolve.loop import Caps, Settings
    from orbitopt.evolve.sandbox import Limits

    if args.suite is None:
        raise ValueError("--suite is required, unless --replay names a run")
    provider = None
    if args.provider is not None:
        if args.max_calls is None:
            raise ValueError("--provider needs --max-calls, the most model calls this run may ever make")
        provider = {"kind": args.provider, "model": args.model, "base_url": args.base_url,
                    "api_key_env": args.api_key_env, "mock_replies": args.mock_replies}
    caps = Caps(args.programs, args.max_evaluations, args.max_seconds, args.max_calls or 0 if provider else 0,
                args.max_tokens if provider else 0)
    limits = Limits(cpu_s=args.cpu_seconds, wall_s=2.0 * args.cpu_seconds)
    settings = Settings(caps, seed=args.seed, runs=args.runs, limits=limits)
    return commands.run(args.output, args.suite, settings, baseline=args.baseline, provider=provider,
                        workers=args.workers)


def _text(summary):
    def score(value):
        return "-" if value is None else f"{value:.4f}"

    def counts(values):
        return ", ".join(f"{name} {count}" for name, count in values.items()) or "none"

    made_by = summary["proposer"]
    state = (f"finished, stopped by the cap on {summary['stopped_by']}" if summary["finished"]
             else "running" if summary["running"] else "interrupted")
    lines = [f"{summary['run_dir']}: {state}",
             f"  suite        {summary['suite']}",
             f"  proposer     {made_by['by']}" + (f" ({made_by['provider']}, model {made_by['model']})"
                                                 if made_by["by"] == "llm" else ", no model")]
    if summary["replay_of"]:
        lines.append(f"  replay of    {summary['replay_of']}")
    if "differences" in summary:
        lines.append(f"  replay       {'differs in ' + ', '.join(summary['differences'])}" if summary["differences"]
                     else "  replay       reproduced every program and grade, no model call")
    baseline, best = summary["baseline"], summary["best"]
    if best:
        lines += ["", "               program  training  held-out"]
        for name, row in (("baseline", baseline), ("best", best)):
            lines.append(f"  {name:<12} {'#' + str(row['program']):>7}  {score(row['training']):>8}  "
                         f"{score(row['holdout']):>8}")
        for row in summary["finalists"]:
            if row["program"] not in (baseline["program"], best["program"]):
                lines.append(f"  {'finalist':<12} {'#' + str(row['program']):>7}  {score(row['training']):>8}  "
                             f"{score(row['holdout']):>8}")
        if best["holdout"] is not None and best["program"] != baseline["program"]:
            carried = best["holdout"] > baseline["holdout"]
            lines.append("  The best program " + ("also beats" if carried else "does not beat")
                         + " the baseline on the held-out problems.")
        lines += ["", "  lineage      " + " -> ".join(f"#{step['program']} ({score(step['training'])})"
                                                      for step in summary["lineage"])]
    lines += [f"  outcomes     {counts(summary['outcomes'])}",
              f"  failures     {counts(summary['failures'])}"]
    if summary["rejected_runs_of_graded_programs"]:
        lines.append(f"  bad runs     {counts(summary['rejected_runs_of_graded_programs'])} (in graded programs)")
    spend = summary["spend"]
    for name, label in (("programs", "programs"), ("scorer_calls", "scorer calls"), ("wall_s", "seconds"),
                        ("llm_calls", "model calls"), ("llm_tokens", "model tokens")):
        used, cap = spend[name]
        lines.append(f"  {label:<12} {used:,.0f} of {cap:,.0f}")
    if spend["llm_calls_without_a_reply"]:
        lines.append(f"  lost calls   {spend['llm_calls_without_a_reply']} sent before a crash, counted in full")
    return "\n".join(lines)


def register(sub):
    """Add the parsers of this group to ``sub``, each with the function that runs it."""
    evolve = sub.add_parser("evolve", help="search for better search programs with a sandbox and trusted scorers")
    evolve_sub = evolve.add_subparsers(dest="evolve_command", required=True)
    evolve_run = evolve_sub.add_parser(
        "run", help="start a search in a new run directory; without --provider no model is asked")
    evolve_run.add_argument("-o", "--output", required=True, metavar="RUN_DIR", help="new run directory")
    evolve_run.add_argument("--suite", default=None, metavar="NAME",
                            help="training and held-out problems: demo (toy functions) or gravity-assist")
    evolve_run.add_argument("--baseline", default=None, metavar="FILE",
                            help="the first program, Python source with solve(problem) (default: a plain "
                                 "random walk; differential evolution for gravity-assist)")
    evolve_run.add_argument("--programs", type=int, default=50, metavar="N",
                            help="new programs to try (default 50)")
    evolve_run.add_argument("--max-evaluations", type=int, default=20_000_000, metavar="N",
                            help="hard cap on objective evaluations, held-out grading included (default 20000000)")
    evolve_run.add_argument("--max-seconds", type=float, default=14_400.0, metavar="S",
                            help="hard cap on wall time, held-out grading included (default 14400)")
    evolve_run.add_argument("--cpu-seconds", type=int, default=10, metavar="S",
                            help="CPU time of one sandboxed run; its wall time is twice that (default 10)")
    evolve_run.add_argument("--runs", type=int, default=3, metavar="N",
                            help="seeds per problem in the full grade, in each of the two retests of a leading program "
                                 "and in the held-out grade (default 3)")
    evolve_run.add_argument("--workers", type=int, default=None, metavar="N",
                            help="runs graded at a time (default: half of the cores); it changes the speed and "
                                 "not the result")
    evolve_run.add_argument("--seed", type=int, default=0, metavar="K", help="run seed (default 0)")
    evolve_run.add_argument("--provider", default=None, choices=["mock", "env", "openai-compatible", "local"],
                            help="ask this LLM provider for programs, needs --max-calls; env: the one the LLM_* "
                                 "variables configure")
    evolve_run.add_argument("--max-calls", type=int, default=None, metavar="N",
                            help="--provider: hard cap on model calls, resumed sessions included")
    evolve_run.add_argument("--max-tokens", type=int, default=200_000, metavar="T",
                            help="--provider: hard cap on model tokens, resumed sessions included (default 200000)")
    evolve_run.add_argument("--model", default=None, help="model name (openai-compatible, local)")
    evolve_run.add_argument("--base-url", default=None, metavar="URL",
                            help="API base URL (openai-compatible; local defaults to Ollama)")
    evolve_run.add_argument("--api-key-env", default=None, metavar="NAME",
                            help="environment variable holding the API key (default LLM_API_KEY); "
                                 "the key itself is never a command-line argument")
    evolve_run.add_argument("--mock-replies", default=None, metavar="FILE",
                            help="mock provider: JSON list of reply strings")
    evolve_run.add_argument("--replay", default=None, metavar="RUN_DIR",
                            help="repeat this finished run from its recorded replies, no model call; "
                                 "exit 0 only when every program and grade is the same")
    evolve_run.add_argument("--json", action="store_true", help="print the report as JSON")
    evolve_resume = evolve_sub.add_parser(
        "resume", help="finish an interrupted run with the settings and caps it was started with")
    evolve_resume.add_argument("run_dir", metavar="RUN_DIR")
    evolve_resume.add_argument("--workers", type=int, default=None, metavar="N",
                               help="runs graded at a time (default: half of the cores); it changes the speed and "
                                    "not the result")
    evolve_resume.add_argument("--json", action="store_true", help="print the report as JSON")
    evolve_report = evolve_sub.add_parser(
        "report", help="baseline against best, lineage, failures by reason, and spend")
    evolve_report.add_argument("run_dir", metavar="RUN_DIR")
    evolve_report.add_argument("--best-source", default=None, metavar="FILE",
                               help="also write the best program to this file")
    evolve_report.add_argument("--json", action="store_true", help="print the report as JSON")
    evolve.set_defaults(handler=_cmd_evolve)
