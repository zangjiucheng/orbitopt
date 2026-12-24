"""Command-line entry point for orbitopt -- launch the Mission Control app or
the single-scene 3D viewer directly, without going through examples/.

    orbitopt                    # Mission Control (the default)
    orbitopt app                # Mission Control
    orbitopt view               # single-scene viewer, solar system
    orbitopt view artemis2      # a built-in mission (see `orbitopt view --help`)
    orbitopt view scene.json    # any exported SceneData JSON file
    orbitopt view my_mission.yaml       # run (or load cached) a mission config, then view it
    orbitopt export goes -o goes.json   # cache a built-in mission's scene JSON
    orbitopt validate my_mission.yaml   # schema-check a mission config (no compute)
    orbitopt benchmarks                 # physics benchmarks vs public/analytic references (gate)
    orbitopt run my_mission.yaml        # run a mission config, write + verify its scene
    orbitopt launch-window kourou --inclination 51.64 --raan 100 --epoch 2026-11-08
                                        # daily launch windows (no compute stack)
    orbitopt flight validate target.yaml # schema-check a Flight Lab flight target ...
    orbitopt flight validate runs/run-1  # ... or a FlightResult run directory
    orbitopt flight export-target --site kourou --orbit 400x400@51.6 \
        --date 2026-11-10 -o target.yaml  # build a FlightTarget from site/orbit/window
    orbitopt flight to-scene runs/run-1 -o scene.json  # run dir -> viewer scene
    orbitopt launch --site kourou --vehicle synthetic_two_stage --orbit 400x400@51.6 \
        --date 2026-11-10 -o runs/launch   # M-04: window -> ascent optimization ->
                                        # injection verification, one command
    orbitopt agent compile --prompt-file p.txt -o problem.json --provider local --model qwen2.5:7b
    orbitopt optimization validate problem.json   # E14 IR check: digest, class, solvers
    orbitopt agent solve problem.json --max-iterations 20 --max-evaluations 4000 -o runs/exp-001
    orbitopt optimization verify runs/exp-001     # re-grade the sealed answer
    orbitopt agent replay runs/exp-001            # re-execute without any LLM call
    orbitopt solve tour --planets earth,venus,earth,jupiter --launch-from 2031-01-01 --launch-to 2033-12-31
                                        # cheapest route, checked, with a 3D scene
    orbitopt evolve run --suite demo -o runs/evo  # search for better search programs, no LLM by default
    orbitopt evolve report runs/evo               # baseline against best, lineage, failures, spend

The same commands work as ``python -m orbitopt ...``. Installed as the
``orbitopt`` and ``orbitopt-app`` console scripts (see pyproject.toml), so
after ``pip install -e .`` they are on PATH. The examples/ scripts remain as
annotated references; they are no longer the way to start the app.

Built-in and plugin missions both come from ``orbitopt.scenes.missions`` -- see that
module for how a third-party package adds its own without touching this file.

Each module here holds one group of commands: the ``_cmd_*`` functions, and ``register(sub)``, which declares their
parsers. ``scripts/generate_api_reference.py`` reads the declarations from the source, so they must stay plain
statements in ``register``.
"""
from __future__ import annotations

import argparse

from orbitopt.cli import core, crossenv, evolve, flight, launch, optimization, solve, studios, workflows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orbitopt",
        description="orbitopt -- orbital trajectory optimization + Mission Control 3D viewer",
    )
    parser.add_argument("--env-file", default=None, metavar="FILE",
                        help="read KEY=VALUE lines (e.g. the LLM_* provider variables) into the environment "
                             "first; variables already set win and no value is printed")
    sub = parser.add_subparsers(dest="command")
    for group in (core, launch, studios, flight, crossenv, optimization, solve, evolve, workflows):  # the order of --help
        group.register(sub)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.env_file is not None:
        from orbitopt.llm_env import load_env_file
        load_env_file(args.env_file)
    if args.command is None:
        core._cmd_app(args)
    else:
        args.handler(args)
