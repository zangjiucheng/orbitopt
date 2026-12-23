"""``crossenv``: the parser only. :mod:`orbitopt.crossenv.__main__` runs the commands and is their other entry point."""
from __future__ import annotations


def _cmd_crossenv(args):
    from orbitopt.crossenv.__main__ import dispatch as _crossenv_dispatch
    raise SystemExit(_crossenv_dispatch(args))


def register(sub):
    """Add the parsers of this group to ``sub``, each with the function that runs it."""
    crossenv = sub.add_parser(
        "crossenv",
        help="E5-03 cross-environment mission orchestration (versioned FlightRun / "
             "HandoffState exchange between the tudatpy and gfold environments)")
    crossenv_sub = crossenv.add_subparsers(dest="crossenv_command", required=True)
    crossenv_run = crossenv_sub.add_parser(
        "run", help="run the whole plan: each stage in its declared Python environment")
    crossenv_run.add_argument("--plan", required=True, metavar="FILE",
                              help="crossenv plan YAML (orbitopt.crossenv.plan v1)")
    crossenv_run.add_argument("-o", "--out", metavar="DIR",
                              help="output root (default: the plan's `out` key)")
    crossenv_run.add_argument("--env", action="append", default=[], metavar="NAME=PYTHON",
                              help="override/add an environment interpreter (repeatable)")
    crossenv_run.add_argument("--json", action="store_true",
                              help="print the mission report as JSON")
    crossenv_run.add_argument("--quiet", action="store_true", help="no progress output")
    crossenv_run.add_argument("--resume", action="store_true", default=True,
                              help="reuse stages whose sealed exchange still verifies (default)")
    crossenv_run.add_argument("--no-resume", action="store_false", dest="resume",
                              help="re-run every stage even if a sealed exchange verifies")
    crossenv_verify = crossenv_sub.add_parser(
        "verify", help="re-validate one sealed exchange (schema + all digests)")
    crossenv_verify.add_argument("exchange_dir", metavar="EXCHANGE_DIR")
    crossenv_verify.add_argument("--json", action="store_true")
    crossenv_stage = crossenv_sub.add_parser(
        "stage", help="internal: run one plan stage in the interpreter this process uses")
    crossenv_stage.add_argument("--plan", required=True)
    crossenv_stage.add_argument("--stage", required=True)
    crossenv_stage.add_argument("--out", required=True)
    crossenv.set_defaults(handler=_cmd_crossenv)
