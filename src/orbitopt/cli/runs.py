"""``orbitopt runs``: everything that OrbitOpt has made and that is still on disk, in one list."""
from __future__ import annotations

import json


def _cmd_runs(args):
    from datetime import datetime
    from pathlib import Path

    from orbitopt.records import LABELS, MOST_FOLDERS, Index, other_folders

    folders = [Path(folder) for folder in args.folders] or [Path("runs"), *other_folders()]
    found = Index().find(folders)
    records = [record for record in found.records if args.kind in (None, record.kind)]
    if args.json:
        print(json.dumps({"complete": found.complete, "runs": [record.to_dict() for record in records]}, indent=2,
                         ensure_ascii=False))
        return
    for record in records:
        print(f"{datetime.fromtimestamp(record.started):%Y-%m-%d %H:%M}  {LABELS[record.kind]:<26}"
              f"{'damaged' if record.error else record.outcome:<20}{record.name}\n{'':18}{record.directory}")
    if not records:
        print("Nothing found in " + ", ".join(map(str, folders)))
    if not found.complete:
        print(f"Only the nearest {MOST_FOLDERS:,} folders were searched. Name a smaller folder to see the rest.")


def register(sub):
    """Add the parsers of this group to ``sub``, each with the function that runs it."""
    runs = sub.add_parser("runs", help="list every tour, run, flight and study on disk, the newest first")
    runs.add_argument("folders", nargs="*", metavar="FOLDER",
                      help="where to look (default: ./runs, ~/orbitopt and the folders in the environment)")
    runs.add_argument("--kind", default=None, choices=("tour", "orbit", "evolve", "flight", "optimization",
                                                       "robust", "multibody", "environment"), help="only this kind")
    runs.add_argument("--json", action="store_true", help="print the list as JSON")
    runs.set_defaults(handler=_cmd_runs)
