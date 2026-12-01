#!/usr/bin/env python3
"""E15C-07: migrate a benchmark campaign artifact to the Experiment Artifact Standard.

The first frozen E15-10 campaign run (commit a4cff04) serialized with the
default ``json.dumps`` and left bare ``NaN`` tokens in the file — the interval
of an arm that never ran, and the difference statistics of tests whose
treatment arm was gated. Those bytes violate RFC 8259 and every standard
parser downstream.

This tool migrates such an artifact in place, from data already in the file
(nothing is re-run):

* a bare ``NaN``/``Infinity`` token becomes ``null`` paired with an explicit
  status: an arm summary gets ``status`` (``not_run`` when ``hit_rate`` is
  null, else ``ok``), and a pre-registered test gets ``status`` (``not_run``
  at n 0, else ``ok``);
* the document declares ``schemaVersion: 1.0`` and its format moves to
  ``orbitopt-e15-10-campaign-1.1``;
* the result is validated against ``experiment-artifact-1.0.json`` and
  rewritten with ``orbitopt.science.artifact.dumps_strict`` (``allow_nan=False``).

Idempotent: a migrated document re-runs to byte-identical bytes. Any leftover
non-finite float (a value this tool cannot map to a status) aborts the file
before anything is written.

    PYTHONPATH=src python scripts/e15c07_migrate_campaign_artifact.py \
        benchmarks/results/e15/e15_10_campaign.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orbitopt.science import artifact as A  # noqa: E402


def migrate(document: dict) -> dict:
    """The same document in the standard's shape, with every unmeasured statistic null + status."""
    document["format"] = A.CAMPAIGN_FORMAT
    out: dict = {"schemaVersion": A.ARTIFACT_SCHEMA_VERSION, **document}

    for by_arm in out.get("summaries", {}).values():
        for summary in by_arm.values():
            status = "ok" if summary.get("hit_rate") is not None else "not_run"
            summary["status"] = status
            if status == "not_run":
                summary["hit_ci"] = None

    for test in out.get("statistics", {}).get("tests", []):
        status = "ok" if test.get("n") else "not_run"
        test["status"] = status
        if status == "not_run":
            test["median_diff"] = None
            test["mean_diff"] = None
            test["ci_median_diff"] = None
    return out


def migrate_file(path: Path) -> None:
    document = json.loads(path.read_text(encoding="utf-8"))  # permissive: that is the bug being migrated
    if not isinstance(document, dict):
        raise SystemExit(f"{path}: not a campaign artifact (top level is not an object)")
    document = migrate(document)
    A.validate_artifact(document)   # names every schema violation instead of guessing
    A.ensure_strict(document)       # a leftover NaN aborts before a byte is written
    path.write_text(A.dumps_strict(document, indent=2) + "\n", encoding="utf-8")
    print(f"migrated {path} to {A.CAMPAIGN_FORMAT}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", type=Path, help="campaign artifact JSON files to migrate in place")
    args = ap.parse_args()
    for path in args.paths:
        migrate_file(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
