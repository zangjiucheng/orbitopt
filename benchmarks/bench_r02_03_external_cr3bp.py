"""R02-03 (task #618): per-orbit comparison against the pinned JPL catalog.

Runs :func:`orbitopt.astro.external_cr3bp.compare_catalog` on the vendored
catalog (``src/orbitopt/data/jpl_cr3bp_reference.json``, JPL Three-Body
Periodic Orbits API v1.0, retrieved 2026-12-20) and writes the per-orbit
pass/fail report. Each entry is judged on two legs: independent propagation
with a right-hand side written in the comparison module (not the library
field), and an in-house symmetric correction at the JPL mass ratio. The
tolerances are frozen in :data:`orbitopt.astro.external_cr3bp.TOLERANCES`.

    PYTHONPATH=src python benchmarks/bench_r02_03_external_cr3bp.py

Exits non-zero unless every entry passes and coverage is complete.
Refuses to run outside a git checkout so the report carries its commit.
(About 30 s on one core.)"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from orbitopt.astro.external_cr3bp import compare_catalog


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True,
                          text=True, check=True).stdout.strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--output",
                    default="benchmarks/results/r02-03-jpl-reference/report.json")
    args = ap.parse_args(argv)
    try:
        sha = _git("rev-parse", "HEAD")
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"not a git checkout, refusing to write an unattributed "
                         f"report: {exc}")
    report = compare_catalog()
    doc = report.to_document()
    doc["generated_from_git_sha"] = sha
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n")
    for entry in report.entries:
        measured = dict(entry.measured)
        worst = max((measured[k] for k in
                     ("independent_closure_inf", "corrected_state_inf_diff",
                      "corrected_period_diff", "corrected_jacobi_diff")
                     if k in measured), default=float("nan"))
        print(f"{'PASS' if entry.passed else 'FAIL'} {entry.entry_id} "
              f"worst-measured={worst:.3e} checks={dict(entry.checks)} {entry.error or ''}")
    print(f"{report.passed_count}/{len(report.entries)} passed; "
          f"missing_coverage={list(report.missing_coverage)}; wrote {out}")
    return 0 if report.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
