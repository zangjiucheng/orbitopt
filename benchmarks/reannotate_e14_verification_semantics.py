"""Re-label the E14 v3 campaign with the five verification claims (E14C-04).

``cells.csv`` stays exactly as recorded; this writes a second CSV beside it that
adds, per row, the claim the recorded evidence supports and its basis.
``run_status=verified`` was one word for two different things: a passed
``optimality_certified`` status certified global optimality, and every other
verified row only certified feasibility plus independent agreement. A row is
``feasibility_verified`` when the campaign re-evaluated its point and found it
feasible, and has no claim when it returned no feasible point.

Usage::

    python benchmarks/reannotate_e14_verification_semantics.py [results-dir ...]

With no arguments the committed ``e14``, ``e14-v2`` and ``e14-v3`` result
directories are annotated. Each must contain ``cells.csv``; the output is
``verification_semantics.csv`` next to it.
"""

from __future__ import annotations

import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from orbitopt.optimization.verification import VerificationClaim

REPO = Path(__file__).resolve().parent.parent
DEFAULT_DIRS = [REPO / "benchmarks" / "results" / name for name in ("e14", "e14-v2", "e14-v3")]

EXTRA_COLUMNS = ("claim", "claim_label", "claim_basis")

BASIS = {
    "global_optimality_certified": "run_status=verified and guard status optimality_certified=passed",
    "independent_agreement": "run_status=verified; optimality_certified=not_assessed, so global optimality "
                             "is not certified",
    "feasibility_verified": "no guard pass; the campaign re-evaluated the returned point and found it feasible",
    "none": "no feasible point returned, or the run never scored one",
}


def claim_of(row: dict) -> str:
    """The strongest claim v3's recorded evidence supports for this row."""
    if row["run_status"] == "verified":
        if row["optimality_certified"] == "passed":
            return "global_optimality_certified"
        return "independent_agreement"
    if row["feasible"] == "True":
        return "feasibility_verified"
    return "none"


def annotate(results_dir: Path) -> Counter:
    cells = results_dir / "cells.csv"
    rows = list(csv.DictReader(open(cells)))
    fieldnames = list(rows[0]) + list(EXTRA_COLUMNS)
    counts: Counter = Counter()
    out = results_dir / "verification_semantics.csv"
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            claim = claim_of(row)
            counts[claim] += 1
            label = "" if claim == "none" else VerificationClaim(claim).label
            writer.writerow({**row, "claim": claim, "claim_label": label, "claim_basis": BASIS[claim]})
    print(f"{cells} -> {out.name}: {dict(counts)}")
    return counts


def main(argv: list[str]) -> int:
    for name in (argv or [str(d) for d in DEFAULT_DIRS]):
        annotate(Path(name))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
