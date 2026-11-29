#!/usr/bin/env python3
"""E14C-06 runner: analytical structure recognition vs the pure-numerical path, reported per disclosure class.

Runs the analytical pass (``e14_analytical``) over the whole frozen catalogue, scores it the way the campaign
scores a candidate (constraint tolerance + optimality gap), and compares against the pure-numerical arm B
cells of campaign v3 — the freeze is the reference, so no arm is re-run here: arm B's 290 scored cells and
their evaluation counts come from ``results/e14-v3/cells.csv``. Rates are reported per disclosure class and
never pooled across classes. The mutation battery gates on every false structure being declined or refuted.

Outputs (sealed with ``e14_common.sealed``, digests in the manifest): ``analysis.csv``, ``summary.json``,
``tables.md``, ``manifest.json`` under ``benchmarks/results/e14c-06``.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import e14_analytical as A   # noqa: E402
import e14_common as C       # noqa: E402

P = A.P
BASE = REPO / "benchmarks" / "results" / "e14-v3"
OUT = REPO / "benchmarks" / "results" / "e14c-06"


def arm_b_baseline() -> dict:
    """Per instance: scored cell count, successes and mean evaluations, from campaign v3 arm B."""
    out = defaultdict(lambda: {"cells": 0, "successes": 0, "evals": []})
    with (BASE / "cells.csv").open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row["arm_id"] != "B" or row["mode"] != "scored":
                continue
            rec = out[row["instance_id"]]
            rec["cells"] += 1
            rec["successes"] += int(row["success"] == "True")
            rec["evals"].append(int(row["n_evaluations"]))
    return dict(out)


def score_analytical(inst, rec: dict) -> dict:
    """Score the analytical answer the way the campaign scores a candidate: violation within tolerance and
    optimality gap within tolerance, both read off the reference callables."""
    if not rec["verified"]:
        return {"success": False, "gap": None, "max_violation": None}
    x = rec["claimed_x"]
    viol = A.violation(inst, x)
    scored = float(inst.objectives[0](x))
    tol = inst.tolerance
    gap = abs(scored - inst.reference.value)
    ok = (viol <= tol.constraint_abs
          and gap <= tol.objective_abs + tol.objective_rel * abs(inst.reference.value))
    return {"success": bool(ok), "gap": gap, "max_violation": viol}


def main() -> None:
    baseline = arm_b_baseline()
    rows = []
    for inst in P.INSTANCES:
        rec = A.analyze(inst)
        sc = score_analytical(inst, rec)
        b = baseline.get(inst.id, {"cells": 0, "successes": 0, "evals": []})
        rows.append({"instance_id": inst.id, "family": inst.family, "problem_class": inst.problem_class,
                     "dimension": inst.dimension, "split": inst.split, "disclosure_class": rec["disclosure_class"],
                     "structure": rec["structure"] or "", "declined": rec["structure"] is None,
                     "verified": rec["verified"], "misjudged": rec["structure"] is not None and not rec["verified"],
                     "analytical_success": sc["success"],
                     "analytical_evaluations": rec["n_evaluations"],
                     "reasons": "|".join(rec["reasons"]),
                     "arm_b_cells": b["cells"], "arm_b_successes": b["successes"],
                     "arm_b_mean_evaluations": round(sum(b["evals"]) / len(b["evals"]), 1) if b["evals"] else ""})

    battery = [dict(zip(("mutation", "why"), (name, why)), **A.detect_mutation(m))
               for name, m, why in A.mutation_battery()]

    def per_class(cls: str) -> dict:
        rs = [r for r in rows if r["disclosure_class"] == cls and r["split"] == "scoring"]
        cells = sum(r["arm_b_cells"] for r in rs)
        succ = sum(r["arm_b_successes"] for r in rs)
        evs = [r["arm_b_mean_evaluations"] for r in rs if r["arm_b_mean_evaluations"] != ""]
        return {"instances": len(rs),
                "recognised": sum(1 for r in rs if not r["declined"]),
                "verified": sum(1 for r in rs if r["verified"]),
                "misjudged": sum(1 for r in rs if r["misjudged"]),
                "analytical_success_rate": f"{sum(r['analytical_success'] for r in rs)}/{len(rs)}",
                "arm_b_success_rate": f"{succ}/{cells}",
                "analytical_mean_evaluations": round(sum(r["analytical_evaluations"] for r in rs) / max(len(rs), 1), 1),
                "arm_b_mean_evaluations": round(sum(evs) / len(evs), 1) if evs else None}

    summary = {"task": "E14C-06 analytical structure recognition",
               "baseline": "campaign v3 arm B scored cells (results/e14-v3/cells.csv); freeze unchanged",
               "per_class": {c: per_class(c) for c in A.DISCLOSURE_CLASSES},
               "misjudgement": {"honest_catalogue_refuted":
                                sum(1 for r in rows if r["misjudged"] and r["split"] == "scoring"),
                                "battery_detected": sum(1 for b in battery if b["detected"]),
                                "battery_total": len(battery),
                                "battery_refuted_not_declined":
                                    sum(1 for b in battery if not b["declined"] and b["detected"])},
               "battery": battery,
               "scoring": {"analytical_verified": sum(1 for r in rows if r["verified"] and r["split"] == "scoring"),
                           "arm_b_verified": sum(r["arm_b_successes"] for r in rows if r["split"] == "scoring"),
                           "arm_b_cells": sum(r["arm_b_cells"] for r in rows if r["split"] == "scoring")},
               "spec_digest": A.SPEC.spec_digest()}
    summary = C.sealed(summary)

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "analysis.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    C.write_json_atomic(OUT / "summary.json", summary)

    lines = ["# E14C-06 analytical structure recognition", "",
             "Success rates per disclosure class, never pooled. Numerical baseline: campaign v3 arm B "
             "scored cells under the identical per-cell budget.", "",
             "| class | scoring instances | analytical success | arm B success | misjudged | analytical evals/cell | arm B evals/cell |",
             "|---|---|---|---|---|---|---|"]
    for c in A.DISCLOSURE_CLASSES:
        p = summary["per_class"][c]
        lines.append(f"| {c} | {p['instances']} | {p['analytical_success_rate']} | {p['arm_b_success_rate']} "
                     f"| {p['misjudged']} | {p['analytical_mean_evaluations']} | {p['arm_b_mean_evaluations']} |")
    m = summary["misjudgement"]
    lines += ["", f"Mutation battery: {m['battery_detected']}/{m['battery_total']} detected, "
                  f"{m['battery_refuted_not_declined']} of them recognised-then-refuted "
                  f"(misjudgement path); honest-catalogue refutations: {m['honest_catalogue_refuted']}.", ""]
    for b in battery:
        lines.append(f"- `{b['mutation']}`: {'refuted' if not b['declined'] else 'declined'} "
                     f"(detected={b['detected']}) — {b['why']}")
    (OUT / "tables.md").write_text("\n".join(lines) + "\n")

    manifest = C.sealed({"schema": "e14c-06-manifest/1",
                         "digests": {"spec_digest": summary.get("spec_digest"),
                                     "code_digest": C.code_digest(),
                                     "protocol_digest": C.protocol_digest()},
                         "files": {f.name: C.file_sha256(OUT / f.name)
                                   for f in (OUT / "analysis.csv", OUT / "summary.json", OUT / "tables.md")}})
    C.write_json_atomic(OUT / "manifest.json", manifest)
    print(json.dumps(summary["per_class"], indent=1))
    print("battery:", m["battery_detected"], "/", m["battery_total"], "detected")


if __name__ == "__main__":
    main()
