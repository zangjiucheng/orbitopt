"""E15-02: the initial designs E15 starts a campaign with, on every E15-01 case.

Each case gets the sampler it is written for, a plan drawn under a metered budget, the space-filling
metrics that plan was chosen for, and the sweep that budget paid for. Nothing here is a measurement of
solver quality: what it records is that a campaign can ask for a starting design, be charged for it
once, get the same design again from the same seed, and read both back from the artifact store.

    python benchmarks/bench_e15_02_initial_designs.py                     # benchmarks/results/e15
    python benchmarks/bench_e15_02_initial_designs.py --out DIR --seed 11

The run writes ``e15_02_initial_designs.json`` and, under ``DIR/designs``, the four design artifacts
themselves — content-addressed, loadable with ``orbitopt.science.load_design``, and the record E15-03
starts from. A design's ``digest`` excludes provenance, so two runs with the same seed and code agree on
it; ``reproducible`` says whether they did.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from orbitopt.agent.experiments.store import ArtifactStore
from orbitopt.agent.runtime.loop import EvaluationBudgetExceeded
from orbitopt.science import case, evaluate_design, plan_initial_design, provenance, store_design

CASES = (("e15.heat-1d-steady", "sobol"), ("e15.poisson-unit-square", "lhs"), ("e15.quadrature-sine", "stratified"),
         ("e15.surrogate-hohmann-dv", "adaptive"))
"""The E15-01 cases and the initial sampler each one plans with."""

EVALUATIONS_PER_CASE = 64
"""The per-case evaluation allowance E15-02 plans each initial design against."""


@dataclass
class Meter:
    """What the E14C-05 runtime meter states to a design: its ``allowance`` and what it has ``count``.

    The runtime's own meter counts evaluations made through a solver's problem copy, which a plain
    design sweep does not have, so the sweep charges this counter. ``SamplingBudget.from_meter`` and
    :func:`evaluate_design` accept it unchanged, which is the coupling being demonstrated here.
    """

    allowance: int
    count: int = 0


def record_case(model_id: str, sampler: str, seed: int, store: ArtifactStore, designs: Path) -> dict:
    """Plan, store, re-plan and sweep one case's initial design, and report what it cost."""
    started = time.perf_counter()
    budget = Meter(EVALUATIONS_PER_CASE)
    design = plan_initial_design(model_id, sampler, seed=seed, budget=budget)
    stored = store_design(design, store)
    again = plan_initial_design(model_id, sampler, seed=seed, budget=Meter(EVALUATIONS_PER_CASE))
    (designs / f"{model_id}.json").write_text(json.dumps(stored.to_dict(), indent=1, sort_keys=True) + "\n")
    try:
        sweep = evaluate_design(stored, store, meter=budget)
        refused = [[index, reason] for index, reason in sweep.refused]
    except EvaluationBudgetExceeded as exceeded:
        sweep, refused = None, [["sweep", str(exceeded)]]
    return {"model_id": model_id, "sampler": sampler, "fidelity": design.fidelity, "seed": seed,
            "n": design.n, "dims": design.dims, "inputs": [f.name for f in case(model_id).contract.inputs],
            "metrics": design.metrics.to_dict(), "budget": design.budget.to_dict(),
            "points_charged": design.points_charged, "evaluations_spent": budget.count,
            "design_id": stored.design_id, "digest": stored.digest(),
            "reproducible": again.digest() == stored.digest(), "charged": sweep.charged if sweep else 0,
            "runs_stored": len(sweep.runs) if sweep else 0, "refused": refused,
            "seconds": round(time.perf_counter() - started, 3)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results" / "e15")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    designs = args.out / "designs"
    designs.mkdir(exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="e15-02-store-") as scratch:
        report = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "provenance": provenance(), "evaluations_per_case": EVALUATIONS_PER_CASE,
                  "cases": [record_case(m, s, args.seed, ArtifactStore(Path(scratch) / m), designs)
                            for m, s in CASES]}
    report["totals"] = {"evaluations_charged": sum(c["points_charged"] for c in report["cases"]),
                        "evaluations_spent": sum(c["evaluations_spent"] for c in report["cases"]),
                        "runs_stored": sum(c["runs_stored"] for c in report["cases"]),
                        "refused": sum(len(c["refused"]) for c in report["cases"]),
                        "reproducible": all(c["reproducible"] for c in report["cases"])}
    (args.out / "e15_02_initial_designs.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")

    for record in report["cases"]:
        m = record["metrics"]
        print(f"{record['model_id']:28} {record['sampler']:11} n={record['n']:<3} "
              f"min_d={m['min_distance']:.5f} D*={m['discrepancy']:.5f} "
              f"charged={record['points_charged']:3} spent={record['evaluations_spent']:3} "
              f"refused={len(record['refused']):2} reproducible={record['reproducible']}")
    print(f"totals: {report['totals']}")
    print(f"wrote {args.out / 'e15_02_initial_designs.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
