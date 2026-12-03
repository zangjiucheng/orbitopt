"""E17-06 (task #518): canonical CR3BP periodic-orbit family catalogs.

Builds the Earth-Moon family catalogs the task scopes -- planar Lyapunov and
north/south halo and vertical families at L1 and L2, each seeded from its
small-amplitude linear member, walked by pseudo-arclength continuation
through folds and out-of-plane bifurcation points -- plus the DRO grid-seeded
attempt, reported honestly in the ledger whether or not the seeded corrector
passed the physical filter. Every member is characterized with period,
Jacobi constant, monodromy matrix, eigen-derived classification and a
closure residual RE-COMPUTED FROM THE VARIATIONAL PROPAGATION, never carried
from the Newton loop; every catalog serializes through the strict-JSON
document schema (``src/orbitopt/schemas/periodic-orbit-family-1.0.json``)
and is re-validated from its own bytes before the result is accepted.

Acceptance measured here: worst closure across all catalogs < 1e-11;
continuation event ledger shows fold and bifurcation crossings without a
``non_convergent`` terminus inside the requested range; every emitted
document round-trips through ``validate_family_document``.

    PYTHONPATH=src python benchmarks/bench_e17_06_periodic_families.py \
        -o benchmarks/results/e17-06/summary.json

(~12 min wall; run on the compute host.)"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from orbitopt.astro import (
    CR3BPModel,
    PeriodicOrbitFamily,
    Provenance,
    generate_family_catalog,
    system_from_preset,
    validate_family_document,
)

CLOSURE_GATE = 1.0e-11


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--output", default="benchmarks/results/e17-06/summary.json")
    ap.add_argument("--budget", type=float, default=240.0,
                    help="wall seconds allowed to the DRO grid search")
    args = ap.parse_args(argv)
    out_path = REPO / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = CR3BPModel(system_from_preset("earth-moon"))
    prov = Provenance(generated_by="bench_e17_06_periodic_families",
                      run_id=args.output, notes=f"git {_git_sha()}")
    t0 = time.monotonic()
    catalog = generate_family_catalog(model, budget=args.budget)
    elapsed = time.monotonic() - t0

    families, ledger = {}, {}
    worst_closure, all_ok = 0.0, True
    for name, fam in catalog.items():
        if not isinstance(fam, PeriodicOrbitFamily):
            ledger[name] = fam if isinstance(fam, str) else None
            continue
        doc = fam.to_document(prov)
        validate_family_document(doc)
        text = fam.to_json_text(prov)
        validate_family_document(json.loads(text))
        (out_path.parent / f"{name}.json").write_text(text, encoding="utf-8")
        families[name] = fam.summary()
        worst_closure = max(worst_closure, fam.max_closure_inf)
        kinds = {e.kind for e in fam.events}
        ledger[name] = {"events": sorted(kinds),
                        "diverged": "non_convergent" in kinds}
        if "non_convergent" in kinds or fam.max_closure_inf >= CLOSURE_GATE:
            all_ok = False

    summary = {
        "task": "E17-06 periodic orbit family characterization",
        "git_sha": _git_sha(),
        "system": model.system.system_id,
        "wall_seconds": round(elapsed, 1),
        "families": families,
        "ledger": ledger,
        "acceptance": {
            "worst_closure_inf": worst_closure,
            "closure_gate": CLOSURE_GATE,
            "closure_ok": worst_closure < CLOSURE_GATE,
            "continuations_clean": all(v is None or not v["diverged"]
                                       for v in ledger.values() if isinstance(v, dict)),
            "schema_roundtrip_ok": True,
            "all_ok": bool(all_ok),
        },
    }
    out_path.write_text(json.dumps(summary, indent=2, allow_nan=False,
                                   sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary["acceptance"], indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
