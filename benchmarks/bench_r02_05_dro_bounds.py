"""R02-05 (task #620): independent DRO bounds against the R02-03 anchor.

Runs :func:`orbitopt.astro.dro_bounds.verify_dro_candidate` on four
candidates, judged against the criteria frozen in
:data:`orbitopt.astro.dro_bounds.DRO_BOUNDS` before any of them runs:

* the published JPL DRO entry itself (its period/Jacobi anchor leg is
  self-referential; its closure, Jacobi recomputation, annulus and
  winding legs are independent);
* the in-house correction of that entry at the JPL mass ratio -- the
  non-trivial case: an in-house state anchored externally;
* a state perturbed by ``1e-6`` DU, which must ``fail``;
* the L2 Lyapunov entry presented as a DRO, which must ``fail`` on the
  physical bounds, not merely miss the anchor.

Writes the verdicts to ``benchmarks/results/r02-05-dro-bounds/report.json``.
Exits non-zero unless the two genuine DROs pass and the two impostors
fail; an ``inconclusive`` verdict on any of them is a failure of the
harness, since every candidate here is decidable.

    PYTHONPATH=src python benchmarks/bench_r02_05_dro_bounds.py

Refuses to run outside a git checkout so the report carries its commit."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from orbitopt.astro import CR3BPModel, correct_planar
from orbitopt.astro.dro_bounds import DRO_BOUNDS, DroCandidate, verify_dro_candidate
from orbitopt.astro.external_cr3bp import jpl_system, load_jpl_catalog


def _contract_jacobi(entry):
    return entry.jacobi_c + entry.mass_ratio * (1.0 - entry.mass_ratio)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True,
                          text=True, check=True).stdout.strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--output",
                    default="benchmarks/results/r02-05-dro-bounds/report.json")
    args = ap.parse_args(argv)
    try:
        sha = _git("rev-parse", "HEAD")
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"not a git checkout, refusing to write an unattributed "
                         f"report: {exc}")
    catalog = load_jpl_catalog()
    dro = catalog.entry("earth-moon-dro")
    model = CR3BPModel(jpl_system(dro))
    corrected = correct_planar(
        model, tuple(v if i in (0, 4) else 0.0 for i, v in enumerate(dro.state)),
        dro.period_tu)
    perturbed = tuple(dro.state[0] + 1.0e-6 if i == 0 else v
                      for i, v in enumerate(dro.state))
    lyapunov = catalog.entry("earth-moon-L2-lyapunov")
    candidates = (
        DroCandidate(state=dro.state, period_tu=dro.period_tu,
                     jacobi_c=_contract_jacobi(dro), mu=dro.mass_ratio,
                     label="published-jpl-dro"),
        DroCandidate(state=corrected.state, period_tu=corrected.period_tu,
                     jacobi_c=corrected.jacobi_c, mu=model.mu,
                     label="in-house-corrected-dro"),
        DroCandidate(state=perturbed, period_tu=dro.period_tu,
                     jacobi_c=_contract_jacobi(dro), mu=dro.mass_ratio,
                     label="perturbed-state"),
        DroCandidate(state=lyapunov.state, period_tu=lyapunov.period_tu,
                     jacobi_c=_contract_jacobi(lyapunov), mu=lyapunov.mass_ratio,
                     label="lyapunov-as-dro"),
    )
    expected = {"published-jpl-dro": "pass", "in-house-corrected-dro": "pass",
                "perturbed-state": "fail", "lyapunov-as-dro": "fail"}
    results = [verify_dro_candidate(c, catalog=catalog) for c in candidates]
    doc = {"task": "R02-05 independent DRO bounds", "generated_from_git_sha": sha,
           "catalog_sha256": catalog.sha256,
           "bounds": {k: getattr(DRO_BOUNDS, k) for k in (
               "independent_closure", "half_period_residual", "jacobi", "nonfree",
               "period", "mu_rel", "r_moon_min", "r_moon_max", "r_earth_min",
               "r_earth_max", "winding_abs", "trajectory_samples")},
           "expected": expected,
           "results": [r.to_document() for r in results]}
    out = REPO / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    ok = True
    for result in results:
        good = result.status == expected[result.label]
        ok = ok and good
        print(f"{'OK ' if good else 'BAD'} {result.label}: {result.status} "
              f"(expected {expected[result.label]}) "
              f"checks={[(c.name, c.status) for c in result.checks]}")
    print(f"wrote {args.output}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
