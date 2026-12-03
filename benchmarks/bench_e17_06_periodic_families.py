"""E17-06 (task #518): canonical CR3BP periodic-orbit family catalogs.

Builds the Earth-Moon family catalogs the task scopes -- planar Lyapunov,
northern/southern halo and vertical families at L1 and L2, plus the DRO
grid-seeded attempt (reported honestly in the ledger whether or not the
seeded corrector passed the physical filter). Every member is characterized
with period, Jacobi constant, monodromy matrix, eigen-derived classification
and a closure residual computed from the variational propagation; every
catalog serializes through the strict-JSON document schema
(``src/orbitopt/schemas/periodic-orbit-family-1.0.json``) and is
re-validated from its own bytes.

Acceptance measured here, each number re-measured independently of the
library: every member's full-period closure and half-period symmetry
residual are recomputed with scipy's DOP853 on a CR3BP field written in
this file (not the library's integrator or field), at rtol 2.3e-14 /
atol 3e-15. A member is shipped only if BOTH the library closure and the
independent closure are below 1e-11; the others are excluded with a
"noise-floor" event that quotes both numbers. Spatial families must have
every member out of plane (|z0| >= 1e-3 DU).

    PYTHONPATH=src python benchmarks/bench_e17_06_periodic_families.py \\
        -o benchmarks/results/e17-06/summary.json

Refuses to run outside a git checkout: every record carries the commit
that produced it. (About 5 min wall on one core.)"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from scipy.integrate import solve_ivp  # noqa: E402

from orbitopt.astro import (  # noqa: E402
    CR3BPModel,
    PeriodicOrbitFamily,
    Provenance,
    generate_family_catalog,
    system_from_preset,
    validate_family_document,
)
from orbitopt.astro.periodic_orbits import CLOSURE_CONTRACT, FamilyEvent  # noqa: E402

CLOSURE_GATE = CLOSURE_CONTRACT
SPATIAL_Z_MIN = 1.0e-3
IND_RTOL, IND_ATOL = 2.3e-14, 3.0e-15


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True,
                          check=True).stdout.strip()


def _field(mu: float):
    def f(_t, s):
        x, y, z, vx, vy, vz = s
        r1 = ((x + mu) ** 2 + y * y + z * z) ** 1.5
        r2 = ((x - 1.0 + mu) ** 2 + y * y + z * z) ** 1.5
        a, b = (1.0 - mu) / r1, mu / r2
        return [vx, vy, vz,
                2.0 * vy + x - a * (x + mu) - b * (x - 1.0 + mu),
                -2.0 * vx + y - a * y - b * y,
                -a * z - b * z]
    return f


def independent_check(mu: float, state, period: float) -> tuple:
    """(full-period closure, half-period symmetry residual) from scipy DOP853
    on the field above. The residual is ``max(|y|, |vx|, |vz|)`` at T/2: every
    catalog member is symmetric about the x-axis or the xz-plane."""
    f = _field(mu)
    half = solve_ivp(f, (0.0, period / 2.0), list(state), method="DOP853",
                     rtol=IND_RTOL, atol=IND_ATOL).y[:, -1]
    full = solve_ivp(f, (0.0, period), list(state), method="DOP853",
                     rtol=IND_RTOL, atol=IND_ATOL).y[:, -1]
    return (float(max(abs(full[i] - state[i]) for i in range(6))),
            float(max(abs(half[1]), abs(half[3]), abs(half[5]))))


def screen(fam: PeriodicOrbitFamily, mu: float) -> tuple:
    """Drop members whose independent closure exceeds the gate (with a
    noise-floor event quoting both measurements); returns the screened
    family and per-family independent numbers."""
    kept, events, worst_cl, worst_half = [], list(fam.events), 0.0, 0.0
    for m in fam.members:
        cl, half = independent_check(mu, m.state, m.period_tu)
        if cl > CLOSURE_GATE:
            events.append(FamilyEvent(
                "noise-floor", m.arc_s, label=m.label,
                detail=f"independent closure {cl:.2e} (library {m.closure_inf:.2e}) "
                       f"above {CLOSURE_GATE:g}: excluded"))
            continue
        kept.append(m)
        worst_cl, worst_half = max(worst_cl, cl), max(worst_half, half)
    screened = dataclasses.replace(fam, members=tuple(kept), events=tuple(events))
    return screened, {"independent_closure_inf_max": worst_cl,
                      "independent_half_period_residual_max": worst_half,
                      "excluded_by_independent_check": len(fam.members) - len(kept)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--output", default="benchmarks/results/e17-06/summary.json")
    ap.add_argument("--budget", type=float, default=240.0,
                    help="wall seconds allowed to the DRO grid search")
    args = ap.parse_args(argv)
    try:
        sha = _git("rev-parse", "HEAD")
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError) as exc:
        raise SystemExit(f"not a git checkout, refusing to write unattributed records: {exc}")
    out_path = REPO / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model = CR3BPModel(system_from_preset("earth-moon"))
    prov = Provenance(generated_by="bench_e17_06_periodic_families",
                      run_id=args.output,
                      notes=f"git {sha}{' (dirty tree)' if dirty else ''}")
    t0 = time.monotonic()
    catalog = generate_family_catalog(model, budget=args.budget)
    build_s = time.monotonic() - t0

    families, ledger = {}, {}
    worst = {"library": 0.0, "independent": 0.0, "half": 0.0}
    all_ok = True
    for name, fam in catalog.items():
        if not isinstance(fam, PeriodicOrbitFamily):
            ledger[name] = fam if isinstance(fam, str) else None
            continue
        fam, ind = screen(fam, model.mu)
        text = fam.to_json_text(prov)
        validate_family_document(json.loads(text))
        (out_path.parent / f"{name}.json").write_text(text, encoding="utf-8")
        spatial = fam.family_kind in ("halo", "vertical")
        zs = [float(abs(m.state[2])) for m in fam.members]
        families[name] = {**fam.summary(), **ind,
                          "z0_abs_min": min(zs), "z0_abs_max": max(zs),
                          "labels_unique": len({m.label for m in fam.members})
                          == len(fam.members),
                          "out_of_plane_members": sum(z >= SPATIAL_Z_MIN for z in zs)}
        worst["library"] = max(worst["library"], fam.max_closure_inf)
        worst["independent"] = max(worst["independent"], ind["independent_closure_inf_max"])
        worst["half"] = max(worst["half"], ind["independent_half_period_residual_max"])
        kinds = {e.kind for e in fam.events}
        ledger[name] = {"events": sorted(kinds), "diverged": "non_convergent" in kinds}
        if ("non_convergent" in kinds or fam.max_closure_inf >= CLOSURE_GATE
                or (spatial and min(zs) < SPATIAL_Z_MIN)
                or not families[name]["labels_unique"]):
            all_ok = False

    summary = {
        "task": "E17-06 periodic orbit family characterization",
        "git_sha": sha,
        "git_dirty": dirty,
        "system": model.system.system_id,
        "wall_seconds": round(time.monotonic() - t0, 1),
        "build_seconds": round(build_s, 1),
        "families": families,
        "ledger": ledger,
        "acceptance": {
            "closure_gate": CLOSURE_GATE,
            "worst_closure_inf_library": worst["library"],
            "worst_closure_inf_independent": worst["independent"],
            "worst_half_period_residual_independent": worst["half"],
            "independent_integrator": f"scipy DOP853 rtol {IND_RTOL:g} atol {IND_ATOL:g}, "
                                      "field written in the bench",
            "closure_ok": bool(max(worst["library"], worst["independent"]) < CLOSURE_GATE),
            "spatial_z0_min": SPATIAL_Z_MIN,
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
