"""E17-08 (task #520): Poincare section campaign -- the reproducible
benchmark datasets behind the acceptance criteria.

Three artifacts land in the output directory:

* ``section_c3p1_grid.json``  -- a fixed-C = 3.1 return map on y = 0 with
  vy > 0, a full (x, vx) grid, one trajectory per non-evanescent cell.
  Between C(L2) = 3.1842 and C(L3) = 3.0242 (E17-05 critical values) this
  is the classical picture: KAM islands inside a chaotic sea, with the
  per-return tangent growth carried per point as the stability colour.
* ``section_c3p1_manifold.json`` -- the four invariant-manifold legs of
  the certified E17-02 L2 planar Lyapunov orbit on the same plane, at the
  orbit's own Jacobi constant: the homoclinic-tangle layer.
* ``summary.json`` -- run ledger: timings, measured plane-residual and
  Jacobi-preservation bounds, artifact hashes, the exact command.

Every number the acceptance criteria ask for is a MEASURED ledger inside
the artifacts (the loaders recompute it), not a claim in this file. The
grid is embarrassingly parallel through ``build_grid_dataset(run_batch=...)``
-- ``--jobs N`` runs the cells on a process pool; the artifact is
deterministic in the cell index, so the job count never moves a byte.

    PYTHONPATH=src python benchmarks/bench_e17_08_poincare_sections.py \
        --jobs 16 -o benchmarks/results/e17-08

(~2 min at 24 jobs on the full grid, 120 TU arcs; --quick for a smoke
layout; --manifold-only rebuilds the manifold layer against the committed
grid. Then render the charts with --render-only from the artifacts.)"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

C_GRID = 3.1
ESCAPE_R_DU = 20.0
LYAPUNOV_STATE = (1.155582160281891, 0.0, 0.0, 0.0, 0.000542318275776, 0.0)
LYAPUNOV_PERIOD_TU = 3.373258537923
C_ORBIT = 3.184163177674

_MODEL = None


def _model():
    global _MODEL
    if _MODEL is None:
        from orbitopt.astro.cr3bp import CR3BPModel
        from orbitopt.astro.multibody import system_from_preset
        _MODEL = CR3BPModel(system_from_preset("earth-moon"))
    return _MODEL


def _batch(args):
    """Worker: integrate one batch of grid cells; the model is built per
    process, the plane crosses the pool as a document."""
    from orbitopt.astro.poincare import SectionPlane, integrate_section_map
    model, plane, pairs, cfg = args
    plane = SectionPlane.from_document(plane, "worker")
    return [integrate_section_map(
        model, ic, plane, trajectory_id=f"grid_{k:05d}", group="grid",
        deviation_index=k, max_returns=cfg["max_returns"],
        max_time_tu=cfg["max_time_tu"], escape_radius_du=cfg["escape"])
        for k, ic in pairs]


def _run_batch_factory(cfg, jobs):
    plane_doc = {"axis": "y", "offset_du": 0.0, "direction": 1}
    if jobs <= 1:
        return lambda pairs: _batch((_model(), plane_doc, pairs, cfg))
    from concurrent.futures import ProcessPoolExecutor

    def run(pairs):
        chunks = [pairs[i::jobs] for i in range(jobs)]
        with ProcessPoolExecutor(jobs) as pool:
            out = []
            for part in pool.map(
                    _batch, [(_model(), plane_doc, c, cfg)
                             for c in chunks if c]):
                out.extend(part)
        return out
    return run


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              cwd=REPO, capture_output=True, text=True,
                              timeout=10).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--out", default=str(REPO / "benchmarks" /
                                              "results" / "e17-08"))
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--quick", action="store_true",
                    help="smoke layout: 8x6 grid, 20 TU, 25 returns")
    ap.add_argument("--render-only", action="store_true",
                    help="re-render the PNG charts from existing artifacts")
    ap.add_argument("--no-render", action="store_true",
                    help="skip the chart pass (hosts without Qt)")
    ap.add_argument("--manifold-only", action="store_true",
                    help="regenerate the manifold artifact and its summary "
                         "fields; the existing grid artifact is read, not rebuilt")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if not args.render_only:
        model = _model()
        from orbitopt.astro.poincare import (SectionPlane,
                                             build_grid_dataset,
                                             manifold_section_dataset,
                                             PoincareSectionDataset)
        from orbitopt.astro.multibody import Provenance
        plane = SectionPlane("y", 0.0, 1)
        if args.quick:
            xs = [0.10 + 0.11 * i for i in range(8)]
            vxs = [-0.75 + 0.3 * i for i in range(6)]
            cfg = {"max_returns": 25, "max_time_tu": 20.0,
                   "escape": ESCAPE_R_DU}
        else:
            n_x, n_v = 30, 24
            xs = [0.10 + (0.86 - 0.10) * i / (n_x - 1) for i in range(n_x)]
            vxs = [-0.75 + 1.5 * i / (n_v - 1) for i in range(n_v)]
            cfg = {"max_returns": 80, "max_time_tu": 120.0,
                   "escape": ESCAPE_R_DU}
        if args.manifold_only:
            from orbitopt.astro.poincare import read_json_dataset
            grid = read_json_dataset(out / "section_c3p1_grid.json")
        else:
            t0 = time.time()
            grid = build_grid_dataset(
                model, plane, C_GRID, xs, vxs,
                max_returns=cfg["max_returns"], max_time_tu=cfg["max_time_tu"],
                escape_radius_du=ESCAPE_R_DU, run_batch=_run_batch_factory(
                    cfg, max(1, args.jobs)),
                provenance=Provenance("benchmarks/bench_e17_08_poincare_sections.py",
                                      notes=f"git {git_sha()}, jobs {args.jobs}"))
            grid_s = time.time() - t0
            grid.write_json(out / "section_c3p1_grid.json")
        t0 = time.time()
        legs = manifold_section_dataset(
            model, LYAPUNOV_STATE, LYAPUNOV_PERIOD_TU, plane=plane,
            epsilon=1.0e-6, max_time_tu=80.0, escape_radius_du=ESCAPE_R_DU)
        from orbitopt.astro.cr3bp import CR3BPIntegrator
        manifold = PoincareSectionDataset(
            system_id="earth-moon", mu=model.mu, plane=plane,
            jacobi_c=C_ORBIT,
            integrator=CR3BPIntegrator(rtol=1e-13, atol=1e-14).integrator_spec,
            trajectories=tuple(legs), escape_radius_du=ESCAPE_R_DU,
            max_time_tu=80.0, max_returns=100000, track_deviation=False,
            provenance=Provenance("benchmarks/bench_e17_08_poincare_sections.py",
                                  notes=f"git {git_sha()}"))
        manifold_s = time.time() - t0
        manifold.write_json(out / "section_c3p1_manifold.json")

        def _ledger(ds):
            return {"n_trajectories": len(ds.trajectories),
                    "n_points": ds.n_points,
                    "max_plane_residual": ds.max_plane_residual,
                    "max_jacobi_deviation": ds.max_jacobi_deviation,
                    "terminations": {t: sum(1 for x in ds.trajectories
                                            if x.terminate == t)
                                     for t in ("returns_complete", "max_time",
                                              "escape", "guard_trip")
                                     if any(x.terminate == t
                                            for x in ds.trajectories)}}

        def _sha(p):
            return hashlib.sha256(p.read_bytes()).hexdigest()

        manifold_doc = {"jacobi_c": C_ORBIT, "seconds": round(manifold_s, 1),
                        "file": "section_c3p1_manifold.json",
                        "sha256": _sha(out / "section_c3p1_manifold.json"),
                        **_ledger(manifold)}
        if args.manifold_only:
            # the grid block and run header stay the grid run's; the
            # manifold block records the commit that regenerated it
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            summary["manifold"] = {**manifold_doc, "git_sha": git_sha()}
        else:
            summary = {
                "campaign": "e17-08-poincare-sections",
                "git_sha": git_sha(),
                "quick": bool(args.quick),
                "jobs": max(1, args.jobs),
                "plane": plane.to_document(),
                "grid": {"jacobi_c": C_GRID, "grid": [len(xs), len(vxs)],
                         "seconds": round(grid_s, 1),
                         "file": "section_c3p1_grid.json",
                         "sha256": _sha(out / "section_c3p1_grid.json"),
                         **_ledger(grid)},
                "manifold": manifold_doc,
            }
        summary["acceptance"] = {
            "plane_residual_bound": 1e-12,
            "plane_residual_measured": max(grid.max_plane_residual,
                                           manifold.max_plane_residual),
            "jacobi_preserved_across_points": max(
                grid.max_jacobi_deviation,
                manifold.max_jacobi_deviation)}
        (out / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n",
            encoding="utf-8")
        print(json.dumps(summary, indent=2))

    if args.no_render:
        return 0
    # charts: rendered from the SEALED artifacts, never from live state
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from orbitopt.astro.poincare import read_json_dataset
    from orbitopt.viz.poincare import (PoincareSectionChart,
                                       PoincareSectionChart3D)
    app = QApplication.instance() or QApplication([])  # noqa: F841
    for name in ("section_c3p1_grid.json", "section_c3p1_manifold.json"):
        ds = read_json_dataset(out / name)
        tag = "grid" if "grid" in name else "manifold"
        modes = ("branch",) if tag != "grid" else \
            (("deviation", "escape_time")
             if any(t.terminate == "escape" for t in ds.trajectories)
             else ("deviation",))
        for mode in modes:
            w = PoincareSectionChart(ds, color_mode=mode)
            w.resize(1100, 760)
            w.grab().toImage().save(str(out / f"poincare_{tag}_{mode}.png"))
        if tag == "grid":
            w3 = PoincareSectionChart3D(ds)
            w3.resize(900, 640)
            w3.grab().toImage().save(str(out / "poincare_grid_3d.png"))
        print(f"rendered {tag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
