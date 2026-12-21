"""E19-05 benchmark: fidelity tradeoffs versus a fixed higher-fidelity baseline.

Publishes ``benchmarks/results/e19-05/fidelity-tradeoffs.json``: median
runtime, propagation count, and selection error (false positives /
negatives, false-feasible, rank displacement, baseline-cost regret) for
screen-only and top-k promotion arms against a baseline that propagates
every candidate, plus the validity envelope of a deterministically
perturbed propagator.

Everything here is synthetic and declared as such: the candidate grid's
screened quantities and the ``SyntheticHighFidelityPropagator`` shifts are
deterministic formulas over departure epoch and time-of-flight, not
ephemerides or dynamics. The artifact therefore measures the *harness*
in ``orbitopt.astro.fidelity`` -- how much selection error a cheaper tier
buys for its runtime -- and must not be quoted as a physical claim about
Earth-Mars transfers. Swap in a real propagator to get a physical one.

Run: ``PYTHONPATH=src python3 benchmarks/bench_e19_05_fidelity_tradeoffs.py``
"""
from __future__ import annotations

import json
import math
import platform
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from orbitopt.astro.fidelity import FidelityArm, ValidityCriteria, benchmark_fidelity
from orbitopt.astro.screening import FIDELITY_HIGH, PropagationResult
from orbitopt.astro.transfer import Epoch, TransferCandidate, preset_request

OUT = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "e19-05" / "fidelity-tradeoffs.json"


def build_candidates() -> list[TransferCandidate]:
    """91 screened candidates: departure every 14 d, TOF 150..300 d step 25."""
    candidates = []
    for dep_index in range(13):
        departure = Epoch(Epoch.from_iso_utc("2026-09-01").mjd2000_utc + 14.0 * dep_index)
        d = 14.0 * dep_index
        for tof in range(150, 301, 25):
            candidates.append(TransferCandidate(
                candidate_id=f"cand-d{dep_index:02d}-t{tof}",
                request_id="earth-mars",
                departure_epoch=departure,
                tof_days=float(tof),
                departure_vinf_km_s=3.4 + 0.7 * math.sin(d / 23.0 + tof / 180.0)
                + 0.8 * math.sin(d / 9.0) + 0.0015 * (tof - 220.0),
                arrival_vinf_km_s=2.9 + 0.5 * math.cos(tof / 40.0 + d / 31.0),
                delta_v_km_s=0.08 + 0.0004 * (tof - 150),
                arrival_periapsis_km=3889.5 + 180.0 * math.sin(d / 17.0 - tof / 90.0)))
    return candidates


class SyntheticHighFidelityPropagator:
    """Fixed higher-fidelity baseline: screened values shifted deterministically.

    The shifts (up to ~1.2 km/s in V-inf, ~2.2 d in TOF, ~90 km in
    periapsis) are large enough to reorder the screened ranking and to
    push some screened-feasible arcs over a binding constraint, which is
    what makes the tradeoff measurable. Not a physical model.
    """

    def propagate(self, candidate, request):
        d = candidate.departure_epoch.mjd2000_utc - Epoch.from_iso_utc("2026-09-01").mjd2000_utc
        tof = candidate.tof_days
        return PropagationResult(
            fidelity=FIDELITY_HIGH, model="synthetic-high-fidelity", converged=True,
            departure_epoch=candidate.departure_epoch,
            tof_days=tof + 2.2 * math.sin(tof / 27.0 + d / 19.0),
            departure_vinf_km_s=max(0.1, candidate.departure_vinf_km_s + 1.2 * math.sin(tof / 27.0 + d / 19.0)),
            arrival_vinf_km_s=max(0.1, candidate.arrival_vinf_km_s + 0.8 * math.cos(tof / 31.0 - d / 23.0)),
            delta_v_km_s=max(0.0, candidate.delta_v_km_s + 0.02 * math.sin(tof / 19.0)),
            arrival_periapsis_km=max(1.0, candidate.arrival_periapsis_km + 90.0 * math.sin(d / 13.0 - tof / 71.0)))


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def main() -> int:
    report = benchmark_fidelity(
        preset_request(), build_candidates(), propagator=SyntheticHighFidelityPropagator(),
        arms=[FidelityArm("screen-only", kind="screen_only", max_promoted=5),
              FidelityArm("top-1", max_promoted=1),
              FidelityArm("top-3", max_promoted=3),
              FidelityArm("top-5", max_promoted=5),
              FidelityArm("top-10", max_promoted=10)],
        max_promoted=5, repetitions=3,
        validity_scales=[0.25 * i for i in range(9)],
        validity_criteria=ValidityCriteria())
    envelope = report.validity_envelope
    document = {
        "generated": {
            "generated_by": "benchmarks/bench_e19_05_fidelity_tradeoffs.py",
            "git_commit": _git_commit(),
            "python": platform.python_version(),
            "synthetic": True,
            "note": "candidate quantities and propagator shifts are deterministic "
                    "formulas, not ephemerides or dynamics; see the script docstring",
        },
        "protocol": {
            "baseline": "propagate every candidate with SyntheticHighFidelityPropagator, "
                        "re-assess, rank by propagated C3, promote top 5",
            "arms": "screen-only and top-k promotion through the same propagator",
            "runtime": "median wall time over 3 repetitions, single process",
            "envelope": "PerturbedPropagator error_scale sweep against the same fixed baseline; "
                        "valid_scales is the contiguous prefix passing the criteria",
        },
        "report": report.to_document(),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(document, indent=1, allow_nan=False) + "\n", encoding="utf-8")
    b = report.baseline
    print(f"baseline: {b.n_propagations} propagations, median {b.runtime_s:.4f} s, "
          f"promoted {list(b.promoted)}")
    for arm in report.arms:
        print(f"{arm.arm.name:12s} {arm.n_propagations:3d} propagations  "
              f"median {arm.runtime_s:.4f} s  speedup {arm.speedup_vs_baseline}  "
              f"promoted {list(arm.promoted)}  FP={list(arm.false_positives)} "
              f"FN={list(arm.false_negatives)} false_feasible={list(arm.false_feasible)} "
              f"regret_rel={arm.best_cost_regret_rel} exact={arm.selection_exact}")
    if envelope is not None:
        print(f"validity envelope: max_valid_scale={envelope.max_valid_scale} "
              f"valid_scales={list(envelope.valid_scales)}")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
