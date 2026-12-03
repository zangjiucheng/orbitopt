"""E20-08: physical model error budget across canonical orbital regimes.

Seals benchmarks/results/e20-08/error-budget.json (strict JSON, schema-validated,
provenance-verified). Exits non-zero if the sealed report fails re-audit.

    PYTHONPATH=src python3 benchmarks/bench_e20_08_error_budget.py
    ... --regimes leo-400,geo --days 2 --step-scale 4 --quick-variants
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from orbitopt.environment import error_budget as eb

DEFAULT_OUT = Path(__file__).resolve().parent / "results" / "e20-08" / "error-budget.json"


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--regimes", default=None,
                        help="comma list of regime ids (default: all)")
    parser.add_argument("--variants", default=None,
                        help="comma list of variant ids (default: all)")
    parser.add_argument("--days", type=int, default=None, help="override horizon in days")
    parser.add_argument("--step-scale", type=float, default=1.0,
                        help="multiply each regime's reference step (coarsens everything)")
    parser.add_argument("--quick", action="store_true",
                        help="2 days, 4x step, gravity/drag/srp/third-body subset")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)

    import os
    os.chdir(Path(__file__).resolve().parent.parent)
    regime_ids = args.regimes.split(",") if args.regimes else None
    variant_ids = args.variants.split(",") if args.variants else None
    days = 2 if args.quick and args.days is None else args.days
    if args.quick and variant_ids is None:
        variant_ids = ["gravity-two-body", "gravity-degree-2", "gravity-degree-4", "drag-removed",
                       "drag-usstd1976", "drag-harris-priester", "srp-removed", "srp-full-sun",
                       "srp-cylindrical-shadow", "third-bodies-removed", "step-halved"]
    step_s = None
    if args.step_scale != 1.0:
        if regime_ids is not None and len(regime_ids) == 1:
            step_s = eb.REGIMES_BY_ID[regime_ids[0]].step_s * args.step_scale
        elif args.quick:
            step_s = 100.0 * args.step_scale

    environment = {"generated_by": "benchmarks/bench_e20_08_error_budget.py",
                   "git_commit": _git_commit(), "argv": sys.argv[1:],
                   "python": sys.version.split()[0]}

    t0 = time.monotonic()
    report = eb.build_report(regime_ids, days=days, step_s=step_s,
                             variant_ids=variant_ids, environment=environment)
    elapsed = time.monotonic() - t0

    path = eb.save_report(report, args.out)
    verdict = eb.verify_report(report)
    print(eb.format_budget(report))
    print(f"\nwrote {path} ({path.stat().st_size} bytes) in {elapsed:.0f} s")
    for check in verdict["checks"]:
        print(f"  verify {check['check']}: {'ok' if check['ok'] else 'FAIL'} {check['detail']}")
    return 0 if verdict["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
