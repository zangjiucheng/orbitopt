"""E18-06: bounded robust design comparison on the frozen E18-01 case.

Runs :func:`orbitopt.cislunar.comparison.compare_candidates` with its
defaults (5x5 E18-03 grid, 16 seeded E15 LHS execution-error scenarios in a
+-0.001 VU box, CVaR-0.9 risk-aware score) and writes the digest-sealed
``comparison.json``. Qualification is only what the independent E18-05
verification supports; see ``orbitopt.cislunar.comparison``.

    PYTHONPATH=src python benchmarks/bench_e18_06_robust_comparison.py
"""
from __future__ import annotations

import sys
from pathlib import Path

from orbitopt.cislunar.comparison import compare_candidates, write_comparison_report

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "benchmarks" / "results" / "e18-06"


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--out", type=Path, default=OUT_DIR)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scenario-n", type=int, default=16)
    args = parser.parse_args(argv)
    from orbitopt.cislunar.comparison import ComparisonConfig

    report = compare_candidates(comparison_config=ComparisonConfig(
        seed=args.seed, scenario_n=args.scenario_n))
    path = write_comparison_report(report, args.out)
    for arm in report.arms:
        print(f"{arm['kind']:<12} x={arm['x']} "
              f"qualification={arm['qualification']['status']} "
              f"verdicts={arm['qualification']['verdicts']}")
    print(f"same_candidate={report.comparison['same_candidate']}")
    print(f"wrote {path} (digest {report.digest})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
