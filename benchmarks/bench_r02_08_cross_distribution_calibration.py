"""R02-08 (task #623): cross-distribution calibration acceptance gate.

Demonstrates the frozen gate in
:mod:`orbitopt.flightlab.recovery.cross_distribution` on a synthetic
forecaster whose true success probability is known analytically, so
the expected calibration error is a property of the forecaster, not of
a physics model. Five generating distributions are graded: the
reference (``gaussian``, mean 0, sd 1) and one cross-distribution per
required shift axis -- mean (mean 0.4), variance (sd 1.6), tail
(10% sd-3 mixture), and correlation (latent correlation 0.7).

Two forecasters run through the same frozen protocol:

* ``calibrated`` predicts the true probability. It must pass every
  cross-distribution.
* ``overconfident`` inflates the prediction (``min(1, 1.3p + 0.08)``).
  It must fail every cross-distribution -- the negative control that
  proves the gate discriminates, in the same sense R02-05's impostor
  candidates prove its bounds do.

Writes ``benchmarks/results/r02-08-cross-distribution/report.json``.
Exits non-zero unless the calibrated forecaster passes and the
overconfident one fails.

    PYTHONPATH=src python benchmarks/bench_r02_08_cross_distribution_calibration.py
"""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from orbitopt.flightlab.recovery.cross_distribution import (  # noqa: E402
    DistributionSpec,
    evaluate_cross_distribution_gate,
    frozen_protocol,
)

SEED = 20261221
N_PER_DISTRIBUTION = 800
REFERENCE = "reference-gaussian"

DISTRIBUTIONS: dict[str, DistributionSpec] = {
    REFERENCE: DistributionSpec(REFERENCE, "gaussian", "none",
                                (("mean", 0.0), ("sd", 1.0))),
    "mean-shifted": DistributionSpec("mean-shifted", "gaussian", "mean",
                                     (("mean", 0.4), ("sd", 1.0))),
    "variance-shifted": DistributionSpec("variance-shifted", "gaussian", "variance",
                                         (("mean", 0.0), ("sd", 1.6))),
    "tail-heavy": DistributionSpec("tail-heavy", "gaussian-mixture", "tail",
                                   (("mean", 0.0), ("sd", 1.0), ("tail_sd", 3.0),
                                    ("tail_weight", 0.1))),
    "correlated": DistributionSpec("correlated", "bivariate-gaussian", "correlation",
                                   (("mean", 0.0), ("sd", 1.0), ("rho", 0.7))),
}


def _logistic(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _latent(rng: random.Random, name: str) -> float:
    """Draw the latent difficulty under the named distribution."""
    if name == REFERENCE or name == "mean-shifted":
        return rng.gauss(DISTRIBUTIONS[name].parameters[0][1], 1.0)
    if name == "variance-shifted":
        return rng.gauss(0.0, 1.6)
    if name == "tail-heavy":
        return rng.gauss(0.0, 3.0) if rng.random() < 0.1 else rng.gauss(0.0, 1.0)
    if name == "correlated":
        u, v = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
        return 0.7 * u + math.sqrt(1.0 - 0.7 ** 2) * v
    raise KeyError(name)


def generate_pairs(overconfident: bool) -> dict[str, list[tuple[float, float]]]:
    """(prediction, outcome) pairs per distribution, one seeded stream."""
    rng = random.Random(SEED)
    pairs: dict[str, list[tuple[float, float]]] = {}
    for name in DISTRIBUTIONS:
        rows = []
        for _ in range(N_PER_DISTRIBUTION):
            p_true = _logistic(-0.8 * _latent(rng, name))
            predicted = min(1.0, 1.3 * p_true + 0.08) if overconfident else p_true
            rows.append((predicted, 1.0 if rng.random() < p_true else 0.0))
        pairs[name] = rows
    return pairs


def run(output: Path) -> dict:
    evaluations = {
        "calibrated": evaluate_cross_distribution_gate(
            generate_pairs(overconfident=False), DISTRIBUTIONS, REFERENCE),
        "overconfident": evaluate_cross_distribution_gate(
            generate_pairs(overconfident=True), DISTRIBUTIONS, REFERENCE),
    }
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                             capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        sha = None
    document = {
        "task": "R02-08",
        "format": "orbitopt-r02-08-cross-distribution-calibration-1.0",
        "generated_from_git_sha": sha,
        "seed": SEED,
        "n_per_distribution": N_PER_DISTRIBUTION,
        "protocol": frozen_protocol(),
        "evaluations": evaluations,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n",
                      encoding="utf-8")
    return document


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("-o", "--output",
                    default="benchmarks/results/r02-08-cross-distribution/report.json")
    args = ap.parse_args(argv)
    document = run(REPO / args.output)
    calibrated = document["evaluations"]["calibrated"]
    overconfident = document["evaluations"]["overconfident"]
    print(f"calibrated:    pass={calibrated['pass']} "
          f"ece={[r['ece'] for r in calibrated['per_distribution']]}")
    print(f"overconfident: pass={overconfident['pass']} "
          f"ece={[r['ece'] for r in overconfident['per_distribution']]}")
    if calibrated["pass"] and not overconfident["pass"]:
        return 0
    print("gate demonstration failed: calibrated must pass, overconfident must fail",
          file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
