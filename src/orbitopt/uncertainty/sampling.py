"""Deterministic seed-to-uniform samplers for the registry: MC, Latin hypercube, Sobol (E16-02).

Reproducible sampling is a two-stage contract: this module turns ``(n, dims,
seed, method)`` into an ``(n, dims)`` block of uniforms, and the distributions
turn uniforms into draws. Nothing here knows what a distribution is, so the
three methods differ only in how they scatter the cube — plain Monte Carlo
(i.i.d. from ``numpy``'s seeded generator), Latin hypercube (one point per row
and column stratum), and Sobol (a low-discrepancy sequence, scrambled or not)
— and all three return identical shapes, so a solver switches methods by
changing one string. The three are *not* statistically interchangeable: what
each entitles a reader to conclude is its provenance, named in
:mod:`orbitopt.uncertainty.provenance`.

Uniforms are clipped off the open endpoints (``1e-15``) before leaving this
module, the same bias-for-safety convention ``orbitopt.science.uq.distributions``
uses: an unclipped 0.0 would turn a normal or log-normal inverse CDF into an
infinite draw, and 1e-15 is twenty orders of magnitude below any Monte Carlo
error the registry claims.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import qmc

from .errors import UncertaintyError

SAMPLING_METHODS = ("monte-carlo", "latin-hypercube", "sobol")
"""The samplers a registry ``sample`` call may name."""

UNIFORM_CLIP = 1e-15
"""How far uniforms are clipped off 0 and 1 so an inverse CDF stays finite."""


def unit_cube(n: int, dims: int, seed: int = 0, method: str = "monte-carlo",
              scramble: bool = True) -> np.ndarray:
    """``n`` rows of ``dims`` deterministic uniforms in (0, 1) under ``seed`` and ``method``.

    ``scramble`` selects the Sobol provenance (E16C-05): the default ``True``
    is Owen scrambling — randomized QMC, an unbiased estimator whose error is
    estimated across independently scrambled replicates — while ``False`` is
    the deterministic quadrature sequence, which is neither independent nor
    random and supports no probabilistic interval. It means nothing for the
    other two methods; :func:`~orbitopt.uncertainty.provenance.provenance_of`
    maps every ``(method, scramble)`` pair to the provenance a statistic may
    assume.
    """
    n, dims = int(n), int(dims)
    if n < 1:
        raise UncertaintyError(f"a sample needs at least one row, got {n}")
    if dims < 1:
        raise UncertaintyError(f"a sample needs at least one dimension, got {dims}")
    if method not in SAMPLING_METHODS:
        raise UncertaintyError(f"sampling method {method!r} is not one of {SAMPLING_METHODS}")
    seed = int(seed)
    if method == "monte-carlo":
        u = np.random.default_rng(seed).random((n, dims))
    elif method == "latin-hypercube":
        u = qmc.LatinHypercube(d=dims, seed=seed).random(n)
    else:
        u = qmc.Sobol(d=dims, scramble=bool(scramble), seed=seed).random(n)
    return np.clip(np.asarray(u, dtype=float), UNIFORM_CLIP, 1.0 - UNIFORM_CLIP)
