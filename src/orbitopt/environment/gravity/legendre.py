"""Numerically stable fully-normalized associated Legendre functions.

The values follow the Holmes & Featherstone (1991) upward recursions in
fully-normalized (4-pi, ICGEM "fully_normalized") form WITHOUT the
Condon-Shortley phase -- the geodesy convention every ICGEM/EGM2008
coefficient set assumes (Pbar_11 = +sqrt(3) sin(theta)),

    P00 = 1,  P10 = sqrt(3) cos,  Pmm = sqrt((2m+1)/(2m)) sin P(m-1,m-1)
    Pnm = a_nm cos P(n-1,m) - b_nm P(n-2,m),  m < n
    a_nm = sqrt((2n+1)(2n-1) / ((n+m)(n-m)))   (m = 0: sqrt((2n+1)(2n-1))/n)
    b_nm = sqrt((2n+1)(n+m-1)(n-m-1) / ((2n-3)(n+m)(n-m)))

so every value is O(1) from the equator to the pole (no factorials are
formed). The colatitude derivatives are the two-term ladder identities in
the same normalized basis,

    dP(n,0)/dth = -sqrt(n(n+1)/2) P(n,1)
    dP(n,m)/dth = sqrt((n+m)(n-m+1)) * (sqrt(2) if m == 1 else 1) / 2 * P(n,m-1)
                  - sqrt((n+m+1)(n-m)) / 2 * P(n,m+1)          (m >= 1)

which contain no division by sin(theta): each basis value is O(1), so the
derivative stays finite on the axis and no pole-adjacent cancellation can
occur -- the classical (1/sin) d/dth forms do not have this property.
scipy's ``lpmv`` / ``sph_harm_y`` include the Condon-Shortley phase, so
they match these values only after a (-1)^m factor; the convention itself
is pinned by published EGM2008 geoid heights (see
tests/test_e20_02_spherical_harmonic_gravity.py).

This module knows nothing about gravity: it only returns the Legendre
table for a given (n_max, sin(theta), cos(theta)).
"""
from __future__ import annotations

import math


def alf_table(n_max: int, sin_theta: float, cos_theta: float) -> tuple[list, list]:
    """Return ``(P, dP)`` for all orders 0..n of every degree 0..n_max.

    ``P[n][m]`` is the fully-normalized associated Legendre function
    Pbar_nm(theta) and ``dP[n][m]`` its theta derivative, both evaluated
    at sin(theta) / cos(theta). Values are O(1) including at the poles.
    """
    if n_max < 0:
        raise ValueError(f"n_max must be >= 0, got {n_max}")
    c = cos_theta
    s = sin_theta
    p = [[0.0] * (n + 1) for n in range(n_max + 1)]
    dp = [[0.0] * (n + 1) for n in range(n_max + 1)]
    p[0][0] = 1.0
    if n_max >= 1:
        p[1][0] = math.sqrt(3.0) * c
        p[1][1] = math.sqrt(3.0) * s
    for m in range(2, n_max + 1):
        p[m][m] = math.sqrt((2.0 * m + 1.0) / (2.0 * m)) * s * p[m - 1][m - 1]
    for n in range(2, n_max + 1):
        for m in range(0, n):
            a = math.sqrt((2.0 * n + 1.0) * (2.0 * n - 1.0) / ((n + m) * (n - m)))
            t = a * c * p[n - 1][m]
            if n - m >= 2:
                b = math.sqrt((2.0 * n + 1.0) * (n + m - 1.0) * (n - m - 1.0)
                              / ((2.0 * n - 3.0) * (n + m) * (n - m)))
                t -= b * p[n - 2][m]
            p[n][m] = t
    for n in range(1, n_max + 1):
        dp[n][0] = -math.sqrt(0.5 * n * (n + 1.0)) * p[n][1]
    for n in range(1, n_max + 1):
        for m in range(1, n + 1):
            lo = math.sqrt((n + m) * (n - m + 1.0)) * (math.sqrt(2.0) if m == 1 else 1.0) * 0.5
            hi = 0.0
            if m + 1 <= n:
                hi = math.sqrt((n + m + 1.0) * (n - m)) * 0.5
            dp[n][m] = lo * p[n][m - 1] - (hi * p[n][m + 1] if m + 1 <= n else 0.0)
    return p, dp
