"""Generate the E20-02 independent gravity reference fixture.

The fixture is produced through a deliberately DIFFERENT pipeline than
``orbitopt.environment.gravity``:

* basis: ``scipy.special.sph_harm_y`` with ``diff_n=1`` -- orthonormal
  complex surface harmonics, which carry the Condon-Shortley phase; the
  ICGEM fully-normalized geodesy Pbar does NOT, so
  ``Y = (-1)^m Pbar e^{im lambda} / (2 sqrt(2 pi))`` (m > 0) or
  ``/ sqrt(4 pi)`` (m = 0), and each geodesy term is the matching
  ``(-1)^m sqrt``-factor times ``Re[(Cbar - i Sbar) Y]``;
* gradient: spherical->Cartesian chain rule implemented independently here,
  cross-checked inside this script against a central finite difference of
  the same generated potential;
* positions are body-fixed (lat/lon/alt), so the fixture is time-free; the
  tests place it on the GCRS at a zero-GMST epoch where body == inertial.

Run from the repo root:  PYTHONPATH=src python scripts/gen_e20_02_reference.py
Requires scipy (not a package dependency).
"""
from __future__ import annotations

import datetime
import json
import math
import os
import sys

import numpy as np
from scipy.special import sph_harm_y

sys.path.insert(0, "src")
from orbitopt.environment.gravity import load_catalog_field  # noqa: E402

LEVELS = ((2, 0), (2, 2), (4, 4), (20, 20), (70, 70))
ALT_KM = (400.0, 1200.0, 2000.0)
LATS = (0.0, 45.0, -89.9, 89.9, 89.99, -45.0, 78.5, -89.99)
LONS = (0.0, 127.3, 311.7)
FD_H_M = 100.0

_CACHE = {}


def _level_arrays(field, trunc):
    key = (field.name, trunc)
    if key not in _CACHE:
        n_max, m_max = trunc
        nn, mm, cs = [], [], []
        for n in range(0, min(n_max, field.n_max) + 1):
            for m in range(0, min(n, m_max) + 1):
                cn, sn = field.c_nm[n][m], field.s_nm[n][m]
                if cn == 0.0 and sn == 0.0:
                    continue
                nn.append(n)
                mm.append(m)
                cs.append((-1.0) ** m
                          * (2.0 * math.sqrt(2.0 * math.pi) if m else math.sqrt(4.0 * math.pi))
                          * complex(cn, -sn))
        _CACHE[key] = (np.array(nn), np.array(mm), np.array(cs))
    return _CACHE[key]


def potential_and_accel(field, trunc, r_body):
    """(U, a_body) via the vectorized sph_harm_y pipeline."""
    n_arr, m_arr, cn_c = _level_arrays(field, trunc)
    x, y, z = r_body
    r = math.sqrt(x * x + y * y + z * z)
    rho = math.sqrt(x * x + y * y)
    lon = math.atan2(y, x)
    theta = math.acos(max(-1.0, min(1.0, z / r)))
    gm, rad = field.gm_m3_s2, field.radius_m
    q = rad / r
    out = sph_harm_y(n_arr, m_arr, theta, lon, diff_n=1)
    val, der_th, der_ph = out[0], out[1][..., 0], out[1][..., 1]
    qpow = q ** n_arr
    term = (cn_c * val).real
    u_sum = float(qpow @ term)
    ur_sum = float((qpow * (n_arr + 1)) @ term)
    utheta_sum = float(qpow @ (cn_c * der_th).real)
    ulon_sum = float(qpow @ (cn_c * der_ph).real)
    u = gm / r * u_sum
    ur = -gm / (r * r) * ur_sum
    utheta = gm / r * utheta_sum
    ulon = gm / r * ulon_sum
    sin_theta, cos_theta = rho / r, z / r
    dr = (x / r, y / r, z / r)
    dt = (cos_theta * math.cos(lon) / r, cos_theta * math.sin(lon) / r, -sin_theta / r)
    dl = (-math.sin(lon) / rho, math.cos(lon) / rho)
    ax = ur * dr[0] + utheta * dt[0] + ulon * dl[0]
    ay = ur * dr[1] + utheta * dt[1] + ulon * dl[1]
    az = ur * dr[2] + utheta * dt[2]
    return u, (ax, ay, az)


def main():
    field = load_catalog_field("EGM2008_70")
    points = []
    worst = 0.0
    for alt in ALT_KM:
        for lat in LATS:
            for lon in LONS:
                phi = math.radians(lat)
                lam = math.radians(lon)
                r = field.radius_m + alt * 1e3
                rb = (r * math.cos(phi) * math.cos(lam), r * math.cos(phi) * math.sin(lam),
                      r * math.sin(phi))
                entry = {"r_body_m": list(rb), "levels": {}}
                for (n, m) in LEVELS:
                    a = potential_and_accel(field, (n, m), rb)[1]
                    anorm = math.sqrt(sum(c * c for c in a))
                    for k in range(3):
                        rp, rm = list(rb), list(rb)
                        rp[k] += FD_H_M
                        rm[k] -= FD_H_M
                        gp = potential_and_accel(field, (n, m), rp)[0]
                        gm_ = potential_and_accel(field, (n, m), rm)[0]
                        worst = max(worst, abs(a[k] - (gp - gm_) / (2 * FD_H_M)) / anorm)
                    entry["levels"][f"{n}x{m}"] = list(a)
                points.append(entry)
    doc = {
        "schema": "orbitopt/e20-02-gravity-reference-1.0",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "field": "EGM2008_70",
        "method": ("scipy sph_harm_y diff_n=1 complex-harmonic basis, converted to ICGEM "
                   "fully-normalized geodesy form (Condon-Shortley phase removed); independent spherical->Cartesian chain "
                   "rule; self-checked against central finite differences of the same "
                   "potential. Independent of orbitopt.environment.gravity (alf_table)."),
        "worst_internal_fd_mismatch_rel_to_accel_norm": worst,
        "points": points,
    }
    os.makedirs("tests/data", exist_ok=True)
    out = "tests/data/e20_02_gravity_reference.json"
    with open(out, "w") as handle:
        json.dump(doc, handle)
    print("wrote", out, len(points), "points; worst internal FD mismatch:", worst)


if __name__ == "__main__":
    main()
