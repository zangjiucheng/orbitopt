"""Tiered atmospheric density and drag models (E20-04, epic #504).

Three density regimes, all exposed as first-class force models of the
registry (swappable side by side without touching any propagator), each
carrying its declared validity envelope and per-number provenance:

* **US Standard Atmosphere 1976** (COESA) -- the fast baseline. Layer
  equations below 86 km, the published thermosphere table (86-1000 km,
  quadratic Lagrange on log P and M) above. Deterministic mean state:
  exact reproduction of the standard, which is its accuracy claim *and*
  its limitation (no activity scaling).
* **Harris-Priester** -- the same altitude ladder (100-1000 km) with the
  diurnal bulge: density interpolates between published min (night) and
  max (noon) profiles by a cos^n power of the half-angle to the bulge
  apex, 30 deg east-lagged from the sun. Captures the day/night factor.
* **Empirical thermosphere** (DTM-class interface) -- the space-weather
  tier: the Harris-Priester mean profile as mean-activity baseline, an
  exospheric temperature driven by F10.7 (linear DTM-lineage law) and a
  geomagnetic Ap heating proxy, and a first-order scale-height response
  of the baseline. Declared tolerance: factor 2, 200-600 km.

The sun geometry needed by Harris-Priester is computed in-module from the
sample epoch with the classical low-precision formula (Vallado Algorithm
15, accuracy ~0.01 deg -- far below the density sensitivity to it), so the
models stay self-contained and the whole package stays stdlib-only.

All accelerations use the co-rotating atmosphere, v_rel = v - omega x r,
and the shared cannonball drag a = -0.5 rho Cd (A/m) |v_rel| v_rel with
Cd, A and m from the spacecraft record (configurable drag parameters).

Reference porting note: the US76 port follows the MIT-licensed COESA.jl
(danielmatz/COESA.jl, verified against the standard's published tables);
the Harris-Priester table and bulge algorithm follow the Apache-2.0
Orekit ``org.orekit.models.earth.atmosphere.HarrisPriester``, itself a
transcription of Harris & Priester (1962), Icarus 7, reprinted in
NASA/CP-2002-211084. Both sources are free-software licenses compatible
with this GPL-3.0+ project; tables are transcription, not invention.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping

from .constants import EARTH_EQUATORIAL_RADIUS_M, EARTH_OMEGA_RAD_S
from .contract import ForceModelMetadata
from .errors import ContractRegistrationError, ValidityViolationError
from .spacecraft import SpacecraftProperties
from .validity import ValidityDomain
from orbitopt.data_provenance import DataSource

GCRS = "GCRS"

# -- shared constants --------------------------------------------------------

_R0_GEO_M = 6356766.0      # US76 effective Earth radius at 45 deg latitude
_G0 = 9.80665              # standard gravity, m/s^2
_M0_DRY = 28.9644          # mean molecular weight of dry air, kg/kmol
_R_STAR = 8314.32          # universal gas constant, N m / (kmol K)
_WGS84_F = 1.0 / 298.257223563


def _norm3(v: tuple) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _cross_z(scale: float, r: tuple) -> tuple:
    """scale * (k x r) -- the co-rotating atmosphere velocity."""
    return (-scale * r[1], scale * r[0], 0.0)


def _positive_number(theta: Mapping, key: str, model_id: str) -> float:
    value = theta[key]
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ContractRegistrationError(f"{model_id}: parameter {key}={value!r} is not a number") from None
    if not math.isfinite(value) or value <= 0.0:
        raise ContractRegistrationError(f"{model_id}: parameter {key}={value!r} must be finite and positive")
    return value


def _nonneg_number(theta: Mapping, key: str, model_id: str) -> float:
    value = theta[key]
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise ContractRegistrationError(f"{model_id}: parameter {key}={value!r} is not a number") from None
    if not math.isfinite(value) or value < 0.0:
        raise ContractRegistrationError(f"{model_id}: parameter {key}={value!r} must be finite and non-negative")
    return value


def _merge_theta(model, theta: Mapping, keys: tuple, model_id: str) -> dict:
    current = dict(model.parameters())
    for key in theta:
        if key not in keys:
            raise ContractRegistrationError(
                f"{model_id}: unknown parameter {key!r}; this model takes {sorted(keys)}")
    current.update(dict(theta))
    return current


# ---------------------------------------------------------------------------
# US Standard Atmosphere 1976
# ---------------------------------------------------------------------------

_US76_HB = (0.0, 11000.0, 20000.0, 32000.0, 47000.0, 51000.0, 71000.0)  # geopotential, m
_US76_LMB = (-0.0065, 0.0, 0.001, 0.0028, 0.0, -0.0028, -0.002)  # K/m


def _us76_base_temperatures() -> tuple:
    tb = [288.15]
    for i in range(len(_US76_HB) - 1):
        tb.append(tb[i] + _US76_LMB[i] * (_US76_HB[i + 1] - _US76_HB[i]))
    return tuple(tb)


def _us76_base_pressures(tb: tuple) -> tuple:
    pb = [101325.0]
    for i in range(len(_US76_HB) - 1):
        dh = _US76_HB[i + 1] - _US76_HB[i]
        if _US76_LMB[i] == 0.0:
            pb.append(pb[i] * math.exp(-_G0 * _M0_DRY * dh / (_R_STAR * tb[i])))
        else:
            pb.append(pb[i] * (tb[i] / (tb[i] + _US76_LMB[i] * dh)) ** (_G0 * _M0_DRY / (_R_STAR * _US76_LMB[i])))
    return tuple(pb)


_US76_TB = _us76_base_temperatures()
_US76_PB = _us76_base_pressures(_US76_TB)

_US76_MRATIO_Z = (80000.0, 80500.0, 81000.0, 81500.0, 82000.0, 82500.0, 83000.0,
                  83500.0, 84000.0, 84500.0, 85000.0, 85500.0, 86000.0)
_US76_MRATIO = (1.0, 0.999996, 0.999989, 0.999971, 0.999941, 0.999909, 0.999870,
                0.999829, 0.999786, 0.999741, 0.999694, 0.999641, 0.999579)

_US76_Z = (86000.0, 87000.0, 88000.0, 89000.0, 90000.0, 91000.0, 93000.0, 95000.0,
           97000.0, 99000.0, 101000.0, 103000.0, 105000.0, 107000.0, 109000.0,
           110000.0, 111000.0, 112000.0, 113000.0, 114000.0, 115000.0, 116000.0,
           117000.0, 118000.0, 119000.0, 120000.0, 125000.0, 130000.0, 135000.0,
           140000.0, 145000.0, 150000.0, 160000.0, 170000.0, 180000.0, 190000.0,
           200000.0, 210000.0, 220000.0, 230000.0, 240000.0, 250000.0, 260000.0,
           270000.0, 280000.0, 290000.0, 300000.0, 310000.0, 320000.0, 330000.0,
           340000.0, 350000.0, 360000.0, 370000.0, 380000.0, 390000.0, 400000.0,
           410000.0, 420000.0, 430000.0, 440000.0, 450000.0, 460000.0, 470000.0,
           480000.0, 490000.0, 500000.0, 525000.0, 550000.0, 575000.0, 600000.0,
           625000.0, 650000.0, 675000.0, 700000.0, 725000.0, 750000.0, 775000.0,
           800000.0, 825000.0, 850000.0, 875000.0, 900000.0, 925000.0, 950000.0,
           975000.0, 1000000.0)
_US76_P = (3.7338E-1, 3.1259E-1, 2.6173E-1, 2.1919E-1, 1.8359E-1, 1.5381E-1,
           1.0801E-1, 7.5966E-2, 5.3571E-2, 3.7948E-2, 2.7192E-2, 1.9742E-2,
           1.4477E-2, 1.0751E-2, 8.1142E-3, 7.1042E-3, 6.2614E-3, 5.5547E-3,
           4.9570E-3, 4.4473E-3, 4.0096E-3, 3.6312E-3, 3.3022E-3, 3.0144E-3,
           2.7615E-3, 2.5382E-3, 1.7354E-3, 1.2505E-3, 9.3568E-4, 7.2028E-4,
           5.6691E-4, 4.5422E-4, 3.0395E-4, 2.1210E-4, 1.5271E-4, 1.1266E-4,
           8.4736E-5, 6.4756E-5, 5.0149E-5, 3.9276E-5, 3.1059E-5, 2.4767E-5,
           1.9894E-5, 1.6083E-5, 1.3076E-5, 1.0683E-5, 8.7704E-6, 7.2285E-6,
           5.9796E-6, 4.9630E-6, 4.1320E-6, 3.4498E-6, 2.8878E-6, 2.4234E-6,
           2.0384E-6, 1.7184E-6, 1.4518E-6, 1.2291E-6, 1.0427E-6, 8.8645E-7,
           7.5517E-7, 6.4468E-7, 5.5155E-7, 4.7292E-7, 4.0642E-7, 3.5011E-7,
           3.0236E-7, 2.1200E-7, 1.5137E-7, 1.1028E-7, 8.2130E-8, 6.2601E-8,
           4.8865E-8, 3.9048E-8, 3.1908E-8, 2.6611E-8, 2.2599E-8, 1.9493E-8,
           1.7036E-8, 1.5051E-8, 1.3415E-8, 1.2043E-8, 1.0873E-8, 9.8635E-9,
           8.9816E-9, 8.2043E-9, 7.5138E-9)
_US76_M = (28.95, 28.95, 28.94, 28.93, 28.91, 28.89, 28.82, 28.73, 28.62, 28.48,
           28.30, 28.10, 27.88, 27.64, 27.39, 27.27, 27.14, 27.02, 26.90, 26.79,
           26.68, 26.58, 26.48, 26.38, 26.29, 26.20, 25.80, 25.44, 25.09, 24.75,
           24.42, 24.10, 23.49, 22.90, 22.34, 21.81, 21.30, 20.83, 20.37, 19.95,
           19.56, 19.19, 18.85, 18.53, 18.24, 17.97, 17.73, 17.50, 17.29, 17.09,
           16.91, 16.74, 16.57, 16.42, 16.27, 16.13, 15.98, 15.84, 15.70, 15.55,
           15.40, 15.25, 15.08, 14.91, 14.73, 14.54, 14.33, 13.76, 13.09, 12.34,
           11.51, 10.62, 9.72, 8.83, 8.00, 7.24, 6.58, 6.01, 5.54, 5.16, 4.85,
           4.60, 4.40, 4.25, 4.12, 4.02, 3.94)
_US76_LOGP = tuple(math.log(p) for p in _US76_P)


def _us76_geopotential(z_m: float) -> float:
    return _R0_GEO_M * z_m / (_R0_GEO_M + z_m)


def _us76_layer_index(h_gp: float) -> int:
    b = 0
    while b < len(_US76_HB) - 1 and h_gp > _US76_HB[b + 1]:
        b += 1
    return b


def _us76_molar_mass_lower(z_m: float) -> float:
    if z_m < _US76_MRATIO_Z[0]:
        return _M0_DRY
    i = 0
    while i < len(_US76_MRATIO_Z) - 1 and z_m > _US76_MRATIO_Z[i + 1]:
        i += 1
    frac = (z_m - _US76_MRATIO_Z[i]) / (_US76_MRATIO_Z[i + 1] - _US76_MRATIO_Z[i])
    return _M0_DRY * (_US76_MRATIO[i] + (_US76_MRATIO[i + 1] - _US76_MRATIO[i]) * frac)


def _us76_state_lower(z_m: float) -> tuple:
    """(T, P, M) below 86 km geometric, from the layer equations."""
    h = _us76_geopotential(z_m)
    b = _us76_layer_index(h)
    lapse = _US76_LMB[b]
    tb = _US76_TB[b]
    t_geo = tb + lapse * (h - _US76_HB[b])
    if lapse == 0.0:
        p = _US76_PB[b] * math.exp(-_G0 * _M0_DRY * (h - _US76_HB[b]) / (_R_STAR * tb))
    else:
        p = _US76_PB[b] * (tb / t_geo) ** (_G0 * _M0_DRY / (_R_STAR * lapse))
    m = _us76_molar_mass_lower(z_m)
    return t_geo / _M0_DRY * m, p, m


def _us76_temperature_upper(z_m: float) -> float:
    if z_m <= 91000.0:
        return 186.8673
    if z_m <= 110000.0:
        a = -19942.9
        return 263.1905 - 76.3232 * math.sqrt(1.0 - ((z_m - 91000.0) / a) ** 2)
    if z_m <= 120000.0:
        return 240.0 + 0.012 * (z_m - 110000.0)
    xi = (z_m - 120000.0) * (_R0_GEO_M + 120000.0) / (_R0_GEO_M + z_m)
    return 1000.0 - 640.0 * math.exp(-1.875e-5 * xi)


def _us76_interp_index(z_m: float) -> int:
    i = 0
    while i < len(_US76_Z) - 1 and z_m > _US76_Z[i + 1]:
        i += 1
    return max(i, 1)


def _us76_interp_scales(i: int, z_m: float) -> tuple:
    z0, z1, z2 = _US76_Z[i - 1], _US76_Z[i], _US76_Z[i + 1]
    return ((z_m - z1) * (z_m - z2) / ((z0 - z1) * (z0 - z2)),
            (z_m - z0) * (z_m - z2) / ((z1 - z0) * (z1 - z2)),
            (z_m - z0) * (z_m - z1) / ((z2 - z0) * (z2 - z1)))


def us76_state(altitude_m: float) -> tuple:
    """US76 (T [K], P [Pa], M [kg/kmol]) at geometric altitude in metres.

    Raises :class:`ValidityViolationError` outside the standard's range
    (-5 km to 1000 km geometric) -- the model fails closed rather than
    extrapolate a mean-state table.
    """
    z = float(altitude_m)
    if not math.isfinite(z):
        raise ValidityViolationError("usstd1976: altitude must be finite")
    if z < -5000.0:
        raise ValidityViolationError(
            f"usstd1976: geometric altitude {z} m is below the standard's -5 km lower bound")
    if z > 1000000.0:
        raise ValidityViolationError(
            f"usstd1976: geometric altitude {z} m is above the standard's 1000 km thermosphere table")
    if z < 86000.0:
        return _us76_state_lower(z)
    i = _us76_interp_index(z)
    s0, s1, s2 = _us76_interp_scales(i, z)
    p = math.exp(_US76_LOGP[i - 1] * s0 + _US76_LOGP[i] * s1 + _US76_LOGP[i + 1] * s2)
    m = _US76_M[i - 1] * s0 + _US76_M[i] * s1 + _US76_M[i + 1] * s2
    return _us76_temperature_upper(z), p, m


def us76_density_kg_m3(altitude_m: float) -> float:
    """US76 mean-state density, kg/m^3 (see :func:`us76_state` for the range)."""
    t, p, m = us76_state(altitude_m)
    return p * m / (_R_STAR * t)


# ---------------------------------------------------------------------------
# solar geometry (low precision, stdlib-only)
# ---------------------------------------------------------------------------


def solar_unit_vector_eci(t_mjd2000: float) -> tuple:
    """Geocentric sun unit vector in the ECI/GCRS sense, from the classical
    low-precision formula (Vallado Alg. 15; ~0.01 deg geometric accuracy;
    using TEME constants for GCRS adds < 0.5 deg of frame wobble, which is
    far below what any thermosphere density model resolves).

    ``t_mjd2000`` is the package time label: days past J2000.0, so the
    formula's ``n`` is exactly this epoch.
    """
    n = float(t_mjd2000)
    if not math.isfinite(n):
        raise ValidityViolationError("solar direction requires a finite epoch")
    l_g = math.radians(280.460 + 0.9856474 * n)
    g_g = math.radians(356.470 + 0.9856009 * n)
    lam = l_g + math.radians(1.915) * math.sin(g_g) + math.radians(0.020) * math.sin(2.0 * g_g)
    eps = math.radians(23.439 - 0.0000004 * n)
    x = math.cos(lam)
    y = math.sin(lam) * math.cos(eps)
    z = math.sin(lam) * math.sin(eps)
    norm = math.sqrt(x * x + y * y + z * z)
    return (x / norm, y / norm, z / norm)


# ---------------------------------------------------------------------------
# Harris-Priester
# ---------------------------------------------------------------------------

#: (altitude m, night/min rho, noon/max rho), Harris & Priester (1962) via
#: the Orekit transcription; 100 km to 1000 km, 51 nodes.
_HP_TABLE = (
    (100000.0, 4.974e-07, 4.974e-07), (120000.0, 2.490e-08, 2.490e-08),
    (130000.0, 8.377e-09, 8.710e-09), (140000.0, 3.899e-09, 4.059e-09),
    (150000.0, 2.122e-09, 2.215e-09), (160000.0, 1.263e-09, 1.344e-09),
    (170000.0, 8.008e-10, 8.758e-10), (180000.0, 5.283e-10, 6.010e-10),
    (190000.0, 3.617e-10, 4.297e-10), (200000.0, 2.557e-10, 3.162e-10),
    (210000.0, 1.839e-10, 2.396e-10), (220000.0, 1.341e-10, 1.853e-10),
    (230000.0, 9.949e-11, 1.455e-10), (240000.0, 7.488e-11, 1.157e-10),
    (250000.0, 5.709e-11, 9.308e-11), (260000.0, 4.403e-11, 7.555e-11),
    (270000.0, 3.430e-11, 6.182e-11), (280000.0, 2.697e-11, 5.095e-11),
    (290000.0, 2.139e-11, 4.226e-11), (300000.0, 1.708e-11, 3.526e-11),
    (320000.0, 1.099e-11, 2.511e-11), (340000.0, 7.214e-12, 1.819e-11),
    (360000.0, 4.824e-12, 1.337e-11), (380000.0, 3.274e-12, 9.955e-12),
    (400000.0, 2.249e-12, 7.492e-12), (420000.0, 1.558e-12, 5.684e-12),
    (440000.0, 1.091e-12, 4.355e-12), (460000.0, 7.701e-13, 3.362e-12),
    (480000.0, 5.474e-13, 2.612e-12), (500000.0, 3.916e-13, 2.042e-12),
    (520000.0, 2.819e-13, 1.605e-12), (540000.0, 2.042e-13, 1.267e-12),
    (560000.0, 1.488e-13, 1.005e-12), (580000.0, 1.092e-13, 7.997e-13),
    (600000.0, 8.070e-14, 6.390e-13), (620000.0, 6.012e-14, 5.123e-13),
    (640000.0, 4.519e-14, 4.121e-13), (660000.0, 3.430e-14, 3.325e-13),
    (680000.0, 2.632e-14, 2.691e-13), (700000.0, 2.043e-14, 2.185e-13),
    (720000.0, 1.607e-14, 1.779e-13), (740000.0, 1.281e-14, 1.452e-13),
    (760000.0, 1.036e-14, 1.190e-13), (780000.0, 8.496e-15, 9.776e-14),
    (800000.0, 7.069e-15, 8.059e-14), (840000.0, 4.680e-15, 5.741e-14),
    (880000.0, 3.200e-15, 4.210e-14), (920000.0, 2.210e-15, 3.130e-14),
    (960000.0, 1.560e-15, 2.360e-14), (1000000.0, 1.150e-15, 1.810e-14))

_HP_MIN_COS = 1.0e-12
_HP_LAG_RAD = math.radians(30.0)


def _hp_geometric_height(pos: tuple) -> float:
    """Orekit's oblate-earth height approximation (geodetic, WGS84):
    r - a sqrt((1-e^2)/(1-e^2 cos^2 lat))."""
    r = _norm3(pos)
    sl = pos[2] / r
    cl2 = 1.0 - sl * sl
    e2 = _WGS84_F * (2.0 - _WGS84_F)
    coef = math.sqrt((1.0 - e2) / (1.0 - e2 * cl2))
    return r - EARTH_EQUATORIAL_RADIUS_M * coef


def harris_priester_density_kg_m3(pos_m: tuple, sun_unit: tuple,
                                  bulge_exponent_n: float = 4.0,
                                  lag_rad: float = _HP_LAG_RAD) -> float:
    """Harris-Priester density at position ``pos_m`` (GCRS) for a sun unit
    vector ``sun_unit`` (GCRS).

    Below the 100 km table floor the profile is undefined and this raises
    (fail closed); above 1000 km it returns exactly 0.0 as the reference
    implementation does (no drag -- not an error, the thermosphere simply
    has no mass there in this model's claim).
    """
    alt = _hp_geometric_height(tuple(float(c) for c in pos_m))
    if alt < _HP_TABLE[0][0]:
        raise ValidityViolationError(
            f"harris-priester: altitude {alt:.1f} m is below the table floor {_HP_TABLE[0][0]} m; "
            "the diurnal-bulge profile is undefined there")
    if alt > _HP_TABLE[-1][0]:
        return 0.0
    sun_norm = _norm3(sun_unit)
    if sun_norm <= 0.0:
        raise ValidityViolationError("harris-priester: sun direction must be non-zero")
    sx, sy, sz = (sun_unit[0] / sun_norm, sun_unit[1] / sun_norm, sun_unit[2] / sun_norm)
    cos_lag, sin_lag = math.cos(lag_rad), math.sin(lag_rad)
    bulge = (sx * cos_lag - sy * sin_lag, sx * sin_lag + sy * cos_lag, sz)
    r = tuple(float(c) for c in pos_m)
    r_norm = _norm3(r)
    cos_psi = (bulge[0] * r[0] + bulge[1] * r[1] + bulge[2] * r[2]) / (r_norm * _norm3(bulge))
    c2psi2 = (1.0 + cos_psi) / 2.0
    cpsi2 = math.sqrt(c2psi2)
    cos_pow = c2psi2 * cpsi2 ** (bulge_exponent_n - 2.0) if cpsi2 > _HP_MIN_COS else 0.0
    ia = 0
    while ia < len(_HP_TABLE) - 2 and alt > _HP_TABLE[ia + 1][0]:
        ia += 1
    z_i, min_i, max_i = _HP_TABLE[ia]
    z_j, min_j, max_j = _HP_TABLE[ia + 1]
    d_h = (z_i - alt) / (z_i - z_j)
    rho_min = min_i * (min_j / min_i) ** d_h
    if cos_pow == 0.0:
        return rho_min
    rho_max = max_i * (max_j / max_i) ** d_h
    return rho_min + (rho_max - rho_min) * cos_pow


def _hp_mean_baseline(h_m: float) -> float:
    """Geometric mean of the HP night/noon tables, log-linear interpolated:
    the empirical model's mean-activity baseline."""
    alt = min(max(float(h_m), _HP_TABLE[0][0]), _HP_TABLE[-1][0])
    ia = 0
    while ia < len(_HP_TABLE) - 2 and alt > _HP_TABLE[ia + 1][0]:
        ia += 1
    z_i, min_i, max_i = _HP_TABLE[ia]
    z_j, min_j, max_j = _HP_TABLE[ia + 1]
    d_h = (z_i - alt) / (z_i - z_j)
    log_min = math.log(min_i) + (math.log(min_j) - math.log(min_i)) * d_h
    log_max = math.log(max_i) + (math.log(max_j) - math.log(max_i)) * d_h
    return math.exp(0.5 * (log_min + log_max))


# ---------------------------------------------------------------------------
# empirical thermosphere (DTM-class interface)
# ---------------------------------------------------------------------------


def empirical_density_kg_m3(altitude_m: float, t_exospheric_k: float,
                            t_reference_k: float, phi_floor: float = 0.2,
                            phi_ceiling: float = 25.0) -> float:
    """Space-weather-scaled density: the Harris-Priester mean baseline
    ``rho_ref`` multiplied by a first-order scale-height response to the
    exospheric-temperature ratio.

    The response is anchored at 200 km (below it the baseline is used as
    is -- the composition-controlled lower thermosphere barely tracks
    ``T_ex`` in this class of model) and, because cumulative scale-height
    e-folds above the anchor telescope into the density-ratio log, takes
    the closed form

        rho(h) = rho_ref(h) * clamp((rho_ref(h)/rho_ref(200 km))^(T_ref/T_ex - 1))

    which is exactly ``rho_ref`` at mean activity (``T_ex = T_ref``), a
    warmer/lighter column (``T_ex > T_ref``) inflates density at height,
    a cooler one shrinks it, and the factor is continuous and monotone in
    ``h``. The clamp keeps the toy physics from running away at the domain
    corners. Declared tolerance: factor 2 over 200-600 km, factor 3 over
    the rest of 100-1000 km (see the model metadata).
    """
    h = float(altitude_m)
    t = float(t_exospheric_k)
    if not math.isfinite(h) or not math.isfinite(t) or t <= 0.0 or float(t_reference_k) <= 0.0:
        raise ValidityViolationError("empirical thermosphere: altitude, T_ex and T_ref must be finite, T positive")
    rho_ref = _hp_mean_baseline(h)
    if h <= 200000.0:
        return rho_ref
    ratio = rho_ref / _hp_mean_baseline(200000.0)
    phi = ratio ** (float(t_reference_k) / t - 1.0)
    return rho_ref * min(max(phi, phi_floor), phi_ceiling)


# ---------------------------------------------------------------------------
# drag models: the ForceModel wrappers
# ---------------------------------------------------------------------------


def _drag_acceleration(sample, cd: float, area_m2: float, mass_kg: float,
                       rho: float, omega_rad_s: float) -> tuple:
    wind = _cross_z(omega_rad_s, sample.r_m)
    u = (sample.v_m_s[0] - wind[0], sample.v_m_s[1] - wind[1], sample.v_m_s[2] - wind[2])
    u_norm = _norm3(u)
    k = 0.5 * rho * cd * area_m2 / mass_kg * u_norm
    return tuple(-k * c for c in u)


def _craft_params(sample, model_id: str) -> tuple:
    craft: SpacecraftProperties = sample.spacecraft
    return (craft.require_drag_cd(model_id), craft.require_reference_area_m2(),
            craft.require_mass_kg())


@dataclass(frozen=True)
class USStdAtmosphere1976DragModel:
    """Drag against the U.S. Standard Atmosphere 1976 mean state (the fast
    baseline tier): a = -0.5 rho(h) Cd (A/m) |v_rel| v_rel, v_rel = v -
    omega x r, rho from the COESA-76 layer/thermosphere tables reproduced
    in-module (no external data files; stdlib only).

    The 1976 standard is a *mean* model by construction, so this model is
    deliberately activity-blind: its accuracy row says what that costs."""

    omega_rad_s: float = EARTH_OMEGA_RAD_S
    model_id: str = "earth-drag-usstd1976"

    def __post_init__(self):
        object.__setattr__(self, "omega_rad_s",
                           _positive_number({"w": self.omega_rad_s}, "w", self.model_id))

    @property
    def metadata(self) -> ForceModelMetadata:
        return ForceModelMetadata(
            model_id=self.model_id, frame=GCRS,
            validity=ValidityDomain(0.0, 1000.0e3, None, None, "error",
                                    "COESA-76 specifies -5 km to 1000 km; the drag-relevant band "
                                    "starts at 0, and above 1000 km the standard has no table "
                                    "(fail closed rather than extrapolate)"),
            fidelity="analytic",
            accuracy="reproduces the published COESA-76 tables to <0.1% (test checkpoints); against "
                     "the real thermosphere it is a mean state: factor 2-10 error at 150-400 km, "
                     "no day/night or activity response by construction",
            reference="U.S. Standard Atmosphere 1976, COESA/TR-1976-1562 (NASA/USAF/NOAA), "
                      "layer + thermosphere tables; port verified against the COESA.jl published "
                      "checkpoint table (MIT license)",
            provenance=(
                DataSource(item="us76_layer_and_thermosphere_tables", provenance="official",
                           source="U.S. Standard Atmosphere 1976 (COESA/TR-1976-1562) layers 0-86 km, "
                                  "quadratic-interp log P / M tables 86-1000 km; transcription via "
                                  "COESA.jl v0.3 (MIT, github.com/danielmatz/COESA.jl)",
                           accuracy="as published; checkpoints reproduced to <1e-4 relative",
                           as_of="1976"),
                DataSource(item="us76_effective_radius", provenance="official",
                           source="COESA-76 effective Earth radius 6356766 m at 45 deg latitude",
                           as_of="1976"),
                DataSource(item="earth_rotation_rate", provenance="official",
                           source="IERS Conventions (2010), Table 3.1", as_of="2010")),
            required_inputs=("spacecraft",),
            supports_partials=False,
            summary="US Standard Atmosphere 1976 mean-state drag (co-rotating wind)")

    def density_kg_m3(self, altitude_m: float) -> float:
        return us76_density_kg_m3(altitude_m)

    def radius_of_center(self) -> float:
        return _R0_GEO_M

    def acceleration(self, sample) -> tuple:
        cd, area, mass = _craft_params(sample, self.model_id)
        altitude = _norm3(sample.r_m) - _R0_GEO_M
        rho = us76_density_kg_m3(altitude)
        return _drag_acceleration(sample, cd, area, mass, rho, self.omega_rad_s)

    def parameters(self) -> dict:
        return {"omega_rad_s": self.omega_rad_s}

    def with_parameters(self, theta: Mapping) -> "USStdAtmosphere1976DragModel":
        merged = _merge_theta(self, theta, ("omega_rad_s",), self.model_id)
        return USStdAtmosphere1976DragModel(
            omega_rad_s=_positive_number(merged, "omega_rad_s", self.model_id), model_id=self.model_id)


@dataclass(frozen=True)
class HarrisPriesterDragModel:
    """Harris-Priester (1962) drag with the diurnal bulge: the 100-1000 km
    table interpolates log-linearly between published night and noon
    profiles, blended by cos^n(Psi/2) to the bulge apex 30 deg ahead of the
    subsolar point; the sun direction comes from the sample epoch via the
    classical low-precision formula.

    Activity-blind like the 1976 standard (the original table predates the
    space-weather indices), but it is the cheapest model that resolves the
    day/night factor -- the AC's diurnal sensitivity is measured against
    this column."""

    bulge_exponent_n: float = 4.0
    lag_deg: float = 30.0
    omega_rad_s: float = EARTH_OMEGA_RAD_S
    model_id: str = "earth-drag-harris-priester"

    def __post_init__(self):
        object.__setattr__(self, "bulge_exponent_n",
                           _positive_number({"n": self.bulge_exponent_n}, "n", self.model_id))
        if not 2.0 <= self.bulge_exponent_n <= 6.0:
            raise ContractRegistrationError(
                f"{self.model_id}: bulge_exponent_n={self.bulge_exponent_n} outside the recommended "
                "range 2-6 (Harris & Priester 1962)")
        lag = float(self.lag_deg)
        if not math.isfinite(lag) or not -180.0 <= lag <= 180.0:
            raise ContractRegistrationError(
                f"{self.model_id}: lag_deg={self.lag_deg!r} must be a finite angle in [-180, 180]")
        object.__setattr__(self, "lag_deg", lag)
        object.__setattr__(self, "omega_rad_s",
                           _positive_number({"w": self.omega_rad_s}, "w", self.model_id))

    @property
    def metadata(self) -> ForceModelMetadata:
        return ForceModelMetadata(
            model_id=self.model_id, frame=GCRS,
            validity=ValidityDomain(100.0e3, 1000.0e3, None, None, "error",
                                    "the published table spans 100-1000 km; below the floor the "
                                    "bulge profile is undefined, above the top the reference "
                                    "model returns zero density (no drag)"),
            fidelity="analytic",
            accuracy="within ~factor 2 of mean-activity MSIS over 200-800 km; diurnal ratio at "
                     "400 km up to ~3.3 (noon/night) as tabulated; no activity scaling",
            reference="Harris, W. & Priester, W., 'Time-dependent laboratory density models and "
                      "their implications for satellite drag', Icarus 7 (1962) 35-57, table as "
                      "reprinted in NASA/CP-2002-211084; algorithm per Orekit "
                      "org.orekit.models.earth.atmosphere.HarrisPriester (Apache-2.0)",
            provenance=(
                DataSource(item="hp_night_noon_table_100_1000km", provenance="public_estimate",
                           source="Harris & Priester (1962) min/max profiles, digitized as "
                                  "distributed in Orekit (Apache-2.0)",
                           accuracy="as digitized; 1e-3 relative on table nodes", as_of="1962/2002"),
                DataSource(item="diurnal_bulge_lag_30deg", provenance="public_estimate",
                           source="Harris & Priester (1962); Orekit default", as_of="1962"),
                DataSource(item="cosn_bulge_exponent_default", provenance="derived",
                           source="Orekit default n=4 within the recommended 2-6 band of the source",
                           as_of="1962"),
                DataSource(item="solar_direction_low_precision", provenance="public_estimate",
                           source="Vallado, Fundamentals 4th ed., Algorithm 15 (classical sun "
                                  "position, ~0.01 deg)", accuracy="±0.01 deg geometry", as_of="2013"),
                DataSource(item="earth_rotation_rate", provenance="official",
                           source="IERS Conventions (2010), Table 3.1", as_of="2010")),
            required_inputs=("spacecraft",),
            supports_partials=False,
            summary="Harris-Priester drag with diurnal bulge (co-rotating wind)")

    def density_kg_m3(self, pos_m: tuple, sun_unit: tuple | None = None,
                      t_mjd2000: float | None = None) -> float:
        """Density at a GCRS position; sun given directly or from epoch."""
        if sun_unit is None:
            if t_mjd2000 is None:
                raise ValidityViolationError(
                    "harris-priester: density needs either a sun direction or an epoch")
            sun_unit = solar_unit_vector_eci(t_mjd2000)
        return harris_priester_density_kg_m3(pos_m, sun_unit, self.bulge_exponent_n,
                                             math.radians(self.lag_deg))

    def radius_of_center(self) -> float:
        return EARTH_EQUATORIAL_RADIUS_M

    def acceleration(self, sample) -> tuple:
        cd, area, mass = _craft_params(sample, self.model_id)
        sun = solar_unit_vector_eci(sample.t_mjd2000)
        rho = harris_priester_density_kg_m3(sample.r_m, sun, self.bulge_exponent_n,
                                            math.radians(self.lag_deg))
        return _drag_acceleration(sample, cd, area, mass, rho, self.omega_rad_s)

    def parameters(self) -> dict:
        return {"bulge_exponent_n": self.bulge_exponent_n, "lag_deg": self.lag_deg,
                "omega_rad_s": self.omega_rad_s}

    def with_parameters(self, theta: Mapping) -> "HarrisPriesterDragModel":
        merged = _merge_theta(self, theta, ("bulge_exponent_n", "lag_deg", "omega_rad_s"),
                              self.model_id)
        return HarrisPriesterDragModel(
            bulge_exponent_n=_positive_number(merged, "bulge_exponent_n", self.model_id),
            lag_deg=merged["lag_deg"],
            omega_rad_s=_positive_number(merged, "omega_rad_s", self.model_id),
            model_id=self.model_id)


@dataclass(frozen=True)
class EmpiricalThermosphereDragModel:
    """DTM-class interface to the empirical thermosphere: the tier that
    consumes the space-weather record.

    Mean-activity baseline = the Harris-Priester night/noon geometric mean.
    Exospheric temperature follows the DTM-lineage linear law in the
    81-day mean flux (``T_inf = T0 + m (F107a - F_ref)``) plus a
    geomagnetic heating proxy linear in Ap above a quiet floor; the
    density response is the first-order scale-height scaling of
    :func:`empirical_density_kg_m3`. This is an *interface* honest about
    being a proxy -- not a port of NRLMSISE-00/JB2008/DTM-2000 (those need
    their full compiled coefficient sets, which this stdlib-only package
    does not ship) -- so the provenance rows label the laws and slopes as
    public estimates or derived engineering choices, and the accuracy row
    states the declared factor-2 / factor-3 envelope.

    The model refuses samples without a :class:`SpaceWeatherIndices`
    record (``required_inputs`` includes ``space_weather``): no activity
    feed means no answer, not a quiet-sun guess.

    The response is anchored on the mean-activity state described by the
    same linear law, so parameters that move law and anchor together --
    ``t_inf_offset_k`` always, the slope and ``f107_reference_sfui`` for
    a record already at the mean flux -- cancel in the density and act
    only through the temperature floor/ceiling clamps; a record away from
    the anchor reads its temperature against that anchor."""

    t_inf_offset_k: float = 373.0
    t_inf_slope_k_per_sfui: float = 3.63
    f107_reference_sfui: float = 93.2
    mean_activity_flux_sfui: float = 150.0
    storm_k_per_ap: float = 1.0
    storm_ap_offset: float = 4.0
    kp_to_ap_ratio: float = 3.2
    t_floor_k: float = 420.0
    t_ceiling_k: float = 3000.0
    phi_floor: float = 0.2
    phi_ceiling: float = 25.0
    omega_rad_s: float = EARTH_OMEGA_RAD_S
    model_id: str = "earth-drag-empirical-thermosphere"

    def __post_init__(self):
        for key in ("t_inf_offset_k", "t_inf_slope_k_per_sfui", "f107_reference_sfui",
                    "mean_activity_flux_sfui", "t_floor_k", "t_ceiling_k", "phi_floor",
                    "phi_ceiling", "omega_rad_s", "kp_to_ap_ratio"):
            object.__setattr__(self, key, _positive_number(vars(self), key, self.model_id))
        for key in ("storm_k_per_ap", "storm_ap_offset"):
            object.__setattr__(self, key, _nonneg_number(vars(self), key, self.model_id))
        if self.t_floor_k >= self.t_ceiling_k:
            raise ContractRegistrationError(
                f"{self.model_id}: t_floor_k={self.t_floor_k} must be below t_ceiling_k="
                f"{self.t_ceiling_k}")
        if not 0.0 < self.phi_floor <= 1.0 <= self.phi_ceiling:
            raise ContractRegistrationError(
                f"{self.model_id}: phi clamp must straddle 1 (got {self.phi_floor}, "
                f"{self.phi_ceiling}) -- mean activity has to reproduce the baseline")

    def exospheric_temperature_k(self, indices) -> float:
        """T_inf from the space-weather record: linear flux law plus the
        Ap heating proxy, clamped to the physical envelope."""
        f107a = indices.mean_flux_sfui(self.model_id)
        if indices.ap_index is not None:
            ap_eff = indices.ap_index
        elif indices.kp_index is not None:
            ap_eff = self.kp_to_ap_ratio * indices.kp_index
        else:
            ap_eff = 0.0
        t = (self.t_inf_offset_k + self.t_inf_slope_k_per_sfui * (f107a - self.f107_reference_sfui)
             + self.storm_k_per_ap * max(0.0, ap_eff - self.storm_ap_offset))
        return min(max(t, self.t_floor_k), self.t_ceiling_k)

    def reference_temperature_k(self) -> float:
        """T_inf at the declared mean-activity flux: the baseline's state."""
        return (self.t_inf_offset_k
                + self.t_inf_slope_k_per_sfui * (self.mean_activity_flux_sfui - self.f107_reference_sfui))

    @property
    def metadata(self) -> ForceModelMetadata:
        return ForceModelMetadata(
            model_id=self.model_id, frame=GCRS,
            validity=ValidityDomain(100.0e3, 1000.0e3, None, None, "error",
                                    "baseline is the HP table (100-1000 km); the activity response "
                                    "is anchored at 200 km and declared factor-2 over 200-600 km"),
            fidelity="analytic",
            accuracy="factor 2 over 200-600 km for F10.7(81-day) 70-250 sfu; factor 3 over the rest "
                     "of 100-1000 km; ±50% below 250 km (composition effects unmodelled); storm-time "
                     "heating is a directional proxy, not a validated fit",
            reference="Interface in the spirit of the DTM line (Barat 1976; Newton & Priester DTM78-88) "
                      "and of the empirical-model review Emery et al. 2008, JGR 113, A06311, "
                      "doi:10.1029/2007SW000334 (linear T_inf/F10.7 laws and their coefficients); "
                      "baseline: Harris & Priester 1962",
            provenance=(
                DataSource(item="hp_mean_activity_baseline", provenance="derived",
                           source="geometric mean of the Harris-Priester night/noon tables, "
                                  "interpreted as mean activity (declared assumption: HP table "
                                  "mid-range corresponds to mean solar conditions)",
                           accuracy="inherits the HP table's ~factor 2", as_of="1962/2002"),
                DataSource(item="t_inf_linear_flux_law", provenance="public_estimate",
                           source="DTM-class linear exospheric temperature law T_inf = 373 + "
                                  "3.63 (F10.7a - 93.2) K; coefficient lineage DTM78/88 as "
                                  "tabulated in Emery et al. 2008 (doi:10.1029/2007SW000334)",
                           accuracy="±100 K against full DTM/MSIS; valid F10.7a 93.2-300 sfu",
                           as_of="2008"),
                DataSource(item="mean_activity_anchor_f107a_150", provenance="derived",
                           source="mean-activity flux anchor for the baseline; 150 sfu is the "
                                  "classic solar-maximum-averaged working value",
                           accuracy="±50 sfu", as_of=""),
                DataSource(item="storm_heating_proxy_1K_per_Ap", provenance="derived",
                           source="engineering proxy: linear Ap heating, 1 K per unit above Ap=4; "
                                  "reproduces the familiar storm-time density enhancement of "
                                  "~1.5-3x at 400 km but is NOT a validated fit",
                           accuracy="direction only", as_of=""),
                DataSource(item="kp_to_ap_daily_ratio_3p2", provenance="public_estimate",
                           source="conventional daily Ap ~ 3.2 x daily-mean Kp equivalence, used "
                                  "only when a record ships Kp without Ap",
                           accuracy="coarse; the relation is nonlinear", as_of=""),
                DataSource(item="t_floor_420K", provenance="derived",
                           source="clamp: the linear law is only fitted at F10.7 >= 93.2 sfu and "
                                  "runs unphysically low below it; 420 K approximates observed "
                                  "minimum daily exobase temperatures",
                           accuracy="±50 K", as_of=""),
                DataSource(item="activity_response_scale_height_scaling", provenance="derived",
                           source="first-order isothermal scaling of the mean profile anchored at "
                                  "200 km (Chapman-analytic argument, not a regression fit)",
                           accuracy="factor 2 claimed 200-600 km", as_of=""),
                DataSource(item="earth_rotation_rate", provenance="official",
                           source="IERS Conventions (2010), Table 3.1", as_of="2010")),
            required_inputs=("spacecraft", "space_weather"),
            supports_partials=False,
            summary="Empirical thermosphere drag, F10.7/Ap-driven (DTM-class interface)")

    def density_kg_m3(self, altitude_m: float, indices) -> float:
        return empirical_density_kg_m3(altitude_m, self.exospheric_temperature_k(indices),
                                       self.reference_temperature_k(),
                                       self.phi_floor, self.phi_ceiling)

    def radius_of_center(self) -> float:
        return EARTH_EQUATORIAL_RADIUS_M

    def acceleration(self, sample) -> tuple:
        cd, area, mass = _craft_params(sample, self.model_id)
        indices = sample.space_weather
        if indices is None:
            raise ContractRegistrationError(
                f"{self.model_id}: requires a space-weather record on the sample "
                "(EnvironmentSample(space_weather=SpaceWeatherIndices(...)))")
        altitude = _norm3(sample.r_m) - EARTH_EQUATORIAL_RADIUS_M
        rho = self.density_kg_m3(altitude, indices)
        return _drag_acceleration(sample, cd, area, mass, rho, self.omega_rad_s)

    def parameters(self) -> dict:
        return {"t_inf_offset_k": self.t_inf_offset_k,
                "t_inf_slope_k_per_sfui": self.t_inf_slope_k_per_sfui,
                "f107_reference_sfui": self.f107_reference_sfui,
                "mean_activity_flux_sfui": self.mean_activity_flux_sfui,
                "storm_k_per_ap": self.storm_k_per_ap,
                "storm_ap_offset": self.storm_ap_offset,
                "kp_to_ap_ratio": self.kp_to_ap_ratio,
                "t_floor_k": self.t_floor_k, "t_ceiling_k": self.t_ceiling_k,
                "phi_floor": self.phi_floor, "phi_ceiling": self.phi_ceiling,
                "omega_rad_s": self.omega_rad_s}

    def with_parameters(self, theta: Mapping) -> "EmpiricalThermosphereDragModel":
        merged = _merge_theta(self, theta, tuple(self.parameters()), self.model_id)
        return EmpiricalThermosphereDragModel(model_id=self.model_id, **merged)


ATMOSPHERE_MODEL_CLASSES = (USStdAtmosphere1976DragModel, HarrisPriesterDragModel,
                           EmpiricalThermosphereDragModel)
