"""Central-body constants the built-in environment models share (E20-01).

Values carry their authoritative source in the docstring and the matching
:class:`~orbitopt.data_provenance.DataSource` in each model's metadata --
a model may not use a constant whose provenance it does not declare.
"""
from __future__ import annotations

#: EGM2008 Earth gravitational parameter GM [m^3/s^2] (EGM2008 concept
#: model, Table 2.1; identical to the IERS 2010 constant).
MU_EARTH_M3_S2 = 3.986004415e14

#: WGS84 / EGM2008 Earth equatorial radius [m] (EGM2008 concept model).
EARTH_EQUATORIAL_RADIUS_M = 6378137.0

#: EGM2008 second zonal harmonic J2 [-] (normalized; the unnormalized value
#: used by the classical J2 acceleration).
EARTH_J2_UNNORMALIZED = 1.08262668e-3

#: IAU 2000 Earth rotation rate [rad/s] (IERS Conventions 2010, the same
#: value Earth-fixed frames are built with; used by the co-rotating
#: atmosphere in the drag model).
EARTH_OMEGA_RAD_S = 7.2921159e-5

#: Solar radiation pressure at 1 AU [Pa]. The nominal ~4.56e-6 N/m^2 from
#: the solar constant 1367 W/m^2 / c; a reference figure, since the real
#: flux varies ~ ±5 % over the solar cycle (hence ``public_estimate``).
SRP_PRESSURE_AT_1AU_PA = 4.56e-6

#: IAU astronomical unit [m], exact by definition (IAU 2012 Resolution
#: B3). Used by the SRP sun-distance conversion (provider positions in
#: metres -> AU for the inverse-square flux scaling, E20-05).
AU_M = 149597870700.0
