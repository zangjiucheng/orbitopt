"""The six-degree-of-freedom code reads latitude, longitude and height off an ECEF point."""
import math

import pytest

pytest.importorskip("numpy")

from orbitopt.flightlab import frames
from orbitopt.flightlab.sixdof.staging import _ecef_to_geodetic
from orbitopt.flightlab.sixdof.tracking import geodetic_from_ecef


@pytest.mark.parametrize("lat_deg", [-89.0, -45.0, 0.0, 5.2, 28.6, 60.0, 89.0])
@pytest.mark.parametrize("height_m", [0.0, 70_000.0, 400_000.0])
def test_a_site_comes_back_to_the_millimetre(lat_deg, height_m):
    x, y, z = (float(v) for v in frames.geodetic_to_ecef(lat_deg, -80.6, height_m))
    lat, lon, height = _ecef_to_geodetic(x, y, z)
    assert height == pytest.approx(height_m, abs=1e-3)
    for got_lat, got_lon in ((lat, lon), geodetic_from_ecef(x, y, z)):
        assert got_lat == pytest.approx(math.radians(lat_deg), abs=1e-10)
        assert got_lon == pytest.approx(math.radians(-80.6), abs=1e-10)
