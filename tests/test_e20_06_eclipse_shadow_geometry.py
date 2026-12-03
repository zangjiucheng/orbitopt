"""E20-06: eclipse and shadow geometry.

Independent geometric references rather than self-consistency: the
circle-overlap goes to Monte Carlo, the umbra/penumbra transitions go to
exact common-tangent eclipse times of a circular orbit around a static
sun, and the cone topology (vertex, antumbra) goes to similar triangles.
"""
from __future__ import annotations

import math

import pytest
from scipy.optimize import brentq

from orbitopt.environment import (
    EclipseIllumination,
    MOON_MEAN_RADIUS_M,
    ShadowBody,
    ShadowState,
    SpaceEnvironmentError,
    SUN_RADIUS_M,
    angular_separation,
    apparent_angular_radius,
    circle_overlap_area,
    combined_illumination_fraction,
    conical_shadow_fraction,
    cylindrical_shadow_fraction,
    locate_shadow_events,
    penumbra_boundary_event,
    umbra_boundary_event,
)
from orbitopt.environment.errors import ContractRegistrationError

AU = 1.495978707e11
MU_EARTH = 3.986004415e14
EARTH_R = 6378137.0
EARTH_C = 6356752.3142
SUN_R = SUN_RADIUS_M

SUN = (AU, 0.0, 0.0)
OCC = (0.0, 0.0, 0.0)
EARTH_BODY = ShadowBody.earth(oblate=False)


class _Sample:
    """Duck-typed EnvironmentSample: just r_m and t_mjd2000."""

    def __init__(self, r_m, t_mjd2000):
        self.r_m = r_m
        self.t_mjd2000 = t_mjd2000


def _kepler_orbit(radius_m):
    n = math.sqrt(MU_EARTH / radius_m ** 3)

    def position(t):
        return (radius_m * math.cos(n * t), radius_m * math.sin(n * t), 0.0)

    return position, n, 2.0 * math.pi / n


def _crossing_angle(radius_m, target_sep):
    """Orbit angle nu in (pi/2, pi) on the entry half whose separation
    between source and occulter equals ``target_sep`` (sep decreases
    monotonically from ~pi/2 at 90 deg to 0 on the anti-solar axis)."""

    def sep(nu):
        sc = (radius_m * math.cos(nu), radius_m * math.sin(nu), 0.0)
        return conical_shadow_fraction(sc, SUN, OCC, EARTH_BODY).separation_rad - target_sep

    return brentq(sep, math.pi * 0.5 + 1e-9, math.pi - 1e-9)


def _tangent_crossing_angles(radius_m, limb_gap, same_side):
    """In-plane angles of the orbit circle crossing the two shadow
    boundary generators: the exact common tangents of the occulter
    circle (centre 0, radius EARTH_R) and the source circle
    (centre (AU, 0), radius SUN_R) -- internal tangents touching
    opposite limbs (penumbra) or external tangents touching the same
    limbs (umbra). Returns angles in [0, 2*pi) on the anti-solar
    half-plane."""
    l = math.sqrt(AU * AU - limb_gap * limb_gap)
    if same_side:
        lines = [(limb_gap / l, EARTH_R * AU / l), (-limb_gap / l, -EARTH_R * AU / l)]
    else:
        lines = [(-limb_gap / l, EARTH_R * AU / l), (limb_gap / l, -EARTH_R * AU / l)]
    angles = []
    for m, b in lines:
        aa = 1.0 + m * m
        bb = 2.0 * m * b
        cc = b * b - radius_m * radius_m
        disc = bb * bb - 4.0 * aa * cc
        for sgn in (1.0, -1.0):
            x = (-bb + sgn * math.sqrt(disc)) / (2.0 * aa)
            if x < 0.0:
                angles.append(math.atan2(m * x + b, x) % (2.0 * math.pi))
    return angles


@pytest.mark.parametrize("radius_m,scan_step", [
    (6778e3, 30.0),      # LEO
    (42164e3, 60.0),     # GEO
    (384400e3, 120.0),   # cislunar, circular geocentric test orbit
])
def test_event_epochs_match_tangent_geometry(radius_m, scan_step):
    """Umbra and penumbra entry/exit located to <1e-3 s against the
    exact common-tangent times, LEO / GEO / cislunar (AC 2)."""
    position, n, period = _kepler_orbit(radius_m)
    earth = ShadowBody.earth(oblate=False)
    cases = ((penumbra_boundary_event, SUN_R + EARTH_R, False, "penumbra"),
             (umbra_boundary_event, SUN_R - EARTH_R, True, "umbra"))
    for make_event, limb_gap, same_side, kind in cases:
        g = make_event(position, lambda t: SUN, earth, lambda t: OCC)
        events = locate_shadow_events(g, 0.0, period, scan_step, 1e-4)
        assert len(events) == 2, kind
        assert events[0].direction == "entry" and events[1].direction == "exit"
        reference = sorted(angle / n
                           for angle in _tangent_crossing_angles(radius_m, limb_gap, same_side))
        assert len(reference) == 2
        located = sorted(event.t for event in events)
        for t_loc, t_ref in zip(located, reference):
            assert abs(t_loc - t_ref) < 1e-3, (kind, t_loc, t_ref)


def test_leo_eclipse_windows_are_physical():
    """The located LEO umbral window (~36 min at max eclipse) with its
    short penumbra shell (band width 2*rho_sun/n ~ 8 s) and the
    entry -> umbra-entry -> umbra-exit -> exit nesting."""
    position, n, period = _kepler_orbit(6778e3)
    earth = ShadowBody.earth()
    gu = umbra_boundary_event(position, lambda t: SUN, earth, lambda t: OCC)
    gp = penumbra_boundary_event(position, lambda t: SUN, earth, lambda t: OCC)
    umbra = locate_shadow_events(gu, 0.0, period, 30.0, 1e-4)
    pen = locate_shadow_events(gp, 0.0, period, 30.0, 1e-4)
    assert 35.0 < (umbra[1].t - umbra[0].t) / 60.0 < 37.5
    lead = umbra[0].t - pen[0].t
    rho_s = apparent_angular_radius(SUN_R, AU)
    assert 5.0 < lead < 20.0
    assert abs(lead - 2.0 * rho_s / n) < 0.15 * lead
    pen_t = {e.direction: e.t for e in pen}
    umb_t = {e.direction: e.t for e in umbra}
    assert pen_t["entry"] < umb_t["entry"] < umb_t["exit"] < pen_t["exit"]


def test_conical_states_full_partial_zero():
    """AC 1 on the axes and at half phase: on-axis behind the occulter
    is umbra with nu = 0; sunward is full sun; a mid-band separation
    leaves half the solar disk lit; nu falls monotonically from ~1 to
    ~0 across the band."""
    earth = ShadowBody.earth()
    r = 6778e3
    on_axis = conical_shadow_fraction((-r, 0.0, 0.0), SUN, OCC, earth)
    assert on_axis.state is ShadowState.UMBRA and on_axis.illumination_fraction == 0.0
    sunward = conical_shadow_fraction((r, 0.0, 0.0), SUN, OCC, earth)
    assert sunward.state is ShadowState.FULL_SUN and sunward.illumination_fraction == 1.0

    rho_o = apparent_angular_radius(EARTH_R, r)
    rho_s = apparent_angular_radius(SUN_R, AU)
    nu_mid = _crossing_angle(r, rho_o)
    mid = conical_shadow_fraction((r * math.cos(nu_mid), r * math.sin(nu_mid), 0.0),
                                  SUN, OCC, earth)
    assert mid.state is ShadowState.PENUMBRA
    assert abs(mid.illumination_fraction - 0.5) < 0.005

    # sweep separations across the band, entry side: nu must fall
    seps = [rho_o + rho_s * f for f in (0.95, 0.5, 0.0, -0.5, -0.95)]
    fractions = []
    for sep in seps:
        nu = _crossing_angle(r, sep)
        sc = (r * math.cos(nu), r * math.sin(nu), 0.0)
        fractions.append(conical_shadow_fraction(sc, SUN, OCC, earth).illumination_fraction)
    assert fractions == sorted(fractions, reverse=True)
    assert fractions[0] > 0.9 and fractions[-1] < 0.1


def test_disk_overlap_matches_monte_carlo():
    """The analytic lens area goes to rejection sampling on the small
    disk (seeded, 4e6 points, 5-sigma)."""
    import numpy as np

    rng = np.random.default_rng(2006)
    ra, rb, d = 2.0, 1.3, 1.7
    area_a = math.pi * ra * ra
    n = 4_000_000
    rr = ra * np.sqrt(rng.random(n))
    th = rng.random(n) * 2.0 * math.pi
    x = rr * np.cos(th)
    y = rr * np.sin(th)
    hits = np.count_nonzero((x - d) ** 2 + y ** 2 <= rb * rb)
    estimate = area_a * hits / n
    exact = circle_overlap_area(ra, rb, d)
    sigma = area_a * math.sqrt((hits / n) * (1.0 - hits / n) / n)
    assert abs(estimate - exact) < 5.0 * sigma


def test_overlap_edge_cases_and_symmetry():
    assert circle_overlap_area(1.0, 5.0, 0.0) == pytest.approx(math.pi)
    assert circle_overlap_area(1.0, 1.0, 3.0) == 0.0
    # two unit disks through each other's centres: 2*pi/3 - sqrt(3)/2
    partial = circle_overlap_area(1.0, 1.0, 1.0)
    assert partial == pytest.approx(2.0 * math.pi / 3.0 - math.sqrt(3.0) / 2.0, rel=1e-12)
    assert circle_overlap_area(2.0, 3.0, 1.5) == circle_overlap_area(3.0, 2.0, 1.5)
    assert circle_overlap_area(2.0, 1.0, 3.0) == 0.0  # externally tangent
    assert circle_overlap_area(2.0, 1.0, 1.0) == pytest.approx(math.pi)  # internally tangent


def test_antumbra_beyond_umbral_vertex():
    """Past the umbral vertex the conical model flips to an annular
    eclipse (nu = 1 - (rho_o/rho_s)^2 > 0) where the cylindrical model
    still claims umbra -- the cislunar lesson (Earth's vertex ~1.384e6
    km; the Moon's vertex at mean distance lies inside the lunar
    distance)."""
    earth = ShadowBody.earth(oblate=False)
    far = (-1.5e9, 0.0, 0.0)  # beyond Earth's umbral vertex (1.384e6 km)
    cone = conical_shadow_fraction(far, SUN, OCC, earth)
    cyl = cylindrical_shadow_fraction(far, SUN, OCC, earth)
    assert cone.state is ShadowState.ANTUMBRA
    assert cyl.state is ShadowState.UMBRA
    rho_o = cone.occulter_angular_radius_rad
    rho_s = cone.source_angular_radius_rad
    assert cone.illumination_fraction == pytest.approx(1.0 - (rho_o / rho_s) ** 2, rel=1e-12)
    assert 0.0 < cone.illumination_fraction < 1.0

    vertex = MOON_MEAN_RADIUS_M * AU / (SUN_R - MOON_MEAN_RADIUS_M)
    assert 3.5e8 < vertex < 3.9e8  # < 3.844e8 m lunar distance: annular from Earth
    moon = ShadowBody.moon()
    annular = conical_shadow_fraction((-3.9e8, 0.0, 0.0), SUN, OCC, moon)
    assert annular.state is ShadowState.ANTUMBRA

    # the umbra indicator is positive again in antumbra: no umbra to enter
    g = umbra_boundary_event(lambda t: (-3.9e8, 0.0, 0.0), lambda t: SUN, moon, lambda t: OCC)
    assert g(0.0) > 0.0


def test_cylindrical_only_covers_geometric_shadow():
    """The cylinder is the classical central-eclipse baseline: a mid-band
    LEO point (inside the penumbra cone, outside the cylinder) reads
    partial sun on the cone and full sun on the cylinder; inside the
    umbra both read zero."""
    earth = ShadowBody.earth(oblate=False)
    r = 6778e3
    rho_o = apparent_angular_radius(EARTH_R, r)
    rho_s = apparent_angular_radius(SUN_R, AU)
    nu = _crossing_angle(r, rho_o + 0.5 * rho_s)
    sc = (r * math.cos(nu), r * math.sin(nu), 0.0)
    cone = conical_shadow_fraction(sc, SUN, OCC, earth)
    cyl = cylindrical_shadow_fraction(sc, SUN, OCC, earth)
    assert cone.state is ShadowState.PENUMBRA and 0.0 < cone.illumination_fraction < 1.0
    assert cyl.state is ShadowState.FULL_SUN and cyl.illumination_fraction == 1.0
    assert (conical_shadow_fraction((-r, 0.0, 0.0), SUN, OCC, earth).illumination_fraction
            == cylindrical_shadow_fraction((-r, 0.0, 0.0), SUN, OCC, earth).illumination_fraction
            == 0.0)


def test_oblate_silhouette_and_event_shift():
    """Area-equivalent silhouette: pole-on gives the equatorial radius,
    equator-on the geometric mean sqrt(a*c); the WGS84-oblate Earth
    therefore enters eclipse slightly *later* than the spherical one --
    by seconds, not minutes."""
    oblate = ShadowBody.earth(oblate=True)
    assert oblate.silhouette_radius_m((0.0, 0.0, 1.0)) == pytest.approx(EARTH_R, rel=1e-15)
    assert oblate.silhouette_radius_m((1.0, 0.0, 0.0)) == pytest.approx(
        math.sqrt(EARTH_R * EARTH_C), rel=1e-15)
    # arbitrary pole axes are normalised and honoured
    tilted = ShadowBody("tilted", EARTH_R, EARTH_C, pole_axis=(3.0, 0.0, 4.0))
    assert tilted.silhouette_radius_m((0.6, 0.0, 0.8)) == pytest.approx(EARTH_R, rel=1e-15)
    assert tilted.silhouette_radius_m((0.8, 0.0, -0.6)) == pytest.approx(
        math.sqrt(EARTH_R * EARTH_C), rel=1e-15)

    spherical = ShadowBody.earth(oblate=False)
    position, _n, period = _kepler_orbit(6778e3)
    events = {}
    for name, body in (("spherical", spherical), ("oblate", oblate)):
        g = umbra_boundary_event(position, lambda t: SUN, body, lambda t: OCC)
        events[name] = locate_shadow_events(g, 0.0, period, 30.0, 1e-6)
    shift = events["oblate"][0].t - events["spherical"][0].t
    assert 0.05 < shift < 60.0  # sqrt(ac) < a: smaller shadow, later entry


def test_combined_earth_moon_product():
    """Earth + Moon (AC: multi-occulter cislunar checks): fractions
    combine multiplicatively, per-occulter results are exposed in
    input order, and any_umbral flags hard darkness."""
    earth = ShadowBody.earth()
    moon = ShadowBody.moon()
    r = 6778e3

    # observer in Earth umbra, Moon far off to +z and sunlit
    combo = combined_illumination_fraction((-r, 0.0, 0.0), SUN,
                                           ((earth, OCC), (moon, (0.0, 0.0, 5.0e8))))
    assert combo.illumination_fraction == pytest.approx(0.0)
    assert combo.any_umbral
    assert [res.state for res in combo.per_occulter] == [ShadowState.UMBRA, ShadowState.FULL_SUN]

    # observer in Earth's penumbra mid-band, Moon sunlit: product is
    # the Earth fraction untouched
    rho_o = apparent_angular_radius(EARTH_R, r)
    rho_s = apparent_angular_radius(SUN_R, AU)
    nu = _crossing_angle(r, rho_o)
    sc = (r * math.cos(nu), r * math.sin(nu), 0.0)
    earth_alone = conical_shadow_fraction(sc, SUN, OCC, earth)
    combo2 = combined_illumination_fraction(sc, SUN,
                                            ((earth, OCC), (moon, (0.0, 0.0, 5.0e8))))
    assert combo2.illumination_fraction == pytest.approx(earth_alone.illumination_fraction)
    assert not combo2.any_umbral

    # observer in open sun, Moon on the observer->sun line: Moon alone
    # blacks it out and the product follows
    sc2 = (0.0, -r, 0.0)
    to_sun = (SUN[0] - sc2[0], SUN[1] - sc2[1], SUN[2] - sc2[2])
    d = math.sqrt(sum(c * c for c in to_sun))
    d_moon = 2.0e8
    moon_pos = (sc2[0] + d_moon * to_sun[0] / d, sc2[1] + d_moon * to_sun[1] / d, 0.0)
    combo3 = combined_illumination_fraction(sc2, SUN, ((earth, OCC), (moon, moon_pos)))
    assert combo3.per_occulter[0].state is ShadowState.FULL_SUN
    assert combo3.per_occulter[1].state is ShadowState.UMBRA
    assert combo3.illumination_fraction == 0.0 and combo3.any_umbral

    with pytest.raises(ContractRegistrationError):
        combined_illumination_fraction(sc, SUN, ())
    with pytest.raises(ContractRegistrationError):
        combined_illumination_fraction(sc, SUN, ((earth, OCC),), model="spherical")


def test_illumination_provider_seam():
    """EclipseIllumination answers the E20-05 IlluminationProvider
    protocol: provider_id plus illumination(sample) -> finite in [0, 1],
    or a raise -- never a clamped value."""
    provider = EclipseIllumination(source_position_m=lambda t: SUN,
                                   occulters=((ShadowBody.earth(), lambda t: OCC),))
    assert provider.provider_id == "eclipse-illumination[conical]:earth"
    assert provider.illumination(_Sample((-6778e3, 0.0, 0.0), 0.0)) == 0.0
    assert provider.illumination(_Sample((6778e3, 0.0, 0.0), 0.0)) == 1.0

    provider_cyl = EclipseIllumination(
        source_position_m=lambda t: SUN,
        occulters=((ShadowBody.earth(oblate=True), lambda t: OCC),),
        model="cylindrical", provider_id="my-eclipse")
    assert provider_cyl.provider_id == "my-eclipse"
    assert provider_cyl.fraction((6778e3, 0.0, 0.0), 0.0) == 1.0
    assert provider_cyl.fraction((-6778e3, 0.0, 0.0), 0.0) == 0.0

    with pytest.raises(ContractRegistrationError):
        EclipseIllumination(source_position_m=lambda t: SUN, occulters=())
    with pytest.raises(ContractRegistrationError):
        EclipseIllumination(source_position_m="not-callable",
                            occulters=((ShadowBody.earth(), lambda t: OCC),))
    with pytest.raises(ContractRegistrationError):
        EclipseIllumination(source_position_m=lambda t: SUN,
                            occulters=((ShadowBody.earth(), lambda t: OCC),), model="spherical")


def test_geometry_errors_are_fail_closed():
    """Observer inside the occulter / degenerate inputs raise instead of
    returning a plausible-looking fraction."""
    earth = ShadowBody("earth", EARTH_R)
    with pytest.raises(SpaceEnvironmentError):
        conical_shadow_fraction((100.0, 0.0, 0.0), SUN, OCC, earth)  # inside Earth
    with pytest.raises(SpaceEnvironmentError):
        cylindrical_shadow_fraction((100.0, 0.0, 0.0), SUN, OCC, earth)
    with pytest.raises(SpaceEnvironmentError):
        apparent_angular_radius(1.0, 1.0)
    with pytest.raises(SpaceEnvironmentError):
        angular_separation((0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    with pytest.raises(ContractRegistrationError):
        ShadowBody("bad", -5.0)
    with pytest.raises(ContractRegistrationError):
        ShadowBody("", EARTH_R)
    with pytest.raises(ValueError):
        locate_shadow_events(lambda t: 1.0, 1.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        locate_shadow_events(lambda t: 1.0, 0.0, 1.0, 0.0)


def test_event_indicators_are_ordered_and_sign_correct():
    """g_umbra = g_penumbra + 2*rho_s (both indicators are separations
    minus rho_o, offset by the solar radius), both negative at the
    anti-solar point, and their roots interleave as penumbra and umbra
    shells of one eclipse."""
    position, n, period = _kepler_orbit(6778e3)
    earth = ShadowBody.earth()
    gp = penumbra_boundary_event(position, lambda t: SUN, earth, lambda t: OCC)
    gu = umbra_boundary_event(position, lambda t: SUN, earth, lambda t: OCC)
    rho_s = apparent_angular_radius(SUN_R, AU)
    for t in (0.30 * period, 0.32 * period, 0.34 * period, 0.60 * period):
        assert gu(t) > gp(t)
        assert gu(t) - gp(t) == pytest.approx(2.0 * rho_s, rel=1e-3)
    t_antisolar = math.pi / n
    assert gp(t_antisolar) < 0.0 and gu(t_antisolar) < 0.0
    assert gp(0.0) > 0.0 and gu(0.0) > 0.0
    # lit -> penumbra -> umbra -> penumbra -> lit sign pattern
    assert gp(0.29 * period) > 0.0 > gp(0.325 * period)
    assert gu(0.305 * period) > 0.0 > gu(0.34 * period)
