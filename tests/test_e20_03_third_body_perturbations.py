"""E20-03 third-body perturbations: the f(q) grouping, its partials, and providers.

Every accuracy claim here is checked against something the model did not
compute. The grouped acceleration is compared with the literal
``-mu(rho/rho^3 + r_k/r_k^3)`` evaluated in 60-digit decimal arithmetic, so the
"cancellation-free" claim is a measured gap against the naive form rather than
an assertion (tests 1-3). The Jacobian is checked two independent ways -- a
complex-step derivative of the acceleration kernel and a 60-digit central
difference of the *literal definition*, neither of which shares code with the
Jacobian -- plus the two structural facts a vacuum tidal field must have: it is
symmetric and source-free (test 4-7).

The ephemeris providers are checked against the published fit's own invariants
(heliocentric distances inside a(1+-e), orbital inclinations) and against
almanac facts independent of any code here: the Sun's perihelion and aphelion
epochs and distances, the equinox and solstice declinations, the Moon's distance
bounds, and the ~2.2x ratio of the lunar to the solar tide at LEO (tests 9-12).

The registry/validity AC is checked by what a run can read out of a registered
model and by what refuses to evaluate: ephemeris provenance and epoch bounds in
the disclosure, a strict-JSON stack round-trip, a high-fidelity provider plugging
in through one callable without touching the model, and refusal paths for the
Earth-as-perturber typo, a body the provider does not deliver, a non-inertial
frame, a non-finite position, and an epoch outside the fitted range (tests 13-18).
"""

from __future__ import annotations

import json
import math
from decimal import Decimal, getcontext

import pytest

from orbitopt.environment import (AnalyticalKeplerianEphemeris, AU_M, CallableEphemeris,
                                  CENTRAL_BODY, ContractRegistrationError,
                                  EnvironmentSample, EphemerisContractError,
                                  FixedPositionEphemeris, ForceModelRegistry,
                                  ForceModelStack, J2000_OBLIQUITY_DEG, JPL_KEPLERIAN_ELEMENTS,
                                  JPL_TABLE1_EPOCH_RANGE_MJD2000, LUNAR_MEAN_ELEMENTS,
                                  LUNISOLAR_BODIES, PERTURBING_BODIES, PLANET_BODIES,
                                  ThirdBodyGravityModel, ValidityViolationError, builtin_models,
                                  default_registry, known_bodies, require_perturbing_body,
                                  third_body_acceleration, third_body_direct_acceleration,
                                  third_body_jacobian, third_body_models)
from orbitopt.environment.constants import EARTH_EQUATORIAL_RADIUS_M

getcontext().prec = 60

D = Decimal
GM_SUN = PERTURBING_BODIES["sun"].gm_m3_s2
GM_MOON = PERTURBING_BODIES["moon"].gm_m3_s2
GM_JUPITER = PERTURBING_BODIES["jupiter"].gm_m3_s2

#: (label, gm, spacecraft r, body r_k). Every case is either a small spacecraft
#: radius against a huge body range -- the regime the AC names -- or an aligned
#: geometry where the indirect term almost cancels the direct one.
CASES = (
    ("leo-sun", GM_SUN, (7000.0e3, 0.0, 0.0), (1.496e11, 2.1e9, -6.3e9)),
    ("leo-sun-aligned", GM_SUN, (7000.0e3, 0.0, 0.0), (1.496e11, 0.0, 0.0)),
    ("leo-sun-antialigned", GM_SUN, (-7000.0e3, 0.0, 0.0), (1.496e11, 0.0, 0.0)),
    ("leo-moon", GM_MOON, (6600.0e3, 0.0, 0.0), (3.8e8, 0.0, 0.0)),
    ("geo-moon", GM_MOON, (0.0, 42164.0e3, 0.0), (-3.6e8, 1.2e8, 2.0e7)),
    ("millimetre-sun", GM_SUN, (1.0e-3, 0.0, 0.0), (1.496e11, 2.1e9, -6.3e9)),
    ("nanometre-sun", GM_SUN, (1.0e-9, 2.0e-9, -3.0e-9), (1.496e11, 2.1e9, -6.3e9)),
    ("leo-moon-close", GM_MOON, (37800.0e3, 0.0, 0.0), (3.9e8, 0.0, 0.0)),
    ("leo-jupiter", GM_JUPITER, (7000.0e3, 0.0, 0.0), (7.78e11, 0.0, 0.0)),
    ("leo-moon-transverse", GM_MOON, (0.0, 0.0, 6600.0e3), (3.8e8, 0.0, 0.0)),
)


def _d(v):
    """Exact-Decimal copy of a float vector (repr round-trip, so the reference
    sees the same numbers the double-precision kernel sees)."""
    return tuple(D(repr(c)) for c in v)


def _decimal_reference(mu, r, r_k):
    """The AC's quad-precision reference: the definition, in 60-digit decimal."""
    mu, r, r_k = D(repr(mu)), _d(r), _d(r_k)
    rho = tuple(r[i] - r_k[i] for i in range(3))
    rho_n = sum(c * c for c in rho).sqrt()
    rk_n = sum(c * c for c in r_k).sqrt()
    return tuple(-mu * (rho[i] / rho_n ** 3 + r_k[i] / rk_n ** 3) for i in range(3))


def _norm(v):
    return math.sqrt(sum(float(c) * float(c) for c in v))


def _relative(a, reference):
    return _norm(tuple(a[i] - float(reference[i]) for i in range(3))) / _norm(reference)


def _normwise(A, B):
    """max |A-B| over max |B| -- the honest way to compare a tensor whose
    entries span orders of magnitude (a componentwise relative error on a
    near-zero entry of a tidal tensor is meaningless)."""
    diff = max(abs(A[i][j] - B[i][j]) for i in range(3) for j in range(3))
    scale = max(abs(float(B[i][j])) for i in range(3) for j in range(3))
    return diff / scale


def _sample(r, t=0.0, v=(0.0, 7546.0, 0.0)):
    return EnvironmentSample("GCRS", r, v, t)


# ---------------------------------------------------------------------------
# AC: Battin f(q) matches the quad-precision reference to < 1e-14
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("label,mu,r,r_k", CASES, ids=[c[0] for c in CASES])
def test_grouped_acceleration_holds_quad_precision_when_r_is_tiny_vs_body(label, mu, r, r_k):
    reference = _decimal_reference(mu, r, r_k)
    error = _relative(third_body_acceleration(mu, r, r_k), reference)
    assert error < 1e-14, f"{label}: grouped acceleration {error:.3e} vs decimal reference"
    assert _norm(reference) > 0.0


def test_the_literal_definition_is_the_thing_the_grouping_fixes():
    """The naive form is kept and measured, so "cancellation-free" stays a
    measured gap and not an assertion: the literal definition reaches ~1e-11 for
    a Sun-perturbed LEO state and loses every digit as |r| shrinks, while the
    grouping stays at ~1e-16 on the same cases."""
    worst_grouped = worst_literal = 0.0
    for label, mu, r, r_k in CASES:
        reference = _decimal_reference(mu, r, r_k)
        worst_grouped = max(worst_grouped, _relative(third_body_acceleration(mu, r, r_k), reference))
        worst_literal = max(worst_literal,
                           _relative(third_body_direct_acceleration(mu, r, r_k), reference))
    assert worst_grouped < 1e-14
    assert worst_literal > 1e-1
    assert worst_literal / worst_grouped > 1e3


def test_grouping_and_definition_agree_where_no_cancellation_happens():
    """The grouping is an identity, not an approximation. In geometries where
    the direct term dominates -- a close body, a large spacecraft radius -- the
    literal definition is itself accurate, so the two must agree to roundoff."""
    close = (3.0e8, 1.0e8, -2.0e7)
    for r in ((37800.0e3, 100.0e3, 50.0e3), (0.0, 26600.0e3, 0.0), (-42164.0e3, 0.0, 1000.0e3)):
        grouped = third_body_acceleration(GM_MOON, r, close)
        literal = third_body_direct_acceleration(GM_MOON, r, close)
        assert _relative(grouped, literal) < 1e-13


# ---------------------------------------------------------------------------
# AC: analytical partials to < 1e-12
# ---------------------------------------------------------------------------


def test_tidal_jacobian_is_symmetric_and_source_free():
    """A vacuum tidal field has to be a symmetric traceless tensor (Laplace's
    equation): da/dr = mu(-I/rho^3 + 3 rho rho^T/rho^5) is by construction, and
    if a sign or an index were transposed it would not be. The sign pattern
    under a body on +x -- radial stretch, transverse squeeze -- is the other
    thing a wrong sign would break."""
    r = (7000.0e3, 100.0e3, -50.0e3)
    for r_k in ((1.496e11, 0.0, 0.0), (3.8e8, 0.0, 0.0), (-2.0e10, 1.0e10, 5.0e9)):
        j = third_body_jacobian(GM_SUN, r, r_k)
        for i in range(3):
            for k in range(3):
                assert j[i][k] == pytest.approx(j[k][i], rel=1e-14)
        assert abs(sum(j[i][i] for i in range(3))) < 1e-13 * max(abs(j[i][i]) for i in range(3))
    aligned = third_body_jacobian(GM_SUN, (7000.0e3, 0.0, 0.0), (1.496e11, 0.0, 0.0))
    assert aligned[0][0] > 0.0 > aligned[1][1]
    assert aligned[1][1] == pytest.approx(aligned[2][2], rel=1e-12)


def _complex_step_jacobian(mu, r, r_k, h):
    """The complex-step derivative of the *acceleration kernel*: for an
    analytic function, Im f(x+ih)/h is the derivative to O(h^2) with no
    subtractive cancellation, so it can be made exact to machine precision."""
    columns = []
    for axis in range(3):
        perturbed = list(r)
        perturbed[axis] = complex(r[axis], h)
        columns.append(third_body_acceleration(mu, perturbed, r_k))
    return tuple(tuple(columns[axis][i].imag / h for axis in range(3)) for i in range(3))


def _decimal_central_difference(mu, r, r_k, h):
    """d/da_3b/dr by central differences of the literal definition in 60-digit
    decimal: no cancellation from the subtraction, no rounding to worry about,
    and no shared code with the analytical Jacobian."""
    columns = []
    for axis in range(3):
        plus, minus = list(r), list(r)
        plus[axis] += h
        minus[axis] -= h
        columns.append((_decimal_reference(mu, plus, r_k), _decimal_reference(mu, minus, r_k)))
    return tuple(tuple(float(columns[axis][0][i] - columns[axis][1][i]) / float(D(2) * D(repr(h)))
                       for axis in range(3)) for i in range(3))


@pytest.mark.parametrize("label,mu,r,r_k", CASES[:6], ids=[c[0] for c in CASES[:6]])
def test_jacobian_matches_complex_step_of_the_kernel(label, mu, r, r_k):
    j = third_body_jacobian(mu, r, r_k)
    scale = min(_norm(r), _norm(tuple(r[i] - r_k[i] for i in range(3))))
    best = min(_normwise(j, _complex_step_jacobian(mu, r, r_k, h * scale))
               for h in (1e-4, 1e-6, 1e-8))
    assert best < 1e-12, f"{label}: complex-step Jacobian check {best:.3e}"


@pytest.mark.parametrize("label,mu,r,r_k", CASES[:6], ids=[c[0] for c in CASES[:6]])
def test_jacobian_matches_decimal_central_difference(label, mu, r, r_k):
    j = third_body_jacobian(mu, r, r_k)
    scale = min(_norm(r), _norm(tuple(r[i] - r_k[i] for i in range(3))))
    best = min(_normwise(j, _decimal_central_difference(mu, r, r_k, h * scale))
               for h in (1e-3, 1e-5, 1e-7))
    assert best < 1e-12, f"{label}: decimal finite-difference Jacobian check {best:.3e}"


def test_model_partials_are_the_jacobian_and_the_velocity_block_is_exactly_zero():
    provider = FixedPositionEphemeris({"sun": (1.496e11, 2.1e9, -6.3e9)}, provider_id="frozen-sun")
    model = ThirdBodyGravityModel("sun", provider)
    sample = _sample((7000.0e3, 100.0e3, -50.0e3))
    j_r, j_v = model.partials(sample)
    expected_j = third_body_jacobian(GM_SUN, sample.r_m, provider.position_m("sun", 0.0))
    for i in range(3):
        for k in range(3):
            assert j_r[i][k] == pytest.approx(expected_j[i][k], rel=1e-14)
    assert all(j_v[i][j] == 0.0 for i in range(3) for j in range(3))
    assert model.metadata.supports_partials is True
    assert model.acceleration(sample) == pytest.approx(
        third_body_acceleration(GM_SUN, sample.r_m, provider.position_m("sun", 0.0)), rel=1e-15)


def test_singular_geometry_is_refused_not_silently_inf():
    """A spacecraft on the perturber, or a perturber at the geocentre, is a
    singularity of the model, not a big number."""
    with pytest.raises(EphemerisContractError, match="singular"):
        third_body_acceleration(GM_MOON, (3.8e8, 0.0, 0.0), (3.8e8, 0.0, 0.0))
    with pytest.raises(EphemerisContractError, match="singular"):
        third_body_direct_acceleration(GM_MOON, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    with pytest.raises(EphemerisContractError, match="singular"):
        third_body_jacobian(GM_MOON, (3.8e8, 0.0, 0.0), (3.8e8, 0.0, 0.0))


# ---------------------------------------------------------------------------
# the analytical provider, against the published fit's own invariants
# ---------------------------------------------------------------------------


def _ecliptic(position):
    """(range au, longitude deg, latitude deg) of a GCRS vector, undoing the
    obliquity rotation with the published J2000 obliquity."""
    x, y, z = position
    r = math.sqrt(x * x + y * y + z * z)
    eps = math.radians(J2000_OBLIQUITY_DEG)
    y_ecl = math.cos(eps) * y + math.sin(eps) * z
    z_ecl = -math.sin(eps) * y + math.cos(eps) * z
    return r / AU_M, math.degrees(math.atan2(y_ecl, x)) % 360.0, math.degrees(
        math.atan2(z_ecl, math.hypot(x, y_ecl)))


def test_planet_positions_obey_their_own_published_elements():
    """A row of the published table must reproduce its own a, e and i: the
    heliocentric distance stays inside a(1-e) .. a(1+e) and the ecliptic
    latitude inside +-I. A transposed element or a swapped rate breaks one of
    these long before it breaks anything else."""
    provider = AnalyticalKeplerianEphemeris(bodies=("sun",) + PLANET_BODIES)
    for epoch in (JPL_TABLE1_EPOCH_RANGE_MJD2000[0], -10000.0, 0.0, 9131.25, JPL_TABLE1_EPOCH_RANGE_MJD2000[1]):
        centuries = (epoch - 0.5) / 36525.0  # MJD2000 0.5 is J2000.0
        # the geocentric positions of the provider, closed back up to the Sun:
        # planet - sun = planet - (-barycentre) = heliocentric planet.
        sun = provider.position_m("sun", epoch)
        for name in PLANET_BODIES:
            helio = tuple(provider.position_m(name, epoch)[i] - sun[i] for i in range(3))
            a_au, a_dot, e, e_dot, incl, incl_dot = JPL_KEPLERIAN_ELEMENTS[name][:6]
            a, ecc = (a_au + a_dot * centuries) * AU_M, e + e_dot * centuries
            assert a * (1 - ecc) * (1 - 1e-5) <= _norm(helio) <= a * (1 + ecc) * (1 + 1e-5)
            assert abs(_ecliptic(helio)[2]) <= abs(incl + incl_dot * centuries) + 0.05


def test_the_sun_from_the_fit_matches_almanac_facts():
    """Four facts about the Sun, none of them computed by this package: Earth
    is nearest in the first days of January and furthest in early July, the
    distances are 0.9833 and 1.0167 au, declination crosses zero near the March
    equinox and reaches the obliquity at the June solstice."""
    provider = AnalyticalKeplerianEphemeris(bodies=("sun",))
    epochs = [1.0 + 0.25 * i for i in range(16)]
    distances = [_norm(provider.position_m("sun", t)) / AU_M for t in epochs]
    assert min(distances) < 0.98335
    assert distances[distances.index(min(distances))] == pytest.approx(0.98330, abs=2e-4)
    far = [180.0 + 0.5 * i for i in range(16)]
    far_distances = [_norm(provider.position_m("sun", t)) / AU_M for t in far]
    assert max(far_distances) > 1.01665
    def decl(t):
        pos = provider.position_m("sun", t)
        return math.degrees(math.asin(pos[2] / _norm(pos)))

    assert abs(decl(79.5)) < 0.5
    assert decl(170.0) > 23.2
    assert decl(355.5) < -23.2


def _astropy_direction_error_deg(body, provider, epochs):
    """Angle [deg] between the provider's and astropy's geocentric direction
    of ``body`` at each MJD2000 UTC epoch. astropy (in the locked env for the
    flightlab frame bridge) evaluates the Sun with ERFA's EPV00 series and the
    Moon with ERFA's Meeus-based lunar theory: nothing in orbitopt is involved."""
    pytest.importorskip("astropy")
    from astropy.coordinates import get_body
    from astropy.time import Time
    errors = []
    for t in epochs:
        ref = get_body(body, Time(51544.0 + t, format="mjd", scale="utc")).cartesian.xyz.to_value("m")
        got = provider.position_m(body, t)
        cos = sum(a * b for a, b in zip(ref, got)) / (_norm(tuple(ref)) * _norm(got))
        errors.append(math.degrees(math.acos(min(1.0, cos))))
    return errors


#: Mixed times of day across 1990-2022: a half-day epoch slip moves the Sun
#: 0.5 deg and the Moon 6.6 deg, so it cannot hide in the time-of-day mix.
_ASTROPY_EPOCHS = tuple(-3652.25 + 397.3 * i for i in range(30))


def test_the_sun_direction_matches_astropy():
    """The published fit of the Earth-Moon barycentre is good to ~20 arcsec,
    so the Sun's direction must agree with astropy to well under 0.02 deg,
    including at the MJD2000 origin, 2000-01-01T00:00 UTC (RA 280.73 deg)."""
    provider = AnalyticalKeplerianEphemeris(bodies=("sun",))
    errors = _astropy_direction_error_deg("sun", provider, _ASTROPY_EPOCHS + (0.0,))
    assert max(errors) < 0.02, f"worst Sun direction error {max(errors):.4f} deg"


def test_the_moon_direction_matches_astropy_within_the_mean_orbit_error():
    """A mean lunar orbit omits evection (1.27 deg), variation (0.66 deg) and
    the annual equation (0.19 deg) plus the latitude terms, so the declared
    ~2 deg bounds the mean error (measured 0.89 deg over 5000 epochs
    1975-2049) and 3 deg the worst epoch (measured 2.58 deg there)."""
    provider = AnalyticalKeplerianEphemeris(bodies=("moon",))
    errors = _astropy_direction_error_deg("moon", provider, _ASTROPY_EPOCHS)
    assert sum(errors) / len(errors) < 2.0, f"mean Moon direction error {sum(errors) / len(errors):.2f} deg"
    assert max(errors) < 3.0, f"worst Moon direction error {max(errors):.2f} deg"


def test_the_moon_mean_orbit_is_bounded_and_its_rates_are_the_published_ones():
    """The lunar row is a mean orbit, so the checks are the ones a mean orbit
    can pass: the range stays inside the mean perigee/apogee band, the
    ecliptic latitude inside the mean inclination, and the two published lunar
    rates this set does not store (mean argument of latitude F, mean anomaly l)
    come out of L - node and L - varpi to 1e-8 relative."""
    provider = AnalyticalKeplerianEphemeris(bodies=("moon",))
    a, _, e, _, incl, _, _, l_rate, _, varpi_rate, _, node_rate = LUNAR_MEAN_ELEMENTS
    for epoch in (JPL_TABLE1_EPOCH_RANGE_MJD2000[0], 0.0, 4400.0, JPL_TABLE1_EPOCH_RANGE_MJD2000[1]):
        r = _norm(provider.position_m("moon", epoch))
        assert a * (1 - e) * 0.999 <= r <= a * (1 + e) * 1.001
        assert abs(_ecliptic(provider.position_m("moon", epoch))[2]) <= incl + 0.1
    # Meeus, Astronomical Algorithms, 2nd ed., eqs. 47.4 (M') and 47.5 (F)
    assert (l_rate - node_rate) / 483202.0175233 == pytest.approx(1.0, rel=1e-8)
    assert (l_rate - varpi_rate) / 477198.8675055 == pytest.approx(1.0, rel=1e-8)
    assert 360.0 / (l_rate - node_rate) * 36525.0 == pytest.approx(27.21222, rel=1e-4)
    assert 360.0 / (l_rate - varpi_rate) * 36525.0 == pytest.approx(27.55455, rel=1e-5)
    assert 360.0 / l_rate * 36525.0 == pytest.approx(27.32158, rel=1e-4)
    assert 360.0 / abs(node_rate) * 100.0 == pytest.approx(18.6, rel=0.01)


def test_the_lunar_tide_dominates_the_solar_one_at_leo():
    """The textbook "the lunar tide is about twice the solar tide" is a statement about
    mean distances; the ratio at any instant swings with both orbits. Averaged over a
    full draconitic month at one LEO point it must land near 2.2, and the swing must
    stay inside the distance-driven envelope."""
    provider = AnalyticalKeplerianEphemeris(bodies=LUNISOLAR_BODIES)
    sample = _sample((7000.0e3, 0.0, 0.0))

    def magnitude(body, t):
        model = ThirdBodyGravityModel(body, provider)
        a = model.acceleration(EnvironmentSample(sample.frame, sample.r_m, sample.v_m_s, t))
        return math.sqrt(sum(c * c for c in a))

    ratios = []
    t = 0.0
    while t < 27.321661:
        ratios.append(magnitude("moon", t) / magnitude("sun", t))
        t += 0.25
    assert 1.5 <= min(ratios) and max(ratios) <= 4.0
    assert 1.8 <= sum(ratios) / len(ratios) <= 3.2


def test_third_body_forcing_is_small_and_tidal_not_monopole():
    """What the propagator actually feels is the tidal difference, four orders below the
    body's own monopole pull; and in the aligned geometry it is exactly the closed-form
    difference of the two inverse squares."""
    provider = AnalyticalKeplerianEphemeris(bodies=LUNISOLAR_BODIES)
    for epoch in (0.0, 10.0, 20.0, 40.0, 90.0, 180.0):
        sample = EnvironmentSample("GCRS", (7000.0e3, 0.0, 0.0), (0.0, 7546.0, 0.0), epoch)
        a = ThirdBodyGravityModel("sun", provider).acceleration(sample)
        magnitude = math.sqrt(sum(c * c for c in a))
        r_k = provider.position_m("sun", epoch)
        rho = _norm(tuple(sample.r_m[i] - r_k[i] for i in range(3)))
        monopole = GM_SUN / rho**2
        assert 2.5e-7 < magnitude < 6.0e-7
        assert magnitude < 1e-3 * monopole
    aligned = FixedPositionEphemeris({"sun": (1.496e11, 0.0, 0.0)})
    a = ThirdBodyGravityModel("sun", aligned).acceleration(
        EnvironmentSample("GCRS", (7000.0e3, 0.0, 0.0), (0.0, 7546.0, 0.0), 0.0))
    rho, r_k = 1.496e11 - 7000.0e3, 1.496e11
    assert a[1] == 0.0 and a[2] == 0.0
    assert a[0] == pytest.approx(GM_SUN * (1.0 / rho**2 - 1.0 / r_k**2), rel=1e-13)


def test_earth_is_refused_as_a_perturber_and_unknown_names_too():
    assert CENTRAL_BODY == "earth"
    with pytest.raises(EphemerisContractError, match="central body"):
        require_perturbing_body("Earth", "test")
    with pytest.raises(EphemerisContractError, match="central body"):
        ThirdBodyGravityModel("earth", AnalyticalKeplerianEphemeris())
    with pytest.raises(EphemerisContractError, match="unknown third body"):
        ThirdBodyGravityModel("earht", AnalyticalKeplerianEphemeris())
    with pytest.raises(EphemerisContractError, match="central body"):
        AnalyticalKeplerianEphemeris(bodies=("earth",))
    assert known_bodies() == tuple(sorted(PERTURBING_BODIES))
    assert "earth" not in known_bodies()


def test_a_model_only_uses_bodies_its_provider_delivers():
    provider = FixedPositionEphemeris({"mars": (1.5e11, 0.0, 0.0)}, provider_id="mars-only")
    with pytest.raises(EphemerisContractError, match="does not deliver"):
        ThirdBodyGravityModel("sun", provider)
    with pytest.raises(EphemerisContractError, match="no positions"):
        FixedPositionEphemeris({}, provider_id="empty")


def test_a_callable_over_a_kernel_is_the_high_fidelity_seam():
    """E18/E19's integration point: one callable returning a GCRS position is
    all a third-body model needs, and the model's own fidelity, accuracy claim
    and epoch range follow the provider, not the other way round."""
    analytic = AnalyticalKeplerianEphemeris(bodies=LUNISOLAR_BODIES)
    de440 = CallableEphemeris(analytic.position_m, provider_id="de440-via-spice",
                              epoch_range_mjd2000=(-3000.0, 4000.0),
                              accuracy_note="DE440 fit, body positions to ~10 m",
                              source="JPL DE440 through the E19 SPICE kernel wrapper", as_of="2024")
    model = ThirdBodyGravityModel("moon", de440)
    meta = model.metadata
    assert meta.fidelity == "high-fidelity"
    assert "DE440" in meta.accuracy
    assert meta.validity.min_epoch_mjd2000 == -3000.0
    assert meta.validity.max_epoch_mjd2000 == 4000.0
    items = {s.item for s in meta.provenance}
    assert {"gm_moon", "ephemeris_de440-via-spice", "battin_f_q_grouping"} <= items
    sample = _sample((7000.0e3, 0.0, 0.0))
    assert model.acceleration(sample) == pytest.approx(
        ThirdBodyGravityModel("moon", analytic).acceleration(sample), rel=1e-14)
    assert model.parameters()["ephemeris"] == "de440-via-spice"
    assert model.with_parameters({"ephemeris": "de440-via-spice"}).metadata.fidelity \
        == "high-fidelity"


def test_provider_and_model_contracts_fail_closed():
    analytic = AnalyticalKeplerianEphemeris()
    with pytest.raises(EphemerisContractError, match="callable"):
        CallableEphemeris("not-callable", provider_id="bad")
    with pytest.raises(EphemerisContractError, match="does not deliver"):
        analytic.position_m("mars", 0.0)
    with pytest.raises(EphemerisContractError, match="finite"):
        analytic.position_m("sun", float("nan"))
    with pytest.raises(ValidityViolationError, match="outside the fitted range"):
        analytic.position_m("sun", 30000.0)
    for bad in (lambda b, t: (float("nan"), 0.0, 0.0), lambda b, t: (1.0, 2.0),
                lambda b, t: ("x", 0.0, 0.0)):
        provider = CallableEphemeris(bad, provider_id="bad-position", bodies=("sun",))
        with pytest.raises(EphemerisContractError):
            provider.position_m("sun", 0.0)
    with pytest.raises(EphemerisContractError, match="high-fidelity"):
        CallableEphemeris(analytic.position_m, provider_id="bad-fidelity", fidelity="full-fidelity")
    frozen = FixedPositionEphemeris({"sun": (1.496e11, 0.0, 0.0)})
    assert frozen.fidelity == "analytic"
    assert frozen.frame == "GCRS"
    with pytest.raises(ValidityViolationError, match="outside the fitted range"):
        ThirdBodyGravityModel("sun", CallableEphemeris(
            analytic.position_m, provider_id="bounded", epoch_range_mjd2000=(0.0, 100.0),
            bodies=("sun",))).acceleration(_sample((7000.0e3, 0.0, 0.0), t=500.0))


# ---------------------------------------------------------------------------
# AC: registered in the Force Model Registry, with provenance and epoch range
# ---------------------------------------------------------------------------


def test_models_register_with_ephemeris_provenance_and_epoch_range():
    registry = ForceModelRegistry(builtin_models())
    models = third_body_models(bodies=LUNISOLAR_BODIES + PLANET_BODIES)
    assert len(models) == 9
    for model in models:
        registry.register(model)
    assert set(registry.ids()) >= {"third-body-sun", "third-body-moon", "third-body-jupiter"}
    meta = registry.get("third-body-sun").metadata
    assert meta.frame == "GCRS"
    assert meta.fidelity == "analytic"
    assert (meta.validity.min_epoch_mjd2000, meta.validity.max_epoch_mjd2000) \
        == JPL_TABLE1_EPOCH_RANGE_MJD2000
    assert meta.validity.on_breach == "error"
    assert "ephemeris" in meta.validity.note
    gm_items = [s for s in meta.provenance if s.item == "gm_sun"]
    assert gm_items[0].provenance == "official" and "DE440" in gm_items[0].source
    # the built-ins are untouched: third-body models are opt-in, not a new default
    # (E20-04 grew the built-in set to eight; no third-body model joined it)
    assert len(builtin_models()) == 8
    assert set(default_registry().ids()) == {"earth-two-body", "earth-j2", "earth-gravity-egm2008-70",
                                             "earth-drag-exponential", "sun-srp-cannonball",
                                             "earth-drag-usstd1976", "earth-drag-harris-priester",
                                             "earth-drag-empirical-thermosphere"}


def test_stack_round_trip_and_toggling_of_the_lunisolar_pair():
    registry = ForceModelRegistry(builtin_models())
    for model in third_body_models():
        registry.register(model)
    stack = ForceModelStack.build(registry, "GCRS",
                                  ["earth-two-body", "earth-j2", "third-body-sun",
                                   {"model": "third-body-moon", "enabled": False}])
    sample = _sample((EARTH_EQUATORIAL_RADIUS_M + 400.0e3, 10.0e3, 5.0e3), t=4400.0)
    assert stack.enabled_ids() == ("earth-two-body", "earth-j2", "third-body-sun")
    total = stack.acceleration(sample)
    parts = [registry.get(mid).acceleration(sample)
             for mid in ("earth-two-body", "earth-j2", "third-body-sun")]
    for i in range(3):
        assert total[i] == pytest.approx(sum(p[i] for p in parts), rel=1e-12)
    text = stack.to_json()
    parsed = ForceModelStack.from_json(registry, text)
    assert parsed.canonical_digest() == stack.canonical_digest()
    assert parsed.to_json() == text
    doc = json.loads(text)
    entry = next(e for e in doc["entries"] if e["model"] == "third-body-sun")
    assert entry["parameters"]["body"] == "sun"
    assert isinstance(entry["parameters"]["mu_m3_s2"], float)
    assert isinstance(entry["parameters"]["ephemeris"], str)
    on = stack.with_enabled("third-body-moon", True)
    moon = registry.get("third-body-moon").acceleration(sample)
    for i in range(3):
        assert on.acceleration(sample)[i] == pytest.approx(total[i] + moon[i], rel=1e-12)
    j_r, j_v = on.partials(sample)
    sun_r, _ = registry.get("third-body-sun").partials(sample)
    two_r = registry.get("earth-two-body").partials(sample)[0][0][0]
    j2_r = registry.get("earth-j2").partials(sample)[0][0][0]
    assert j_r[0][0] == pytest.approx(two_r + j2_r + sun_r[0][0], rel=1e-10)
    assert all(j_v[i][j] == 0.0 for i in range(3) for j in range(3))


def test_epoch_outside_the_ephemeris_range_is_refused_through_the_stack():
    """2060 AD is outside the 1800-2050 the analytic fit was made for, so a
    model running on it must refuse rather than extrapolate: the epoch bound is
    the ephemeris' validity interval, enforced as a breach like any other."""
    registry = ForceModelRegistry(builtin_models())
    registry.register(ThirdBodyGravityModel("sun"))
    stack = ForceModelStack.build(registry, "GCRS", ["third-body-sun"])
    inside = _sample((7000.0e3, 0.0, 0.0), t=9000.0)
    assert stack.acceleration(inside) == pytest.approx(
        registry.get("third-body-sun").acceleration(inside), rel=1e-15)
    with pytest.raises(ValidityViolationError):
        stack.acceleration(_sample((7000.0e3, 0.0, 0.0), t=22000.0))
    with pytest.raises(ValidityViolationError):
        registry.get("third-body-sun").acceleration(_sample((7000.0e3, 0.0, 0.0), t=-90000.0))


def test_identity_parameters_cannot_be_repointed():
    """'body' and 'ephemeris' name the model, so a configuration that tries to
    move one to another body, or to an ephemeris it cannot reconstruct, fails
    instead of silently changing what a registered id means."""
    model = ThirdBodyGravityModel("moon")
    assert model.parameters() == {"body": "moon", "mu_m3_s2": GM_MOON,
                                  "ephemeris": "analytic-keplerian-jpl-1800-2050"}
    for key, value in (("body", "sun"), ("ephemeris", "de440-via-spice")):
        with pytest.raises(ContractRegistrationError, match="does not match"):
            model.with_parameters({key: value})
    with pytest.raises(ContractRegistrationError, match="unknown parameter"):
        model.with_parameters({"gm_sun": 1.0})
    with pytest.raises(ContractRegistrationError, match="finite and positive"):
        ThirdBodyGravityModel("moon", AnalyticalKeplerianEphemeris(), gm_m3_s2=-1.0)
    same = model.with_parameters(model.parameters())
    assert same.metadata == model.metadata
    assert same.parameters() == model.parameters()


def test_a_gm_override_is_disclosed_as_one():
    """Sensitivity studies legitimately want a perturbed GM; what they must not
    get is the catalogue's citation attached to a number the catalogue does not
    contain."""
    model = ThirdBodyGravityModel("sun", gm_m3_s2=GM_SUN * 1.1)
    assert model.mu_m3_s2 == pytest.approx(GM_SUN * 1.1)
    meta = model.metadata
    assert "overridden" in meta.accuracy
    override = [s for s in meta.provenance if s.item == "gm_sun_override"]
    assert override and override[0].provenance == "illustrative"
    sample = _sample((7000.0e3, 0.0, 0.0))
    assert _norm(model.acceleration(sample)) == pytest.approx(
        _norm(ThirdBodyGravityModel("sun").acceleration(sample)) * 1.1, rel=1e-12)
    assert model.with_parameters(model.parameters()).metadata == meta
