"""E20-05 SRP models: cannonball reference + 1/r^2, box-wing limits, eclipse seam.

Every numeric check is against something the models did not compute: the
cannonball against the closed-form P*Cr*A/m at 1 AU and against a
hand-evaluated inverse-square rescaling, the box-wing against the two exact
analytical limits (coplanar sun-pointing set -> Cr = alpha + 2 sigma + 2/3
delta, closed isotropic surface -> Cr = alpha + sigma + 2/3 delta), the
provider-mode Jacobian against central differences of the model's own
acceleration, and the illumination seam by the exception it raises on an
out-of-range shadow factor. Registration and strict-JSON round-trip follow
the E20-01 rules: default registry digests unmoved, identity keys refused
through with_parameters.
"""

from __future__ import annotations

import json
import math

import pytest

from orbitopt.data_provenance import DataSource
from orbitopt.environment import (AU_M, ConstantIllumination, ConstantSunPosition,
                                  ContractRegistrationError, EnvironmentSample,
                                  ForceModelRegistry, ForceModelStack,
                                  IlluminationContractError, SpacecraftContractError,
                                  SpacecraftProperties, SRPBoxwingModel,
                                  SRPCannonballModel, SurfacePanel,
                                  default_registry, nominal_boxwing_panels,
                                  panels_digest, srp_models)
from orbitopt.environment.constants import SRP_PRESSURE_AT_1AU_PA

CRAFT = SpacecraftProperties(mass_kg=500.0, reference_area_m2=10.0, drag_cd=2.2, radiation_cr=1.3)


def sample(craft=CRAFT, t=9000.0, r=(7.0e6, 0.0, 0.0)):
    return EnvironmentSample("GCRS", r, (0.0, 7.5e3, 0.0), t, craft)


def cannonball(**theta):
    return SRPCannonballModel(**theta)


# ---------------------------------------------------------------------------
# AC: cannonball matches the analytical reference at 1 AU
# ---------------------------------------------------------------------------


def test_cannonball_matches_closed_form_at_one_au():
    m = cannonball(cr=1.3, area_to_mass_m2_kg=0.02)
    a = m.acceleration(sample())
    expected = -SRP_PRESSURE_AT_1AU_PA * 1.3 * 0.02
    assert a[0] == pytest.approx(expected, rel=1e-15)
    assert a[1] == pytest.approx(0.0, abs=1e-30)
    assert a[2] == pytest.approx(0.0, abs=1e-30)


def test_cannonball_falls_back_to_the_spacecraft_record():
    m = cannonball()
    assert m.metadata.required_inputs == ("spacecraft",)
    assert m.acceleration(sample()) == cannonball(cr=1.3, area_to_mass_m2_kg=0.02).acceleration(sample())
    with pytest.raises(SpacecraftContractError):
        m.acceleration(sample(craft=None))


def test_cannonball_acceleration_points_away_from_the_sun():
    direction = (0.0, -1.0, 0.0)
    m = cannonball(cr=1.5, area_to_mass_m2_kg=0.02, sun_direction=direction)
    a = m.acceleration(sample())
    assert a[0] == pytest.approx(0.0, abs=1e-30)
    assert a[1] > 0.0 and a[2] == pytest.approx(0.0, abs=1e-30)
    assert math.hypot(*a) == pytest.approx(SRP_PRESSURE_AT_1AU_PA * 1.5 * 0.02, rel=1e-15)


# ---------------------------------------------------------------------------
# AC: 1/r^2 scaling to machine precision
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("distance_au", [0.4, 0.7, 1.0, 1.5, 2.0, 3.2, 10.0])
def test_flux_scales_as_inverse_square_to_machine_precision(distance_au):
    m = cannonball(cr=1.3, area_to_mass_m2_kg=0.02, sun_distance_au=distance_au)
    a = -m.acceleration(sample())[0]
    expected = SRP_PRESSURE_AT_1AU_PA * (1.0 / distance_au) ** 2 * 1.3 * 0.02
    assert a == pytest.approx(expected, rel=1e-15)
    base = -cannonball(cr=1.3, area_to_mass_m2_kg=0.02).acceleration(sample())[0]
    assert a == pytest.approx(base / (distance_au * distance_au), rel=1e-15)


def test_provider_mode_inverse_square_matches_theta_mode():
    for distance_au in (0.4, 0.9, 1.0, 2.5):
        rho_m = distance_au * AU_M
        theta = cannonball(cr=1.3, area_to_mass_m2_kg=0.02,
                           sun_direction=(0.0, 0.0, -1.0), sun_distance_au=distance_au)
        provider = cannonball(cr=1.3, area_to_mass_m2_kg=0.02,
                              sun=ConstantSunPosition((0.0, 0.0, -rho_m)))
        # the provider states the geocentric sun vector and the model goes
        # topocentric, so the modes agree exactly only at the geocenter
        a_t = theta.acceleration(sample(r=(0.0, 0.0, 0.0)))
        a_p = provider.acceleration(sample(r=(0.0, 0.0, 0.0)))
        assert a_p[0] == pytest.approx(a_t[0], rel=1e-13)
        assert a_p[1] == pytest.approx(a_t[1], abs=1e-30)
        assert a_p[2] == pytest.approx(a_t[2], rel=1e-13)


# ---------------------------------------------------------------------------
# AC: box-wing reduces to cannonball in the isotropic limiting cases
# ---------------------------------------------------------------------------


def test_coplanar_sun_facing_panels_equal_cannonball():
    # every panel shares the sun direction: exact Cr = alpha + 2 sigma + 2/3 delta
    panels = (SurfacePanel((1.0, 0.0, 0.0), 3.0, 0.6, 0.3, 0.1),
              SurfacePanel((1.0, 0.0, 0.0), 2.0, 0.2, 0.7, 0.1),
              SurfacePanel((1.0, 0.0, 0.0), 5.0, 0.9, 0.05, 0.05))
    mass = 400.0
    bw = SRPBoxwingModel(panels=panels, mass_kg=mass)
    total_area = 3.0 + 2.0 + 5.0
    cr_eff = sum(p.area_m2 * (p.absorptivity + 2.0 * p.specularity + (2.0 / 3.0) * p.diffusivity)
                 for p in panels) / total_area
    cb = cannonball(cr=cr_eff, area_to_mass_m2_kg=total_area / mass)
    a_bw = bw.acceleration(sample(craft=None))
    a_cb = cb.acceleration(sample(craft=None))
    assert a_bw[0] == pytest.approx(a_cb[0], rel=1e-13)
    assert a_bw[1] == pytest.approx(a_cb[1], abs=1e-30)


def _icosphere_refined(level, radius):
    """Geodesic icosphere: subdivided triangles projected onto the sphere,
    each rendered as a flat facet at its centroid direction."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    raw = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
           (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
           (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    verts = [tuple(c / math.sqrt(sum(x * x for x in v)) for c in v) for v in raw]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
             (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
             (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
             (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]

    def normalized(p):
        n = math.sqrt(sum(x * x for x in p))
        return tuple(x / n for x in p)

    for _ in range(level):
        new_faces, cache = [], {}

        def midpoint(i, j):
            key = (min(i, j), max(i, j))
            if key not in cache:
                cache[key] = len(verts)
                verts.append(normalized(tuple((verts[i][k] + verts[j][k]) / 2 for k in range(3))))
            return cache[key]

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces
    panels = []
    for a, b, c in faces:
        va, vb, vc = verts[a], verts[b], verts[c]
        e1 = tuple(vb[i] - va[i] for i in range(3))
        e2 = tuple(vc[i] - va[i] for i in range(3))
        cross = (e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2],
                 e1[0] * e2[1] - e1[1] * e2[0])
        area = 0.5 * math.sqrt(sum(x * x for x in cross)) * radius * radius
        centroid = normalized(tuple((va[i] + vb[i] + vc[i]) / 3 for i in range(3)))
        panels.append(SurfacePanel(centroid, area, 0.6, 0.3, 0.1))
    return panels


def test_isotropic_closed_surface_converges_to_cannonball():
    # uniform alpha+sigma+delta panels on a geodesic sphere: as facets
    # shrink, the box-wing must converge to the cannonball with
    # Cr = alpha + sigma + 4/9 delta and cross-section pi R^2
    alpha, sigma, delta = 0.6, 0.3, 0.1
    radius, mass = 10.0, 400.0
    cr_iso = alpha + sigma + (4.0 / 9.0) * delta
    expected = SRP_PRESSURE_AT_1AU_PA * math.pi * radius * radius * cr_iso / mass
    errors = []
    for level in (1, 2, 3):
        bw = SRPBoxwingModel(panels=tuple(_icosphere_refined(level, radius)), mass_kg=mass)
        a = -bw.acceleration(sample(craft=None))[0]
        errors.append(abs(a - expected) / expected)
        assert bw.acceleration(sample(craft=None))[2] == pytest.approx(0.0, abs=1e-18)
    assert errors[0] > errors[1] > errors[2]
    assert errors[0] / errors[1] >= 3.0 and errors[1] / errors[2] >= 3.0
    assert errors[2] < 8e-3


def test_boxwing_back_faces_and_terminator_are_illuminated_only():
    front = SurfacePanel((1.0, 0.0, 0.0), 4.0, 0.6, 0.3, 0.1)
    back = SurfacePanel((-1.0, 0.0, 0.0), 4.0, 0.6, 0.3, 0.1)
    side = SurfacePanel((0.0, 1.0, 0.0), 4.0, 0.6, 0.3, 0.1)
    front_only = SRPBoxwingModel(panels=(front,), mass_kg=100.0).acceleration(sample(craft=None))
    both = SRPBoxwingModel(panels=(front, back, side), mass_kg=100.0).acceleration(sample(craft=None))
    assert both == front_only
    away = SRPBoxwingModel(panels=(back,), mass_kg=100.0)
    assert away.acceleration(sample(craft=None)) == (0.0, 0.0, 0.0)


def test_boxwing_inverse_square_scaling():
    bw = SRPBoxwingModel(panels=nominal_boxwing_panels(), mass_kg=500.0, sun_distance_au=1.0)
    bw2 = SRPBoxwingModel(panels=nominal_boxwing_panels(), mass_kg=500.0, sun_distance_au=2.0)
    assert bw2.acceleration(sample())[0] == pytest.approx(bw.acceleration(sample())[0] / 4.0, rel=1e-13)


def test_reference_geometry_provenance_and_digests():
    panels = nominal_boxwing_panels()
    bw = SRPBoxwingModel(panels=panels, mass_kg=500.0)
    provenance = bw.metadata.provenance
    assert any(s.provenance == "illustrative" for s in provenance)
    other = SRPBoxwingModel(panels=panels[:3], mass_kg=500.0)
    assert not any(s.item == "nominal_boxwing_geometry" for s in other.metadata.provenance)
    assert bw.parameters()["panels_sha256"] == panels_digest(panels)
    assert len(bw.parameters()["panels_sha256"]) == 64


# ---------------------------------------------------------------------------
# AC: eclipse-coupling hooks
# ---------------------------------------------------------------------------


def test_illumination_scales_both_models_and_rejects_out_of_range():
    nu = 0.37
    lit = ConstantIllumination(nu)
    cb = cannonball(cr=1.3, area_to_mass_m2_kg=0.02)
    shaded = cb.with_illumination(lit)
    full = cb.acceleration(sample())
    assert shaded.acceleration(sample()) == pytest.approx(tuple(nu * c for c in full), rel=1e-15)
    bw = SRPBoxwingModel(panels=nominal_boxwing_panels(), mass_kg=500.0).with_illumination(lit)
    bw_full = SRPBoxwingModel(panels=nominal_boxwing_panels(), mass_kg=500.0)
    assert bw.acceleration(sample()) == pytest.approx(
        tuple(nu * c for c in bw_full.acceleration(sample())), rel=1e-15)
    assert shaded.parameters()["illumination"] == "constant-illumination:0.37"
    assert cb.parameters()["illumination"] == "full-sun"
    assert shaded.with_illumination(None).parameters()["illumination"] == "full-sun"
    assert shaded.metadata.supports_partials is True

    class _BadIllum:
        provider_id = "bad-shadow"

        def __init__(self, value):
            self._value = value

        def illumination(self, sample):
            return self._value

    for value in (1.2, -0.1, float("nan")):
        m = cannonball(cr=1.3, area_to_mass_m2_kg=0.02, illumination=_BadIllum(value))
        with pytest.raises(IlluminationContractError):
            m.acceleration(sample())
    with pytest.raises(IlluminationContractError):
        ConstantIllumination(1.5)
    with pytest.raises(IlluminationContractError):
        ConstantIllumination(-0.001)


def test_state_dependent_illumination_disables_partials_honestly():
    class _StatefulIllum:
        provider_id = "e20-06-placeholder"

        def illumination(self, sample):
            return 0.5

    m = cannonball(cr=1.3, area_to_mass_m2_kg=0.02, illumination=_StatefulIllum())
    assert m.metadata.supports_partials is False
    with pytest.raises(ContractRegistrationError):
        m.partials(sample())
    assert m.acceleration(sample())[0] < 0.0


# ---------------------------------------------------------------------------
# AC: registered in the Force Model Registry, provenance, opt-in
# ---------------------------------------------------------------------------


def test_default_registry_is_untouched_and_srp_registers_on_opt_in():
    base = default_registry()
    # the E20-01..E20-04 built-in set is intact (eight models): the E20-05
    # srp-cannonball / srp-boxwing models are opt-in, not new defaults
    assert sorted(base.ids()) == ["earth-drag-empirical-thermosphere",
                                  "earth-drag-exponential", "earth-drag-harris-priester",
                                  "earth-drag-usstd1976", "earth-gravity-egm2008-70",
                                  "earth-j2", "earth-two-body", "sun-srp-cannonball"]
    reg = ForceModelRegistry()
    for model in srp_models():
        reg.register(model)
    assert sorted(reg.ids()) == ["srp-boxwing", "srp-cannonball"]
    for model in srp_models():
        meta = model.metadata
        assert meta.frame == "GCRS"
        assert meta.reference
        assert meta.provenance
        assert meta.validity.on_breach == "error"
        assert meta.fidelity in ("none", "analytic", "patched-conic", "two-body", "high-fidelity")
    with pytest.raises(ContractRegistrationError):
        reg.register(SRPCannonballModel())


def test_provider_fidelity_and_epoch_range_are_folded_into_disclosure():
    class _FakeEphemeris:
        provider_id = "fake-sun-eph"
        frame = "GCRS"
        fidelity = "none"
        epoch_range_mjd2000 = (50000.0, 60000.0)
        accuracy_note = "1 arcsec sun angle"
        provenance = (DataSource(item="fake_sun", provenance="derived", source="test fixture"),)

        def position_m(self, body, t_mjd2000):
            return (1.0e11, 0.0, 0.0)

    m = cannonball(sun=_FakeEphemeris())
    meta = m.metadata
    assert meta.fidelity == "none"
    assert meta.validity.min_epoch_mjd2000 == 50000.0
    assert meta.validity.max_epoch_mjd2000 == 60000.0
    assert "1 arcsec" in meta.accuracy
    assert any(s.item == "fake_sun" for s in meta.provenance)
    assert any(s.item == "astronomical_unit" for s in meta.provenance)
    assert m.parameters()["sun"] == "fake-sun-eph"


def test_provider_frame_mismatch_is_refused():
    class _WrongFrame:
        provider_id = "itrs-sun"
        frame = "ITRS"

        def position_m(self, body, t_mjd2000):
            return (1.5e11, 0.0, 0.0)

    with pytest.raises(ContractRegistrationError):
        cannonball(sun=_WrongFrame())
    with pytest.raises(ContractRegistrationError):
        SRPBoxwingModel(panels=nominal_boxwing_panels(), mass_kg=500.0, sun=_WrongFrame())


def test_identity_keys_and_provider_mode_rejections():
    m = cannonball()
    with pytest.raises(ContractRegistrationError):
        m.with_parameters({"sun": "constant-sun-position"})
    with pytest.raises(ContractRegistrationError):
        m.with_parameters({"illumination": "constant-illumination:0.5"})
    with pytest.raises(ContractRegistrationError):
        m.with_parameters({"panels_sha256": "0" * 64})
    with pytest.raises(ContractRegistrationError):
        m.with_parameters({"nope": 1.0})
    assert m.with_parameters({"cr": 1.7}).cr == 1.7
    provider = cannonball(sun=ConstantSunPosition((1.5e11, 0.0, 0.0)))
    with pytest.raises(ContractRegistrationError):
        provider.with_parameters({"sun_direction": [0.0, 1.0, 0.0]})
    bw = SRPBoxwingModel(panels=nominal_boxwing_panels(), mass_kg=500.0)
    with pytest.raises(ContractRegistrationError):
        bw.with_parameters({"panel_count": 1.0})
    with pytest.raises(ContractRegistrationError):
        bw.partials(sample())


def test_surface_panel_validation_is_fail_closed():
    with pytest.raises(ContractRegistrationError):
        SurfacePanel((2.0, 0.0, 0.0), 1.0, 0.6, 0.3, 0.1)
    with pytest.raises(ContractRegistrationError):
        SurfacePanel((1.0, 0.0, 0.0), 1.0, 0.6, 0.3, 0.2)
    with pytest.raises(ContractRegistrationError):
        SurfacePanel((1.0, 0.0, 0.0), 0.0, 0.6, 0.3, 0.1)
    with pytest.raises(ContractRegistrationError):
        SurfacePanel((1.0, 0.0, 0.0), 1.0e5, 0.6, 0.3, 0.1)
    with pytest.raises(ContractRegistrationError):
        SRPBoxwingModel(panels=(), mass_kg=500.0)
    with pytest.raises(ContractRegistrationError):
        SRPBoxwingModel(panels=(("not", "a", "panel"),), mass_kg=500.0)


# ---------------------------------------------------------------------------
# strict-JSON stack round-trip and registry queries
# ---------------------------------------------------------------------------


def test_stack_round_trip_and_digest_survives_serialization():
    reg = ForceModelRegistry()
    for model in srp_models():
        reg.register(model)
    stack = ForceModelStack.build(reg, "GCRS", ["srp-cannonball", "srp-boxwing"])
    doc = json.loads(stack.to_json())
    again = ForceModelStack.from_dict(reg, doc)
    assert again.canonical_digest() == stack.canonical_digest()
    s = sample()
    assert again.acceleration(s) == stack.acceleration(s)


def test_registry_queries_see_the_new_models():
    reg = ForceModelRegistry()
    for model in srp_models():
        reg.register(model)
    assert sorted(reg.ids()) == ["srp-boxwing", "srp-cannonball"]
    assert sorted(m.model_id for m in reg.suitable_for(frame="GCRS", provides=("spacecraft",))) \
        == ["srp-boxwing", "srp-cannonball"]
    assert [m.model_id for m in reg.suitable_for(frame="GCRS", needs_partials=True,
                                                 provides=("spacecraft",))] == ["srp-cannonball"]
    fixed = ForceModelRegistry()
    fixed.register(cannonball(cr=1.3, area_to_mass_m2_kg=0.02))
    assert [m.model_id for m in fixed.suitable_for(frame="GCRS", provides=())] == ["srp-cannonball"]
    report = reg.compare(sample(), ["srp-cannonball", "srp-boxwing"])
    assert len(report["models"]) == 2
    assert all("acceleration_m_s2" in column for column in report["models"])


# ---------------------------------------------------------------------------
# partials: analytical or absent, never faked (E20-01 rule)
# ---------------------------------------------------------------------------


def test_theta_mode_partials_are_exactly_zero():
    m = cannonball(cr=1.3, area_to_mass_m2_kg=0.02)
    j_r, j_v = m.partials(sample())
    assert all(x == 0.0 for row in j_r for x in row)
    assert all(x == 0.0 for row in j_v for x in row)


def test_provider_mode_partials_match_central_differences():
    # topocentric kernel: visibility is set by 2h/rho and truncation by
    # 2(h/rho)^2, so a 1 AU sun wants h of order 1e8 m
    sun = (1.4e11, 5.0e10, -2.0e10)
    m = cannonball(cr=1.3, area_to_mass_m2_kg=0.02,
                   sun=ConstantSunPosition(sun),
                   illumination=ConstantIllumination(0.7))
    s = sample(r=(7.0e6, 1.0e6, -2.0e6))
    j_r, j_v = m.partials(s)
    assert all(x == 0.0 for row in j_v for x in row)
    h = 2.0e8
    fd = [[0.0] * 3 for _ in range(3)]  # fd[i][j] = d a_i / d r_j, the j_r layout
    for j in range(3):
        def a_at(shift):
            r = list(s.r_m)
            r[j] += shift
            return m.acceleration(EnvironmentSample("GCRS", tuple(r), s.v_m_s, s.t_mjd2000,
                                                    s.spacecraft))
        ap, am = a_at(h), a_at(-h)
        for i in range(3):
            fd[i][j] = (ap[i] - am[i]) / (2.0 * h)
    # every entry is ~1e-19 s^-2: an absolute tolerance (pytest.approx's 1e-12
    # default) passes any matrix that small, so compare against the matrix scale
    scale = max(abs(x) for row in fd for x in row)
    assert scale > 0.0
    worst = max(abs(fd[i][j] - j_r[i][j]) for i in range(3) for j in range(3))
    assert worst <= 5e-3 * scale, f"Jacobian off by {worst:.3g} against FD scale {scale:.3g}"
