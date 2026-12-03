"""E20-01 space environment contract: registry, composition, frames, strict JSON.

Each acceptance criterion gets its own tests, and every numeric check is
against something the contract did not compute: analytical partials against
central differences of the model's own acceleration, drag's co-rotating wind
against a hand-evaluated v_rel, SRP against the closed-form P*Cr*A/m, and
two-body magnitude against MU/r^2. Composition is sum-equality against
separately evaluated members, frame and validity gates by the exceptions
they raise, and the strict-JSON round-trip by digest identity plus rejection
of every document shape that must not parse.
"""

from __future__ import annotations

import json
import math
import warnings

import pytest

from orbitopt.data_provenance import DataSource
from orbitopt.environment import (BREACH_POLICIES, CannonballSRPModel,
                                  CentralGravityModel, ConfigSerializationError,
                                  ContractRegistrationError, EARTH_OMEGA_RAD_S,
                                  EnvironmentSample, FrameContractError,
                                  ForceModelMetadata, ForceModelRegistry,
                                  ForceModelStack, INERTIAL_FRAMES,
                                  J2GravityModel, MU_EARTH_M3_S2,
                                  SpacecraftContractError, SpacecraftProperties,
                                  SpaceEnvironmentError, STACK_SCHEMA_VERSION,
                                  ValidityDomain, ValidityViolationError,
                                  builtin_models, check_domain, default_registry,
                                  enforce_findings)
from orbitopt.environment.constants import EARTH_EQUATORIAL_RADIUS_M
from orbitopt.environment.contract import ForceModel

RE_E = EARTH_EQUATORIAL_RADIUS_M
CRAFT = SpacecraftProperties(mass_kg=500.0, reference_area_m2=10.0, drag_cd=2.2, radiation_cr=1.3)


def leo_sample(craft=CRAFT, t=9000.0):
    return EnvironmentSample("GCRS", (RE_E + 400.0e3, 1.0e3, 5.0e2),
                             (100.0, 7000.0, 1.0e3), t, craft)


class _PluggedModel:
    """A third-party model that only satisfies the protocol -- the plug-in
    proof: no registry or stack code changes to make it usable."""

    model_id = "third-party-thrust"

    def __init__(self, a0=1e-4):
        self._a0 = float(a0)

    @property
    def metadata(self):
        return ForceModelMetadata(
            model_id=self.model_id, frame="GCRS",
            validity=ValidityDomain(0.0, None, None, None), fidelity="analytic",
            accuracy="constant by construction", reference="test fixture",
            provenance=(DataSource(item="a0", provenance="illustrative", source="test fixture"),),
            supports_partials=False)

    def acceleration(self, sample):
        return (self._a0, 0.0, 0.0)

    def parameters(self):
        return {"a0": self._a0}

    def with_parameters(self, theta):
        return _PluggedModel(float(theta["a0"]))


# ---------------------------------------------------------------------------
# AC: every registered model exposes explicit metadata
# ---------------------------------------------------------------------------


def test_default_registry_full_disclosure():
    registry = default_registry()
    assert registry.ids() == tuple(sorted(registry.ids()))
    assert len(registry) == 8  # E20-04 added the three tiered atmosphere models
    for model in builtin_models():
        meta = model.metadata
        assert meta.reference.strip() and meta.accuracy.strip()
        assert meta.provenance, f"{meta.model_id} carries no provenance"
        assert meta.frame in INERTIAL_FRAMES
        assert meta.validity.on_breach in BREACH_POLICIES
        report = json.dumps(meta.to_dict(), allow_nan=False)
        assert ForceModelMetadata.from_dict(json.loads(report)) == meta


def test_registration_fails_closed_on_missing_disclosure():
    registry = ForceModelRegistry()
    registry.register(CentralGravityModel())

    class Lying:
        model_id = "earth-two-body"

        @property
        def metadata(self):
            return J2GravityModel().metadata  # declares earth-j2

        def acceleration(self, sample):
            return (0.0, 0.0, 0.0)

        def parameters(self):
            return {}

        def with_parameters(self, theta):
            return self

    with pytest.raises(ContractRegistrationError, match="already registered"):
        registry.register(CentralGravityModel())
    with pytest.raises(ContractRegistrationError, match="id mismatch"):
        registry.register(Lying())

    class NoPhysics:
        model_id = "ghost"

        @property
        def metadata(self):
            return ForceModelMetadata(
                model_id="ghost", frame="GCRS", validity=ValidityDomain(None, None, None, None),
                fidelity="analytic", accuracy="n/a", reference="ref",
                provenance=(DataSource(item="i", provenance="illustrative", source="s"),))

    with pytest.raises(ContractRegistrationError, match="does not satisfy"):
        registry.register(NoPhysics())
    with pytest.raises(ContractRegistrationError, match="provenance is required"):
        ForceModelMetadata(model_id="g2", frame="GCRS", validity=ValidityDomain(None, None, None, None),
                           fidelity="analytic", accuracy="x", reference="ref", provenance=())
    with pytest.raises(ContractRegistrationError, match="not in"):
        ForceModelMetadata(model_id="g3", frame="GCRS", validity=ValidityDomain(None, None, None, None),
                           fidelity="analytic", accuracy="x", reference="ref",
                           provenance=(DataSource(item="i", provenance="not-a-kind", source="s"),))
    with pytest.raises(ContractRegistrationError, match="no force model"):
        registry.get("ghost")
    assert registry.ids() == ("earth-two-body",)  # failed registrations left the catalogue untouched


def test_third_party_model_plugs_in_without_touching_anything():
    registry = default_registry()
    registry.register(_PluggedModel(a0=2e-4))
    assert "third-party-thrust" in registry.ids()
    stack = ForceModelStack.build(registry, "GCRS", ["earth-two-body", "third-party-thrust"])
    sample = leo_sample()
    total = stack.acceleration(sample)
    base = registry.get("earth-two-body").acceleration(sample)
    assert total[0] == pytest.approx(base[0] + 2e-4, rel=1e-9)
    tuned = stack.__class__.build(registry, "GCRS",
                                  ["earth-two-body", {"model": "third-party-thrust",
                                                      "parameters": {"a0": 1e-3}}])
    assert tuned.acceleration(sample)[0] == pytest.approx(base[0] + 1e-3, rel=1e-9)


def test_capability_lookup():
    registry = default_registry()
    # the empirical thermosphere model also demands the space-weather feed (E20-04),
    # so a spacecraft-only sample cannot run it
    assert set(m.model_id for m in registry.suitable_for(provides=("spacecraft",))) == \
        set(registry.ids()) - {"earth-drag-empirical-thermosphere"}
    assert set(m.model_id for m in registry.suitable_for(
        provides=("spacecraft", "space_weather"))) == set(registry.ids())
    assert set(m.model_id for m in registry.suitable_for()) == {"earth-j2", "earth-two-body",
                                                                "earth-gravity-egm2008-70"}
    assert set(m.model_id for m in registry.suitable_for(needs_partials=True)) == {
        "earth-j2", "earth-two-body", "earth-gravity-egm2008-70"}
    assert registry.suitable_for(frame="LAUNCH_ECI") == ()
    registry.register(_PluggedModel())
    registry.replace(_PluggedModel(a0=5e-4))
    assert registry.get("third-party-thrust").parameters()["a0"] == 5e-4
    registry.unregister("third-party-thrust")
    registry.unregister("earth-two-body")
    assert "earth-two-body" not in registry.ids()


# ---------------------------------------------------------------------------
# AC: plugging in, toggling and comparing without propagator internals
# ---------------------------------------------------------------------------


def test_stack_composition_is_the_sum_of_enabled_members():
    registry = default_registry()
    sample = leo_sample()
    stack = ForceModelStack.build(registry, "GCRS",
                                  ["earth-two-body", "earth-j2", "earth-drag-exponential",
                                   {"model": "sun-srp-cannonball", "enabled": False}])
    total = stack.acceleration(sample)
    parts = [registry.get(mid).acceleration(sample)
             for mid in ("earth-two-body", "earth-j2", "earth-drag-exponential")]
    for i in range(3):
        assert total[i] == pytest.approx(sum(p[i] for p in parts), rel=1e-9)
    srp = registry.get("sun-srp-cannonball").acceleration(sample)
    on = stack.with_enabled("sun-srp-cannonball", True)
    again = on.acceleration(sample)
    for i in range(3):
        assert again[i] == pytest.approx(total[i] + srp[i], rel=1e-9)
    assert stack.enabled_ids() == ("earth-two-body", "earth-j2", "earth-drag-exponential")
    with pytest.raises(ContractRegistrationError, match="not a member"):
        stack.with_enabled("earth-mascons", True)
    gravity_only = (on.with_enabled("earth-two-body", False)
                      .with_enabled("earth-drag-exponential", False)
                      .with_enabled("sun-srp-cannonball", False))
    assert gravity_only.enabled_ids() == ("earth-j2",)
    solo = registry.get("earth-j2").acceleration(sample)
    assert gravity_only.acceleration(sample) == pytest.approx(solo, rel=1e-12)


def test_duplicate_model_in_one_stack_is_refused():
    registry = default_registry()
    with pytest.raises(ContractRegistrationError, match="double-count"):
        ForceModelStack.build(registry, "GCRS", ["earth-two-body", "earth-two-body"])


def test_registry_compare_answers_every_column_at_one_sample():
    registry = default_registry()
    report = json.loads(registry.compare_json(leo_sample()))
    assert report["kind"] == "force-model-comparison"
    columns = {c["model_id"]: c for c in report["models"]}
    assert set(columns) == set(registry.ids())
    for mid, column in columns.items():
        assert column["metadata"]["model_id"] == mid
        assert column["findings"] == []
    r = leo_sample().r_m
    rn = math.sqrt(sum(c * c for c in r))
    assert columns["earth-two-body"]["magnitude_m_s2"] == pytest.approx(MU_EARTH_M3_S2 / rn ** 2, rel=1e-12)
    # the same sample without a spacecraft: non-grav columns carry errors, gravity answers
    bare = EnvironmentSample("GCRS", leo_sample().r_m, leo_sample().v_m_s, 9000.0)
    columns = {c["model_id"]: c for c in json.loads(registry.compare_json(bare))["models"]}
    assert "acceleration_m_s2" in columns["earth-j2"]
    assert "required input missing" in columns["earth-drag-exponential"]["error"]
    # strict mode turns a recorded breach into the same error a stack would raise
    low = EnvironmentSample("GCRS", (RE_E + 50.0e3, 0, 0), (7.4e3, 0, 0), 9000.0, CRAFT)
    with pytest.raises(ValidityViolationError):
        registry.compare(low, ["earth-drag-exponential"], strict=True)
    columns = {c["model_id"]: c for c in registry.compare(low)["models"]}
    assert "invalid at this sample" in columns["earth-drag-exponential"]["error"]


# ---------------------------------------------------------------------------
# AC: frame-contract validation
# ---------------------------------------------------------------------------


def test_frame_contract_gates_stacks_and_samples():
    registry = default_registry()
    with pytest.raises(FrameContractError, match="rotating"):
        ForceModelStack.build(registry, "ECEF", ["earth-two-body"])
    with pytest.raises(FrameContractError, match="not one of"):
        EnvironmentSample("ITRF", (7.0e6, 0, 0), (7.5e3, 0, 0), 0.0)
    stack = ForceModelStack.build(registry, "GCRS", ["earth-two-body"])
    eci = EnvironmentSample("LAUNCH_ECI", (7.0e6, 0, 0), (7.5e3, 0, 0), 0.0)
    with pytest.raises(FrameContractError, match="convert first"):
        stack.acceleration(eci)


def test_stack_members_must_all_state_the_stack_frame():
    """A member declared in a different (still inertial) frame is refused:
    summing accelerations across frames would be silently wrong."""

    class EciModel(_PluggedModel):
        model_id = "eci-thrust"

        @property
        def metadata(self):
            return ForceModelMetadata(
                model_id="eci-thrust", frame="LAUNCH_ECI",
                validity=ValidityDomain(None, None, None, None), fidelity="analytic",
                accuracy="constant", reference="test fixture",
                provenance=(DataSource(item="a0", provenance="illustrative", source="test fixture"),))

    registry = ForceModelRegistry(builtin_models())
    registry.register(EciModel())
    with pytest.raises(FrameContractError, match="stated in"):
        ForceModelStack.build(registry, "GCRS", ["earth-two-body", "eci-thrust"])
    native = ForceModelStack.build(registry, "LAUNCH_ECI", ["eci-thrust"])
    assert native.enabled_ids() == ("eci-thrust",)


# ---------------------------------------------------------------------------
# AC: fail-closed validity checks
# ---------------------------------------------------------------------------


def test_altitude_breach_raises_by_default_and_warns_when_declared():
    registry = default_registry()
    stack = ForceModelStack.build(registry, "GCRS", ["earth-two-body", "earth-drag-exponential"])
    below = EnvironmentSample("GCRS", (RE_E + 50.0e3, 0, 0), (7.4e3, 0, 0), 9000.0, CRAFT)
    with pytest.raises(ValidityViolationError, match=r"earth-drag-exponential.*altitude"):
        stack.acceleration(below)
    above = EnvironmentSample("GCRS", (RE_E + 1500.0e3, 0, 0), (7.0e3, 0, 0), 9000.0, CRAFT)
    with pytest.raises(ValidityViolationError, match="is above"):
        stack.acceleration(above)
    # a disabled model's envelope must not reject live samples
    quiet = ForceModelStack.build(registry, "GCRS",
                                  ["earth-two-body", {"model": "earth-drag-exponential", "enabled": False}])
    quiet.acceleration(below)  # no raise
    # declared soft edges warn instead of raising
    soft = ValidityDomain(175.0e3, 1000.0e3, None, None, "warn")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        enforce_findings(check_domain(soft, "soft-model", altitude_m=1.5e6, epoch_mjd2000=0.0))
    assert len(caught) == 1 and "soft-model" in str(caught[0].message)
    # epoch bounds are equally enforceable
    epoch_domain = ValidityDomain(None, None, 50000.0, 56000.0)
    findings = check_domain(epoch_domain, "eop-model", altitude_m=400e3, epoch_mjd2000=40000.0)
    assert [f.quantity for f in findings] == ["epoch_mjd2000"]
    with pytest.raises(SpaceEnvironmentError, match="empty"):
        ValidityDomain(1000.0, 100.0, None, None)


# ---------------------------------------------------------------------------
# spacecraft physical property contract
# ---------------------------------------------------------------------------


def test_spacecraft_contract_demands_what_models_consume():
    with pytest.raises(SpacecraftContractError, match="strictly positive"):
        SpacecraftProperties(mass_kg=0.0, reference_area_m2=10.0)
    with pytest.raises(SpacecraftContractError, match="plausible ceiling"):
        SpacecraftProperties(mass_kg=500.0, reference_area_m2=10.0, drag_cd=40.0)
    with pytest.raises(SpacecraftContractError, match="drag_cd"):
        SpacecraftProperties(mass_kg=500.0, reference_area_m2=10.0).require_drag_cd("m")
    stack = ForceModelStack.build(default_registry(), "GCRS", ["earth-two-body", "earth-drag-exponential"])
    with pytest.raises(SpacecraftContractError, match="spacecraft record"):
        stack.acceleration(EnvironmentSample("GCRS", (7.0e6, 0, 0), (7.4e3, 0, 0), 0.0))
    assert SpacecraftProperties.from_dict(CRAFT.to_dict()) == CRAFT


def test_drag_uses_the_corotating_wind_not_the_inertial_velocity():
    model = default_registry().get("earth-drag-exponential")
    r = (RE_E + 400.0e3, 0.0, 0.0)
    v = (0.0, 7672.0, 0.0)
    accel = model.acceleration(EnvironmentSample("GCRS", r, v, 9000.0, CRAFT))
    # hand evaluation at h = h0 (rho = rho0): v_rel = v - omega x r, omega x r = (0, w*x, 0)
    u = (0.0, v[1] - EARTH_OMEGA_RAD_S * r[0], 0.0)
    un = math.sqrt(sum(c * c for c in u))
    k = 0.5 * 2.79e-10 * 2.2 * 10.0 / 500.0 * un
    assert accel == pytest.approx((-k * u[0], -k * u[1], -k * u[2]), rel=1e-12)
    assert accel[1] < 0.0  # drag opposes the relative velocity
    assert un < math.sqrt(sum(c * c for c in v))  # co-rotation matters, ~494 m/s at 400 km


def test_srp_direction_is_normalized_and_force_is_antisunward():
    srp = CannonballSRPModel(sun_direction=(2.0, 0.0, 0.0))
    sample = EnvironmentSample("GCRS", (RE_E + 700.0e3, 0, 0), (7.5e3, 0, 0), 0.0, CRAFT)
    a = srp.acceleration(sample)
    pressure = 4.56e-6 * 1.3 * 10.0 / 500.0
    assert a[0] == pytest.approx(-pressure, rel=1e-12)  # away from the sun
    assert a[1] == 0.0 and a[2] == 0.0


# ---------------------------------------------------------------------------
# analytical partials
# ---------------------------------------------------------------------------


def test_gravity_partials_match_central_differences():
    registry = default_registry()
    sample = leo_sample()
    for model_id in ("earth-two-body", "earth-j2"):
        model = registry.get(model_id)
        j_r, j_v = model.partials(sample)
        eps = 0.5
        for axis in range(3):
            rp = list(sample.r_m)
            rm = list(sample.r_m)
            rp[axis] += eps
            rm[axis] -= eps
            plus = model.acceleration(EnvironmentSample("GCRS", tuple(rp), sample.v_m_s, sample.t_mjd2000, CRAFT))
            minus = model.acceleration(EnvironmentSample("GCRS", tuple(rm), sample.v_m_s, sample.t_mjd2000, CRAFT))
            for i in range(3):
                fd = (plus[i] - minus[i]) / (2.0 * eps)
                assert j_r[i][axis] == pytest.approx(fd, rel=1e-5, abs=1e-12)
        assert all(j_v[i][j] == 0.0 for i in range(3) for j in range(3))
    # the summed stack Jacobian is the member-wise sum
    stack = ForceModelStack.build(registry, "GCRS", ["earth-two-body", "earth-j2"])
    pr, _ = stack.partials(sample)
    p1, _ = registry.get("earth-two-body").partials(sample)
    p2, _ = registry.get("earth-j2").partials(sample)
    summed = tuple(tuple(a + b for a, b in zip(r1, r2)) for r1, r2 in zip(p1, p2))
    for i in range(3):
        for j in range(3):
            assert pr[i][j] == pytest.approx(summed[i][j], rel=1e-12)


def test_stack_partials_refuse_models_without_them():
    stack = ForceModelStack.build(default_registry(), "GCRS",
                                  ["earth-two-body", "earth-drag-exponential"])
    with pytest.raises(ContractRegistrationError, match="earth-drag-exponential"):
        stack.partials(leo_sample())
    off = stack.with_enabled("earth-drag-exponential", False)
    pr, _ = off.partials(leo_sample())
    assert pr[0][0] > 0.0 > pr[1][1]  # radial stretch, transverse squeeze


# ---------------------------------------------------------------------------
# AC: strict-JSON configuration round-trip
# ---------------------------------------------------------------------------


def test_stack_config_round_trips_value_preserving():
    registry = default_registry()
    stack = ForceModelStack.build(registry, "GCRS",
                                  [{"model": "earth-two-body"},
                                   {"model": "earth-drag-exponential", "enabled": True,
                                    "parameters": {"rho0_kg_m3": 1e-11, "scale_height_m": 60e3}},
                                   {"model": "sun-srp-cannonball", "enabled": False}])
    text = stack.to_json()
    parsed = ForceModelStack.from_json(registry, text)
    assert parsed.canonical_digest() == stack.canonical_digest()
    assert parsed.to_json() == text
    assert parsed.model_ids() == stack.model_ids()
    assert parsed.enabled_ids() == stack.enabled_ids()
    sample = leo_sample()
    assert parsed.acceleration(sample) == pytest.approx(stack.acceleration(sample), rel=1e-14)
    doc = json.loads(text)
    assert doc["schema_version"] == STACK_SCHEMA_VERSION
    assert doc["entries"][1]["parameters"]["rho0_kg_m3"] == 1e-11
    rebuilt = registry.get("earth-drag-exponential").with_parameters(doc["entries"][1]["parameters"])
    assert rebuilt.parameters()["scale_height_m"] == 60e3


def test_stack_config_is_strict_and_deterministic():
    registry = default_registry()
    stack = ForceModelStack.build(registry, "GCRS", ["earth-two-body", "earth-j2"])
    assert stack.to_json() == ForceModelStack.from_json(registry, stack.to_json()).to_json()
    assert stack.canonical_digest() == ForceModelStack.from_dict(registry, dict(stack.to_dict())) \
        .canonical_digest()
    bad = {
        "wrong version": '{"schema_version":"force-stack-2.0","kind":"force-model-stack","frame":"GCRS","entries":[]}',
        "NaN literal": ('{"schema_version":"force-stack-1.0","kind":"force-model-stack","frame":"GCRS","entries":'
                        '[{"model":"earth-two-body","enabled":true,"parameters":{"mu_m3_s2":NaN}}]}'),
        "Infinity": ('{"schema_version":"force-stack-1.0","kind":"force-model-stack","frame":"GCRS","entries":'
                     '[{"model":"earth-two-body","enabled":true,"parameters":{"mu_m3_s2":Infinity}}]}'),
        "unknown model": ('{"schema_version":"force-stack-1.0","kind":"force-model-stack","frame":"GCRS","entries":'
                          '[{"model":"mars-j2","enabled":true,"parameters":{}}]}'),
        "unknown parameter": ('{"schema_version":"force-stack-1.0","kind":"force-model-stack","frame":"GCRS","entries":'
                              '[{"model":"earth-two-body","enabled":true,"parameters":{"mu_m2_s2":1.0}}]}'),
        "extra key": ('{"schema_version":"force-stack-1.0","kind":"force-model-stack","frame":"GCRS","entries":[],'
                      '"bonus":1}'),
        "rotating frame": ('{"schema_version":"force-stack-1.0","kind":"force-model-stack","frame":"ECEF",'
                           '"entries":[]}'),
        "entry missing parameters": ('{"schema_version":"force-stack-1.0","kind":"force-model-stack","frame":"GCRS",'
                                     '"entries":[{"model":"earth-two-body","enabled":true}]}'),
    }
    for label, text in bad.items():
        with pytest.raises(SpaceEnvironmentError):
            ForceModelStack.from_json(registry, text)
    # a well-formed variant of every dimension parses
    ForceModelStack.from_json(registry, '{"schema_version":"force-stack-1.0","kind":"force-model-stack",'
                                        '"frame":"GCRS","entries":[{"model":"earth-two-body","enabled":true,'
                                        '"parameters":{"mu_m3_s2":3.986004415e14}}]}')


def test_registry_catalogue_digests_are_stable():
    a, b = default_registry(), default_registry()
    assert a.canonical_digest() == b.canonical_digest()
    b.replace(CentralGravityModel(mu_m3_s2=3.986004412e14))
    assert a.canonical_digest() != b.canonical_digest()
    with pytest.raises(ContractRegistrationError, match="registered to replace"):
        b.replace(J2GravityModel(model_id="nope"))
