"""E20-11: the reference adapters refuse everything the gate can refuse,
before dispatch, and what passes the gate composes under the E20-01 contract.

The gate logic is tested against pure-Python fake backends -- the refusals
under test are about declarations and magnitudes, not about tudatpy. The two
concrete backends are only checked to fail closed on their own merits
(BackendUnavailableError when the library is absent, coverage refusal before
SPICE sees the epoch); the live tudatpy path is E20-12's job and is
skipped when tudatpy is not installed.
"""
import math
import sys

import pytest

from orbitopt.data_provenance import DataSource
from orbitopt.environment import (
    BackendGate, BackendUnavailableError, ContractRegistrationError,
    EnvironmentSample, FrameContractError, ForceModelRegistry,
    ForceModelStack, NbodyKeplerPointMassBackend, POSITION_UNITS,
    ReferenceThirdBodyModel, SPICE_STANDARD_KERNELS_COVERAGE_MJD2000,
    SpaceEnvironmentError, STACK_SCHEMA_VERSION, TudatSpiceBackend,
    UnitContractError, ValidityViolationError, ecliptic_to_equatorial,
    foundation_models, unit_factor_to_metres,
    validate_backend, validate_coverage)
from orbitopt.environment.adapters import third_body_direct_acceleration

_COVERAGE = (-100.0, 100.0)

#: States the fake delivers, per body, in metres: a circular-orbit order of
#: magnitude for each, so a probe passes unless a test turns a knob.
_DEFAULT_STATES = {
    "moon": ((3.8e8, 0.0, 0.0), (0.0, 1.0e3, 0.0)),
    "sun": ((1.496e11, 0.0, 0.0), (0.0, 2.98e4, 0.0)),
}


def _provenance():
    return (DataSource(item="fake_ephemeris", provenance="illustrative",
                       source="test fixture", accuracy="1 km"),)


class FakeBackend:
    """A compliant geocentric ephemeris in metres, built from a constant
    Moon-like state. Every knob the gate checks is a constructor argument,
    so each test turns exactly one of them."""

    def __init__(self, *, backend_id="fake", frame="J2000", center="EARTH",
                 length_unit="m", coverage_mjd2000=_COVERAGE, fidelity="high-fidelity",
                 accuracy_note="fake, 1 km", provenance=None, position=None, speed=None,
                 raises=None):
        self.backend_id = backend_id
        self.frame = frame
        self.center = center
        self.length_unit = length_unit
        self.coverage_mjd2000 = coverage_mjd2000
        self.fidelity = fidelity
        self.accuracy_note = accuracy_note
        self.provenance = _provenance() if provenance is None else provenance
        self._position = position
        self._speed = speed
        self._raises = raises
        self.calls = []

    def state_at(self, body, t_mjd2000):
        self.calls.append((body, float(t_mjd2000)))
        if self._raises is not None:
            raise self._raises
        default_r, default_v = _DEFAULT_STATES.get(str(body).lower(), _DEFAULT_STATES["moon"])
        factor = POSITION_UNITS[self.length_unit]
        return (self._position if self._position is not None
                else tuple(c / factor for c in default_r),
                self._speed if self._speed is not None else tuple(c / factor for c in default_v))


def _moon_model(**kwargs):
    backend = kwargs.pop("backend", FakeBackend())
    return ReferenceThirdBodyModel("moon", backend, **kwargs)


def _sample(t=0.0, r=(7000e3, 0.0, 0.0)):
    return EnvironmentSample(frame="GCRS", r_m=r, v_m_s=(0.0, 7.5e3, 0.0), t_mjd2000=t)


# --------------------------------------------------------------------------
# the gate, refusal by refusal
# --------------------------------------------------------------------------

def test_backend_gate_accepts_a_compliant_backend_and_probes_it():
    backend = FakeBackend()
    gate = validate_backend(backend, bodies=("moon",), where="test")
    assert isinstance(gate, BackendGate)
    assert gate.frame == "GCRS" and gate.center == "earth" and gate.unit_factor_m == 1.0
    assert gate.coverage_mjd2000 == _COVERAGE
    assert backend.calls, "the gate must probe before it accepts"


def test_missing_library_is_a_refusal_at_construction_not_at_first_sample(monkeypatch):
    # The container without tudatpy: construction itself refuses, and the
    # error is part of the environment family, so one except clause covers
    # every contract violation. A None entry in sys.modules makes the import
    # fail, so the refusal is exercised whether or not tudatpy is installed.
    monkeypatch.setitem(sys.modules, "tudatpy", None)
    with pytest.raises(BackendUnavailableError) as exc:
        TudatSpiceBackend()
    assert isinstance(exc.value, SpaceEnvironmentError)
    assert "tudatpy" in str(exc.value)
    with pytest.raises(BackendUnavailableError):
        NbodyKeplerPointMassBackend("moon", seed_epoch_mjd2000=0.0)


def test_unregistered_frame_dialect_is_refused_not_guessed():
    for frame in ("TEME", "ITRF93", "MECLIPJ2000", "ecliptic", ""):
        with pytest.raises(FrameContractError) as exc:
            validate_backend(FakeBackend(frame=frame), bodies=("moon",), where="test")
        assert frame in str(exc.value)


def test_equatorial_aliases_agree_and_ecliptic_rotates_exactly():
    for alias in ("J2000", "EME2000", "ICRF", "ICRS", "gcrs"):
        gate = validate_backend(FakeBackend(frame=alias), bodies=("moon",), where="test")
        assert (gate.frame, gate.rotates_from_ecliptic) == ("GCRS", False)
    gate = validate_backend(FakeBackend(frame="ECLIPJ2000"), bodies=("moon",), where="test")
    assert (gate.frame, gate.rotates_from_ecliptic) == ("GCRS", True)
    # The rotation is exact: the ecliptic pole goes to the equatorial pole,
    # and the obliquity of the ecliptic is the angle it turns through.
    # The equinox axis is shared, and the ecliptic y axis tilts by exactly
    # the obliquity: z/y = tan(eps) ~ 0.4348, norm preserved. eps is the
    # SPICE ECLIPJ2000 definition, 84381.448" (IAU 1976).
    assert ecliptic_to_equatorial((1.0, 0.0, 0.0)) == (1.0, 0.0, 0.0)
    tilted = ecliptic_to_equatorial((0.0, 1.0, 0.0))
    assert math.isclose(math.sqrt(sum(c * c for c in tilted)), 1.0, rel_tol=1e-15)
    assert math.isclose(tilted[2] / tilted[1], math.tan(math.radians(84381.448 / 3600.0)),
                        rel_tol=1e-12)


def test_a_vector_not_centered_on_the_earth_is_refused():
    for center in ("SSB", "SUN", "398", "MOON"):
        with pytest.raises(FrameContractError) as exc:
            validate_backend(FakeBackend(center=center), bodies=("moon",), where="test")
        assert center in str(exc.value)
    assert validate_backend(FakeBackend(center="399"), bodies=("moon",),
                            where="test").center == "earth"


def test_unit_vocabulary_is_closed():
    with pytest.raises(UnitContractError) as exc:
        unit_factor_to_metres("nm", "test")
    assert "closed vocabulary" in str(exc.value)
    assert unit_factor_to_metres("km", "test") == 1.0e3
    assert unit_factor_to_metres("AU", "test") == POSITION_UNITS["AU"]


def test_coverage_must_be_declared_ordered_and_wide_enough():
    with pytest.raises(ContractRegistrationError) as exc:
        validate_coverage(None, None, "test")
    assert "epoch span" in str(exc.value)
    with pytest.raises(ContractRegistrationError):
        validate_coverage((100.0, -100.0), None, "test")
    with pytest.raises(ContractRegistrationError):
        validate_coverage((float("nan"), 1.0), None, "test")
    with pytest.raises(ContractRegistrationError) as exc:
        validate_coverage((-10.0, 10.0), (-50.0, 0.0), "test")
    assert "outside the backend coverage" in str(exc.value)
    assert validate_coverage((-10.0, 10.0), (-10.0, 10.0), "test") == (-10.0, 10.0)


def test_requested_window_outside_the_backend_reaches_the_model_constructor():
    with pytest.raises(ContractRegistrationError) as exc:
        _moon_model(epoch_window_mjd2000=(50.0, 500.0))
    assert "outside the backend coverage" in str(exc.value)


def test_a_probe_that_raises_or_delivers_garbage_is_refused():
    with pytest.raises(ContractRegistrationError) as exc:
        validate_backend(FakeBackend(raises=RuntimeError("kernel not found")),
                         bodies=("moon",), where="test")
    assert "kernel not found" in str(exc.value)
    with pytest.raises(ContractRegistrationError):
        validate_backend(FakeBackend(position=(float("nan"), 1.0, 2.0)),
                         bodies=("moon",), where="test")
    with pytest.raises(ContractRegistrationError):
        validate_backend(FakeBackend(position=(1.0, 2.0)), bodies=("moon",), where="test")


def test_kilometres_declared_as_metres_refuses_before_the_first_kilometre_error():
    # The classic unit bug, caught constructively: the numbers are a real
    # lunar state in km, declared as m.
    backend = FakeBackend(length_unit="m", position=(3.8e5, 0.0, 0.0), speed=(0.0, 1.0, 0.0))
    with pytest.raises(UnitContractError) as exc:
        validate_backend(backend, bodies=("moon",), where="test")
    assert "'km'" in str(exc.value)
    # Declared honestly, the same state passes and the gate converts it.
    gate = validate_backend(FakeBackend(length_unit="km", position=(3.8e5, 0.0, 0.0),
                                        speed=(0.0, 1.0, 0.0)), bodies=("moon",), where="test")
    r_m, v_m_s = gate.state_m("moon", 0.0)
    assert math.isclose(r_m[0], 3.8e8, rel_tol=0.0, abs_tol=1.0)
    assert math.isclose(v_m_s[1], 1.0e3, rel_tol=1e-12)


def test_an_astronomical_unit_state_declared_as_metres_is_refused():
    au = POSITION_UNITS["AU"]
    backend = FakeBackend(length_unit="m", position=(3.8e8 / au, 0.0, 0.0), speed=(0.0, 1.0e3 / au, 0.0))
    with pytest.raises(UnitContractError) as exc:
        validate_backend(backend, bodies=("moon",), where="test")
    assert "'AU'" in str(exc.value)


def test_a_state_that_is_just_nonsense_is_refused_with_its_window():
    backend = FakeBackend(position=(1.0e6, 0.0, 0.0), speed=(1.0e6, 0.0, 0.0))
    with pytest.raises(UnitContractError) as exc:
        validate_backend(backend, bodies=("moon",), where="test")
    assert "outside the physical window" in str(exc.value)


def test_the_backend_itself_must_be_a_backend():
    with pytest.raises(ContractRegistrationError):
        validate_backend(object(), bodies=("moon",), where="test")
    with pytest.raises(ContractRegistrationError) as exc:
        validate_backend(FakeBackend(accuracy_note="  "), bodies=("moon",), where="test")
    assert "accuracy_note" in str(exc.value)
    with pytest.raises(ContractRegistrationError):
        validate_backend(FakeBackend(coverage_mjd2000="wide"), bodies=("moon",), where="test")


# --------------------------------------------------------------------------
# the model, as a contract model
# --------------------------------------------------------------------------

def test_reference_third_body_model_satisfies_the_contract_and_discloses_the_backend():
    backend = FakeBackend(frame="ECLIPJ2000", length_unit="km", fidelity="analytic",
                          accuracy_note="fake Kepler, 5000 km",
                          position=(3.8e5, 0.0, 0.0), speed=(0.0, 1.0, 0.0))
    model = _moon_model(backend=backend)
    registry = ForceModelRegistry()
    assert registry.register(model) is model
    meta = model.metadata
    assert meta.frame == "GCRS", "the ecliptic backend is rotated, not relabelled"
    assert meta.fidelity == "analytic", "fidelity is the backend's, never the model's"
    assert "fake Kepler" in meta.accuracy
    assert meta.validity is not None
    assert (meta.validity.min_epoch_mjd2000, meta.validity.max_epoch_mjd2000) == _COVERAGE
    assert meta.provenance[-1].item == "gm_moon"
    assert meta.provenance[0].item == "fake_ephemeris"
    assert model.parameters() == {"body": "moon", "mu_m3_s2": 4.9028000661e12,
                                  "backend": "fake"}
    assert "body GM accuracy" in meta.accuracy


def test_the_acceleration_is_the_direct_plus_indirect_point_mass_form():
    model = _moon_model()
    sample = _sample(r=(7000e3, 0.0, 0.0))
    a = model.acceleration(sample)
    body_r = (3.8e8, 0.0, 0.0)
    expected = third_body_direct_acceleration(body_r, 4.9028000661e12, (7000e3, 0.0, 0.0))
    assert all(math.isclose(g, e, rel_tol=1e-12) for g, e in zip(a, expected))
    # Along the body axis the direct+indirect difference is the tidal term:
    # mu_k (1/rho^2 - r_k^2... ) -- a small fraction of the raw body pull,
    # which is the physical signature of using the direct+indirect form.
    raw = 4.9028000661e12 / (3.8e8 - 7000e3) ** 2
    assert abs(a[0]) < raw
    assert abs(a[0]) > 0.9 * raw * (2 * 7000e3 / 3.8e8)


def test_the_model_refuses_a_body_it_has_no_gravitational_parameter_for():
    with pytest.raises(ContractRegistrationError) as exc:
        ReferenceThirdBodyModel("earth", FakeBackend())
    assert "central body" in str(exc.value)


def test_parameters_are_identity_keys_except_the_gravitational_parameter():
    model = _moon_model()
    same = model.with_parameters({"body": "moon", "backend": "fake"})
    assert same.parameters() == model.parameters()
    with pytest.raises(ContractRegistrationError) as exc:
        model.with_parameters({"body": "sun"})
    assert "identity key" in str(exc.value)
    with pytest.raises(ContractRegistrationError):
        model.with_parameters({"backend": "other"})
    with pytest.raises(ContractRegistrationError):
        model.with_parameters({"drag_coefficient": 2.2})
    override = model.with_parameters({"mu_m3_s2": 4.9e12})
    assert override.parameters()["mu_m3_s2"] == 4.9e12
    assert "caller override" in override.metadata.accuracy
    assert "4902800066100.0" in override.metadata.provenance[-1].source


def test_an_unphysical_gravitational_parameter_is_refused():
    with pytest.raises(ContractRegistrationError):
        _moon_model(mu_m3_s2=0.0)
    with pytest.raises(ContractRegistrationError):
        _moon_model(mu_m3_s2=float("nan"))


def test_the_model_validity_policy_errors_on_an_epoch_outside_the_backend():
    model = _moon_model(epoch_window_mjd2000=(-5.0, 5.0))
    stack = ForceModelStack.build(ForceModelRegistry([model]), "GCRS",
                                  ["reference-third-body-moon"])
    assert stack.model_ids() == ("reference-third-body-moon",)
    stack.acceleration(_sample(t=1.0))
    with pytest.raises(ValidityViolationError):
        stack.acceleration(_sample(t=50.0))


def test_foundation_models_refuse_everything_before_any_model_exists():
    backend = FakeBackend(coverage_mjd2000=None)
    with pytest.raises(ContractRegistrationError):
        foundation_models(backend, epoch_window_mjd2000=(-1.0, 1.0))
    assert backend.calls == [], "a refused backend must never be dispatched to"


def test_foundation_models_register_and_compose_in_a_stack():
    registry = ForceModelRegistry()
    models = foundation_models(FakeBackend(), epoch_window_mjd2000=(-10.0, 10.0))
    assert tuple(m.model_id for m in models) == ("reference-third-body-sun",
                                                 "reference-third-body-moon")
    for model in models:
        registry.register(model)
    stack = ForceModelStack.build(registry, "GCRS",
                                  ["reference-third-body-sun", "reference-third-body-moon"])
    a_total = stack.acceleration(_sample(t=0.0))
    a_moon = registry.get("reference-third-body-moon").acceleration(_sample(t=0.0))
    a_sun = registry.get("reference-third-body-sun").acceleration(_sample(t=0.0))
    assert all(math.isclose(t, m + s, rel_tol=1e-12)
               for t, m, s in zip(a_total, a_moon, a_sun))
    digest = stack.canonical_digest()
    assert len(digest) == 64
    assert stack.with_enabled("reference-third-body-sun", False).canonical_digest() != digest
    # Models are opt-in: the built-in catalogue digests are untouched.
    from orbitopt.environment import default_registry
    assert "reference-third-body-moon" not in default_registry()


def test_a_model_and_its_stack_survive_the_json_round_trip():
    registry = ForceModelRegistry()
    models = foundation_models(FakeBackend(length_unit="km"))
    for model in models:
        registry.register(model)
    stack = ForceModelStack.build(registry, "GCRS", [{"model": "reference-third-body-moon",
                                                      "parameters": {"mu_m3_s2": 4.9e12}}])
    doc = stack.to_dict()
    assert doc["schema_version"] == STACK_SCHEMA_VERSION
    assert doc["frame"] == "GCRS"
    assert doc["entries"][0]["parameters"]["mu_m3_s2"] == 4.9e12
    rebuilt = ForceModelStack.from_dict(registry, doc)
    assert rebuilt.canonical_digest() == stack.canonical_digest()


# --------------------------------------------------------------------------
# the concrete backends: declaration and fail-closed behaviour only
# --------------------------------------------------------------------------

def test_tudat_backend_declarations_are_the_contract_compatible_ones():
    pytest.importorskip("tudatpy")
    backend = TudatSpiceBackend()
    assert (backend.center, backend.length_unit, backend.fidelity) == ("EARTH", "m", "high-fidelity")
    assert backend.coverage_mjd2000 == SPICE_STANDARD_KERNELS_COVERAGE_MJD2000
    with pytest.raises(ValidityViolationError) as exc:
        backend.state_at("Moon", 1e6)
    assert "coverage" in str(exc.value)
    with pytest.raises(ContractRegistrationError):
        TudatSpiceBackend(kernels="mine")


def test_seeded_point_mass_backend_claims_only_its_seed_window():
    pytest.importorskip("tudatpy")
    backend = NbodyKeplerPointMassBackend("moon", seed_epoch_mjd2000=0.0, span_days=2.0)
    assert backend.coverage_mjd2000 == (-2.0, 2.0)
    assert (backend.frame, backend.length_unit, backend.fidelity) == ("ECLIPJ2000", "km", "two-body")
    assert backend.backend_id == "nbody-kepler-moon"
    with pytest.raises(ValidityViolationError):
        backend.state_at("sun", 0.0)
    with pytest.raises(ValidityViolationError):
        backend.state_at("moon", 10.0)
    with pytest.raises(ContractRegistrationError):
        NbodyKeplerPointMassBackend("earth", seed_epoch_mjd2000=0.0)
    with pytest.raises(ContractRegistrationError):
        NbodyKeplerPointMassBackend("moon", seed_epoch_mjd2000=0.0, span_days=0.0)
