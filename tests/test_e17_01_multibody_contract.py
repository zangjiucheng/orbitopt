"""E17-01: the Multi-body Dynamics Contract (task #513).

The contract is only worth having if it bites: unit round-trips to
machine precision, cited presets reproducing mu independently, stored
derived quantities recomputed (a lying document is rejected), and every
artifact round-tripping through strict JSON.
"""
from __future__ import annotations

import json
import math

import pytest

import orbitopt.astro.multibody as m
from orbitopt.astro.multibody import (
    CONTRACT_SCHEMA_FILE,
    DEFAULT_STABILITY_TOL,
    STM_FLAT_DIM,
    EquilibriumArtifact,
    IntegratedTrajectory,
    IntegratorSpec,
    MultiBodyContractError,
    MultiBodyIntegrator,
    MultiBodyModel,
    MultiBodySystem,
    PeriodicOrbitArtifact,
    Primary,
    Provenance,
    StabilityCertificate,
    TrajectoryArtifact,
    classify_monodromy,
    document_to_json_text,
    equilibrium_from_document,
    periodic_orbit_from_document,
    preset_system_ids,
    stability_certificate_from_document,
    system_from_document,
    system_from_preset,
    trajectory_from_document,
)
from orbitopt.data_provenance import DataSource

PRESETS = ("earth-moon", "sun-earth", "sun-jupiter")

PROV = Provenance("tests.test_e17_01_multibody_contract", run_id="pytest")


def _cite(item, source="test authority"):
    return DataSource(item=item, provenance="official", source=source)


def _toy_system(system_id="toy-system"):
    return MultiBodySystem(
        system_id=system_id,
        primary_1=Primary("Big", 1.0e5),
        primary_2=Primary("Small", 2.5e3),
        distance_km=1000.0,
        value_citations=(_cite("gm_km3_s2[primary_1]"),
                         _cite("gm_km3_s2[primary_2]"),
                         _cite("distance_km")),
        provenance=PROV,
    )


# ---------------------------------------------------------------------------
# presets: cited constants, derived units, round-trips to machine precision
# ---------------------------------------------------------------------------


EXPECTED_MU = {"earth-moon": 0.01215058426722356,
               "sun-earth": 3.0034805951610924e-06,
               "sun-jupiter": 0.0009536838826441535}


@pytest.mark.parametrize("system_id", PRESETS)
def test_preset_matches_cited_inputs(system_id):
    sys = system_from_preset(system_id)
    assert sys.system_id == system_id
    assert sys.primary_1.gm_km3_s2 > sys.primary_2.gm_km3_s2
    gm1, gm2 = sys.primary_1.gm_km3_s2, sys.primary_2.gm_km3_s2
    assert sys.mu == pytest.approx(gm2 / (gm1 + gm2), rel=0.0)
    assert sys.mu == pytest.approx(EXPECTED_MU[system_id], rel=1.0e-15)
    assert sys.du_km == sys.distance_km
    assert sys.tu_s == math.sqrt(sys.du_km ** 3 / (gm1 + gm2))
    assert sys.vu_km_s == sys.du_km / sys.tu_s
    items = {c.item for c in sys.value_citations}
    assert items == {"gm_km3_s2[primary_1]", "gm_km3_s2[primary_2]", "distance_km"}
    for c in sys.value_citations:
        assert c.source and c.provenance == "official"


# JPL DE431 masses as printed in the NAIF generic kernel gm_de431.tpc, km^3/s^2.
DE431_GM = {"Sun": 1.3271244004193938e11, "Earth": 398600.435436096,
            "Moon": 4902.8000661638, "Jupiter": 126686534.9218008}


@pytest.mark.parametrize("system_id", PRESETS)
def test_preset_gm_values_agree_with_de431(system_id):
    """Every preset GM is the DE431 value to the precision its citation
    states (GM_Earth is the one 1.9e-10 off, and its citation says so)."""
    sys = system_from_preset(system_id)
    for p in (sys.primary_1, sys.primary_2):
        assert p.gm_km3_s2 == pytest.approx(DE431_GM[p.name], rel=2.0e-10 if
                                            p.name == "Earth" else 1.0e-8)
    for c in sys.value_citations:
        assert "Ramos" not in c.source and "DES 216" not in c.source, c


def test_sun_earth_preset_says_its_second_primary_is_earth_only():
    sys = system_from_preset("sun-earth")
    assert sys.primary_2.gm_km3_s2 == pytest.approx(DE431_GM["Earth"], rel=2.0e-10)
    assert "Earth-only" in sys.metadata["label"]
    assert "barycentre" in sys.metadata["note"]


def test_preset_units_are_the_textbook_values():
    em = system_from_preset("earth-moon")
    assert em.tu_s / 86400.0 == pytest.approx(4.3425, abs=5.0e-4)  # ~4.34 d
    assert em.vu_km_s == pytest.approx(1.0245, abs=5.0e-4)         # km/s
    se = system_from_preset("sun-earth")
    assert se.tu_s / 86400.0 == pytest.approx(58.132, abs=0.01)    # ~58.13 d
    assert se.vu_km_s == pytest.approx(29.785, abs=0.01)           # km/s
    assert system_from_preset("sun-jupiter").mu > 100.0 * se.mu


def test_unknown_preset_rejected():
    assert preset_system_ids() == tuple(sorted(PRESETS))
    with pytest.raises(MultiBodyContractError, match="unknown preset"):
        system_from_preset("pluto-charon")


@pytest.mark.parametrize("system_id", PRESETS)
def test_state_round_trip_is_machine_precision(system_id):
    sys = system_from_preset(system_id)
    r_km = [sys.du_km * 0.3711, -sys.du_km * 1.77, sys.du_km * 0.0913]
    v = [1.234e-3 * sys.vu_km_s, -0.5 * sys.vu_km_s, 2.718e-2 * sys.vu_km_s]
    t = 123456.75
    canon = sys.to_canonical_state(r_km, v, t)
    back = sys.to_physical_state(canon)
    worst = 0.0
    for a, b in zip(back, (*r_km, *v, t)):
        assert math.isfinite(a)
        worst = max(worst, abs(a - b) / max(abs(b), 1.0e-30))
    assert worst < 1.0e-14
    # scalar helpers agree with the vector path and each other
    assert sys.to_canonical_length(sys.to_physical_length(0.31415)) == pytest.approx(
        0.31415, rel=0.0)
    assert sys.to_canonical_velocity(sys.to_physical_velocity(-2.71)) == pytest.approx(
        -2.71, rel=0.0)
    assert sys.to_canonical_time(sys.to_physical_time(100.5)) == pytest.approx(
        100.5, rel=0.0)
    assert sys.period_of_revolution_s() == pytest.approx(2.0 * math.pi * sys.tu_s, rel=0.0)


@pytest.mark.parametrize("system_id", PRESETS)
def test_system_document_round_trips(system_id):
    sys = system_from_preset(system_id)
    text = document_to_json_text(sys.to_document())
    parsed = system_from_document(json.loads(text))
    assert parsed.system_id == sys.system_id
    assert parsed.mu == sys.mu == system_from_preset(system_id).mu
    assert parsed.tu_s == pytest.approx(sys.tu_s, rel=0.0)
    assert parsed.value_citations == sys.value_citations


# ---------------------------------------------------------------------------
# validation bites
# ---------------------------------------------------------------------------


def test_system_validation_rejects_lies():
    sys = _toy_system()
    doc = sys.to_document()
    doc["mu"] *= 1.01  # stored mu no longer gm2/(gm1+gm2)
    with pytest.raises(MultiBodyContractError, match="system.mu"):
        system_from_document(doc)
    doc = sys.to_document()
    doc["units"]["tu_s"] *= 2.0
    with pytest.raises(MultiBodyContractError, match="tu_s"):
        system_from_document(doc)
    doc = sys.to_document()
    doc["frame"] = "HERGET_3"
    with pytest.raises(MultiBodyContractError, match="CR3BP_SYNODIC"):
        system_from_document(doc)
    doc["frame"] = "CR3BP_SYNODIC"
    doc["provenance"]["value_citations"] = [
        dict(c, item="gm_km3_s2[primary_1]") if "distance" in c["item"] else c
        for c in doc["provenance"]["value_citations"]]
    with pytest.raises(MultiBodyContractError, match="distance_km"):
        system_from_document(doc)
    with pytest.raises(MultiBodyContractError, match="version"):
        system_from_document({**sys.to_document(), "schema_version": "9.9"})
    with pytest.raises(MultiBodyContractError, match="artifact_kind"):
        system_from_document({**sys.to_document(), "artifact_kind": "trajectory"})


def test_system_construction_rules():
    with pytest.raises(MultiBodyContractError, match="lighter"):
        MultiBodySystem(
            system_id="swapped",
            primary_1=Primary("Small", 2.5e3), primary_2=Primary("Big", 1.0e5),
            distance_km=1000.0,
            value_citations=(_cite("gm_km3_s2[primary_1]"),
                             _cite("gm_km3_s2[primary_2]"), _cite("distance_km")))
    with pytest.raises(MultiBodyContractError, match="distance_km"):
        MultiBodySystem(
            system_id="zero-d", primary_1=Primary("A", 1.0), primary_2=Primary("B", 0.5),
            distance_km=0.0,
            value_citations=(_cite("gm_km3_s2[primary_1]"),
                             _cite("gm_km3_s2[primary_2]"), _cite("distance_km")))
    with pytest.raises(MultiBodyContractError, match="not cited"):
        MultiBodySystem(
            system_id="uncited", primary_1=Primary("A", 1.0), primary_2=Primary("B", 0.5),
            distance_km=1.0,
            value_citations=(_cite("gm_km3_s2[primary_1]"),))
    with pytest.raises(MultiBodyContractError, match="system_id"):
        _toy_system(system_id="Earth-Moon")


def test_strict_json_no_nonfinite():
    doc = _toy_system().to_document()
    doc["distance_km"] = float("nan")
    with pytest.raises(ValueError):
        document_to_json_text(doc)


# ---------------------------------------------------------------------------
# the CR3BP conventions
# ---------------------------------------------------------------------------


def test_jacobi_at_equilibria():
    for system_id in PRESETS:
        mu = system_from_preset(system_id).mu
        l4 = (0.5 - mu, math.sqrt(3.0) / 2.0, 0.0, 0.0, 0.0, 0.0)
        l5 = (0.5 - mu, -math.sqrt(3.0) / 2.0, 0.0, 0.0, 0.0, 0.0)
        assert m.cr3bp_jacobi_constant(l4, mu) == pytest.approx(3.0, abs=1.0e-12)
        assert m.cr3bp_jacobi_constant(l5, mu) == pytest.approx(3.0, abs=1.0e-12)
        assert m.cr3bp_equilibrium_residual(*l4[:3], mu) < 1.0e-14


def test_equations_of_motion_match_pseudo_potential_gradient():
    mu = system_from_preset("earth-moon").mu
    state = (0.4, 0.3, 0.1, 0.5, -0.2, 0.07)
    d = m.cr3bp_equations_of_motion(state, mu)
    gx, gy, gz = m.cr3bp_pseudo_potential_gradient(*state[:3], mu)
    eps = 1.0e-6
    num = []
    for i in range(3):
        sp = list(state[:3]); sm = list(state[:3])
        sp[i] += eps; sm[i] -= eps
        num.append((m.cr3bp_pseudo_potential(*sp, mu) - m.cr3bp_pseudo_potential(*sm, mu))
                   / (2.0 * eps))
    assert d[0] == state[3] and d[1] == state[4] and d[2] == state[5]
    assert d[3] == pytest.approx(gx + 2.0 * state[4], rel=1.0e-12)
    assert d[4] == pytest.approx(gy - 2.0 * state[3], rel=1.0e-12)
    assert d[5] == pytest.approx(gz, rel=1.0e-12)
    for a, b in zip(num, (gx, gy, gz)):
        assert a == pytest.approx(b, rel=1.0e-5)


def test_jacobi_is_conserved_along_a_flow():
    # RK4 on the contract EOM: C_J drift over one unit of canonical time
    # must stay at the integrator's own truncation level.
    mu = 0.01
    s = (0.5 - mu, math.sqrt(3.0) / 2.0, 0.05, 0.1, 0.0, 0.0)
    c0 = m.cr3bp_jacobi_constant(s, mu)
    h = 1.0e-3

    def rhs(y):
        return m.cr3bp_equations_of_motion(y, mu)

    y = s
    for _ in range(1000):
        k1 = rhs(y)
        k2 = rhs(tuple(a + 0.5 * h * b for a, b in zip(y, k1)))
        k3 = rhs(tuple(a + 0.5 * h * b for a, b in zip(y, k2)))
        k4 = rhs(tuple(a + h * b for a, b in zip(y, k3)))
        y = tuple(a + h / 6.0 * (b + 2.0 * c + 2.0 * d + e)
                  for a, b, c, d, e in zip(y, k1, k2, k3, k4))
    assert abs(m.cr3bp_jacobi_constant(y, mu) - c0) < 1.0e-8


def test_classify_monodromy():
    g = math.exp(0.5)
    assert classify_monodromy([[g, 0], [1 / g, 0], [1, 0], [1, 0]]) == "unstable"
    assert classify_monodromy([[1, 0], [1, 0], [-1, 0], [-1, 0]]) == "marginally_stable"
    assert classify_monodromy([[1, 0], [1, 0],
                               [0.5, 0.8660254037844386], [0.5, -0.8660254037844386]]
                              ) == "marginally_stable"
    assert classify_monodromy([[0.5, 0.8660254037844386], [0.5, -0.8660254037844386],
                               [0.9, 0.4358898943540674], [0.9, -0.4358898943540674]]
                              ) == "linearly_stable"
    assert classify_monodromy([[1 + 5.0e-9, 0], [1, 0]]) == "marginally_stable"
    with pytest.raises(MultiBodyContractError):
        classify_monodromy([])


def test_stability_classification_must_follow_eigenvalues():
    sys = system_from_preset("earth-moon")
    eigs = [[math.exp(0.3), 0], [math.exp(-0.3), 0], [1, 0], [1, 0]]
    with pytest.raises(MultiBodyContractError, match="does not"):
        StabilityCertificate("c", sys.system_id, sys.mu, "periodic_orbit", "po",
                             eigs, "linearly_stable")
    cert = StabilityCertificate("c", sys.system_id, sys.mu, "periodic_orbit", "po",
                                eigs, "unstable", tolerance=1.0e-8)
    assert cert.unstable and cert.classification == "unstable"
    assert cert.lyapunov_index == pytest.approx(0.3, rel=1.0e-12)
    assert cert.monodromy_trace == pytest.approx(eigs[0][0] + eigs[1][0] + 2.0,
                                                rel=1.0e-12)
    doc = json.loads(document_to_json_text(cert.to_document()))
    doc["lyapunov_index"] = 0.25
    with pytest.raises(MultiBodyContractError, match="lyapunov_index"):
        stability_certificate_from_document(doc, sys)
    doc = json.loads(document_to_json_text(cert.to_document()))
    doc["eigenvalues"][0][0] = 1.0
    doc["classification"] = "marginally_stable"
    doc.pop("lyapunov_index"); doc.pop("monodromy_trace")
    with pytest.raises(MultiBodyContractError, match="does not"):
        stability_certificate_from_document(doc, sys)


# ---------------------------------------------------------------------------
# artifacts
# ---------------------------------------------------------------------------


class _ToyModel:
    def __init__(self, system):
        self._system = system

    @property
    def system(self):
        return self._system

    def equations_of_motion(self, t_tu, state_canonical):
        return m.cr3bp_equations_of_motion(state_canonical, self._system.mu)

    def variational_equations(self, t_tu, state_canonical):
        return (0.0,) * STM_FLAT_DIM

    def pseudo_potential(self, coords):
        return m.cr3bp_pseudo_potential(coords[0], coords[1], coords[2], self._system.mu)

    def jacobi_constant(self, state_canonical):
        return m.cr3bp_jacobi_constant(state_canonical, self._system.mu)


class _ConstIntegrator:
    def propagate(self, model, initial_state, t0_tu, t1_tu):
        return IntegratedTrajectory((t0_tu, t1_tu), (tuple(initial_state),
                                                     tuple(initial_state)),
                                    "constant-of-motion-fake")


def test_protocols_are_runtime_checkable():
    model = _ToyModel(_toy_system())
    assert isinstance(model, MultiBodyModel)
    assert isinstance(_ConstIntegrator(), MultiBodyIntegrator)
    assert not isinstance(object(), MultiBodyModel)


def _toy_states(sys):
    mu = sys.mu
    base = [0.5 - mu, math.sqrt(3.0) / 2.0, 0.0, 0.0, 0.0, 0.0]
    second = [base[0], base[1], 0.01, 0.02, 0.0, 0.0]
    return base, second


def test_trajectory_sealing_and_conservation_books():
    sys = _toy_system()
    model = _ToyModel(sys)
    base, second = _toy_states(sys)
    it = IntegratedTrajectory((0.0, 0.5, 1.0), (base, second, base), "rk8")
    art = it.to_artifact("traj-1", model, PROV,
                         IntegratorSpec("rk8", tolerance_rel=1.0e-12, steps=1000))
    assert art.system_id == sys.system_id
    assert art.mu == sys.mu
    assert art.jacobi_drift == art.jacobi_conservation()
    parsed = trajectory_from_document(
        json.loads(document_to_json_text(art.to_document())), sys)
    assert parsed.states == it.states
    assert parsed.jacobi_c == art.jacobi_c
    assert parsed.integrator.tolerance_rel == 1.0e-12


def test_trajectory_rejects_a_lying_jacobi_ledger():
    sys = _toy_system()
    base, second = _toy_states(sys)
    truth = [m.cr3bp_jacobi_constant(s, sys.mu) for s in (base, second)]
    with pytest.raises(MultiBodyContractError, match="jacobi_c\\[1\\]"):
        TrajectoryArtifact("t", "toy-system", sys.mu, "canonical_cartesian",
                           (0.0, 1.0), (base, second), (truth[0], truth[1] + 0.5))
    with pytest.raises(MultiBodyContractError, match="jacobi_drift"):
        TrajectoryArtifact("t", "toy-system", sys.mu, "canonical_cartesian",
                           (0.0, 1.0), (base, second), truth, jacobi_drift=1.0)
    with pytest.raises(MultiBodyContractError, match="decreases"):
        TrajectoryArtifact("t", "toy-system", sys.mu, "canonical_cartesian",
                           (1.0, 0.0), (base, second), truth)
    with pytest.raises(MultiBodyContractError, match="states"):
        TrajectoryArtifact("t", "toy-system", sys.mu, "canonical_cartesian",
                           (0.0, 1.0), (base,), truth)


def test_physical_payload_checked_against_its_system():
    sys = _toy_system()
    base, second = _toy_states(sys)
    phys = [tuple(a * b for a, b in zip(s[:3], (sys.du_km,) * 3))
            + tuple(a * b for a, b in zip(s[3:], (sys.vu_km_s,) * 3))
            for s in (base, second)]
    truth = [m.cr3bp_jacobi_constant(s, sys.mu) for s in (base, second)]
    art = TrajectoryArtifact("t-phys", "toy-system", sys.mu, "physical_cartesian",
                             (0.0, 1.0), phys, truth)
    parsed = trajectory_from_document(art.to_document(), sys)  # with system: checked
    assert parsed.jacobi_c == pytest.approx(truth, rel=1.0e-9)
    bad = art.to_document()
    bad["jacobi_c"] = [0.0, 1.5]
    bad["jacobi_drift"] = 1.5
    with pytest.raises(MultiBodyContractError, match="physical"):
        trajectory_from_document(bad, sys)


def test_equilibrium_rules():
    sys = system_from_preset("earth-moon")
    mu = sys.mu
    l4 = (0.5 - mu, math.sqrt(3.0) / 2.0, 0.0)
    eq = EquilibriumArtifact("eq-l4", sys.system_id, mu, "L4", l4,
                             2.0 * m.cr3bp_pseudo_potential(*l4, mu),
                             m.cr3bp_equilibrium_residual(*l4, mu))
    assert eq.jacobi_c == 3.0
    parsed = equilibrium_from_document(
        json.loads(document_to_json_text(eq.to_document())), sys)
    assert parsed.coordinates_canonical == pytest.approx(l4, abs=0.0)
    with pytest.raises(MultiBodyContractError, match="equilateral"):
        EquilibriumArtifact("e", sys.system_id, mu, "L5", (0.5, math.sqrt(3) / 2, 0.0),
                            3.0, 0.0)
    with pytest.raises(MultiBodyContractError, match="jacobi_c"):
        EquilibriumArtifact("e", sys.system_id, mu, "L4", l4, 2.9,
                            m.cr3bp_equilibrium_residual(*l4, mu))
    x_l2 = 1.0 + mu ** (1 / 3)  # rough, but > 1 - mu
    with pytest.raises(MultiBodyContractError, match="residual"):
        EquilibriumArtifact("e", sys.system_id, mu, "L2", (x_l2, 0.0, 0.0),
                            2.0 * m.cr3bp_pseudo_potential(x_l2, 0.0, 0.0, mu),
                            1.0e-9, method="newton")


def test_periodic_orbit_rules():
    sys = _toy_system()
    base, second = _toy_states(sys)
    times = (0.0, 0.5, 1.0)
    po = PeriodicOrbitArtifact("po", "toy-system", sys.mu, "canonical_cartesian",
                               times, (base, second, base), period_tu=1.0, planar=True,
                               member_of="L4-virtual", integrator=IntegratorSpec("fmon"))
    assert po.closed_gap == 0.0
    parsed = periodic_orbit_from_document(
        json.loads(document_to_json_text(po.to_document())), sys)
    assert parsed.member_of == "L4-virtual" and parsed.planar
    with pytest.raises(MultiBodyContractError, match="period"):
        PeriodicOrbitArtifact("po", "toy-system", sys.mu, "canonical_cartesian",
                              times, (base, second, base), period_tu=2.0)
    with pytest.raises(MultiBodyContractError, match="closed_gap"):
        PeriodicOrbitArtifact("po", "toy-system", sys.mu, "canonical_cartesian",
                              times, (base, second, second), period_tu=1.0,
                              closed_gap=1.0e-12)


@pytest.mark.parametrize("loader", [system_from_document, trajectory_from_document,
                                    equilibrium_from_document,
                                    periodic_orbit_from_document,
                                    stability_certificate_from_document])
def test_kind_gate_rejects_foreign_documents(loader):
    sys_doc = system_from_preset("earth-moon").to_document()
    kind = sys_doc["artifact_kind"]
    if loader is not system_from_document:
        with pytest.raises(MultiBodyContractError, match=kind):
            loader(sys_doc)
        with pytest.raises(MultiBodyContractError, match="version"):
            loader({**sys_doc, "schema_version": "2.0"})


def test_schema_enums_match_module_constants():
    bundle = json.loads((
        __import__("importlib.resources", fromlist=["files"]).files("orbitopt")
        .joinpath("schemas", CONTRACT_SCHEMA_FILE).read_text(encoding="utf-8")))
    defs = bundle["$defs"]
    assert set(defs) >= set(m.ARTIFACT_KINDS) | {"provenance", "primary",
                                                 "value_citation", "state_vec"}
    assert defs["equilibrium"]["properties"]["point"]["enum"] == list(m.LIBRATION_POINTS)
    assert (defs["equilibrium"]["properties"]["method"]["enum"]
            == list(m.EQUILIBRIUM_METHODS))
    assert (defs["stability_certificate"]["properties"]["classification"]["enum"]
            == list(m.STABILITY_CLASSES))
    assert (defs["stability_certificate"]["properties"]["method"]["enum"]
            == list(m.STABILITY_METHODS))
    for member in ("trajectory", "periodic_orbit"):
        assert (defs[member]["properties"]["state_representation"]["enum"]
                == list(m.STATE_REPRESENTATIONS))
