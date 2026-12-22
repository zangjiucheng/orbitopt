"""E15-01 scientific experiment contract: contract validation, cost, records and the four starter cases.

The acceptance points get their own tests: the four cases register and their
references reproduce independently; evaluation cost is measured and recorded;
the schema is versioned; and mismatches — wrong units, wrong fidelities — fail
loudly. Reference expectations here are re-derived from the closed forms by
hand, not read back from the case modules.
"""

from __future__ import annotations

import json
import math

import pytest

import orbitopt.science as sci
from orbitopt.agent.experiments import ArtifactStore, ArtifactError

CASE_IDS = ("e15.heat-1d-steady", "e15.quadrature-sine", "e15.poisson-unit-square", "e15.surrogate-hohmann-dv",
            "e15.heat-1d-phase", "e15.ishigami",  # E15-06 added the ladder, E15-07 the Ishigami case
            "e15c.heat-2d-steady",  # E15C-03 added the heterogeneous 2-D conduction ladder
            "e15.fin-radiative",  # E15C-06 added the convective-radiative fin
            "e15c.panel-nonlinear",  # E15C-11 added the patterned non-linear panel
            "e28.orbit-j2")  # E28-01 added the two-body + J2 orbital ladder


@pytest.fixture()
def store(tmp_path):
    return ArtifactStore(tmp_path / "runs")


# ---------------------------------------------------------------- registration and independent references

def test_every_registered_case_has_a_valid_contract():
    assert {c.contract.model_id for c in sci.list_cases()} == set(CASE_IDS)
    for case in sci.list_cases():
        assert case.contract.validate() == []
        assert case.contract.reference_fidelity not in case.contract.fidelities
        assert set(case.contract.checkable) <= set(case.contract.fidelities)


def test_reference_reproduces_independently_of_registration():
    for case in sci.list_cases():
        recomputed = case.compute_reference()
        assert recomputed.digest() == case.contract.reference.digest(), case.contract.model_id
        case.verify_reference()  # raises ReferenceDisagreementError on drift


def test_heat_reference_matches_hand_derived_closed_form():
    # T(x) = T0 + Cx - qx^2/(2k), C = (T1-T0)/L + qL/(2k); L=1, k=10, q=1000, T0=300, T1=350.
    c = (350.0 - 300.0) / 1.0 + 1000.0 * 1.0 / 20.0
    assert sci.case("e15.heat-1d-steady").contract.reference.values["T_mid"] == pytest.approx(
        300.0 + c * 0.5 - 1000.0 * 0.25 / 20.0)
    assert sci.case("e15.heat-1d-steady").contract.reference.values["T_mid"] == pytest.approx(337.5)
    assert sci.case("e15.heat-1d-steady").contract.reference.values["flux_left"] == pytest.approx(-1000.0)


def test_quadrature_reference_is_the_exact_integral():
    assert sci.case("e15.quadrature-sine").contract.reference.values["integral"] == pytest.approx(2.0, abs=1e-12)


def test_poisson_reference_is_the_manufactured_solution():
    # The canonical 31-point grid has its centre node at x = y = 0.5, where u = 1 exactly.
    assert sci.case("e15.poisson-unit-square").contract.reference.values["u_center"] == pytest.approx(1.0)


def test_surrogate_reference_is_exact_hohmann():
    mu = 3.986004418e14
    r1, r2 = 6678e3, 42164e3
    v1 = math.sqrt(mu / r1)
    vp = math.sqrt(2 * r2 * v1 * v1 / (r1 + r2))
    exact = (vp - v1) + (math.sqrt(mu / r2) - vp * r1 / r2)
    assert exact / 1000 == pytest.approx(3.892607743591312)
    assert sci.case("e15.surrogate-hohmann-dv").contract.reference.values["dv_total"] == pytest.approx(
        exact / 1000)


# ---------------------------------------------------------------- records: run, store, read back

@pytest.mark.parametrize("model_id", CASE_IDS)
def test_run_experiment_records_measured_cost_and_passes_reference(model_id, store):
    run = sci.run_experiment(sci.case(model_id), store)
    assert run.reference_check is not None and run.reference_check.passed
    assert run.cost.wall_time_s >= 0.0
    assert run.cost.compute.magnitude > 0 and run.cost.compute.unit == "1"
    assert run.cost.compute.kind in sci.COMPUTE_KINDS
    assert run.run_id and run.run_id.startswith("sha256:")
    back = sci.load_run(store, run.run_id)
    assert back.to_dict() == run.to_dict()


def test_record_carries_provenance_and_digest_binding(store):
    run = sci.run_experiment(sci.case("e15.heat-1d-steady"), store)
    assert run.provenance["orbitopt_version"]
    assert run.provenance["created_at"].endswith("+00:00")
    assert run.contract_digest == sci.case("e15.heat-1d-steady").contract.digest


def test_record_round_trips_through_the_schema(store):
    run = sci.run_experiment(sci.case("e15.poisson-unit-square"), store)
    data = run.to_dict()
    assert data["schemaVersion"] == sci.RUN_SCHEMA_VERSION
    assert set(data["cost"]) == {"wall_time_s", "compute"}
    parsed = sci.SimulationRun.from_dict(data, run_id=run.run_id)
    assert parsed.cost.compute.kind == run.cost.compute.kind


def test_tampered_record_fails_its_digest(store):
    run = sci.run_experiment(sci.case("e15.quadrature-sine"), store)
    store._path(run.run_id).write_bytes(b"tampered")
    with pytest.raises(ArtifactError):
        sci.load_run(store, run.run_id)


def test_record_with_unknown_schema_version_is_rejected(store):
    run = sci.run_experiment(sci.case("e15.heat-1d-steady"), store)
    broken = run.to_dict()
    broken["schemaVersion"] = "9.9"
    with pytest.raises(sci.MalformedRecordError):
        sci.SimulationRun.from_dict(broken)


def test_record_missing_field_is_rejected(store):
    run = sci.run_experiment(sci.case("e15.heat-1d-steady"), store)
    broken = run.to_dict()
    del broken["cost"]["wall_time_s"]
    with pytest.raises(sci.MalformedRecordError):
        sci.SimulationRun.from_dict(broken)


# ---------------------------------------------------------------- units: conversion accepted, mismatch rejected

def test_si_input_is_stored_and_used(store):
    run = sci.run_experiment(sci.case("e15.surrogate-hohmann-dv"), store,
                             {"r1": {"value": 6678e3, "unit": "m"}, "r2": {"value": 42164e3, "unit": "m"}})
    assert run.inputs[0].si_value == pytest.approx(6678e3)
    assert run.reference_check.passed


def test_same_dimension_other_unit_is_converted(store):
    run = sci.run_experiment(sci.case("e15.heat-1d-steady"), store,
                             {"L": {"value": 1000.0, "unit": "mm"}, "k": 10.0, "q": 1000.0, "T0": 300.0,
                              "T1": 350.0}, verify=False)
    assert run.inputs[0].value == 1000.0 and run.inputs[0].unit == "mm"
    assert run.inputs[0].si_value == pytest.approx(1.0)
    assert run.reference_check is None


def test_dimension_mismatch_is_rejected(store):
    with pytest.raises(sci.UnitMismatchError):
        sci.run_experiment(sci.case("e15.heat-1d-steady"), store,
                           {"L": {"value": 1.0, "unit": "K"}, "k": 10, "q": 1000, "T0": 300, "T1": 350})


def test_unparsable_unit_is_rejected(store):
    with pytest.raises(sci.UnitMismatchError):
        sci.run_experiment(sci.case("e15.heat-1d-steady"), store,
                           {"L": {"value": 1.0, "unit": "banana"}, "k": 10, "q": 1000, "T0": 300, "T1": 350})


def test_domain_bounds_are_enforced(store):
    with pytest.raises(sci.ContractError):
        sci.run_experiment(sci.case("e15.heat-1d-steady"), store,
                           {"L": -1.0, "k": 10, "q": 1000, "T0": 300, "T1": 350})


def test_integer_input_must_be_integral(store):
    with pytest.raises(sci.ContractError):
        sci.run_experiment(sci.case("e15.poisson-unit-square"), store, {"n": 31.5})


def test_unknown_or_missing_inputs_are_listed(store):
    with pytest.raises(sci.ContractError, match="unknown fields extra"):
        sci.run_experiment(sci.case("e15.poisson-unit-square"), store, {"n": 31, "extra": 1})
    with pytest.raises(sci.ContractError, match="omit"):
        sci.run_experiment(sci.case("e15.quadrature-sine"), store, {"n": 64})


# ---------------------------------------------------------------- fidelity: ladder, checkable, reference

def test_undeclared_fidelity_is_rejected(store):
    with pytest.raises(sci.FidelityMismatchError):
        sci.run_experiment(sci.case("e15.heat-1d-steady"), store, fidelity="spectral")


def test_reference_fidelity_is_not_checkable_as_a_run_level(store):
    with pytest.raises(sci.FidelityMismatchError):
        sci.run_experiment(sci.case("e15.poisson-unit-square"), store, fidelity="analytical")


def test_quadrature_passes_reference_at_both_fidelities(store):
    for fidelity in ("trapezoid", "simpson"):
        run = sci.run_experiment(sci.case("e15.quadrature-sine"), store, fidelity=fidelity)
        assert run.reference_check.passed
        assert run.cost.compute.magnitude == 65.0


def test_simpson_refuses_odd_panel_count(store):
    with pytest.raises(sci.ContractError, match="even panel count"):
        sci.run_experiment(sci.case("e15.quadrature-sine"), store, {"a": 0, "b": math.pi, "n": 63},
                           fidelity="simpson")


def test_surrogate_refuses_out_of_domain_ratios(store):
    with pytest.raises(sci.ContractError, match="fitted for"):
        sci.run_experiment(sci.case("e15.surrogate-hohmann-dv"), store, {"r1": 6678.0, "r2": 6678.0 * 21})


def test_check_against_reference_requires_canonical_inputs(store):
    with pytest.raises(sci.ReferenceDisagreementError):
        sci.run_experiment(sci.case("e15.quadrature-sine"), store, {"a": 1.0, "b": math.pi, "n": 64})


def test_reference_check_records_failing_tolerance_without_raising():
    case = sci.case("e15.quadrature-sine")
    si = {"a": 0.0, "b": math.pi, "n": 64.0}
    check = sci.check_reference(case, si, {"integral": 1.5}, "trapezoid")
    assert check.passed is False
    row = check.agreement[0]
    assert row.difference == pytest.approx(0.5)
    assert row.tolerance == pytest.approx(case.contract.reference.tolerance.bound(2.0))


# ---------------------------------------------------------------- contract validation and the JSON boundary

def test_contract_json_round_trips_and_digests_stably():
    for case in sci.list_cases():
        parsed = sci.parse_model(case.contract.to_dict())
        assert parsed.digest == case.contract.digest
        assert json.loads(json.dumps(case.contract.to_dict()))["model_id"] == case.contract.model_id


def test_parse_model_rejects_a_schema_violation():
    broken = sci.case("e15.heat-1d-steady").contract.to_dict()
    broken["fidelities"] = []
    with pytest.raises(sci.ContractError):
        sci.parse_model(broken)


def test_validate_contract_flags_checkable_off_ladder():
    model = sci.case("e15.poisson-unit-square").contract
    mutant = sci.SimulationModel(model.model_id, model.title, model.fidelities, model.reference_fidelity,
                                 ("spectral",), model.inputs, model.outputs, model.cost, model.reference)
    assert any("not on the fidelity ladder" in p for p in mutant.validate())


def test_validate_contract_flags_unit_dimension_mismatch_in_reference():
    model = sci.case("e15.heat-1d-steady").contract
    ref = model.reference
    bad_inputs = dict(ref.inputs)
    bad_inputs["L"] = {"value": 1.0, "unit": "s"}
    bad_ref = sci.ReferenceSolution(ref.method, bad_inputs, ref.values, ref.tolerance, ref.reproduce)
    mutant = sci.SimulationModel(model.model_id, model.title, model.fidelities, model.reference_fidelity,
                                 model.checkable, model.inputs, model.outputs, model.cost, bad_ref)
    assert any("different dimensions" in p for p in mutant.validate())


def test_validate_contract_flags_bad_tolerance():
    model = sci.case("e15.heat-1d-steady").contract
    bad_ref = sci.ReferenceSolution(model.reference.method, model.reference.inputs, model.reference.values,
                                    sci.Tolerance(absolute=0.0, relative=0.0), model.reference.reproduce)
    mutant = sci.SimulationModel(model.model_id, model.title, model.fidelities, model.reference_fidelity,
                                 model.checkable, model.inputs, model.outputs, model.cost, bad_ref)
    assert any("tolerance" in p for p in mutant.validate())


def test_unknown_case_is_a_lookup_error():
    with pytest.raises(sci.UnknownCaseError):
        sci.case("e15.nothere")


def test_cost_estimate_rejects_a_nonpositive_measure():
    with pytest.raises(sci.ContractError):
        sci.ComputeMeasure("flop_estimate", 0.0)
    with pytest.raises(sci.ContractError):
        sci.ComputeMeasure("benchmarks", 1.0)


def test_every_public_science_name_resolves():
    """``__all__`` is the star-import contract: a lazily re-exported name
    that no submodule defines breaks ``from orbitopt.science import *``."""
    import orbitopt.science as science

    missing = [name for name in science.__all__ if not hasattr(science, name)]
    assert missing == []
    namespace: dict = {}
    exec("from orbitopt.science import *", namespace)
    assert "calibrate" in namespace and "run_investigation" in namespace
