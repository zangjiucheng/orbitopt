"""E15C-06: the leakage gate, the grouped statistics, and the extrapolation study on a closed-form-free case.

Three acceptance lines, three groups of tests. The grouped test counts *runs*, not the folds and points that
share a run's fit, and a deterministic sign-flip permutation is what scores it, so a test can pin the p-value to
its floor. The leakage audit is mechanical: a column set that an affine fit explains is refused a generalization
evaluation whatever its author declared, which is exactly what the quadrature and heat sets are. And the fin is
the case no closed form exists for — its contract, its feature set, and its extrapolation study are the artifact
the E15-04 numbers could not be: generalization measured where the features cannot be the answer.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np

import orbitopt.science as sci
from orbitopt.science.errors import ContractError, PhysicsFeatureError, StatsError
from orbitopt.science.physics_features import (LEAKAGE_RESIDUAL_RELATIVE, PhysicsFeature, affine_residual_relative,
                                               audit_feature_set, extrapolation_study, feature_set,
                                               generalization_feature_set)
from orbitopt.science.physics_features.generalization import EXTRAPOLATION, INTERPOLATION
from orbitopt.science.stats import (DEFAULT_TEST_SEED, GroupedPaired, group_aggregates, grouped_paired_test,
                                    holm_adjust)
from orbitopt.science.surrogates import design_window, sample_design, surrogate

FIN = "e15.fin-radiative"
HOHMANN = "e15.surrogate-hohmann-dv"
QUADRATURE = "e15.quadrature-sine"
HEAT = "e15.heat-1d-steady"
POISSON = "e15.poisson-unit-square"


# --------------------------------------------------------------------------- grouped statistics


def test_the_grouped_test_counts_groups_not_observations():
    """Six runs of four correlated points each, a clean effect: the test sees six observations, not 24."""
    differences, groups = [], []
    for run in range(6):
        for _ in range(4):
            differences.append(-0.5 - 0.1 * run)
            groups.append(f"model|{run}")
    result = grouped_paired_test("test", differences, groups, "one run", seed=DEFAULT_TEST_SEED)
    assert isinstance(result, GroupedPaired)
    assert result.n_groups == 6 and result.n_observations == 24
    assert result.mean == pytest.approx(np.mean([-0.5 - 0.1 * run for run in range(6)]))
    assert result.verdict == "better" and result.wins == 6 and result.losses == 0
    assert result.ci_high < 0.0
    assert result.p_value is not None and result.p_value < 0.05, \
        "six unanimous groups must reach significance at their exact two-sided floor of 2/2^6"
    assert result.p_value == pytest.approx(2.0 / 2**6, rel=2e-2), "Monte-Carlo sign flips jitter the exact floor"


def test_the_grouped_test_is_deterministic_and_honours_the_sign_flip_floor():
    differences = [-1.0, -2.0, -1.5, -3.0]
    groups = ["a", "a", "b", "c"]
    first = grouped_paired_test("t", differences, groups, "one run", replicates=999, seed=7)
    again = grouped_paired_test("t", differences, groups, "one run", replicates=999, seed=7)
    assert first.p_value == again.p_value
    assert first.p_value == pytest.approx(2.0 / 2**3, rel=3e-2), \
        "only the two all-same-sign flip patterns match a perfect three-group effect"


def test_a_forty_group_sign_flip_signal_sits_at_the_permutation_floor():
    differences, groups = [], []
    for run in range(40):
        differences.extend([-(1.0 + run)] * 3)
        groups.extend([f"g|{run}"] * 3)
    result = grouped_paired_test("t", differences, groups, "one run", replicates=9999, seed=5)
    assert result.p_value is not None
    assert 0.0 < result.p_value <= 3.0 / 10000.0, "no random sign pattern can match all-forty-negative; p is the MC floor"


def test_a_grouped_null_effect_does_not_claim_a_difference():
    rng = np.random.default_rng(11)
    differences, groups = [], []
    for run in range(20):
        differences.extend(rng.normal(0.0, 1.0, size=4))
        groups.extend([f"m|{run}"] * 4)
    result = grouped_paired_test("t", differences, groups, "one run")
    assert result.p_value is not None and result.p_value > 0.05
    assert result.verdict == "no difference at this sample size"


def test_grouped_statistics_refuse_inputs_that_make_no_sense():
    with pytest.raises(StatsError):
        group_aggregates([1.0, 2.0], ["a"])
    with pytest.raises(StatsError):
        grouped_paired_test("t", [1.0], ["a"], "one run")
    with pytest.raises(StatsError):
        grouped_paired_test("t", [1.0, np.nan], ["a", "b"], "one run")


def test_holm_adjusts_a_family_and_leaves_absent_tests_alone():
    adjusted = holm_adjust({"a": 0.001, "b": 0.02, "c": 0.03, "d": None})
    assert adjusted["d"] is None
    assert adjusted["a"] == pytest.approx(0.003)
    assert adjusted["b"] == pytest.approx(0.04)
    assert adjusted["c"] == pytest.approx(0.04)
    assert adjusted["a"] <= adjusted["b"] <= adjusted["c"]


# --------------------------------------------------------------------------- leakage audit


def test_affine_residual_is_zero_on_an_affine_copy_of_the_target():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(40, 2))
    y = 3.0 + x @ np.array([2.0, -1.0])
    assert affine_residual_relative(x, y) == pytest.approx(0.0, abs=1e-9)
    assert affine_residual_relative(x, rng.normal(size=40)) > 0.9


@pytest.mark.parametrize("model_id", [QUADRATURE, HEAT, POISSON])
def test_sets_that_encode_their_target_are_refused_by_name(model_id):
    features = feature_set(model_id)
    case = sci.case(model_id)
    window = design_window(case, features.window_fraction)
    rows = sample_design(case, window, 32, seed=5, output=features.output)
    with pytest.raises(PhysicsFeatureError) as excinfo:
        generalization_feature_set(features, rows.x_si, rows.y, list(window.names))
    message = str(excinfo.value)
    assert "refused" in message
    if features.target_knowledge != "none":
        assert features.target_knowledge in message
    else:
        assert "affine residual" in message


def test_the_fin_and_hohmann_sets_pass_the_gate_and_are_marked_safe():
    for model_id in (FIN, HOHMANN):
        features = feature_set(model_id)
        assert features.target_knowledge == "none" and features.generalization_safe
        audit = audit_feature_set(features, *_sample(model_id, features), threshold=LEAKAGE_RESIDUAL_RELATIVE)
        assert audit.generalization_admissible, audit.refusal_reason
        assert audit.residual_relative >= LEAKAGE_RESIDUAL_RELATIVE


def _sample(model_id, features):
    case = sci.case(model_id)
    window = design_window(case, features.window_fraction)
    rows = sample_design(case, window, 48, seed=13, output=features.output)
    return rows.x_si, rows.y, list(window.names)


def test_target_knowledge_is_declared_and_serialised_for_every_feature():
    for model_id in sci.physics_features.list_feature_sets():
        features = feature_set(model_id)
        document = features.document()
        assert document["target_knowledge"] == features.target_knowledge
        assert document["generalization_safe"] == features.generalization_safe
        for spec in document["features"]:
            assert spec["target_knowledge"] in ("none", "affine-encoding", "analytical-target")


def test_a_feature_that_declares_no_target_knowledge_but_leaks_is_still_refused():
    leaking = PhysicsFeature(name="exact", kind="dimensionless-group", expression="the target itself", dimension="1",
                             rationale="a deliberate leak for the audit to catch", provenance="test fixture",
                             apply=lambda inputs: float(inputs["x"]), target_knowledge="none")
    bare = sci.physics_features.PhysicsFeatureSet(model_id=QUADRATURE, output="integral", window_fraction=0.25,
                                                  features=(leaking,), constraints=(),
                                                  response=sci.physics_features.IDENTITY_RESPONSE)
    rows = np.linspace(0.0, 1.0, 24).reshape(-1, 1)
    y = 2.0 * rows[:, 0] + 1.0
    audit = audit_feature_set(bare, rows, y, ["x"])
    assert audit.declared_target_knowledge == "none"
    assert not audit.leakage_free, "the mechanical gate must catch a leak the declaration missed"
    with pytest.raises(PhysicsFeatureError, match="affine residual"):
        generalization_feature_set(bare, rows, y, ["x"])


# --------------------------------------------------------------------------- the fin case


def test_the_fin_contract_validates_and_pays_its_reference_check_at_both_fidelities(tmp_path):
    from orbitopt.agent.experiments import ArtifactStore
    case = sci.case(FIN)
    assert case.contract.model_id == FIN and len(case.contract.inputs) == 3
    store = ArtifactStore(tmp_path / "runs")
    for fidelity in ("fvm-2nd", "fvm-fine"):
        run = sci.run_experiment(case, store, fidelity=fidelity)
        assert run.reference_check.passed, f"{fidelity}: {[a.name for a in run.reference_check.agreement if not a.passed]}"


def test_the_fin_response_moves_the_way_the_physics_says():
    case = sci.case(FIN)
    base = case.evaluate({"beta": 0.8, "radiation": 1.5, "fin_parameter": 6.0}, "fvm-2nd").outputs
    hotter = case.evaluate({"beta": 0.8, "radiation": 1.5, "fin_parameter": 3.0}, "fvm-2nd").outputs
    assert hotter["tip_temperature"] > base["tip_temperature"] > 0.0
    assert base["tip_temperature"] <= 1.0
    radiating = case.evaluate({"beta": 0.8, "radiation": 6.0, "fin_parameter": 6.0}, "fvm-2nd").outputs
    assert radiating["tip_temperature"] < base["tip_temperature"]
    assert radiating["base_flux"] > base["base_flux"]


def test_the_fin_case_rejects_inputs_outside_its_declared_domain(tmp_path):
    from orbitopt.agent.experiments import ArtifactStore
    case = sci.case(FIN)
    with pytest.raises(ContractError):
        sci.run_experiment(case, ArtifactStore(tmp_path / "runs"),
                           inputs={"beta": 0.8, "radiation": 1.5, "fin_parameter": 60.0}, fidelity="fvm-2nd")


# --------------------------------------------------------------------------- the extrapolation study


@pytest.fixture(scope="module")
def fin_study() -> "object":
    return extrapolation_study(sci.case(FIN), models=(surrogate("poly-ols", degree=2),), n=24, test_n=16, seed=2)


def test_the_study_fits_inside_the_window_and_scores_regimes_outside_it(fin_study):
    assert fin_study.regimes[0].kind == INTERPOLATION and fin_study.regimes[0].name == "train-window"
    extrapolated = [regime for regime in fin_study.regimes if regime.kind == EXTRAPOLATION]
    assert len(extrapolated) >= 4, "full box plus at least one shifted window per axis"
    assert all(regime.raw_rmse >= 0.0 for regime in fin_study.regimes)
    document = fin_study.to_dict()
    assert document["format"] == "orbitopt-physics-generalization-1.0"
    assert document["leakage_audit"]["generalization_admissible"] is True
    assert document["physics"]["target_knowledge"] == "none"
    assert fin_study.digest().startswith("sha256:")
    assert "leakage audit" in fin_study.markdown().lower()


def test_the_study_records_a_regime_the_case_itself_cannot_score():
    study = extrapolation_study(sci.case(HOHMANN), models=(surrogate("poly-ols", degree=2),), n=24, test_n=16,
                                seed=4)
    failed = [regime for regime in study.regimes if regime.failure]
    assert failed, "the hohmann surrogate refuses designs outside its fit ratio, and the study must say so"
    assert all(math.isnan(regime.raw_rmse) for regime in failed)
    scored = [regime for regime in study.regimes if not regime.failure and regime.kind == EXTRAPOLATION]
    assert scored
    for regime in scored:
        assert regime.constraint_violations[1] <= regime.constraint_violations[0], \
            f"{regime.name}: the raw arm violated {regime.constraint_violations[0]}, physics " \
            f"{regime.constraint_violations[1]}"


def test_the_study_refuses_a_target_leaking_set_before_fitting_anything():
    with pytest.raises(PhysicsFeatureError, match="refused"):
        extrapolation_study(sci.case(QUADRATURE), n=16, test_n=8)
    with pytest.raises(PhysicsFeatureError, match="refused"):
        extrapolation_study(sci.case(POISSON), n=16, test_n=8)


def test_the_study_is_deterministic_end_to_end():
    models = (surrogate("poly-ols", degree=2),)
    first = extrapolation_study(sci.case(FIN), models=models, n=16, test_n=8, seed=9)
    again = extrapolation_study(sci.case(FIN), models=models, n=16, test_n=8, seed=9)
    assert first.digest() == again.digest()
