"""E15-04 physics-informed features: the registry, the checks, and the paired comparison that scores them.

The acceptance points get their own tests. The error change against the raw inputs is measured *paired* — same
rows, same folds, same output unit — and its significance is reported, so "same sample size, different coordinates"
is the only thing the two arms differ in. Predictions that break a physical constraint are detected, which needs
two halves to mean anything: a model that breaks one is flagged, and the simulator that generated the data is not,
so the claim belongs to the physics rather than to whoever wrote the check. Every feature and constraint carries
its physical argument and its provenance, and a test asserts that none of it is a placeholder. Closed forms are
re-derived here rather than read back out of ``physics_features.sets``.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from typing import ClassVar, Sequence

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np

import orbitopt.science as sci
from orbitopt.science.errors import PhysicsFeatureError, SurrogateError, UnknownFeatureSetError
from orbitopt.science.physics_features import (CONSTRAINT_KINDS, FEATURE_KINDS, FEATURE_SETS, FeatureStudy,
                                              MonotonicityConstraint, PairedSample, PhysicsFeature,
                                              PhysicsFeatureSet, check_constraints, feature_set, feature_study,
                                              feature_window, featurize, list_feature_sets)
from orbitopt.science.physics_features.comparison import _raw_arm, _score_arm
from orbitopt.science.registry import ExperimentCase
from orbitopt.science.surrogates import (Prediction, SURROGATES, cross_validate, design_window, register_surrogate,
                                         regression_metrics, sample_design, split_dataset, surrogate)
from orbitopt.science.surrogates.design import DesignWindow

HEAT = "e15.heat-1d-steady"
QUADRATURE = "e15.quadrature-sine"
POISSON = "e15.poisson-unit-square"
HOHMANN = "e15.surrogate-hohmann-dv"
CASES = (HEAT, QUADRATURE, POISSON, HOHMANN)
MU_EARTH = 3.986004418e14


def _simulator(experiment: ExperimentCase, names: Sequence[str], fidelity: str, output: str):
    """The case's own model as a ``predict``: what a perfect surrogate of this fidelity would answer."""

    def predict(rows: np.ndarray) -> Prediction:
        values = [float(experiment.evaluate({name: float(value) for name, value in zip(names, row)},
                                            fidelity).outputs[output])
                  for row in np.atleast_2d(np.asarray(rows, dtype=float))]
        return Prediction(mean=np.asarray(values, dtype=float), std=np.zeros(len(values)))

    return predict


def _rows(model_id: str, n: int = 40, seed: int = 5):
    """Raw SI design rows in the registered window, with the window and the fidelity that produced them."""
    experiment, features = sci.case(model_id), feature_set(model_id)
    window = design_window(experiment, features.window_fraction)
    dataset = sample_design(experiment, window, n, seed=seed, output=features.output)
    return experiment, window, dataset


def _as_mappings(names: Sequence[str], rows: np.ndarray) -> list[dict]:
    return [dict(zip(names, row)) for row in np.atleast_2d(rows)]


# ------------------------------------------------------------------ the registry and what it documents

def test_every_e15_case_registers_features_for_one_of_its_own_outputs():
    assert set(CASES) <= set(FEATURE_SETS)  # the starter cases, and any case later campaigns add
    assert set(FEATURE_SETS) == set(list_feature_sets())
    for model_id in FEATURE_SETS:
        features, contract = feature_set(model_id), sci.case(model_id).contract
        assert features.model_id == model_id
        assert features.output in {field.name for field in contract.outputs}
        assert features.features and 0.0 < features.window_fraction <= 1.0


def test_every_feature_and_constraint_states_its_physics_and_where_it_came_from():
    """The acceptance's "every physical feature is documented", checked mechanically over the registry."""
    for model_id in CASES:
        for feature in feature_set(model_id).features:
            assert feature.kind in FEATURE_KINDS
            assert len(feature.expression.strip()) > 3 and len(feature.dimension.strip()) > 0
            for field_name in ("rationale", "provenance"):
                assert len(getattr(feature, field_name).strip()) > 24, f"{model_id}.{feature.name} {field_name}"
        for constraint in feature_set(model_id).constraints:
            assert constraint.kind in CONSTRAINT_KINDS
            for field_name in ("statement", "provenance"):
                assert len(getattr(constraint, field_name).strip()) > 12, f"{model_id}.{constraint.name} {field_name}"
            assert constraint.tolerance_absolute >= 0.0 and constraint.tolerance_relative >= 0.0


def test_an_unregistered_case_names_the_ones_that_exist():
    with pytest.raises(UnknownFeatureSetError) as excinfo:
        feature_set("e15.not-a-case")
    assert HEAT in str(excinfo.value)


def test_a_feature_is_refused_when_its_documentation_would_not_hold_up():
    """A feature whose rationale is a shrug is not a physics feature, and the registry says so when it is built."""
    applied = PhysicsFeature(name="x", kind="scaling", expression="a", dimension="1", rationale="a real argument",
                             provenance="a real source", apply=lambda inputs: 1.0)
    with pytest.raises(PhysicsFeatureError):
        replace(applied, rationale="   ")
    with pytest.raises(PhysicsFeatureError):
        replace(applied, kind="vibes")
    with pytest.raises(PhysicsFeatureError):
        PhysicsFeatureSet(model_id="test.empty", output="y", window_fraction=0.25, features=(), constraints=())
    with pytest.raises(PhysicsFeatureError):
        PhysicsFeatureSet(model_id="test.duplicate", output="y", window_fraction=0.25, features=(applied, applied),
                          constraints=())


# ------------------------------------------------------------------ the features, against closed forms

def test_the_heat_features_are_the_two_terms_of_the_exact_steady_balance():
    """flux_left = k(T0-T1)/L - qL/2: the registered columns are its two terms, and they rebuild the answer."""
    _, window, dataset = _rows(HEAT, n=24, seed=3)
    names = list(window.names)
    inputs = _as_mappings(names, dataset.x_si)
    matrix = feature_set(HEAT).design_matrix(dataset.x_si, names)
    assert matrix[:, 0] == pytest.approx([i["k"] * (i["T0"] - i["T1"]) / i["L"] for i in inputs], rel=1e-12,
                                         abs=1e-9)
    assert matrix[:, 1] == pytest.approx([i["q"] * i["L"] for i in inputs], rel=1e-12, abs=1e-9)
    assert dataset.y == pytest.approx(matrix[:, 0] - 0.5 * matrix[:, 1], rel=1e-6, abs=1e-6)


def test_the_quadrature_features_are_the_exact_limit_and_its_leading_error_term():
    _, window, dataset = _rows(QUADRATURE, n=24, seed=3)
    names = list(window.names)
    inputs = _as_mappings(names, dataset.x_si)
    matrix = feature_set(QUADRATURE).design_matrix(dataset.x_si, names)
    exact = [math.cos(i["a"]) - math.cos(i["b"]) for i in inputs]
    assert matrix[:, 0] == pytest.approx(exact, rel=1e-12, abs=1e-12)
    assert matrix[:, 1] == pytest.approx([e * (i["b"] - i["a"]) ** 2 / i["n"] ** 2 for e, i in zip(exact, inputs)],
                                         rel=1e-12, abs=1e-15)
    assert np.all(np.sign(matrix[:, 1]) == np.sign(matrix[:, 0])), "the correction cannot change sign on its own"
    assert np.all(np.abs(matrix[:, 1]) < np.abs(matrix[:, 0])), "it is a correction, not the answer"


def test_the_poisson_node_feature_carries_the_parity_that_makes_the_output_a_sawtooth():
    """The raw inputs cannot see that a grid with an odd node count is exact at the centre."""
    _, window, dataset = _rows(POISSON, n=24, seed=3)
    names = list(window.names)
    counts = np.array([int(round(i["n"])) for i in _as_mappings(names, dataset.x_si)])
    matrix = feature_set(POISSON).design_matrix(dataset.x_si, names)
    assert matrix[:, 0] == pytest.approx(np.where(counts % 2, 1.0, np.cos(math.pi / (2.0 * (counts + 1))) ** 2),
                                        rel=1e-12)
    assert matrix[:, 1] == pytest.approx(1.0 / (counts + 1) ** 2, rel=1e-12)
    assert len(set(counts)) >= 2 and len(set(counts % 2)) == 2, "the window must reach both parities"


def test_the_hohmann_transform_is_the_circular_speed_and_inverts_with_the_interval():
    """A ratio transform scales a prediction *and* its standard deviation by the same per-row factor."""
    features = feature_set(HOHMANN)
    _, window, dataset = _rows(HOHMANN, n=24, seed=3)
    names = list(window.names)
    inputs = _as_mappings(names, dataset.x_si)
    targets = features.targets(dataset.x_si, dataset.y, names)
    scale = np.array([math.sqrt(MU_EARTH / i["r1"]) / 1000.0 for i in inputs])
    assert features.response.name == "dv_over_circular_speed" and features.response.mode == "ratio"
    assert targets == pytest.approx(dataset.y / scale, rel=1e-12)
    spread = 0.25 * targets + 0.1
    inverted = features.invert_prediction(dataset.x_si, Prediction(mean=targets, std=spread), names)
    assert inverted.mean == pytest.approx(dataset.y, rel=1e-12)
    assert inverted.std == pytest.approx(spread * scale, rel=1e-12)
    point = features.invert_prediction(dataset.x_si[:3], Prediction(mean=targets[:3]), names)
    assert point.std is None, "a point model does not grow an uncertainty by being inverted"
    assert features.design_matrix(dataset.x_si, names)[:, 0] == pytest.approx(
        np.log10([i["r2"] / i["r1"] for i in inputs]), rel=1e-12)


def test_featurize_moves_the_rows_and_nothing_else():
    """Same rows, same targets, same provenance: only the design columns and the fitted target change."""
    features = feature_set(QUADRATURE)
    _, window, dataset = _rows(QUADRATURE, n=16, seed=7)
    physics = featurize(features, dataset)
    assert physics.indices == dataset.indices and physics.n == dataset.n
    assert physics.source.evaluations == dataset.source.evaluations
    assert physics.source.fidelity == dataset.source.fidelity
    assert physics.y == pytest.approx(dataset.y, rel=1e-12), "this set leaves the target alone"
    assert physics.window.names == features.feature_names
    assert physics.window.model_id == dataset.window.model_id
    bounds = feature_window(features, window, dataset.x_si)
    assert np.all(physics.x_si >= np.asarray(bounds.lower_si))
    assert np.all(physics.x_si <= np.asarray(bounds.upper_si))
    with pytest.raises(PhysicsFeatureError):
        featurize(features, physics)
    with pytest.raises(PhysicsFeatureError):
        featurize(feature_set(HEAT), dataset)


# ------------------------------------------------------------------ the constraints, against the physics

def test_the_simulator_itself_breaks_none_of_the_registered_constraints():
    """Otherwise the checks would be inventions to punish surrogates with, not statements about this physics."""
    for model_id in CASES:
        experiment, window, dataset = _rows(model_id, n=40, seed=5)
        names = list(window.names)
        checks = check_constraints(feature_set(model_id).constraints, window, dataset.x_si,
                                   _simulator(experiment, names, dataset.source.fidelity,
                                              feature_set(model_id).output), names)
        assert len(checks) == len(feature_set(model_id).constraints)
        for check in checks:
            assert check.probes > 0, f"{model_id}: {check.name} found no probe to ask"
            assert check.violations == 0, f"{model_id}: {check.name} at {check.worst_probe}"
            assert check.worst_residual <= max(1e-6, 1e-6 * float(np.ptp(dataset.y)))


def test_a_sign_flipped_model_is_caught_by_the_constraints_with_a_direction():
    """The detection half of the acceptance: get the sign wrong and the checks say so, on the same probes."""
    for model_id in (HEAT, QUADRATURE, HOHMANN):
        experiment, window, dataset = _rows(model_id, n=24, seed=5)
        names, output = list(window.names), feature_set(model_id).output
        truth = _simulator(experiment, names, dataset.source.fidelity, output)

        def flipped(rows: np.ndarray, _truth=truth) -> Prediction:
            return Prediction(mean=-_truth(rows).mean)

        checks = {check.name: check for check in check_constraints(feature_set(model_id).constraints, window,
                                                                  dataset.x_si, flipped, names)}
        wrong = sorted(name for name, check in checks.items() if check.violations)
        assert wrong, f"{model_id}: nothing noticed the sign flip"
        assert all(checks[name].probes > 0 for name in wrong)


def test_a_violation_is_counted_explained_only_when_the_model_itself_admitted_it():
    """A constant prediction with no uncertainty is wrong and says nothing; the same answer with a huge interval is
    wrong and unsure, and the report tells those two apart."""
    _, window, dataset = _rows(QUADRATURE, n=20, seed=3)
    names = list(window.names)
    bound = next(c for c in feature_set(QUADRATURE).constraints if c.name == "sine-amplitude-bound")
    gaps = np.array([abs(i["b"] - i["a"]) for i in _as_mappings(names, dataset.x_si)])
    over = 10.0 * gaps.max()

    def overstated(rows: np.ndarray, _over=over) -> Prediction:
        return Prediction(mean=np.full(len(np.atleast_2d(rows)), _over))

    def overstated_but_honest(rows: np.ndarray, _over=over) -> Prediction:
        return Prediction(mean=np.full(len(np.atleast_2d(rows)), _over),
                          std=np.full(len(np.atleast_2d(rows)), 1e4 * _over))

    honest = check_constraints((bound,), window, dataset.x_si, overstated_but_honest, names)[0]
    assert honest.probes == 20 and honest.violations == 20 and honest.explained == 20
    silent = check_constraints((bound,), window, dataset.x_si, overstated, names)[0]
    assert silent.violations == honest.violations and silent.explained == 0
    assert silent.worst_residual == pytest.approx(over - gaps.min(), abs=1e-9)


def test_a_monotonicity_probe_that_steps_down_is_scored_as_the_mirror_of_one_that_steps_up():
    """A correct model must not be flagged on the probes that move the constrained column downwards."""
    window = DesignWindow("test.ramp", ("t",), (0.0,), (10.0,), ("s",), (False,))
    constraint = MonotonicityConstraint(name="rises", statement="the output rises with t",
                                        provenance="a straight line with a positive slope", column="t", direction=1,
                                        delta_fraction=0.1)
    probes = constraint.probes(window, np.array([[9.4], [1.0]]))
    assert [probe.note for probe in probes] == ["row 0: t down", "row 1: t up"]
    assert [probe.direction_sign for probe in probes] == [-1, 1]
    # the physical answer is 3t, so the step down lowers it by 3.0 and the step up raises it by 3.0.
    assert constraint.residual(probes[0], 28.2, 25.2, window.names) == pytest.approx(0.0)
    assert constraint.residual(probes[1], 3.0, 6.0, window.names) == pytest.approx(0.0)
    assert constraint.residual(probes[0], 25.2, 28.2, window.names) == pytest.approx(3.0)
    assert constraint.residual(probes[1], 6.0, 3.0, window.names) == pytest.approx(3.0)


# ------------------------------------------------------------------ the paired comparison

@pytest.fixture(scope="module")
def study() -> "FeatureStudy":
    """A real paired study on the quadrature case: small enough for a test, complete enough to be the shape."""
    models = (surrogate("poly-ols", degree=2), surrogate("gp", restarts=1, length_scale=0.4, signal_std=2.0,
                                                        noise_std=1e-3))
    return feature_study(sci.case(QUADRATURE), models=models, n=24, folds=4, seeds=(0, 1))


def test_both_arms_are_the_same_rows_split_the_same_way(study):
    run = study.runs[0]
    assert study.seeds == (0, 1) and study.n == 24 and study.folds == 4
    assert [model.name.split("(")[0] for model in run.models] == ["poly-ols", "gp"]
    assert len(run.train_indices) == 18 and len(run.test_indices) == 6 and run.disjoint
    for model in run.models:
        assert model.train_indices == tuple(int(index) for index in run.train_indices)
        assert model.test_indices == tuple(int(index) for index in run.test_indices)
        assert model.disjoint and model.raw is not None and model.physics is not None
        assert model.raw.test.n == 6 == model.physics.test.n
        assert len(model.raw.fold_rmse) == len(model.physics.fold_rmse) == study.folds
        assert model.raw.pooled_rmse > 0.0
        assert [check.name for check in model.physics.constraint_checks] == \
               [check.name for check in model.raw.constraint_checks]


def test_the_fold_walk_reproduces_cross_validate_on_the_untransformed_arm():
    """The one place this package walks folds itself must not drift from the function it mirrors."""
    _, window, dataset = _rows(HEAT, n=20, seed=11)
    train, test = split_dataset(dataset, 0.25, seed=11)
    model = surrogate("poly-ols", degree=2)
    scored = _score_arm(_raw_arm(train), model, 4, 11, dataset.x_si, dataset.y,
                        np.asarray(train.indices, dtype=int), np.asarray(test.indices, dtype=int), window, None)
    reference = cross_validate(model, train, folds=4, seed=11)
    assert scored.fold_rmse == pytest.approx([fold.rmse for fold in reference.results], rel=1e-12)
    assert scored.fold_mae == pytest.approx([fold.mae for fold in reference.results], rel=1e-12)
    assert scored.pooled_rmse == pytest.approx(reference.pooled.rmse, rel=1e-12)
    assert scored.test == regression_metrics(dataset.y[list(test.indices)],
                                            model.fit(train).predict_si(dataset.x_si[list(test.indices)]).mean)


def test_every_difference_is_physics_minus_raw_and_the_verdict_needs_the_p_value_to_back_it():
    four = PairedSample.of("d", [1.0, 2.0, 3.0, 4.0])
    assert four.n == 4 and four.losses == 4 and four.wins == 0 and four.median == pytest.approx(2.5)
    assert four.verdict == "no difference at this sample size", "four points cannot carry a signed-rank test"
    better = PairedSample.of("d", -np.arange(1.0, 9.0))
    assert better.wins == 8 and better.losses == 0 and better.median < 0.0
    assert better.p_value is not None and better.p_value < 0.05 and better.verdict == "better"
    worse = PairedSample.of("d", np.arange(1.0, 9.0))
    assert worse.p_value == pytest.approx(better.p_value) and worse.verdict == "worse"
    ties = PairedSample.of("d", [0.0] * 8)
    assert ties.ties == 8 and ties.p_value is None and ties.verdict == "no difference at this sample size"
    assert PairedSample.of("d", [-1.0, 2.0]).p_value is None, "two points carry no signed-rank test"


def test_the_physics_arm_wins_paired_on_every_case_at_the_same_sample_size():
    """The acceptance's paired error comparison: one small design per case, both arms on those same rows."""
    models = (surrogate("poly-ols", degree=2), surrogate("poly-ridge", degree=3, ridge=0.01))
    for model_id in CASES:
        small = feature_study(sci.case(model_id), models=models, n=24, folds=4, seeds=(0, 1))
        aggregate = small.aggregate()
        fold, point = aggregate["fold_delta"], aggregate["pointwise_delta"]
        assert aggregate["models_compared"] == 4 and aggregate["models_worsened"] == 0
        assert fold["n"] == 2 * 4 * 2 and point["n"] == 2 * 18 * 2
        assert fold["median"] < 0.0 and point["median"] < 0.0, f"{model_id}: the features did not help"
        assert fold["p_value"] is not None and fold["p_value"] < 0.01, f"{model_id}: not distinguishable"
        assert aggregate["constraint_violations"]["raw"] >= aggregate["constraint_violations"]["physics"]
        assert aggregate["unexplained_violations"]["physics"] == 0


def test_the_study_document_is_self_describing_and_pinned_to_its_numbers(study):
    document = json.loads(study.json())
    assert document["format"] == "orbitopt-physics-feature-study-1.1"
    assert document["pairing"]["shared_sample"] is True and document["pairing"]["shared_folds"] is True
    assert document["physics"]["features"][0]["rationale"]
    assert document["physics"]["constraints"]
    assert document["aggregate"]["constraint_probes"]["raw"] == document["aggregate"]["constraint_probes"]["physics"]
    grouped = document["aggregate"]["fold_delta_grouped"]
    assert grouped["n_groups"] == 4 and grouped["n_observations"] == document["aggregate"]["fold_delta"]["n"]
    assert grouped["unit_of_independence"] == document["aggregate"]["unit_of_independence"]
    assert grouped["method"].startswith("two-sided grouped sign-flip")
    assert document["aggregate"]["pointwise_delta_grouped"]["n_groups"] == 4
    assert study.digest().startswith("sha256:")
    text = study.markdown()
    assert "exact_integral" in text and "converges-to-exact-integral" in text
    assert "physics − raw" in text and "Wilcoxon" in text and "unexplained" in text
    assert "unit of independence" in text and "sign-flip" in text


def test_a_pairing_that_cannot_be_made_is_refused_rather_than_fudged():
    with pytest.raises(PhysicsFeatureError):
        feature_study(sci.case(QUADRATURE), models=(), n=24)
    with pytest.raises(PhysicsFeatureError):
        feature_study(sci.case(QUADRATURE), n=24, folds=1)
    with pytest.raises(PhysicsFeatureError):
        feature_study(sci.case(QUADRATURE), n=24, folds=20, seeds=(0,))
    with pytest.raises(PhysicsFeatureError):
        feature_study(sci.case(QUADRATURE), n=24, seeds=())
    with pytest.raises(PhysicsFeatureError):
        feature_study(sci.case(QUADRATURE), n=24, test_fraction=0.0)
    with pytest.raises(UnknownFeatureSetError):
        feature_study(ExperimentCase(contract=replace(sci.case(HEAT).contract, model_id="test.unregistered"),
                                     evaluate=sci.case(HEAT).evaluate,
                                     compute_reference=sci.case(HEAT).compute_reference))


def test_a_model_that_cannot_be_fitted_is_recorded_on_both_arms_rather_than_dropped():
    """Failing in raw coordinates while succeeding in feature coordinates is itself a result worth reporting."""

    @register_surrogate
    class FeatureCoordinatesOnly:
        surrogate_name: ClassVar[str] = "test-physics-only"

        @property
        def label(self) -> str:
            return "test-physics-only"

        def fit(self, dataset):
            if dataset.window.names != feature_set(QUADRATURE).feature_names:
                raise SurrogateError("refuses anything but the physics coordinates")
            return _ConstantFit(float(np.mean(dataset.y)))

    try:
        small = feature_study(sci.case(QUADRATURE), models=(surrogate("poly-ols", degree=2), FeatureCoordinatesOnly()),
                              n=24, folds=4, seeds=(0,))
        row = next(model for model in small.runs[0].models if model.name == "test-physics-only")
        assert row.failure is not None and "physics coordinates" in row.failure
        assert row.raw is None and row.physics is None
        assert any("test-physics-only" in failure for failure in small.aggregate()["fit_failures"])
        assert small.aggregate()["models_compared"] == 1
    finally:
        SURROGATES.pop("test-physics-only", None)


class _ConstantFit:
    """A fitted model that answers one number, for the surrogate that refuses to fit at all."""

    def __init__(self, value: float):
        self._value = value

    def predict_si(self, rows: np.ndarray) -> Prediction:
        return Prediction(mean=np.full(len(np.atleast_2d(rows)), self._value))

    def hyperparameters(self) -> dict:
        return {}
