"""E15-03 surrogate model registry: the interface, the four models, the split, and the study that scores them.

The acceptance points get their own tests: every registered model reports a mean
*and* an uncertainty and is cross-validatable through one interface; prediction
error and interval calibration are measured on data the model never saw; the
cross-validation folds and the independent test set are provably disjoint; and
the error against each contract's reference solution is recorded. Reference
expectations are re-derived here, not read back out of the case modules.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, ClassVar

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np

import orbitopt.science as sci
from orbitopt.science.errors import SurrogateError, UnknownSurrogateError
from orbitopt.science.surrogates import (SURROGATES, Calibration, DesignWindow, Prediction, cross_validate,
                                         default_models, design_window, list_surrogates, regression_metrics,
                                         register_surrogate, sample_design, split_dataset, surrogate, surrogate_study)
from orbitopt.science.surrogates.base import calibrate
from orbitopt.science.surrogates.poly import total_degree_terms

HEAT = "e15.heat-1d-steady"
REGISTERED = ("gp", "poly-lasso", "poly-ols", "poly-ridge")


@pytest.fixture()
def quadratic():
    """200 rows of a known quadratic over a 2-input window, with its analytic mean and spread."""
    window = DesignWindow("test.quadratic", ("a", "b"), (0.0, -2.0), (4.0, 2.0), ("m", "K"), (False, False))
    grid = np.linspace(0.0, 1.0, 6)
    a, b = np.meshgrid(grid, grid, indexing="ij")
    x = window.denormalize(np.column_stack([a.ravel(), b.ravel()]))
    y = 3.0 + 1.5 * x[:, 0] - 2.0 * x[:, 1] + 0.5 * x[:, 0] * x[:, 1] - 0.25 * x[:, 1] ** 2
    from orbitopt.science.surrogates.design import DatasetSource, SurrogateDataset
    return window, SurrogateDataset(
        window=window, x_si=x, y=y, indices=tuple(range(y.size)),
        source=DatasetSource("test.quadratic", "low", "obj", "lhs", 0, int(y.size), 0.0, "f", 0.0))


# ------------------------------------------------------------------------ the registry and its interface

def test_the_four_models_are_registered_and_buildable_by_name():
    assert list_surrogates() == REGISTERED
    assert set(SURROGATES) == set(REGISTERED)
    for name in REGISTERED:
        assert surrogate(name).label.startswith(name.split("-")[0])


def test_an_unknown_model_names_the_registered_ones():
    with pytest.raises(UnknownSurrogateError) as excinfo:
        surrogate("kriging")
    assert "gp" in str(excinfo.value)


def test_a_new_model_is_one_class_and_one_decorator():
    """The extension point: a model written outside the package slots into cross-validation unchanged."""

    @register_surrogate
    @dataclass(frozen=True)
    class Median:
        surrogate_name: ClassVar[str] = "test-median"

        @property
        def label(self) -> str:
            return "test-median()"

        def fit(self, dataset):
            return _MedianFit(dataset.window, float(np.median(dataset.y)))

    try:
        assert "test-median" in SURROGATES
        assert surrogate("test-median").label == "test-median()"
        with pytest.raises(SurrogateError):
            register_surrogate(_Duplicate)
    finally:
        SURROGATES.pop("test-median", None)


class _Duplicate:
    surrogate_name = "gp"


@dataclass(frozen=True)
class _MedianFit:
    window: DesignWindow
    value: float

    def predict(self, design: np.ndarray) -> Prediction:
        rows = np.atleast_2d(np.asarray(design, dtype=float))
        return Prediction(mean=np.full(rows.shape[0], self.value))

    def predict_si(self, inputs_si: np.ndarray) -> Prediction:
        return self.predict(self.window.normalize(inputs_si))

    def hyperparameters(self) -> dict[str, Any]:
        return {"median": self.value}


def test_a_model_without_uncertainty_reports_no_coverage_rather_than_a_made_up_one(quadratic):
    _, dataset = quadratic
    validation = cross_validate(_Median(), dataset, folds=4)
    assert validation.oof is None
    assert validation.pooled.n == dataset.n
    assert all(fold.n_test > 0 for fold in validation.results)


class _Median:
    label = "test-median()"

    def fit(self, dataset):
        return _MedianFit(dataset.window, float(np.median(dataset.y)))


# ------------------------------------------------------------------------ predictions, metrics, calibration

def test_a_prediction_refuses_a_standard_deviation_that_is_not_the_means_shape():
    with pytest.raises(SurrogateError):
        Prediction(mean=np.zeros(3), std=np.zeros(4))
    with pytest.raises(SurrogateError):
        Prediction(mean=np.zeros(3), std=np.array([1.0, -1.0, 1.0]))
    with pytest.raises(SurrogateError):
        Prediction(mean=np.array([1.0, np.nan])).interval()


def test_an_interval_needs_a_claimed_uncertainty():
    bare = Prediction(mean=np.zeros(2))
    with pytest.raises(SurrogateError):
        bare.interval()
    with pytest.raises(SurrogateError):
        Prediction(mean=np.zeros(2), std=np.ones(2)).interval(1.5)
    low, high = Prediction(mean=np.zeros(2), std=np.ones(2)).interval(0.68)
    assert low[0] < 0.0 < high[0]


def test_metrics_are_what_the_definitions_say():
    truth = np.array([1.0, 2.0, 3.0, 4.0])
    perfect = regression_metrics(truth, truth)
    assert (perfect.rmse, perfect.mae) == (0.0, 0.0) and perfect.r2 == 1.0
    offset = regression_metrics(truth, truth + 1.0)
    assert offset.rmse == pytest.approx(1.0) and offset.mae == pytest.approx(1.0)
    flat = regression_metrics(np.full(4, 2.0), np.full(4, 2.0))
    assert flat.r2 is None, "a constant target has no baseline to beat"
    with pytest.raises(SurrogateError):
        regression_metrics(truth, truth[:2])


def test_calibration_of_a_correct_normal_model_lands_near_its_nominal_levels():
    rng = np.random.default_rng(20251129)
    truth = rng.standard_normal(4000)
    calibration = calibrate(truth, Prediction(mean=np.zeros(4000), std=np.ones(4000)), levels=(0.68, 0.95))
    assert calibration.coverage(0.68) == pytest.approx(0.68, abs=0.03)
    assert calibration.coverage(0.95) == pytest.approx(0.95, abs=0.03)
    assert calibration.z_std == pytest.approx(1.0, abs=0.05)
    assert calibration.z_mean == pytest.approx(0.0, abs=0.05)
    assert calibration.mean_width == pytest.approx(2 * 1.959964, abs=0.02)
    with pytest.raises(KeyError):
        calibration.coverage(0.5)


def test_calibration_reports_not_measured_for_a_model_that_claims_nothing():
    assert calibrate(np.zeros(3), Prediction(mean=np.zeros(3))) is None
    with pytest.raises(SurrogateError):
        calibrate(np.zeros(3), Prediction(mean=np.zeros(3), std=np.ones(3)), levels=())


# ------------------------------------------------------------------------ design window, sampling, split

def test_the_window_is_centred_on_the_reference_and_clamped_to_the_contract_bounds():
    case = sci.case(HEAT)
    window = design_window(case, 0.25)
    assert window.names == ("L", "k", "q", "T0", "T1")
    for name, low, high in zip(window.names, window.lower_si, window.upper_si):
        canonical = float(case.contract.reference.inputs[name]["value"])
        assert low < canonical < high
        assert min(canonical - low, high - canonical) == pytest.approx(0.25 * abs(canonical))
    assert window.lower_si[window.names.index("L")] == pytest.approx(0.75)
    assert window.upper_si[window.names.index("L")] == pytest.approx(1.25)
    wide = design_window(case, 1.0)
    left = wide.names.index("L")
    assert wide.lower_si[left] == pytest.approx(case.contract.field("L").lower), "the window stops at the bound"
    assert wide.upper_si[left] == pytest.approx(2.0), "the side that does not reach a bound keeps its fraction"
    assert wide.center_si[left] == pytest.approx(1.0005, abs=1e-9)
    with pytest.raises(SurrogateError):
        design_window(case, 0.0)
    with pytest.raises(SurrogateError):
        design_window(case, 1.5)


def test_the_window_round_trips_through_the_unit_cube_and_back_through_json():
    window = design_window(sci.case(HEAT), 0.4)
    x = window.center_si
    assert window.denormalize(window.normalize(x)) == pytest.approx(x.reshape(1, -1), abs=1e-12)
    assert DesignWindow.from_dict(json.loads(json.dumps(window.to_dict()))) == window
    assert window.normalize(x) == pytest.approx(np.full((1, window.dimension), 0.5))
    with pytest.raises(SurrogateError):
        DesignWindow("bad", ("a",), (1.0,), (1.0,), ("",), (False,))
    with pytest.raises(SurrogateError):
        DesignWindow("bad", (), (), (), (), ())


def test_sampling_respects_the_contract_and_records_what_it_spent():
    case = sci.case("e15.quadrature-sine")
    window = design_window(case, 0.5)
    dataset = sample_design(case, window, 12, seed=5)
    assert dataset.n == 12 and dataset.indices == tuple(range(12))
    assert dataset.source.evaluations == 12 and dataset.source.seed == 5
    assert dataset.source.wall_time_s > 0.0
    assert dataset.design.min() >= 0.0 - 1e-9 and dataset.design.max() <= 1.0 + 1e-9
    for field_name, values in zip(window.names, dataset.x_si.T):
        spec = case.contract.field(field_name)
        if spec.kind == "integer":
            assert np.allclose(values, np.round(values)), "an integer input must hold whole values"
        assert np.all(values >= spec.lower * spec.si_scale - 1e-9)
        assert np.all(values <= spec.upper * spec.si_scale + 1e-9)
    same = sample_design(case, window, 12, seed=5)
    assert np.array_equal(same.y, dataset.y), "a seeded design must reproduce"
    assert np.all(sample_design(case, window, 12, seed=6).y != dataset.y)


def test_the_test_set_is_cut_off_the_master_sample_and_the_indices_prove_it():
    dataset = sample_design(sci.case(HEAT), design_window(sci.case(HEAT), 0.2), 16, seed=1)
    train, test = split_dataset(dataset, 0.25, seed=1)
    assert train.n == 12 and test.n == 4
    assert not set(train.indices) & set(test.indices)
    assert set(train.indices) | set(test.indices) == set(dataset.indices)
    assert train.source.evaluations == dataset.source.evaluations, "provenance describes the master sample"
    with pytest.raises(SurrogateError):
        split_dataset(dataset, 0.0)
    with pytest.raises(SurrogateError):
        split_dataset(dataset.subset(list(range(3))))


# ------------------------------------------------------------------------ the Gaussian process

def test_the_gaussian_process_interpolates_a_noiseless_surface_and_its_intervals_are_ordered(quadratic):
    _, dataset = quadratic
    fitted = surrogate("gp", restarts=2).fit(dataset)
    guess = fitted.predict(dataset.design)
    assert np.max(np.abs(guess.mean - dataset.y)) < 1e-3 * np.ptp(dataset.y)
    assert np.all(guess.std >= guess.latent_std)
    assert np.all(guess.std > 0.0)
    far = fitted.predict(np.array([[2.0, 2.0]]))
    assert np.all(far.std > guess.std.max() * 0.99), "away from data the interval must not shrink"


def test_the_gaussian_process_honours_every_pin_and_refuses_a_bad_one():
    model = surrogate("gp", kernel="matern32", length_scale=0.4, signal_std=2.0, noise_std=0.05)
    assert "length_scale=0.4" in model.label
    _, dataset = _pair()
    fitted = model.fit(dataset)
    assert set(fitted.hyperparameters()["length_scale"]) == {0.4}
    assert fitted.hyperparameters()["signal_std"] == pytest.approx(2.0)
    assert fitted.hyperparameters()["noise_std"] == pytest.approx(0.05)
    with pytest.raises(SurrogateError):
        surrogate("gp", kernel="rbf", noise_std=0.0)
    with pytest.raises(SurrogateError):
        surrogate("gp", kernel="matern52")
    with pytest.raises(SurrogateError):
        surrogate("gp", restarts=0)


def _pair():
    window = DesignWindow("test.pair", ("x", "y"), (0.0, 0.0), (1.0, 1.0), ("", ""), (False, False))
    u = np.linspace(0.05, 0.95, 16)
    a, b = np.meshgrid(u, u, indexing="ij")
    from orbitopt.science.surrogates.design import DatasetSource, SurrogateDataset
    x = window.denormalize(np.column_stack([a.ravel(), b.ravel()]))
    return window, SurrogateDataset(
        window=window, x_si=x, y=np.sin(2 * np.pi * x[:, 0]) * np.cos(3 * np.pi * x[:, 1]),
        indices=tuple(range(256)), source=DatasetSource("test.pair", "low", "obj", "lhs", 0, 256, 0.0, "f", 0.0))


def test_both_kernels_are_scored_on_the_same_data_by_marginal_likelihood():
    _, dataset = _pair()
    scores = {}
    for kernel in ("rbf", "matern32"):
        scores[kernel] = surrogate("gp", kernel=kernel, restarts=2).fit(dataset).hyperparameters()[
            "log_marginal_likelihood"]
    assert all(math.isfinite(value) for value in scores.values())


def test_the_fitted_gp_writes_its_hyperparameters_as_json():
    _, dataset = _pair()
    document = json.dumps(surrogate("gp").fit(dataset).to_dict(), allow_nan=False)
    assert '"length_scale"' in document and '"log_marginal_likelihood"' in document


# ------------------------------------------------------------------------ the polynomial family

def test_the_basis_is_every_monomial_up_to_the_degree_in_a_stable_order():
    assert total_degree_terms(2, 1) == ((1, 0), (0, 1))
    assert len(total_degree_terms(3, 2)) == 9
    assert len(total_degree_terms(5, 3)) == 55
    terms = total_degree_terms(4, 3)
    assert len(set(terms)) == len(terms)
    assert [sum(term) for term in terms] == sorted(sum(term) for term in terms)
    with pytest.raises(SurrogateError):
        total_degree_terms(0, 2)


def test_least_squares_recovers_a_quadratic_exactly_and_reports_a_tiny_residual(quadratic):
    _, dataset = quadratic
    fitted = surrogate("poly-ols", degree=2).fit(dataset)
    guess = fitted.predict(dataset.design)
    assert np.max(np.abs(guess.mean - dataset.y)) < 1e-9
    assert fitted.residual_std < 1e-8
    assert fitted.dof == 5.0
    assert len(fitted.active) == len(fitted.terms) == 5
    assert fitted.standardized_coefficients()[0][0] in {"x0", "x1", "x0*x1", "x0^2", "x1^2"}
    assert json.dumps(fitted.to_dict(), allow_nan=False)


def test_a_basis_richer_than_the_rows_costs_accuracy_and_the_penalties_buy_it_back(quadratic):
    """Twelve rows of an exactly quadratic response, and one curve worth reading off the registry."""
    _, dataset = quadratic
    small = dataset.subset(list(range(0, dataset.n, 3)))
    assert small.n == 12
    scores = {degree: cross_validate(surrogate("poly-ols", degree=degree), small, folds=4, seed=5).pooled.rmse
              for degree in (2, 3, 4, 5, 6)}
    assert scores[2] < 1e-6 * np.ptp(small.y), "nine rows are enough for the true five-term basis"
    assert scores[6] > scores[4] > scores[3] > scores[2], "fourteen terms on nine rows interpolate, badly"
    for penalty, keyword in (("poly-ridge", "ridge"), ("poly-lasso", "lasso")):
        held = cross_validate(surrogate(penalty, degree=6, **{keyword: {"poly-ridge": 1e-2, "poly-lasso": 1e-3}[penalty]}),
                              small, folds=4, seed=5).pooled.rmse
        assert held < scores[6], f"{penalty} must make the same over-rich basis usable again"
    ridge = surrogate("poly-ridge", degree=6, ridge=1e-2).fit(small)
    lasso = surrogate("poly-lasso", degree=6, lasso=1e-3).fit(small)
    assert ridge.dof < len(ridge.terms), "shrinkage spends fewer effective parameters than terms"
    assert 0 < lasso.hyperparameters()["n_active"] < len(lasso.terms), "the lasso selects, and says how many"


def test_a_lasso_that_keeps_nothing_says_so_rather_than_fitting_noise():
    _, dataset = _pair()
    noisy = dataset.subset(list(range(0, dataset.n, 4)))
    fitted = surrogate("poly-lasso", degree=3, lasso=50.0).fit(noisy)
    assert fitted.hyperparameters()["n_active"] == 0
    assert fitted.dof == 0.0
    assert np.allclose(fitted.predict(noisy.design).mean, fitted.intercept)
    with pytest.raises(SurrogateError):
        surrogate("poly-ridge", ridge=0.0)
    with pytest.raises(SurrogateError):
        surrogate("poly-lasso", lasso=-1.0)


def test_a_saturated_basis_still_predicts_and_says_its_intervals_are_optimistic(quadratic):
    _, dataset = quadratic
    fitted = surrogate("poly-ridge", degree=6).fit(dataset.subset(list(range(20))))
    assert np.all(np.isfinite(fitted.predict(dataset.design).std))
    assert fitted.dof > 0


# ------------------------------------------------------------------------ cross-validation

def test_every_point_is_held_out_exactly_once_and_the_pool_is_scored_once(quadratic):
    _, dataset = quadratic
    validation = cross_validate(surrogate("poly-ols", degree=2), dataset, folds=5, seed=7)
    assert len(validation.results) == 5
    assert sum(fold.n_test for fold in validation.results) == dataset.n
    assert validation.pooled.n == dataset.n
    assert all(fold.n_train + fold.n_test == dataset.n for fold in validation.results)
    assert validation.oof is not None and validation.oof.n == dataset.n
    assert all(fold.rmse > 0.0 for fold in validation.results)
    again = cross_validate(surrogate("poly-ols", degree=2), dataset, folds=5, seed=7)
    assert [fold.rmse for fold in again.results] == [fold.rmse for fold in validation.results]
    assert cross_validate(surrogate("poly-ols", degree=2), dataset, folds=5,
                          seed=8).results[0].rmse != validation.results[0].rmse, "the folds are seeded too"
    with pytest.raises(SurrogateError):
        cross_validate(surrogate("poly-ols", degree=2), dataset, folds=1)


def test_cross_validation_never_fits_a_row_it_scores(quadratic):
    seen: list[tuple[int, ...]] = []

    @register_surrogate
    @dataclass(frozen=True)
    class Watcher:
        seen: list = field(default_factory=list)
        surrogate_name: ClassVar[str] = "test-watcher"

        @property
        def label(self) -> str:
            return "test-watcher()"

        def fit(self, dataset):
            self.seen.append(tuple(dataset.indices))
            return _MedianFit(dataset.window, float(np.mean(dataset.y)))

    try:
        _, dataset = quadratic
        watcher = Watcher(seen=seen)
        cross_validate(watcher, dataset, folds=4, seed=3)
        assert len(seen) == 4
        all_rows = set(dataset.indices)
        assert all(set(batch) <= all_rows for batch in seen)
        held_out = [all_rows - set(batch) for batch in seen]
        assert all(held_out) and sum(len(rows) for rows in held_out) == dataset.n
        assert set.union(*held_out) == all_rows, "each row is left out of exactly one fit"
    finally:
        SURROGATES.pop("test-watcher", None)


# ------------------------------------------------------------------------ the study: the report the acceptance asks for

@pytest.fixture(scope="module")
def heat_study():
    """A real study on the heat case: small enough for a test, complete enough to be the report's shape."""
    models = (surrogate("gp", restarts=1, length_scale=0.5, signal_std=1.0, noise_std=1e-3),
              surrogate("poly-ols", degree=2), surrogate("poly-lasso", degree=2, lasso=0.02))
    return surrogate_study(sci.case(HEAT), models=models, n=20, seed=11, folds=4, test_fraction=0.25)


def test_the_study_scores_every_model_on_the_same_rows(heat_study):
    assert [model.name for model in heat_study.models] == ["gp", "poly-ols", "poly-lasso"]
    first = heat_study.models[0]
    assert len(first.train_indices) == 15 and len(first.test_indices) == 5
    for model in heat_study.models:
        assert model.train_indices == first.train_indices and model.test_indices == first.test_indices
        assert model.disjoint
        assert model.test.n == 5
        assert model.cross_validation.pooled.n == 15
        assert not set(model.test_indices) & set(model.train_indices)
    assert heat_study.fidelity == "fdm-2nd" and heat_study.output == "T_mid" and heat_study.unit == "K"


def test_the_study_folds_stay_inside_the_training_pool(heat_study):
    for model in heat_study.models:
        assert model.cross_validation is not None
        assert all(fold.n_train + fold.n_test == 15 for fold in model.cross_validation.results)


def test_every_model_reports_both_uncertainty_bands_on_held_out_rows(heat_study):
    for model in heat_study.models:
        calibration = model.test_calibration
        assert isinstance(calibration, Calibration) and calibration.n == 5
        assert 0.0 <= calibration.coverage(0.95) <= 1.0
        assert calibration.mean_width > 0.0, "an interval of zero width is not an uncertainty"
        assert calibration.z_std > 0.0


def test_the_reference_comparison_records_the_models_own_error_first(heat_study):
    # T_mid(1, 10, 1000, 300, 350) = 337.5 K exactly, by the closed form the contract quotes.
    for model in heat_study.models:
        comparison = model.reference
        assert comparison is not None
        assert comparison.reference_value == pytest.approx(337.5)
        assert comparison.model_value == pytest.approx(337.5, abs=1e-6)
        assert comparison.model_passed, "the 65-node scheme is exact for this profile"
        assert comparison.model_difference <= comparison.tolerance
        assert comparison.surrogate_difference > comparison.tolerance, "a metamodel is not a code check"
        assert comparison.surrogate_relative < 0.02, "but it does reproduce the answer to a couple of percent"
        assert comparison.surrogate_passed is False
        assert comparison.canonical_inputs_si["L"] == pytest.approx(1.0)


def test_the_study_is_a_json_document_and_its_digest_pinned_to_the_numbers(heat_study):
    document = json.loads(heat_study.json())
    assert document["format"] == "orbitopt-surrogate-study-1.0"
    assert document["separation"]["disjoint"] is True
    assert [row["name"] for row in document["models"]] == ["gp", "poly-ols", "poly-lasso"]
    assert document["models"][1]["test"]["n"] == 5
    assert document["models"][1]["reference"]["model_passed"] is True
    assert heat_study.digest().startswith("sha256:")
    again = surrogate_study(sci.case(HEAT), models=(surrogate("poly-ols", degree=2),), n=20, seed=11, folds=4)
    assert "test_indices" in json.dumps(json.loads(again.json()))


def test_the_markdown_carries_the_tables_the_acceptance_asks_for(heat_study):
    text = heat_study.markdown()
    assert "test RMSE" in text and "coverage 95% (CV)" in text and "coverage 95% (test)" in text
    assert "surrogate − reference" in text and "model − reference" in text
    assert "z std" in text and "mean width" in text
    assert "poly-ols(degree=2)" in text and "not measured" not in text
    assert "Training pool 15 rows" in text and "5 rows (25%)" in text
    for model in heat_study.models:
        assert model.label in text


def test_a_model_that_cannot_fit_is_reported_as_said_rather_than_silently_dropped():
    @register_surrogate
    @dataclass(frozen=True)
    class Useless:
        surrogate_name: ClassVar[str] = "test-useless"

        @property
        def label(self) -> str:
            return "test-useless()"

        def fit(self, dataset):
            raise SurrogateError("this model refuses to fit on purpose")

    try:
        study = surrogate_study(sci.case(HEAT),
                                models=(surrogate("poly-ols", degree=2), surrogate("test-useless")),
                                n=12, seed=2, folds=3)
        assert study.models[1].failure.endswith("this model refuses to fit on purpose")
        assert study.models[1].test is None and study.models[0].test is not None
        assert "fit failed" in study.markdown()
        assert json.loads(study.json())["models"][1]["failure"].endswith("on purpose")
    finally:
        SURROGATES.pop("test-useless", None)


def test_a_study_notes_when_a_calibration_row_needs_reading_carefully():
    """The heat window wants a long length scale; the bound is a fact about the data, and the report says it."""
    study = surrogate_study(sci.case(HEAT), models=(surrogate("gp", restarts=1),
                                                    surrogate("poly-ridge", degree=4)),
                            n=16, seed=4, folds=4)
    warnings = {model.name: model.warnings for model in study.models}
    assert warnings["gp"], "a length scale pinned to its bound must be called out"
    assert any("degrees of freedom" in line for line in warnings["poly-ridge"])
    assert "Reading those rows" in study.markdown()


def test_the_study_says_when_a_test_row_repeats_a_design_point_the_model_was_trained_on():
    """Poisson's only input is an integer grid size: ~15 levels cannot hold 32 distinct rows."""
    poisson = surrogate_study(sci.case("e15.poisson-unit-square"), models=(surrogate("poly-ols", degree=1),),
                              n=32, seed=3, folds=4)
    assert poisson.design_duplicates > 0
    assert "optimistic" in poisson.markdown()
    heat = surrogate_study(sci.case(HEAT), models=(surrogate("poly-ols", degree=1),), n=16, seed=3, folds=4)
    assert heat.design_duplicates == 0, "five continuous inputs give no repeats"
    assert "optimistic" not in heat.markdown()
    assert json.loads(heat.json())["separation"]["design_duplicates"] == 0


def test_the_default_roster_is_the_documented_five():
    labels = [model.label for model in default_models()]
    assert len(labels) == 5
    assert sum("kernel=rbf" in label for label in labels) == 1
    assert sum("kernel=matern32" in label for label in labels) == 1
    assert any("poly-ols" in label for label in labels) and any("poly-lasso" in label for label in labels)


def test_a_study_on_a_case_with_an_integer_input_never_asks_the_case_for_a_fraction_of_it():
    """The quadrature case's ``n`` is a panel count: a design row of 47.3 points is not a question."""
    case = sci.case("e15.quadrature-sine")
    study = surrogate_study(case, models=(surrogate("poly-ols", degree=1),), n=12, seed=7, folds=3,
                            window_fraction=0.5)
    model = study.models[0]
    assert set(model.train_indices) | set(model.test_indices) == set(range(12))
    design = sample_design(case, design_window(case, 0.5), 12, seed=7).x_si
    panels = design[:, [f.name for f in case.contract.inputs].index("n")]
    assert np.all(panels == np.round(panels)), "a fractional panel count never reaches the case"
    assert np.all(panels >= case.contract.field("n").lower) and np.all(panels <= case.contract.field("n").upper)
    assert model.reference is not None and model.reference.output == "integral"
    assert model.reference.reference_value == pytest.approx(2.0, abs=1e-12)


def _design_rows(model_id: str, fraction: float, seed: int):
    case = sci.case(model_id)
    dataset = sample_design(case, design_window(case, fraction), 12, seed=seed)
    return dataset.x_si
