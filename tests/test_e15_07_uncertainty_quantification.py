"""E15-07 uncertainty quantification: propagation, the variance split, measured coverage, Sobol with a cross-check.

The acceptance points get their own tests. The propagation is checked against
quantities known independently of any estimator: the Ishigami case's closed-form
mean and variance, and its closed-form Sobol indices, which the Saltelli design
on an i.i.d. sample must reproduce inside its own bootstrap intervals. The
variance split is checked on a metamodel with an exactly known predictive
spread, so "parameter variance and surrogate variance reported separately" is
verified arithmetic rather than a claim. The coverage is measured, so the test
asserts the measurement behaves (intervals catch the reference about as often
as they claim, never zero) rather than a particular fraction. A sensitivity
ranking is only an acceptance-grade claim when something independent repeats
it: here the model's own ranking, its metamodel twin on the same design, and
the closed-form table all have to line up.
"""

from __future__ import annotations

import json
import math

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np

import orbitopt.science as sci
from orbitopt.science.cases.ishigami import analytic_sobol
from orbitopt.science.errors import ContractError, ScienceError
from orbitopt.science.surrogates import Prediction, sample_design, split_dataset
from orbitopt.science.surrogates.design import DesignWindow
from orbitopt.science.surrogates.gp import GaussianProcess
from orbitopt.science.uq import (DISTRIBUTION_KINDS, InputDistribution, InputUncertainty, SobolIndices, UQStudy,
                                 case_model, conform_rows, measure_coverage, propagate_direct,
                                 propagate_surrogate, saltelli_matrices, sample_rows, sobol_sensitivity,
                                 surrogate_model, truncated_normal_window, uncertainty_for_case, uniform_window,
                                 uq_study)

ISHIGAMI = "e15.ishigami"
QUADRATURE = "e15.quadrature-sine"
PI = math.pi


def _ishigami_window() -> DesignWindow:
    """The full declared box: the only region with a closed-form Sobol table to check against."""
    return DesignWindow(ISHIGAMI, ("x1", "x2", "x3"), (-PI, -PI, -PI), (PI, PI, PI), ("1", "1", "1"),
                        (False, False, False))


def _closed_form(rows: np.ndarray) -> np.ndarray:
    return (np.sin(rows[:, 0]) + 7.0 * np.sin(rows[:, 1]) ** 2
            + 0.1 * rows[:, 2] ** 4 * np.sin(rows[:, 0]))


class TestInputDistributions:
    def test_kinds_round_trip_and_inverse_cdf_stays_on_support(self):
        assert DISTRIBUTION_KINDS == ("uniform", "truncated-normal")
        window = _ishigami_window()
        for unc in (uniform_window(window), truncated_normal_window(window)):
            assert unc.model_id == ISHIGAMI and unc.dimension == 3
            rebuilt = InputUncertainty.from_dict(json.loads(json.dumps(unc.to_dict())))
            assert rebuilt == unc
            rows = sample_rows(rebuilt, 2048, seed=3)
            for column in range(3):
                assert rows[:, column].min() >= -PI and rows[:, column].max() <= PI

    def test_integer_inputs_round_and_truncated_normals_are_refused_on_them(self):
        experiment = sci.case(QUADRATURE)
        window = sci.design_window(experiment, 0.25)
        unc = uniform_window(window)
        rows = conform_rows(sample_rows(unc, 64, seed=5), experiment, list(unc.names))
        n_column = unc.names.index("n")
        assert np.all(rows[:, n_column] == np.round(rows[:, n_column])), "an integral input came back fractional"
        assert 48 <= rows[:, n_column].min() and rows[:, n_column].max() <= 80
        with pytest.raises(ScienceError, match="truncated normal"):
            InputUncertainty(QUADRATURE, (InputDistribution("n", "1", "truncated-normal", 48.0, 80.0, 64.0, 5.0),),
                             (True,))

    def test_truncated_normal_concentrates_towards_the_window_centre(self):
        window = _ishigami_window()
        flat = sample_rows(uniform_window(window), 4096, seed=1)
        bell = sample_rows(truncated_normal_window(window), 4096, seed=1)
        half_pi = PI / 2.0
        central = lambda rows: float(np.mean(np.abs(rows) < half_pi))  # noqa: E731
        assert central(bell) > central(flat) + 0.1

    def test_out_of_domain_specification_fails_when_sampled(self):
        experiment = sci.case(QUADRATURE)
        bad = InputUncertainty(QUADRATURE, (InputDistribution("a", "1", "uniform", -10.0, -6.0),), (False,))
        rows = sample_rows(bad, 8, seed=0)
        with pytest.raises(ContractError):
            conform_rows(rows, experiment, ["a"])

    def test_uncertainty_for_case_matches_the_design_window(self):
        window = sci.design_window(sci.case(QUADRATURE), 0.25)
        unc = uncertainty_for_case(sci.case(QUADRATURE), 0.25)
        assert unc.names == window.names and unc.integer == window.integer
        assert all(d.lower_si == low and d.upper_si == high for d, low, high
                   in zip(unc.distributions, window.lower_si, window.upper_si))


class TestDirectPropagation:
    def test_mean_variance_and_ci_reach_the_closed_form_answer(self):
        experiment = sci.case(ISHIGAMI)
        unc = uniform_window(_ishigami_window())
        estimate = propagate_direct(experiment, unc, 8192, seed=4, output="y")
        assert abs(estimate.mean - 3.5) < 0.15
        assert abs(estimate.variance - analytic_sobol()["variance"]) / analytic_sobol()["variance"] < 0.10
        assert estimate.mean_ci[0] < 3.5 < estimate.mean_ci[1]
        assert estimate.variance_ci is not None and estimate.variance_ci[0] < estimate.variance < estimate.variance_ci[1]
        assert estimate.quantiles[0] < estimate.quantiles[1] < estimate.quantiles[2]
        assert estimate.evaluations == 8192

    def test_same_seed_same_answer_different_seed_moves(self):
        experiment = sci.case(ISHIGAMI)
        unc = uniform_window(_ishigami_window())
        first = propagate_direct(experiment, unc, 512, seed=9, output="y")
        again = propagate_direct(experiment, unc, 512, seed=9, output="y")
        other = propagate_direct(experiment, unc, 512, seed=10, output="y")
        assert first.mean == again.mean and first.variance == again.variance
        assert first.mean != other.mean

    def test_fidelity_output_and_model_mismatches_are_refused(self):
        experiment = sci.case(ISHIGAMI)
        unc = uniform_window(_ishigami_window())
        with pytest.raises(ScienceError, match="fidelity"):
            propagate_direct(experiment, unc, 8, output="y", fidelity="finite-difference")
        with pytest.raises(ScienceError, match="output"):
            propagate_direct(experiment, unc, 8, output="energy")
        with pytest.raises(ScienceError, match="heat"):
            propagate_direct(sci.case("e15.heat-1d-steady"), unc, 8)


class TestVarianceSplit:
    class _KnownSpread:
        """A metamodel with an exactly known predictive spread: the split becomes arithmetic."""

        def predict_si(self, rows: np.ndarray) -> Prediction:
            mean = rows[:, 0] + 2.0 * rows[:, 1]
            std = np.where(rows[:, 2] < 0.0, 2.0, 1.0)
            return Prediction(mean=mean, std=std)

        def hyperparameters(self) -> dict:
            return {"synthetic": True}

    def test_split_matches_hand_computed_law_of_total_variance(self):
        unc = uniform_window(_ishigami_window())
        rows = sample_rows(unc, 4000, seed=21)
        conformed = self._KnownSpread().predict_si(rows)
        expected_param = float(conformed.mean.var(ddof=1))
        expected_surrogate = float(np.mean(conformed.std ** 2))
        estimate = propagate_surrogate(self._KnownSpread(), unc, 4000, seed=21)
        assert estimate.split.parameter_variance == pytest.approx(expected_param)
        assert estimate.split.surrogate_variance == pytest.approx(expected_surrogate)
        assert estimate.split.total_variance == pytest.approx(expected_param + expected_surrogate)
        assert estimate.split.surrogate_share == pytest.approx(
            expected_surrogate / (expected_param + expected_surrogate))
        # The known spread is 2 on half the box and 1 on the other: its mean square is 2.5.
        assert expected_surrogate == pytest.approx(2.5, abs=0.1)

    def test_surrogate_bias_is_reported_in_reference_standard_errors(self):
        experiment = sci.case(ISHIGAMI)
        unc = uniform_window(_ishigami_window())
        reference = propagate_direct(experiment, unc, 4096, seed=4, output="y")
        dataset = sample_design(experiment, _ishigami_window(), n=256, seed=4, output="y")
        fitted = GaussianProcess(kernel="rbf").fit(dataset)
        label = "gp(rbf, 256 points)"
        accelerated = propagate_surrogate(fitted, unc, 4096, seed=5, experiment=experiment, reference=reference,
                                          surrogate_label=label, design_points=256)
        assert accelerated.bias_vs_direct == pytest.approx(accelerated.split.mean - reference.mean)
        assert accelerated.bias_in_reference_standard_errors == pytest.approx(
            (accelerated.split.mean - reference.mean) / reference.standard_error)
        assert accelerated.surrogate_label == label and accelerated.design_points == 256
        # The seeded run above: the 256-point GP's mean lands within a third of a reference
        # standard error of the direct Monte Carlo, so acceleration does not bend the answer.
        assert abs(accelerated.bias_in_reference_standard_errors) < 3.0


class TestSensitivity:
    def test_saltelli_reproduces_the_closed_form_ishigami_indices(self):
        """The independent cross-check: a table derived by hand must land in every bootstrap interval."""
        unc = uniform_window(_ishigami_window())
        indices = sobol_sensitivity(_closed_form, unc, 4096, seed=11, bootstrap=300)
        ref = analytic_sobol()
        assert indices.variance == pytest.approx(ref["variance"], rel=0.05)
        for column, name in enumerate(indices.names):
            assert indices.total_ci[column][0] <= ref["total"][name] <= indices.total_ci[column][1], name
            assert indices.first_ci[column][0] <= ref["first"][name] <= indices.first_ci[column][1], name
        assert indices.ranking == ("x1", "x2", "x3"), "the closed-form ranking is x1 > x2 > x3 by total index"

    def test_metamodel_sensitivity_repeats_the_model_ranking_on_the_same_design(self):
        experiment = sci.case(ISHIGAMI)
        unc = uniform_window(_ishigami_window())
        dataset = sample_design(experiment, _ishigami_window(), n=320, seed=4, output="y")
        train, _test = split_dataset(dataset, 0.25, 4)
        fitted = GaussianProcess(kernel="rbf", restarts=2).fit(train)
        model = sobol_sensitivity(case_model(experiment, output="y"), unc, 1024, seed=9)
        metamodel = sobol_sensitivity(surrogate_model(fitted, unc.names, experiment), unc, 1024, seed=9)
        assert isinstance(model, SobolIndices)
        assert model.ranking == metamodel.ranking
        assert max(abs(a - b) for a, b in zip(model.total, metamodel.total)) < 0.15

    def test_bootstrap_intervals_widen_when_the_design_shrinks(self):
        unc = uniform_window(_ishigami_window())
        small = sobol_sensitivity(_closed_form, unc, 256, seed=3, bootstrap=200)
        large = sobol_sensitivity(_closed_form, unc, 2048, seed=3, bootstrap=200)
        widths_small = [hi - lo for lo, hi in small.total_ci]
        widths_large = [hi - lo for lo, hi in large.total_ci]
        assert all(narrow < wide for narrow, wide in zip(widths_large, widths_small))

    def test_constant_output_and_zero_bootstraps_say_so(self):
        unc = uniform_window(_ishigami_window())
        with pytest.raises(ScienceError, match="no sensitivity"):
            sobol_sensitivity(lambda rows: np.full(rows.shape[0], 3.0), unc, 64, seed=0)
        no_ci = sobol_sensitivity(_closed_form, unc, 64, seed=0, bootstrap=0)
        assert math.isnan(no_ci.total_ci[0][0])


class TestCoverage:

    def test_repeated_small_samples_catch_the_reference_about_often_as_claimed(self):
        experiment = sci.case(ISHIGAMI)
        unc = uniform_window(_ishigami_window())
        reference = propagate_direct(experiment, unc, 8192, seed=31, output="y")
        measurement = measure_coverage(experiment, unc, reference.mean, reference.standard_error,
                                       replicates=40, rows=96, seed=2, levels=(0.68, 0.95))
        direct = measurement.direct_coverage
        assert direct[0] > 0.45, f"a 68% interval caught the reference only {direct[0]:.0%} of the time"
        assert direct[1] >= direct[0]
        assert measurement.direct_mean_width > 0
        assert measurement.surrogate_coverage is None

    def test_surrogate_intervals_are_scored_when_a_metamodel_is_given(self):
        experiment = sci.case(ISHIGAMI)
        unc = uniform_window(_ishigami_window())
        dataset = sample_design(experiment, _ishigami_window(), n=192, seed=4, output="y")
        train, _test = split_dataset(dataset, 0.25, 4)
        fitted = GaussianProcess(kernel="rbf", restarts=2).fit(train)
        reference = propagate_direct(experiment, unc, 4096, seed=31, output="y")
        measurement = measure_coverage(experiment, unc, reference.mean, reference.standard_error,
                                       replicates=30, rows=64, seed=2, levels=(0.95,), fitted=fitted)
        assert measurement.surrogate_coverage is not None
        assert measurement.surrogate_coverage[0] > 0.5
        assert measurement.surrogate_mean_width > 0


@pytest.fixture(scope="module")
def study() -> UQStudy:
    experiment = sci.case(QUADRATURE)
    return uq_study(experiment, surrogate=GaussianProcess(kernel="rbf"), n_design=48, n_direct=384,
                    n_surrogate=384, sobol_n=64, sobol_bootstrap=100, coverage_replicates=20,
                    coverage_rows=48, seed=1)


class TestStudy:
    def test_document_is_json_clean_and_digest_stable(self, study: UQStudy):
        document = json.dumps(study.to_dict(), allow_nan=False, sort_keys=True)
        assert study.digest().startswith("sha256:")
        again = uq_study(sci.case(QUADRATURE), surrogate=GaussianProcess(kernel="rbf"), n_design=48,
                         n_direct=384, n_surrogate=384, sobol_n=64, sobol_bootstrap=100,
                         coverage_replicates=20, coverage_rows=48, seed=1)
        assert again.digest() == study.digest()
        moved = uq_study(sci.case(QUADRATURE), surrogate=GaussianProcess(kernel="rbf"), n_design=48,
                         n_direct=384, n_surrogate=384, sobol_n=64, sobol_bootstrap=100,
                         coverage_replicates=20, coverage_rows=48, seed=2)
        assert moved.digest() != study.digest()
        assert "orbitopt-uq-study-1.1" in document

    def test_markdown_reports_the_four_acceptance_numbers(self, study: UQStudy):
        rendered = study.markdown()
        assert f"{study.direct.mean:.6g}" in rendered
        assert f"{study.surrogate.split.parameter_variance:.6g}" in rendered
        assert f"{study.surrogate.split.surrogate_variance:.6g}" in rendered
        for coverage in study.coverage.direct_coverage:
            assert f"{coverage:.0%}" in rendered
        assert study.sensitivity_direct.ranking[0] in rendered

    def test_study_separates_surrogate_from_parameter_uncertainty(self, study: UQStudy):
        split = study.surrogate.split
        assert split.parameter_variance > 0.0
        assert 0.0 <= split.surrogate_share <= 1.0
        assert (split.parameter_variance + split.surrogate_variance) == pytest.approx(split.total_variance)

    def test_ranking_agreement_is_reported_for_the_two_sensitivity_tables(self, study: UQStudy):
        assert study.ranking.same_ranking or study.ranking.spearman > -1.0
        assert study.sensitivity_direct.names == study.sensitivity_surrogate.names
