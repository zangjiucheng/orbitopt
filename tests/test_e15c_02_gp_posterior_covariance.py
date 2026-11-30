"""E15C-02: the GP posterior covariance of a propagated mean, calibrated against the posterior itself.

The E15-07 split reports ``Var(Y) = Var(m(X)) + E[s^2(X)]``, but the standard
error of the mean used to divide that total by ``n``, treating the surrogate's
epistemic errors at different evaluation nodes as independent. A Gaussian
process posterior is not: its errors at nearby nodes move together, so
``(1/n^2) 1' K_post 1`` — the posterior variance of the mean itself — decays
far slower than ``E[s^2]/n``, and an interval sized by the diagonal collapses
to over-confidence as the sample grows. These tests calibrate that quadratic
form against things known independently of it: draws from the GP posterior
itself (the exact posterior law at the nodes), the hyperparameter limits where
correlation vanishes or saturates, and repeated coverage of the corrected
interval against a large-sample direct mean.
"""

from __future__ import annotations

import json
import math

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np

import orbitopt.science as sci
from orbitopt.science.errors import ScienceError
from orbitopt.science.surrogates import Prediction, sample_design, split_dataset
from orbitopt.science.surrogates.design import DesignWindow
from orbitopt.science.surrogates.gp import GaussianProcess, covariance
from orbitopt.science.surrogates.base import PosteriorMeanVariance
from orbitopt.science.uq import (SurrogateVarianceSplit, conform_rows, measure_coverage, propagate_direct,
                                 propagate_surrogate, sample_rows, uniform_window)

ISHIGAMI = "e15.ishigami"
PI = math.pi


def _ishigami_window() -> DesignWindow:
    return DesignWindow(ISHIGAMI, ("x1", "x2", "x3"), (-PI, -PI, -PI), (PI, PI, PI), ("1", "1", "1"),
                        (False, False, False))


@pytest.fixture(scope="module")
def fitted():
    """One seeded 64-point GP on the full Ishigami box: the model every calibration test measures."""
    experiment = sci.case(ISHIGAMI)
    dataset = sample_design(experiment, _ishigami_window(), n=64, seed=0, output="y")
    return GaussianProcess(kernel="rbf").fit(dataset)


def _pmv_matrix_form(fitted, rows: np.ndarray) -> float:
    """``1' K_post 1 / n^2`` straight from the full posterior covariance matrix, the reference for the blocked sum."""
    return float(fitted.posterior_covariance_si(rows).sum()) / rows.shape[0] ** 2


def _nodes(n: int, seed: int = 7) -> np.ndarray:
    experiment = sci.case(ISHIGAMI)
    unc = uniform_window(_ishigami_window())
    return conform_rows(sample_rows(unc, n, seed=seed), experiment, list(unc.names))


class TestPosteriorCovariance:
    def test_covariance_diagonal_is_the_latent_predictive_variance(self, fitted):
        rows = _nodes(97, seed=3)
        matrix = fitted.posterior_covariance_si(rows)
        assert matrix.shape == (97, 97)
        prediction = fitted.predict_si(rows)
        assert np.allclose(np.sqrt(np.clip(np.diag(matrix), 0.0, None)), prediction.latent_std, rtol=1e-9)
        assert np.allclose(matrix, matrix.T, atol=1e-12)
        assert np.all(np.linalg.eigvalsh(matrix) > -1e-10), "a posterior covariance must be positive semi-definite"

    def test_quadratic_form_matches_draws_from_the_posterior_itself(self, fitted):
        """The calibration: sample the mean of the posterior process at the nodes, and its spread across
        exact posterior draws must equal sqrt(1' K_post 1 / n^2) — the reported number, not a claim."""
        rows = _nodes(128, seed=11)
        prediction = fitted.predict_si(rows)
        matrix = fitted.posterior_covariance_si(rows)
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
        rng = np.random.default_rng(0)
        draws = prediction.mean[:, None] + (eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))) @ rng.normal(
            size=(128, 400))
        across = np.sqrt(draws.mean(axis=0).var(ddof=1))
        reported = math.sqrt(fitted.posterior_mean_variance_si(rows).variance)
        assert across == pytest.approx(reported, rel=0.2), \
            f"400 exact posterior draws scatter by {across}, the reported s.e. of the mean says {reported}"


class TestEpistemicMeanVariance:
    def test_independent_limit_makes_the_quadratic_form_the_diagonal_over_n(self, fitted):
        """Short length scales decorrelate the nodes: amplification over the naive diagonal must go to 1."""
        experiment = sci.case(ISHIGAMI)
        dataset = sample_design(experiment, _ishigami_window(), n=64, seed=0, output="y")
        short = GaussianProcess(kernel="rbf", length_scale=0.02, signal_std=1.0, noise_std=0.5).fit(
            dataset.subset(np.arange(64)))
        rows = _nodes(512, seed=5)
        pmv = short.posterior_mean_variance_si(rows)
        assert pmv.method == "exact-blocked"
        assert pmv.variance >= pmv.mean_latent_variance / 512, \
            "uncorrelated epistemic errors must reproduce the old 1/n split, not undercut it"
        assert pmv.variance == pytest.approx(_pmv_matrix_form(short, rows), rel=1e-9), \
            "the blocked sum must equal the full-matrix quadratic form node for node"

    def test_fully_correlated_limit_keeps_the_mean_uncertainty_at_full_size(self, fitted):
        """Long length scales couple every node to one shared surface: the mean's posterior variance is the
        full posterior spread, not that spread divided by n."""
        experiment = sci.case(ISHIGAMI)
        dataset = sample_design(experiment, _ishigami_window(), n=64, seed=0, output="y")
        short = GaussianProcess(kernel="rbf", length_scale=0.02, signal_std=1.0, noise_std=0.5).fit(
            dataset.subset(np.arange(64)))
        smooth = GaussianProcess(kernel="rbf", length_scale=4.0, signal_std=1.0, noise_std=0.5).fit(
            dataset.subset(np.arange(64)))
        rows = _nodes(512, seed=5)
        pmv = smooth.posterior_mean_variance_si(rows)
        loose = short.posterior_mean_variance_si(rows)
        assert pmv.correlation_amplification > 50.0, \
            f"coupled nodes amplified the mean's uncertainty only {pmv.correlation_amplification:.1f}x over 1/n"
        assert pmv.correlation_amplification > 5.0 * loose.correlation_amplification, \
            "a length scale that spans the box must couple the nodes far more than one that does not"
        assert pmv.variance == pytest.approx(_pmv_matrix_form(smooth, rows), rel=1e-9)

    def test_growing_the_node_sample_does_not_collapse_the_epistemic_term(self, fitted):
        """The acceptance property: more evaluation nodes shrink the Monte Carlo part, not the GP's
        uncertainty about the mean. The diagonal term collapses 16x between these samples; the K_post
        term must not."""
        small = fitted.posterior_mean_variance_si(_nodes(256, seed=7))
        large = fitted.posterior_mean_variance_si(_nodes(4096, seed=7))
        assert small.variance == pytest.approx(large.variance, rel=0.35), \
            f"epistemic mean variance collapsed from {small.variance} to {large.variance} as nodes grew 16x"
        assert small.variance > 4.0 * small.mean_latent_variance / small.n
        assert large.variance > 10.0 * large.mean_latent_variance / large.n

    def test_blocked_sum_matches_the_full_matrix(self, fitted):
        rows = _nodes(320, seed=13)
        wide = fitted.posterior_mean_variance_si(rows, block_rows=2048)
        narrow = fitted.posterior_mean_variance_si(rows, block_rows=16)
        assert wide.variance == pytest.approx(narrow.variance, rel=1e-8)
        assert narrow.method == "exact-blocked" and narrow.block_rows == 16

    def test_subsampled_fallback_tracks_the_exact_sum_and_says_so(self, fitted):
        rows = _nodes(1024, seed=17)
        exact = fitted.posterior_mean_variance_si(rows)
        guessed = fitted.posterior_mean_variance_si(rows, exact_max=512, subsample_rows=256, subsample_seed=3)
        assert guessed.method == "subsampled-rows"
        assert guessed.subsample_rows == 256
        assert guessed.variance == pytest.approx(exact.variance, rel=0.1)
        assert guessed.estimator_standard_error is not None
        assert guessed.estimator_standard_error > 0.0
        assert json.dumps(guessed.to_dict(), allow_nan=False)


class TestPropagationSplitReportsTheSplit:
    def test_gp_propagation_separates_epistemic_from_monte_carlo_error(self, fitted):
        experiment = sci.case(ISHIGAMI)
        unc = uniform_window(_ishigami_window())
        estimate = propagate_surrogate(fitted, unc, 1024, seed=5, experiment=experiment,
                                       surrogate_label="gp(rbf, 64)", design_points=64)
        split = estimate.split
        assert split.epistemic_mean_variance is not None and split.epistemic_mean_variance > 0.0
        naive = math.sqrt(split.total_variance / split.n)
        assert split.standard_error > naive, \
            "the corrected s.e. must not be smaller than the independent-error s.e. it replaces"
        assert split.mc_mean_variance == pytest.approx(
            (split.total_variance - split.posterior.mean_latent_variance) / split.n), \
            "the Monte Carlo part is the total spread minus the posterior's own diagonal, over n"
        assert split.standard_error ** 2 == pytest.approx(split.mc_mean_variance + split.epistemic_mean_variance)
        document = json.dumps(split.to_dict(), allow_nan=False)
        assert "epistemic_mean_variance" in document and "posterior_covariance" in document

    def test_a_model_without_posterior_covariance_keeps_the_old_standard_error(self):
        class _KnownSpread:
            def predict_si(self, rows: np.ndarray) -> Prediction:
                return Prediction(mean=rows[:, 0] + 2.0 * rows[:, 1], std=np.where(rows[:, 2] < 0.0, 2.0, 1.0))

            def hyperparameters(self) -> dict:
                return {"synthetic": True}

        unc = uniform_window(_ishigami_window())
        estimate = propagate_surrogate(_KnownSpread(), unc, 512, seed=21)
        split = estimate.split
        assert split.epistemic_mean_variance is None
        assert split.mc_mean_variance == pytest.approx(split.total_variance / split.n)
        assert split.standard_error == pytest.approx(math.sqrt(split.total_variance / split.n), rel=1e-12)


class TestCoverageWithPosteriorIntervals:
    def test_gp_mean_intervals_catch_the_direct_mean_at_the_nominal_rate(self):
        """The acceptance coverage: intervals sized by the posterior covariance of the mean must hold.
        The diagonal-over-n interval this replaces was measured over-confident."""
        experiment = sci.case(ISHIGAMI)
        unc = uniform_window(_ishigami_window())
        dataset = sample_design(experiment, _ishigami_window(), n=256, seed=4, output="y")
        train, _test = split_dataset(dataset, 0.25, 4)
        fitted = GaussianProcess(kernel="rbf", restarts=2).fit(train)
        reference = propagate_direct(experiment, unc, 8192, seed=31, output="y")
        measurement = measure_coverage(experiment, unc, reference.mean, reference.standard_error,
                                       replicates=40, rows=96, seed=2, levels=(0.95,), fitted=fitted)
        assert measurement.surrogate_coverage is not None
        assert measurement.surrogate_coverage[0] >= 0.7, \
            f"a 95% posterior interval caught the reference only {measurement.surrogate_coverage[0]:.0%} of the time"
        assert measurement.surrogate_mean_width > 0

    def test_posterior_sized_intervals_are_wider_than_the_diagonal_they_replace(self):
        experiment = sci.case(ISHIGAMI)
        unc = uniform_window(_ishigami_window())
        dataset = sample_design(experiment, _ishigami_window(), n=192, seed=4, output="y")
        train, _test = split_dataset(dataset, 0.25, 4)
        fitted = GaussianProcess(kernel="rbf", restarts=2).fit(train)
        rows = _nodes(96, seed=2)
        prediction = fitted.predict_si(rows)
        split = SurrogateVarianceSplit.from_prediction(
            prediction, fitted.posterior_mean_variance_si(rows))
        diagonal = math.sqrt(split.total_variance / split.n)
        assert split.standard_error > diagonal


class TestPosteriorMeanVarianceRecord:
    def test_negative_variance_is_refused(self):
        with pytest.raises(ScienceError):
            PosteriorMeanVariance(n=8, variance=-1.0, mean_latent_variance=0.1, method="exact-blocked",
                                  block_rows=8, subsample_rows=None, estimator_standard_error=None)

    def test_amplification_reports_how_much_correlation_costs(self):
        pmv = PosteriorMeanVariance(n=100, variance=0.04, mean_latent_variance=0.2, method="exact-blocked",
                                    block_rows=100, subsample_rows=None, estimator_standard_error=None)
        assert pmv.diagonal_mean_variance == pytest.approx(0.002)
        assert pmv.correlation_amplification == pytest.approx(20.0)
