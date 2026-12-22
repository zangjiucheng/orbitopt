"""The surrogate model registry (E15-03): interchangeable metamodels with mean and uncertainty.

One interface, several models. A *surrogate* is a fitted map from a bounded
design box to one scalar output of a registered E15-01 case, and every model
in the registry answers the same three calls:

* ``fit(dataset)`` — learn the response surface, returning a fitted model;
* ``predict(design)`` — a :class:`~orbitopt.science.surrogates.base.Prediction`
  of mean and predictive standard deviation, never the mean alone;
* :func:`~orbitopt.science.surrogates.base.cross_validate` — k-fold
  cross-validation over a dataset, with out-of-fold calibration, for any model.

What is registered
-----------------

============================ ============================================ =================
Name                         Model                                        Uncertainty
============================ ============================================ =================
``gp``                       Gaussian process, ARD RBF or Matérn-3/2      posterior (epistemic + noise)
``poly-ols``                 total-degree polynomial, least squares       residual + leverage
``poly-ridge``               total-degree polynomial, L2 penalty          residual + leverage
``poly-lasso``               total-degree polynomial, L1 penalty          residual + leverage
============================ ============================================ =================

Every one of them is a :class:`~orbitopt.science.surrogates.base.Surrogate`
(dataclass of hyperparameters plus ``fit``), so a new model is one module and
one :func:`~orbitopt.science.surrogates.base.register_surrogate` decorator;
:mod:`orbitopt.science.surrogates.study` then scores it on a case beside the
built-ins without knowing what it is.

Datasets come from the contract, not from a file:
:func:`~orbitopt.science.surrogates.design.sample_design` draws a seeded Latin
hypercube inside a :class:`~orbitopt.science.surrogates.design.DesignWindow`
(a box around the contract's canonical inputs) and evaluates the case once per
point, so a surrogate dataset carries the same provenance an experiment record
does. Fitting is done in normalized design coordinates, because kernels and
polynomial conditioning do not care about units; SI is what crosses the
boundary in and out.

This subpackage needs ``scipy`` (the ``orbitopt[solvers]`` extra) while the rest
of :mod:`orbitopt.science` is stdlib-only, so it is imported on demand by
``orbitopt.science``'s module ``__getattr__`` rather than eagerly.
"""

from __future__ import annotations

from .active import (AutonomousCampaign, DecisionRecord, SelectionStudy, SelectionStudyRow, StopDecision, StopPolicy,
                     expected_information_gain, run_autonomous, selection_study)
from .base import (CALIBRATION_LEVELS, SURROGATES, Calibration, CrossValidation, FittedSurrogate, FoldResult,
                   Metrics, Prediction, Surrogate, calibrate, cross_validate, list_surrogates, regression_metrics,
                   register_surrogate, surrogate)
from .design import DatasetSource, DesignWindow, SurrogateDataset, design_window, sample_design, split_dataset
from .gp import GaussianProcess, GaussianProcessFit
from .mf import (BoCampaign, BoStep, CoKriging, CoKrigingFit, FidelityReport, MultiFidelityDataset,
                 MultiFidelityStudy, MultiPrediction, acquisition_score, expected_improvement, measure_ladder,
                 multifidelity_study, run_bo, sample_ladder)
from .poly import PolynomialFit, PolynomialLasso, PolynomialOLS, PolynomialRidge
from .recovery import (RECOVERY_FALLBACK, RECOVERY_POLICIES, RECOVERY_RAISE, SurrogateFitEvent, describe_conditioning,
                       fit_with_recovery, regularized_gp)
from .study import ModelStudy, ReferenceComparison, SurrogateStudy, default_models, surrogate_study

__all__ = ["CALIBRATION_LEVELS", "AutonomousCampaign", "BoCampaign", "BoStep", "Calibration", "CoKriging",
           "CoKrigingFit", "CrossValidation", "DatasetSource", "DecisionRecord", "DesignWindow", "FidelityReport",
           "FoldResult", "FittedSurrogate",
           "GaussianProcess", "GaussianProcessFit", "Metrics", "ModelStudy", "MultiFidelityDataset",
           "MultiFidelityStudy", "MultiPrediction", "PolynomialFit", "PolynomialLasso", "PolynomialOLS",
           "PolynomialRidge", "Prediction", "RECOVERY_FALLBACK", "RECOVERY_POLICIES", "RECOVERY_RAISE",
           "ReferenceComparison", "SelectionStudy", "SelectionStudyRow",
           "SURROGATES", "StopDecision", "StopPolicy", "Surrogate", "SurrogateDataset", "SurrogateFitEvent",
           "SurrogateStudy", "acquisition_score", "calibrate", "cross_validate", "default_models", "describe_conditioning",
           "design_window",
           "expected_improvement", "expected_information_gain", "fit_with_recovery", "list_surrogates",
           "measure_ladder",
           "multifidelity_study", "regression_metrics", "regularized_gp",
           "register_surrogate", "run_autonomous", "run_bo", "sample_design", "sample_ladder", "selection_study",
           "split_dataset",
           "surrogate",
           "surrogate_study"]
