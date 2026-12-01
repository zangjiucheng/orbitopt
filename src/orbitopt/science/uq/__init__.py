"""Uncertainty quantification for registered cases (E15-07).

An :class:`InputUncertainty` puts an independent distribution on every input of
a contract (uniform or truncated-normal on the design window by default), and
three studies consume it: :func:`propagate_direct` and
:func:`propagate_surrogate` push it through the model — the second through a
fitted metamodel, with the output variance split into the parameter's own part
and the metamodel's part — :func:`sobol_sensitivity` decomposes the output
variance per input from Saltelli's design, and :func:`uq_study` runs the whole
report (propagation, split, measured interval coverage, sensitivity with a
metamodel cross-check) for one case in one seeded call. The ``e15.ishigami``
case carries the closed-form Sobol indices the estimators are checked against.

:func:`registry_from_input_uncertainty` and
:func:`input_uncertainty_from_registry` (E16-02) convert a specification to and
from the shared :class:`orbitopt.uncertainty.UncertaintyRegistry`, so
registry-declared uncertainty feeds this propagation machinery unchanged.
"""

from __future__ import annotations

from .distributions import (DISTRIBUTION_KINDS, IID_SAMPLER, SALTELLI_SAMPLER, InputDistribution, InputUncertainty,
                            conform_rows, saltelli_matrices, sample_rows, truncated_normal_window,
                            uncertainty_for_case, uniform_window)
from .propagate import (DEFAULT_BOOTSTRAP, QUANTILE_LEVELS, MonteCarloEstimate, PosteriorMeanVariance,
                        SurrogateEstimate, SurrogateVarianceSplit, posterior_mean_variance, propagate_direct,
                        propagate_surrogate)
from .sensitivity import Model, SobolIndices, case_model, sobol_sensitivity, surrogate_model
from .study import (DEFAULT_COVERAGE_REPLICATES, DEFAULT_COVERAGE_ROWS, UQ_STUDY_FORMAT, UQ_STUDY_SCHEMA_VERSION,
                    CoverageMeasurement, RankingAgreement, UQStudy, measure_coverage, uq_study)

__all__ = ["CoverageMeasurement", "DEFAULT_BOOTSTRAP", "DEFAULT_COVERAGE_REPLICATES", "DEFAULT_COVERAGE_ROWS",
           "DISTRIBUTION_KINDS", "IID_SAMPLER", "InputDistribution", "InputUncertainty", "Model",
           "MonteCarloEstimate", "PosteriorMeanVariance", "QUANTILE_LEVELS", "RankingAgreement", "SALTELLI_SAMPLER",
           "SobolIndices", "SurrogateEstimate", "SurrogateVarianceSplit", "UQStudy", "UQ_STUDY_FORMAT",
           "UQ_STUDY_SCHEMA_VERSION", "case_model", "conform_rows", "input_uncertainty_from_registry",
           "measure_coverage", "posterior_mean_variance", "propagate_direct", "propagate_surrogate",
           "registry_from_input_uncertainty", "saltelli_matrices", "sample_rows", "sobol_sensitivity",
           "surrogate_model", "truncated_normal_window", "uncertainty_for_case", "uniform_window", "uq_study"]

_BRIDGE = ("input_uncertainty_from_registry", "registry_from_input_uncertainty")


def __getattr__(name: str):
    if name in _BRIDGE:
        from . import bridge

        return getattr(bridge, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
