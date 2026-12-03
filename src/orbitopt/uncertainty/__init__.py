"""The uncertainty kernel: random variables, distributions, uncertainty sets, one registry (E16-02).

Everything E16's robust and stochastic solvers consume, and everything
E15-07's propagation can borrow, declared in one seeded, serializable place:
typed :class:`~orbitopt.uncertainty.variables.RandomVariable` specs (scalar or
multivariate correlated) over the distributions of
:mod:`orbitopt.uncertainty.distributions`, deterministic
uncertainty sets (box, ellipsoid, polyhedron, budgeted) of
:mod:`orbitopt.uncertainty.sets`, and the :class:`UncertaintyRegistry` that
names, validates, serializes and samples them. The package is the neutral
kernel both layers import — science must not depend on the optimization IR and
the IR must not depend on science, but both may depend on this; the E15-07
bridge lives on the science side
(:func:`orbitopt.science.uq.registry_from_input_uncertainty`).

Analytic moments, supports and quantiles come from closed forms, never from
sampling, so a solver can ask what a variable means without drawing one
sample; sampling is inverse-CDF on seeded uniforms (Monte Carlo, Latin
hypercube, scrambled Sobol), so a run reproduces from ``(registry, names, n,
seed, method)`` alone.

The package needs numpy and scipy, like :mod:`orbitopt.science`; a base
install (jsonschema + pyyaml only) can still import the unit grammar it
borrows from the optimization IR.
"""

from .distributions import (Beta, CorrelatedGaussian, DISTRIBUTION_KINDS, Distribution, Empirical, GaussianCopula,
                            LogNormal, Normal, TruncatedNormal, Uniform, distribution_from_dict)
from .errors import UncertaintyError
from .provenance import (SAMPLING_PROVENANCES, SamplingContractError, iid_compatible, provenance_of, require_iid,
                         require_rqmc, rqmc_compatible)
from .registry import REGISTRY_SCHEMA_VERSION, UncertaintyRegistry
from .sampling import SAMPLING_METHODS, UNIFORM_CLIP, unit_cube
from .sets import (UNCERTAINTY_SET_KINDS, BoxSet, BudgetedSet, EllipsoidalSet, PolyhedralSet, UncertaintySet,
                   uncertainty_set_from_dict)
from .variables import RandomVariable, random_variable_from_dict

__all__ = ["Beta", "BoxSet", "BudgetedSet", "CorrelatedGaussian", "DISTRIBUTION_KINDS", "Distribution",
           "EllipsoidalSet", "Empirical", "GaussianCopula", "LogNormal", "Normal", "PolyhedralSet",
           "RandomVariable", "REGISTRY_SCHEMA_VERSION", "SAMPLING_METHODS", "SAMPLING_PROVENANCES",
           "SamplingContractError", "TruncatedNormal", "UncertaintyError",
           "UncertaintyRegistry", "UncertaintySet", "UNCERTAINTY_SET_KINDS", "UNIFORM_CLIP", "Uniform",
           "distribution_from_dict", "iid_compatible", "provenance_of", "random_variable_from_dict", "require_iid",
           "require_rqmc", "rqmc_compatible", "uncertainty_set_from_dict", "unit_cube"]
