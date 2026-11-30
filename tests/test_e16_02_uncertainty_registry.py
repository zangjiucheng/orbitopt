"""E16-02 random variable & distribution registry: lookup, serialization, moments, seeded sampling.

Each acceptance criterion gets its own tests, and each check is against
something the registry did not compute. Moments and quantiles are held
against ``scipy.stats`` references and closed-form identities on the same
parameters; correlated-Gaussian and budgeted-set answers are held against
linear programs and covariance algebra; reproducibility is the byte-identity
of two seeded draws, and E15-07 interop is measured, not asserted: the bridge
round-trip recovers a specification within a float multiply, and a bridged
propagation reproduces the direct E15-07 estimate row for row.
"""

from __future__ import annotations

import itertools
import json
import math

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np
from scipy.optimize import linprog
from scipy.stats import beta as beta_stats
from scipy.stats import lognorm, norm, truncnorm

import orbitopt.science as sci
from orbitopt.science.surrogates.design import design_window
from orbitopt.science.uq import (input_uncertainty_from_registry, propagate_direct, registry_from_input_uncertainty,
                                 sample_rows, truncated_normal_window, uncertainty_for_case, uniform_window)
from orbitopt.science.uq.distributions import InputDistribution, InputUncertainty
from orbitopt.uncertainty import (Beta, BoxSet, BudgetedSet, CorrelatedGaussian, DISTRIBUTION_KINDS,
                                  EllipsoidalSet, Empirical, GaussianCopula, LogNormal, Normal, PolyhedralSet,
                                  RandomVariable, REGISTRY_SCHEMA_VERSION, SAMPLING_METHODS, TruncatedNormal,
                                  UncertaintyError, UncertaintyRegistry, UNCERTAINTY_SET_KINDS, Uniform,
                                  distribution_from_dict, uncertainty_set_from_dict, unit_cube)


def test_registration_lookup_and_namespaces():
    registry = UncertaintyRegistry()
    registry.register_variable(RandomVariable("mach", "1", Normal(8.0, 0.2)))
    registry.register_variable(RandomVariable("q_bar", "Pa", Uniform(100.0, 400.0)))
    registry.register_set("box", BoxSet((0.0, -1.0), (1.0, 1.0)))
    assert registry.variable("mach").distribution.mean() == pytest.approx([8.0])
    assert registry.variable_names() == ("mach", "q_bar")
    assert registry.set_names() == ("box",)
    assert "mach" in registry and "box" in registry and "nope" not in registry
    assert len(registry) == 3
    with pytest.raises(UncertaintyError, match="already registered"):
        registry.register_variable(RandomVariable("mach", "1", Normal(0.0, 1.0)))
    with pytest.raises(UncertaintyError, match="no random variable"):
        registry.variable("ghost")
    with pytest.raises(UncertaintyError, match="no uncertainty set"):
        registry.unregister_set("ghost")
    assert registry.unregister_variable("mach").name == "mach"
    registry.register_variable(RandomVariable("mach", "1", Normal(0.0, 1.0)))
    with pytest.raises(UncertaintyError, match="not a registry distribution"):
        RandomVariable("bad", "1", "normal")
    with pytest.raises(UncertaintyError, match="needs a RandomVariable"):
        registry.register_variable({"name": "dict", "unit": "1"})
    with pytest.raises(UncertaintyError, match="needs an UncertaintySet"):
        registry.register_set("dict", {"kind": "box"})


def test_variable_typing_validation():
    with pytest.raises(UncertaintyError, match="blank"):
        RandomVariable(" ", "1", Normal())
    with pytest.raises(UncertaintyError, match="grammar"):
        RandomVariable("x", "furlong/fortnight", Normal())
    with pytest.raises(UncertaintyError, match="leaves the distribution's support"):
        RandomVariable("x", "1", Uniform(0.0, 1.0), lower=5.0, upper=6.0)
    with pytest.raises(UncertaintyError, match="lower < upper"):
        RandomVariable("x", "1", Normal(), lower=2.0, upper=1.0)
    with pytest.raises(UncertaintyError, match="integer typing needs a scalar"):
        RandomVariable("x", ("1", "1"), CorrelatedGaussian((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0))), lower=(0, 0),
                       upper=(1, 1), integer=True)
    with pytest.raises(UncertaintyError, match="finite"):
        RandomVariable("x", "1", Normal(), integer=True)
    bounded = RandomVariable("count", "1", Uniform(2.0, 9.0), integer=True)
    assert bounded.support_bounds == ((2.0,), (9.0,))
    clipped = RandomVariable("x", "1", Normal(0.0, 1.0), lower=-1.0, upper=1.0)
    assert clipped.support_bounds == ((-1.0,), (1.0,))
    assert clipped.distribution == Normal(0.0, 1.0)
    rows = clipped.conform(clipped.distribution.from_uniforms(unit_cube(400, 1, seed=0)))
    assert np.all(np.abs(rows) <= 1.0 + 1e-12)


def test_distribution_validation_rejects_malformed_kinds():
    for bad in ({"kind": "cauchy", "location": 0.0}, {"kind": 17}, "not-a-mapping",
                {"kind": "normal", "mu": 0.0}, {"kind": "beta", "alpha": 1.0, "beta": 1.0, "lower": 0.0}):
        with pytest.raises(UncertaintyError):
            distribution_from_dict(bad)
    with pytest.raises(UncertaintyError, match="positive"):
        Normal(0.0, -1.0)
    with pytest.raises(UncertaintyError, match="lower < upper"):
        Uniform(2.0, 2.0)
    with pytest.raises(UncertaintyError, match="shapes"):
        Beta(alpha=0.0, beta=1.0)
    with pytest.raises(UncertaintyError, match="unit diagonal"):
        GaussianCopula((Normal(), Normal()), ((2.0, 1.0), (1.0, 1.0)))
    with pytest.raises(UncertaintyError, match="positive definite"):
        GaussianCopula((Normal(), Normal()), ((1.0, 2.0), (2.0, 1.0)))
    with pytest.raises(UncertaintyError, match="symmetric"):
        CorrelatedGaussian((0.0, 0.0), ((1.0, 0.5), (0.3, 1.0)))
    with pytest.raises(UncertaintyError, match="positive definite"):
        CorrelatedGaussian((0.0, 0.0), ((1.0, 2.0), (2.0, 1.0)))
    with pytest.raises(UncertaintyError, match="at least one value"):
        Empirical(values=())
    with pytest.raises(UncertaintyError, match="positive"):
        Empirical(values=(1.0, 2.0), weights=(1.0, 0.0))
    with pytest.raises(UncertaintyError, match="scalar"):
        GaussianCopula((CorrelatedGaussian((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0))),), ((1.0,),))


def test_every_kind_serializes_and_round_trips():
    distributions = [Normal(1.0, 2.0), LogNormal(0.5, 0.4), Uniform(-3.0, 7.0), Beta(2.0, 5.0, 10.0, 20.0),
                     TruncatedNormal(0.0, 1.0, -2.0, 2.0), Empirical(values=(1.0, 2.0, 3.0, 10.0)),
                     Empirical(values=(1.0, 2.0, 3.0), weights=(1.0, 2.0, 1.0)),
                     CorrelatedGaussian((0.0, 1.0, -1.0),
                                        ((4.0, 0.8, 0.2), (0.8, 1.0, 0.4), (0.2, 0.4, 2.0))),
                     GaussianCopula((LogNormal(0.0, 0.3), Uniform(0.0, 5.0), Empirical(values=(1.0, 2.0))),
                                    ((1.0, 0.3, -0.2), (0.3, 1.0, 0.5), (-0.2, 0.5, 1.0)))]
    assert {d.kind for d in distributions} == set(DISTRIBUTION_KINDS)
    for dist in distributions:
        rebuilt = distribution_from_dict(json.loads(json.dumps(dist.to_dict())))
        assert rebuilt == dist
        assert rebuilt.dimension == dist.dimension
    assert isinstance(distribution_from_dict(Normal().to_dict()), Normal)
    assert isinstance(distribution_from_dict(Empirical(values=(1.0, 2.0)).to_dict()), Empirical)


def test_uncertainty_sets_validate_and_round_trip():
    sets = {"box": BoxSet((0.0, 0.0), (2.0, 5.0)),
            "ell": EllipsoidalSet((10.0, 20.0), ((4.0, 1.0), (1.0, 2.0))),
            "poly": PolyhedralSet(((1.0, 1.0), (-1.0, 0.0), (0.0, -1.0)), (1.0, 0.0, 0.0)),
            "gamma": BudgetedSet((1.0, 2.0, 3.0), (0.5, 0.5, 0.5), 1.5)}
    assert {s.kind for s in sets.values()} == set(UNCERTAINTY_SET_KINDS)
    registry = UncertaintyRegistry()
    for name, uncertainty_set in sets.items():
        registry.register_set(name, uncertainty_set)
        assert uncertainty_set_from_dict(json.loads(json.dumps(uncertainty_set.to_dict()))) == uncertainty_set
    assert registry.validate() == ()
    with pytest.raises(UncertaintyError, match="positive definite"):
        EllipsoidalSet((0.0, 0.0), ((1.0, 0.0), (0.0, -1.0)))
    with pytest.raises(UncertaintyError, match="non-negative"):
        BudgetedSet((0.0,), (-1.0,), 1.0)
    with pytest.raises(UncertaintyError, match="lower < upper"):
        BoxSet((1.0,), (1.0,))
    with pytest.raises(UncertaintyError, match="one finite bound per row"):
        PolyhedralSet(((1.0, 0.0),), (0.0, 0.0))
    with pytest.raises(UncertaintyError, match="kind"):
        uncertainty_set_from_dict({"kind": "simplex", "vertices": []})
    with pytest.raises(UncertaintyError, match="missing"):
        uncertainty_set_from_dict({"kind": "box", "lower": [0.0]})


def test_registry_serialization_is_canonical_and_versioned():
    registry = UncertaintyRegistry()
    registry.register_variable(RandomVariable("v", "km", TruncatedNormal(400.0, 10.0, 300.0, 500.0)))
    registry.register_set("budget", BudgetedSet((0.0, 0.0), (1.0, 1.0), 1.0))
    text = registry.to_json()
    assert json.loads(text)["schema_version"] == REGISTRY_SCHEMA_VERSION
    twin = UncertaintyRegistry.from_json(text)
    assert twin.canonical_digest() == registry.canonical_digest()
    assert twin.variable("v") == registry.variable("v")
    assert twin.uncertainty_set("budget") == registry.uncertainty_set("budget")
    assert twin.validate() == ()
    assert len(UncertaintyRegistry()) == 0
    with pytest.raises(UncertaintyError, match="schema version"):
        UncertaintyRegistry.from_dict({"schema_version": 99, "variables": [], "sets": {}})
    with pytest.raises(UncertaintyError, match="schema version"):
        UncertaintyRegistry.from_dict({"variables": [], "sets": {}})
    changed = UncertaintyRegistry()
    changed.register_variable(RandomVariable("v", "km", TruncatedNormal(400.0, 10.0, 300.0, 500.0)))
    assert changed.canonical_digest() != registry.canonical_digest()


def test_analytic_moments_match_scipy_references():
    mu, sigma = 1.7, 2.3
    assert Normal(mu, sigma).mean()[0] == pytest.approx(mu)
    assert Normal(mu, sigma).covariance()[0, 0] == pytest.approx(sigma ** 2)
    assert LogNormal(mu, sigma).mean()[0] == pytest.approx(lognorm.mean(s=sigma, scale=math.exp(mu)))
    assert LogNormal(mu, sigma).covariance()[0, 0] == pytest.approx(lognorm.var(s=sigma, scale=math.exp(mu)))
    low, high = -4.0, 11.0
    assert Uniform(low, high).mean()[0] == pytest.approx((low + high) / 2.0)
    assert Uniform(low, high).covariance()[0, 0] == pytest.approx((high - low) ** 2 / 12.0)
    a, b, lo, hi = 2.0, 5.0, 10.0, 20.0
    assert Beta(a, b, lo, hi).mean()[0] == pytest.approx(lo + (hi - lo) * a / (a + b))
    assert Beta(a, b, lo, hi).covariance()[0, 0] == pytest.approx((hi - lo) ** 2 * beta_stats.var(a, b))
    tn = TruncatedNormal(mu, sigma, mu - 2.0 * sigma, mu + 3.0 * sigma)
    alpha, beta_ = (tn.lower - mu) / sigma, (tn.upper - mu) / sigma
    assert tn.mean()[0] == pytest.approx(truncnorm.mean(alpha, beta_, loc=mu, scale=sigma))
    assert tn.covariance()[0, 0] == pytest.approx(truncnorm.var(alpha, beta_, loc=mu, scale=sigma))
    values = (1.0, 2.0, 3.0, 10.0)
    empirical = Empirical(values=values)
    assert empirical.mean()[0] == pytest.approx(float(np.mean(values)))
    assert empirical.covariance()[0, 0] == pytest.approx(float(np.var(values)))
    assert empirical.support() == ((1.0,), (10.0,))
    weighted = Empirical(values=values, weights=(1.0, 1.0, 1.0, 3.0))
    assert weighted.mean()[0] == pytest.approx(float(np.average(values, weights=(1, 1, 1, 3))))


def test_quantiles_match_scipy_reference_curves():
    rng = np.random.default_rng(11)
    levels = rng.uniform(0.01, 0.99, 25)
    tn = TruncatedNormal(0.0, 1.0, -1.5, 2.5)
    for p in levels:
        assert Normal(1.0, 3.0).quantile(p)[0] == pytest.approx(norm.ppf(p) * 3.0 + 1.0)
        assert LogNormal(0.2, 0.7).quantile(p)[0] == pytest.approx(lognorm.ppf(p, s=0.7, scale=math.exp(0.2)))
        assert Uniform(-2.0, 5.0).quantile(p)[0] == pytest.approx(-2.0 + p * 7.0)
        assert Beta(3.0, 2.0, 0.0, 2.0).quantile(p)[0] == pytest.approx(2.0 * beta_stats.ppf(p, 3.0, 2.0))
        assert tn.quantile(p)[0] == pytest.approx(truncnorm.ppf(p, -1.5, 2.5))
    empirical = Empirical(values=(1.0, 2.0, 3.0, 10.0))
    assert empirical.quantile(0.01)[0] == 1.0
    assert empirical.quantile(0.25)[0] == 1.0
    assert empirical.quantile(0.26)[0] == 2.0
    assert empirical.quantile(0.9)[0] == 10.0
    for bad in (0.0, 1.0, -0.5, float("nan")):
        with pytest.raises(UncertaintyError):
            Normal().quantile(bad)


def test_supports_are_honest():
    assert Normal().support() == ((-math.inf,), (math.inf,))
    assert LogNormal(0.0, 1.0).support() == ((0.0,), (math.inf,))
    assert Uniform(-2.0, 5.0).support() == ((-2.0,), (5.0,))
    assert Beta(1.0, 1.0, 3.0, 4.0).support() == ((3.0,), (4.0,))
    assert TruncatedNormal(0.0, 1.0, -0.5, 0.5).support() == ((-0.5,), (0.5,))
    assert Empirical(values=(2.0, 7.0)).support() == ((2.0,), (7.0,))
    cop = GaussianCopula((TruncatedNormal(0.0, 1.0, -1.0, 1.0), Uniform(0.0, 10.0)), ((1.0, 0.0), (0.0, 1.0)))
    assert cop.support() == ((-1.0, 0.0), (1.0, 10.0))
    triple = CorrelatedGaussian((0.0, 0.0, 0.0), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
    assert triple.support() == ((-math.inf,) * 3, (math.inf,) * 3)


def test_correlated_gaussian_covariance_matches_targets_analytically_and_in_samples():
    means = (10.0, -3.0, 0.5)
    std = np.array([2.0, 5.0, 1.0])
    corr = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.1], [-0.3, 0.1, 1.0]])
    target = np.outer(std, std) * corr
    dist = CorrelatedGaussian(means, tuple(tuple(row) for row in target))
    assert dist.mean() == pytest.approx(np.array(means))
    assert dist.covariance() == pytest.approx(target)
    draws = dist.from_uniforms(unit_cube(8000, 3, seed=4, method="latin-hypercube"))
    empirical = np.cov(draws.T, ddof=1)
    assert np.sqrt(np.diag(empirical)) == pytest.approx(std, rel=0.05)
    empirical_corr = empirical / np.outer(np.sqrt(np.diag(empirical)), np.sqrt(np.diag(empirical)))
    assert empirical_corr == pytest.approx(corr, abs=0.03)


def test_gaussian_copula_maps_marginals_and_carries_correlation():
    marginals = (Normal(0.0, 2.0), Uniform(-1.0, 1.0), LogNormal(0.0, 0.5))
    corr = ((1.0, 0.0, 0.5), (0.0, 1.0, -0.5), (0.5, -0.5, 1.0))
    cop = GaussianCopula(marginals, corr)
    assert cop.dimension == 3
    assert cop.mean() == pytest.approx([0.0, 0.0, math.exp(0.125)])
    assert np.diag(cop.covariance()) == pytest.approx([4.0, 1.0 / 3.0, marginals[2].covariance()[0, 0]])
    draws = cop.from_uniforms(unit_cube(6000, 3, seed=9, method="latin-hypercube"))
    assert np.all(draws[:, 2] > 0.0)
    assert draws[:, 1].min() >= -1.0 and draws[:, 1].max() <= 1.0
    assert draws[:, 0].mean() == pytest.approx(0.0, abs=0.1)
    assert np.corrcoef(draws[:, 0], draws[:, 2])[0, 1] > 0.2
    normals = GaussianCopula((Normal(1.0, 2.0), Normal(-1.0, 3.0)), ((1.0, 0.7), (0.7, 1.0)))
    exact = CorrelatedGaussian((1.0, -1.0), ((4.0, 4.2), (4.2, 9.0)))
    assert normals.covariance() == pytest.approx(exact.covariance())


def test_unit_cube_samplers_are_seeded_and_shaped():
    for method in SAMPLING_METHODS:
        u = unit_cube(16, 3, seed=3, method=method)
        assert u.shape == (16, 3)
        assert np.all(u > 0.0) and np.all(u < 1.0)
        assert np.array_equal(u, unit_cube(16, 3, seed=3, method=method))
        assert not np.array_equal(u, unit_cube(16, 3, seed=4, method=method))
    with pytest.raises(UncertaintyError, match="not one of"):
        unit_cube(4, 2, seed=0, method="halton")
    with pytest.raises(UncertaintyError, match="at least one row"):
        unit_cube(0, 2)
    lhs = unit_cube(100, 2, seed=1, method="latin-hypercube")
    for column in range(2):
        strata = np.floor(lhs[:, column] * 100).astype(int)
        assert sorted(strata.tolist()) == list(range(100))
    sobol = unit_cube(256, 2, seed=1, method="sobol")
    assert abs(float(sobol.mean()) - 0.5) < 0.02


def test_registry_sample_is_reproducible_ordered_and_bounded():
    registry = UncertaintyRegistry()
    registry.register_variable(RandomVariable("angle", "rad", Normal(0.0, 1.0), lower=-1.5, upper=1.5))
    registry.register_variable(RandomVariable("count", "1", Uniform(2.0, 10.0), integer=True))
    registry.register_variable(RandomVariable("pair", "kg", CorrelatedGaussian(
        (100.0, 200.0), ((16.0, 4.8), (4.8, 9.0)))))
    for method in SAMPLING_METHODS:
        rows = registry.sample(["angle", "count", "pair"], 64, seed=17, method=method)
        assert rows.shape == (64, 4)
        assert np.array_equal(rows, registry.sample(["angle", "count", "pair"], 64, seed=17, method=method))
        assert np.all(np.abs(rows[:, 0]) <= 1.5 + 1e-12)
        assert np.all((rows[:, 1] >= 2.0) & (rows[:, 1] <= 10.0))
        assert np.all(rows[:, 1] == np.round(rows[:, 1]))
        flipped = registry.sample(["count", "angle", "pair"], 64, seed=17, method=method)
        assert flipped.shape == (64, 4)
        assert np.all((flipped[:, 0] >= 2.0) & (flipped[:, 0] <= 10.0) & (flipped[:, 0] == np.round(flipped[:, 0])))
        assert np.array_equal(flipped, registry.sample(["count", "angle", "pair"], 64, seed=17, method=method))
    big = registry.sample(["pair"], 6000, seed=2, method="latin-hypercube")
    assert np.cov(big.T, ddof=1)[0, 1] == pytest.approx(4.8, rel=0.1)
    assert np.cov(big.T, ddof=1)[0, 0] == pytest.approx(16.0, rel=0.1)
    with pytest.raises(UncertaintyError, match="repeat"):
        registry.sample(["angle", "angle"], 4, seed=0)
    with pytest.raises(UncertaintyError, match="no random variable"):
        registry.sample(["missing"], 4, seed=0)
    with pytest.raises(UncertaintyError, match="at least one"):
        registry.sample([], 4, seed=0)


def test_uncertainty_set_support_functions_match_independent_references():
    box = BoxSet((-1.0, 2.0), (1.0, 5.0))
    corners = [np.array(c) for c in itertools.product(*zip(box.lower, box.upper))]
    for direction in ((1.0, 0.0), (0.0, -1.0), (2.0, 3.0), (-0.5, -0.5)):
        d = np.array(direction)
        brute = max(corner @ d for corner in corners)
        assert box.support(direction) == pytest.approx(brute)
        point = box.worst_case(direction)
        assert box.contains(point) and d @ point == pytest.approx(box.support(direction))
    ell = EllipsoidalSet((0.0, 0.0), ((4.0, 0.0), (0.0, 1.0)))
    factor = np.linalg.cholesky(np.array(ell.shape, dtype=float))
    angles = np.linspace(0.0, 2.0 * math.pi, 8001)
    circle = np.column_stack([np.cos(angles), np.sin(angles)]) @ factor.T
    rng = np.random.default_rng(21)
    for _ in range(50):
        c = rng.standard_normal(2)
        assert ell.support(c) == pytest.approx(float((circle @ c).max()), abs=1e-6)
        assert ell.contains(ell.worst_case(c), tol=1e-7)
        assert ell.worst_case(c) @ c == pytest.approx(ell.support(c))
    tri = PolyhedralSet(((1.0, 1.0), (-1.0, 0.0), (0.0, -1.0)), (1.0, 0.0, 0.0))
    vertices = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    for direction in ((1.0, 1.0), (-2.0, 3.0), (0.4, -0.9)):
        c = np.array(direction)
        assert tri.support(direction) == pytest.approx(float((vertices @ c).max()))
        assert tri.worst_case(direction) @ c == pytest.approx(tri.support(direction))
    assert tri.contains((0.5, 0.4)) and not tri.contains((0.6, 0.6))
    halfspace = PolyhedralSet(((-1.0, 0.0),), (0.0,))
    assert halfspace.support((-1.0, 0.0)) == pytest.approx(0.0)
    with pytest.raises(UncertaintyError, match="unbounded"):
        halfspace.support((0.0, 1.0))
    with pytest.raises(UncertaintyError, match="unbounded"):
        halfspace.support((1.0, 0.0))
    budgeted = BudgetedSet((0.0, 0.0, 0.0), (1.0, 2.0, 3.0), 1.5)
    rng = np.random.default_rng(7)
    for _ in range(200):
        c = rng.standard_normal(3)
        radii = np.array(budgeted.radius)
        a = np.vstack([np.hstack([np.eye(3), np.eye(3)]), np.ones(6)])
        b = np.concatenate([np.ones(3), [budgeted.gamma]])
        reference = -linprog(np.concatenate([-c * radii, c * radii]), A_ub=a, b_ub=b, bounds=[(0, 1)] * 6,
                            method="highs").fun
        assert budgeted.support(c) == pytest.approx(reference, abs=1e-7)
        worst = budgeted.worst_case(c)
        assert budgeted.contains(worst, tol=1e-7)
        assert worst @ c == pytest.approx(budgeted.support(c))
    assert BudgetedSet((0.0,), (1.0,), 0.0).support((5.0,)) == 0.0
    assert budgeted.prob_bad() == pytest.approx(math.exp(-1.5 ** 2 / 3))


def test_uncertainty_sets_sample_inside_themselves_deterministically():
    sets = [BoxSet((-2.0, 0.0), (3.0, 1.0)),
            EllipsoidalSet((1.0, 2.0), ((2.0, 0.5), (0.5, 1.0))),
            PolyhedralSet(((1.0, 1.0), (-1.0, 0.0), (0.0, -1.0)), (1.0, 0.0, 0.0)),
            BudgetedSet((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 1.5),
            BudgetedSet((0.0, 0.0), (1.0, 1.0), 2.0)]
    for uncertainty_set in sets:
        first = uncertainty_set.sample(40, seed=8)
        assert first.shape == (40, uncertainty_set.dimension)
        assert np.array_equal(first, uncertainty_set.sample(40, seed=8))
        assert not np.array_equal(first, uncertainty_set.sample(40, seed=9))
        assert all(uncertainty_set.contains(p, tol=1e-6) for p in first)
    full_budget = BudgetedSet((5.0, 5.0), (2.0, 2.0), 2.0)
    assert np.array_equal(full_budget.sample(8, seed=1), full_budget.box().sample(8, seed=1))
    assert EllipsoidalSet((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0))).contains((1.0, 0.0))
    assert not EllipsoidalSet((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0))).contains((1.1, 0.0))


def test_bridge_round_trips_e15_07_input_uncertainty_in_both_directions():
    uncertainty = InputUncertainty(
        model_id="e15.ishigami",
        distributions=(InputDistribution("x1", "rad", "uniform", -math.pi, math.pi),
                       InputDistribution("x2", "km", "truncated-normal", 500.0, 700.0, 600.0, 40.0),
                       InputDistribution("panels", "1", "uniform", 2.0, 8.0)),
        integer=(False, False, True))
    registry = registry_from_input_uncertainty(uncertainty)
    assert registry.variable("x2").distribution == TruncatedNormal(0.6, 0.04, 0.5, 0.7)
    assert registry.variable("panels").integer is True
    back = input_uncertainty_from_registry(registry, "e15.ishigami")
    assert back.model_id == uncertainty.model_id and back.integer == uncertainty.integer
    assert back.names == uncertainty.names
    for written, read in zip(uncertainty.distributions, back.distributions):
        assert read.kind == written.kind and read.unit == written.unit
        assert read.lower_si == pytest.approx(written.lower_si, rel=1e-12)
        assert read.upper_si == pytest.approx(written.upper_si, rel=1e-12)
        if written.mean_si is not None:
            assert read.mean_si == pytest.approx(written.mean_si, rel=1e-12)
            assert read.sd_si == pytest.approx(written.sd_si, rel=1e-12)
    registry.register_variable(RandomVariable("gauss", "1", Normal()))
    with pytest.raises(UncertaintyError, match="cannot become an InputDistribution"):
        input_uncertainty_from_registry(registry, "e15.ishigami", names=["gauss"])


def test_registry_declarations_sample_identically_to_e15_07():
    case = sci.REGISTRY["e15.ishigami"]
    window = design_window(case, 0.25)
    for spec in (uniform_window(window), truncated_normal_window(window, sigma_fraction=0.15)):
        registry = registry_from_input_uncertainty(spec)
        via_registry = registry.sample(spec.names, 200, seed=23, method="monte-carlo")
        scales = np.array([registry.variable(name).si_scale() for name in spec.names])
        direct = sample_rows(spec, 200, 23)
        assert via_registry * scales == pytest.approx(direct, rel=1e-12, abs=1e-15)


def test_bridged_uncertainty_still_propagates_like_e15_07():
    case = sci.REGISTRY["e15.ishigami"]
    spec = uncertainty_for_case(case, kind="truncated-normal", sigma_fraction=0.2)
    estimate = propagate_direct(case, spec, n=400, seed=12, bootstrap=0)
    bridged = input_uncertainty_from_registry(registry_from_input_uncertainty(spec), case.contract.model_id)
    bridged_estimate = propagate_direct(case, bridged, n=400, seed=12, bootstrap=0)
    assert bridged_estimate.mean == pytest.approx(estimate.mean, rel=1e-9)
    assert bridged_estimate.variance == pytest.approx(estimate.variance, rel=1e-9)
    assert bridged_estimate.quantiles == pytest.approx(estimate.quantiles, rel=1e-9)
    assert math.isfinite(estimate.mean) and estimate.variance > 0.0
