"""E27-01: orbital uncertainty regimes, frozen budgets, IID vs QMC, DRO applicability.

Pins the E27-01 contract on top of the E16/E16C kernel: the nominal laws
and the shifted regime derived from them (never declared twice), the
search/verification budget split with seed-disjoint stages, the refusal
to quote IID confidence from a QMC batch, and the pre-solve DRO
declaration. Values are checked by hand from the pinned sigmas, not
against the implementation's own helpers.
"""

from __future__ import annotations

import dataclasses

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np  # noqa: E402

from orbitopt.uncertainty import (  # noqa: E402
    ConvergenceAssessment, DRO_KINDS, DRO_SCOPES, DroApplicability, EvaluationBudget, FalsificationTrace,
    OrbitalUncertaintyProtocol, ORBITAL_PROTOCOL_SCHEMA_VERSION, Regime, RegimeShift, SamplingContractError,
    SamplingPlan, Stage, UncertaintyError, assess_dro_applicability, convergence_assessment,
    frozen_orbital_protocol, nominal_variables, require_confidence_interval, require_replicate_spread,
    search_plan, shifted_variable, verification_plan)
from orbitopt.uncertainty.distributions import CorrelatedGaussian, Normal, Uniform  # noqa: E402
from orbitopt.uncertainty.variables import RandomVariable  # noqa: E402


def by_name(variables):
    return {v.name: v for v in variables}


class TestNominalPin:
    def test_nominal_variables_are_the_pinned_set(self):
        variables = nominal_variables()
        assert [v.name for v in variables] == [
            "initial_state_error", "epoch_offset", "drag_scale", "srp_scale",
            "burn_scale", "burn_direction_error", "central_parameter_scale"]
        assert frozen_orbital_protocol().variables == variables

    def test_initial_state_is_a_correlated_gaussian_with_pinned_sigmas(self):
        state = by_name(nominal_variables())["initial_state_error"]
        assert isinstance(state.distribution, CorrelatedGaussian)
        assert state.distribution.dimension == 6
        assert state.distribution.mean_vector == (0.0,) * 6
        cov = np.asarray(state.distribution.covariance_matrix)
        assert np.allclose(np.diag(cov), [0.25] * 3 + [1e-6] * 3)
        assert np.allclose(cov - np.diag(np.diag(cov)), 0.0)
        assert state.unit == ("km",) * 3 + ("km/s",) * 3
        assert state.lower == (-1.5,) * 3 + (-0.003,) * 3
        assert state.upper == (1.5,) * 3 + (0.003,) * 3

    def test_scalar_laws_are_pinned(self):
        v = by_name(nominal_variables())
        assert (v["epoch_offset"].distribution.mu, v["epoch_offset"].distribution.sigma) == (0.0, 10.0)
        assert (v["drag_scale"].distribution.mu, v["drag_scale"].distribution.sigma) == (1.0, 0.05)
        assert (v["srp_scale"].distribution.mu, v["srp_scale"].distribution.sigma) == (1.0, 0.05)
        assert (v["burn_scale"].distribution.mu, v["burn_scale"].distribution.sigma) == (1.0, 0.01)
        assert (v["burn_direction_error"].distribution.mu, v["burn_direction_error"].distribution.sigma) == (0.0, 0.001)
        assert (v["central_parameter_scale"].distribution.mu, v["central_parameter_scale"].distribution.sigma) == (1.0, 0.001)
        assert all(isinstance(var.distribution, Normal) for name, var in v.items()
                   if name != "initial_state_error")


class TestShiftedRegime:
    def test_shift_moves_means_by_pinned_sigmas_and_inflates_spread(self):
        p = frozen_orbital_protocol()
        nominal, shifted = by_name(p.variables), by_name(p.variables_for(Regime.SHIFTED))
        # drag_scale: +2 sigma (0.05) -> mu 1.10, sigma x1.5 -> 0.075
        assert shifted["drag_scale"].distribution.mu == pytest.approx(1.10)
        assert shifted["drag_scale"].distribution.sigma == pytest.approx(0.075)
        # epoch_offset: +1.5 sigma (10 s) -> mu 15, sigma 15; support widened about 0
        assert shifted["epoch_offset"].distribution.mu == pytest.approx(15.0)
        assert shifted["epoch_offset"].distribution.sigma == pytest.approx(15.0)
        assert shifted["epoch_offset"].lower == pytest.approx((-45.0,))
        assert shifted["epoch_offset"].upper == pytest.approx((45.0,))
        # initial state: +1 sigma on every axis
        assert shifted["initial_state_error"].distribution.mean_vector == pytest.approx(
            (0.5,) * 3 + (0.001,) * 3)
        assert np.allclose(np.diag(np.asarray(shifted["initial_state_error"].distribution.covariance_matrix)),
                           [0.25 * 1.5 ** 2] * 3 + [1e-6 * 1.5 ** 2] * 3)
        # nominal is untouched: the shifted regime is derived, not a second declaration
        assert nominal["drag_scale"].distribution.mu == 1.0

    def test_shifted_registry_samples_inside_the_widened_window(self):
        p = frozen_orbital_protocol()
        draws = p.registry(Regime.SHIFTED).sample(["drag_scale", "epoch_offset"], 512, seed=3,
                                                  method="monte-carlo")
        assert np.all((draws[:, 0] >= 0.85 - 0.15 * 1.5) & (draws[:, 0] <= 1.15 + 0.15 * 1.5))
        assert np.all((draws[:, 1] >= -45.0) & (draws[:, 1] <= 45.0))
        assert np.mean(draws[:, 0]) == pytest.approx(1.10, abs=0.02)

    def test_shift_refuses_non_gaussian_laws(self):
        var = RandomVariable("flat", "1", Uniform(0.0, 1.0))
        with pytest.raises(UncertaintyError, match="not a Gaussian kind"):
            shifted_variable(var, RegimeShift())

    def test_shift_validation(self):
        with pytest.raises(UncertaintyError, match="scale_inflation"):
            RegimeShift(scale_inflation=0.5)
        with pytest.raises(UncertaintyError, match="twice"):
            RegimeShift(mean_shift_sigmas=(("x", 1.0), ("x", 2.0)))
        with pytest.raises(UncertaintyError, match="unknown variable"):
            OrbitalUncertaintyProtocol(shift=RegimeShift(mean_shift_sigmas=(("nope", 1.0),)))


class TestFrozenBudgets:
    def test_pinned_default_budget(self):
        budget = EvaluationBudget()
        assert (budget.search_n, budget.verification_n, budget.rqmc_replicates, budget.confidence) == (512, 2048, 4, 0.95)
        assert budget.total_search_draws() == 512 * 4
        assert budget.search_seeds() == (20261201, 20261201 + 104729, 20261201 + 2 * 104729,
                                         20261201 + 3 * 104729)
        assert budget.verification_seed not in budget.search_seeds()

    def test_budget_rejects_shrinking_verification_or_seed_collision(self):
        with pytest.raises(UncertaintyError, match="verification_n"):
            EvaluationBudget(search_n=1024, verification_n=512)
        with pytest.raises(UncertaintyError, match="collides"):
            EvaluationBudget(verification_seed=20261201 + 104729)  # a search replicate seed
        with pytest.raises(UncertaintyError, match="rqmc_replicates"):
            EvaluationBudget(rqmc_replicates=1)
        with pytest.raises(UncertaintyError, match="confidence"):
            EvaluationBudget(confidence=1.0)

    def test_protocol_is_frozen_and_digest_tracks_the_pin(self):
        p = frozen_orbital_protocol()
        with pytest.raises(dataclasses.FrozenInstanceError):
            p.protocol_id = "retuned"  # type: ignore[misc]
        assert p.digest() == frozen_orbital_protocol().digest()
        assert len(p.digest()) == 64
        assert OrbitalUncertaintyProtocol(budget=EvaluationBudget(search_n=256)).digest() != p.digest()

    def test_serialization_round_trips_by_value(self):
        p = frozen_orbital_protocol()
        restored = OrbitalUncertaintyProtocol.from_dict(p.to_dict())
        assert restored == p
        assert restored.digest() == p.digest()
        assert restored.to_dict()["schema_version"] == ORBITAL_PROTOCOL_SCHEMA_VERSION
        doc = p.to_dict()
        doc["schema_version"] = "orbitopt-orbital-uncertainty/2"
        with pytest.raises(UncertaintyError, match="schema version"):
            OrbitalUncertaintyProtocol.from_dict(doc)


class TestStagePlansAndIidVsQmc:
    def test_search_is_rqmc_and_verification_is_iid(self):
        p = frozen_orbital_protocol()
        search, verification = p.plan_for(Stage.SEARCH), p.plan_for(Stage.VERIFICATION)
        assert (search.method, search.scramble, search.provenance) == ("sobol", True, "RANDOMIZED_QMC")
        assert (verification.method, verification.scramble, verification.provenance) == ("monte-carlo", True, "IID")
        assert search.n == 512 and verification.n == 2048
        assert set(search.seeds()).isdisjoint(verification.seeds())

    def test_plan_provenance_is_derived_never_declared(self):
        assert SamplingPlan(Stage.SEARCH, "sobol", False, 512, 1).provenance == "QMC_SOBOL"
        assert SamplingPlan(Stage.SEARCH, "latin-hypercube", True, 512, 1).provenance == "LHS"
        with pytest.raises(UncertaintyError, match="randomized QMC"):
            SamplingPlan(Stage.SEARCH, "monte-carlo", True, 512, 1, rqmc_replicates=4)

    def test_convergence_assessment_distinguishes_confidence_from_convergence(self):
        search = convergence_assessment(search_plan(EvaluationBudget()))
        assert search.kind == "rqmc_replicate_spread" and search.interval_allowed
        assert convergence_assessment(verification_plan(EvaluationBudget())).kind == "iid_confidence"
        deterministic = convergence_assessment(SamplingPlan(Stage.SEARCH, "sobol", False, 512, 1))
        assert deterministic == ConvergenceAssessment(
            "QMC_SOBOL", "qmc_point_estimate_only", False, deterministic.description)
        assert not deterministic.interval_allowed
        assert convergence_assessment(SamplingPlan(Stage.SEARCH, "latin-hypercube", True, 512, 1)).kind == \
            "lhs_point_estimate_only"

    def test_iid_interval_is_refused_on_qmc_and_lhs(self):
        for plan in (SamplingPlan(Stage.SEARCH, "sobol", False, 512, 1),
                     SamplingPlan(Stage.SEARCH, "latin-hypercube", True, 512, 1),
                     SamplingPlan(Stage.SEARCH, "sobol", True, 512, 1)):
            with pytest.raises(SamplingContractError, match="independent, identically distributed"):
                require_confidence_interval(plan, "Clopper-Pearson")
        require_confidence_interval(verification_plan(EvaluationBudget()), "Clopper-Pearson")

    def test_replicate_spread_needs_rqmc_with_replicates(self):
        with pytest.raises(SamplingContractError, match="no scramble"):
            require_replicate_spread(SamplingPlan(Stage.SEARCH, "sobol", False, 512, 1), "replicate standard error")
        with pytest.raises(SamplingContractError, match="at least two"):
            require_replicate_spread(SamplingPlan(Stage.SEARCH, "sobol", True, 512, 1), "replicate standard error")
        require_replicate_spread(search_plan(EvaluationBudget()), "replicate standard error")


class TestDroApplicability:
    def test_moment_over_bounded_support_is_certifiable(self):
        p = frozen_orbital_protocol()
        assert p.is_support_bounded() and p.is_support_bounded(Regime.SHIFTED)
        verdict = p.dro_applicability(kind="moment")
        assert (verdict.searchable, verdict.certifiable) == (True, True)
        assert verdict.scope == "moment_bound_exact_possible"
        assert verdict.kind in DRO_KINDS and verdict.scope in DRO_SCOPES

    def test_moment_over_unbounded_support_is_search_only(self):
        verdict = assess_dro_applicability(kind="moment", support_bounded=False)
        assert verdict.searchable and not verdict.certifiable
        assert verdict.scope == "continuous_support_approximate_only"

    def test_wasserstein_and_tv_need_an_empirical_reference(self):
        p = frozen_orbital_protocol()
        for kind in ("wasserstein", "total-variation"):
            verdict = p.dro_applicability(kind=kind)
            assert not verdict.searchable and not verdict.certifiable
            assert verdict.scope == "not_applicable"
            assert "empirical" in " ".join(verdict.reasons).lower()
        with_reference = p.dro_applicability(kind="wasserstein", empirical_reference=True)
        assert with_reference.searchable and not with_reference.certifiable
        assert with_reference.scope == "continuous_support_approximate_only"

    def test_non_iid_verification_blocks_certification(self):
        verdict = assess_dro_applicability(kind="moment", support_bounded=True,
                                           verification=SamplingPlan(Stage.VERIFICATION, "sobol", False, 512, 1))
        assert verdict.searchable and not verdict.certifiable
        assert "not IID" in " ".join(verdict.reasons)

    def test_unknown_kind_is_a_declaration_error_not_a_skip(self):
        with pytest.raises(UncertaintyError, match="unknown DRO ambiguity kind"):
            assess_dro_applicability(kind="kl", support_bounded=True)

    def test_dro_applicability_rejects_invalid_argument_types(self):
        with pytest.raises(UncertaintyError, match="support_bounded"):
            assess_dro_applicability(kind="moment", support_bounded="false")  # type: ignore[arg-type]
        with pytest.raises(UncertaintyError, match="empirical_reference"):
            assess_dro_applicability(kind="wasserstein", support_bounded=True, empirical_reference="yes")  # type: ignore[arg-type]
        with pytest.raises(UncertaintyError, match="SamplingPlan"):
            assess_dro_applicability(kind="moment", support_bounded=True, verification="iid")  # type: ignore[arg-type]


class TestProtocolAcceptanceHardening:
    def test_public_exports_include_dro_applicability_and_falsification_trace(self):
        verdict = assess_dro_applicability(kind="moment", support_bounded=True)
        assert isinstance(verdict, DroApplicability)
        assert FalsificationTrace is not None

    def test_nondiagonal_6d_correlated_covariance_shifts_and_preserves_correlation(self):
        pos_sd, vel_sd = 0.5, 0.001
        rho = 0.6
        cov = np.diag([pos_sd ** 2] * 3 + [vel_sd ** 2] * 3)
        for i in range(3):
            cov[i, i + 3] = rho * pos_sd * vel_sd
            cov[i + 3, i] = rho * pos_sd * vel_sd
        # Introduce tiny floating asymmetry within CorrelatedGaussian tolerance (1e-12)
        cov[0, 3] += 1e-13
        var = RandomVariable(
            "initial_state_error",
            ("km", "km", "km", "km/s", "km/s", "km/s"),
            CorrelatedGaussian((0.0,) * 6, tuple(tuple(float(v) for v in row) for row in cov)),
            lower=(-1.5,) * 3 + (-0.003,) * 3,
            upper=(1.5,) * 3 + (0.003,) * 3,
        )
        # Even with a huge inflation factor, symmetrization keeps shifted covariance strictly symmetric & SPD
        shifted = shifted_variable(var, RegimeShift(mean_shift_sigmas=(("initial_state_error", 1.0),),
                                                    scale_inflation=100.0))
        scov = shifted.distribution.covariance()
        assert np.array_equal(scov, scov.T)
        assert np.allclose(scov, 0.5 * (cov + cov.T) * 100.0 ** 2)
        np.linalg.cholesky(scov)
        sd = np.sqrt(np.diag(scov))
        corr = scov / np.outer(sd, sd)
        assert corr[0, 3] == pytest.approx(rho, abs=1e-9)

    def test_budget_enforces_total_search_draws_and_nonnegative_seeds(self):
        # 512 * 4 = 2048 search draws must not outspend verification_n=1024
        with pytest.raises(UncertaintyError, match="verification_n"):
            EvaluationBudget(search_n=512, verification_n=1024, rqmc_replicates=4)
        # Negative seeds crash numpy/scipy RNGs and must be rejected at declaration
        with pytest.raises(UncertaintyError, match="search_seed"):
            EvaluationBudget(search_seed=-1, verification_seed=2)
        with pytest.raises(UncertaintyError, match="verification_seed"):
            EvaluationBudget(search_seed=1, verification_seed=-2)
        # Bool and float rqmc_replicates / confidence rejected
        with pytest.raises(UncertaintyError, match="rqmc_replicates"):
            EvaluationBudget(rqmc_replicates=False)  # type: ignore[arg-type]
        with pytest.raises(UncertaintyError, match="rqmc_replicates"):
            EvaluationBudget(rqmc_replicates=2.5)  # type: ignore[arg-type]
        with pytest.raises(UncertaintyError, match="confidence"):
            EvaluationBudget(confidence=True)  # type: ignore[arg-type]

    def test_sampling_plan_rejects_negative_seeds_and_bad_types(self):
        with pytest.raises(UncertaintyError, match="seed"):
            SamplingPlan(Stage.VERIFICATION, "monte-carlo", True, 16, -5)
        with pytest.raises(UncertaintyError, match="seed"):
            SamplingPlan(Stage.VERIFICATION, "monte-carlo", True, 16, True)  # type: ignore[arg-type]
        with pytest.raises(UncertaintyError, match="scramble"):
            SamplingPlan(Stage.SEARCH, "sobol", 1, 16, 1)  # type: ignore[arg-type]
        with pytest.raises(UncertaintyError, match="rqmc_replicates"):
            SamplingPlan(Stage.SEARCH, "sobol", True, 16, 1, rqmc_replicates=2.5)  # type: ignore[arg-type]

    def test_shift_and_deserialization_reject_malformed_inputs(self):
        with pytest.raises(UncertaintyError, match="not a number"):
            RegimeShift(mean_shift_sigmas=(("drag_scale", True),))  # type: ignore[arg-type]
        with pytest.raises(UncertaintyError, match="not a number"):
            RegimeShift(scale_inflation=True)  # type: ignore[arg-type]
        with pytest.raises(UncertaintyError, match="blank"):
            RegimeShift(mean_shift_sigmas=(("   ", 1.0),))
        with pytest.raises(UncertaintyError, match="pair"):
            RegimeShift(mean_shift_sigmas=(("drag_scale", 1.0, 2.0),))  # type: ignore[arg-type]

        p = frozen_orbital_protocol()
        bad_shift = p.to_dict()
        bad_shift["shift"] = "invalid"
        with pytest.raises(UncertaintyError, match="shift"):
            OrbitalUncertaintyProtocol.from_dict(bad_shift)
        bad_budget = p.to_dict()
        bad_budget["budget"] = []
        with pytest.raises(UncertaintyError, match="budget"):
            OrbitalUncertaintyProtocol.from_dict(bad_budget)
        bad_vars = p.to_dict()
        bad_vars["variables"] = 42
        with pytest.raises(UncertaintyError, match="variables"):
            OrbitalUncertaintyProtocol.from_dict(bad_vars)
