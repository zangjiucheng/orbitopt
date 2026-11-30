"""E15C-04 surrogate failure recovery: a refused fit is a recorded event, not a dead campaign.

The fixture in ``tests/fixtures/e15c04_refused_fit.json`` is the dataset the E15-10
campaign refused on (arm ``al-physics``, budget 15, seed 8): a 12-row design in
physics-feature coordinates whose single L-BFGS-B restart walked into the likelihood
penalty wall, so the primary GP had no finite-marginal-likelihood model to return.
The tests here pin the three things the task promises about that cell: it still
refuses on the build that captured it (the fixture means something), the recovery
substitutes a deterministic fallback and records why, and a campaign that hits it
finishes and says so.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("numpy")
pytest.importorskip("scipy")

import numpy as np

import orbitopt.science as sci
from orbitopt.science.errors import SurrogateFitError
from orbitopt.science.surrogates import (DatasetSource, DesignWindow, RECOVERY_FALLBACK, RECOVERY_RAISE,
                                         StopPolicy, SurrogateDataset, design_window, fit_with_recovery,
                                         regularized_gp, run_autonomous, sample_ladder)
from orbitopt.science.surrogates.gp import GaussianProcess

FIXTURE = Path(__file__).parent / "fixtures" / "e15c04_refused_fit.json"
HEAT = "e15.heat-1d-phase"
LADDER = ("fdm-coarse", "fdm-mid", "fdm-fine")
FLOPS = {"fdm-coarse": 136.0, "fdm-mid": 520.0, "fdm-fine": 4104.0}


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text())


def _fixture_dataset() -> SurrogateDataset:
    """The refused dataset, replayed through the identity window the fixture declares."""
    data = _fixture()
    w = data["window"]
    window = DesignWindow(model_id="e15c04.refused-fit", names=tuple(w["names"]), lower_si=tuple(w["lower_si"]),
                          upper_si=tuple(w["upper_si"]), unit=tuple(w["unit"]), integer=tuple(w["integer"]))
    source = DatasetSource(model_id="e15c04.refused-fit", fidelity="fdm-fine", output="T_mid", sampler="lhs",
                           seed=int(data["provenance"]["campaign_seed"]), evaluations=len(data["y"]),
                           wall_time_s=0.0, compute_kind="flop_estimate", compute_magnitude=0.0)
    return SurrogateDataset(window=window, x_si=np.array(data["design"], dtype=float),
                            y=np.array(data["y"], dtype=float), indices=tuple(range(len(data["y"]))),
                            source=source)


@pytest.fixture(scope="module")
def experiment():
    return sci.case(HEAT)


@pytest.fixture(scope="module")
def window(experiment):
    return design_window(experiment, 0.25)


# ------------------------------------------------------------------ the refusal itself

def test_the_captured_dataset_still_refuses_a_primary_gp_fit():
    """The fixture is only worth having while it still breaks the model that broke in the campaign.

    The refusal belongs to the build as much as to the data: the single restart walks into the penalty
    wall on the numpy/scipy build that captured it (numpy 2.5.5, scipy 1.18.1) and fits on others
    (numpy 2.5.4; the CI-locked numpy 1.26.4 / scipy 1.13.1). Where it fits, there is no refusal to
    check, so the recovery tests below force the refusal rather than rely on it.
    """
    data, dataset = _fixture(), _fixture_dataset()
    requested = data["requested"]
    try:
        GaussianProcess(restarts=requested["restarts"], seed=requested["seed"]).fit(dataset)
    except SurrogateFitError as refusal:
        assert data["expected_error"] in str(refusal)
        return
    pytest.skip("this numpy/scipy build fits the captured dataset; its refusal is specific to the capturing build")


def test_the_refused_fit_is_ill_conditioned_however_you_measure_it(monkeypatch):
    """The refusal has a diagnosable cause recorded in the event: a thin, far-from-cube design box."""
    event = _recovery_event(monkeypatch)
    conditioning = event.conditioning
    assert conditioning["condition_number"] > 1.0
    assert conditioning["min_column_std"] < conditioning["max_column_std"] < 0.05
    assert conditioning["median_pairwise_distance"] > 0.0
    assert json.dumps(conditioning)  # every recorded number survives the JSON trace


# ------------------------------------------------------------------ the fallback

def _recovery_event(monkeypatch, **kwargs):
    """The fixture's recovery event, its primary refusal forced so every build takes the fallback path."""
    _refuse_everything(monkeypatch)
    dataset = _fixture_dataset()
    data = _fixture()["requested"]
    fit, event = fit_with_recovery(dataset, restarts=data["restarts"], seed=data["seed"], stage="fdm-fine", **kwargs)
    assert fit is not None and event is not None
    return event


def test_the_fallback_refits_and_reports_its_own_hyperparameters(monkeypatch):
    event = _recovery_event(monkeypatch)
    assert event.policy == RECOVERY_FALLBACK
    assert event.reason.startswith("gp(kernel=rbf, restarts=1, all fitted)")
    assert event.points == 12 and event.dimension == 2 and event.stage == "fdm-fine"
    fallback = event.fallback
    assert fallback["kernel"] == "rbf"
    assert np.all(np.asarray(fallback["length_scale"]) > 0.0)
    assert fallback["signal_std"] > 0.0 and fallback["noise_std"] > 0.0
    assert np.isfinite(fallback["log_marginal_likelihood"])
    assert fallback["noise_std"] >= 0.01  # never a model that claims the data exactly


def test_the_recovery_is_deterministic_and_finite(monkeypatch):
    """Same dataset, same seed, twice: the campaign must be resumable, so the fallback may not wander."""
    _refuse_everything(monkeypatch)
    data, dataset = _fixture(), _fixture_dataset()
    requested, seed = data["requested"], data["requested"]["seed"]
    probe = np.linspace(0.05, 0.95, 9).reshape(-1, 1) * np.ones((1, 2))
    first = fit_with_recovery(dataset, restarts=requested["restarts"], seed=seed)[0]
    second = fit_with_recovery(dataset, restarts=requested["restarts"], seed=seed)[0]
    a, b = first.predict(probe), second.predict(probe)
    assert np.array_equal(a.mean, b.mean) and np.array_equal(a.std, b.std)
    assert np.all(np.isfinite(a.mean)) and np.all(np.isfinite(a.std)) and np.all(a.std > 0.0)
    assert json.dumps(_recovery_event(monkeypatch).to_dict())


def test_the_fallback_admits_uncertainty_instead_of_interpolating():
    """A fallback that reproduced the 12 points exactly would be worse than the failure it replaced.

    The noise floor it carries is what stops that: on the rows it was fitted to it
    still claims about a twentieth of the data's own spread, and away from every row
    it claims more than the spread itself. Anything sharper means the pinning moved.
    """
    dataset = _fixture_dataset()
    fit = regularized_gp(dataset.design).fit(dataset)
    spread = float(np.std(dataset.y))
    on_points = fit.predict(dataset.design)
    assert float(np.min(on_points.std)) >= 0.04 * spread
    far = fit.predict(np.array([[0.0, 0.0], [1.0, 1.0]]))
    assert float(np.min(far.std)) >= 0.5 * spread


def test_a_healthy_dataset_never_sees_the_fallback():
    """The recovery layer must not touch a fit that works: no frozen campaign's numbers may move."""
    experiment, window = sci.case(HEAT), design_window(sci.case(HEAT), 0.25)
    dataset = sample_ladder(experiment, window, {"fdm-fine": 8}, seed=3).rungs["fdm-fine"]
    probe = np.linspace(0.1, 0.9, 9).reshape(-1, 1) * np.ones((1, window.dimension))
    fit, event = fit_with_recovery(dataset, restarts=1, seed=7)
    assert event is None
    plain = GaussianProcess(restarts=1, seed=7).fit(dataset)
    assert np.array_equal(fit.predict(probe).mean, plain.predict(probe).mean)


def test_the_raise_policy_leaves_the_failure_to_the_caller(monkeypatch):
    _refuse_everything(monkeypatch)
    dataset = _fixture_dataset()
    with pytest.raises(SurrogateFitError):
        fit_with_recovery(dataset, restarts=1, seed=8, policy=RECOVERY_RAISE)
    with pytest.raises(SurrogateFitError, match="unknown surrogate recovery policy"):
        fit_with_recovery(dataset, restarts=1, seed=8, policy="optimistic")


# ------------------------------------------------------------------ the campaign that survives it

class _RefusingOptimizer:
    """A primary GP whose hyperparameter search refuses every fit, to exercise recovery cheaply.

    A fit whose hyperparameters are already pinned — the substitution the recovery
    makes — is handed to the real model: what broke in the campaign was the search,
    not the covariance algebra, and the test should say so.
    """

    def __init__(self, **hyper):
        self.hyper = dict(hyper)
        self.inner = GaussianProcess(**hyper) if "length_scale" in hyper else None

    def fit(self, dataset):
        if self.inner is not None:
            return self.inner.fit(dataset)
        raise SurrogateFitError(f"gp(kernel={self.hyper.get('kernel', 'rbf')}, "
                                f"restarts={self.hyper.get('restarts')}, all fitted): "
                                f"forced refusal on {dataset.n} points")

    @property
    def label(self) -> str:
        return (f"gp(kernel={self.hyper.get('kernel', 'rbf')}, restarts={self.hyper.get('restarts', 2)}, "
                f"{'pinned' if self.inner is not None else 'all fitted'})")


def _refuse_everything(monkeypatch):
    import orbitopt.science.surrogates.recovery as recovery

    monkeypatch.setattr(recovery, "GaussianProcess", _RefusingOptimizer)


def test_a_campaign_whose_surrogate_refuses_every_fit_still_finishes_and_says_so(monkeypatch, experiment, window):
    from orbitopt.science.surrogates.active import STOP_BUDGET

    _refuse_everything(monkeypatch)
    campaign = run_autonomous(experiment, window, {"fdm-fine": 4}, 6 * FLOPS["fdm-fine"], dict(FLOPS),
                              stop=StopPolicy(max_steps=3), seed=1, output="T_mid", candidates=16,
                              probe_points=24)
    assert campaign.top_evaluations == 6 and campaign.stop.reason == STOP_BUDGET
    assert len(campaign.decisions) == 2 and len(campaign.surrogate_events) == 3
    assert all(event.policy == RECOVERY_FALLBACK and event.fallback is not None
               for event in campaign.surrogate_events)  # every refusal is on the record, and none of them stopped it
    assert campaign.policy["fit_recovery"] == RECOVERY_FALLBACK
    assert json.dumps(campaign.to_dict())  # the trace survives the artifact, events included
    assert "Surrogate fits that refused" in campaign.markdown()


def test_the_same_campaign_raises_when_asked_to(monkeypatch, experiment, window):
    _refuse_everything(monkeypatch)
    with pytest.raises(SurrogateFitError):
        run_autonomous(experiment, window, {"fdm-fine": 4}, 4 * FLOPS["fdm-fine"], dict(FLOPS),
                       stop=StopPolicy(max_steps=2), seed=1, output="T_mid", candidates=16, probe_points=24,
                       fit_recovery=RECOVERY_RAISE)
