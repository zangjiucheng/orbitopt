"""E15-02 design of experiments: space-filling samplers, their metrics, and budget-paid designs.

The acceptance points get their own tests: every sampler is measured against
the criteria it exists to improve (minimum pair distance, anchored L2
discrepancy), the Sobol' sequence is checked against a reference
implementation rather than only against itself, every sampler is reproducible
from its seed, and an initial design on an E15-01 case is refused before it is
drawn when the E14C-05 evaluation budget cannot pay for it. Reference values
here are re-derived by hand or by an independent integration, never read back
from the module under test.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import replace

import pytest

import orbitopt.science as sci
from orbitopt.agent.experiments import ArtifactStore, ArtifactError
from orbitopt.agent.runtime.loop import EvaluationBudgetExceeded

CASE_IDS = ("e15.heat-1d-steady", "e15.quadrature-sine", "e15.poisson-unit-square", "e15.surrogate-hohmann-dv")
SAMPLERS = ("uniform", "lhs", "stratified", "sobol", "adaptive")

# criteria tables measured over these seeds; every sampler gets the same shapes
SHAPES = ((16, 1), (32, 3), (32, 5))
SEEDS = (1, 2, 3, 4)


@pytest.fixture()
def store(tmp_path):
    return ArtifactStore(tmp_path / "designs")


class Meter:
    """A stand-in for an E14C-05 evaluation meter: what it allows and what it has counted."""

    def __init__(self, allowance: int, count: int = 0):
        self.allowance = allowance
        self.count = count


def averaged(sampler, n, dims, metric):
    values = [getattr(sci.space_filling_metrics(sci.SAMPLERS[sampler](n, dims, seed)), metric) for seed in SEEDS]
    return sum(values) / len(values)


def average(points_by_seed, metric):
    return sum(metric(points) for points in points_by_seed) / len(points_by_seed)


# ------------------------------------------------------------------ the samplers themselves

def test_every_sampler_returns_n_distinct_points_in_the_unit_cube():
    for name in SAMPLERS:
        for n, dims in SHAPES:
            points = sci.SAMPLERS[name](n, dims, seed=7)
            assert len(points) == n, name
            assert {len(p) for p in points} == {dims}, name
            assert all(0.0 <= c < 1.0 for p in points for c in p), name
            assert len({tuple(p) for p in points}) == n, f"{name}: {n} points must be distinct"


def test_every_sampler_reproduces_from_its_seed_and_moves_when_it_changes():
    for name in SAMPLERS:
        n, dims = 24, 3
        first = sci.SAMPLERS[name](n, dims, seed=11)
        assert sci.SAMPLERS[name](n, dims, seed=11) == first, name
        assert sci.SAMPLERS[name](n, dims, seed=12) != first, name


def test_an_unseeded_sobol_design_is_the_plain_sequence():
    plain = sci.sobol(16, 3, None)
    assert sci.sobol(16, 3, None) == plain
    assert sci.sobol(16, 3, 1) != plain
    # a digital shift is a rotation inside the level-4 grid, so the 1-D balance is untouched
    for seed in (0, 5, 99):
        points = sci.sobol(16, 3, seed)
        for j in range(3):
            assert sorted(math.floor(p[j] * 16) for p in points) == list(range(16)), (seed, j)


def test_sobol_is_a_digital_net_in_every_one_dimensional_projection():
    for dims in range(1, 9):
        for m in (3, 4, 5):
            points = sci.sobol(1 << m, dims, None)
            for j in range(dims):
                boxes = [math.floor(p[j] * (1 << m)) for p in points]
                assert sorted(boxes) == list(range(1 << m)), (dims, m, j)


def test_sobol_direction_numbers_are_odd_and_below_their_place_value():
    assert len(sci.sampling.SOBOL_DIRECTION_NUMBERS) == 8
    for row in sci.sampling.SOBOL_DIRECTION_NUMBERS:
        assert len(row) == sci.sampling.SOBOL_DEPTH
        for i, m in enumerate(row, start=1):
            assert isinstance(m, int) and m & 1 == 1 and 0 < m < (1 << i), (i, m)


def test_sobol_matches_a_reference_implementation_point_for_point():
    qmc = pytest.importorskip("scipy.stats.qmc")
    import numpy as np

    for dims in range(1, 9):
        reference = qmc.Sobol(d=dims, scramble=False).random(64)[:, dims - 1]
        mine = [p[dims - 1] for p in sci.sobol(64, dims, None)]
        assert np.max(np.abs(np.array(mine) - np.array(reference))) < 1e-15, dims


def test_sobol_refuses_dimensions_past_its_table():
    with pytest.raises(sci.DesignError, match="9 dimensions"):
        sci.sobol(16, 9, 0)
    assert sci.sobol(sci.sampling.MAX_POINTS, 8, 0)  # the tabulated digits cover the largest allowed design


def test_samplers_reject_nonsense_shapes_and_oversized_designs():
    for name in SAMPLERS:
        for dims in (0, -1, 1.5, True, "3"):
            with pytest.raises(sci.DesignError, match="positive integer"):
                sci.SAMPLERS[name](8, dims, 0)
        with pytest.raises(sci.DesignError, match="2048"):
            sci.SAMPLERS[name](sci.sampling.MAX_POINTS + 1, 2, 0)


def test_unknown_sampler_is_listed_against_the_ones_that_exist():
    with pytest.raises(sci.DesignError, match="k-means"):
        sci.validate_sampler("k-means")
    assert sci.validate_sampler("lhs") == "lhs"
    assert set(sci.SPACE_FILLING_SAMPLERS) == {"lhs", "stratified", "sobol", "adaptive"}


def test_latin_hypercube_holds_one_point_in_every_stratum_of_every_dimension():
    for n, dims in SHAPES:
        for seed in SEEDS:
            points = sci.latin_hypercube(n, dims, seed)
            for j in range(dims):
                strata = [math.floor(p[j] * n) for p in points]
                assert sorted(strata) == list(range(n)), (n, dims, seed, j)


def test_stratified_fills_every_cell_of_the_coarsest_grid_it_can_afford():
    # n = 32, dims = 5 -> 2**5 = 32 cells: exactly one jittered point per cell of the 2x2x2x2x2 grid
    points = sci.stratified(32, 5, 4)
    cells = [tuple(math.floor(c * 2) for c in p) for p in points]
    assert sorted(cells) == [cell for cell in itertools.product((0, 1), repeat=5)]
    # n = 16, dims = 2 -> 4x4 = 16 cells, one point each
    points = sci.stratified(16, 2, 8)
    cells = sorted(tuple(math.floor(c * 4) for c in p) for p in points)
    assert cells == [cell for cell in itertools.product(range(4), repeat=2)]


def test_stratified_remainder_is_a_latin_hypercube_of_its_own():
    # n = 20, dims = 2 -> 4x4 = 16 cells plus 4 leftover points, which form a 4-point LHS
    points = sci.stratified(20, 2, 2)
    cells = [tuple(math.floor(c * 4) for c in p) for p in points[:16]]
    assert sorted(cells) == [cell for cell in itertools.product(range(4), repeat=2)]
    rest = points[16:]
    for j in range(2):
        assert sorted(math.floor(p[j] * 4) for p in rest) == [0, 1, 2, 3]


def test_adaptive_design_replays_the_greedy_maximin_over_its_stated_pool():
    n, dims, seed = 12, 3, 3
    pool = sci.sobol(sci.adaptive_pool_size(n, dims), dims, seed)
    points = sci.adaptive(n, dims, seed)
    assert set(points) <= set(pool), "an adaptive design takes its points from its candidate pool"
    start = min(range(len(pool)), key=lambda i: (sum((c - 0.5) ** 2 for c in pool[i]), i))
    taken = [start]
    for _ in range(n - 1):
        index = max(range(len(pool)),
                    key=lambda i: (min(sum((a - b) ** 2 for a, b in zip(pool[i], pool[j])) for j in taken), -i))
        taken.append(index)
    assert points == tuple(pool[i] for i in taken)
    assert points[0] == pool[start], "it starts at the pooled point nearest the cube centre"


def test_adaptive_pool_grows_with_the_design_and_stays_a_power_of_two():
    assert sci.adaptive_pool_size(16, 1) == 512
    assert sci.adaptive_pool_size(40, 5) == sci.adaptive_pool_size(12, 3) == 2048
    assert sci.adaptive_pool_size(1024, 8) == 2048, "the pool is capped so the greedy scan stays quadratic"
    for n, dims in ((2, 1), (7, 2), (33, 4)):
        size = sci.adaptive_pool_size(n, dims)
        assert size & (size - 1) == 0 and size >= 32 * n * dims or size == 2048


def test_min_distance_reports_the_closest_pair_and_zero_for_one_point():
    assert sci.min_distance([(0.5,)]) == 0.0
    triangle = [(0.0, 0.0), (0.3, 0.4), (1.0, 1.0)]
    assert sci.min_distance(triangle) == pytest.approx(0.5)
    assert sci.min_distance([(0.0, 0.0), (0.0, 0.0)]) == 0.0


def test_l2_discrepancy_of_one_centred_point_is_the_exact_value():
    # one point at 1/2: D**2 = 1/3 - 2*(1-1/4)/2 + 1/4*(1-1/2) * ... -> 1/12 in one dimension
    assert sci.l2_discrepancy([(0.5,)]) == pytest.approx(math.sqrt(1.0 / 12.0))
    with pytest.raises(sci.DesignError):
        sci.l2_discrepancy([])


def test_l2_discrepancy_matches_the_defining_integral_by_exact_piecewise_integration():
    # D**2 = integral of (F_n(t) - vol(t)) ** 2 dt over the unit cube. The empirical fraction F_n is constant
    # between the points' coordinates, so on each box of the grid cut by them the integrand is the quadratic
    # F ** 2 - 2 F vol + vol ** 2, whose integral over the box is exact in closed form.
    def oracle(points):
        dims, n = len(points[0]), len(points)
        edges = [[0.0, *sorted({point[j] for point in points}), 1.0] for j in range(dims)]
        total = 0.0
        for corners in itertools.product(*[list(zip(edge, edge[1:])) for edge in edges]):
            if any(low == high for low, high in corners):
                continue
            top = [high for low, high in corners]
            fraction = sum(all(c < hi for c, hi in zip(point, top)) for point in points) / n
            width = math.prod(high - low for low, high in corners)
            first = math.prod((high ** 2 - low ** 2) / 2.0 for low, high in corners)
            second = math.prod((high ** 3 - low ** 3) / 3.0 for low, high in corners)
            total += fraction ** 2 * width - 2.0 * fraction * first + second
        return math.sqrt(total)

    for name in SAMPLERS:
        for dims in (1, 2, 3):
            points = sci.SAMPLERS[name](11, dims, 5)
            assert sci.l2_discrepancy(points) == pytest.approx(oracle(points), abs=1e-12), (name, dims)


def test_l2_discrepancy_matches_a_reference_star_discrepancy():
    qmc = pytest.importorskip("scipy.stats.qmc")
    import numpy as np

    worst = 0.0
    for name in ("uniform", "lhs", "sobol", "stratified"):
        for seed in (1, 2):
            for n, dims in ((16, 2), (13, 4)):
                points = sci.SAMPLERS[name](n, dims, seed)
                worst = max(worst, abs(qmc.discrepancy(np.array(points), method="L2-star") - sci.l2_discrepancy(points)))
    assert worst < 1e-12


def test_metrics_are_reported_with_what_they_were_computed_on():
    metrics = sci.space_filling_metrics(sci.latin_hypercube(9, 4, 1))
    assert (metrics.count, metrics.dims) == (9, 4)
    assert metrics.min_distance > 0.0 and metrics.discrepancy > 0.0
    assert sci.SpaceFillingMetrics.from_dict(metrics.to_dict()) == metrics
    with pytest.raises(sci.DesignError, match="no points"):
        sci.space_filling_metrics([])
    with pytest.raises(sci.DesignError, match="out of range"):
        sci.space_filling_metrics([(0.5,), (1.0,)])
    with pytest.raises(sci.DesignError, match="different dimensions"):
        sci.space_filling_metrics([(0.5,), (0.4, 0.6)])


# ------------------------------------------------------------------ the criteria they are accepted on

@pytest.mark.parametrize("sampler", ("lhs", "stratified", "sobol"))
@pytest.mark.parametrize("shape", SHAPES)
def test_space_filling_samplers_beat_random_on_discrepancy(sampler, shape):
    n, dims = shape
    assert averaged(sampler, n, dims, "discrepancy") < averaged("uniform", n, dims, "discrepancy"), (sampler, shape)


# A Latin hypercube controls the one-dimensional projections, not the separation between points: measured over
# four seeds its minimum distance beats random up to 3 dimensions (0.084 against 0.050) and loses at 5 (0.213
# against 0.218). The separation criterion is what Sobol' and the greedy maximin design are for.
@pytest.mark.parametrize("sampler", ("lhs", "stratified", "sobol"))
@pytest.mark.parametrize("shape", ((16, 1), (32, 3)))
def test_space_filling_samplers_beat_random_on_minimum_distance(sampler, shape):
    n, dims = shape
    assert averaged(sampler, n, dims, "min_distance") > averaged("uniform", n, dims, "min_distance"), (sampler, shape)


@pytest.mark.parametrize("shape", SHAPES)
def test_maximin_designs_buy_separation_at_a_discrepancy_price(shape):
    n, dims = shape
    # the greedy maximin design wins the separation criterion, and pays for it on the discrepancy
    # criterion against a Latin hypercube; recording the trade-off is the point of measuring both.
    assert averaged("adaptive", n, dims, "min_distance") > averaged("lhs", n, dims, "min_distance")
    assert averaged("adaptive", n, dims, "discrepancy") > averaged("lhs", n, dims, "discrepancy")


def test_maximin_designs_are_the_furthest_spread_of_the_grid_and_random_designs():
    for n, dims in SHAPES:
        maximin = averaged("adaptive", n, dims, "min_distance")
        for sampler in ("uniform", "lhs", "stratified"):
            assert maximin > averaged(sampler, n, dims, "min_distance"), (sampler, (n, dims))


def test_a_bigger_design_fills_better_on_both_criteria():
    for sampler in ("lhs", "sobol"):
        small, large = sci.SAMPLERS[sampler](16, 3, 2), sci.SAMPLERS[sampler](64, 3, 2)
        assert sci.l2_discrepancy(large) < sci.l2_discrepancy(small), sampler
        assert sci.min_distance(large) < sci.min_distance(small), sampler


# ------------------------------------------------------------------ designs on the E15-01 cases

def test_default_design_size_is_eight_points_per_dimension_clamped():
    assert sci.default_points(1) == 16
    assert sci.default_points(2) == 16
    assert sci.default_points(5) == 40
    assert sci.default_points(64) == sci.design.MAX_DEFAULT_POINTS == 128
    with pytest.raises(sci.DesignError, match="positive integer"):
        sci.default_points(0)


def test_every_case_gets_a_valid_design_from_every_sampler():
    for model_id in CASE_IDS:
        inputs = sci.case(model_id).contract.inputs
        for sampler in SAMPLERS:
            design = sci.plan_initial_design(model_id, sampler, seed=3, budget=sci.SamplingBudget(512))
            assert design.model_id == model_id and design.sampler == sampler and design.seed == 3
            assert design.n == sci.default_points(len(inputs)) == design.points_charged
            assert design.dims == len(inputs)
            assert design.digest() == sci.plan_initial_design(model_id, sampler, seed=3,
                                                              budget=sci.SamplingBudget(512)).digest()
            assert design.validate() == []


def test_design_inputs_sit_inside_the_contract_and_reach_the_evaluator():
    for model_id in CASE_IDS:
        contract = sci.case(model_id).contract
        design = sci.plan_initial_design(model_id, "lhs", seed=5, budget=sci.SamplingBudget(64))
        for point in design.points:
            assert {given.name for given in point.inputs} == {io.name for io in contract.inputs}
            for given in point.inputs:
                field = contract.field(given.name)
                scale = sci.parse_unit(field.unit).scale
                assert field.lower * scale <= given.si_value <= field.upper * scale, given
                if field.kind == "integer":
                    assert float(given.value).is_integer(), given
                assert given.unit == field.unit


@pytest.mark.parametrize("model_id,sampler",
                         tuple(zip(CASE_IDS, ("sobol", "lhs", "stratified", "adaptive"))))
def test_a_recorded_design_round_trips_and_keeps_its_identity(model_id, sampler, store):
    design = sci.plan_initial_design(model_id, sampler, n=32, seed=17, budget=sci.SamplingBudget(64, spent=8))
    stored = sci.store_design(design, store)
    assert stored.design_id.startswith("sha256:")
    loaded = sci.load_design(store, stored.design_id)
    assert loaded.digest() == design.digest()
    assert loaded.to_dict() == design.to_dict()
    assert loaded.design_id == stored.design_id
    assert loaded.budget == sci.SamplingBudget(64, 8)
    assert loaded.metrics == design.metrics
    assert loaded.provenance["orbitopt_version"]


def test_a_design_that_breaks_its_schema_is_not_storable():
    design = sci.plan_initial_design("e15.quadrature-sine", "lhs", n=16, seed=1, budget=sci.SamplingBudget(32))
    document = design.to_dict()
    document["metrics"]["min_distance"] = -1.0
    document["metrics"]["count"] = 0
    broken = sci.InitialDesign.from_dict(document)
    assert len(broken.validate()) == 2, "a negative metric and an empty count are two problems"
    with pytest.raises(sci.MalformedDesignError, match="scientific-design-1.0"):
        sci.store_design(broken, store)


def test_a_design_naming_an_unknown_sampler_is_not_storable(store):
    design = sci.plan_initial_design("e15.heat-1d-steady", "lhs", n=16, seed=1, budget=sci.SamplingBudget(32))
    with pytest.raises(sci.DesignError, match="no sampler named"):
        sci.store_design(replace(design, sampler="k-means"), store)


def test_provenance_is_not_part_of_a_design_s_identity():
    design = sci.plan_initial_design("e15.heat-1d-steady", "sobol", n=16, seed=2, budget=sci.SamplingBudget(32))
    elsewhere = sci.plan_initial_design("e15.heat-1d-steady", "sobol", n=16, seed=2, budget=sci.SamplingBudget(32))
    assert design.digest() == elsewhere.digest()
    assert replace(design, provenance={"created_at": "yesterday"}).digest() == design.digest()
    assert set(design.provenance) >= {"created_at", "orbitopt_version"}


# ------------------------------------------------------------------ the budget coupling (E14C-05)

def test_a_budget_that_cannot_pay_for_the_design_refuses_before_anything_is_drawn():
    budget = sci.SamplingBudget(32, spent=20)
    with pytest.raises(sci.SamplingBudgetExceededError, match="40 points does not fit"):
        sci.plan_initial_design("e15.heat-1d-steady", "lhs", budget=budget)
    assert (budget.max_evaluations, budget.spent, budget.remaining) == (32, 20, 12), "the budget is not spent by asking"


def test_reservation_reports_both_sides_of_the_shortfall():
    with pytest.raises(sci.SamplingBudgetExceededError) as caught:
        sci.SamplingBudget(50, spent=45).reserve(10)
    assert "5 of 50 evaluations left" in str(caught.value)
    assert "10 points requested" in str(caught.value)


def test_a_design_charges_exactly_its_point_count_and_leaves_the_rest():
    budget = sci.SamplingBudget(64, spent=16)
    design = sci.plan_initial_design("e15.quadrature-sine", "sobol", n=40, budget=budget)
    assert design.points_charged == 40
    assert design.budget == budget, "the recorded budget is the one the design was drawn against"
    assert budget.reserve(40) == sci.SamplingBudget(64, 56)


def test_a_meter_states_a_budget_and_a_non_meter_is_refused():
    assert sci.SamplingBudget.from_meter(Meter(64, 4)) == sci.SamplingBudget(64, 4)
    with pytest.raises(sci.DesignError, match="no attribute"):
        sci.SamplingBudget.from_meter(object())
    with pytest.raises(sci.DesignError, match="does not state"):
        sci.SamplingBudget.from_meter(Meter("sixty-four"))


def test_a_meter_that_cannot_cover_the_design_refuses_the_design():
    meter = Meter(allowance=24, count=20)
    with pytest.raises(sci.SamplingBudgetExceededError, match="does not fit"):
        sci.plan_initial_design("e15.heat-1d-steady", "lhs", budget=meter)
    assert (meter.allowance, meter.count) == (24, 20)


@pytest.mark.parametrize("bad", [(0, -1), (10, 11), ("10", 0), (10.0, 0), (10, True)])
def test_a_sampling_budget_needs_non_negative_integers(bad):
    with pytest.raises(sci.DesignError):
        sci.SamplingBudget(*bad)


def test_a_sweep_charges_one_evaluation_per_point_and_records_the_runs(store):
    design = sci.plan_initial_design("e15.heat-1d-steady", "lhs", n=12, seed=4, budget=sci.SamplingBudget(12))
    meter = Meter(allowance=12)
    sweep = sci.evaluate_design(design, store, meter=meter)
    assert sweep.charged == 12 == meter.count == len(sweep.runs)
    assert sweep.refused == ()
    assert {run.model_id for run in sweep.runs} == {"e15.heat-1d-steady"}
    assert all(run.fidelity == "fdm-2nd" for run in sweep.runs)
    for run in sweep.runs:
        assert run.cost.wall_time_s >= 0.0
        assert sci.load_run(store, run.run_id).run_id == run.run_id


def test_a_sweep_stops_at_the_meter_cutoff_with_the_runtime_error(store):
    design = sci.plan_initial_design("e15.heat-1d-steady", "sobol", n=40, seed=1, budget=sci.SamplingBudget(40))
    meter = Meter(allowance=5)
    with pytest.raises(EvaluationBudgetExceeded, match="past the allowance of 5"):
        sci.evaluate_design(design, store, meter=meter)
    assert meter.count == 5, "the cutoff is enforced exactly at the allowance, not past it"


def test_a_point_the_contract_refuses_costs_nothing_and_is_reported(store):
    # the surrogate's evaluator refuses ratios outside its fitted range, which the box bounds alone allow
    design = sci.plan_initial_design("e15.surrogate-hohmann-dv", "lhs", n=40, seed=11, budget=sci.SamplingBudget(64))
    meter = Meter(allowance=64)
    sweep = sci.evaluate_design(design, store, meter=meter)
    assert sweep.charged + len(sweep.refused) == 40 == design.n
    assert meter.count == sweep.charged < 40, "refused points are not evaluations"
    assert all("ContractError" in reason for _, reason in sweep.refused)
    assert sweep.charged > 0, "the design must still cover the in-range part of the box"


def test_a_verified_sweep_refuses_every_off_canonical_point(store):
    design = sci.plan_initial_design("e15.quadrature-sine", "lhs", n=16, seed=1, budget=sci.SamplingBudget(16))
    sweep = sci.evaluate_design(design, store, verify=True)
    assert sweep.charged == 0 and len(sweep.refused) == 16
    assert "canonical inputs" in sweep.refused[0][1]


def test_a_sweep_against_a_changed_contract_is_refused(store):
    design = sci.plan_initial_design("e15.heat-1d-steady", "lhs", n=16, seed=1, budget=sci.SamplingBudget(16))
    moved = replace(design, contract_digest="sha256:" + "0" * 64)
    with pytest.raises(sci.DesignError, match="no longer matches"):
        sci.evaluate_design(moved, store)


def test_a_design_may_be_planned_from_a_case_object_as_well_as_its_id():
    by_id = sci.plan_initial_design("e15.surrogate-hohmann-dv", "lhs", seed=2, budget=sci.SamplingBudget(64))
    by_case = sci.plan_initial_design(sci.case("e15.surrogate-hohmann-dv"), "lhs", seed=2,
                                      budget=sci.SamplingBudget(64))
    assert by_id.digest() == by_case.digest()


def test_an_undeclared_fidelity_is_refused_before_the_design_is_drawn():
    budget = sci.SamplingBudget(64)
    with pytest.raises(sci.FidelityMismatchError, match="ladder"):
        sci.plan_initial_design("e15.heat-1d-steady", "lhs", budget=budget, fidelity="spectral")


def test_a_tampered_artifact_is_rejected_by_the_store(store):
    design = sci.plan_initial_design("e15.quadrature-sine", "sobol", n=16, seed=1, budget=sci.SamplingBudget(16))
    stored = sci.store_design(design, store)
    path = store._path(stored.design_id)
    payload = json.loads(path.read_text())
    payload["points"][0]["unit_point"][0] = 0.25
    path.write_text(json.dumps(payload))
    with pytest.raises(ArtifactError, match="corrupt"):
        sci.load_design(store, stored.design_id)
    assert sci.load_design(store, sci.store_design(design, store).design_id).n == 16, "the clean copy still loads"
