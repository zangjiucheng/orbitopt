"""E20-08: physical model error budget (acceleration + orbit divergence tables)."""
import json
import math
from pathlib import Path

import jsonschema
import pytest

from orbitopt.environment import error_budget as eb

FAST_VARIANTS = ("gravity-degree-2", "drag-removed", "drag-exponential",
                 "srp-removed", "third-bodies-removed", "step-halved")


@pytest.fixture(scope="module")
def fast_report(tmp_path_factory):
    report = eb.build_report(["leo-400", "geo"], days=1, step_s=60.0,
                             variant_ids=list(FAST_VARIANTS),
                             environment={"generated_by": "tests/test_e20_08_physical_model_error_budget.py"})
    path = tmp_path_factory.mktemp("e20-08") / "error-budget.json"
    eb.save_report(report, path)
    return eb.load_report(path)


def _block(report, regime_id):
    return next(b for b in report["regimes"] if b["regime_id"] == regime_id)


def _row(block, variant_id):
    return next(r for r in block["variants"] if r["variant_id"] == variant_id)


def _tier(block, tolerance_m):
    return next(t for t in block["guidance"]["tiers"]
                if math.isclose(t["tolerance_m"], tolerance_m))


def test_regimes_cover_acceptance_orbits():
    ids = set(eb.REGIMES_BY_ID)
    assert {"leo-400", "leo-800", "meo-gps", "geo", "heo-molniya", "cislunar"} <= ids


def test_report_passes_schema_and_verify(fast_report, tmp_path):
    jsonschema.validate(instance=fast_report, schema=eb.budget_schema())
    verdict = eb.verify_report(fast_report)
    assert verdict["ok"], json.dumps(verdict["checks"], indent=1)


def test_file_is_strict_json_round_trip(fast_report, tmp_path):
    path = tmp_path / "sealed.json"
    eb.save_report(fast_report, path)
    text = path.read_text(encoding="utf-8")
    assert eb._strict_load(text) == fast_report
    with pytest.raises(ValueError):
        eb._strict_load('{"a": NaN}')


def test_leo_drag_dominates_srp_and_srp_is_nonzero_small(fast_report):
    leo = _block(fast_report, "leo-400")
    assert leo["status"] == "complete"
    drag = _row(leo, "drag-removed")["final_dr_m"]
    srp = _row(leo, "srp-removed")["final_dr_m"]
    assert drag > 100.0
    assert 0.0 < srp < drag / 10.0


def test_geo_drag_not_applicable_and_third_body_dominates_srp(fast_report):
    geo = _block(fast_report, "geo")
    drag = _row(geo, "drag-removed")
    assert drag["status"] == "not_applicable"
    assert isinstance(drag["reason"], str) and drag["reason"]
    assert _row(geo, "third-bodies-removed")["final_dr_m"] > 5.0 * _row(geo, "srp-removed")["final_dr_m"]
    assert _row(geo, "third-bodies-removed")["final_dr_m"] > 100.0


def test_acceleration_budget_magnitudes_and_ric_structure(fast_report):
    leo = _block(fast_report, "leo-400")
    grav = next(a for a in leo["acceleration_budget"] if a["model"] == "earth-gravity-egm2008-10")
    drag = next(a for a in leo["acceleration_budget"]
                if a["model"] == "earth-drag-empirical-thermosphere")
    assert 8.0 < grav["rms_m_s2"] < 9.5
    assert grav["ric_rms_m_s2"]["radial"] > 100.0 * grav["ric_rms_m_s2"]["intrack"]
    assert drag["ric_rms_m_s2"]["intrack"] > 10.0 * drag["ric_rms_m_s2"]["radial"]
    for entry in leo["acceleration_budget"]:
        assert math.isfinite(entry["rms_m_s2"]) and entry["rms_m_s2"] > 0.0
        assert entry["max_m_s2"] >= entry["rms_m_s2"] >= entry["mean_m_s2"] > 0.0


def test_guidance_required_models_and_monotonicity(fast_report):
    leo = _block(fast_report, "leo-400")
    geo = _block(fast_report, "geo")
    assert "earth-drag-empirical-thermosphere" in _tier(leo, 10000.0)["required_models"]
    assert "third-body-sun" in _tier(geo, 1000.0)["required_models"]
    coarse = set(_tier(geo, 1000.0)["required_models"])
    fine = set(_tier(geo, 1.0)["required_models"])
    assert _tier(geo, 1.0)["certifiable"]  # a 1-day GEO run at 60 s sits far below 1 m of noise
    assert coarse <= fine
    degrees = [t["gravity_min_degree"] for t in geo["guidance"]["tiers"]]
    assert all(d is not None for d in degrees)
    assert degrees == sorted(degrees)


def test_tiers_below_the_numerical_floor_name_no_required_models():
    """The sealed LEO-400 run's step-halved variant ended 1.3 km from the
    reference: the reference itself is only good to ~1 km, so tiers at 1 km
    and below cannot say which models a 1 km propagation needs."""
    def row(variant_id, final_dr_m):
        return {"variant_id": variant_id, "status": "run", "final_dr_m": final_dr_m,
                "spec": eb.VARIANTS_BY_ID[variant_id].to_dict()}

    rows = [row("gravity-two-body", 7.3e6), row("gravity-degree-2", 1.06e5),
            row("gravity-degree-4", 4.0e4), row("gravity-degree-8", 6.4e3),
            row("drag-removed", 2.0e5), row("third-body-moon-removed", 108.0),
            row("step-halved", 1322.4)]
    guidance = eb._guidance(rows, gravity_truncated=True)
    assert guidance["numerical_floor_m"] == 1322.4
    by_tol = {t["tolerance_m"]: t for t in guidance["tiers"]}
    assert by_tol[10000.0]["certifiable"]
    assert "earth-drag-empirical-thermosphere" in by_tol[10000.0]["required_models"]
    assert by_tol[10000.0]["gravity_min_degree"] == 8
    for tol in (1000.0, 100.0, 10.0, 1.0):
        tier = by_tol[tol]
        assert not tier["certifiable"]
        assert tier["required_models"] == [] and tier["gravity_min_degree"] is None
        assert "third-body-moon-removed" in tier["failing_variants"] or tol >= 1000.0
    without_floor = eb._guidance(rows[:-1], gravity_truncated=True)
    assert without_floor["numerical_floor_m"] is None
    assert not any(t["certifiable"] or t["required_models"] for t in without_floor["tiers"])


def test_terminated_truncation_never_sets_the_minimum_degree():
    def row(variant_id, status, final_dr_m):
        return {"variant_id": variant_id, "status": status, "final_dr_m": final_dr_m,
                "spec": eb.VARIANTS_BY_ID[variant_id].to_dict()}

    # degree 2 ran one day before leaving the physical domain, close to the
    # reference on its last recorded day: the rule counts it as failing
    rows = [row("gravity-two-body", "run", 5.0e5), row("gravity-degree-2", "terminated", 0.5),
            row("gravity-degree-4", "run", 0.5), row("gravity-degree-8", "run", 0.1),
            row("step-halved", "run", 0.01)]  # a 1 cm numerical floor: every tier certifiable
    tier = next(t for t in eb._guidance(rows, gravity_truncated=True)["tiers"]
                if t["tolerance_m"] == 1.0)
    assert "gravity-degree-2" in tier["failing_variants"]
    assert tier["gravity_min_degree"] == 4


def test_sealed_benchmark_report_verifies():
    sealed = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "e20-08"
    verdict = eb.verify_report(sealed / "error-budget.json")
    assert verdict["ok"], json.dumps(verdict["checks"], indent=1)


def test_verify_detects_tampered_digest(fast_report, tmp_path):
    tampered = json.loads(json.dumps(fast_report))
    tampered["regimes"][0]["reference_stack"]["digest"] = "0" * 64
    path = tmp_path / "tampered.json"
    path.write_text(eb._strict_dump(tampered), encoding="utf-8")
    verdict = eb.verify_report(path)
    assert not verdict["ok"]
    assert not any(c["check"] == "stack_digests" and c["ok"] for c in verdict["checks"])


def test_variant_rows_carry_rebuildable_specs(fast_report):
    for block in fast_report["regimes"]:
        for row in block["variants"]:
            assert row["variant_id"] in eb.VARIANTS_BY_ID
            if row["status"] == "not_applicable":
                assert row["error_by_day"] == []
            elif row["error_by_day"]:
                assert row["error_by_day"][0]["day"] == 1
                assert row["final_dr_m"] == row["error_by_day"][-1]["dr_norm_m"]
