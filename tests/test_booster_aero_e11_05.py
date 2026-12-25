"""E11-05 Starbase aero model qualification: evidence and sync tests.

The drag model that made the evidence is archived at the tag
``before-cleanup-1``. These tests check that the committed evidence is
self-consistent with E10-04 and the 12 % band, that both propagators agree on
its table, and that the sealed vehicle YAMLs were not edited.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from orbitopt.flightlab.recovery.propagator import (BoosterModel,  # noqa: E402
                                                    BoosterState, propagate)

EVIDENCE = REPO / "docs/benchmarks/e11_05_starbase_aero_qualification.json"
E1004 = (REPO / "tests/data/mission/reference"
         "/e5-08-new-vehicle-starbase-reports/debris-model-difference.json")
DC8_YAML = (REPO / "src/orbitopt/data/flightlab/vehicles"
            "/starship_class_rtls_dc8.yaml")

# the declared DC8 booster polar, byte-checked here so a silent YAML edit of
# the sealed table fails loudly (digest tests cover the rest of the document)
DC8_DECLARED_CD = [(0.0, 0.8), (0.8, 0.9), (1.1, 1.3), (2.0, 1.25),
                   (4.0, 1.2), (8.0, 1.15)]


@pytest.fixture(scope="module")
def evidence():
    return json.loads(EVIDENCE.read_text())


@pytest.fixture(scope="module")
def veh():
    return BoosterModel.load(DC8_YAML)


def test_evidence_band_and_e1004_control(evidence):
    v = evidence["verdict"]
    assert v["band_impact_speed_pct_UNCHANGED"] == 12.0
    assert v["control_reproduces_e1004"] is True
    e1004 = json.loads(E1004.read_text())
    ctrl = evidence["part_c_same_state_replays"]["control_declared_starbase"]
    want = e1004["replays"]["starbase"]["twin_from_recorded_state"]["1.0"][
        "speed_pct"]
    assert abs(ctrl["speed_pct"] - want) < 0.15
    dc7 = evidence["part_c_same_state_replays"]["control_declared_dc7"]
    want7 = e1004["replays"]["dc7"]["twin_from_recorded_state"]["1.0"][
        "speed_pct"]
    assert abs(dc7["speed_pct"] - want7) < 0.15
    # Starbase v1 has no fins/legs: qualified axial == declared == control
    q = evidence["part_c_same_state_replays"]["qualified_axial_starbase_v1"]
    assert q["speed_pct"] == ctrl["speed_pct"]
    assert v["inside_band"] is False
    assert q["speed_pct"] > 12.0
    assert "genuine" in v["conclusion"]


def test_evidence_inversion_and_sync(evidence):
    inv = evidence["part_b_recorded_inversion"]
    # recorded flights invert BELOW the declared polar: no power-off build-up
    # correction closes the gap (the E11-05 finding)
    assert 0.85 < inv["starbase"]["cd_eff_mean_ratio"] < 1.0
    assert 0.85 < inv["dc7"]["cd_eff_mean_ratio"] < 1.0
    sync = evidence["part_e_sync_main_twin"]
    assert sync["interp_agreement_abs"] == 0.0
    assert abs(sync["impact_speed_delta_pct"]) < 12.0


def test_qualified_polar_main_twin_sync_coast(veh, evidence):
    """The same generated table drives both models: main propagator coast and
    the twin debris integrator from the sealed E10-07 handoff state, inside
    the 12 % model-agreement band."""
    from orbitopt.verify import independent_dynamics as idyn
    import dataclasses
    import numpy as np

    qualified = [list(r) for r in
                 evidence["part_a_component_tables"]
                 ["engines_first_stowed_qualified"]]
    veh_q = dataclasses.replace(veh, cd_mach=tuple(
        (float(m), float(c)) for m, c in qualified))
    hs = json.loads((REPO / "docs/benchmarks/e10_07_full_recovery_reflight"
                     ".json").read_text())["handoff"]["state"]
    st0 = BoosterState(float(hs["t_s"]),
                       datetime.fromisoformat(hs["epoch_utc"]), hs["frame"],
                       np.array(hs["position_m"]), np.array(hs["velocity_m_s"]),
                       float(hs["mass_kg"]))
    tr = propagate(st0, veh_q, None, st0.t_s + 900.0, events=("ground",),
                   dt_s=0.05)
    assert tr.impact is not None
    imp = idyn._debris_to_impact(st0.position_m, st0.velocity_m_s,
                                 st0.mass_kg, qualified, 0.02,
                                 diameter_m=9.0, t0_s=st0.t_s)
    delta = (tr.impact.speed_m_s / float(imp["speed_earth_m_s"]) - 1.0) * 100
    assert abs(delta) < 12.0
    assert abs(delta - evidence["part_e_sync_main_twin"]
               ["impact_speed_delta_pct"]) < 0.1


def test_sealed_dc8_booster_polar_unchanged():
    import yaml
    doc = yaml.safe_load(DC8_YAML.read_text())
    cd = doc["booster"]["cd_mach"]
    cd = cd["value"] if isinstance(cd, dict) else cd
    assert [[float(m), float(c)] for m, c in cd] == [list(r)
                                                     for r in DC8_DECLARED_CD]
