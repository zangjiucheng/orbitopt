"""E17-09: the multi-body study core, Qt-free. One study is run once
against a temp root, then read, replayed, tampered with and exported: the
acceptance claims for the Experiment Store half of the workspace —
strict-JSON artifacts, contract re-validation and deterministic replay —
are all checked against the bytes on disk."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("scipy")

SPEC = {"preset": "earth-moon", "state": [0.95, 0.0, 0.0, 0.0, 1.05, 0.0],
        "t1_tu": 6.0, "nodes": 121, "family_point": "L1", "family_count": 3,
        "family_amplitude0": 0.01, "family_factor": 1.6, "hill_grid": 61}


@pytest.fixture(scope="module")
def study(tmp_path_factory):
    from orbitopt.viz.multibody.study import run_study

    root = tmp_path_factory.mktemp("mb")
    directory = run_study(root, "L1 halo-ish", SPEC)
    return Path(directory)


def test_spec_boundary():
    from orbitopt.viz.multibody.config import SpecError, parse_spec, system_for_spec

    spec = parse_spec(SPEC)
    assert spec.method == "DOP853" and spec.poincare and spec.family_point == "L1"
    system = system_for_spec(spec)
    assert system.system_id == "earth-moon"
    with pytest.raises(SpecError):
        parse_spec({"preset": "pluto-charon", "state": [0.95, 0, 0, 0, 1, 0]})
    with pytest.raises(SpecError):
        parse_spec({"preset": "earth-moon", "state": [0.95, 0, 0, 0, 0, 0]})
    with pytest.raises(SpecError):
        parse_spec({"preset": "earth-moon", "custom": {"gm1_km3_s2": 1},
                    "state": [0.95, 0, 0, 0, 1, 0]})
    with pytest.raises(SpecError):
        parse_spec({"preset": "earth-moon", "state": [0.95, 0, 0, 0, 1, 0],
                    "rtol": 1e-6, "atol": 1e-4})
    custom = parse_spec({"custom": {"name": "My System", "gm1_km3_s2": 398600.44,
                                    "gm2_km3_s2": 4000.0, "distance_km": 384400.0},
                         "state": [0.95, 0, 0, 0, 1.05, 0]})
    custom_system = system_for_spec(custom)
    assert custom_system.system_id == "custom.my-system"
    assert 0.0 < custom_system.mu < 0.02
    with pytest.raises(SpecError):
        system_for_spec(parse_spec({"custom": {"name": "flip", "gm1_km3_s2": 10.0,
                                               "gm2_km3_s2": 20.0, "distance_km": 1.0},
                                    "state": [0.95, 0, 0, 0, 1, 0]}))
    with pytest.raises(SpecError):
        parse_spec("not a mapping")


def test_run_seals_every_layer(study):
    from orbitopt.viz.multibody.study import load_study

    view = load_study(study)
    assert view["verification"]["verdict"] == "passed"
    names = {c["name"] for c in view["verification"]["checks"]}
    assert {"strict_json", "system", "trajectory", "equilibria",
            "certificates", "propagation", "jacobi_ledger", "family"} <= names
    analysis = view["analysis"]
    assert analysis["trajectory"]["times_tu"][0] == 0.0
    assert analysis["trajectory"]["times_tu"][-1] == pytest.approx(SPEC["t1_tu"])
    assert len(analysis["trajectory"]["states"]) == SPEC["nodes"]
    assert analysis["trajectory"]["jacobi_drift"]["max_abs_drift"] < 1.0e-9
    assert analysis["trajectory"]["forbidden_intrusion_du"] < 1.0e-8
    assert len(analysis["poincare"]["crossings"]) > 3
    assert set(analysis["zvc"]) >= {"trajectory", "L1", "L2"}
    assert len(analysis["family"]["members"]) == 3
    for entry in view["artifacts"]["families"]:
        orbit = entry["orbit"]
        assert orbit["artifact_kind"] == "periodic_orbit" and orbit["planar"]
        assert orbit["closed_gap"] < 1.0e-9
        pairs = [[float(e[0]), float(e[1])]
                 for e in entry["certificate"]["eigenvalues"]]
        assert len(pairs) == 6
    for child in ("study.json", "analysis.json", "verification.json",
                  "artifacts/equilibria.json", "artifacts/trajectory.json",
                  "artifacts/families.json"):
        text = (study / child).read_text(encoding="utf-8")
        assert "NaN" not in text and "Infinity" not in text
        json.loads(text)


def test_family_members_close_and_are_unstable(study):
    from orbitopt.viz.multibody.study import load_study

    rows = load_study(study)["analysis"]["family"]["members"]
    for row in rows:
        assert row["closure"] < 1.0e-9
        assert 2.0 < row["period_tu"] < 3.5
        assert row["planar_index"] > 1.0 or row["planar_index"] < -1.0
    assert rows[0]["period_tu"] < rows[-1]["period_tu"] or \
        rows[0]["excursion_du"] < rows[-1]["excursion_du"]


def test_replay_is_deterministic(study):
    from orbitopt.viz.multibody.study import replay_study

    first = replay_study(study)
    second = replay_study(study)
    assert first["verdict"] == second["verdict"] == "passed"
    propagation = next(c for c in first["checks"] if c["name"] == "propagation")
    assert "0.000e+00" in propagation["detail"]


def test_replay_on_another_build_passes(study, monkeypatch):
    """A study sealed on one machine and replayed on another (a different
    numpy/scipy/libm build) differs only in the last bits of every state.
    That is far inside REPLAY_STATE_TOL, so the replay must still pass."""
    import dataclasses

    from orbitopt.viz.multibody import study as study_module

    real = study_module.CR3BPIntegrator

    class OtherBuild(real):
        def propagate(self, *args, **kwargs):
            traj = super().propagate(*args, **kwargs)
            bumped = tuple(tuple(v * (1.0 + 4.0e-15 * ((i + j) % 3 - 1)) for j, v in enumerate(s))
                           for i, s in enumerate(traj.states))
            return dataclasses.replace(traj, states=bumped)

    monkeypatch.setattr(study_module, "CR3BPIntegrator", OtherBuild)
    report = study_module.replay_study(study)
    assert report["verdict"] == "passed", report["checks"]


def test_tampering_is_refused(study, tmp_path):
    import shutil

    from orbitopt.viz.multibody.study import verify_study

    copy = tmp_path / "study-copy"
    shutil.copytree(study, copy)
    path = copy / "artifacts" / "trajectory.json"
    doc = json.loads(path.read_text())
    doc["states"][5][0] += 1.0e-6
    path.write_text(json.dumps(doc))
    assert verify_study(copy)["verdict"] == "tampered"

    copy2 = tmp_path / "study-copy2"
    shutil.copytree(study, copy2)
    path = copy2 / "artifacts" / "families.json"
    doc = json.loads(path.read_text())
    doc[0]["orbit"]["period_tu"] += 1.0e-3
    path.write_text(json.dumps(doc))
    assert verify_study(copy2)["verdict"] == "tampered"

    copy3 = tmp_path / "study-copy3"
    shutil.copytree(study, copy3)
    (copy3 / "study.json").write_text("{ not json")
    assert verify_study(copy3)["verdict"] == "tampered"


def test_roundtrip_export_import_and_listing(study, tmp_path):
    from orbitopt.viz.multibody.study import (
        export_study,
        import_study,
        list_studies,
        study_summary,
    )

    origin_root = study.parent
    assert study.name in Path(list_studies(origin_root)[0]).name
    exported = export_study(study, tmp_path / "out")
    imported = import_study(exported, tmp_path / "back")
    assert imported["verdict"] == "passed"
    summary = study_summary(imported["directory"])
    assert summary["verdict"] == "passed" and 0.0 < summary["mu"] < 0.5
    (tmp_path / "junk").mkdir()
    (tmp_path / "junk" / "study.json").write_text("{")
    assert all("junk" not in d for d in list_studies(tmp_path))


def test_guard_trip_is_a_clean_study_error(tmp_path):
    from orbitopt.viz.multibody.study import StudyError, run_study

    falling = dict(SPEC, state=[0.95, 0.0, 0.0, 0.0, 0.05, 0.0], family_point=None)
    with pytest.raises(StudyError, match="propagation failed"):
        run_study(tmp_path, "into the secondary", falling)


def test_frame_switch_read_model(study):
    from orbitopt.viz.multibody.analysis import (
        INERTIAL,
        SYNODIC,
        primaries,
        section_series,
        to_inertial,
        trajectory_series,
    )

    view = {"analysis": {"system": {"mu": 0.012},
                         "trajectory": {"times_tu": [0.0, 1.0],
                                        "states": [[1.0, 0.0, 0.0, 0, 0, 0],
                                                   [1.0, 0.0, 0.0, 0, 0, 0]]}}}
    syn = trajectory_series(view, SYNODIC)
    inert = trajectory_series(view, INERTIAL)
    assert syn["path"][0] == [1.0, 0.0]
    assert inert["path"][0] == pytest.approx([1.0, 0.0], abs=1e-15)
    assert inert["path"][1] == pytest.approx([0.5403, 0.84147], abs=1e-5)
    assert primaries(SYNODIC, 0.012) == [[-0.012, 0.0], [0.988, 0.0]]
    assert to_inertial([0.0], [[2.0, 0.0]]) == [[2.0, 0.0]]
    assert section_series({"analysis": {"poincare": None}}) == []
