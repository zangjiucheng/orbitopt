"""E20-09 core: the Environment Comparison runs, seals and replays without Qt.

One sealed pair is the unit of behaviour: ``run_experiment`` propagates both
stacks over one orbit, validates the artifacts against the strict-JSON
schemas and seals ``comparison.json`` + ``series.json``; ``replay_experiment``
re-derives every stored series from the record alone and must agree to
``REPLAY_TOLERANCE``. Scenario, eclipse, density and RIC-divergence facts are
asserted as the reader sees them.
"""
from __future__ import annotations

import json
from importlib.resources import files

import jsonschema
import pytest

from orbitopt.viz.envcompare import analysis
from orbitopt.viz.envcompare.compare import (
    COMPARISON_SCHEMA_FILE,
    RECORD_FILE,
    REPLAY_TOLERANCE,
    SERIES_FILE,
    SERIES_SCHEMA_FILE,
    experiment_dirs,
    load_experiment,
    replay_experiment,
    run_experiment,
)

ORBIT = {"altitude_km": 400.0, "inclination_deg": 51.6, "raan_deg": 0.0}
CRAFT = {"mass_kg": 1000.0, "reference_area_m2": 20.0, "drag_cd": 2.2, "radiation_cr": 1.5}


def _stacks(a=("earth-two-body", "earth-j2"),
            b=("earth-two-body", "earth-j2", "earth-drag-exponential"),
            scenario_a="moderate", scenario_b="moderate"):
    return [{"label": "A", "enabled": list(a), "scenario": scenario_a},
            {"label": "B", "enabled": list(b), "scenario": scenario_b}]


def _run(tmp_path, stacks=None, **kwargs):
    kwargs.setdefault("samples", 96)
    kwargs.setdefault("revolutions", 2)
    return run_experiment(tmp_path, "core run", orbit=ORBIT, spacecraft=CRAFT,
                          stacks=stacks or _stacks(), **kwargs)


def _schema(name):
    return json.loads((files("orbitopt.schemas") / name).read_text(encoding="utf-8"))


def test_run_seals_a_schema_valid_pair(tmp_path):
    result = _run(tmp_path)
    directory = tmp_path / result["directory"].split("/")[-1]
    assert directory.is_dir()
    record = json.loads((directory / RECORD_FILE).read_text(encoding="utf-8"))
    series = json.loads((directory / SERIES_FILE).read_text(encoding="utf-8"))
    jsonschema.validate(record, _schema(COMPARISON_SCHEMA_FILE))
    jsonschema.validate(series, _schema(SERIES_SCHEMA_FILE))
    assert record["kind"] == "environment-comparison" and record["name"] == "core run"
    assert [s["label"] for s in record["stacks"]] == ["A", "B"]
    assert [e["model"] for e in record["stacks"][1]["config"]["entries"] if e["enabled"]] == \
           ["earth-drag-exponential", "earth-j2", "earth-two-body"]
    assert len(series["t_s"]) == 97 and series["t_s"][0] == 0.0
    view = load_experiment(result["directory"])
    assert view["digests_match"] is True
    assert [s["digest"] for s in record["stacks"]] == [result["digests"]["A"], result["digests"]["B"]]


def test_replay_reproduces_the_stored_series(tmp_path):
    result = _run(tmp_path)
    report = replay_experiment(result["directory"])
    assert report["consistent"] is True and report["max_rel_deviation"] == pytest.approx(0.0, abs=REPLAY_TOLERANCE)
    assert all(row["match"] == "sealed" for row in analysis.verification_rows(load_experiment(
        result["directory"])))


def test_a_tampered_series_breaks_the_replay(tmp_path):
    result = _run(tmp_path)
    path = (tmp_path / result["directory"].split("/")[-1] / SERIES_FILE)
    series = json.loads(path.read_text(encoding="utf-8"))
    victim = series["stacks"][0]["total_a_m_s2"]
    victim[10] = victim[10] * 1.05
    path.write_text(json.dumps(series), encoding="utf-8")
    report = replay_experiment(result["directory"])
    assert report["consistent"] is False
    assert report["max_rel_deviation"] > 1e-2 and "total_a_m_s2" in report["worst_series"]


@pytest.mark.parametrize("tamper", ["truncate", "null"])
def test_a_structurally_changed_series_breaks_the_replay(tmp_path, tamper):
    result = _run(tmp_path)
    path = (tmp_path / result["directory"].split("/")[-1] / SERIES_FILE)
    series = json.loads(path.read_text(encoding="utf-8"))
    victim = series["stacks"][1]["density_kg_m3"]
    if tamper == "truncate":
        del victim[-5:]
    else:
        victim[10] = None
    path.write_text(json.dumps(series), encoding="utf-8")
    report = replay_experiment(result["directory"])
    assert report["consistent"] is False
    assert "B.density_kg_m3" in report["worst_series"]


def test_a_storm_multiplies_the_density_and_the_in_track_drift(tmp_path):
    storm = _stacks(a=("earth-two-body", "earth-j2", "earth-drag-exponential"),
                    b=("earth-two-body", "earth-j2", "earth-drag-exponential"),
                    scenario_a="quiet", scenario_b="storm")
    view = load_experiment(_run(tmp_path, storm)["directory"])
    quiet, active = analysis.density_summary(view)
    assert quiet["min"] is not None and active["mean"] > 4.0 * quiet["mean"]  # density_scale 4, lower orbit
    sealed = {s["label"]: next(e for e in s["config"]["entries"] if e["model"] == "earth-drag-exponential")
              for s in view["record"]["stacks"]}
    assert sealed["A"]["parameters"] != sealed["B"]["parameters"]
    rho_quiet, rho_storm = sealed["A"]["parameters"]["rho0_kg_m3"], sealed["B"]["parameters"]["rho0_kg_m3"]
    assert pytest.approx(rho_storm / rho_quiet, rel=1e-9) == 8.0  # storm 4.0 over quiet 0.5
    assert sealed["B"]["parameters"]["scale_height_m"] > sealed["A"]["parameters"]["scale_height_m"]
    assert sealed["A"]["parameters"]["h0_m"] == sealed["B"]["parameters"]["h0_m"]  # geometry is not weather
    pair = analysis.divergence_rows(view)[0]
    assert pair["peak_intrack"] > 3.0 * max(pair["peak_radial"], 1.0)  # drag is tangential
    assert pair["peak_intrack"] > 0.0


def test_a_stack_without_drag_describes_no_atmosphere(tmp_path):
    view = load_experiment(_run(tmp_path)["directory"])
    rows = {row["label"]: row for row in analysis.density_summary(view)}
    assert rows["A"]["min"] is None
    assert rows["B"]["min"] is not None and rows["B"]["max"] >= rows["B"]["min"]


def test_two_revolutions_seal_two_umbra_windows_per_stack(tmp_path):
    view = load_experiment(_run(tmp_path)["directory"])
    rows = analysis.eclipse_rows(view)
    assert [row["label"] for row in rows] == ["A", "A", "B", "B"] or \
           [row["label"] for row in rows] == ["A", "B", "A", "B"]
    duration = view["record"]["propagation"]["duration_s"]
    for row in rows:
        assert 0.0 <= row["start_s"] < row["end_s"] <= duration + 1e-6
        assert 5.0 <= row["minutes"] <= 45.0
    flags = {s["label"]: s["eclipse"] for s in view["series"]["stacks"]}
    assert flags["A"] == flags["B"]  # the same orbit in the same shadow


def test_waterfall_shares_sum_to_one_and_the_bigger_stack_has_the_larger_share(tmp_path):
    view = load_experiment(_run(tmp_path)["directory"])
    rows = analysis.waterfall_rows(view)
    for label in ("A", "B"):
        shares = [row["per_stack"][label]["share"] for row in rows if label in row["per_stack"]]
        assert pytest.approx(sum(s for s in shares if s is not None), rel=5e-3) == 1.0
    by_model = {row["model"]: row for row in rows}
    assert by_model["earth-two-body"]["per_stack"]["A"]["mean"] > \
           by_model["earth-drag-exponential"]["per_stack"]["B"]["mean"]


def test_experiment_dirs_lists_sealed_directories(tmp_path):
    first = _run(tmp_path)
    second = _run(tmp_path, stacks=_stacks(a=("earth-two-body",)))
    directories = experiment_dirs(tmp_path)
    assert len(directories) == 2
    assert all((directory / RECORD_FILE).is_file() for directory in directories)
    assert {d.name for d in directories} == {first["directory"].split("/")[-1],
                                             second["directory"].split("/")[-1]}
