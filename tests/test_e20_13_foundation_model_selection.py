"""E20-13: expose foundation model selection.

The selection report is the disclosure a Workbench page or a planner reads
before choosing models: applicability at a named context, provenance, cost
and limits -- for everything the registry holds, built-in or foundation
adapter. Two replay obligations seal the deal: a legacy ``force-stack-1.0``
configuration still replays and discloses, and replaying a sealed
environment-comparison plan reports that its model choices still hold.
"""
from __future__ import annotations

import json

import pytest

from orbitopt.data_provenance import DataSource
from orbitopt.environment import default_registry
from orbitopt.environment.selection import (COST_CLASSES, SELECTION_SCHEMA_VERSION,
                                            SelectionContext, cost_class, limits_summary,
                                            selection_report, selection_report_json)

ORBIT = {"altitude_km": 500.0, "inclination_deg": 51.6, "raan_deg": 0.0}
CRAFT = {"mass_kg": 1000.0, "reference_area_m2": 20.0, "drag_cd": 2.2, "radiation_cr": 1.5}
GRAVITY = ("earth-two-body", "earth-j2")


def _row(report, model_id):
    return next(row for row in report["models"] if row["model_id"] == model_id)


class TestSelectionReport:
    def test_every_registered_model_is_disclosed(self):
        registry = default_registry()
        report = selection_report(registry, SelectionContext())
        assert report["schema_version"] == SELECTION_SCHEMA_VERSION
        assert report["kind"] == "force-model-selection"
        assert [row["model_id"] for row in report["models"]] == sorted(registry.ids())
        for row in report["models"]:
            assert row["provenance"], f"{row['model_id']} carries no provenance"
            assert all({"item", "provenance", "source"} <= set(item) for item in row["provenance"])
            assert row["reference"] and row["accuracy"] and row["fidelity"]
            assert set(row["limits"]) >= {"min_altitude_m", "max_altitude_m",
                                          "min_epoch_mjd2000", "max_epoch_mjd2000"}
            assert "alt km" in limits_summary(row["limits"])
            if row["applicable"]:
                assert row["cost"]["us_per_eval"] > 0.0
                assert row["cost"]["cost_class"] in COST_CLASSES

    def test_refusals_are_data_scoped_to_the_context(self):
        registry = default_registry()
        high = selection_report(registry, SelectionContext(altitude_km=20000.0), measure=False)
        drag = _row(high, "earth-drag-exponential")
        assert not drag["applicable"] and not drag["warnings"]
        assert any("altitude" in reason for reason in drag["reasons"])
        assert _row(high, "earth-two-body")["applicable"]          # gravity still applies

        bare = selection_report(registry, SelectionContext(provides=()), measure=False)
        bare_drag = _row(bare, "earth-drag-exponential")
        assert not bare_drag["applicable"]
        assert any("spacecraft" in reason for reason in bare_drag["reasons"])

        other_frame = selection_report(registry, SelectionContext(frame="LAUNCH_ECI"),
                                       measure=False)
        assert all(not row["applicable"] and any("frame" in reason for reason in row["reasons"])
                   for row in other_frame["models"])

    def test_digest_survives_remeasurement(self):
        registry = default_registry()
        first = selection_report(registry)
        second = selection_report(registry)
        assert first["selection_digest"] == second["selection_digest"]
        assert first["registry_digest"] == registry.canonical_digest()

    def test_digest_survives_a_cost_class_flip(self, monkeypatch):
        """A machine that times a model at 9 us and one that times it at 11 us
        put it in different cost classes; the selection they replay is the
        same, so the digest must be too. The stopwatch is scripted so the
        flip happens on every run, not just near a real boundary."""
        import orbitopt.environment.selection as selection
        registry = default_registry()
        reports = []
        for tick_s in (9e-6, 11e-6):
            clock = iter(i * tick_s for i in range(10 ** 6))
            monkeypatch.setattr(selection.time, "perf_counter", lambda: next(clock))
            reports.append(selection_report(registry))
        fast, slow = reports
        assert {row["cost"]["cost_class"] for row in fast["models"] if row["applicable"]} == {"trivial"}
        assert {row["cost"]["cost_class"] for row in slow["models"] if row["applicable"]} == {"cheap"}
        assert fast["selection_digest"] == slow["selection_digest"]

    def test_report_is_strict_json(self):
        text = selection_report_json(selection_report(default_registry()))
        assert json.loads(text)["kind"] == "force-model-selection"

    def test_cost_class_boundaries(self):
        assert cost_class(9.9) == "trivial" and cost_class(10.0) == "cheap"
        assert cost_class(100.0) == "moderate" and cost_class(1000.0) == "expensive"

    def test_context_rejects_bad_input(self):
        with pytest.raises(Exception):
            SelectionContext(altitude_km=-5.0)
        with pytest.raises(Exception):
            SelectionContext(provides=("telepathy",))


class _ConstantBackend:
    """A fake EphemerisBackend that always delivers plausible metres: the
    foundation path E20-12 gated, without needing tudatpy on the test box."""

    backend_id = "e20-13-constant"
    frame = "J2000"
    center = "earth"
    length_unit = "m"
    coverage_mjd2000 = (-11000.0, 11000.0)
    fidelity = "high-fidelity"
    accuracy_note = "synthetic constant states: exercised as a contract backend"
    provenance = (DataSource(item="e20-13 fake states", provenance="derived",
                             source="tests/test_e20_13_foundation_model_selection.py",
                             accuracy="exact by construction"),)
    _STATES = {"sun": ((1.496e11, 0.0, 0.0), (0.0, 2.98e4, 0.0)),
               "moon": ((3.84e8, 0.0, 0.0), (0.0, 1.02e3, 0.0))}

    def state_at(self, body, t_mjd2000):
        position, velocity = self._STATES[str(body).lower()]
        return position, velocity


class TestFoundationSelection:
    def test_reference_third_bodies_select_with_backend_provenance(self):
        from orbitopt.environment.adapters import foundation_models

        registry = default_registry()
        for model in foundation_models(_ConstantBackend()):
            registry.register(model)
        report = selection_report(registry, SelectionContext())
        for body in ("sun", "moon"):
            row = _row(report, f"reference-third-body-{body}")
            assert row["applicable"], row["reasons"]
            assert row["provenance"]                      # backend disclosure, not asserted
            assert row["cost"]["us_per_eval"] > 0.0
            # an epoch outside the backend's coverage is refused, with a reason
        far = selection_report(registry, SelectionContext(epoch_mjd2000=12000.0), measure=False)
        assert not _row(far, "reference-third-body-sun")["applicable"]


def _legacy_document(enabled):
    registry = default_registry()
    return {"schema_version": "force-stack-1.0", "kind": "force-model-stack", "frame": "GCRS",
            "entries": [{"model": model_id, "enabled": model_id in enabled, "parameters": {}}
                        for model_id in registry.ids()]}


class TestLegacyConfigurationReplay:
    def test_a_hand_written_stack_document_replays_and_discloses(self, tmp_path):
        from orbitopt.environment import ForceModelStack

        registry = default_registry()
        enabled = sorted(GRAVITY + ("earth-drag-exponential",))
        document = _legacy_document(enabled)
        document_path = tmp_path / "legacy-force-stack.json"
        document_path.write_text(json.dumps(document), encoding="utf-8")

        reloaded = json.loads(document_path.read_text(encoding="utf-8"))
        stack = ForceModelStack.from_dict(registry, reloaded)
        assert [entry["model"] for entry in stack.to_dict()["entries"]
                if entry["enabled"]] == enabled
        report = selection_report(registry, SelectionContext(altitude_km=500.0), model_ids=enabled)
        assert [row["model_id"] for row in report["models"]] == enabled
        assert all(row["applicable"] for row in report["models"])

    def test_cli_select_replays_a_stored_stack(self, tmp_path, capsys):
        from orbitopt.cli import main
        from orbitopt.environment import ForceModelStack

        document = _legacy_document(GRAVITY)
        document_path = tmp_path / "plan.json"
        document_path.write_text(json.dumps(document), encoding="utf-8")
        main(["env", "select", "--stack", str(document_path), "--altitude-km", "500"])
        report = json.loads(capsys.readouterr().out)
        assert report["stack"]["enabled"] == sorted(GRAVITY)
        assert report["stack"]["digest"] == ForceModelStack.from_dict(
            default_registry(), document).canonical_digest()
        assert [row["model_id"] for row in report["models"]] == sorted(GRAVITY)

    def test_cli_select_reports_the_bare_registry(self, capsys):
        from orbitopt.cli import main

        main(["env", "select"])
        report = json.loads(capsys.readouterr().out)
        assert report["schema_version"] == SELECTION_SCHEMA_VERSION
        assert len(report["models"]) == len(default_registry())


class TestSealedPlanReplay:
    def test_replay_reports_that_the_sealed_models_still_hold(self, tmp_path):
        from orbitopt.viz.envcompare.compare import replay_experiment, run_experiment

        view = run_experiment(
            tmp_path, "e20-13 sealed", orbit=ORBIT, spacecraft=CRAFT,
            stacks=[{"label": "A", "enabled": sorted(GRAVITY)},
                    {"label": "B", "enabled": sorted(GRAVITY + ("earth-drag-harris-priester",))}],
            samples=24, revolutions=0.5)
        report = replay_experiment(view["directory"])
        assert report["consistent"]
        selection = report["selection"]
        assert selection["supported"]
        assert selection["context"]["altitude_km"] == pytest.approx(500.0)
        for stack in selection["stacks"]:
            assert stack["supported"]
            assert [model["model_id"] for model in stack["models"]] == sorted(
                GRAVITY + (("earth-drag-harris-priester",) if stack["label"] == "B" else ()))
        assert all(model["applicable"] for stack in selection["stacks"] for model in stack["models"])

    def test_cli_replay_prints_the_selection(self, tmp_path, capsys):
        from orbitopt.cli import main
        from orbitopt.viz.envcompare.compare import run_experiment

        view = run_experiment(tmp_path, "e20-13 cli", orbit=ORBIT, spacecraft=CRAFT,
                              stacks=[{"label": "A", "enabled": sorted(GRAVITY)},
                                      {"label": "B", "enabled": sorted(
                                          GRAVITY + ("sun-srp-cannonball",))}],
                              samples=24, revolutions=0.5)
        main(["env", "replay", view["directory"]])
        report = json.loads(capsys.readouterr().out)
        assert report["selection"]["supported"] and report["consistent"]


pytest.importorskip("PySide6")


@pytest.fixture
def qapp(monkeypatch):
    import os

    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


class TestWorkbenchDisclosure:
    def test_the_page_shows_applicability_cost_and_limits(self, qapp, tmp_path):
        from orbitopt.viz.envcompare.workspace import EnvironmentWorkspace

        ws = EnvironmentWorkspace(root=tmp_path)
        try:
            table = ws.selection_table
            registry = default_registry()
            assert table.rowCount() == len(registry) and table.columnCount() == 5
            assert [table.horizontalHeaderItem(c).text() for c in range(5)] == \
                ["model", "applies", "fidelity", "cost", "limits"]
            rows = {table.item(r, 0).text(): (table.item(r, 1).text(), table.item(r, 3).text(),
                                              table.item(r, 4).text())
                    for r in range(table.rowCount())}
            applies, cost, limits = rows["earth-j2"]
            assert applies == "yes" and "µs" in cost and "alt km" in limits
            assert "provenance" not in cost                      # provenance is a tooltip
            assert " — " in table.item(0, 0).toolTip()           # source per provenance item
            ws.altitude.setValue(3000.0)
            ws.altitude.editingFinished.emit()
            drag_applies = next(table.item(r, 1).text() for r in range(table.rowCount())
                                if table.item(r, 0).text() == "earth-drag-exponential")
            assert drag_applies.startswith("no")                 # outside the validity band
        finally:
            ws.shutdown()
