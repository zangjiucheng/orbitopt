"""Flight Lab replay: telemetry helpers, the Flight / Telemetry panels and a
run rendered in Mission Control's main view.

The telemetry/cache helpers are Qt-free and run on a base install. The panel
tests need PySide6 only (offscreen); the Mission Control test needs the VTK
view and is marked slow like the other window smoke tests."""
from __future__ import annotations

import os
import shutil
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest

from orbitopt.flightlab.contract import read_run, write_run
from orbitopt.flightlab.ui.telemetry import (
    build_telemetry_channels,
    channel_values_at,
    interpolated_value,
    load_run_scene,
)

RUN_FIXTURE = Path(__file__).parent / "data" / "flightlab" / "synthetic_run"
REPO = Path(__file__).resolve().parents[1]
OT_FIX = Path(__file__).parent / "fixtures" / "flightlab" / "opentsiolkovsky"
VEHICLE = REPO / "src" / "orbitopt" / "data" / "flightlab" / "vehicles" / "synthetic_two_stage.yaml"
TARGET = REPO / "src" / "orbitopt" / "data" / "flightlab" / "scenarios" / "leo_two_stage.yaml"
REQUIRED_CHANNELS = {"altitude", "speed", "dynamic_pressure", "g_load", "mass", "throttle", "engines_lit",
                     "propellant", "vertical_speed", "downrange", "grid_fins"}


def _copy_run(tmp_path):
    dest = tmp_path / "run"
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(RUN_FIXTURE, dest)
    return dest


def _channels():
    run = read_run(RUN_FIXTURE)
    return {channel.id: channel for channel in build_telemetry_channels(run)}


def test_replay_telemetry_exposes_required_channels():
    channels = _channels()
    assert set(channels) == REQUIRED_CHANNELS
    for channel in channels.values():
        assert channel.label
        assert channel.unit
        assert channel.series or channel.missing_reason


def test_replay_telemetry_derives_launch_trajectory_channels():
    channels = _channels()
    for channel_id in ("altitude", "speed", "dynamic_pressure", "g_load", "mass"):
        channel = channels[channel_id]
        assert channel.has_data, channel.missing_reason
        assert all(series.unit == channel.unit for series in channel.series)
        assert all(series.color for series in channel.series)


def test_replay_telemetry_interpolates_channel_values_at_time():
    channels = _channels()
    values = channel_values_at(channels["altitude"], 0.0)
    assert values
    series = channels["altitude"].series[0]
    mid = series.points[len(series.points) // 2]
    assert interpolated_value(series.points, mid[0]) == pytest.approx(mid[1])


def test_grid_fin_angles_survive_recovery_track_join_and_run_roundtrip(tmp_path):
    from orbitopt.flightlab.recovery.grid_fins import GridFinCommand, GridFinModel
    from orbitopt.flightlab.recovery.pipeline import _cut_at, _stack_tracks
    from orbitopt.flightlab.recovery.propagator import BoosterModel, BoosterState, propagate

    booster = BoosterModel.load(VEHICLE)
    booster = replace(booster, grid_fins=GridFinModel.from_mapping(
        {}, reference_area_m2=booster.reference_area_m2))
    state = BoosterState(t_s=0.0, epoch_utc=datetime(2026, 1, 1, tzinfo=timezone.utc),
                         frame="ECEF", position_m=(6_398_137.0, 0.0, 0.0),
                         velocity_m_s=(-150.0, 500.0, 0.0), mass_kg=65_000.0)
    entry = propagate(state, booster, None, 4.0, dt_s=0.25, sample_s=0.5,
                      aero_cmd=lambda _t, _state: GridFinCommand(30.0, -10.0))
    # Cut at an actual sample, then join a phase without fin telemetry.
    entry = _cut_at(entry, 2.0)
    handoff = replace(state, t_s=2.0, position_m=entry.position_ecef_m[-1],
                      velocity_m_s=entry.velocity_ecef_m_s[-1])
    terminal = propagate(handoff, booster, None, 4.0, dt_s=0.25, sample_s=0.5)
    merged = _stack_tracks(entry, terminal).to_body_track("ECEF")
    path = tmp_path / "fins-run"
    write_run(path, replace(read_run(RUN_FIXTURE), tracks=(merged,), events=()))
    channel = next(c for c in build_telemetry_channels(read_run(path)) if c.id == "grid_fins")
    assert len(channel.series) == 3
    for series, values in zip(channel.series, (entry.fin_delta_deg, entry.alpha_deg, entry.bank_deg),
                              strict=True):
        assert tuple(t for t, _ in series.points) == tuple(entry.times_s)
        assert tuple(value for _, value in series.points) == pytest.approx(values)
    assert max(entry.fin_delta_deg) > 0


def test_load_run_scene_uses_cached_scene_and_invalidates_on_touch(tmp_path, monkeypatch):
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("ORBITOPT_CACHE_DIR", str(cache_dir))
    run_dir = _copy_run(tmp_path)

    run, scene = load_run_scene(run_dir)
    assert run.run_id == scene["flightRun"]["runId"]
    assert scene["timeline"]["events"]
    assert scene["timeline"]["unitLabel"] == "seconds"
    first_files = list(cache_dir.rglob("*.json"))
    assert first_files

    manifest = run_dir / "manifest.json"
    stat = manifest.stat()
    os.utime(manifest, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    load_run_scene(run_dir)
    assert len(list(cache_dir.rglob("*.json"))) == 2


@pytest.fixture
def gate_b_run(monkeypatch, tmp_path):
    """A real Gate-B FlightRun from `simulate`, flown by the FL-004 CLI stub."""
    from orbitopt.flightlab.contract import load_target
    from orbitopt.flightlab.simulate import simulate

    cli = tmp_path / "otcli"
    shutil.copy(OT_FIX / "stub_cli.py", cli)
    cli.chmod(0o755)
    monkeypatch.setenv("ORBITOPT_OPENTSIOLKOVSKY", str(cli))
    monkeypatch.setenv("OT_STUB_FIXTURE", str(OT_FIX / "synthetic_out"))
    monkeypatch.setenv("OT_STUB_SRC", str(REPO / "src" / "orbitopt"))
    monkeypatch.setenv("ORBITOPT_CACHE_DIR", str(tmp_path / "cache"))
    out = tmp_path / "gate_b_run"
    simulate(load_target(TARGET), VEHICLE, out, timeout_s=60)
    return out


def test_gate_b_run_replays_telemetry_and_failed_checks(gate_b_run):
    run, scene = load_run_scene(gate_b_run)
    assert scene["timeline"]["events"]
    channels = {channel.id: channel for channel in build_telemetry_channels(run)}
    assert set(channels) == REQUIRED_CHANNELS
    for channel_id in ("altitude", "speed", "mass"):
        assert channels[channel_id].has_data, channels[channel_id].missing_reason
    # The stub vehicle inserts off-target by design: the page must have a
    # failed check with an explicit reason code to show in red.
    failed = [c for c in run.verification.checks if not c.passed]
    assert failed and all(c.reason_code for c in failed)


def _qt_app():
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_flight_panel_shows_launch_summary_events_and_red_checks(tmp_path, monkeypatch):
    """The Flight tab of a run: verdict badges, the launch summary, the key
    events with altitude/speed, and every failed check in red."""
    app = _qt_app()
    from PySide6.QtGui import QColor

    from orbitopt.flightlab.run_index import launch_summary
    from orbitopt.flightlab.ui.flight_panel import FlightRunPanel, load_flight_bundle
    from orbitopt.viz.theme import DANGER

    monkeypatch.setenv("ORBITOPT_CACHE_DIR", str(tmp_path / "cache"))
    run, scene = load_run_scene(RUN_FIXTURE)
    bundle, target, channels = load_flight_bundle(RUN_FIXTURE, run=run, scene=scene)
    panel = FlightRunPanel()
    panel.set_run(bundle, target, channels)
    app.processEvents()

    rows = {(r.section, r.label): r.value for r in launch_summary(bundle, target)}
    assert (rows[("Result", "Optimizer converged")], rows[("Result", "Physics")],
            rows[("Result", "Mission constraints")]) == ("PASS", "FAIL", "FAIL")
    assert DANGER.lower() in panel.summary.toHtml().lower()  # the FAIL verdicts are red
    text = panel.summary.toPlainText()
    for word in ("LAUNCH", "Liftoff (UTC)", "RESULT", "Insertion orbit", run.run_id):
        assert word in text, word
    assert panel.event_table.rowCount() == len(run.events) > 0
    titles = [panel.event_table.item(r, 1).text() for r in range(panel.event_table.rowCount())]
    assert "Liftoff" in titles or "Ignition" in titles

    seen = []
    panel.time_requested.connect(seen.append)
    last = panel.event_table.rowCount() - 1
    panel._event_clicked(last, 0)
    assert seen == [pytest.approx(panel.events[last].t_s)]
    panel.set_time(panel.events[last].t_s)
    assert panel.event_table.currentRow() == last

    failed = set()
    for row in range(panel.check_table.rowCount()):
        if panel.check_table.item(row, 1).text() == "FAIL":
            assert panel.check_table.item(row, 0).foreground().color() == QColor(DANGER)
            failed.add(panel.check_table.item(row, 0).text())
    assert "insertion_periapsis" in failed
    assert panel.reason_panel.entries

    panel.clear()
    assert panel.bundle is None and panel.event_table.rowCount() == 0


def test_telemetry_panel_follows_time_and_requests_seeks():
    _qt_app()
    from orbitopt.flightlab.ui.flight_panel import TELEMETRY_CHARTS, TelemetryPanel

    run = read_run(RUN_FIXTURE)
    panel = TelemetryPanel()
    assert set(panel.charts) == {cid for cid, _l, _u in TELEMETRY_CHARTS}
    assert REQUIRED_CHANNELS <= set(panel.charts)
    panel.set_channels(build_telemetry_channels(run), 0.0, 500.0)
    panel.set_time(123.0)
    assert all(chart._time == 123.0 for chart in panel.charts.values())
    seen = []
    panel.time_requested.connect(seen.append)
    panel.charts["altitude"].time_requested.emit(42.0)
    assert seen == [42.0]


def test_telemetry_plot_selection_compacts_and_persists(tmp_path):
    _qt_app()
    from PySide6.QtCore import QSettings

    from orbitopt.flightlab.ui.flight_panel import TelemetryPanel
    from orbitopt.flightlab.ui.telemetry import TelemetryChannel, TelemetrySeries

    path = str(tmp_path / "plots.ini")
    settings = QSettings(path, QSettings.IniFormat)
    panel = TelemetryPanel(settings=settings)
    assert not panel._plot_actions["grid_fins"].isEnabled()
    assert panel.charts["grid_fins"].isHidden()
    fin = TelemetrySeries("grid_fins", "Bank", "deg", "#4cc9f0", "booster", ((0.0, 1.0),))
    panel.set_channels((TelemetryChannel("grid_fins", "Grid Fins", "deg", series=(fin,)),), 0.0, 1.0)
    assert panel._plot_actions["grid_fins"].isEnabled()
    assert not panel.charts["grid_fins"].isHidden()
    actions = {action.text(): action for action in panel.plots_button.menu().actions()}
    assert actions["Altitude"].isChecked()
    actions["Altitude"].trigger()
    assert panel.charts["altitude"].isHidden()
    grid = panel.widget().layout()
    assert grid.itemAtPosition(0, 0).widget() is panel.charts["speed"]
    settings.sync()

    restored = TelemetryPanel(settings=QSettings(path, QSettings.IniFormat))
    assert restored.charts["altitude"].isHidden()
    restored.set_time(42.0)
    for action in restored.plots_button.menu().actions():
        if action.isChecked():
            action.trigger()
    assert all(chart.isHidden() for chart in restored.charts.values())
    assert not restored._empty.isHidden()
    restored.plots_button.menu().actions()[-1].trigger()
    # plots that need data the run does not carry (grid fins, the rendezvous relative-state series) stay hidden
    from orbitopt.flightlab.ui.flight_panel import _DATA_GATED_PLOTS

    assert all(chart.isHidden() == (channel_id in _DATA_GATED_PLOTS)
               for channel_id, chart in restored.charts.items())
    assert restored.charts["altitude"]._time == 42.0
    assert restored._empty.isHidden()


@pytest.mark.slow
def test_mission_control_renders_a_flight_run_like_a_mission(tmp_path, monkeypatch):
    """Flight Lab mode: a run found on disk loads into the main 3D view and
    timeline (no separate replay page), with the Flight and Telemetry tabs;
    back in Missions they go away."""
    pytest.importorskip("pyvista")
    pytest.importorskip("pyvistaqt")
    app = _qt_app()
    import time as _time

    from PySide6.QtCore import QSettings

    from orbitopt.viz.app import MissionControlWindow

    monkeypatch.setenv("ORBITOPT_CACHE_DIR", str(tmp_path / "cache"))
    runs = tmp_path / "runs"
    shutil.copytree(RUN_FIXTURE, runs / "demo-run")
    monkeypatch.setenv("ORBITOPT_FLIGHT_RUNS", str(runs))
    (tmp_path / "cwd").mkdir()
    monkeypatch.chdir(tmp_path / "cwd")  # a ./runs of the checkout is not ours
    # the nav's saved folders: a scratch file, never the user's real settings
    import orbitopt.flightlab.ui.nav as nav_mod
    import orbitopt.flightlab.ui.flight_panel as flight_panel_mod
    ini = str(tmp_path / "settings.ini")
    monkeypatch.setattr(nav_mod, "QSettings", lambda *a, **k: QSettings(ini, QSettings.IniFormat))
    monkeypatch.setattr(flight_panel_mod, "QSettings", lambda *a, **k: QSettings(ini, QSettings.IniFormat))

    def pump(cond, timeout=60.0):
        end = _time.monotonic() + timeout
        while not cond() and _time.monotonic() < end:
            app.processEvents()
            _time.sleep(0.01)
        assert cond()

    window = MissionControlWindow(initial_workspace="missions")
    window.show()
    try:
        pump(lambda: not window._loading)
        assert window.flightlab_nav.run_paths() == [str(runs / "demo-run")]
        window.sidebar.set_mode(window.sidebar.FLIGHTLAB)
        pump(lambda: not window._loading and window.flight_panel.bundle is not None)
        assert window.center_stack.currentIndex() == 0          # the mission view itself
        assert window.right_tabs.currentWidget() is window.flight_panel
        assert window.right_tabs.indexOf(window.inspector) == -1
        assert window.right_tabs.indexOf(window.verification_panel) >= 0
        assert window.chart_panel.currentWidget() is window.telemetry_panel
        assert window.telemetry_panel.plots_button.isVisible()
        assert window.telemetry_panel.plots_button.parentWidget().layout().contentsMargins().right() == 8
        assert window.state.timeline is not None and window.timeline_bar.isVisible()
        assert window.body_strip.isVisible()
        # Leave room for native macOS widget metrics while still exercising a
        # genuinely short window. Flush the workspace's queued layout first.
        app.processEvents()
        # a CI display is shorter than a desktop (the macOS runner clamps the window to 656 px, whatever the
        # screen's reported geometry): ask for 680 and take whatever short height the platform gives, never taller
        compact_height = 680
        window.resize(1200, compact_height)
        window.center_splitter.setSizes([300, 220])
        app.processEvents()
        assert window.height() <= compact_height
        compact_height = window.height()
        assert window.timeline_bar.mapTo(window, window.timeline_bar.rect().bottomLeft()).y() < window.height()
        telemetry = window.telemetry_panel
        assert telemetry.verticalScrollBar().maximum() > 0
        last_chart = telemetry.charts["downrange"]
        telemetry.ensureWidgetVisible(last_chart)
        assert telemetry.verticalScrollBar().value() > 0
        assert last_chart.mapTo(telemetry.viewport(), last_chart.rect().center()).y() < telemetry.viewport().height()
        from PySide6.QtCore import QPoint, Qt
        from PySide6.QtTest import QTest
        splitter = window.center_splitter
        handle = splitter.handle(1)
        splitter.setSizes([1000, 1])
        assert splitter.sizes()[1] < window.body_strip.height() + 140
        for offset in (-35, 20):
            grip = handle.mapTo(window, handle.rect().center())
            assert window.childAt(grip) is handle
            plot_height = splitter.sizes()[1]
            QTest.mousePress(window.windowHandle(), Qt.LeftButton, pos=grip)
            QTest.mouseMove(window.windowHandle(), grip + QPoint(0, offset))
            QTest.mouseRelease(window.windowHandle(), Qt.LeftButton, pos=grip + QPoint(0, offset))
            app.processEvents()
            assert splitter.sizes()[1] == plot_height - offset
        assert set(window.body_strip.buttons) == {b["id"] for b in window.state.scene["bodies"]}
        window.body_strip.buttons["earth"].click()
        app.processEvents()  # queued initial framing must not override the click
        assert window.state.selected_body_id == "earth" and window._tracking
        assert window.right_tabs.currentWidget() is window.flight_panel
        assert window._lock_reference_body_id is None  # face lock stays off until picked
        t = window.flight_panel.events[-1].t_s
        window.flight_panel._event_clicked(window.flight_panel.event_table.rowCount() - 1, 0)
        assert window.state.time == pytest.approx(t)

        window.sidebar.set_mode(window.sidebar.MISSIONS)
        pump(lambda: not window._loading)
        assert window.right_tabs.indexOf(window.flight_panel) < 0
        assert window.right_tabs.indexOf(window.inspector) >= 0
        assert window.chart_panel.indexOf(window.telemetry_panel) < 0
        assert not window.telemetry_panel.plots_button.isVisible()
    finally:
        window.close()
        app.processEvents()
