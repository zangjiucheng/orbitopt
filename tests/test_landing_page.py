"""Landing Page & lazy 3D/VTK startup tests.

Verifies that launching Mission Control opens immediately on the pure-Qt
Landing Page without importing PyVista / VTK / pyvistaqt, without spawning a
compute worker, and that non-3D workspaces (Optimize, Robust, Vehicles,
Compare) stay VTK-free while quick-launch buttons route to the right views.
"""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

pytest.importorskip("PySide6")


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_cold_startup_does_not_import_vtk_or_pyvista(tmp_path):
    """In a fresh interpreter, opening the window on Home must import none of
    pyvista, pyvistaqt, or vtk and start no compute worker."""
    script = (
        "import sys\n"
        "from PySide6.QtWidgets import QApplication\n"
        "from orbitopt.viz.app import MissionControlWindow\n"
        "app = QApplication([])\n"
        "w = MissionControlWindow()\n"
        "w.show()\n"
        "app.processEvents()\n"
        "bad = [m for m in ('pyvista', 'pyvistaqt', 'vtk', 'vtkmodules') if m in sys.modules]\n"
        "assert not bad, f'eagerly imported 3D modules: {bad}'\n"
        "assert not w.viewport_ready\n"
        "assert not w._loading\n"
        "assert w._compute_pool.worker_pids() == []\n"
        "assert w.workspace_bar.workspace == 'home'\n"
        "w.close()\n"
    )
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["ORBITOPT_FLIGHT_RUNS"] = str(tmp_path / "none")
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_landing_page_routes_non_3d_workspaces_without_vtk(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings

    import orbitopt.flightlab.ui.nav as nav_mod
    from orbitopt.viz.app import MissionControlWindow
    from orbitopt.viz.workspace_nav import COMPARE, HOME, OPTIMIZE, ROBUST, VEHICLES

    monkeypatch.setenv("ORBITOPT_FLIGHT_RUNS", str(tmp_path / "none"))
    monkeypatch.chdir(tmp_path)
    ini = str(tmp_path / "settings.ini")
    monkeypatch.setattr(nav_mod, "QSettings", lambda *a, **k: QSettings(ini, QSettings.IniFormat))

    window = MissionControlWindow()
    window.resize(1360, 820)
    window.show()
    qapp.processEvents()
    try:
        lp = window.landing_page
        assert window.workspace_bar.workspace == HOME
        assert not window.viewport_ready
        assert "STANDBY" in lp.engine_badge.text()
        assert len(lp.mission_buttons) == window.sidebar.count()

        # Enter pure-Qt workspaces directly from the Landing Page sub-buttons.
        lp.sub_buttons[VEHICLES].click()
        qapp.processEvents()
        assert window.workspace_bar.workspace == VEHICLES
        assert window.center_stack.currentWidget() is window.vehicle_page
        assert not window.viewport_ready

        window.workspace_bar.home_button.click()
        qapp.processEvents()
        assert window.workspace_bar.workspace == HOME
        assert window._root_stack.currentWidget() is lp

        lp.sub_buttons[COMPARE].click()
        qapp.processEvents()
        assert window.workspace_bar.workspace == COMPARE
        assert window.center_stack.currentWidget() is window.flightlab_compare
        assert not window.viewport_ready

        window._show_home()
        qapp.processEvents()
        lp.sub_buttons[OPTIMIZE].click()
        qapp.processEvents()
        assert window.workspace_bar.workspace == OPTIMIZE
        assert window.center_stack.currentWidget() is window.optimize_host
        assert not window.viewport_ready

        window._show_home()
        qapp.processEvents()
        lp.sub_buttons[ROBUST].click()
        qapp.processEvents()
        assert window.workspace_bar.workspace == ROBUST
        assert window.center_stack.currentWidget() is window.robust_host
        assert not window.viewport_ready
    finally:
        window.close()


def test_landing_page_renders_all_hover_modes_offscreen(qapp):
    from PySide6.QtWidgets import QWidget

    from orbitopt.viz.landing import LandingPage

    # The page is a child widget, as in the app. The window system may shrink
    # a top-level window to the screen (macOS does, and its CI screen is only
    # 1024 px wide) but leaves a child at the size it was given.
    host = QWidget()
    host.resize(1024, 656)
    page = LandingPage(host, animated=False)
    page.set_missions([("solar-system", "Solar System"), ("artemis2", "Artemis II — Free Return")])
    page.set_counts(missions=2, runs=3, vehicles=4)
    page.resize(1360, 820)
    host.show()
    qapp.processEvents()
    try:
        for mode in ("overview", "missions", "flightlab", "optimize"):
            page._on_card_hovered(mode, True)
            qapp.processEvents()
            pixmap = page.grab()
            assert pixmap.width() == 1360 and pixmap.height() == 820
        page.set_engine_ready(True)
        assert "READY" in page.engine_badge.text()
    finally:
        host.close()


def test_focusing_the_mission_list_does_not_open_a_mission(qapp):
    """On macOS the focus leaving the Landing Page lands on the mission list.
    Only a choice (here the Down key) may load a mission."""
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QFocusEvent
    from PySide6.QtTest import QTest

    from orbitopt.viz.sidebar import MissionSidebar

    sidebar = MissionSidebar()
    opened = []
    sidebar.mission_activated.connect(lambda key, _label: opened.append(key))
    sidebar.add_mission("first", "First", "")
    sidebar.add_mission("second", "Second", "")
    sidebar.show()
    try:
        qapp.sendEvent(sidebar.mission_list, QFocusEvent(QEvent.FocusIn, Qt.TabFocusReason))
        assert opened == []
        QTest.keyClick(sidebar.mission_list, Qt.Key_Down)
        assert opened == ["first"]
    finally:
        sidebar.close()
