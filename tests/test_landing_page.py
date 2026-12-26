"""The home page and lazy 3D/VTK startup.

Mission Control opens on the pure-Qt Research page without importing PyVista /
VTK / pyvistaqt and without a compute worker. The Advanced menu leads to every
workspace, and those without a 3D view (Optimize, Vehicles, Compare)
stay VTK-free.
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
    """In a fresh interpreter, opening the window on Research must import none of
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


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings

    import orbitopt.flightlab.ui.nav as nav_mod
    from orbitopt.viz.app import MissionControlWindow

    monkeypatch.setenv("ORBITOPT_FLIGHT_RUNS", str(tmp_path / "none"))
    monkeypatch.chdir(tmp_path)
    ini = str(tmp_path / "settings.ini")
    monkeypatch.setattr(nav_mod, "QSettings", lambda *a, **k: QSettings(ini, QSettings.IniFormat))

    window = MissionControlWindow()
    window.show()
    qapp.processEvents()
    yield window
    window.close()


def test_advanced_leads_to_every_workspace_and_research_is_home(qapp, window):
    from orbitopt.viz.workspace_nav import COMPARE, HOME, OPTIMIZE, PARENT, VEHICLES, WORKSPACES

    bar = window.workspace_bar
    assert bar.workspace == HOME and bar.research_button.isChecked() and not bar.advanced_button.isChecked()
    assert window._root_stack.currentWidget() is window.research_page and not window.viewport_ready
    assert window.minimumSizeHint().width() <= 1280   # the hidden workspaces do not force a wider window
    menu = [action.text() for action in bar.advanced_button.menu().actions()]
    assert menu == [label for _key, label, _tip in WORKSPACES] and len(menu) == 4
    palette = {(item.kind, item.label) for item in window._palette_items()}
    assert {("Workspace", label) for label in ("Research", *menu)} <= palette

    pages = {VEHICLES: window.vehicle_page, COMPARE: window.flightlab_compare,
             OPTIMIZE: window.optimize_host}
    for key, page in pages.items():
        window._on_workspace(key)
        qapp.processEvents()
        assert bar.workspace == key and window.center_stack.currentWidget() is page
        under_research = PARENT.get(key) == HOME
        assert bar.research_button.isChecked() is under_research
        assert bar.advanced_button.isChecked() is not under_research
        assert not window.viewport_ready
        assert window.back_button.isVisibleTo(window) is (key in PARENT)
        if key in PARENT:
            window.back_button.click()
            assert bar.workspace == PARENT[key]
        bar.research_button.click()
        qapp.processEvents()
        assert bar.workspace == HOME and window._root_stack.currentWidget() is window.research_page


def test_robust_in_the_palette_opens_the_uncertainty_of_the_problem(window):
    from orbitopt.viz.workspace_nav import OPTIMIZE

    next(item for item in window._palette_items() if item.label == "Robust").action()
    assert window.workspace_bar.workspace == OPTIMIZE
    page = window.optimize_workspace
    assert page.editors.currentWidget() is page._pages["uncertainty"]


def test_the_number_keys_still_open_the_workspaces(window):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest

    from orbitopt.viz.workspace_nav import HOME, OPTIMIZE

    window.activateWindow()
    if not QTest.qWaitForWindowActive(window, 5000):
        pytest.skip("this window system does not activate the window, and shortcuts need that")
    QTest.keyClick(window, Qt.Key_2, Qt.ControlModifier)
    assert window.workspace_bar.workspace == OPTIMIZE
    QTest.keyClick(window, Qt.Key_0, Qt.ControlModifier)
    assert window.workspace_bar.workspace == HOME


def test_focusing_the_mission_list_does_not_open_a_mission(qapp):
    """On macOS the focus leaving the home page lands on the mission list.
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
