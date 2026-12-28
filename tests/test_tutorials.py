"""Interactive tutorials across Mission Control workspaces (offscreen Qt tests)."""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("PySide6")

from orbitopt.solve.tour import TourQuestion  # noqa: E402
from orbitopt.viz.research.mission import ARRIVAL, ASCENT, LAUNCH, ROUTE  # noqa: E402
from orbitopt.viz.research.runs import Answer, State  # noqa: E402
from orbitopt.viz.tutorials import TUTORIAL_CATALOG  # noqa: E402
from orbitopt.viz.workspace_nav import ENVIRONMENTS, MISSIONS, MULTIBODY, OPTIMIZE  # noqa: E402


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings

    import orbitopt.flightlab.ui.nav as nav_mod
    from orbitopt.viz.app import MissionControlWindow

    monkeypatch.setenv("ORBITOPT_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("ORBITOPT_FLIGHT_RUNS", str(tmp_path / "flights"))
    monkeypatch.setenv("ORBITOPT_EARTH_TILES", "off")
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    ini = str(tmp_path / "settings.ini")
    monkeypatch.setattr(nav_mod, "QSettings", lambda *a, **k: QSettings(ini, QSettings.IniFormat))
    monkeypatch.setattr("PySide6.QtCore.QSettings", lambda *a, **k: QSettings(ini, QSettings.IniFormat))

    win = MissionControlWindow()
    win.show()
    qapp.processEvents()
    try:
        yield win
    finally:
        win.research_page.script_page.script.discard()
        win.research_page.script_page._mark_clean()
        if win.viewport_ready:
            win.plotter.close()
        win.close()
        qapp.processEvents()


def _synthetic_scene() -> dict:
    return {
        "schemaVersion": "1.0",
        "title": "Synthetic Earth-Mars Test",
        "subtitle": "Two-body synthetic scene for tutorial tests",
        "distanceUnit": "km",
        "units": {"length": "km", "time": "days"},
        "timeline": {
            "min": 0.0,
            "max": 100.0,
            "default": 0.0,
            "unitLabel": "days",
            "events": [
                {"time": 0.0, "label": "Departure"},
                {"time": 50.0, "label": "Midcourse"},
                {"time": 100.0, "label": "Arrival"},
            ],
        },
        "bodies": [
            {
                "id": "sun",
                "name": "Sun",
                "role": "star",
                "color": "#ffd27d",
                "radius": 696340.0,
                "position": [0.0, 0.0, 0.0],
            },
            {
                "id": "probe",
                "name": "Probe",
                "role": "spacecraft",
                "color": "#a6c8ff",
                "radius": 1000.0,
                "trajectory": {
                    "times": [0.0, 50.0, 100.0],
                    "positions": [[1.5e8, 0.0, 0.0], [0.0, 1.8e8, 0.0], [-2.2e8, 0.0, 0.0]],
                },
            },
        ],
    }


def _solved_earth_mars_answer(directory: Path) -> Answer:
    question = TourQuestion(("earth", "mars"), "2028-10-01", "2029-03-01", effort="quick").to_dict()
    record = {
        "directory": str(directory),
        "question": question,
        "seeds": [{"valid": True, "objective_m_s": 4046.0}],
        "check": {
            "reflight": {"result": "passed", "measures": [], "failures": []},
            "planets": {"result": "passed", "source": "INPOP19a", "reason": "", "encounters": []},
        },
        "answer": {
            "route": {
                "total_dv_m_s": 4046.0,
                "flight_days": 302.0,
                "events": [
                    {"date": "2028-11-25", "kind": "launch", "planet": "earth", "burn_m_s": 3010.0},
                    {"date": "2029-09-23", "kind": "arrival", "planet": "mars", "burn_m_s": 1036.0,
                     "orbit_km": [400.0, 44500.0]},
                ],
            },
            "agreement": {"text": "8 of 8 searches agreed within 1%.", "close": 8, "valid": 8, "seeds": 8,
                          "best_m_s": 4046.0, "worst_m_s": 4048.0, "median_m_s": 4047.0},
            "not_modelled": ["Continuous thrust"],
        },
    }
    return Answer(
        directory=directory,
        state=State.FINISHED,
        started=1.0,
        active=2.0,
        record=record,
        launches={"launches": [], "options": None},
        reliability={"state": "none", "record": None},
        arrival={"state": "none", "record": None, "spacecraft": {}},
    )


def test_menu_and_palette_register_all_tutorials_and_mutually_exclude(window, qapp):
    assert tuple(window.tutorial_actions) == tuple(e.id for e in TUTORIAL_CATALOG)
    assert window.tutorial_action is window.tutorial_actions["first_tour"]

    window._open_palette()
    window.palette.query.setText("tutorial")
    labels = [window.palette.results.item(i).text() for i in range(window.palette.results.count())]
    assert len(labels) == len(TUTORIAL_CATALOG)
    assert "First tour to Mars" in labels[0]
    window.palette.close()

    # Starting FirstTour then switching to another tutorial hides FirstTour; switching back closes banner.
    window.tutorial_action.trigger()
    assert window.research_page.tutorial.isVisible() and window.tutorial_banner.isHidden()
    window.tutorial_actions["environment"].trigger()
    assert window.research_page.tutorial.isHidden() and window.tutorial_banner.active_id == "environment"
    window.tutorial_action.trigger()
    assert window.tutorial_banner.active_id is None and window.tutorial_banner.isHidden()
    assert window.research_page.tutorial.isVisible()
    window.research_page.tutorial.dismiss.click()


def test_view_3d_tutorial_checks_real_controls(window, qapp):
    pytest.importorskip("pyvista")
    pytest.importorskip("pyvistaqt")

    # Put window in Missions workspace with a lightweight synthetic scene (no heavy compute).
    window._leave_home()
    window.sidebar.set_mode(window.sidebar.MISSIONS)
    window._show_view()
    window.state.set_scene(_synthetic_scene())
    window.state.select_body(None)
    qapp.processEvents()

    window.tutorial_actions["view_3d"].trigger()
    banner = window.tutorial_banner
    assert banner.isVisible() and banner.active_id == "view_3d" and banner.step == 0

    # Step 1: requires selecting a body
    banner.next_button.click()
    assert banner.feedback.isVisible() and banner.step == 0
    window.state.select_body("probe")
    banner.next_button.click()
    assert banner.step == 1

    # Step 2: requires tracking or camera preset
    banner.next_button.click()
    assert banner.feedback.isVisible() and banner.step == 1
    window.track_btn.setChecked(True)
    banner.next_button.click()
    assert banner.step == 2

    # Step 3: requires moving mission time
    banner.next_button.click()
    assert banner.feedback.isVisible() and banner.step == 2
    window.state.set_time(25.0)
    banner.next_button.click()
    assert banner.step == 3

    # Step 4: requires timeline zoom or time warp change
    banner.next_button.click()
    assert banner.feedback.isVisible() and banner.step == 3
    window.timeline_bar.step_warp(+1)
    banner.next_button.click()
    assert banner.step == 4

    # Back works and Finish closes without resetting scene
    banner.back.click()
    assert banner.step == 3
    banner.next_button.click()
    assert banner.step == 4 and banner.next_button.text() == "Finish"
    banner.next_button.click()
    assert banner.isHidden() and window.state.time == pytest.approx(25.0)


def test_mission_workflow_tutorial_guides_launch_ascent_arrival(window, qapp, tmp_path):
    page = window.research_page
    submitted: list[str] = []
    page.answer.launch_requested.connect(lambda _: submitted.append("launch"))
    page.answer.fly_requested.connect(lambda _: submitted.append("ascent"))
    page.answer.assess_requested.connect(lambda _: submitted.append("reliability"))
    page.answer.arrive_requested.connect(lambda _: submitted.append("arrival"))

    answer = _solved_earth_mars_answer(tmp_path / "mars-tour")
    page.answer.show_answer(answer)
    page.stack.setCurrentWidget(page._answer_page)
    page.answer.open_step(ROUTE)

    window.tutorial_actions["mission_workflow"].trigger()
    banner = window.tutorial_banner
    assert banner.active_id == "mission_workflow" and banner.step == 0

    # Step 1: blocks on Route, passes on Launch
    banner.next_button.click()
    assert banner.feedback.isVisible() and banner.step == 0
    page.answer.open_step(LAUNCH)
    banner.next_button.click()
    assert banner.step == 1

    # Step 2: Launch settings valid, never runs launch
    banner.next_button.click()
    assert banner.step == 2

    # Step 3: blocks until Ascent opened
    banner.next_button.click()
    assert banner.feedback.isVisible() and banner.step == 2
    page.answer.open_step(ASCENT)
    banner.next_button.click()
    assert banner.step == 3

    # Step 4: blocks until Arrival opened
    banner.next_button.click()
    assert banner.feedback.isVisible() and banner.step == 3
    page.answer.open_step(ARRIVAL)
    banner.next_button.click()
    assert banner.step == 4

    # Step 5: Finish closes cleanly without submitting any mission computation
    banner.next_button.click()
    assert banner.isHidden() and not submitted


def test_optimize_tutorial_walks_offline_compile_and_cleanup(window, qapp):
    window.tutorial_actions["optimize"].trigger()
    banner = window.tutorial_banner
    assert banner.active_id == "optimize" and window._current_workspace() == OPTIMIZE

    ws = window.optimize_workspace
    if ws.session is None:
        # Missing optional agent extras still shows a clean single-step install guide.
        assert banner.step_count == 1
        banner.next_button.click()
        assert banner.isHidden()
        return

    from orbitopt.viz.optimize.session import Phase

    session = ws.session
    before_listeners = len(session._listeners)
    assert banner.step == 0

    # Step 1: blocks with empty statement, passes after choosing bundled example
    banner.next_button.click()
    assert banner.feedback.isVisible() and banner.step == 0
    session.select_example("halfplane")
    banner.next_button.click()
    assert banner.step == 1

    # Step 2: blocks before compile, passes after synchronous offline mock compile
    banner.next_button.click()
    assert banner.feedback.isVisible() and banner.step == 1
    job = session.compile()
    session.job_finished(job, job())
    assert session.draft is not None and session.draft.valid
    banner.next_button.click()
    assert banner.step == 2

    # Step 3: valid Problem passes
    banner.next_button.click()
    assert banner.step == 3

    # Step 4: preview advances without running solve
    assert banner.next_button.text() == "Preview verification guide"
    banner.next_button.click()
    assert banner.step == 4 and session.phase == Phase.EDITING

    # Finish unsubscribes tutorial listener cleanly
    banner.next_button.click()
    assert banner.isHidden() and len(session._listeners) == before_listeners - 1


def test_optimize_tutorial_handles_missing_agent_extras(window, qapp):
    with patch("orbitopt.viz.optimize.backend.missing_extras", return_value=["scipy"]):
        window.tutorial_actions["optimize"].trigger()
        banner = window.tutorial_banner
        assert banner.active_id == "optimize" and banner.step_count == 1
        assert ".[agent]" in banner.body.text()
        banner.next_button.click()
        assert banner.isHidden()


def test_chat_tutorial_checks_script_connections_and_handoff(window, qapp):
    window.tutorial_actions["chat"].trigger()
    banner = window.tutorial_banner
    page = window.research_page
    assert banner.active_id == "chat" and page.stack.currentWidget() is page.script_page

    # Step 1: invalid YAML blocks, valid YAML passes
    good_text = page.script_page.script.edit.toPlainText()
    page.script_page.script.edit.setPlainText("script: orbitopt.research/1\nnot_a_task: true\n")
    banner.next_button.click()
    assert banner.feedback.isVisible() and banner.step == 0
    page.script_page.script.edit.setPlainText(good_text)
    banner.next_button.click()
    assert banner.step == 1

    # Step 2: blocks until Preferences dialog opens
    banner.next_button.click()
    if window.optimize_workspace is None or window.optimize_workspace.session is not None:
        assert banner.feedback.isVisible() and banner.step == 1
        window._open_preferences()
        qapp.processEvents()
        window.preferences.close()
        banner.next_button.click()
    assert banner.step == 2

    # Step 3 -> 4: clicking Review and start auto-advances and loads the task form without starting work
    page.script_page.review_button.click()
    qapp.processEvents()
    assert banner.step == 3 and page.stack.currentWidget() is not page.script_page
    banner.next_button.click()
    assert banner.isHidden() and not page._jobs


def test_environment_tutorial_checks_stacks_and_never_runs(window, qapp):
    window.tutorial_actions["environment"].trigger()
    banner = window.tutorial_banner
    ws = window.environment_workspace
    assert banner.active_id == "environment" and window._current_workspace() == ENVIRONMENTS

    # Make Stack A and B identical -> Step 1 rejects identical stacks
    saved_checks = {key: box.isChecked() for key, box in ws._stack_checks.items()}
    for (model_id, stack), box in ws._stack_checks.items():
        if stack == "B":
            box.setChecked(saved_checks[(model_id, "A")])
    banner.next_button.click()
    assert banner.feedback.isVisible() and banner.step == 0

    # Restore differing stacks -> Step 1 & 2 pass
    for key, val in saved_checks.items():
        ws._stack_checks[key].setChecked(val)
    banner.next_button.click()
    assert banner.step == 1
    banner.next_button.click()
    assert banner.step == 2

    # Step 3 auto-advances on experiment_ready (or via Preview result tabs)
    ws.experiment_ready.emit()
    assert banner.step == 3
    banner.next_button.click()
    assert banner.isHidden() and ws._thread is None


def test_multibody_tutorial_checks_spec_and_never_runs(window, qapp):
    window.tutorial_actions["multibody"].trigger()
    banner = window.tutorial_banner
    ws = window.multibody_workspace
    assert banner.active_id == "multibody" and window._current_workspace() == MULTIBODY

    # Invalid custom system blocks Step 1
    ws.preset.setCurrentText("custom…")
    ws.custom_gm1.setText("-10")
    banner.next_button.click()
    assert banner.feedback.isVisible() and banner.step == 0

    # Valid preset passes Step 1 & 2
    ws.preset.setCurrentIndex(0)
    banner.next_button.click()
    assert banner.step == 1
    banner.next_button.click()
    assert banner.step == 2

    # Step 3 auto-advances on study_ready
    ws.study_ready.emit()
    assert banner.step == 3
    banner.next_button.click()
    assert banner.isHidden() and ws._thread is None
