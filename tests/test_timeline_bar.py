"""TimelineBar readouts follow the loaded scene."""
from __future__ import annotations

import pytest

pytest.importorskip("PySide6")


def _scene(ref_et=None):
    timeline = {"min": 0.0, "max": 4.0, "unitLabel": "days", "events": []}
    if ref_et is not None:
        timeline["referenceEpochEt"] = ref_et
    return {"id": "t", "title": "T", "distanceUnit": "km", "bodies": [], "timeline": timeline}


def test_date_readout_is_cleared_for_a_timeline_without_an_epoch():
    """GOES has no calendar epoch: switching to it from a mission that has one
    used to leave the previous mission's date on screen."""
    from PySide6.QtWidgets import QApplication

    from orbitopt.viz.state import MissionState
    from orbitopt.viz.timeline_bar import TimelineBar

    QApplication.instance() or QApplication([])
    state = MissionState()
    bar = TimelineBar(state)
    state.set_scene(_scene(ref_et=838814469.0))
    assert bar.date_label.text().endswith("UTC")
    state.set_scene(_scene())
    assert bar.date_label.text() == ""
    state.set_time(2.0)
    assert bar.date_label.text() == "" and bar.met_edit.text() == "T+2d 00:00:00"


def test_warp_is_ksp_style_real_time_multiplier():
    from orbitopt.viz.timeline_bar import (
        WARP_LEVELS,
        format_rate,
        format_warp,
        slider_from_warp,
        step_warp,
        timeline_unit_seconds,
        warp_from_slider,
    )

    # 1x is real time; the range reaches from slow motion to interplanetary cruise.
    assert WARP_LEVELS[0] == 0.1 and 1.0 in WARP_LEVELS and WARP_LEVELS[-1] == 1.0e7
    assert format_warp(1.0) == "1×" and format_warp(1000.0) == "1,000×"
    assert format_warp(100_000.0) == "100k×" and format_warp(1.0e7) == "10M×"
    assert format_rate(1.0) == "1 s/s" and format_rate(1000.0) == "16.7 min/s" and format_rate(86400.0) == "1 d/s"
    # KSP keys step between levels, also from an in-between value.
    assert step_warp(1.0, +1) == 5.0 and step_warp(1.0, -1) == 0.1
    assert step_warp(1500.0, +1) == 10_000.0 and step_warp(1500.0, -1) == 1_000.0
    assert step_warp(1.0e7, +1) == 1.0e7  # clamps at the top
    for w in (0.1, 3.7, 1234.0, 1.0e7):
        assert warp_from_slider(slider_from_warp(w)) == pytest.approx(w, rel=0.01)
    assert timeline_unit_seconds("days") == 86400.0 and timeline_unit_seconds("hours") == 3600.0
    assert timeline_unit_seconds(None) == 86400.0


def test_timeline_bar_opens_at_real_time_and_steps():
    from PySide6.QtWidgets import QApplication

    from orbitopt.viz.state import MissionState
    from orbitopt.viz.timeline_bar import TimelineBar

    QApplication.instance() or QApplication([])
    state = MissionState()
    bar = TimelineBar(state)
    bar.set_warp(10_000.0)
    state.set_scene(_scene())  # 4 days: every scene opens at real time
    assert bar.warp == 1.0 and bar.real_time_btn.isChecked()
    assert bar.speed_value_label.text() == "1× · 1 s/s"
    bar.step_warp(+1)
    assert bar.warp == 5.0 and bar.speed_value_label.text().startswith("5×")


def test_typing_a_time_jumps_there_and_the_track_zooms_and_follows():
    from PySide6.QtWidgets import QApplication

    from orbitopt.viz.state import MissionState
    from orbitopt.viz.timeline_bar import TimelineBar

    app = QApplication.instance() or QApplication([])
    state = MissionState()
    bar = TimelineBar(state)
    bar.resize(1000, 140)
    bar.show()
    scene = _scene(ref_et=838814469.0)
    scene["timeline"]["events"] = [{"time": 1.0, "label": "Burn", "vector": {"deltaV": [0.0, 0.01, 0.0]}},
                                   {"time": 1.0 + 30.0 / 86400.0, "label": "Note"}]
    state.set_scene(scene)
    app.processEvents()
    track = bar.track
    assert track.window.is_fit and bar.zoom_label.text() == "4 d"

    bar.met_edit.setText("T+1d 06:00:00")
    bar.met_edit.returnPressed.emit()
    assert state.time == pytest.approx(1.25)
    bar.met_edit.setText("-6h")  # relative to now
    bar.met_edit.returnPressed.emit()
    assert state.time == pytest.approx(1.0)
    bar.met_edit.setText("not a time")
    bar.met_edit.returnPressed.emit()
    assert state.time == pytest.approx(1.0) and bar.met_edit.property("invalid") is True
    # Focus alone (no typing) doesn't freeze the readout: the macOS CI runners
    # left focus in the box, and time moved under a stale "T+0:00:00".
    bar.met_edit.setFocus()
    bar.met_edit.setModified(False)
    state.set_time(2.0)
    assert bar.met_edit.text() == "T+2d 00:00:00"

    # Zoom in on the playhead: the ruler, step and readout get finer.
    step_fit = bar.step_size()
    track.zoom(1000)
    assert track.window.span == pytest.approx(4.0 / 1000)
    assert track.window.start <= state.time <= track.window.end
    assert bar.step_size() == pytest.approx(step_fit / 1000)
    assert bar.zoom_label.text() == "5.76 min"
    # Scrubbing at this zoom is sub-second.
    x = track.x_of(state.time)
    assert track.time_at(x + 1) - track.time_at(x) < 1.0 / 86400.0
    # The event lane snaps to the burn; double-clicking frames it.
    assert track.events_near(track.x_of(1.0))[0]["label"] == "Burn"
    track.zoom_to_event(scene["timeline"]["events"][0])
    assert track.window.start < 1.0 < track.window.end and track.window.span < 1.0 / 24

    # Playback running off the right edge pages the view along.
    state.set_time(track.window.end + 0.1 * track.window.span)
    assert track.window.start <= state.time <= track.window.end
    # A far jump centers on it.
    state.set_time(3.5)
    assert track.window.start < 3.5 < track.window.end
    track.fit()
    assert track.window.is_fit and not bar.fit_btn.isEnabled()
    assert not bar.grab().isNull()
    bar.close()


def test_warp_ladder_picks_levels_and_one_click_returns_to_real_time():
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from orbitopt.viz.state import MissionState
    from orbitopt.viz.timeline_bar import WARP_LEVELS, TimelineBar

    app = QApplication.instance() or QApplication([])
    state = MissionState()
    bar = TimelineBar(state)
    bar.show()
    state.set_scene(_scene())  # 4 days, opens at 1x
    app.processEvents()
    assert bar.warp == 1.0 and bar.real_time_btn.isChecked()
    bar.set_warp(10_000.0)
    ladder = bar.warp_ladder
    assert bar.warp == 10_000.0 and not bar.real_time_btn.isChecked()
    assert "Whole mission at this warp: 34.6 s" in bar.speed_value_label.toolTip()

    # Every level is its own bar: clicking one sets exactly that warp.
    for i in (0, 4, len(WARP_LEVELS) - 1):
        center = ladder.bar_rect(i).center()
        QTest.mouseClick(ladder, Qt.LeftButton, Qt.NoModifier, QPoint(round(center.x()), ladder.height() - 8))
        assert bar.warp == WARP_LEVELS[i]
    assert not bar.warp_up_btn.isEnabled() and bar.warp_down_btn.isEnabled()

    bar.real_time_btn.click()
    assert bar.warp == 1.0 and bar.real_time_btn.isChecked()
    assert bar.speed_value_label.text() == "1× · 1 s/s"
    bar.warp_up_btn.click()
    assert bar.warp == 5.0 and not bar.real_time_btn.isChecked()
    bar.warp_down_btn.click()
    bar.warp_down_btn.click()
    assert bar.warp == 0.1 and not bar.warp_down_btn.isEnabled()
    # Scroll fine-tunes between levels.
    ladder.nudged.emit(+1)
    assert bar.warp == pytest.approx(0.125)
    assert not bar.grab().isNull()
    bar.close()


def _mouse(kind, x, y, buttons, modifiers):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    button = Qt.LeftButton if kind != QMouseEvent.Type.MouseMove else Qt.NoButton
    return QMouseEvent(kind, QPointF(x, y), QPointF(x, y), button, buttons, modifiers)


def test_shift_drag_scrubs_finely_and_grabbing_the_playhead_does_not_jump():
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    from orbitopt.viz.state import MissionState
    from orbitopt.viz.timeline_bar import TimelineBar

    app = QApplication.instance() or QApplication([])
    state = MissionState()
    bar = TimelineBar(state)
    bar.resize(1000, 140)
    bar.show()
    state.set_scene(_scene())  # 0..4 days
    app.processEvents()
    track = bar.track
    y = 0.5 * sum(track._rows()["ruler"])
    per_px = track.window.span / track.track_width

    state.set_time(2.0)
    x = track.x_of(2.0) + 3  # on the playhead, a few px off its center
    track.mousePressEvent(_mouse(QMouseEvent.Type.MouseButtonPress, x, y, Qt.LeftButton, Qt.NoModifier))
    assert state.time == 2.0  # grabbed, not jumped to the pointer
    track.mouseMoveEvent(_mouse(QMouseEvent.Type.MouseMove, x + 50, y, Qt.LeftButton, Qt.NoModifier))
    assert state.time == pytest.approx(2.0 + 50 * per_px)
    t1 = state.time
    # Shift mid-drag: carries on from here at a tenth of the rate.
    track.mouseMoveEvent(_mouse(QMouseEvent.Type.MouseMove, x + 50, y, Qt.LeftButton, Qt.ShiftModifier))
    assert state.time == pytest.approx(t1)
    track.mouseMoveEvent(_mouse(QMouseEvent.Type.MouseMove, x + 150, y, Qt.LeftButton, Qt.ShiftModifier))
    assert state.time == pytest.approx(t1 + 100 * per_px * track.FINE_SCRUB)
    track.mouseReleaseEvent(_mouse(QMouseEvent.Type.MouseButtonRelease, x + 150, y, Qt.NoButton, Qt.NoModifier))

    # Away from the playhead a click still jumps there.
    track.mousePressEvent(_mouse(QMouseEvent.Type.MouseButtonPress, track.x_of(1.0), y, Qt.LeftButton, Qt.NoModifier))
    assert state.time == pytest.approx(1.0, abs=per_px)
    bar.close()


def test_a_branched_scene_draws_the_fork_and_its_lanes():
    """E2-02: a scene whose timeline carries `branches` renders the common
    phase row ending at the fork, one lane row per mission branch, and every
    lane resolves its own phase (a click in the booster lane follows the
    booster, not whatever else covers the same time)."""
    from PySide6.QtWidgets import QApplication

    from orbitopt.viz.state import MissionState
    from orbitopt.viz.timeline_bar import TimelineBar

    app = QApplication.instance() or QApplication([])
    scene = _scene()
    tl = scene["timeline"]
    tl["min"], tl["max"], tl["unitLabel"] = 0.0, 400.0, "seconds"
    tl["phases"] = [
        {"start": 0.0, "end": 100.0, "label": "Boost"},
        {"start": 100.0, "end": 400.0, "label": "Upper-stage burn", "lane": "upper-stage"},
        {"start": 100.0, "end": 300.0, "label": "First stage", "lane": "booster"},
    ]
    tl["branches"] = {"forkT": 100.0, "parentBody": "stack", "lanes": [
        {"id": "upper-stage", "label": "Upper stage", "bodyId": "upper"},
        {"id": "booster", "label": "First stage", "bodyId": "booster"},
    ]}

    state = MissionState()
    bar = TimelineBar(state)
    bar.show()
    plain = bar.track.height()
    state.set_scene(scene)
    app.processEvents()
    track = bar.track

    assert track._lanes == ["", "upper-stage", "booster"]
    assert track.height() > plain          # the bar grew a row per branch
    rows = {lane: (top, bottom) for lane, top, bottom in track._rows()["phases"]}
    assert track._lane_at(sum(rows["booster"]) / 2) == "booster"
    assert track._lane_at(sum(rows[""]) / 2) == ""
    assert track.branch_label("booster") == "First stage"

    state.set_time(200.0)                  # after the fork: both branches fly
    assert track.current_phase()["lane"] == "upper-stage"   # the road to orbit leads
    x = track.x_of(200.0)
    assert track.phase_at(x, "booster")["label"] == "First stage"
    assert track.phase_at(x, "upper-stage")["label"] == "Upper-stage burn"
    assert track.phase_at(track.x_of(50.0), "booster") is None  # pre-fork: no lane yet
    assert not bar.grab().isNull()
    bar.close()


@pytest.mark.parametrize("layout", ["events-only", "phases", "branched"])
def test_hover_and_clicks_resolve_phase_lanes_and_the_event_row(layout):
    """Phase spans carry lane metadata; hover must still reach every row."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtWidgets import QApplication

    from orbitopt.viz.state import MissionState
    from orbitopt.viz.timeline_bar import TimelineBar

    app = QApplication.instance() or QApplication([])
    scene = _scene()
    timeline = scene["timeline"]
    timeline.update(min=0.0, max=400.0, unitLabel="seconds",
                    events=[{"time": 300.0, "label": "Touchdown"}])
    if layout != "events-only":
        timeline["phases"] = [
            {"start": 0.0, "end": 100.0, "label": "Boost"},
            {"start": 100.0, "end": 400.0, "label": "Upper-stage burn"},
        ]
    if layout == "branched":
        timeline["phases"][1]["lane"] = "upper-stage"
        timeline["phases"].append(
            {"start": 100.0, "end": 300.0, "label": "Return burn", "lane": "booster"})
        timeline["branches"] = {"forkT": 100.0, "lanes": [
            {"id": "upper-stage", "label": "Upper stage"},
            {"id": "booster", "label": "First stage"},
        ]}

    state = MissionState()
    bar = TimelineBar(state)
    bar.resize(1000, 200)
    bar.show()
    try:
        state.set_scene(scene)
        app.processEvents()
        track = bar.track
        rows = track._rows()
        for lane, top, bottom in rows.get("phases", []):
            track.fit()
            t = 50.0 if lane == "" and layout == "branched" else 200.0
            x, y = track.x_of(t), (top + bottom) / 2
            track.mouseMoveEvent(_mouse(QMouseEvent.Type.MouseMove, x, y,
                                       Qt.NoButton, Qt.NoModifier))
            expected = "Return burn" if lane == "booster" else (
                "Boost" if t == 50.0 else "Upper-stage burn")
            assert expected in track.toolTip()
            if lane == "booster":
                assert "First stage" in track.toolTip()
                assert "Upper-stage burn" not in track.toolTip()
            state.set_time(250.0)
            phase = track.phase_at(x, lane)
            track.mousePressEvent(_mouse(QMouseEvent.Type.MouseButtonPress, x, y,
                                        Qt.LeftButton, Qt.NoModifier))
            assert state.time == phase["start"]
            track.mouseDoubleClickEvent(_mouse(QMouseEvent.Type.MouseButtonDblClick, x, y,
                                              Qt.LeftButton, Qt.NoModifier))
            assert track.window.start <= phase["start"]
            assert track.window.end >= phase["end"]
            assert track.window.span < track.window.full_span

        track.fit()
        x, y = track.x_of(300.0), sum(rows["events"]) / 2
        track.mouseMoveEvent(_mouse(QMouseEvent.Type.MouseMove, x, y,
                                   Qt.NoButton, Qt.NoModifier))
        assert "Touchdown" in track.toolTip()
        state.set_time(0.0)
        track.mousePressEvent(_mouse(QMouseEvent.Type.MouseButtonPress, x, y,
                                    Qt.LeftButton, Qt.NoModifier))
        assert state.time == 300.0
        track.mouseDoubleClickEvent(_mouse(QMouseEvent.Type.MouseButtonDblClick, x, y,
                                          Qt.LeftButton, Qt.NoModifier))
        assert track.window.start <= 300.0 <= track.window.end
        assert track.window.span < track.window.full_span
    finally:
        bar.close()


def test_the_ruler_of_a_tour_of_many_years_keeps_its_labels_apart():
    from orbitopt.viz.timeline_view import tick_step_s

    for days in (3000, 6240, 60_000):
        step = tick_step_s(days * 86400.0, 960.0)
        assert 90.0 <= 960.0 * step / (days * 86400.0) < 300.0
