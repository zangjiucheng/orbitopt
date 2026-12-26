"""One list over everything on disk: what counts as an entry, that nothing is written, and the way to its own page."""
import hashlib
import json
import os
from pathlib import Path

import pytest

from orbitopt import records
from orbitopt.cli import main
from orbitopt.records import ENVIRONMENT, EVOLVE, FLIGHT, MULTIBODY, OPTIMIZATION, ORBIT, ROBUST, TOUR, Index


def write(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document if isinstance(document, str) else json.dumps(document))


def flight(folder, run_id, passed=True, written=None):
    write(folder / "manifest.json", {"run_id": run_id, "bodies": [{}, {}], "backend": "opentsiolkovsky"})
    write(folder / "verification.json", {"mission_constraints_passed": passed, "physics_verified": None})
    if written:
        os.utime(folder / "manifest.json", (written, written))


@pytest.fixture
def folder(tmp_path):
    root = (tmp_path / "work").resolve()
    write(root / "tour" / "question.json", {"question": {"planets": ["earth", "mars"]}})
    write(root / "tour" / "solver.py", "")
    write(root / "tour" / "answer.json", {"found": True, "route": {"total_dv_m_s": 4045.6}})
    flight(root / "tour" / "launches" / "a.ascent" / "run", "inside-the-tour")
    write(root / "leo" / "orbit.json", {"format": "orbitopt.launch-to-orbit/1", "request": {
        "site": "starbase", "vehicle": "starship", "orbit": "200x200@26.5", "date": "2028-11-14"}})
    write(root / "leo" / "result.json", {"works": True})
    flight(root / "leo" / "ascent", "inside-the-launch")
    write(root / "evolved" / "config.json", {"format": "orbitopt.evolve-run/2", "launched_with": {"suite": "demo"}})
    write(root / "evolved" / "holdout.json", {})
    flight(root / "deep" / "iss" / "run", "ot-1", written=2000)
    flight(root / "copied" / "iss" / "run", "ot-1", written=1000)
    flight(root / "failed", "ot-2", passed=False)
    run = root / "projects" / "p" / "runs" / "nl-1"
    write(run / "studio.json", {"format": "orbitopt.studio.experiment/1", "prompt": "Minimize x", "run": "run"})
    write(run / "run" / "problem.json", {"title": "The least x"})
    write(run / "run" / "trace.json", {"outcome": {"status": "budget_exhausted"}, "planner": "rules",
                                       "usage": {"evaluations": 1200}})
    write(root / "pair" / "robust.json", {"format": "orbitopt.studio.robust/1", "name": "sourcing"})
    for side in ("deterministic", "robust"):
        write(root / "pair" / side / "result.json", {"constraints_satisfied": True})
    write(root / "study" / "study.json", {"format": "orbitopt.studio.multibody/1", "name": "CR3BP study",
                                          "system": {"system_id": "earth-moon", "distance_km": 384400.0}})
    write(root / "study" / "verification.json", {"verdict": "passed", "checks": []})
    write(root / "drag" / "comparison.json", {
        "kind": "environment-comparison", "name": "drag", "stacks": [{"label": "A"}, {"label": "B"}],
        "orbit": {"altitude_km": 400.0, "inclination_deg": 51.6}, "propagation": {"duration_s": 7200.0}})
    write(root / "other" / "manifest.json", {"files": []})
    write(root / "other" / "config.json", {"format": "something else"})
    return root


def test_every_kind_is_one_entry_with_its_own_verdict(folder):
    found = Index().find([folder])
    assert found.complete
    assert {record.kind: (record.name, record.passed, record.outcome) for record in found.records
            if record.directory.name != "failed"} == {
        TOUR: ("Earth → Mars", True, "4,046 m/s"),
        ORBIT: ("Starship from Starbase into 200x200 km, 26.5°", True, "works"),
        EVOLVE: ("evolved", None, "finished"),
        FLIGHT: ("iss", True, "mission passed"),
        OPTIMIZATION: ("The least x", False, "budget exhausted"),
        ROBUST: ("sourcing", True, "constraints met"),
        MULTIBODY: ("CR3BP study, earth-moon", True, "checks passed"),
        ENVIRONMENT: ("drag", None, "A against B")}
    flights = {record.directory: record for record in found.records if record.kind == FLIGHT}
    assert set(flights) == {folder / "deep" / "iss" / "run", folder / "failed"}  # the newest copy, and none of the tour
    assert dict(flights[folder / "deep" / "iss" / "run"].facts)["Older copies"] == "1"
    assert not flights[folder / "failed"].passed
    assert [record.started for record in found.records] == sorted((r.started for r in found.records), reverse=True)


def test_looking_changes_nothing_on_disk(folder):
    def state():
        return {path: (path.stat().st_mtime_ns, path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest())
                for path in folder.rglob("*")}

    before = state()
    Index().find([folder])
    assert state() == before


def test_a_later_look_sees_what_changed(folder):
    index = Index()
    first = index.find([folder]).records
    write(folder / "study" / "verification.json", {"verdict": "failed: the energy drifts", "checks": []})
    flight(folder / "new", "ot-3")
    later = {record.directory.name: record for record in index.find([folder, folder]).records}
    assert len(later) == len(first) + 1 and later["study"].passed is False


def test_damaged_work_is_listed_as_damaged(folder):
    write(folder / "study" / "study.json", "{")
    write(folder / "tour" / "question.json", "[]")
    broken = {record.kind for record in Index().find([folder]).records if record.error}
    assert broken == {MULTIBODY, TOUR}


def test_a_large_folder_is_searched_only_nearby(folder, monkeypatch):
    monkeypatch.setattr(records, "MOST_FOLDERS", 4)
    found = Index().find([folder])
    assert not found.complete and all(record.directory.parent == folder for record in found.records)


def test_a_folder_that_is_an_entry_or_is_not_there(folder):
    assert [record.kind for record in Index().find([folder / "study", folder / "nowhere"]).records] == [MULTIBODY]


def test_the_command(folder, capsys, monkeypatch, tmp_path):
    main(["runs", str(folder), "--kind", "flight"])
    text = capsys.readouterr().out
    assert "mission failed" in text and "Earth → Mars" not in text
    main(["runs", str(folder), "--json"])
    listed = json.loads(capsys.readouterr().out)
    assert listed["complete"] and len(listed["runs"]) == 9
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.chdir(tmp_path)
    for name in (records.FLIGHT_FOLDERS, records.OPTIMIZATION_FOLDER):
        monkeypatch.delenv(name, raising=False)
    main(["runs"])
    assert "Nothing found" in capsys.readouterr().out
    monkeypatch.setenv(records.OPTIMIZATION_FOLDER, str(folder / "projects"))
    main(["runs"])
    assert "The least x" in capsys.readouterr().out


# --- the Research page --------------------------------------------------------------------------------------------

def test_the_page_lists_it_and_leads_to_its_page(folder, tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    from test_mission_card import pump

    from orbitopt.viz.research.page import ResearchPage

    app = QApplication.instance() or QApplication([])
    page, asked, flights = ResearchPage(tmp_path / "runs", others=lambda: [folder]), [], []
    page.record_requested.connect(lambda kind, directory: asked.append((kind, directory)))
    page.flight_requested.connect(lambda directory, name: flights.append((directory, name)))
    page.show()
    try:
        def pick(directory):
            row = next(row for row in range(page.list.count()) if page.list.item(row).toolTip() == str(directory))
            page.list.setCurrentRow(row)
            pump(app, lambda: page.stack.currentWidget() is page._record_page and page._snapshot.selected
                 and page._snapshot.selected.directory == directory)

        pump(app, lambda: page.list.count() == 9)
        pick(folder / "study")
        assert page.record.title.text() == "CR3BP study, earth-moon" and page.record.open_button.isVisibleTo(page)
        page.record.open_button.click()
        assert asked == [(MULTIBODY, str(folder / "study"))]
        pick(folder / "failed")
        page.record.open_button.click()
        assert flights == [(str(folder / "failed"), "failed")]

        page.shown.setCurrentIndex(1)
        assert page.list.count() == 3  # the tour, the launch and the run that improves the method
        page.set_folder(folder / "pair")  # a chosen folder is shown alone
        page.shown.setCurrentIndex(0)
        pump(app, lambda: page.list.count() == 1 and page.list.item(0).toolTip() == str(folder / "pair"))
    finally:
        page.shutdown()
        page.close()


def test_a_workspace_shows_the_study_it_is_led_to(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    from orbitopt.viz.envcompare.workspace import EnvironmentWorkspace
    from orbitopt.viz.multibody.workspace import MultiBodyWorkspace
    from orbitopt.viz.robust.workspace import RobustWorkspace

    app = QApplication.instance() or QApplication([])
    for number, (workspace, name, document) in enumerate((
            (RobustWorkspace, "robust.json", {"format": "orbitopt.studio.robust/1"}),
            (MultiBodyWorkspace, "study.json", {"format": "orbitopt.studio.multibody/1"}),
            (EnvironmentWorkspace, "comparison.json", {}))):
        directory = tmp_path / str(number) / "wanted"
        write(directory / name, document)
        write(tmp_path / str(number) / "another" / name, document)
        page = workspace()
        page.show_directory(directory)
        assert page.history.count() == 2 and page.folder_label.text() == str(directory.parent)
        assert Path(page.history.currentItem().data(0x0100)) == directory
        page.close()
    app.processEvents()
