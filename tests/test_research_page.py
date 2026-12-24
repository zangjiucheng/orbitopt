"""The Research page as a person sees it, offscreen, on runs that are already on disk."""
import json
import shutil
import sys
import time

import pytest

pytest.importorskip("PySide6")

from orbitopt.evolve import commands  # noqa: E402
from orbitopt.evolve.loop import Caps, Settings  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="no sandbox on this platform")


@pytest.fixture
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def no_provider(monkeypatch):
    for name in ("LLM_KIND", "LLM_MODEL", "LLM_BASE_URL", "LLM_API_KEY", "LLM_TIMEOUT_S"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    directory = tmp_path_factory.mktemp("made") / "finished"
    # With this seed the best program is not the baseline.
    commands.run(directory, "demo", Settings(Caps(6, 100_000, 900.0), seed=4, runs=1))
    return directory


@pytest.fixture
def open_page(qapp):
    from orbitopt.viz.research.page import ResearchPage

    pages = []

    def pump(condition, timeout=20.0):
        deadline = time.monotonic() + timeout
        while not condition():
            assert time.monotonic() < deadline
            qapp.processEvents()
            time.sleep(0.01)

    def open_(folder):
        page = ResearchPage(folder)
        page.pump = pump
        pages.append(page)
        page.resize(1280, 700)
        page.show()
        pump(lambda: page.stack.currentWidget() is not page.waiting)
        return page

    yield open_
    for page in pages:
        page.shutdown()
        page.close()


def shown_text(widget):
    from PySide6.QtWidgets import QLabel

    return "\n".join(label.text() for label in widget.findChildren(QLabel) if label.isVisibleTo(widget))


def with_holdout(finished, folder, best_scores_higher):
    """A copy of the run in which the best program's held-out runs all score 1 or all score 0."""
    directory = folder / "run"
    shutil.copytree(finished, directory)
    best = commands.report(finished)["best"]["program"]
    path = directory / "holdout.json"
    holdout = json.loads(path.read_text())
    for entry in holdout["programs"]:
        for run in entry["runs"]:
            run["quality"] = 0.5 if entry["index"] == 0 else float(best_scores_higher and entry["index"] == best)
    path.write_text(json.dumps(holdout))
    return directory


@pytest.mark.parametrize("carries_over", [True, False])
def test_a_finished_run_is_judged_by_its_held_out_result(open_page, tmp_path, finished, carries_over):
    with_holdout(finished, tmp_path, carries_over)
    detail = open_page(tmp_path).detail
    assert detail.scores["holdout", "baseline"].text() == "0.5000"
    assert detail.scores["holdout", "best"].text() == ("1.0000" if carries_over else "0.0000")
    assert detail.scores["training", "gain"].text().startswith("+")
    assert ("also beats the baseline on the held-out" in detail.verdict.text()) is carries_over
    assert ("does not beat the baseline on the held-out" in detail.verdict.text()) is not carries_over


def test_without_a_held_out_result_the_page_says_so(open_page, tmp_path, finished):
    shutil.copytree(finished, tmp_path / "cut")
    (tmp_path / "cut" / "holdout.json").unlink()
    detail = open_page(tmp_path).detail
    assert detail.scores["holdout", "best"].text() == "not yet"
    assert "No held-out result yet" in detail.verdict.text() and "not proof" in detail.verdict.text()
    assert detail.resume_button.isVisibleTo(detail) and not detail.stop_button.isVisibleTo(detail)


def test_a_damaged_run_shows_its_error_and_no_numbers(open_page, tmp_path, finished):
    shutil.copytree(finished, tmp_path / "broken")
    (tmp_path / "broken" / "programs.jsonl").write_text("{}\n")
    detail = open_page(tmp_path).detail
    assert "cannot be read" in detail.error.text() and not detail.body.isVisibleTo(detail)


def test_a_report_without_the_newer_or_older_keys_still_shows(open_page, tmp_path, finished, monkeypatch):
    from orbitopt.viz.research import runs

    whole = commands.report(finished)
    few = {key: whole[key] for key in ("finished", "baseline", "best")} | {"something_new": {"a": 1}}
    monkeypatch.setattr(runs, "read_report", lambda _directory: few)
    shutil.copytree(finished, tmp_path / "run")
    detail = open_page(tmp_path).detail
    assert detail.scores["training", "best"].text() == f"{whole['best']['training']:.4f}"


def test_an_empty_folder_opens_the_new_run_card_without_a_model(open_page, tmp_path):
    page = open_page(tmp_path / "none")
    card = page.card
    assert page.stack.currentWidget().isAncestorOf(card)
    assert card.proposer.count() == 1 and "No model provider is configured" in card.proposer_note.text()
    assert "No model calls" in card.worst_case.text() and card.start_button.isEnabled()
    card.max_evaluations.setValue(10)
    assert "too low to begin" in card.warning.text() and not card.start_button.isEnabled()
    assert not (tmp_path / "none").exists()


def test_a_model_run_starts_only_after_a_confirmation_with_its_caps(open_page, tmp_path, monkeypatch):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    for name, value in (("LLM_KIND", "deepseek"), ("LLM_MODEL", "fake-model"), ("LLM_API_KEY", "sk-secret")):
        monkeypatch.setenv(name, value)
    page = open_page(tmp_path)
    card, started, asked = page.card, [], []
    card.start_requested.disconnect()
    card.start_requested.connect(started.append)
    card.proposer.setCurrentIndex(1)
    card.max_calls.setValue(17)
    card.max_tokens.setValue(12_345)
    assert "17 model calls and 12,345 model tokens" in card.worst_case.text()
    assert "API key: configured" in card.proposer_note.text() and "sk-secret" not in shown_text(page)

    def answer(role):
        def press():
            box = QApplication.activeModalWidget()
            asked.append(box.informativeText())
            next(b for b in box.buttons() if box.buttonRole(b) == role).click()
        QTimer.singleShot(0, press)
        card.start_button.click()

    answer(QMessageBox.RejectRole)
    assert started == [] and "17 model calls and 12,345 model tokens" in asked[0]
    answer(QMessageBox.AcceptRole)
    assert [config.model.max_calls for config in started] == [17]

    monkeypatch.delenv("LLM_API_KEY")
    page.open_card()
    card.proposer.setCurrentIndex(1)
    assert not card.start_button.isEnabled() and "needs an API key" in card.warning.text()


def test_start_stop_and_resume_from_the_page(open_page, tmp_path):
    from orbitopt.viz.research.config import RunConfig
    from orbitopt.viz.research.runs import State

    page = open_page(tmp_path)

    def state():
        return page._snapshot.selected and page._snapshot.selected.state

    page.open_card(RunConfig("mine", "demo", programs=100_000, runs=1))   # what a chat would hand over
    assert not (tmp_path / "mine").exists()
    page.card.start_button.click()
    try:
        page.pump(lambda: state() is State.RUNNING and page.detail.body.isVisibleTo(page.detail))
        page.detail.stop_button.click()
        page.pump(lambda: state() is State.INTERRUPTED)
        page.detail.resume_button.click()
        page.pump(lambda: state() is State.RUNNING)
    finally:
        page.pump(lambda: page._jobs == 0)
        if page._runs.read(tmp_path.resolve() / "mine").can_stop:
            page._runs.stop(tmp_path.resolve() / "mine")
