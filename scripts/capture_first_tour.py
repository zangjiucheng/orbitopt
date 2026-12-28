"""Capture the first tour from a real Quick result and a scripted chat reply.

Run the Quickstart CLI example first, then:
    QT_QPA_PLATFORM=offscreen python scripts/capture_first_tour.py runs/first --method runs/method-demo

The optional method run is the demo from docs/improve-method.md.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from orbitopt import llm_env
from orbitopt.agent.providers import MockProvider
from orbitopt.viz.app import MissionControlWindow
from orbitopt.viz.research.script import Task, render
from orbitopt.viz.research.tutorial import MARS
from orbitopt.viz.theme import load_bundled_fonts


def capture(folder: Path, out: Path, method: Path | None) -> None:
    app = QApplication.instance() or QApplication([])
    load_bundled_fonts()
    window = MissionControlWindow()
    page = window.research_page
    window.resize(1360, 840)

    def wait_until(ready):
        deadline = time.monotonic() + 20
        while not ready():
            if time.monotonic() > deadline:
                raise TimeoutError("Research did not reach the requested state")
            app.processEvents()
            time.sleep(0.01)

    def shot(name, widget=window):
        for _ in range(5):
            app.processEvents()
        if not widget.grab().save(str(out / f"{name}.png")):
            raise OSError(f"Could not save {name}")

    try:
        page.set_folder("runs")
        window.show()
        wait_until(lambda: page.snapshot is not None and not page.snapshot.runs)
        shot("mission-control-landing")
        page.tutorial_button.click()
        page.solve_card.set_question(MARS)
        page.tutorial.next_button.click()
        shot("research-tutorial")
        page.tutorial.dismiss.click()
        shutil.copytree(folder, Path("runs/first"))
        page.set_folder("runs")
        wait_until(lambda: page.snapshot and page.snapshot.selected and page.snapshot.selected.route)
        if page.snapshot.selected.record["question"] != MARS.to_dict():
            raise ValueError("Expected the Quickstart Earth to Mars example")
        shot("research-route")
        if method:
            directory = Path("runs/method-demo").resolve()
            shutil.copytree(method, directory)
            page.open_task(directory)
            wait_until(lambda: page.snapshot.selected and page.snapshot.selected.directory == directory)
            shot("research-method")
        window.workspace_bar.tasks_button.click()
        shot("research-tasks", window.tasks)
        window.tasks.close()
        window._open_preferences()
        settings = window.optimize_workspace.settings_page
        settings.provider_combo.setCurrentIndex(settings.provider_combo.findData("local"))
        settings.model.setText("example-model")
        settings.apply_button.click()
        shot("optimization-studio-settings", window.preferences)
        window.preferences.close()
        page.open_script()
        script = page.script_page
        reply = json.dumps({"reply": "I set a direct route to Mars with eight searches. Review the dates before "
                            "starting.", "script": render(Task(MARS))})
        with patch.object(llm_env, "provider_from_env", return_value=MockProvider(lambda _: reply)):
            script.send("Find a direct route from Earth to Mars. Launch between October 2028 and March 2029.")
            wait_until(lambda: len(script.chat.transcript()) == 2)
        shot("research-chat")
    finally:
        page.script_page.script.discard()
        window.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--method", type=Path)
    parser.add_argument("--out", type=Path, default=Path("docs/assets"))
    args = parser.parse_args()
    output, source = args.out.resolve(), args.folder.resolve()
    demo = args.method.resolve() if args.method else None
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        class Settings(QSettings):
            def __init__(self, *args, **kwargs):
                super().__init__(str(Path(tmp) / "settings.ini"), QSettings.IniFormat)

        original = Path.cwd()
        try:
            os.chdir(tmp)
            for key in llm_env.VARIABLES:
                os.environ.pop(key, None)
            with patch("PySide6.QtCore.QSettings", Settings), patch("orbitopt.flightlab.ui.nav.QSettings", Settings):
                capture(source, output, demo)
        finally:
            os.chdir(original)
