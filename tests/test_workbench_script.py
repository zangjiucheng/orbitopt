"""The Script node of the Optimize workbench: the project as one text, read back with line numbers, applied through
the same recorded edits as the tables, offscreen with real widgets and job threads."""
from __future__ import annotations

import copy
import json
from importlib import resources
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("scipy")

from orbitopt.viz.optimize.editing import Edit, apply_edits, validate_doc  # noqa: E402
from orbitopt.viz.robust.config import spec_of  # noqa: E402
from orbitopt.viz.workbench.script import (SIZES, Script, ScriptError, edits_between, expand, parse,  # noqa: E402
                                           render)
from test_e16_09_robust_studio_workspace import cell, choose, page, pair_on_screen, run, settle  # noqa: E402, F401

SUPPLIERS = json.loads(resources.files("orbitopt").joinpath("data/robust/two-supplier-sourcing.json").read_text())
SMALL = """script: orbitopt.optimize/1
problem:
  id: small
  variables:
  - name: x
    lower: 1e-6      # a comment
    upper: 2
  objectives:
  - name: f
    expression: (x - 1)**2
"""


def supplier_script() -> str:
    return render(Script(SUPPLIERS["problem"], "", spec_of(SUPPLIERS), dict(SIZES)))


def shown(page) -> str:
    return page.script.edit.toPlainText()


def write(page, *changes: tuple[str, str]) -> None:
    text = shown(page)
    for old, new in changes:
        assert text.count(old) == 1, (old, text)
        text = text.replace(old, new)
    page.script.edit.setPlainText(text)


def refusal(text: str) -> tuple:
    with pytest.raises(ScriptError) as caught:
        parse(text)
    return caught.value.errors[0]


# ------------------------------------------------------------------------------------------------- the text
def test_a_problem_survives_the_text_with_its_digest():
    text = supplier_script()
    script = parse(text)
    assert validate_doc(script.problem)[0].digest() == validate_doc(SUPPLIERS["problem"])[0].digest()
    assert parse(render(script)) == script and script.spec["uncertain"] == spec_of(SUPPLIERS)["uncertain"]
    assert "origin" not in text and "null" not in text and "verification" not in text      # defaults stay out


def test_every_field_that_is_not_at_its_default_survives():
    doc = copy.deepcopy(SUPPLIERS["problem"])
    doc["budget"]["max_evaluations"] = 500
    doc["verification"]["constraint_tol"] = 1e-9
    doc["constraints"][0].update(origin="compiler", locked=False)
    doc["description"] = "zwei Zeilen: ja\n第二行 # kein Kommentar\n"
    doc["variables"][0].update(name="no", kind="discrete", choices=[1.0, 2.5], lower=None, upper=None)
    doc["objectives"][0]["expression"] = "p1*no + p2*x2"
    doc["constraints"][0]["expression"] = "no + x2"
    assert expand(parse(render(Script(doc, solver={"planner": "llm", "seed": 4}))).problem) == expand(doc)


@pytest.mark.parametrize("text, line, words", [
    ("", None, "each as name: value"),
    ("problem: {}\n", 1, "script: orbitopt.optimize/1"),
    (SMALL + "solvr: {}\n", 11, "unknown field solvr"),
    (SMALL.replace("upper: 2", "upper: wide"), 7, "/variables/0/upper"),
    (SMALL.replace("(x - 1)**2", "(y - 1)**2"), 10, "y"),
    (SMALL.replace("  id: small\n", "  id: small\n  id: other\n"), 4, "given twice"),
    (SMALL + "statement: minimize it\n", 11, "not both"),
    (SMALL + "solver:\n  samples: 64\n", 12, "unknown field samples"),
    (SMALL + "solver:\n  planner: magic\n", 12, "rule or llm"),
    (SMALL + "uncertainty:\n  parameters:\n  - name: q\n", 13, "not a parameter"),
    (SMALL + "  constraints:\n  - {name: g, expression: x, sense: >=, rhs: 1}\n", 12, None),
    (SMALL + "  constraints:\n  - name: g\n    sense: >=\n", 13, "needs quotes"),
])
def test_an_error_names_its_line(text, line, words):
    where, message = refusal(text)
    assert where == line and (words is None or words in message)


def test_an_uncertainty_error_names_its_line():
    text = supplier_script()
    line = text.splitlines().index("      lower: 2.5") + 1
    assert refusal(text.replace("lower: 2.5", "lower: 9"))[0] == line
    unread = text.replace("criterion: expectation", "criterion: expectation\n  alpha: 0.9")
    assert "reads no alpha" in refusal(unread)[1]
    assert refusal(text.replace("      lower: 2.5\n", ""))[0] is not None


@pytest.mark.parametrize("change", ["field", "text", "add", "remove first", "reorder", "unlock", "top"])
def test_edits_rebuild_the_changed_problem(change):
    old = expand(SUPPLIERS["problem"])
    for item in old["constraints"] + old["objectives"]:
        item["origin"] = "compiler"
    new = copy.deepcopy(old)
    if change == "field":
        new["constraints"][0]["rhs"] = 12.0
    elif change == "text":
        new["variables"][1]["description"] = "tonnes"
    elif change == "add":
        new["constraints"].append({"name": "cap", "expression": "x1", "sense": "<=", "rhs": 5.0, "locked": False})
    elif change == "remove first":
        new["variables"].pop(0)
    elif change == "reorder":
        new["parameters"].reverse()
    elif change == "unlock":
        new["constraints"][0]["locked"] = False
    else:
        new.update(title="Feedstock", budget={**new["budget"], "max_evaluations": 9})
    edits = edits_between(old, new)
    built = expand(apply_edits(old, [Edit.from_dict(json.loads(json.dumps(e.to_dict()))) for e in edits]))
    if change == "field":
        assert len(edits) == 1 and built["constraints"][0]["origin"] == "user"       # the change is the user's
        new["constraints"][0]["origin"] = "user"
    assert built == expand(new) and edits_between(old, old) == []


# ------------------------------------------------------------------------------------------------- the page
def test_the_script_follows_the_other_editors(page):  # noqa: F811
    page.show_node("script")
    assert parse(shown(page)) == Script(solver={"planner": "rule", "seed": 0})
    page.load_robust_example()
    page.show_node("script")
    assert "criterion: expectation" in shown(page) and page._items["script"].text(1) == "in sync"
    assert "Solve (robust pair), Verify, Statistical audit" in shown(page)
    choose(page, "cvar")
    page.session.set_cell("constraints", 0, "rhs", "11")
    assert "criterion: cvar\n  alpha: 0.9" in shown(page) and "rhs: 11.0" in shown(page)
    cell(page, 0, "lower").setText("")
    assert shown(page) == "" and page.script.edit.isReadOnly() and "p1" in page.script.note.text()
    cell(page, 0, "lower").setText("2.123456789")
    assert "lower: 2.123456789" in shown(page) and not page.script.edit.isReadOnly()


def test_a_change_waits_for_apply_and_locks_the_other_editors(page):  # noqa: F811
    page.load_robust_example()
    page.show_node("script")
    before = page.session.draft
    write(page, ("rhs: 10.0", "rhs: 12.0   # more"), ("criterion: expectation", "criterion: cvar\n  alpha: 0.8"),
          ("samples: 384", "samples: 64"), ("lower: 2.5", "lower: 2.123456789"))
    assert page.primary_button.text() == "Apply script" and page.primary_button.isEnabled()
    assert page._items["script"].text(1) == "not applied" and page.session.draft is before
    assert not page.problem.isEnabled() and not page.uncertainty.isEnabled() and not page.open_button.isEnabled()
    page.write_by_hand()
    assert page.session.draft is before and "not applied" in page.message_label.text()

    page.primary_button.click()
    form = page.uncertainty
    assert page.session.draft.doc["constraints"][0]["rhs"] == 12.0 and page.problem.isEnabled()
    assert (form.criterion.currentData(), form.alpha.value(), form.samples.value()) == ("cvar", 0.8, 64)
    assert page.runner.uncertainty.spec["uncertain"][0]["distribution"]["lower"] == 2.123456789
    assert "# more" in shown(page) and page._items["script"].text(1) == "in sync"     # the comment stays
    assert page.primary_button.text() == "Confirm and solve"
    run(page)
    assert pair_on_screen(page) and page.robust.view["robust"]["x"]["x2"] == pytest.approx(8.0, abs=1e-3)

    page.show_node("script")            # only a comment or the layout: nothing to apply, the run stays current
    page.script.edit.setPlainText(shown(page) + "\n# done\n")
    assert not page.script.pending and page.primary_button.text() == "Replay"
    write(page, ("title: ", "title:   "), ("seed: 0", "seed: 1"))
    page.primary_button.click()
    assert page.runner.global_status().stale and page.session.confirmed is not None   # the problem did not change


def test_a_script_with_errors_changes_nothing(page):  # noqa: F811
    page.load_robust_example()
    page.show_node("script")
    before, text = page.session.draft, shown(page)
    for old, new, words in (("rhs: 10.0", "rhs: ten", "Line "),
                            ("samples: 384", "samples: 5", "samples must be from 32"),
                            ("seed: 0", "seed: 0\nseed: 1", "unknown field seed")):
        write(page, (old, new))
        assert page.primary_button.text() == "Apply script" and not page.primary_button.isEnabled()
        assert words in page.script.note.text() and page._items["script"].text(1) == "has errors"
        page.primary_action()
        assert page.session.draft is before
        page.script.discard_button.click()
        assert shown(page) == text and page.primary_button.text() == "Confirm and solve"


def test_a_compiled_problem_changed_by_script_still_replays_equal(page):  # noqa: F811
    page.example_buttons["halfplane"].click()
    page.primary_button.click()
    settle(page)
    page.show_node("script")
    assert "# Compiled from this statement:" in shown(page)
    problem = copy.deepcopy(dict(page.script.script.problem))
    problem["title"] = "My half-plane"
    problem["constraints"][0]["rhs"] = 1.5
    page.script.edit.setPlainText(render(Script(problem, solver={"planner": "rule", "seed": 7})))
    page.primary_button.click()
    assert page.session.rounds and page.session.seed == 7 and page.primary_button.text() == "Confirm and solve"
    run(page)
    assert page.runner.global_status().label == "VERIFIED", page.log.toPlainText()
    run(page)
    assert page.session.replay_result.status == "EQUAL", page.session.replay_result


def test_a_script_file_opens_as_a_new_project_and_saves(page, tmp_path, monkeypatch):  # noqa: F811
    from PySide6.QtWidgets import QFileDialog

    path = tmp_path / "small.yaml"
    path.write_text(SMALL + "solver: {planner: llm, seed: 3}\n", encoding="utf-8")
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(path), "")))
    page.load_robust_example()
    page.load_button.click()
    assert page.session.draft.doc["id"] == "small" and not page.uncertainty.on
    assert page.session.planner == "llm" and page.settings_page.planner_combo.currentData() == "llm"
    assert shown(page) == path.read_text() and not page.script.pending      # the file's own comments and layout
    assert page.primary_button.text() == "Confirm and solve" and page.primary_button.isEnabled()

    out = tmp_path / "out.yaml"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(out), "")))
    page.script.save_button.click()
    assert out.read_text(encoding="utf-8") == path.read_text()

    path.write_text(SMALL.replace("lower: 1e-6", "lower: low"), encoding="utf-8")
    page.script.open_button.click()
    assert "line 6" in page.message_label.text() and page.session.planner == "llm"
    page.new()
    page.show_node("script")
    page.script.edit.setPlainText("script: orbitopt.optimize/1\nstatement: Minimize x squared.\n")
    page.primary_button.click()
    assert page.session.prompt == "Minimize x squared." and page.primary_button.text() == "Compile"


def test_new_drops_a_script_that_was_not_applied(page):  # noqa: F811
    page.load_robust_example()
    page.show_node("script")
    write(page, ("rhs: 10.0", "rhs: 12.0"))
    page.reset_button.click()
    assert not page.script.pending and page.session.draft is None and page.primary_button.text() == "Compile"


def test_the_shortcut_applies_from_inside_the_text(page):  # noqa: F811
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication

    from test_workbench_page import pump

    page.load_robust_example()
    page.show_node("script")
    write(page, ("rhs: 10.0", "rhs: 12.0"))
    page.activateWindow()   # the shortcut fires only in the active window; on X11 activation lands asynchronously
    pump(QApplication.instance(), lambda: QApplication.activeWindow() is page, timeout=10.0)
    page.script.edit.setFocus()
    QTest.keyClick(page.script.edit, Qt.Key_Return, Qt.ControlModifier)
    assert page.session.draft.doc["constraints"][0]["rhs"] == 12.0 and not page.script.pending


def test_the_script_in_the_guide_is_valid():
    guide = (Path(__file__).parents[1] / "docs/agent/studio.md").read_text(encoding="utf-8")
    script = parse(guide.split("```yaml\n")[1].split("```")[0])
    assert script.spec["criterion"] == "cvar" and script.solver == SIZES
