"""The guides name commands that exist and link to pages and headings that exist."""
import re
import shlex
from pathlib import Path

import pytest

from orbitopt.cli import build_parser

ROOT = Path(__file__).resolve().parents[1]
RECORDS = re.compile(r"docs/(adr|agent|benchmarks|design|gpu-regression|optimization|reviews|science|traceability"
                     r"|vendor)/|docs/(e\d|r0|acceptance|release-manifest)")
"""Dated reports, decisions and generated pages. They say what was true then."""
PAGES = [ROOT / "README.md", *(path for path in sorted((ROOT / "docs").rglob("*.md"))
                               if "_site" not in path.parts and not RECORDS.match(path.relative_to(ROOT).as_posix()))]


def commands(text):
    """Every whole ``orbitopt`` command in a code block, without its prompt and comment."""
    for block in re.findall(r"^```(?:bash|text|console)\n(.*?)^```", text, re.M | re.S):
        for line in re.sub(r"\\\n\s*", " ", block).splitlines():
            line = line.strip().removeprefix("$ ")
            if line.split(" ")[0] == "orbitopt" and "..." not in line:
                yield re.split(r" [|>] ", line)[0]


def anchors(text):
    """The ids that kramdown and GitHub give the headings."""
    text = re.sub(r"^```.*?^```", "", text, flags=re.M | re.S)
    names = {re.sub(r"[^\w\- ]", "", re.sub(r"[`*]", "", heading).lower()).strip().replace(" ", "-")
             for heading in re.findall(r"^#+ (.+)$", text, re.M)}
    return names | set(re.findall(r'(?:id="|\{#)([\w-]+)', text))


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.relative_to(ROOT).as_posix())
def test_page(page, capsys):
    text, wrong = page.read_text(encoding="utf-8"), []
    for command in commands(text):
        try:
            build_parser().parse_args(shlex.split(command, comments=True)[1:])
        except SystemExit as stopped:
            if stopped.code:
                wrong.append(f"{command}\n    {capsys.readouterr().err.strip().splitlines()[-1]}")
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"\w+:|\{\{|#$", target):
            continue
        path, _, anchor = target.partition("#")
        file = (page.parent / path).resolve() if path else page
        if not file.exists():
            wrong.append(f"no file {target}")
        elif anchor and file.suffix == ".md" and anchor not in anchors(file.read_text(encoding="utf-8")):
            wrong.append(f"no heading {target}")
    assert not wrong, "\n".join(wrong)
