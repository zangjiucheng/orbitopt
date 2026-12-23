"""E33-02: OrbitOpt 1.0 release acceptance.

The gate itself is the test: guided Workbench flow and Earth-Mars
workflow complete without code, inconclusive and failed verdicts are
shown and block qualification, and a frozen sealed run replays
offline in a clean environment. The full run is slow (two real
solver runs), so the cheap checks are also run as a subset and the
report/CLI plumbing is tested without them.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("scipy")

from orbitopt import acceptance
from orbitopt.acceptance import (
    AcceptanceCheck,
    ReleaseAcceptanceReport,
    run_release_acceptance,
    write_acceptance_report,
)


def _fake_report(passed: bool) -> ReleaseAcceptanceReport:
    return ReleaseAcceptanceReport(checks=(
        AcceptanceCheck("fake", "Fake check", passed, "ok" if passed else "no", ()),))


def test_report_passes_only_when_every_check_passes_and_digest_binds_it():
    good = ReleaseAcceptanceReport(checks=(
        AcceptanceCheck("a", "A", True, "ok", (("k", "v"),)),
        AcceptanceCheck("b", "B", True, "ok", ())))
    assert good.passed and good.digest == good.compute_digest()
    bad = ReleaseAcceptanceReport(checks=(
        AcceptanceCheck("a", "A", True, "ok", ()),
        AcceptanceCheck("b", "B", False, "no", ())))
    assert not bad.passed
    assert not ReleaseAcceptanceReport(checks=()).passed


def test_write_acceptance_report_roundtrips(tmp_path):
    path = tmp_path / "nested" / "release-acceptance.json"
    doc = write_acceptance_report(_fake_report(True), path)
    assert json.loads(path.read_text(encoding="utf-8")) == doc
    assert doc["schema_version"] == "1.0" and doc["artifact_kind"] == "release_acceptance"
    assert doc["passed"] is True and doc["checks"][0]["evidence"] == []
    assert doc["digest"] == ReleaseAcceptanceReport(
        checks=_fake_report(True).checks).digest


def test_a_raising_check_is_recorded_as_failed_not_hidden(monkeypatch, tmp_path):
    def boom(_root):
        raise RuntimeError("solver exploded")

    def ok(root):
        return AcceptanceCheck("ok", "OK", True, "fine", ())

    monkeypatch.setattr(acceptance, "_CHECKS", (("boom", "Boom", boom), ("ok", "OK", ok)))
    report = run_release_acceptance(tmp_path)
    assert [c.check_id for c in report.checks] == ["boom", "ok"]
    assert not report.checks[0].passed and "solver exploded" in report.checks[0].detail
    assert report.checks[1].passed and not report.passed


def test_cheap_checks_pass_as_a_subset(monkeypatch, tmp_path):
    cheap = tuple(entry for entry in acceptance._CHECKS
                  if entry[0] in ("earth_mars_no_code_workflow", "failed_verdict_visible",
                                  "sealed_run_replayed_offline_frozen"))
    assert len(cheap) == 3
    monkeypatch.setattr(acceptance, "_CHECKS", cheap)
    report = run_release_acceptance(tmp_path)
    assert report.passed, [(c.check_id, c.detail) for c in report.checks]
    assert [c.check_id for c in report.checks] == [entry[0] for entry in cheap]
    assert all(c.evidence for c in report.checks)


def test_full_release_acceptance_passes(tmp_path):
    report = run_release_acceptance(tmp_path)
    assert report.passed, [(c.check_id, c.detail) for c in report.checks]
    assert [c.check_id for c in report.checks] == [entry[0] for entry in acceptance._CHECKS]
    assert report.digest == report.compute_digest()
    doc = write_acceptance_report(report, tmp_path / "release-acceptance.json")
    assert doc["passed"] is True and len(doc["checks"]) == 5


def test_cli_writes_the_report_and_exits_with_its_verdict(monkeypatch, tmp_path):
    from orbitopt.cli import workflows as cli

    for passed, code in ((True, 0), (False, 1)):
        monkeypatch.setattr(acceptance, "run_release_acceptance",
                            lambda _root=None, _p=passed: _fake_report(_p))
        out = tmp_path / ("ok" if passed else "bad")
        with pytest.raises(SystemExit) as excinfo:
            cli._cmd_release_acceptance(SimpleNamespace(output=str(out), json=False))
        assert excinfo.value.code == code
        doc = json.loads((out / "release-acceptance.json").read_text(encoding="utf-8"))
        assert doc["passed"] is passed


def test_cli_parser_accepts_release_acceptance():
    from orbitopt.cli import build_parser

    args = build_parser().parse_args(["release-acceptance", "-o", "out", "--json"])
    assert args.command == "release-acceptance" and args.output == "out" and args.json


def test_cli_json_prints_the_written_document(monkeypatch, tmp_path, capsys):
    from orbitopt.cli import workflows as cli

    monkeypatch.setattr(acceptance, "run_release_acceptance", lambda _root=None: _fake_report(True))
    with pytest.raises(SystemExit) as excinfo:
        cli._cmd_release_acceptance(SimpleNamespace(output=str(tmp_path), json=True))
    assert excinfo.value.code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed == json.loads((tmp_path / "release-acceptance.json").read_text(encoding="utf-8"))


def test_checks_do_not_rely_on_assert_statements():
    """``python -O`` strips ``assert``; a gate built on it would pass vacuously."""
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(acceptance))
    assert not [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    with pytest.raises(acceptance.AcceptanceFailure, match="must hold"):
        acceptance._require(False, "must hold")
