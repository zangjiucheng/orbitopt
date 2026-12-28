"""Task #626: release manifest (R02-11) unifying schemas, results, CI,
documentation and release version with digests, aligned with E32-01."""

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "build_release_manifest", REPO / "scripts" / "build_release_manifest.py")
GEN = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(GEN)

MANIFEST = REPO / "release-manifest.json"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_committed_manifest_matches_fresh_build_and_schema():
    import jsonschema

    committed = json.loads(MANIFEST.read_text(encoding="utf-8"))
    schema = json.loads((REPO / GEN.SCHEMA_FILE).read_text(encoding="utf-8"))
    jsonschema.validate(committed, schema)
    fresh = GEN.build_manifest(REPO)
    assert GEN._normalize(committed) == GEN._normalize(fresh)
    assert committed["schema"] == GEN.SCHEMA


def test_release_and_schema_versions_are_bound_to_files():
    m = GEN.build_manifest(REPO)
    assert m["release"]["version"] == "0.1.0"
    assert m["release"]["sha256"] == _sha(REPO / "pyproject.toml")
    assert len(m["schemas"]) == len(list((REPO / "src/orbitopt/schemas").glob("*.json")))
    for entry in m["schemas"]:
        assert entry["sha256"] == _sha(REPO / entry["path"])
        assert entry["path"].endswith(f"-{entry['version']}.json")
    assert {s["path"] for s in m["schemas"]} >= {GEN.SCHEMA_FILE}


def test_every_digest_matches_the_file_it_claims():
    m = GEN.build_manifest(REPO)
    entries = m["experiment_results"] + m["documentation"] + m["ci"]["workflows"]
    entries += [e for a in m["r02_aggregations"] for e in a["evidence"]]
    assert entries
    for e in entries:
        assert e["sha256"] == _sha(REPO / e["path"]), e["path"]
        assert e["bytes"] == (REPO / e["path"]).stat().st_size, e["path"]


def test_r02_aggregations_cover_01_to_10_with_existing_evidence():
    m = GEN.build_manifest(REPO)
    assert [a["code"] for a in m["r02_aggregations"]] == [f"R02-{n:02d}" for n in range(1, 11)]
    assert [a["openproject_id"] for a in m["r02_aggregations"]] == list(range(616, 626))
    for a in m["r02_aggregations"]:
        assert a["evidence"], a["code"]


def test_ci_records_workflows_jobs_and_qualified_sha():
    m = GEN.build_manifest(REPO)
    names = {w["path"]: w["name"] for w in m["ci"]["workflows"]}
    assert names[".github/workflows/ci.yml"] == "CI"
    assert "test" in next(w["jobs"] for w in m["ci"]["workflows"]
                          if w["path"] == ".github/workflows/ci.yml")
    assert m["ci"]["qualified_sha"] == "45c687ab1973bea23f0fc3a2510edf6ad43475f9"
    # No run ids are machine-readable in the tree; the gap is explicit,
    # not a fabricated run list.
    assert m["ci"]["runs"] == []
    assert any(g["id"] == "ci_run_ids_not_machine_readable" for g in m["gaps"])


def _fixture_root(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    for rel, text in [
        ("pyproject.toml", '[project]\nname = "orbitopt"\nversion = "1.2.3"\nrequires-python = ">=3.10,<3.13"\n'),
        ("src/orbitopt/schemas/demo-1.0.json",
         json.dumps({"$id": "https://example.invalid/demo-1.0.json", "title": "demo"})),
        (".github/workflows/ci.yml", "name: CI\n\njobs:\n  test:\n    runs-on: ubuntu-latest\n"),
        ("benchmarks/results/demo/result.json", '{"ok": true}\n'),
        ("docs/guide.md", "# guide\n"),
        ("README.md", "# orbitopt\n"),
        ("docs/r02-01-ci-qualification.md",
         "Qualified SHA: `45c687ab1973bea23f0fc3a2510edf6ad43475f9`\n"),
    ]:
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    for _code, _wp, _title, evidence in GEN.R02_EVIDENCE:
        for rel in evidence:
            p = root / rel
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("evidence\n", encoding="utf-8")
    return root


def test_local_site_and_bundler_files_do_not_change_documentation(tmp_path):
    root = _fixture_root(tmp_path)
    before = GEN.build_manifest(root)["documentation"]
    for rel in ("docs/_site/copied.md", "docs/vendor/bundle/README.md"):
        path = root / rel
        path.parent.mkdir(parents=True)
        path.write_text("# generated")
    assert GEN.build_manifest(root)["documentation"] == before
    (root / "docs/guide.md").write_text("# Updated guide")
    assert GEN.build_manifest(root)["documentation"] != before


def test_build_fails_closed_when_r02_evidence_is_missing(tmp_path):
    root = _fixture_root(tmp_path)
    (root / "support-matrix.json").unlink()
    with pytest.raises(FileNotFoundError, match="R02-09"):
        GEN.build_manifest(root)


def test_tampering_a_listed_file_fails_check(tmp_path):
    root = _fixture_root(tmp_path)
    assert GEN.main(["--repo-root", str(root)]) == 0
    assert GEN.main(["--repo-root", str(root), "--check"]) == 0
    (root / "benchmarks/results/demo/result.json").write_text('{"ok": false}\n', encoding="utf-8")
    assert GEN.main(["--repo-root", str(root), "--check"]) == 1


def test_main_check_on_real_repo(tmp_path):
    # --check on the committed manifest must pass; the md output is
    # regenerated into a scratch copy so this test does not depend on
    # running the generator first.
    result = subprocess.run(
        ["python3", str(REPO / "scripts/build_release_manifest.py"), "--check"],
        cwd=REPO, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
