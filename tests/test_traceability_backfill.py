"""Task #625: historical Epic -> evidence -> commit mapping.

Pure parsing tests pin the no-inference rules; the integration tests
check the committed artifact against HEAD so it cannot silently rot.
"""

import importlib.util
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "build_traceability", REPO / "scripts" / "build_traceability.py")
GEN = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(GEN)

JSON_PATH = REPO / "docs" / "traceability" / "historical-epics.json"
MD_PATH = REPO / "docs" / "traceability" / "historical-epics.md"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=REPO, check=True,
                          capture_output=True, text=True).stdout


def test_workstream_from_epic_slug():
    assert GEN.workstream_from_epic_slug("p0-e17-multi-body-astrodynamics-cr3bp") == "e17"
    assert GEN.workstream_from_epic_slug("e15c-scientific-optimization-qualification-closu") == "e15c"
    assert GEN.workstream_from_epic_slug("p2-e11r-rtls-physics-research-follow-up") == "e11r"
    # Flight Lab e1..e6 are a different numbering from epic 246's e1.
    assert GEN.workstream_from_epic_slug("flight-lab-e1-contracts-frame-bridge-3-dof-ascen") is None
    # Cross-epic closure slugs and unnumbered epics evidence no e-code.
    assert GEN.workstream_from_epic_slug("qc-cross-epic-qualification-closure-e13c-e14c-e1") is None
    assert GEN.workstream_from_epic_slug("numerical-reliability") is None
    assert GEN.workstream_from_epic_slug(None) is None


def test_workstream_codes_in_subject():
    assert GEN.workstream_codes_in_subject("feat(e17-06): correctors") == ["e17"]
    assert GEN.workstream_codes_in_subject("E20-13: selection report") == ["e20"]
    assert GEN.workstream_codes_in_subject("feat(flightlab): guidance (#287)") == []
    assert GEN.workstream_codes_in_subject("fix(bench): e.g. a typo") == []
    assert GEN.workstream_codes_in_subject("docs(e13-07b): re-qualification") == ["e13"]
    # Three-digit codes such as (e804) are not e-codes.
    assert GEN.workstream_codes_in_subject("feat(e804): something") == []


def test_artifact_matches_code_uses_delimiters():
    assert GEN.artifact_matches_code("benchmarks/results/e17-06/summary.json", "e17")
    assert GEN.artifact_matches_code("docs/benchmarks/e14_qualification_report.md", "e14")
    assert GEN.artifact_matches_code("tests/test_e11_06_continuous_burn.py", "e11")
    assert GEN.artifact_matches_code("tests/data/mission/reference/e5-08-new-vehicle/x.json", "e5")
    assert GEN.artifact_matches_code("scripts/e15c07_migrate_campaign_artifact.py", "e15c")
    # Prefix collisions must not claim the other workstream.
    assert not GEN.artifact_matches_code("docs/benchmarks/e15_03_surrogate_registry.md", "e1")
    assert not GEN.artifact_matches_code("benchmarks/results/e11r-02/x.json", "e11")
    assert not GEN.artifact_matches_code("docs/benchmarks/e12c_02_x.md", "e12")
    assert not GEN.artifact_matches_code("benchmarks/results/e14-v2/manifest.json", "e14c")
    # Compact numeric script names are ambiguous (e20-04 or e2-04).
    assert not GEN.artifact_matches_code("scripts/e204_reference.py", "e20")
    assert not GEN.artifact_matches_code("scripts/e204_reference.py", "e2")


def test_committed_outputs_are_fresh_with_head():
    assert GEN.main(["--repo-root", str(REPO), "--check"]) == 0


def test_committed_mapping_is_consistent_with_head():
    mapping = json.loads(JSON_PATH.read_text(encoding="utf-8"))
    assert mapping["schema"] == GEN.SCHEMA
    assert mapping["scope"]["historical_only"] is True
    # The recorded head_sha is an ancestor of HEAD (it is HEAD itself
    # until the artifact's own commit lands); everything except that
    # self-referential generated_from block must match a fresh build.
    assert subprocess.run(["git", "merge-base", "--is-ancestor",
                           mapping["generated_from"]["head_sha"], "HEAD"],
                          cwd=REPO).returncode == 0
    assert GEN._normalize_generated_from(mapping) == GEN._normalize_generated_from(
        GEN.build_mapping(REPO))

    head_commits = set(_git("log", "--format=%H", "HEAD").splitlines())
    tree_paths = set(_git("ls-tree", "-r", "--name-only", "HEAD").splitlines())

    epic_ids = [e["openproject_epic_id"] for e in mapping["epics"]]
    assert epic_ids == sorted(epic_ids)
    for epic in mapping["epics"]:
        assert epic["merge_commits"], epic["openproject_epic_id"]
        assert len({c["sha"] for c in epic["merge_commits"]}) == len(epic["merge_commits"])
        assert all(c["sha"] in head_commits for c in epic["merge_commits"])
        assert epic["task_ids_evidenced"] == sorted(set(epic["task_ids_evidenced"]))
        if not epic["task_ids_evidenced"]:
            assert "no_epic_task_branch_merge_evidenced_in_head_history" in epic["gaps"]

    epic_by_code = {e["workstream_code"]: e for e in mapping["epics"]
                    if e["workstream_code"]}
    for ws in mapping["workstreams"]:
        assert ws["commits"] and all(s in head_commits for s in ws["commits"])
        assert ws["commit_count"] == len(ws["commits"])
        assert ws["first_commit"] == ws["commits"][0]
        assert ws["last_commit"] == ws["commits"][-1]
        for artifact in ws["evidence_artifacts"]:
            assert artifact["path"] in tree_paths
            assert GEN.artifact_matches_code(artifact["path"], ws["code"])
            assert artifact["last_touched_commit"] in head_commits
        if ws["openproject_epic_id"] is None:
            assert "openproject_epic_id_not_evidenced_in_head_merge_subjects" in ws["gaps"]
        else:
            # Bidirectional: the epic must claim the same code.
            assert epic_by_code[ws["code"]]["openproject_epic_id"] == ws["openproject_epic_id"]
        if not ws["evidence_artifacts"]:
            assert "no_evidence_artifact_in_head_tree" in ws["gaps"]

    # Known historical gaps stay explicit, not inferred: e14 has
    # commits and evidence but no epic branch slug evidencing an id.
    e14 = next(w for w in mapping["workstreams"] if w["code"] == "e14")
    assert e14["openproject_epic_id"] is None and e14["commits"] and e14["evidence_artifacts"]
    gap_ids = {g["id"] for g in mapping["global_gaps"]}
    assert "ci_run_links_not_recorded" in gap_ids
    assert "workstreams_without_evidenced_epic_id" in gap_ids

    assert MD_PATH.is_file() and "Historical traceability" in MD_PATH.read_text(encoding="utf-8")
