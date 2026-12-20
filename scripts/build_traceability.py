#!/usr/bin/env python3
"""Backfill the historical Epic -> evidence -> commit mapping (task #625).

Historical only. Everything is derived from the local repository at HEAD:

* OpenProject epic ids come only from merge subjects in ``git log HEAD``
  naming ``<id>-epic-<slug>...`` or ``Merge epic #<id>``. No epic id is
  guessed from numbering or from a workstream code alone.
* A workstream code (``e17``, ``e14c``) is linked to an epic id
  only when the epic branch slug starts (after an optional ``p<N>-``
  prefix) with that code, and the slug is not a ``flight-lab-`` slug
  (Flight Lab ``e1``..``e6`` are a different numbering).
* A commit is attributed to a workstream only when its subject names
  the code. Commit bodies are not searched.
* Evidence artifacts are paths in the HEAD tree whose filename carries
  the code as a delimited token. Each artifact is paired with the most
  recent HEAD commit that touched it.

Anything that cannot be evidenced this way is recorded as an explicit
``gap`` (null / empty plus a gap entry), never inferred. CI run links,
OpenProject statuses and pull-request numbers are not carried by commit
subjects, so they are not recorded here.

Outputs (deterministic, no timestamps):

    docs/traceability/historical-epics.json
    docs/traceability/historical-epics.md

Run ``python3 scripts/build_traceability.py --check`` to fail if the
committed files are stale with respect to HEAD.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

SCHEMA = "orbitopt.traceability/historical-epics-1.0"
DEFAULT_JSON = Path("docs/traceability/historical-epics.json")
DEFAULT_MD = Path("docs/traceability/historical-epics.md")

_EPIC_BRANCH_RE = re.compile(r"(\d{2,4})-epic-([a-z0-9-]+?)(?:-main\b|-(\d{2,4})-task-)")
_MERGE_EPIC_RE = re.compile(r"Merge epic #(\d{2,4})\b")
_WORKSTREAM_RE = re.compile(r"\be(\d{1,2})([a-z])?(?:-\d{1,2}[a-z]?)?\b", re.IGNORECASE)
_PRIORITY_RE = re.compile(r"^p\d+-")
# Only e-codes: a slug such as 533's `qc-...` evidences a cross-epic
# closure, not a workstream code named in commit subjects.
_CODE_RE = re.compile(r"^e\d{1,2}[a-z]?$")


def workstream_from_epic_slug(slug: str | None) -> str | None:
    """Workstream code evidenced by an epic branch slug, or None."""
    if not slug or slug.startswith("flight-lab-"):
        return None
    first = _PRIORITY_RE.sub("", slug).split("-", 1)[0]
    return first if _CODE_RE.match(first) else None


def workstream_codes_in_subject(subject: str) -> list[str]:
    """Distinct workstream codes named in a commit subject, sorted."""
    codes = {
        "e" + m.group(1) + (m.group(2).lower() if m.group(2) else "")
        for m in _WORKSTREAM_RE.finditer(subject)
    }
    return sorted(codes, key=lambda c: (int(re.search(r"\d+", c).group()), c))


def _token_at(segment: str, code: str) -> bool:
    """True when ``segment`` starts with ``code`` followed by a delimiter."""
    if segment == code:
        return True
    return segment.startswith(code) and segment[len(code)] in "_-."


def artifact_matches_code(path: str, code: str) -> bool:
    """True when a HEAD-tree path names ``code`` as a delimited token.

    Delimiter matching keeps ``e1`` from claiming ``e15_...`` and
    ``e11`` from claiming ``e11r_...``.
    """
    parts = path.split("/")
    if len(parts) >= 3 and parts[0] == "benchmarks" and parts[1] == "results":
        return _token_at(parts[2], code)
    if len(parts) >= 2 and parts[0] == "benchmarks":
        seg = parts[1]
        if seg.startswith("bench_"):
            return _token_at(seg[len("bench_"):], code)
        return seg.endswith("_spec") and _token_at(seg, code)
    if len(parts) >= 3 and parts[0] == "docs" and parts[1] == "benchmarks":
        return _token_at(parts[2], code)
    if len(parts) == 2 and parts[0] == "docs":
        return _token_at(parts[1], code)
    if len(parts) >= 2 and parts[0] == "tests" and parts[1].startswith("test_"):
        return _token_at(parts[1][len("test_"):], code)
    if len(parts) >= 2 and parts[0] == "tests" and parts[1] == "data" and "reference" in parts:
        idx = parts.index("reference")
        return idx + 1 < len(parts) and _token_at(parts[idx + 1], code)
    if len(parts) >= 2 and parts[0] == "scripts":
        seg = parts[1]
        if _token_at(seg, code):
            return True
        # Compact script names such as e15c07_... are unambiguous only
        # for letter-suffixed codes; e204_... could be e20-04 or e2-04.
        return bool(re.match(rf"^{re.escape(code)}\d{{2}}[_$]", seg)) if code[-1].isalpha() else False
    return False


def _run_git(repo_root: Path, args: list[str]) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo_root, check=True, capture_output=True, text=True
    ).stdout


def _parse_log(output: str) -> list[dict]:
    """Parse ``git log --name-only`` into newest-first commits.

    With ``--name-only`` git prints the file list after the header (and
    after the ``%x1e`` record terminator), so this walks the line
    stream: a line starting with ``%x1f`` opens a new commit and
    following non-empty lines are its paths.
    """
    commits: list[dict] = []
    for line in output.splitlines():
        if line.startswith("\x1f"):
            sha, date, subject = line[1:].split("\t", 2)
            commits.append({"sha": sha, "date": date, "subject": subject, "paths": []})
        elif line.strip() and commits:
            commits[-1]["paths"].append(line.strip())
    return commits


def build_mapping(repo_root: Path) -> dict:
    head_sha = _run_git(repo_root, ["rev-parse", "HEAD"]).strip()
    commits = _parse_log(
        _run_git(
            repo_root,
            ["log", "--format=%x1f%H%x09%ad%x09%s%x1e",
             "--name-only", "--date=short", "HEAD"],
        )
    )
    tree_paths = _run_git(repo_root, ["ls-tree", "-r", "--name-only", "HEAD"]).splitlines()

    last_touched: dict[str, dict] = {}
    for commit in commits:  # newest first, so first sighting wins
        for path in commit["paths"]:
            last_touched.setdefault(path, {"sha": commit["sha"], "date": commit["date"]})

    epics: dict[int, dict] = {}
    seen_merge: set[tuple[int, str]] = set()
    for commit in reversed(commits):  # chronological
        for epic_id, slug, task_id in _EPIC_BRANCH_RE.findall(commit["subject"]):
            epic_id = int(epic_id)
            entry = epics.setdefault(epic_id, {
                "openproject_epic_id": epic_id, "slug": None,
                "merge_commits": [], "task_ids_evidenced": [],
            })
            if slug:
                entry["slug"] = slug
            if task_id:
                entry["task_ids_evidenced"].append(int(task_id))
            # A merge subject names the epic branch twice (source and
            # destination); record the commit once per epic.
            if (epic_id, commit["sha"]) not in seen_merge:
                seen_merge.add((epic_id, commit["sha"]))
                entry["merge_commits"].append(
                    {"sha": commit["sha"], "date": commit["date"], "subject": commit["subject"]})
        for epic_id in _MERGE_EPIC_RE.findall(commit["subject"]):
            epic_id = int(epic_id)
            entry = epics.setdefault(epic_id, {
                "openproject_epic_id": epic_id, "slug": None,
                "merge_commits": [], "task_ids_evidenced": [],
            })
            if (epic_id, commit["sha"]) not in seen_merge:
                seen_merge.add((epic_id, commit["sha"]))
                entry["merge_commits"].append(
                    {"sha": commit["sha"], "date": commit["date"], "subject": commit["subject"]})

    workstream_commits: dict[str, list[str]] = {}
    for commit in reversed(commits):
        for code in workstream_codes_in_subject(commit["subject"]):
            workstream_commits.setdefault(code, []).append(commit["sha"])

    workstreams: list[dict] = []
    for code in sorted(workstream_commits, key=lambda c: (int(re.search(r"\d+", c).group()), c)):
        artifacts = []
        missing_touch = False
        for path in sorted(p for p in tree_paths if artifact_matches_code(p, code)):
            touch = last_touched.get(path)
            if touch is None:
                missing_touch = True
            artifacts.append({"path": path, "last_touched_commit": touch["sha"] if touch else None,
                              "last_touched_date": touch["date"] if touch else None})
        workstreams.append({
            "code": code,
            "openproject_epic_id": None,  # filled from epic slugs below
            "commit_count": len(workstream_commits[code]),
            "first_commit": workstream_commits[code][0],
            "last_commit": workstream_commits[code][-1],
            "commits": workstream_commits[code],
            "evidence_artifacts": artifacts,
            "gaps": [],
        })

    epic_entries: list[dict] = []
    for epic_id in sorted(epics):
        entry = epics[epic_id]
        code = workstream_from_epic_slug(entry["slug"])
        entry["workstream_code"] = code
        entry["task_ids_evidenced"] = sorted(set(entry["task_ids_evidenced"]))
        gaps = []
        if entry["slug"] is None:
            gaps.append("epic_slug_not_evidenced_in_head_merge_subjects")
        if code is None:
            gaps.append("no_workstream_code_evidenced_in_epic_slug")
        if not entry["task_ids_evidenced"]:
            gaps.append("no_epic_task_branch_merge_evidenced_in_head_history")
        entry["gaps"] = gaps
        epic_entries.append(entry)

    by_code = {w["code"]: w for w in workstreams}
    for entry in epic_entries:
        if entry["workstream_code"] and entry["workstream_code"] in by_code:
            by_code[entry["workstream_code"]]["openproject_epic_id"] = entry["openproject_epic_id"]

    for ws in workstreams:
        gaps = []
        if ws["openproject_epic_id"] is None:
            gaps.append("openproject_epic_id_not_evidenced_in_head_merge_subjects")
        if not ws["evidence_artifacts"]:
            gaps.append("no_evidence_artifact_in_head_tree")
        if any(a["last_touched_commit"] is None for a in ws["evidence_artifacts"]):
            gaps.append("evidence_last_touch_not_found_in_head_history")
        ws["gaps"] = gaps

    unattributed = sorted(p for p in tree_paths
                          if p.startswith("docs/adr/") and p.endswith(".md"))
    return {
        "schema": SCHEMA,
        "generated_from": {
            "ref": "HEAD",
            "head_sha": head_sha,
            "commit_count": len(commits),
            "method": "git log HEAD (subjects and --name-only) plus git ls-tree HEAD; "
                      "no remote branches, commit bodies, OpenProject API or CI data",
        },
        "scope": {
            "historical_only": True,
            "forward_looking_standards": "out of scope for this task; belong to E32",
        },
        "epics": epic_entries,
        "workstreams": workstreams,
        "global_gaps": [
            {"id": "ci_run_links_not_recorded",
             "detail": "Commit subjects in HEAD do not carry CI run links or artifact digests; "
                       "none are recorded or inferred here."},
            {"id": "openproject_status_not_in_git",
             "detail": "Epic/task status, type and descriptions live in OpenProject, not in git; "
                       "this mapping records only ids evidenced by merge subjects."},
            {"id": "remote_only_branches_excluded",
             "detail": "Only ancestors of HEAD are in scope. Remote branches that are not "
                       "ancestors of HEAD contribute nothing and are not listed."},
            {"id": "artifact_absence_checked_against_head_tree_only",
             "detail": "Evidence absence means absent from the HEAD tree. Artifacts deleted "
                       "before HEAD are not recovered."},
            {"id": "commit_attribution_by_subject_token_only",
             "detail": "A commit is attributed to a workstream only when its subject names the "
                       "code; mentions in the body do not count."},
            {"id": "unattributed_evidence",
             "detail": "docs/adr/*.md carry no e-code token, so they are not attributed to any "
                       "workstream by this generator.",
             "paths": unattributed},
            {"id": "workstreams_without_evidenced_epic_id",
             "detail": "Workstream codes with commits or evidence but no epic branch slug "
                       "evidencing an OpenProject epic id.",
             "codes": sorted(w["code"] for w in workstreams if w["openproject_epic_id"] is None)},
            {"id": "epics_without_evidenced_workstream_code",
             "detail": "Epics whose branch slug evidences no workstream code, so their non-merge "
                       "commits are not attributed to a workstream.",
             "epic_ids": sorted(e["openproject_epic_id"] for e in epic_entries
                                if e["workstream_code"] is None)},
        ],
    }


def render_markdown(mapping: dict) -> str:
    lines = [
        "# Historical traceability: Epic -> evidence -> commit",
        "",
        "Task #625 (R02-10). Historical only; forward-looking evidence standards belong to E32.",
        "",
        f"Generated from `HEAD` ({mapping['generated_from']['head_sha']}), "
        f"{mapping['generated_from']['commit_count']} commits. Regenerate with:",
        "",
        "```sh",
        "python3 scripts/build_traceability.py",
        "python3 scripts/build_traceability.py --check  # fails when stale",
        "```",
        "",
        "## Method and limits",
        "",
        "- Epic ids come only from merge subjects in `git log HEAD` naming "
        "`<id>-epic-<slug>` or `Merge epic #<id>`.",
        "- A workstream code is linked to an epic only when the epic branch slug starts "
        "(after an optional `p<N>-` prefix) with that code and is not a `flight-lab-` slug.",
        "- A commit belongs to a workstream only when its subject names the code.",
        "- Evidence artifacts are paths in the HEAD tree carrying the code as a delimited "
        "token, paired with the most recent HEAD commit that touched them.",
        "- Gaps are recorded explicitly. CI run links, OpenProject statuses and PR numbers "
        "are not carried by commit subjects and are not recorded or inferred. "
        "Remote branches that are not ancestors of HEAD are out of scope.",
        "",
        "## Epics",
        "",
        "| OpenProject epic | Slug | Workstream | Merge commits | Task ids evidenced | Gaps |",
        "|---|---|---|---|---|---|",
    ]
    for e in mapping["epics"]:
        lines.append(
            f"| #{e['openproject_epic_id']} | {e['slug'] or 'GAP: not evidenced'} | "
            f"{e['workstream_code'] or 'GAP'} | {len(e['merge_commits'])} | "
            f"{', '.join('#' + str(t) for t in e['task_ids_evidenced']) or 'GAP'} | "
            f"{', '.join(e['gaps']) or 'none'} |")
    lines += [
        "",
        "## Workstreams",
        "",
        "| Code | OpenProject epic | Commits | First | Last | Evidence artifacts | Gaps |",
        "|---|---|---|---|---|---|---|",
    ]
    for w in mapping["workstreams"]:
        lines.append(
            f"| {w['code']} | {w['openproject_epic_id'] or 'GAP: not evidenced'} | "
            f"{w['commit_count']} | {w['first_commit'][:7]} | {w['last_commit'][:7]} | "
            f"{len(w['evidence_artifacts'])} | {', '.join(w['gaps']) or 'none'} |")
    lines += ["", "## Evidence artifacts", ""]
    for w in mapping["workstreams"]:
        lines.append(f"### {w['code']} (epic {w['openproject_epic_id'] or 'GAP'})")
        lines.append("")
        if not w["evidence_artifacts"]:
            lines.append("- GAP: no evidence artifact in the HEAD tree.")
        for a in w["evidence_artifacts"]:
            touch = a["last_touched_commit"]
            lines.append(f"- `{a['path']}` (last touched "
                         f"{touch[:7] if touch else 'GAP'}"
                         f"{', ' + a['last_touched_date'] if a['last_touched_date'] else ''})")
        lines.append("")
    lines += ["## Global gaps", ""]
    for gap in mapping["global_gaps"]:
        lines.append(f"- **{gap['id']}**: {gap['detail']}")
        for key in ("paths", "codes", "epic_ids"):
            if gap.get(key):
                lines.append(f"  - {key}: {', '.join(str(v) for v in gap[key])}")
    lines.append("")
    return "\n".join(lines)


def _normalize_generated_from(mapping: dict) -> dict:
    """Drop the self-referential fields for freshness comparison.

    Committing this artifact advances HEAD by one commit, which changes
    ``head_sha`` and ``commit_count`` without changing any epic,
    workstream or artifact row. A check that compared those fields
    verbatim would fail on the artifact's own commit. Everything else
    is still compared exactly.
    """
    import copy

    clone = copy.deepcopy(mapping)
    clone["generated_from"].pop("head_sha", None)
    clone["generated_from"].pop("commit_count", None)
    return clone


def _normalize_md(text: str) -> str:
    return re.sub(r"Generated from `HEAD` \([^)]+\)", "Generated from `HEAD` (<sha>)",
                  re.sub(r", \d+ commits\.", ", <n> commits.", text))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--md", type=Path, default=None)
    parser.add_argument("--check", action="store_true",
                        help="fail if the committed outputs differ from a fresh regeneration")
    args = parser.parse_args(argv)
    json_path = args.json or (args.repo_root / DEFAULT_JSON)
    md_path = args.md or (args.repo_root / DEFAULT_MD)
    mapping = build_mapping(args.repo_root)
    json_text = json.dumps(mapping, indent=2, ensure_ascii=False) + "\n"
    md_text = render_markdown(mapping)
    if args.check:
        stale = []
        if not json_path.is_file() or _normalize_generated_from(
                json.loads(json_path.read_text(encoding="utf-8"))) != _normalize_generated_from(mapping):
            stale.append(str(json_path))
        if not md_path.is_file() or _normalize_md(md_path.read_text(encoding="utf-8")) != _normalize_md(md_text):
            stale.append(str(md_path))
        if stale:
            print(f"traceability outputs stale: {', '.join(stale)}", file=sys.stderr)
            return 1
        print("traceability outputs are up to date with HEAD")
        return 0
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    print(f"wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
