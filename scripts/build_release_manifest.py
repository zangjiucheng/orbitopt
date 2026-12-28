#!/usr/bin/env python3
"""Build the single release manifest (task #626, R02-11).

One manifest unifying, with SHA-256 digests of the file bytes:

* schema versions -- every ``src/orbitopt/schemas/*.json``
* experiment results -- every file under ``benchmarks/results/``
* CI -- every ``.github/workflows/*.yml`` (name, jobs, digest) and the
  qualified SHA recorded in the R02-01 qualification doc
* documentation -- source Markdown under ``docs/`` plus ``README.md``
* release version -- ``name`` / ``version`` / ``requires-python`` from
  ``pyproject.toml``
* R02-01..R02-10 aggregations -- each pinned to the evidence paths its
  task produced; a missing path fails the build.

Alignment with E32-01 (#585): every claim is bound to inputs and
digests, and ``--check`` re-hashes every listed file and fails on any
missing or tampered entry, so stale or altered evidence blocks
qualification instead of passing silently. No timestamps are written,
so regeneration is deterministic except for ``generated_from.head_sha``
(which ``--check`` normalizes, as ``build_traceability.py`` does, since
committing the artifact itself advances HEAD).

The manifest's own outputs are excluded from every scan: hashing
``docs/release-manifest.md`` would make its digest change on every
regeneration.

Outputs:

    release-manifest.json
    docs/release-manifest.md

Run ``python3 scripts/build_release_manifest.py --check`` to fail if
the committed files are stale or any digest no longer matches.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

SCHEMA = "orbitopt.release-manifest/1.0"
SCHEMA_FILE = "src/orbitopt/schemas/release-manifest-1.0.json"
DEFAULT_JSON = Path("release-manifest.json")
DEFAULT_MD = Path("docs/release-manifest.md")

# code, OpenProject id, title, evidence paths (all must exist).
R02_EVIDENCE: list[tuple[str, int, str, list[str]]] = [
    ("R02-01", 616, "Latest Main CI Qualification",
     ["docs/r02-01-ci-qualification.md"]),
    ("R02-02", 617, "Navigation Consistency - close final cross-track ANEES gate",
     ["docs/benchmarks/e13_07b_navigation_consistency.md",
      "tests/test_e13_07b_navigation_consistency.py"]),
    ("R02-03", 618, "External CR3BP Reference - compare against external periodic-orbit catalog",
     ["benchmarks/results/r02-03-jpl-reference/report.json"]),
    ("R02-04", 619, "High-Fidelity Environment Qualification after physics-model fix",
     ["docs/benchmarks/e20-08_error_budget.md",
      "benchmarks/results/e20-08/error-budget.json"]),
    ("R02-05", 620, "Independent DRO Bounds",
     ["benchmarks/results/r02-05-dro-bounds/report.json"]),
    ("R02-06", 621, "LLM Campaign v6 - real-provider run under frozen protocol",
     ["benchmarks/results/r02-06/preflight.json",
      "benchmarks/results/r02-06/README.md"]),
    ("R02-07", 622, "Surrogate Generalization - expensive simulations and extrapolation controls",
     ["benchmarks/results/r02-07-surrogate-generalization/report.json",
      "benchmarks/results/r02-07-surrogate-generalization/report.md"]),
    ("R02-08", 623, "Cross-distribution Calibration acceptance gate",
     ["benchmarks/results/r02-08-cross-distribution/report.json",
      "docs/r02-08-cross-distribution-calibration.md"]),
    ("R02-09", 624, "Python Support Matrix",
     ["support-matrix.json"]),
    ("R02-10", 625, "Historical Traceability - Epic to evidence to commit mapping",
     ["docs/traceability/historical-epics.json",
      "docs/traceability/historical-epics.md"]),
]

_VERSION_SUFFIX_RE = re.compile(r"^(?P<stem>.+)-(?P<version>\d+\.\d+)$")
_QUALIFIED_SHA_RE = re.compile(r"Qualified SHA:\s*`(?P<sha>[0-9a-f]{40})`")
_WORKFLOW_NAME_RE = re.compile(r"(?m)^name:\s*(?P<name>.+?)\s*$")
_JOB_RE = re.compile(r"(?m)^  (?P<job>[A-Za-z0-9_-]+):\s*$")
_PROJECT_FIELD_RE = re.compile(r'(?m)^(?P<key>name|version|requires-python)\s*=\s*"(?P<value>[^"]+)"')


def _digest(path: Path) -> tuple[str, int]:
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def _entry(root: Path, rel: str) -> dict:
    digest, size = _digest(root / rel)
    return {"path": rel, "sha256": digest, "bytes": size}


def _sorted_files(root: Path, base: Path, suffix: str | None = None) -> list[str]:
    base_dir = root / base
    if not base_dir.is_dir():
        raise FileNotFoundError(f"missing directory: {base}")
    return sorted(
        str(p.relative_to(root))
        for p in base_dir.rglob("*")
        if p.is_file() and (suffix is None or p.suffix == suffix)
    )


def _schema_entries(root: Path) -> list[dict]:
    entries = []
    for rel in _sorted_files(root, Path("src/orbitopt/schemas"), ".json"):
        stem = Path(rel).stem
        m = _VERSION_SUFFIX_RE.match(stem)
        if not m:
            raise ValueError(f"schema filename carries no -X.Y version: {rel}")
        try:
            doc = json.loads((root / rel).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"schema is not valid JSON: {rel}: {exc}") from exc
        if not doc.get("$id") or not doc.get("title"):
            raise ValueError(f"schema lacks $id or title: {rel}")
        entry = _entry(root, rel)
        entry.update({"version": m.group("version"), "id": doc["$id"], "title": doc["title"]})
        entries.append(entry)
    return entries


def _workflow_jobs(text: str) -> list[str]:
    jobs_section = text.split("\njobs:", 1)[-1] if "\njobs:" in text else ""
    # The jobs block ends at the next top-level (unindented) key, if any.
    jobs_section = re.split(r"(?m)^\S", jobs_section, maxsplit=1)[0]
    return _JOB_RE.findall(jobs_section)


def _ci_entries(root: Path) -> tuple[list[dict], dict]:
    workflows = []
    for rel in _sorted_files(root, Path(".github/workflows"), ".yml"):
        text = (root / rel).read_text(encoding="utf-8")
        name = _WORKFLOW_NAME_RE.search(text)
        if not name:
            raise ValueError(f"workflow lacks a top-level name: {rel}")
        entry = _entry(root, rel)
        entry.update({"name": name.group("name"), "jobs": _workflow_jobs(text)})
        workflows.append(entry)

    qualified_sha, qualified_source = None, None
    r02_01 = root / "docs/r02-01-ci-qualification.md"
    if r02_01.is_file():
        m = _QUALIFIED_SHA_RE.search(r02_01.read_text(encoding="utf-8"))
        if m:
            qualified_sha, qualified_source = m.group("sha"), "docs/r02-01-ci-qualification.md"
    return workflows, {"qualified_sha": qualified_sha,
                       "qualified_sha_source": qualified_source}


def _release(root: Path) -> dict:
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    fields = {}
    in_project = False
    for line in text.splitlines():
        if line.strip().startswith("["):
            in_project = line.strip() == "[project]"
        elif in_project:
            m = _PROJECT_FIELD_RE.match(line)
            if m:
                fields[m.group("key")] = m.group("value")
    missing = [k for k in ("name", "version", "requires-python") if k not in fields]
    if missing:
        raise ValueError(f"pyproject.toml [project] lacks: {', '.join(missing)}")
    return {**fields, **_entry(root, "pyproject.toml")}


def _r02_entries(root: Path) -> list[dict]:
    entries = []
    for code, wp_id, title, evidence in R02_EVIDENCE:
        missing = [p for p in evidence if not (root / p).is_file()]
        if missing:
            raise FileNotFoundError(f"{code} (# {wp_id}) evidence missing: {', '.join(missing)}")
        entries.append({
            "code": code, "openproject_id": wp_id, "title": title,
            "evidence": [_entry(root, p) for p in evidence],
        })
    return entries


def build_manifest(root: Path, head_sha: str | None = None) -> dict:
    workflows, qualified = _ci_entries(root)
    # The Jekyll output and Bundler packages exist locally after a preview but not in a clean checkout.
    docs = ["README.md"] + [path for path in _sorted_files(root, Path("docs"), ".md")
                            if Path(path).parts[1] not in {"_site", "vendor"}]
    excluded = {str(DEFAULT_JSON), str(DEFAULT_MD)}
    return {
        "schema": SCHEMA,
        "schema_file": SCHEMA_FILE,
        "generated_from": {
            "ref": "HEAD",
            "head_sha": head_sha,
            "generator": "scripts/build_release_manifest.py",
            "method": "working-tree scan of the committed sources; digests are "
                      "SHA-256 of file bytes; no timestamps, no network, no "
                      "OpenProject or CI API access",
        },
        "evidence_policy": {
            "standard": "E32-01 (#585): bind claims to verifier versions, inputs and digests; "
                        "missing or tampered evidence blocks qualification",
            "verifier": "python3 scripts/build_release_manifest.py --check",
            "digest": "sha256 of the file bytes, recorded with path and byte count",
            "missing_or_tampered": "blocks: --check fails and regeneration fails on missing evidence",
        },
        "release": _release(root),
        "schemas": _schema_entries(root),
        "experiment_results": [_entry(root, p) for p in _sorted_files(root, Path("benchmarks/results"))],
        "ci": {**qualified, "workflows": workflows, "runs": []},
        "documentation": [_entry(root, p) for p in docs if p not in excluded],
        "r02_aggregations": _r02_entries(root),
        "gaps": [
            {"id": "ci_run_ids_not_machine_readable",
             "detail": "No CI run ids are recorded in the repository tree. R02-01 qualified "
                       "locally against locked/pinned environments and R02-12 records one "
                       "stale Pages run in prose; neither is a machine-readable run record, "
                       "so `ci.runs` is empty rather than inferred. The qualified SHA above "
                       "is parsed from the R02-01 qualification doc."},
            {"id": "manifest_outputs_excluded_from_self_scan",
             "detail": "release-manifest.json and docs/release-manifest.md are excluded from "
                       "the documentation scan so regenerating the manifest does not change "
                       "its own digests."},
        ],
    }


def render_markdown(manifest: dict) -> str:
    lines = [
        "# Release manifest (R02-11)",
        "",
        f"Schema `{manifest['schema']}`. Generated by "
        f"`scripts/build_release_manifest.py`; fail on drift with "
        "`python3 scripts/build_release_manifest.py --check`.",
        "",
        "Every entry binds a claim to SHA-256 of the file bytes, per the "
        "E32-01 (#585) evidence policy: missing or tampered evidence blocks "
        "qualification. No timestamps are recorded.",
        "",
        "## Release",
        "",
        f"- Package: `{manifest['release']['name']} {manifest['release']['version']}` "
        f"(requires Python {manifest['release']['requires-python']})",
        f"- `pyproject.toml`: sha256 `{manifest['release']['sha256']}` "
        f"({manifest['release']['bytes']} bytes)",
        f"- Qualified SHA: `{manifest['ci']['qualified_sha'] or 'GAP: not evidenced'}`"
        + (f" (from `{manifest['ci']['qualified_sha_source']}`)" if manifest['ci']['qualified_sha_source'] else ""),
        "",
        "## Counts",
        "",
        f"| Section | Entries |",
        f"|---|---|",
        f"| Schemas | {len(manifest['schemas'])} |",
        f"| Experiment results (`benchmarks/results/`) | {len(manifest['experiment_results'])} |",
        f"| CI workflows | {len(manifest['ci']['workflows'])} |",
        f"| CI runs | {len(manifest['ci']['runs'])} (GAP: see below) |",
        f"| Documentation | {len(manifest['documentation'])} |",
        f"| R02 aggregations | {len(manifest['r02_aggregations'])} |",
        "",
        "## Schemas",
        "",
        "| Path | Version | $id |",
        "|---|---|---|",
    ]
    for s in manifest["schemas"]:
        lines.append(f"| `{s['path']}` | {s['version']} | {s['id']} |")
    lines += ["", "## CI workflows", "", "| Path | Name | Jobs |", "|---|---|---|"]
    for w in manifest["ci"]["workflows"]:
        lines.append(f"| `{w['path']}` | {w['name']} | {', '.join(w['jobs']) or 'GAP'} |")
    lines += ["", "## R02-01..R02-10 aggregations", "",
              "| Code | OpenProject | Title | Evidence |", "|---|---|---|---|"]
    for a in manifest["r02_aggregations"]:
        evidence = ", ".join("`%s`" % e["path"] for e in a["evidence"])
        lines.append(f"| {a['code']} | #{a['openproject_id']} | {a['title']} | {evidence} |")
    lines += ["", "## Gaps", ""]
    for gap in manifest["gaps"]:
        lines.append(f"- **{gap['id']}**: {gap['detail']}")
    lines.append("")
    return "\n".join(lines)


def _normalize(manifest: dict) -> dict:
    clone = copy.deepcopy(manifest)
    clone.get("generated_from", {}).pop("head_sha", None)
    return clone


def _head_sha(root: Path) -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=root,
                              check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--md", type=Path, default=None)
    parser.add_argument("--check", action="store_true",
                        help="fail if committed outputs are stale or any digest mismatches")
    args = parser.parse_args(argv)
    json_path = args.json or (args.repo_root / DEFAULT_JSON)
    md_path = args.md or (args.repo_root / DEFAULT_MD)
    try:
        manifest = build_manifest(args.repo_root, head_sha=_head_sha(args.repo_root))
    except (FileNotFoundError, ValueError) as exc:
        print(f"release manifest build failed: {exc}", file=sys.stderr)
        return 1
    json_text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    md_text = render_markdown(manifest)
    if args.check:
        stale = []
        if not json_path.is_file():
            stale.append(str(json_path))
        else:
            try:
                committed = json.loads(json_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                committed = None
            # Recomputing the manifest from the working tree already
            # re-hashes every listed file, so equality here is the
            # tamper/missing-evidence check.
            if committed is None or _normalize(committed) != _normalize(manifest):
                stale.append(str(json_path))
        if not md_path.is_file() or md_path.read_text(encoding="utf-8") != md_text:
            stale.append(str(md_path))
        if stale:
            print(f"release manifest stale or tampered: {', '.join(stale)}", file=sys.stderr)
            return 1
        print("release manifest is up to date and all digests match")
        return 0
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    print(f"wrote {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
